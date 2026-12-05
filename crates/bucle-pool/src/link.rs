mod tls;
mod wire;

use std::collections::HashMap;
use std::fmt::Display;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use quinn::{Connection, Endpoint, Incoming, RecvStream, SendStream, TransportConfig};
use rustls::pki_types::CertificateDer;

use crate::{NodeId, NodeIdentity, PoolError, SignedMembership, VerifiedMembership};

pub use wire::{MAX_MESSAGE_BYTES, Message, PROTOCOL_VERSION, Rows};

const ALPN: &[u8] = b"bucle-pool/1";
const SERVER_NAME: &str = "bucle-pool.invalid";
const ACCEPT_TIMEOUT: Duration = Duration::from_secs(10);

pub type Result<T> = std::result::Result<T, LinkError>;

#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    #[error(transparent)]
    Membership(#[from] PoolError),
    #[error("could not configure pool link: {0}")]
    Configuration(String),
    #[error("could not bind pool link endpoint at {address}: {source}")]
    Bind {
        address: SocketAddr,
        source: std::io::Error,
    },
    #[error("could not accept pool link: {0}")]
    Accept(String),
    #[error("pool link to node {peer}: {action}: {reason}")]
    Peer {
        peer: NodeId,
        action: &'static str,
        reason: String,
    },
    #[error("invalid pool link frame: {0}")]
    Frame(String),
}

impl LinkError {
    fn configuration(error: impl Display) -> Self {
        Self::Configuration(error.to_string())
    }

    fn peer(peer: NodeId, action: &'static str, reason: impl Display) -> Self {
        Self::Peer {
            peer,
            action,
            reason: reason.to_string(),
        }
    }
}

#[derive(Debug)]
struct Pool {
    local: NodeId,
    membership: VerifiedMembership,
    links: HashMap<NodeId, Weak<LinkConnection>>,
}

#[derive(Clone, Debug)]
struct SharedPool(Arc<Mutex<Pool>>);

impl SharedPool {
    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn authorize(&self, peer: NodeId) -> Result<()> {
        let pool = self.lock();
        pool.membership.authorize(&pool.local)?;
        pool.membership.authorize(&peer)?;
        Ok(())
    }

    fn register(&self, peer: NodeId, connection: Connection, outbound: bool) -> Result<Link> {
        let mut pool = self.lock();
        let authorization = pool
            .membership
            .authorize(&pool.local)
            .and_then(|_| pool.membership.authorize(&peer));
        if let Err(error) = authorization {
            connection.close(1u32.into(), b"membership revoked");
            return Err(LinkError::peer(peer, "registering link", error));
        }
        let local = pool.local;
        if peer == local {
            connection.close(2u32.into(), b"self connection");
            return Err(LinkError::peer(
                peer,
                "registering link",
                "cannot link to self",
            ));
        }
        if let Some(previous) = pool.links.get(&peer).and_then(Weak::upgrade)
            && previous.connection.close_reason().is_none()
        {
            let prefer_outbound = local < peer;
            if outbound != prefer_outbound || previous.outbound == outbound {
                connection.close(2u32.into(), b"duplicate link");
                return Err(LinkError::peer(peer, "registering link", "duplicate link"));
            }
            previous.close(2, "duplicate link");
        }
        let link = Arc::new(LinkConnection {
            peer,
            connection,
            outbound,
            closed: OnceLock::new(),
        });
        pool.links.insert(peer, Arc::downgrade(&link));
        Ok(Link(link))
    }
}

pub struct LinkEndpoint {
    endpoint: Endpoint,
    pool: SharedPool,
    credentials: tls::Credentials,
    transport: Arc<TransportConfig>,
}

impl LinkEndpoint {
    pub fn bind(
        address: SocketAddr,
        identity: &NodeIdentity,
        membership: VerifiedMembership,
    ) -> Result<Self> {
        let credentials = tls::Credentials::new(identity)?;
        Self::bind_with_credentials(address, identity.id(), membership, credentials)
    }

    fn bind_with_credentials(
        address: SocketAddr,
        local: NodeId,
        membership: VerifiedMembership,
        credentials: tls::Credentials,
    ) -> Result<Self> {
        membership.authorize(&local)?;
        let pool = SharedPool(Arc::new(Mutex::new(Pool {
            local,
            membership,
            links: HashMap::new(),
        })));
        let mut transport = TransportConfig::default();
        transport.max_concurrent_uni_streams(1u32.into());
        transport.max_concurrent_bidi_streams(32u32.into());
        transport.keep_alive_interval(Some(Duration::from_secs(5)));
        let transport = Arc::new(transport);
        let mut server = credentials.server_config(&pool)?;
        server.transport_config(transport.clone());
        let endpoint = Endpoint::server(server, address)
            .map_err(|source| LinkError::Bind { address, source })?;
        Ok(Self {
            endpoint,
            pool,
            credentials,
            transport,
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.endpoint.local_addr()
    }

    #[cfg(test)]
    pub(crate) fn set_client_stream_receive_window(&mut self, bytes: u32) {
        let mut transport = TransportConfig::default();
        transport.max_concurrent_uni_streams(1u32.into());
        transport.max_concurrent_bidi_streams(32u32.into());
        transport.keep_alive_interval(Some(Duration::from_secs(5)));
        transport.stream_receive_window(bytes.into());
        self.transport = Arc::new(transport);
    }

    pub fn apply_membership(&self, update: &SignedMembership) -> Result<()> {
        let mut pool = self.pool.lock();
        let membership = pool.membership.accept_update(update)?;
        let local_authorized = membership.member(&pool.local).is_some();
        pool.links.retain(|peer, connection| {
            let Some(link) = connection.upgrade() else {
                return false;
            };
            if local_authorized && membership.member(peer).is_some() {
                link.connection.close_reason().is_none()
            } else {
                link.close(1, "membership revoked");
                false
            }
        });
        pool.membership = membership;
        Ok(())
    }

    pub async fn connect(&self, address: SocketAddr, peer: NodeId) -> Result<Link> {
        let mut config = self.credentials.client_config(&self.pool, peer)?;
        config.transport_config(self.transport.clone());
        let error = |error: String| LinkError::peer(peer, "connecting", error);
        let connection = self
            .endpoint
            .connect_with(config, address, SERVER_NAME)
            .map_err(|cause| error(cause.to_string()))?
            .await
            .map_err(|cause| error(cause.to_string()))?;
        tokio::time::timeout(ACCEPT_TIMEOUT, async {
            let mut accepted = connection
                .accept_uni()
                .await
                .map_err(|cause| error(cause.to_string()))?;
            accepted
                .read_to_end(0)
                .await
                .map_err(|cause| error(cause.to_string()))?;
            Ok::<(), LinkError>(())
        })
        .await
        .map_err(|_| error("timed out waiting for peer authentication confirmation".into()))??;
        self.pool.register(peer, connection, true)
    }

    pub async fn accept(&self) -> Result<Link> {
        let incoming = self.accept_incoming().await?;
        self.finish_accept(incoming).await
    }

    pub(crate) async fn accept_incoming(&self) -> Result<Incoming> {
        self.endpoint
            .accept()
            .await
            .ok_or_else(|| LinkError::Accept("endpoint is closed".into()))
    }

    pub(crate) async fn finish_accept(&self, incoming: Incoming) -> Result<Link> {
        self.finish_accept_within(incoming, ACCEPT_TIMEOUT).await
    }

    pub(crate) async fn finish_accept_within(
        &self,
        incoming: Incoming,
        limit: Duration,
    ) -> Result<Link> {
        let deadline = tokio::time::Instant::now() + limit;
        let address = incoming.remote_address();
        let connection = tokio::time::timeout_at(deadline, incoming)
            .await
            .map_err(|_| LinkError::Accept(format!("authentication timed out at {address}")))?
            .map_err(|error| LinkError::Accept(format!("peer at {address}: {error}")))?;
        let certificates = connection
            .peer_identity()
            .and_then(|identity| identity.downcast::<Vec<CertificateDer<'static>>>().ok())
            .ok_or_else(|| LinkError::Accept(format!("no certificate from peer at {address}")))?;
        let [certificate] = certificates.as_slice() else {
            return Err(LinkError::Accept(format!(
                "expected one certificate from peer at {address}"
            )));
        };
        let peer = tls::peer_id(certificate)
            .map_err(|error| LinkError::Accept(format!("peer at {address}: {error}")))?;
        let link = self.pool.register(peer, connection, false)?;
        match tokio::time::timeout_at(deadline, link.confirm()).await {
            Ok(Ok(())) => Ok(link),
            Ok(Err(error)) => {
                link.0.close(1, "authentication confirm failed");
                Err(LinkError::Accept(format!("peer at {address}: {error}")))
            }
            Err(_) => {
                link.0.close(1, "authentication confirm timed out");
                Err(LinkError::Accept(format!(
                    "authentication confirm timed out at {address}"
                )))
            }
        }
    }
}

impl Drop for LinkEndpoint {
    fn drop(&mut self) {
        self.endpoint.close(0u32.into(), b"endpoint closed");
    }
}

#[derive(Debug)]
struct LinkConnection {
    peer: NodeId,
    connection: Connection,
    outbound: bool,
    closed: OnceLock<&'static str>,
}

impl LinkConnection {
    fn close(&self, code: u32, reason: &'static str) {
        self.closed.get_or_init(|| reason);
        self.connection.close(code.into(), reason.as_bytes());
    }
}

#[derive(Clone, Debug)]
pub struct Link(Arc<LinkConnection>);

impl Link {
    pub fn peer(&self) -> NodeId {
        self.0.peer
    }

    pub fn remote_addr(&self) -> SocketAddr {
        self.0.connection.remote_address()
    }

    pub fn is_open(&self) -> bool {
        self.0.connection.close_reason().is_none()
    }

    #[cfg(test)]
    pub(crate) fn raw_connection(&self) -> &Connection {
        &self.0.connection
    }

    pub fn close(&self) {
        self.0.close(0, "closed by local node");
    }

    pub async fn closed(&self) -> LinkError {
        self.error("link closed", self.0.connection.closed().await)
    }

    fn error(&self, action: &'static str, cause: impl Display) -> LinkError {
        if let Some(reason) = self.0.closed.get() {
            return LinkError::peer(self.peer(), action, reason);
        }
        if let Some(reason) = self.0.connection.close_reason() {
            return LinkError::peer(self.peer(), action, reason);
        }
        LinkError::peer(self.peer(), action, cause)
    }

    fn check_open(&self) -> Result<()> {
        if let Some(reason) = self.0.connection.close_reason() {
            return Err(self.error("link closed", reason));
        }
        Ok(())
    }

    async fn confirm(&self) -> Result<()> {
        let mut accepted = self
            .0
            .connection
            .open_uni()
            .await
            .map_err(|cause| self.error("confirming authentication", cause))?;
        accepted
            .finish()
            .map_err(|cause| self.error("confirming authentication", cause))
    }

    pub async fn request(&self, message: &Message) -> Result<Message> {
        self.check_open()?;
        let (send, receive) = self
            .0
            .connection
            .open_bi()
            .await
            .map_err(|cause| self.error("opening request", cause))?;
        SendGuard::new(send)
            .send(message)
            .await
            .map_err(|cause| self.error("sending request", cause))?;
        let message = wire::receive(receive)
            .await
            .map_err(|cause| self.error("receiving reply", cause))?;
        self.check_open()?;
        Ok(message)
    }

    pub async fn accept_stream(&self) -> Result<IncomingRequest> {
        let (send, receive) = self
            .0
            .connection
            .accept_bi()
            .await
            .map_err(|cause| self.error("accepting request", cause))?;
        Ok(IncomingRequest {
            link: self.clone(),
            send: SendGuard::new(send),
            receive,
        })
    }

    pub async fn accept_request(&self) -> Result<(Message, Reply)> {
        self.accept_stream().await?.receive().await
    }

    pub async fn profile(&self, message_sizes: &[usize]) -> Result<LinkProfile> {
        for &size in message_sizes {
            if size == 0 || size > MAX_MESSAGE_BYTES - wire::HEADER_BYTES {
                return Err(self.error(
                    "profiling link",
                    format!("invalid probe payload size {size}"),
                ));
            }
        }

        let round_trip = self.measure_ping(Vec::new()).await?;
        let mut transfers = Vec::with_capacity(message_sizes.len());
        for &payload_bytes in message_sizes {
            let elapsed = self.measure_ping(vec![0xa5; payload_bytes]).await?;
            transfers.push(TransferProfile {
                payload_bytes,
                elapsed,
                round_trip_bytes_per_second: (2 * payload_bytes) as f64 / elapsed.as_secs_f64(),
            });
        }
        Ok(LinkProfile {
            round_trip,
            transfers,
        })
    }

    async fn measure_ping(&self, payload: Vec<u8>) -> Result<Duration> {
        let ping = Message::Ping(payload);
        let start = Instant::now();
        let reply = self.request(&ping).await?;
        let elapsed = start.elapsed().max(Duration::from_nanos(1));
        match (&ping, reply) {
            (Message::Ping(sent), Message::Pong(received)) if *sent == received => Ok(elapsed),
            (_, Message::Error(message)) => Err(self.error("profiling link", message)),
            _ => Err(self.error(
                "profiling link",
                "expected pong with the original ping payload",
            )),
        }
    }
}

struct SendGuard {
    stream: SendStream,
    finished: bool,
}

impl SendGuard {
    fn new(stream: SendStream) -> Self {
        Self {
            stream,
            finished: false,
        }
    }

    async fn send(mut self, message: &Message) -> std::result::Result<(), String> {
        wire::send(&mut self.stream, message).await?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for SendGuard {
    fn drop(&mut self) {
        if !self.finished {
            match self.stream.reset(0u32.into()) {
                Ok(()) | Err(quinn::ClosedStream { .. }) => {}
            }
        }
    }
}

pub struct IncomingRequest {
    link: Link,
    send: SendGuard,
    receive: RecvStream,
}

impl IncomingRequest {
    pub async fn receive(self) -> Result<(Message, Reply)> {
        let message = wire::receive(self.receive)
            .await
            .map_err(|cause| self.link.error("receiving request", cause))?;
        self.link.check_open()?;
        Ok((
            message,
            Reply {
                link: self.link,
                send: self.send,
            },
        ))
    }
}

pub struct Reply {
    link: Link,
    send: SendGuard,
}

impl Reply {
    pub async fn send(self, message: &Message) -> Result<()> {
        self.link.check_open()?;
        self.send
            .send(message)
            .await
            .map_err(|cause| self.link.error("sending reply", cause))
    }
}

#[derive(Clone, Debug)]
pub struct LinkProfile {
    pub round_trip: Duration,
    pub transfers: Vec<TransferProfile>,
}

#[derive(Clone, Debug)]
pub struct TransferProfile {
    pub payload_bytes: usize,
    pub elapsed: Duration,
    pub round_trip_bytes_per_second: f64,
}

#[cfg(test)]
mod tests;
