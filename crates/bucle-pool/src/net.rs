//! Blocking TCP enrollment and membership fetch. Only token proofs travel on the wire.

use std::borrow::Cow;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::identity::encode_hex;
use crate::{
    ConnectProof, Device, JoinRequest, JoinToken, NodeIdentity, Nonce, PoolDir, PoolError, PoolId,
    Result, SignedMembership, VerifiedMembership, generate_nonce, json,
};

const LINE_LIMIT: usize = 64 * 1024;
const REFUSAL: &str = "request refused";
const TIMEOUT: Duration = Duration::from_secs(10);
const MAX_ACTIVE_CONNECTIONS: usize = 32;
const ACCEPT_RETRY: Duration = Duration::from_millis(50);
#[cfg(unix)]
const ENFILE: i32 = 23;
#[cfg(unix)]
const EMFILE: i32 = 24;

#[derive(Deserialize, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
enum Message<'a> {
    HelloJoin,
    HelloConnect,
    HelloLinkAddress,
    Challenge {
        nonce: Nonce,
    },
    Join(JoinRequest),
    Connect {
        proof: ConnectProof,
    },
    LinkAddress {
        proof: ConnectProof,
        addr: SocketAddr,
    },
    Membership(Cow<'a, SignedMembership>),
    Refused {
        reason: String,
    },
}

pub(crate) fn check_membership_size(membership: &SignedMembership) -> Result<()> {
    encode_line(&Message::Membership(Cow::Borrowed(membership))).map(drop)
}

/// Serve one request per connection and report its outcome through `on_event`.
pub fn serve(listener: TcpListener, dir: PoolDir, on_event: impl Fn(&str) + Sync) -> Result<()> {
    serve_until(listener, dir, &AtomicBool::new(false), on_event)
}

/// Stop accepting when `shutdown` is set, then wait for active connections to finish.
/// Connect once after setting the flag to wake a blocking listener.
pub fn serve_until(
    listener: TcpListener,
    dir: PoolDir,
    shutdown: &AtomicBool,
    on_event: impl Fn(&str) + Sync,
) -> Result<()> {
    serve_with(
        listener,
        dir,
        shutdown,
        on_event,
        MAX_ACTIVE_CONNECTIONS,
        |listener: &TcpListener| listener.accept(),
    )
}

pub(crate) fn serve_with(
    listener: TcpListener,
    dir: PoolDir,
    shutdown: &AtomicBool,
    on_event: impl Fn(&str) + Sync,
    max_connections: usize,
    mut accept: impl FnMut(&TcpListener) -> io::Result<(TcpStream, SocketAddr)>,
) -> Result<()> {
    thread::scope(|scope| {
        let active = Arc::new(AtomicUsize::new(0));
        while !shutdown.load(Ordering::Acquire) {
            let (stream, peer) = match accept(&listener) {
                Ok(connection) => connection,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if retry_accept(&error) => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    thread::sleep(ACCEPT_RETRY);
                    continue;
                }
                Err(source) => return Err(network("accept pool connection", source)),
            };
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            if active.load(Ordering::Acquire) >= max_connections {
                on_event(&format!(
                    "refused {peer}: too many pending pool connections"
                ));
                continue;
            }
            active.fetch_add(1, Ordering::AcqRel);
            let worker_active = active.clone();
            let dir = &dir;
            let on_event = &on_event;
            let spawned = thread::Builder::new()
                .name("pool-connection".into())
                .spawn_scoped(scope, move || {
                    let _active = ActiveConnection(worker_active);
                    let mut wire = Wire::new(stream, TIMEOUT);
                    match handle(&mut wire, dir) {
                        Ok((signed, event)) => {
                            if let Err(error) = wire.send(&Message::Membership(Cow::Owned(signed)))
                            {
                                on_event(&format!("{event} (could not send membership: {error})"));
                            } else {
                                on_event(&event);
                            }
                        }
                        Err(error) => {
                            // A parse error can quote part of the untrusted input.
                            let mut reason = error.to_string();
                            reason.truncate(reason.floor_char_boundary(4096));
                            let event = format!("refused {peer}: {}", reason.escape_debug());
                            let refusal = Message::Refused {
                                reason: REFUSAL.to_owned(),
                            };
                            if let Err(error) = wire.send(&refusal) {
                                on_event(&format!("{event} (could not send refusal: {error})"));
                            } else {
                                on_event(&event);
                            }
                        }
                    }
                });
            if let Err(source) = spawned {
                active.fetch_sub(1, Ordering::AcqRel);
                on_event(&format!(
                    "refused {peer}: could not start pool connection thread: {source}"
                ));
            }
        }
        Ok(())
    })
}

struct ActiveConnection(Arc<AtomicUsize>);

impl Drop for ActiveConnection {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn retry_accept(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock
            | io::ErrorKind::TimedOut
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
    ) || out_of_descriptors(error)
}

#[cfg(unix)]
fn out_of_descriptors(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(ENFILE | EMFILE))
}

#[cfg(windows)]
fn out_of_descriptors(error: &io::Error) -> bool {
    error.raw_os_error() == Some(10024)
}

#[cfg(not(any(unix, windows)))]
fn out_of_descriptors(_: &io::Error) -> bool {
    false
}

fn handle(wire: &mut Wire, dir: &PoolDir) -> Result<(SignedMembership, String)> {
    let hello = match wire.receive()? {
        hello @ (Message::HelloJoin | Message::HelloConnect | Message::HelloLinkAddress) => hello,
        _ => return Err(PoolError::Protocol("a join or connect hello")),
    };
    let nonce = generate_nonce()?;
    wire.send(&Message::Challenge { nonce })?;
    let request = wire.receive()?;
    let _lock = dir.lock_owner()?;
    let mut owner = dir.load_owner()?.ok_or(PoolError::NotOwner)?;
    match (hello, request) {
        (Message::HelloJoin, Message::Join(request)) => {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| PoolError::Clock)?
                .as_secs();
            let (signed, node) = owner.admit_with_node(&request, &nonce, now)?;
            dir.save_owner(&owner)?;
            let generation = owner.membership().membership().generation;
            Ok((
                signed,
                format!("admitted node {node} (generation {generation})"),
            ))
        }
        (Message::HelloConnect, Message::Connect { proof }) => {
            let held = owner.membership();
            let member = held.authorize_connect(&proof, &nonce)?;
            let generation = held.membership().generation;
            let event = format!("served node {} (generation {generation})", member.node);
            Ok((held.signed().clone(), event))
        }
        (Message::HelloLinkAddress, Message::LinkAddress { proof, addr }) => {
            let pool = owner.membership().membership().pool;
            if !proof.node.verify_signature(
                &link_address_message(pool, &nonce, proof.node, addr),
                &proof.signature,
            ) {
                return Err(PoolError::ConnectSignature);
            }
            if owner.record_link_addr(proof.node, addr)? {
                dir.save_owner(&owner)?;
            }
            Ok((
                owner.membership().signed().clone(),
                format!("served link address for node {} at {addr}", proof.node),
            ))
        }
        _ => Err(PoolError::Protocol("a proof matching the hello")),
    }
}

fn link_address_message(
    pool: PoolId,
    nonce: &Nonce,
    node: crate::NodeId,
    addr: SocketAddr,
) -> Vec<u8> {
    [
        b"bucle-link-address-v1\0".as_slice(),
        pool.as_bytes(),
        nonce,
        node.as_bytes(),
        addr.to_string().as_bytes(),
    ]
    .concat()
}

pub fn publish_link_addr(
    owner_addr: &str,
    node: &NodeIdentity,
    held: &VerifiedMembership,
    addr: SocketAddr,
    timeout: Duration,
) -> Result<VerifiedMembership> {
    let mut wire = Wire::connect(owner_addr, timeout)?;
    let nonce = wire.challenge(&Message::HelloLinkAddress)?;
    let proof = ConnectProof {
        node: node.id(),
        signature: encode_hex(&node.sign(&link_address_message(
            held.membership().pool,
            &nonce,
            node.id(),
            addr,
        ))),
    };
    let signed = wire.membership(&Message::LinkAddress { proof, addr })?;
    let updated = held.accept_update(&signed)?;
    if updated.authorize(&node.id())?.link_addr != Some(addr) {
        return Err(PoolError::Protocol(
            "membership with the published link address",
        ));
    }
    Ok(updated)
}

pub fn join(
    token: &JoinToken,
    node: &NodeIdentity,
    name: impl Into<String>,
    devices: Vec<Device>,
) -> Result<VerifiedMembership> {
    let mut wire = Wire::connect(&token.addr, TIMEOUT)?;
    let nonce = wire.challenge(&Message::HelloJoin)?;
    let request = JoinRequest::new(token, nonce, node, name, devices)?;
    let signed = wire.membership(&Message::Join(request))?;
    let verified = signed.verify_pinned(token.pool, token.owner)?;
    verified.authorize(&node.id())?;
    Ok(verified)
}

pub fn fetch(
    addr: &str,
    node: &NodeIdentity,
    held: &VerifiedMembership,
) -> Result<VerifiedMembership> {
    fetch_with_timeout(addr, node, held, TIMEOUT)
}

/// Fetch with a shorter timeout for interactive status checks.
pub fn fetch_with_timeout(
    addr: &str,
    node: &NodeIdentity,
    held: &VerifiedMembership,
    timeout: Duration,
) -> Result<VerifiedMembership> {
    let mut wire = Wire::connect(addr, timeout)?;
    let nonce = wire.challenge(&Message::HelloConnect)?;
    let proof = node.connect_proof(held.membership().pool, &nonce);
    let signed = wire.membership(&Message::Connect { proof })?;
    let updated = held.accept_update(&signed)?;
    updated.authorize(&node.id())?;
    Ok(updated)
}

struct Wire {
    reader: BufReader<TcpStream>,
    timeout: Duration,
    request_start: Option<Instant>,
}

impl Wire {
    fn new(stream: TcpStream, timeout: Duration) -> Self {
        Self {
            reader: BufReader::new(stream),
            timeout,
            request_start: None,
        }
    }

    fn connect(addr: &str, timeout: Duration) -> Result<Self> {
        const ACTION: &str = "connect to pool owner";
        let start = Instant::now();
        let addrs = resolve(addr, time_left(start, timeout, ACTION)?)?;
        let mut error = io::Error::new(io::ErrorKind::AddrNotAvailable, "no addresses resolved");
        for addr in addrs {
            let budget = time_left(start, timeout, ACTION)?;
            match TcpStream::connect_timeout(&addr, budget) {
                Ok(stream) => {
                    let mut wire = Self::new(stream, timeout);
                    wire.request_start = Some(start);
                    return Ok(wire);
                }
                Err(source) => error = source,
            }
        }
        Err(network(ACTION, error))
    }

    fn send(&mut self, message: &impl Serialize) -> Result<()> {
        const ACTION: &str = "write pool message";
        let bytes = encode_line(message)?;
        let stream = self.reader.get_mut();
        let start = self.request_start.unwrap_or_else(Instant::now);
        let mut pending = bytes.as_slice();
        while !pending.is_empty() {
            stream
                .set_write_timeout(Some(time_left(start, self.timeout, ACTION)?))
                .map_err(|source| network(ACTION, source))?;
            match stream.write(pending) {
                Ok(0) => return Err(network(ACTION, io::ErrorKind::WriteZero.into())),
                Ok(written) => {
                    pending = pending
                        .get(written..)
                        .ok_or_else(|| network(ACTION, io::ErrorKind::InvalidData.into()))?;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(source) => return Err(network(ACTION, source)),
            }
        }
        Ok(())
    }

    fn receive(&mut self) -> Result<Message<'static>> {
        const ACTION: &str = "read pool message";
        let mut line = Vec::new();
        let start = self.request_start.unwrap_or_else(Instant::now);
        loop {
            self.reader
                .get_ref()
                .set_read_timeout(Some(time_left(start, self.timeout, ACTION)?))
                .map_err(|source| network(ACTION, source))?;
            let buf = match self.reader.fill_buf() {
                Ok(buf) => buf,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(source) => return Err(network(ACTION, source)),
            };
            if buf.is_empty() {
                if line.is_empty() {
                    return Err(network(ACTION, io::ErrorKind::UnexpectedEof.into()));
                }
                return Err(PoolError::Protocol("a newline-terminated JSON message"));
            }
            let end = buf.iter().position(|&byte| byte == b'\n');
            let len = end.map_or(buf.len(), |index| index + 1);
            if line.len() + len > LINE_LIMIT {
                return Err(PoolError::LineTooLong);
            }
            line.extend(buf.iter().take(len));
            self.reader.consume(len);
            if end.is_some() {
                return json(serde_json::from_slice(&line), "pool message");
            }
            if line.len() == LINE_LIMIT {
                return Err(PoolError::LineTooLong);
            }
        }
    }

    fn response(&mut self, message: &Message<'_>) -> Result<Message<'static>> {
        self.send(message)?;
        match self.receive()? {
            Message::Refused { reason } => Err(PoolError::Refused { reason }),
            message => Ok(message),
        }
    }

    fn challenge(&mut self, hello: &Message<'_>) -> Result<Nonce> {
        match self.response(hello)? {
            Message::Challenge { nonce } => Ok(nonce),
            _ => Err(PoolError::Protocol("a challenge")),
        }
    }

    fn membership(&mut self, proof: &Message<'_>) -> Result<SignedMembership> {
        match self.response(proof)? {
            Message::Membership(signed) => Ok(signed.into_owned()),
            _ => Err(PoolError::Protocol("a signed membership")),
        }
    }
}

fn resolve(addr: &str, timeout: Duration) -> Result<Vec<SocketAddr>> {
    resolve_with(addr, timeout, |host| {
        host.to_socket_addrs().map(|addresses| addresses.collect())
    })
}

pub(crate) fn resolve_with(
    addr: &str,
    timeout: Duration,
    lookup: impl FnOnce(String) -> io::Result<Vec<SocketAddr>> + Send + 'static,
) -> Result<Vec<SocketAddr>> {
    const ACTION: &str = "connect to pool owner";
    if let Ok(addr) = addr.parse::<SocketAddr>() {
        return Ok(vec![addr]);
    }
    let (send, receive) = std::sync::mpsc::channel();
    let host = addr.to_owned();
    thread::Builder::new()
        .name("pool-resolve".into())
        .spawn(move || {
            send.send(lookup(host)).ok();
        })
        .map_err(|source| network(ACTION, source))?;
    match receive.recv_timeout(timeout) {
        Ok(Ok(addresses)) => Ok(addresses),
        Ok(Err(source)) => Err(network(ACTION, source)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            Err(network(ACTION, io::ErrorKind::TimedOut.into()))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(network(
            ACTION,
            io::Error::other("address resolution thread stopped"),
        )),
    }
}

fn encode_line(message: &impl Serialize) -> Result<Vec<u8>> {
    let mut bytes = json(serde_json::to_vec(message), "pool message")?;
    if bytes.len() >= LINE_LIMIT {
        return Err(PoolError::LineTooLong);
    }
    bytes.push(b'\n');
    Ok(bytes)
}

fn time_left(start: Instant, timeout: Duration, action: &'static str) -> Result<Duration> {
    match timeout.checked_sub(start.elapsed()) {
        Some(budget) if !budget.is_zero() => Ok(budget),
        _ => Err(network(action, io::ErrorKind::TimedOut.into())),
    }
}

fn network(action: &'static str, source: io::Error) -> PoolError {
    PoolError::Network { action, source }
}
