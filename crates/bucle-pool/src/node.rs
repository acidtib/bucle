use std::collections::{BTreeMap, btree_map::Entry};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, watch};
use tokio::task::{AbortHandle, JoinSet};
use tokio::time::{Instant, interval, sleep, timeout};

use crate::discovery;
use crate::link::{Link, LinkEndpoint, LinkError, LinkProfile, Message, Result};
use crate::{NodeId, VerifiedMembership};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const PROFILE_TIMEOUT: Duration = Duration::from_secs(4);
const PROBE_STREAM_TIMEOUT: Duration = Duration::from_secs(10);
const ONCE_WINDOW: Duration = Duration::from_secs(8);
const RETRY_INITIAL: Duration = Duration::from_millis(500);
const RETRY_LIMIT: Duration = Duration::from_secs(30);
const HINT_INTERVAL: Duration = Duration::from_secs(30);
const PROBES: [usize; 2] = [9 * 1024, 4 * 1024 * 1024];
const MAX_LINK_HANDSHAKES: usize = 32;

pub struct PeerStatus {
    pub node: NodeId,
    pub addr: Option<SocketAddr>,
    pub result: std::result::Result<LinkProfile, String>,
}

struct Peer {
    recorded_addr: Option<SocketAddr>,
    discovered_addr: Option<SocketAddr>,
    hint_after: Instant,
    dial: Option<AbortHandle>,
    link: Option<Link>,
    retry_at: Instant,
    backoff: Duration,
    status: PeerStatus,
}

impl Peer {
    fn new(node: NodeId, addr: Option<SocketAddr>) -> Self {
        Self {
            recorded_addr: addr,
            discovered_addr: None,
            hint_after: Instant::now(),
            dial: None,
            link: None,
            retry_at: Instant::now(),
            backoff: RETRY_INITIAL,
            status: PeerStatus {
                node,
                addr,
                result: Err(if addr.is_some() {
                    "connection pending".into()
                } else {
                    "no recorded link address".into()
                }),
            },
        }
    }

    fn failed(&mut self, addr: SocketAddr, error: String, once: bool) -> bool {
        self.retry_at = Instant::now() + self.backoff;
        self.backoff = (2 * self.backoff).min(RETRY_LIMIT);
        if once && self.status.result.is_ok() {
            return false;
        }
        let changed = self.status.addr != Some(addr)
            || !matches!(&self.status.result, Err(previous) if previous == &error);
        self.status.addr = Some(addr);
        self.status.result = Err(error);
        changed
    }

    fn cancel_dial(&mut self) {
        if let Some(dial) = self.dial.take() {
            dial.abort();
        }
    }
}

enum Event {
    Accepted(Link),
    Dialed {
        node: NodeId,
        addr: SocketAddr,
        result: std::result::Result<Link, String>,
    },
    Profiled {
        link: Link,
        result: std::result::Result<LinkProfile, String>,
    },
}

pub async fn run(
    endpoint: LinkEndpoint,
    local: NodeId,
    mut membership: watch::Receiver<VerifiedMembership>,
    mut hints: Option<mpsc::UnboundedReceiver<discovery::Record>>,
    once: bool,
    report: impl Fn(&PeerStatus),
) -> Result<()> {
    let endpoint = Arc::new(endpoint);
    let mut tasks = JoinSet::new();
    let (send, mut events) = mpsc::channel(64);
    tasks.spawn(accept_links(endpoint.clone(), send.clone()));
    let mut peers = BTreeMap::new();
    let initial = membership.borrow_and_update().clone();
    sync_peers(&endpoint, local, &initial, &mut peers, once, &report)?;
    let mut current = initial;
    let mut tick = interval(Duration::from_millis(100));
    let deadline = sleep(ONCE_WINDOW);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline, if once => break,
            Ok(()) = membership.changed() => {
                let updated = membership.borrow_and_update().clone();
                sync_peers(&endpoint, local, &updated, &mut peers, once, &report)?;
                current = updated;
            }
            record = next_record(&mut hints), if hints.is_some() => {
                match record {
                    Some(record) => {
                        apply_hint(&current, local, &mut peers, &record, Instant::now());
                    }
                    None => hints = None,
                }
            }
            Some(event) = events.recv() => {
                handle_event(event, &mut peers, &send, &mut tasks, once, &report);
            }
            Some(finished) = tasks.join_next(), if !tasks.is_empty() => {
                if let Err(error) = finished
                    && !error.is_cancelled()
                {
                    return Err(LinkError::Configuration(format!("pool node task failed: {error}")));
                }
            }
            _ = tick.tick() => {
                for (&node, peer) in &mut peers {
                    if peer.link.as_ref().is_some_and(|link| !link.is_open())
                        && let Some(link) = peer.link.take()
                    {
                        let error = link.closed().await.to_string();
                        if peer.failed(link.remote_addr(), error, once) && !once {
                            report(&peer.status);
                        }
                    }
                    if let Some(addr) = dial_address(peer, Instant::now()) {
                        peer.dial = Some(tasks.spawn(dial(endpoint.clone(), send.clone(), node, addr)));
                    }
                }
            }
        }
    }
    for peer in peers.values() {
        report(&peer.status);
    }
    Ok(())
}

fn sync_peers(
    endpoint: &LinkEndpoint,
    local: NodeId,
    membership: &VerifiedMembership,
    peers: &mut BTreeMap<NodeId, Peer>,
    once: bool,
    report: &impl Fn(&PeerStatus),
) -> Result<()> {
    endpoint.apply_membership(membership.signed())?;
    membership.authorize(&local)?;
    peers.retain(|node, peer| {
        if membership.member(node).is_some() {
            return true;
        }
        peer.cancel_dial();
        if !once {
            peer.status.result = Err("membership revoked".into());
            report(&peer.status);
        }
        false
    });
    for member in &membership.membership().members {
        if member.node == local {
            continue;
        }
        match peers.entry(member.node) {
            Entry::Vacant(entry) => {
                let peer = entry.insert(Peer::new(member.node, member.link_addr));
                if !once && member.link_addr.is_none() {
                    report(&peer.status);
                }
            }
            Entry::Occupied(mut entry) => {
                let peer = entry.get_mut();
                if peer.recorded_addr != member.link_addr {
                    peer.recorded_addr = member.link_addr;
                    if peer.recorded_addr.is_some() {
                        peer.discovered_addr = None;
                    }
                    peer.retry_at = Instant::now();
                    peer.backoff = RETRY_INITIAL;
                }
            }
        }
    }
    Ok(())
}

async fn next_record(
    hints: &mut Option<mpsc::UnboundedReceiver<discovery::Record>>,
) -> Option<discovery::Record> {
    match hints {
        Some(receiver) => receiver.recv().await,
        None => std::future::pending().await,
    }
}

fn apply_hint(
    membership: &VerifiedMembership,
    local: NodeId,
    peers: &mut BTreeMap<NodeId, Peer>,
    record: &discovery::Record,
    now: Instant,
) -> bool {
    if record.pool != membership.membership().pool
        || record.node == local
        || membership.member(&record.node).is_none()
    {
        return false;
    }
    let Some(peer) = peers.get_mut(&record.node) else {
        return false;
    };
    if peer.recorded_addr.is_some()
        || peer.discovered_addr == Some(record.addr)
        || now < peer.hint_after
    {
        return false;
    }
    peer.discovered_addr = Some(record.addr);
    peer.hint_after = now + HINT_INTERVAL;
    true
}

fn dial_address(peer: &Peer, now: Instant) -> Option<SocketAddr> {
    if peer.link.is_some() || peer.dial.is_some() || now < peer.retry_at {
        return None;
    }
    preferred_addr(peer.recorded_addr, peer.discovered_addr)
}

fn preferred_addr(
    recorded: Option<SocketAddr>,
    discovered: Option<SocketAddr>,
) -> Option<SocketAddr> {
    recorded.or(discovered)
}

async fn dial(
    endpoint: Arc<LinkEndpoint>,
    send: mpsc::Sender<Event>,
    node: NodeId,
    addr: SocketAddr,
) {
    let result = match timeout(CONNECT_TIMEOUT, endpoint.connect(addr, node)).await {
        Ok(result) => result.map_err(|error| error.to_string()),
        Err(_) => Err("connection timed out".into()),
    };
    if let Err(error) = send.send(Event::Dialed { node, addr, result }).await
        && let Event::Dialed {
            result: Ok(link), ..
        } = error.0
    {
        link.close();
    }
}

async fn accept_links(endpoint: Arc<LinkEndpoint>, send: mpsc::Sender<Event>) {
    let mut handshakes = JoinSet::new();
    loop {
        tokio::select! {
            incoming = endpoint.accept_incoming() => {
                let incoming = match incoming {
                    Ok(incoming) => incoming,
                    Err(_) => break,
                };
                if handshakes.len() >= MAX_LINK_HANDSHAKES {
                    incoming.refuse();
                    continue;
                }
                let endpoint = endpoint.clone();
                handshakes.spawn(async move { endpoint.finish_accept(incoming).await });
            }
            Some(finished) = handshakes.join_next(), if !handshakes.is_empty() => {
                if let Ok(Ok(link)) = finished
                    && send.send(Event::Accepted(link.clone())).await.is_err()
                {
                    link.close();
                    break;
                }
            }
        }
    }
    handshakes.abort_all();
}

fn handle_event(
    event: Event,
    peers: &mut BTreeMap<NodeId, Peer>,
    send: &mpsc::Sender<Event>,
    tasks: &mut JoinSet<()>,
    once: bool,
    report: &impl Fn(&PeerStatus),
) {
    let link = match event {
        Event::Accepted(link) => link,
        Event::Dialed { node, addr, result } => {
            let Some(peer) = peers.get_mut(&node) else {
                return;
            };
            peer.dial = None;
            match result {
                Ok(link) => link,
                Err(error) => {
                    if peer.link.is_none() && peer.failed(addr, error, once) && !once {
                        report(&peer.status);
                    }
                    return;
                }
            }
        }
        Event::Profiled { link, result } => {
            if let Some(peer) = peers.get_mut(&link.peer())
                && link.is_open()
            {
                let addr = link.remote_addr();
                let changed = match result {
                    Ok(profile) => {
                        peer.backoff = RETRY_INITIAL;
                        peer.status.addr = Some(addr);
                        peer.status.result = Ok(profile);
                        true
                    }
                    Err(error) => {
                        link.close();
                        peer.link = None;
                        peer.failed(addr, error, once)
                    }
                };
                if changed && !once {
                    report(&peer.status);
                }
            }
            return;
        }
    };
    if let Some(peer) = peers.get_mut(&link.peer())
        && link.is_open()
    {
        peer.link = Some(link.clone());
        tasks.spawn(serve_link(link, send.clone()));
    }
}

async fn serve_link(link: Link, send: mpsc::Sender<Event>) {
    let profile = async {
        let result = match timeout(PROFILE_TIMEOUT, link.profile(&PROBES)).await {
            Ok(result) => result.map_err(|error| error.to_string()),
            Err(_) => Err("link profile timed out".into()),
        };
        send.send(Event::Profiled {
            link: link.clone(),
            result,
        })
        .await
    };
    let respond = respond_to_probes(&link);
    tokio::pin!(respond);
    let result = tokio::select! {
        result = &mut respond => result,
        sent = profile => {
            if sent.is_err() {
                return;
            }
            respond.await
        }
    };
    if result.is_err() && link.is_open() {
        link.close();
    }
}

async fn respond_to_probes(link: &Link) -> Result<()> {
    respond_to_probes_within(link, PROBE_STREAM_TIMEOUT).await
}

async fn respond_to_probes_within(link: &Link, limit: Duration) -> Result<()> {
    let mut streams = JoinSet::new();
    loop {
        tokio::select! {
            biased;
            Some(finished) = streams.join_next(), if !streams.is_empty() => {
                match finished {
                    Ok(result) => result?,
                    Err(error) if error.is_cancelled() => {}
                    Err(error) => {
                        return Err(LinkError::Configuration(format!(
                            "pool probe task failed: {error}"
                        )));
                    }
                }
            }
            accepted = link.accept_stream() => {
                let request = accepted?;
                streams.spawn(async move {
                    let respond = async {
                        let (message, reply) = request.receive().await?;
                        let response = match message {
                            Message::Ping(bytes) => Message::Pong(bytes),
                            _ => Message::Error("pool node only answers link probes".into()),
                        };
                        reply.send(&response).await
                    };
                    match timeout(limit, respond).await {
                        Ok(result) => result,
                        Err(_) => Ok(()),
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod tests;
