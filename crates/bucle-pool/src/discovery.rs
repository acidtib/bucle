use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use mdns_sd::{
    DaemonEvent, Receiver, RecvTimeoutError, ResolvedService, ScopedIp, ServiceDaemon,
    ServiceEvent, ServiceInfo,
};
use tokio::sync::mpsc;

use crate::{NodeId, PoolError, PoolId, Result, validate_link_addr};

pub const SERVICE_TYPE: &str = "_bucle-pool._udp.local.";
pub const POOL_KEY: &str = "pool";
pub const NODE_KEY: &str = "node";
pub const PORT_KEY: &str = "port";

const MAX_PROPERTIES: usize = 8;
const MAX_KEY_BYTES: usize = 16;
const MAX_VALUE_BYTES: usize = 128;
const MAX_PROPERTY_BYTES: usize = 512;
const MAX_ADDRESSES: usize = 16;
const MAX_NAME_BYTES: usize = 255;
const WORKER_POLL: Duration = Duration::from_millis(200);

type Warn = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Record {
    pub pool: PoolId,
    pub node: NodeId,
    pub addr: SocketAddr,
}

#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    #[error(transparent)]
    Pool(#[from] PoolError),
    #[error("mDNS record name exceeds 255 bytes")]
    NameTooLong,
    #[error("mDNS record does not end with the Bucle pool service type")]
    WrongService,
    #[error("mDNS record has more than 8 properties")]
    TooManyProperties,
    #[error("mDNS record property name is empty or too long")]
    PropertyName,
    #[error("mDNS record property value is too long")]
    PropertyValueTooLong,
    #[error("mDNS record properties exceed 512 bytes")]
    PropertiesTooLong,
    #[error("mDNS record property value is not UTF-8")]
    PropertyValue,
    #[error("mDNS record property {0} has no value")]
    MissingValue(&'static str),
    #[error("mDNS record repeats the {0} property")]
    DuplicateProperty(&'static str),
    #[error("mDNS record lacks the {0} property")]
    MissingProperty(&'static str),
    #[error("mDNS record port is invalid")]
    InvalidPort,
    #[error("mDNS record port does not match the service port")]
    PortMismatch,
    #[error("mDNS record has no usable address")]
    NoAddress,
    #[error("mDNS record has more than 16 addresses")]
    TooManyAddresses,
}

pub fn encode_record(
    pool: PoolId,
    node: NodeId,
    addr: SocketAddr,
) -> Result<Vec<(&'static str, String)>> {
    validate_link_addr(addr)?;
    Ok(vec![
        (POOL_KEY, pool.to_string()),
        (NODE_KEY, node.to_string()),
        (PORT_KEY, addr.port().to_string()),
    ])
}

pub fn parse_record(
    expected_pool: PoolId,
    fullname: &str,
    port: u16,
    addresses: &[IpAddr],
    properties: &[(&str, Option<&[u8]>)],
) -> std::result::Result<Record, RecordError> {
    if fullname.len() > MAX_NAME_BYTES {
        return Err(RecordError::NameTooLong);
    }
    if !matches_service(fullname) {
        return Err(RecordError::WrongService);
    }
    if properties.len() > MAX_PROPERTIES {
        return Err(RecordError::TooManyProperties);
    }
    let mut pool_value = None;
    let mut node_value = None;
    let mut port_value = None;
    let mut total = 0;
    for &(key, value) in properties {
        if key.is_empty() || key.len() > MAX_KEY_BYTES {
            return Err(RecordError::PropertyName);
        }
        let value_len = match value {
            Some(value) => value.len(),
            None => 0,
        };
        if value_len > MAX_VALUE_BYTES {
            return Err(RecordError::PropertyValueTooLong);
        }
        total += key.len() + value_len + 1;
        if total > MAX_PROPERTY_BYTES {
            return Err(RecordError::PropertiesTooLong);
        }
        let (slot, name) = if key.eq_ignore_ascii_case(POOL_KEY) {
            (&mut pool_value, POOL_KEY)
        } else if key.eq_ignore_ascii_case(NODE_KEY) {
            (&mut node_value, NODE_KEY)
        } else if key.eq_ignore_ascii_case(PORT_KEY) {
            (&mut port_value, PORT_KEY)
        } else {
            continue;
        };
        if slot.is_some() {
            return Err(RecordError::DuplicateProperty(name));
        }
        *slot = Some(value.ok_or(RecordError::MissingValue(name))?);
    }
    let found: PoolId = text(pool_value, POOL_KEY)?.parse()?;
    if found != expected_pool {
        return Err(PoolError::WrongPool {
            expected: expected_pool,
            found,
        }
        .into());
    }
    let node: NodeId = text(node_value, NODE_KEY)?.parse()?;
    let advertised: u16 = text(port_value, PORT_KEY)?
        .parse()
        .map_err(|_| RecordError::InvalidPort)?;
    if advertised == 0 || port == 0 {
        return Err(RecordError::InvalidPort);
    }
    if advertised != port {
        return Err(RecordError::PortMismatch);
    }
    if addresses.len() > MAX_ADDRESSES {
        return Err(RecordError::TooManyAddresses);
    }
    let mut candidates = Vec::with_capacity(addresses.len());
    for &ip in addresses {
        let addr = SocketAddr::new(ip.to_canonical(), port);
        validate_link_addr(addr)?;
        candidates.push(addr);
    }
    candidates.sort_unstable_by_key(|addr| (addr.ip().is_loopback(), addr.is_ipv6(), *addr));
    let addr = candidates.first().copied().ok_or(RecordError::NoAddress)?;
    Ok(Record {
        pool: found,
        node,
        addr,
    })
}

fn matches_service(fullname: &str) -> bool {
    let bytes = fullname.as_bytes();
    let suffix = SERVICE_TYPE.as_bytes();
    match bytes.len().checked_sub(suffix.len()) {
        Some(start) if start > 0 => bytes
            .get(start..)
            .is_some_and(|found| found.eq_ignore_ascii_case(suffix)),
        _ => false,
    }
}

fn text<'a>(
    value: Option<&'a [u8]>,
    name: &'static str,
) -> std::result::Result<&'a str, RecordError> {
    let value = value.ok_or(RecordError::MissingProperty(name))?;
    std::str::from_utf8(value).map_err(|_| RecordError::PropertyValue)
}

pub struct Discovery {
    daemon: ServiceDaemon,
    warn: Warn,
}

impl Discovery {
    pub fn shutdown(self) {
        if let Err(error) = self.daemon.shutdown() {
            self.warn.as_ref()(format!("mDNS discovery did not stop cleanly: {error}"));
        }
    }
}

pub fn start(
    pool: PoolId,
    node: NodeId,
    addr: SocketAddr,
    warn: impl Fn(String) + Send + Sync + 'static,
) -> Result<(Discovery, mpsc::UnboundedReceiver<Record>)> {
    let properties = encode_record(pool, node, addr)?;
    let warn: Warn = Arc::new(warn);
    let daemon = ServiceDaemon::new().map_err(discovery_error)?;
    let (instance, host) = service_names(node);
    let service = match ServiceInfo::new(
        SERVICE_TYPE,
        &instance,
        &host,
        addr.ip(),
        addr.port(),
        &properties[..],
    ) {
        Ok(service) => service,
        Err(error) => {
            stop(&daemon, &warn);
            return Err(discovery_error(error));
        }
    };
    if let Err(error) = daemon.register(service) {
        stop(&daemon, &warn);
        return Err(discovery_error(error));
    }
    let events = match daemon.browse(SERVICE_TYPE) {
        Ok(events) => events,
        Err(error) => {
            stop(&daemon, &warn);
            return Err(discovery_error(error));
        }
    };
    let monitor = match daemon.monitor() {
        Ok(monitor) => monitor,
        Err(error) => {
            stop(&daemon, &warn);
            return Err(discovery_error(error));
        }
    };
    let (send, receive) = mpsc::unbounded_channel();
    let worker_warn = warn.clone();
    let worker = std::thread::Builder::new()
        .name("bucle-mdns".into())
        .spawn(move || drive(pool, events, monitor, send, worker_warn));
    if let Err(error) = worker {
        stop(&daemon, &warn);
        return Err(PoolError::Discovery(error.to_string()));
    }
    Ok((Discovery { daemon, warn }, receive))
}

fn stop(daemon: &ServiceDaemon, warn: &Warn) {
    if let Err(error) = daemon.shutdown() {
        warn.as_ref()(format!("mDNS discovery did not stop cleanly: {error}"));
    }
}

fn discovery_error(error: mdns_sd::Error) -> PoolError {
    PoolError::Discovery(error.to_string())
}

fn service_names(node: NodeId) -> (String, String) {
    let text = node.to_string();
    let instance = format!("bucle-{}", text.chars().take(32).collect::<String>());
    let host = format!("{instance}.local.");
    (instance, host)
}

fn drive(
    pool: PoolId,
    events: Receiver<ServiceEvent>,
    monitor: Receiver<DaemonEvent>,
    records: mpsc::UnboundedSender<Record>,
    warn: Warn,
) {
    let mut warned = false;
    loop {
        while let Ok(event) = monitor.try_recv() {
            if !warned && let DaemonEvent::Error(error) = event {
                warn.as_ref()(format!("mDNS discovery warning: {error}"));
                warned = true;
            }
        }
        match events.recv_timeout(WORKER_POLL) {
            Ok(ServiceEvent::ServiceResolved(service)) => {
                if let Ok(record) = record_from_resolved(pool, &service)
                    && records.send(record).is_err()
                {
                    break;
                }
            }
            Ok(_) => {}
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn record_from_resolved(
    pool: PoolId,
    service: &ResolvedService,
) -> std::result::Result<Record, RecordError> {
    let properties = service
        .get_properties()
        .iter()
        .map(|property| (property.key(), property.val()))
        .collect::<Vec<_>>();
    let addresses = service
        .get_addresses()
        .iter()
        .map(ScopedIp::to_ip_addr)
        .collect::<Vec<_>>();
    parse_record(
        pool,
        service.get_fullname(),
        service.get_port(),
        &addresses,
        &properties,
    )
}

#[cfg(test)]
mod tests;
