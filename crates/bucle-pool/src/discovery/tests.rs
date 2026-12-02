use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use super::*;
use crate::NodeIdentity;

fn inputs(addr: SocketAddr) -> (PoolId, NodeId, Vec<(&'static str, String)>) {
    let pool = PoolId::generate().unwrap();
    let node = NodeIdentity::generate().unwrap().id();
    let properties = encode_record(pool, node, addr).unwrap();
    (pool, node, properties)
}

fn text<'a>(properties: &'a [(&'static str, String)]) -> Vec<(&'a str, Option<&'a [u8]>)> {
    properties
        .iter()
        .map(|(key, value)| (*key, Some(value.as_bytes())))
        .collect()
}

fn fullname(node: NodeId) -> String {
    format!("{node}.{SERVICE_TYPE}")
}

fn set(properties: &mut [(&'static str, String)], key: &str, value: &str) {
    if let Some(property) = properties.iter_mut().find(|(name, _)| *name == key) {
        property.1 = value.to_owned();
    }
}

#[test]
fn record_round_trips_through_text_properties() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let record = parse_record(
        pool,
        &fullname(node),
        addr.port(),
        &[addr.ip()],
        &text(&properties),
    )
    .unwrap();
    assert_eq!(record, Record { pool, node, addr });
}

#[test]
fn record_rejects_another_pool() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (_pool, node, properties) = inputs(addr);
    let other = PoolId::generate().unwrap();
    assert!(matches!(
        parse_record(
            other,
            &fullname(node),
            addr.port(),
            &[addr.ip()],
            &text(&properties)
        ),
        Err(RecordError::Pool(PoolError::WrongPool { .. }))
    ));
}

#[test]
fn record_rejects_wrong_service_and_long_names() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, _, properties) = inputs(addr);
    assert!(matches!(
        parse_record(
            pool,
            "node._http._tcp.local.",
            addr.port(),
            &[addr.ip()],
            &text(&properties)
        ),
        Err(RecordError::WrongService)
    ));
    let long = format!("{}.{SERVICE_TYPE}", "a".repeat(240));
    assert!(matches!(
        parse_record(pool, &long, addr.port(), &[addr.ip()], &text(&properties)),
        Err(RecordError::NameTooLong)
    ));
}

#[test]
fn record_rejects_malformed_node_ids() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    for value in ["abc", "AABB", "z".repeat(64).as_str()] {
        let (pool, node, mut properties) = inputs(addr);
        set(&mut properties, NODE_KEY, value);
        assert!(matches!(
            parse_record(
                pool,
                &fullname(node),
                addr.port(),
                &[addr.ip()],
                &text(&properties)
            ),
            Err(RecordError::Pool(PoolError::InvalidHex("node ID")))
        ));
    }
}

#[test]
fn record_rejects_bad_ports() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let names = fullname(node);
    for value in ["0", "65536", "notaport", ""] {
        let mut changed = properties.clone();
        set(&mut changed, PORT_KEY, value);
        assert!(matches!(
            parse_record(pool, &names, addr.port(), &[addr.ip()], &text(&changed)),
            Err(RecordError::InvalidPort)
        ));
    }
    let mut changed = properties.clone();
    set(&mut changed, PORT_KEY, "7740");
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &text(&changed)),
        Err(RecordError::PortMismatch)
    ));
    let mut zero = properties.clone();
    set(&mut zero, PORT_KEY, "0");
    assert!(matches!(
        parse_record(pool, &names, 0, &[addr.ip()], &text(&zero)),
        Err(RecordError::InvalidPort)
    ));
}

#[test]
fn record_rejects_bad_addresses() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let names = fullname(node);
    let properties = text(&properties);
    let addresses: [IpAddr; 3] = [
        Ipv4Addr::UNSPECIFIED.into(),
        Ipv4Addr::BROADCAST.into(),
        Ipv4Addr::new(224, 0, 0, 1).into(),
    ];
    for ip in addresses {
        assert!(matches!(
            parse_record(pool, &names, addr.port(), &[ip], &properties),
            Err(RecordError::Pool(PoolError::InvalidLinkAddress(_)))
        ));
    }
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[], &properties),
        Err(RecordError::NoAddress)
    ));
    let many = vec![addr.ip(); MAX_ADDRESSES + 1];
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &many, &properties),
        Err(RecordError::TooManyAddresses)
    ));
}

#[test]
fn record_prefers_a_routable_address_over_loopback() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let record = parse_record(
        pool,
        &fullname(node),
        addr.port(),
        &[
            Ipv4Addr::LOCALHOST.into(),
            Ipv6Addr::LOCALHOST.into(),
            addr.ip(),
        ],
        &text(&properties),
    )
    .unwrap();
    assert_eq!(record.addr, addr);
}

#[test]
fn record_rejects_oversized_and_duplicate_properties() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let names = fullname(node);
    let mut too_many = text(&properties);
    for _ in 0..=MAX_PROPERTIES {
        too_many.push(("x", None));
    }
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &too_many),
        Err(RecordError::TooManyProperties)
    ));
    let key = "k".repeat(MAX_KEY_BYTES + 1);
    let long_key = text(&properties)
        .into_iter()
        .chain([(key.as_str(), Some(&b"v"[..]))])
        .collect::<Vec<_>>();
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &long_key),
        Err(RecordError::PropertyName)
    ));
    let value = "v".repeat(MAX_VALUE_BYTES + 1);
    let long_value = text(&properties)
        .into_iter()
        .chain([("x", Some(value.as_bytes()))])
        .collect::<Vec<_>>();
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &long_value),
        Err(RecordError::PropertyValueTooLong)
    ));
    let mut duplicate = text(&properties);
    duplicate.push((POOL_KEY, Some(b"again")));
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &duplicate),
        Err(RecordError::DuplicateProperty(POOL_KEY))
    ));
    let large = "v".repeat(MAX_VALUE_BYTES);
    let mut too_long = text(&properties);
    while too_long.len() < MAX_PROPERTIES {
        too_long.push(("x", Some(large.as_bytes())));
    }
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &too_long),
        Err(RecordError::PropertiesTooLong)
    ));
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &[]),
        Err(RecordError::MissingProperty(POOL_KEY))
    ));
    let mut no_value = text(&properties);
    for (key, value) in &mut no_value {
        if *key == NODE_KEY {
            *value = None;
        }
    }
    assert!(matches!(
        parse_record(pool, &names, addr.port(), &[addr.ip()], &no_value),
        Err(RecordError::MissingValue(NODE_KEY))
    ));
}

#[test]
fn encode_record_rejects_unusable_addresses() {
    let pool = PoolId::generate().unwrap();
    let node = NodeIdentity::generate().unwrap().id();
    for ip in [
        Ipv4Addr::UNSPECIFIED.into(),
        Ipv4Addr::new(224, 0, 0, 1).into(),
    ] {
        assert!(matches!(
            encode_record(pool, node, SocketAddr::new(ip, 7741)),
            Err(PoolError::InvalidLinkAddress(_))
        ));
    }
    assert!(matches!(
        encode_record(pool, node, "192.168.1.7:0".parse().unwrap()),
        Err(PoolError::InvalidLinkAddress(_))
    ));
}

#[test]
fn service_names_fit_dns_labels() {
    let first = NodeIdentity::generate().unwrap().id();
    let second = NodeIdentity::generate().unwrap().id();
    for node in [first, second] {
        let (instance, host) = service_names(node);
        assert!(instance.starts_with("bucle-"));
        assert!(instance.len() <= 63);
        let host_label = host.strip_suffix(".local.").unwrap();
        assert_eq!(host_label, instance);
        assert!(host_label.len() <= 63);
    }
    assert_ne!(service_names(first).0, service_names(second).0);
}

#[test]
fn record_accepts_an_unknown_property() {
    let addr: SocketAddr = "192.168.1.7:7741".parse().unwrap();
    let (pool, node, properties) = inputs(addr);
    let mut extra = text(&properties);
    extra.push(("note", Some(b"hello")));
    let record = parse_record(pool, &fullname(node), addr.port(), &[addr.ip()], &extra).unwrap();
    assert_eq!(record.pool, pool);
}
