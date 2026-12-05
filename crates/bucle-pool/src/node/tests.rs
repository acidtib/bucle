use std::sync::Mutex;

use ed25519_dalek::SigningKey;
use ed25519_dalek::pkcs8::EncodePrivateKey;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};

use super::*;
use crate::{JoinRequest, NodeIdentity, OwnerState, PoolId, generate_nonce};

#[tokio::test]
async fn recorded_addresses_connect_profile_and_stop_dialing_after_revocation() {
    let owner_id = NodeIdentity::generate().unwrap();
    let member_id = NodeIdentity::generate().unwrap();
    let mut owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let token = owner.issue_token(0, 10, 1).unwrap();
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(&token, nonce, &member_id, "member", Vec::new()).unwrap();
    owner.admit(&request, &nonce, 0).unwrap();
    let held = owner.membership().signed().verify().unwrap();
    assert!(
        held.membership()
            .members
            .iter()
            .all(|member| member.link_addr.is_none())
    );

    let loopback = "127.0.0.1:0".parse().unwrap();
    let owner_ep = LinkEndpoint::bind(loopback, &owner_id, held.clone()).unwrap();
    let member_ep = LinkEndpoint::bind(loopback, &member_id, held).unwrap();
    let owner_addr = owner_ep.local_addr().unwrap();
    let member_addr = member_ep.local_addr().unwrap();
    assert!(owner.record_link_addr(owner_id.id(), owner_addr).unwrap());
    assert!(owner.record_link_addr(member_id.id(), member_addr).unwrap());
    assert!(!owner.record_link_addr(member_id.id(), member_addr).unwrap());
    let (publish_owner, owner_updates) = watch::channel(owner.membership().clone());
    let (_publish_member, member_updates) = watch::channel(owner.membership().clone());
    let (owner_report, mut owner_events) = mpsc::unbounded_channel();
    let (member_report, mut member_events) = mpsc::unbounded_channel();

    let local = owner_id.id();
    let remote = member_id.id();
    let owner_task = tokio::spawn(run(
        owner_ep,
        local,
        owner_updates,
        None,
        false,
        move |peer| {
            owner_report
                .send((peer.node, peer.addr, peer.result.clone()))
                .unwrap();
        },
    ));
    let member_task = tokio::spawn(run(
        member_ep,
        remote,
        member_updates,
        None,
        false,
        move |peer| {
            member_report
                .send((peer.node, peer.addr, peer.result.clone()))
                .unwrap();
        },
    ));

    timeout(Duration::from_secs(10), async {
        for (events, expected_node, expected_addr) in [
            (&mut owner_events, remote, member_addr),
            (&mut member_events, local, owner_addr),
        ] {
            loop {
                let (node, addr, result) = events.recv().await.unwrap();
                assert_eq!(node, expected_node);
                assert_eq!(addr, Some(expected_addr));
                if let Ok(profile) = result {
                    assert!(!profile.round_trip.is_zero());
                    for (transfer, size) in profile.transfers.iter().zip(PROBES) {
                        assert_eq!(transfer.payload_bytes, size);
                        assert!(transfer.round_trip_bytes_per_second > 0.0);
                    }
                    assert_eq!(profile.transfers.len(), PROBES.len());
                    break;
                }
            }
        }
    })
    .await
    .unwrap();

    owner.revoke_member(&remote).unwrap();
    publish_owner.send(owner.membership().clone()).unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            let (node, _, result) = owner_events.recv().await.unwrap();
            assert_eq!(node, remote);
            if matches!(result, Err(error) if error == "membership revoked") {
                break;
            }
        }
        loop {
            let (node, _, result) = member_events.recv().await.unwrap();
            assert_eq!(node, local);
            if matches!(result, Err(error) if error.contains("membership revoked")) {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert!(
        timeout(Duration::from_millis(1200), owner_events.recv())
            .await
            .is_err()
    );

    owner_task.abort();
    member_task.abort();
    assert!(owner_task.await.unwrap_err().is_cancelled());
    assert!(member_task.await.unwrap_err().is_cancelled());
}

#[tokio::test]
async fn discovered_addresses_connect_members_without_recorded_links() {
    let owner_id = NodeIdentity::generate().unwrap();
    let member_id = NodeIdentity::generate().unwrap();
    let mut owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let token = owner.issue_token(0, 10, 1).unwrap();
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(&token, nonce, &member_id, "member", Vec::new()).unwrap();
    owner.admit(&request, &nonce, 0).unwrap();
    let held = owner.membership().signed().verify().unwrap();
    assert!(
        held.membership()
            .members
            .iter()
            .all(|member| member.link_addr.is_none())
    );

    let loopback = "127.0.0.1:0".parse().unwrap();
    let owner_ep = LinkEndpoint::bind(loopback, &owner_id, held.clone()).unwrap();
    let member_ep = LinkEndpoint::bind(loopback, &member_id, held.clone()).unwrap();
    let owner_addr = owner_ep.local_addr().unwrap();
    let member_addr = member_ep.local_addr().unwrap();
    let pool = held.membership().pool;
    let (_publish_owner, owner_updates) = watch::channel(held.clone());
    let (_publish_member, member_updates) = watch::channel(held);
    let (owner_hint, owner_hints) = mpsc::unbounded_channel();
    let (member_hint, member_hints) = mpsc::unbounded_channel();
    owner_hint
        .send(discovery::Record {
            pool,
            node: member_id.id(),
            addr: member_addr,
        })
        .unwrap();
    member_hint
        .send(discovery::Record {
            pool,
            node: owner_id.id(),
            addr: owner_addr,
        })
        .unwrap();
    let (owner_report, mut owner_events) = mpsc::unbounded_channel();
    let (member_report, mut member_events) = mpsc::unbounded_channel();
    let local = owner_id.id();
    let remote = member_id.id();
    let owner_task = tokio::spawn(run(
        owner_ep,
        local,
        owner_updates,
        Some(owner_hints),
        false,
        move |peer| {
            owner_report
                .send((peer.node, peer.addr, peer.result.clone()))
                .unwrap();
        },
    ));
    let member_task = tokio::spawn(run(
        member_ep,
        remote,
        member_updates,
        Some(member_hints),
        false,
        move |peer| {
            member_report
                .send((peer.node, peer.addr, peer.result.clone()))
                .unwrap();
        },
    ));

    timeout(Duration::from_secs(10), async {
        for (events, expected_node, expected_addr) in [
            (&mut owner_events, remote, member_addr),
            (&mut member_events, local, owner_addr),
        ] {
            loop {
                let (node, addr, result) = events.recv().await.unwrap();
                if let Ok(profile) = result {
                    assert_eq!(node, expected_node);
                    assert_eq!(addr, Some(expected_addr));
                    assert!(!profile.round_trip.is_zero());
                    break;
                }
            }
        }
    })
    .await
    .unwrap();

    owner_task.abort();
    member_task.abort();
    assert!(owner_task.await.unwrap_err().is_cancelled());
    assert!(member_task.await.unwrap_err().is_cancelled());
}

#[test]
fn dial_address_requires_a_record_and_respects_backoff() {
    let id = NodeIdentity::generate().unwrap().id();
    let addr = "127.0.0.1:7741".parse().unwrap();
    let mut peer = Peer::new(id, None);
    assert_eq!(dial_address(&peer, Instant::now()), None);
    peer.recorded_addr = Some(addr);
    assert_eq!(dial_address(&peer, Instant::now()), Some(addr));
    assert!(peer.failed(addr, "unreachable".into(), false));
    assert_eq!(dial_address(&peer, Instant::now()), None);
    assert_eq!(dial_address(&peer, peer.retry_at), Some(addr));
}

#[test]
fn dial_address_prefers_the_recorded_address_then_the_discovered_one() {
    let id = NodeIdentity::generate().unwrap().id();
    let recorded = "127.0.0.1:7741".parse().unwrap();
    let discovered = "127.0.0.1:7742".parse().unwrap();
    let mut peer = Peer::new(id, Some(recorded));
    peer.discovered_addr = Some(discovered);
    assert_eq!(dial_address(&peer, Instant::now()), Some(recorded));
    peer.recorded_addr = None;
    assert_eq!(dial_address(&peer, Instant::now()), Some(discovered));
    assert_eq!(preferred_addr(None, None), None);
}

#[test]
fn discovery_hints_do_not_create_peers_or_override_recorded_addresses() {
    let owner_id = NodeIdentity::generate().unwrap();
    let owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let held = owner.membership().clone();
    let local = NodeIdentity::generate().unwrap().id();
    let mut peers = BTreeMap::new();
    let stranger = discovery::Record {
        pool: held.membership().pool,
        node: NodeIdentity::generate().unwrap().id(),
        addr: "192.168.1.9:7741".parse().unwrap(),
    };
    assert!(!apply_hint(
        &held,
        local,
        &mut peers,
        &stranger,
        Instant::now()
    ));
    assert!(peers.is_empty());

    peers.insert(owner_id.id(), Peer::new(owner_id.id(), None));
    let mut hint = discovery::Record {
        node: owner_id.id(),
        ..stranger
    };
    assert!(!apply_hint(
        &held,
        owner_id.id(),
        &mut peers,
        &hint,
        Instant::now()
    ));
    let wrong_pool = discovery::Record {
        pool: PoolId::generate().unwrap(),
        ..hint
    };
    assert!(!apply_hint(
        &held,
        local,
        &mut peers,
        &wrong_pool,
        Instant::now()
    ));
    let now = Instant::now();
    assert!(apply_hint(&held, local, &mut peers, &hint, now));
    let peer = peers.get(&owner_id.id()).unwrap();
    assert_eq!(dial_address(peer, now), Some(hint.addr));

    let recorded = "127.0.0.1:7741".parse().unwrap();
    hint.addr = "192.168.1.10:7741".parse().unwrap();
    let mut peers = BTreeMap::from([(owner_id.id(), Peer::new(owner_id.id(), Some(recorded)))]);
    let later = Instant::now();
    assert!(!apply_hint(&held, local, &mut peers, &hint, later));
    {
        let peer = peers.get_mut(&owner_id.id()).unwrap();
        assert_eq!(peer.discovered_addr, None);
        assert_eq!(dial_address(peer, later), Some(recorded));
        peer.recorded_addr = None;
        assert_eq!(dial_address(peer, later), None);
    }
    assert!(apply_hint(&held, local, &mut peers, &hint, later));
    let peer = peers.get(&owner_id.id()).unwrap();
    assert_eq!(dial_address(peer, later), Some(hint.addr));
}

#[test]
fn hint_address_changes_are_rate_limited() {
    let owner_id = NodeIdentity::generate().unwrap();
    let owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let held = owner.membership().clone();
    let local = NodeIdentity::generate().unwrap().id();
    let mut peers = BTreeMap::from([(owner_id.id(), Peer::new(owner_id.id(), None))]);
    let mut hint = discovery::Record {
        pool: held.membership().pool,
        node: owner_id.id(),
        addr: "192.168.1.9:7741".parse().unwrap(),
    };
    let now = Instant::now();
    assert!(apply_hint(&held, local, &mut peers, &hint, now));
    let first = hint.addr;
    hint.addr = "192.168.1.10:7741".parse().unwrap();
    assert!(!apply_hint(&held, local, &mut peers, &hint, now));
    assert!(!apply_hint(
        &held,
        local,
        &mut peers,
        &hint,
        now + HINT_INTERVAL - Duration::from_millis(1)
    ));
    let peer = peers.get(&owner_id.id()).unwrap();
    assert_eq!(peer.discovered_addr, Some(first));
    assert!(apply_hint(
        &held,
        local,
        &mut peers,
        &hint,
        now + HINT_INTERVAL
    ));
    let peer = peers.get(&owner_id.id()).unwrap();
    assert_eq!(peer.discovered_addr, Some(hint.addr));
}

#[derive(Debug)]
struct StallingVerifier {
    entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl ServerCertVerifier for StallingVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        if let Some(entered) = self.entered.lock().unwrap().take() {
            entered.send(()).ok();
        }
        if let Some(release) = self.release.lock().unwrap().take() {
            release.recv_timeout(Duration::from_secs(10)).ok();
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _certificate: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _certificate: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
}

struct Release(std::sync::mpsc::Sender<()>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.send(()).ok();
    }
}

fn stalling_endpoint(
    identity: &NodeIdentity,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
) -> quinn::Endpoint {
    let encoded = SigningKey::from_bytes(identity.secret())
        .to_pkcs8_der()
        .unwrap();
    let key = PrivatePkcs8KeyDer::from(encoded.as_bytes().to_vec());
    let pair = rcgen::KeyPair::from_pkcs8_der_and_sign_algo(&key, &rcgen::PKCS_ED25519).unwrap();
    let certificate = rcgen::CertificateParams::default()
        .self_signed(&pair)
        .unwrap();
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .unwrap()
    .dangerous()
    .with_custom_certificate_verifier(Arc::new(StallingVerifier {
        entered: Mutex::new(Some(entered)),
        release: Mutex::new(Some(release)),
    }))
    .with_client_auth_cert(vec![certificate.der().clone()], key.clone_key().into())
    .unwrap();
    config.alpn_protocols = vec![b"bucle-pool/1".to_vec()];
    config.enable_sni = false;
    let config = quinn::crypto::rustls::QuicClientConfig::try_from(config).unwrap();
    let mut endpoint = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    endpoint.set_default_client_config(quinn::ClientConfig::new(Arc::new(config)));
    endpoint
}

fn run_stalling_client(
    identity: NodeIdentity,
    addr: SocketAddr,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async move {
        let endpoint = stalling_endpoint(&identity, entered, release);
        endpoint
            .connect(addr, "bucle-pool.invalid")
            .unwrap()
            .await
            .ok();
    });
}

#[tokio::test]
async fn stalled_handshake_does_not_block_other_links() {
    let owner_id = NodeIdentity::generate().unwrap();
    let member_id = NodeIdentity::generate().unwrap();
    let mut owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let token = owner.issue_token(0, 10, 1).unwrap();
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(&token, nonce, &member_id, "member", Vec::new()).unwrap();
    owner.admit(&request, &nonce, 0).unwrap();
    let held = owner.membership().clone();
    let loopback = "127.0.0.1:0".parse().unwrap();
    let owner_ep = Arc::new(LinkEndpoint::bind(loopback, &owner_id, held.clone()).unwrap());
    let member_ep = LinkEndpoint::bind(loopback, &member_id, held).unwrap();
    let owner_addr = owner_ep.local_addr().unwrap();
    let member = member_id.id();
    let (send, mut events) = mpsc::channel(4);
    let accept = tokio::spawn(accept_links(owner_ep, send));

    let (entered, entered_rx) = std::sync::mpsc::channel();
    let (release, release_rx) = std::sync::mpsc::channel();
    let release = Release(release);
    let client =
        std::thread::spawn(move || run_stalling_client(member_id, owner_addr, entered, release_rx));
    tokio::task::spawn_blocking(move || entered_rx.recv_timeout(Duration::from_secs(5)))
        .await
        .unwrap()
        .unwrap();

    let dial = tokio::spawn(async move { member_ep.connect(owner_addr, owner_id.id()).await });
    let event = timeout(Duration::from_secs(2), events.recv())
        .await
        .expect("a stalled handshake blocked another link")
        .unwrap();
    let Event::Accepted(link) = event else {
        panic!("expected an accepted link");
    };
    assert_eq!(link.peer(), member);
    assert!(link.is_open());
    assert!(dial.await.unwrap().is_ok());
    accept.abort();
    drop(release);
    client.join().unwrap();
}

async fn linked_pair() -> (Link, Link, LinkEndpoint, LinkEndpoint) {
    linked_pair_with_receive_window(None).await
}

async fn linked_pair_with_receive_window(
    receive_window: Option<u32>,
) -> (Link, Link, LinkEndpoint, LinkEndpoint) {
    let owner_id = NodeIdentity::generate().unwrap();
    let member_id = NodeIdentity::generate().unwrap();
    let mut owner = OwnerState::create(&owner_id, "owner", Vec::new(), "127.0.0.1:7741").unwrap();
    let token = owner.issue_token(0, 10, 1).unwrap();
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(&token, nonce, &member_id, "member", Vec::new()).unwrap();
    owner.admit(&request, &nonce, 0).unwrap();
    let held = owner.membership().clone();
    let loopback = "127.0.0.1:0".parse().unwrap();
    let owner_ep = LinkEndpoint::bind(loopback, &owner_id, held.clone()).unwrap();
    let mut member_ep = LinkEndpoint::bind(loopback, &member_id, held).unwrap();
    if let Some(bytes) = receive_window {
        member_ep.set_client_stream_receive_window(bytes);
    }
    let (client, server) = tokio::join!(
        member_ep.connect(owner_ep.local_addr().unwrap(), owner_id.id()),
        owner_ep.accept()
    );
    (client.unwrap(), server.unwrap(), member_ep, owner_ep)
}

#[tokio::test]
async fn stalled_probe_stream_does_not_block_later_probes() {
    let (client, server, _member_ep, _owner_ep) = linked_pair().await;
    let responder = tokio::spawn(async move { respond_to_probes(&server).await });
    let (mut stalled_send, _stalled_recv) = client.raw_connection().open_bi().await.unwrap();
    stalled_send.write_all(&[1]).await.unwrap();
    let reply = timeout(
        Duration::from_secs(2),
        client.request(&Message::Ping(b"ok".to_vec())),
    )
    .await
    .expect("a stalled bidi stream wedged respond_to_probes")
    .unwrap();
    assert_eq!(reply, Message::Pong(b"ok".to_vec()));
    responder.abort();
}

#[tokio::test]
async fn probe_stream_timeout_drops_only_the_stalled_stream() {
    let (client, server, _member_ep, _owner_ep) = linked_pair().await;
    let responder =
        tokio::spawn(
            async move { respond_to_probes_within(&server, Duration::from_millis(200)).await },
        );
    let (mut stalled_send, mut stalled_receive) = client.raw_connection().open_bi().await.unwrap();
    stalled_send.write_all(&[1]).await.unwrap();
    let mut prefix = [0u8; 4];
    let dropped = timeout(
        Duration::from_secs(2),
        stalled_receive.read_exact(&mut prefix),
    )
    .await
    .expect("the stalled probe stream was not dropped after the limit");
    assert!(
        matches!(
            dropped,
            Err(quinn::ReadExactError::ReadError(quinn::ReadError::Reset(_)))
        ),
        "expected stream reset after timeout, got {dropped:?}"
    );
    assert!(client.is_open(), "a stalled probe closed the link");
    let reply = timeout(
        Duration::from_secs(2),
        client.request(&Message::Ping(b"ok".to_vec())),
    )
    .await
    .expect("a stalled probe stream blocked a later probe")
    .unwrap();
    assert_eq!(reply, Message::Pong(b"ok".to_vec()));
    responder.abort();
}

#[tokio::test]
async fn probe_reply_timeout_resets_only_the_stalled_stream() {
    let (client, server, _member_ep, _owner_ep) = linked_pair_with_receive_window(Some(1024)).await;
    let (mut send, mut stalled_receive) = client.raw_connection().open_bi().await.unwrap();
    let payload_len = 16 * 1024usize;
    let frame_len = (3 + payload_len) as u32;
    let mut frame = Vec::with_capacity(4 + 3 + payload_len);
    frame.extend_from_slice(&frame_len.to_le_bytes());
    frame.extend_from_slice(&crate::link::PROTOCOL_VERSION.to_le_bytes());
    frame.push(2);
    frame.resize(4 + 3 + payload_len, 0xa5);
    send.write_all(&frame).await.unwrap();
    send.finish().unwrap();
    let responder =
        tokio::spawn(
            async move { respond_to_probes_within(&server, Duration::from_millis(200)).await },
        );
    let reset = timeout(Duration::from_secs(2), stalled_receive.received_reset())
        .await
        .expect("the stalled reply stream did not reset after the limit")
        .unwrap();
    assert_eq!(reset, Some(0u32.into()));
    assert!(client.is_open(), "a stalled reply closed the link");
    let ping = timeout(
        Duration::from_secs(2),
        client.request(&Message::Ping(b"ok".to_vec())),
    )
    .await
    .expect("a stalled reply stream blocked a later probe")
    .unwrap();
    assert_eq!(ping, Message::Pong(b"ok".to_vec()));
    responder.abort();
}

#[tokio::test]
async fn malformed_probe_frame_fails_respond_to_probes() {
    let (client, server, _member_ep, _owner_ep) = linked_pair().await;
    let (mut send, _receive) = client.raw_connection().open_bi().await.unwrap();
    let mut frame = 3u32.to_le_bytes().to_vec();
    frame.extend_from_slice(&[1, 0, 255]);
    send.write_all(&frame).await.unwrap();
    send.finish().unwrap();
    let error = timeout(
        Duration::from_secs(2),
        respond_to_probes_within(&server, Duration::from_secs(1)),
    )
    .await
    .expect("respond_to_probes did not return on a malformed probe frame")
    .expect_err("a malformed probe frame was accepted");
    assert!(
        error.to_string().contains("unknown link message type"),
        "{error}"
    );
}
