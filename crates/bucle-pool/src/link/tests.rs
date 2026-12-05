use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

use tokio::{join, time::timeout};

use super::*;
use crate::{JoinRequest, OwnerState, generate_nonce};

const LOOPBACK: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
const SIZES: [usize; 2] = [9 * 1024, 4 * 1024 * 1024];
const DEADLINE: Duration = Duration::from_secs(15);

fn pool() -> (NodeIdentity, NodeIdentity, OwnerState) {
    let owner_node = NodeIdentity::generate().unwrap();
    let member_node = NodeIdentity::generate().unwrap();
    let mut owner = OwnerState::create(&owner_node, "owner", Vec::new(), "127.0.0.1:4580").unwrap();
    let token = owner.issue_token(0, 10, 1).unwrap();
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(&token, nonce, &member_node, "member", Vec::new()).unwrap();
    owner.admit(&request, &nonce, 0).unwrap();
    (owner_node, member_node, owner)
}

fn bind(identity: &NodeIdentity, owner: &OwnerState) -> LinkEndpoint {
    LinkEndpoint::bind(LOOPBACK, identity, owner.membership().clone()).unwrap()
}

async fn dial(
    source: &LinkEndpoint,
    target: &LinkEndpoint,
    peer: NodeId,
) -> (Result<Link>, Result<Link>) {
    timeout(DEADLINE, async {
        join!(
            source.connect(target.local_addr().unwrap(), peer),
            target.accept()
        )
    })
    .await
    .unwrap()
}

fn expert_rows(payload_bytes: usize) -> Rows {
    let count = payload_bytes / size_of::<f32>();
    let values = (0..count)
        .map(|index| f32::from_bits((index as u32).wrapping_mul(0x9e37_79b9)))
        .collect();
    Rows::new(
        if payload_bytes == SIZES[0] {
            2304
        } else {
            2048
        },
        values,
    )
    .unwrap()
}

fn assert_rows(actual: &Rows, expected: &Rows) {
    assert_eq!(actual.columns(), expected.columns());
    assert_eq!(actual.values().len(), expected.values().len());
    assert!(
        actual
            .values()
            .iter()
            .zip(expected.values())
            .all(|(received, sent)| { received.to_le_bytes() == sent.to_le_bytes() })
    );
}

#[tokio::test]
async fn members_exchange_hello_ping_and_exact_expert_rows() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    assert_eq!(client.peer(), owner_node.id());
    assert_eq!(server.peer(), member_node.id());

    let hello = Message::Hello {
        build: "test-client".into(),
        model_hash: [42; 32],
    };
    let response = Message::Hello {
        build: "test-server".into(),
        model_hash: [42; 32],
    };
    timeout(DEADLINE, async {
        let (reply, ()) = join!(client.request(&hello), async {
            let (request, send) = server.accept_request().await.unwrap();
            assert_eq!(request, hello);
            send.send(&response).await.unwrap();
        });
        assert_eq!(reply.unwrap(), response);

        let ping = Message::Ping(vec![1, 2, 3]);
        let (reply, ()) = join!(server.request(&ping), async {
            let (request, send) = client.accept_request().await.unwrap();
            assert_eq!(request, Message::Ping(vec![1, 2, 3]));
            send.send(&Message::Pong(vec![1, 2, 3])).await.unwrap();
        });
        assert_eq!(reply.unwrap(), Message::Pong(vec![1, 2, 3]));

        for size in SIZES {
            let expected = expert_rows(size);
            let request = Message::ExpertRequest {
                layer: 7,
                expert: 31,
                rows: expected.clone(),
            };
            let (reply, ()) = join!(client.request(&request), async {
                let (request, send) = server.accept_request().await.unwrap();
                let Message::ExpertRequest {
                    layer: 7,
                    expert: 31,
                    rows,
                } = request
                else {
                    panic!("unexpected expert request");
                };
                assert_rows(&rows, &expected);
                send.send(&Message::ExpertResult(rows)).await.unwrap();
            });
            let Message::ExpertResult(rows) = reply.unwrap() else {
                panic!("unexpected expert result");
            };
            assert_rows(&rows, &expected);
        }

        let ping = Message::Ping(Vec::new());
        let (reply, ()) = join!(client.request(&ping), async {
            let (_, send) = server.accept_request().await.unwrap();
            send.send(&Message::Error("unavailable".into()))
                .await
                .unwrap();
        });
        assert_eq!(reply.unwrap(), Message::Error("unavailable".into()));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn requests_can_complete_out_of_order_on_one_link() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    timeout(DEADLINE, async {
        let first = Message::Ping(vec![1]);
        let second = Message::Ping(vec![2]);
        let (first_reply, second_reply, ()) =
            join!(client.request(&first), client.request(&second), async {
                let (first_request, first_reply) = server.accept_request().await.unwrap();
                let (second_request, second_reply) = server.accept_request().await.unwrap();
                for (request, reply) in
                    [(second_request, second_reply), (first_request, first_reply)]
                {
                    let Message::Ping(payload) = request else {
                        panic!("expected ping");
                    };
                    reply.send(&Message::Pong(payload)).await.unwrap();
                }
            });
        assert_eq!(first_reply.unwrap(), Message::Pong(vec![1]));
        assert_eq!(second_reply.unwrap(), Message::Pong(vec![2]));
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn nonmember_is_refused_as_client_and_server() {
    let (owner_node, outsider, mut owner) = pool();
    let outsider_endpoint = bind(&outsider, &owner);
    owner.revoke_member(&outsider.id()).unwrap();
    let owner_endpoint = bind(&owner_node, &owner);

    for (source, target, peer) in [
        (&outsider_endpoint, &owner_endpoint, owner_node.id()),
        (&owner_endpoint, &outsider_endpoint, outsider.id()),
    ] {
        let (outbound, inbound) = dial(source, target, peer).await;
        assert!(
            outbound
                .unwrap_err()
                .to_string()
                .contains(&peer.to_string())
        );
        assert!(inbound.is_err());
    }
}

#[tokio::test]
async fn revocation_fails_pending_and_future_requests_and_reconnections() {
    let (owner_node, member_node, mut owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    let revoked = owner.revoke_member(&member_node.id()).unwrap();
    timeout(DEADLINE, async {
        let ping = Message::Ping(Vec::new());
        let (pending, ()) = join!(client.request(&ping), async {
            let (received, reply) = server.accept_request().await.unwrap();
            assert_eq!(received, ping);
            owner_endpoint.apply_membership(&revoked).unwrap();
            let error = reply.send(&Message::Pong(Vec::new())).await.unwrap_err();
            let reason = error.to_string();
            assert!(reason.contains(&member_node.id().to_string()));
            assert!(reason.contains("membership revoked"));
        });
        let reason = pending.unwrap_err().to_string();
        assert!(reason.contains(&owner_node.id().to_string()));
        assert!(reason.contains("membership revoked"));
        assert!(client.request(&ping).await.is_err());
        let reason = server.request(&ping).await.unwrap_err().to_string();
        assert!(reason.contains(&member_node.id().to_string()));
        assert!(reason.contains("membership revoked"));
    })
    .await
    .unwrap();
    let (outbound, inbound) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    assert!(outbound.is_err());
    assert!(inbound.is_err());
}

#[tokio::test]
async fn dropping_endpoint_fails_pending_and_future_requests() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    timeout(DEADLINE, async {
        let ping = Message::Ping(Vec::new());
        let (pending, ()) = join!(client.request(&ping), async {
            let (received, _reply) = server.accept_request().await.unwrap();
            assert_eq!(received, ping);
            drop(owner_endpoint);
        });
        assert!(
            pending
                .unwrap_err()
                .to_string()
                .contains(&owner_node.id().to_string())
        );
        assert!(
            client
                .request(&ping)
                .await
                .unwrap_err()
                .to_string()
                .contains(&owner_node.id().to_string())
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn tampered_certificate_is_refused_in_both_roles() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let mut credentials = tls::Credentials::new(&member_node).unwrap();
    let mut bytes = credentials.certificate.as_ref().to_vec();
    *bytes.last_mut().unwrap() ^= 1;
    credentials.certificate = CertificateDer::from(bytes);
    let tampered = LinkEndpoint::bind_with_credentials(
        LOOPBACK,
        member_node.id(),
        owner.membership().clone(),
        credentials,
    )
    .unwrap();

    for (source, target, peer) in [
        (&tampered, &owner_endpoint, owner_node.id()),
        (&owner_endpoint, &tampered, member_node.id()),
    ] {
        let (outbound, inbound) = dial(source, target, peer).await;
        assert!(outbound.is_err());
        assert!(inbound.is_err());
    }
}

#[tokio::test]
async fn authorized_server_with_the_wrong_node_key_is_refused() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (outbound, inbound) = dial(&owner_endpoint, &member_endpoint, owner_node.id()).await;
    let reason = outbound.unwrap_err().to_string();
    assert!(reason.contains(&format!(
        "expected node {}, found {}",
        owner_node.id(),
        member_node.id()
    )));
    assert!(inbound.is_err());
}

#[tokio::test]
async fn profiles_round_trip_and_two_payload_sizes() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    timeout(DEADLINE, async {
        let (profile, ()) = join!(client.profile(&SIZES), async {
            for expected_size in [0, SIZES[0], SIZES[1]] {
                let (request, send) = server.accept_request().await.unwrap();
                let Message::Ping(payload) = request else {
                    panic!("expected ping");
                };
                assert_eq!(payload.len(), expected_size);
                send.send(&Message::Pong(payload)).await.unwrap();
            }
        });
        let profile = profile.unwrap();
        assert!(!profile.round_trip.is_zero());
        assert_eq!(profile.transfers.len(), SIZES.len());
        for (sample, size) in profile.transfers.iter().zip(SIZES) {
            assert_eq!(sample.payload_bytes, size);
            assert!(!sample.elapsed.is_zero());
            assert!(sample.round_trip_bytes_per_second.is_finite());
            assert!(sample.round_trip_bytes_per_second > 0.0);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn rejects_malformed_frames() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let (client, server) = dial(&member_endpoint, &owner_endpoint, owner_node.id()).await;
    let (client, server) = (client.unwrap(), server.unwrap());
    timeout(DEADLINE, async {
        let cases: [(u32, &[u8], &str); 6] = [
            (MAX_MESSAGE_BYTES as u32 + 1, &[], "outside"),
            (3, &[1, 0], "declared 3 bytes but sent 2"),
            (3, &[2, 0, 2], "unsupported link protocol version 2"),
            (3, &[1, 0, 255], "unknown link message type"),
            (4, &[1, 0, 6, 255], "not valid UTF-8"),
            (8, &[1, 0, 5, 1, 0, 0, 0, 255], "partial F32"),
        ];
        for (length, body, expected) in cases {
            let (mut send, _receive) = client.0.connection.open_bi().await.unwrap();
            let mut frame = length.to_le_bytes().to_vec();
            frame.extend_from_slice(body);
            send.write_all(&frame).await.unwrap();
            send.finish().unwrap();
            let error = server.accept_request().await.err().unwrap().to_string();
            assert!(error.contains(expected), "{error}");
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn stalled_confirm_times_out_within_accept_timeout() {
    let (owner_node, member_node, owner) = pool();
    let owner_endpoint = bind(&owner_node, &owner);
    let member_endpoint = bind(&member_node, &owner);
    let mut transport = TransportConfig::default();
    transport.max_concurrent_uni_streams(0u32.into());
    transport.max_concurrent_bidi_streams(32u32.into());
    transport.keep_alive_interval(Some(Duration::from_secs(5)));
    let mut client_config = member_endpoint
        .credentials
        .client_config(&member_endpoint.pool, owner_node.id())
        .unwrap();
    client_config.transport_config(Arc::new(transport));
    let target = owner_endpoint.local_addr().unwrap();
    let client = tokio::spawn(async move {
        let connection = member_endpoint
            .endpoint
            .connect_with(client_config, target, SERVER_NAME)
            .unwrap()
            .await
            .unwrap();
        connection.closed().await
    });
    let incoming = timeout(Duration::from_secs(2), owner_endpoint.accept_incoming())
        .await
        .unwrap()
        .unwrap();
    let accepted = timeout(
        Duration::from_secs(2),
        owner_endpoint.finish_accept_within(incoming, Duration::from_millis(200)),
    )
    .await;
    let error = accepted
        .expect("finish_accept hung past the confirm timeout")
        .expect_err("finish_accept accepted a stalled confirm");
    assert!(
        error
            .to_string()
            .contains("authentication confirm timed out"),
        "{error}"
    );
    let closed = timeout(Duration::from_secs(2), client)
        .await
        .expect("server did not close the stalled confirm connection")
        .unwrap();
    assert!(
        closed
            .to_string()
            .contains("authentication confirm timed out"),
        "{closed}"
    );
    let links = owner_endpoint.pool.lock();
    let registered = links
        .links
        .get(&member_node.id())
        .and_then(std::sync::Weak::upgrade);
    assert!(
        registered.is_none_or(|link| link.connection.close_reason().is_some()),
        "an unconfirmed link stayed open in pool.links"
    );
}
