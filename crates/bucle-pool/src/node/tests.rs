use super::*;
use crate::{JoinRequest, NodeIdentity, OwnerState, generate_nonce};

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
    let owner_task = tokio::spawn(run(owner_ep, local, owner_updates, false, move |peer| {
        owner_report
            .send((peer.node, peer.addr, peer.result.clone()))
            .unwrap();
    }));
    let member_task = tokio::spawn(run(member_ep, remote, member_updates, false, move |peer| {
        member_report
            .send((peer.node, peer.addr, peer.result.clone()))
            .unwrap();
    }));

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
