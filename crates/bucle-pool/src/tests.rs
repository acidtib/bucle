use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ed25519_dalek::{Signer, SigningKey};
use serde_json::Value;

use crate::{
    Device, JoinRequest, JoinToken, Membership, NodeId, NodeIdentity, Nonce, OwnerKey, OwnerState,
    PoolDir, PoolError, PoolId, SignedMembership, TokenId, VerifiedMembership, generate_nonce,
};

const NOW: u64 = 100;
const ADDR: &str = "pool.example:4580";

fn private_tempdir() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    }
    root
}

fn pool() -> (NodeIdentity, OwnerState) {
    let node = NodeIdentity::generate().unwrap();
    let owner = OwnerState::create(&node, "owner", Vec::new(), ADDR).unwrap();
    (node, owner)
}

fn issue(owner: &mut OwnerState, uses: u32) -> JoinToken {
    owner.issue_token(NOW, 10, uses).unwrap()
}

fn request(token: &JoinToken, node: &NodeIdentity) -> (JoinRequest, Nonce) {
    let nonce = generate_nonce().unwrap();
    let request = JoinRequest::new(token, nonce, node, "joiner", Vec::new()).unwrap();
    (request, nonce)
}

fn enrollment() -> (tempfile::TempDir, NodeIdentity, VerifiedMembership) {
    let root = private_tempdir();
    let dir = PoolDir::new(root.path());
    let owner_node = dir.load_or_create_identity().unwrap();
    let mut owner = OwnerState::create(&owner_node, "owner", Vec::new(), ADDR).unwrap();
    let member = NodeIdentity::generate().unwrap();
    let token = issue(&mut owner, 1);
    let (join, nonce) = request(&token, &member);
    owner.admit(&join, &nonce, NOW).unwrap();
    let held = owner.membership().clone();
    dir.save_owner(&owner).unwrap();
    (root, member, held)
}

struct StopEnrollment<'a> {
    shutdown: &'a AtomicBool,
    addr: SocketAddr,
}

impl Drop for StopEnrollment<'_> {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        TcpStream::connect(self.addr).ok();
    }
}

#[test]
fn enrollment_retries_transient_accept_errors() {
    let (root, member, held) = enrollment();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = AtomicBool::new(false);
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut transient = true;
            crate::net::serve_with(
                listener,
                PoolDir::new(root.path()),
                &shutdown,
                |_| {},
                1,
                move |listener| {
                    if transient {
                        transient = false;
                        return Err(io::Error::from(io::ErrorKind::ConnectionAborted));
                    }
                    listener.accept()
                },
            )
        });
        let stop = StopEnrollment {
            shutdown: &shutdown,
            addr,
        };
        let fetched = crate::net::fetch(&addr.to_string(), &member, &held).unwrap();
        assert_eq!(fetched.signed(), held.signed());
        drop(stop);
        server.join().unwrap().unwrap();
    });
}

#[test]
fn enrollment_drops_connections_past_the_handshake_limit() {
    let (root, member, held) = enrollment();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = AtomicBool::new(false);
    let (ready, ready_rx) = std::sync::mpsc::channel();
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut calls = 0;
            crate::net::serve_with(
                listener,
                PoolDir::new(root.path()),
                &shutdown,
                |_| {},
                1,
                move |listener| {
                    calls += 1;
                    if calls == 2 {
                        ready.send(()).ok();
                    }
                    listener.accept()
                },
            )
        });
        let stop = StopEnrollment {
            shutdown: &shutdown,
            addr,
        };
        let idle = TcpStream::connect(addr).unwrap();
        ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let started = Instant::now();
        let result = crate::net::fetch(&addr.to_string(), &member, &held);
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(1));
        drop(idle);
        drop(stop);
        server.join().unwrap().unwrap();
    });
}

fn fixture_signature(body: String, key: &SigningKey) -> SignedMembership {
    let message = [b"bucle-membership-v1\0".as_slice(), body.as_bytes()].concat();
    let signature = hex(&key.sign(&message).to_bytes());
    SignedMembership { body, signature }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut result = String::new();
    for byte in bytes {
        write!(&mut result, "{byte:02x}").unwrap();
    }
    result
}

#[test]
fn identity_round_trips_as_raw_secret_and_lowercase_public_id() {
    let root = private_tempdir();
    let path = root.path().join("config");
    let dir = PoolDir::new(&path);
    let original = dir.load_or_create_identity().unwrap();
    let loaded = dir.load_or_create_identity().unwrap();
    let id = loaded.id();
    assert_eq!(id, original.id());
    assert_eq!(original.sign(b"message"), loaded.sign(b"message"));
    assert_eq!(fs::read(path.join("node.key")).unwrap().len(), 32);
    let text = id.to_string();
    assert_eq!(text.len(), 64);
    assert!(
        text.bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    );
    assert_eq!(text.parse::<NodeId>().unwrap(), id);
    assert_eq!(serde_json::to_string(&id).unwrap(), format!("\"{text}\""));
    assert!(format!("A{}", &text[1..]).parse::<NodeId>().is_err());
    assert!(matches!(
        format!("02{}", "00".repeat(31)).parse::<NodeId>(),
        Err(PoolError::InvalidPublicKey)
    ));
}

#[test]
fn concurrent_identity_creation_keeps_one_complete_key() {
    let root = private_tempdir();
    let path = root.path().join("config");
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    PoolDir::new(&path).load_or_create_identity().unwrap().id()
                })
            })
            .collect();
        let id = PoolDir::new(&path).load_or_create_identity().unwrap().id();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), id);
        }
    });
    assert_eq!(fs::read_dir(path).unwrap().count(), 1);
}

#[test]
fn malformed_identity_is_not_replaced() {
    let root = private_tempdir();
    let dir = PoolDir::new(root.path());
    dir.load_or_create_identity().unwrap();
    let path = root.path().join("node.key");
    fs::write(&path, [0; 33]).unwrap();
    assert!(matches!(
        dir.load_or_create_identity(),
        Err(PoolError::NodeKeyLength(_))
    ));
    assert_eq!(fs::read(path).unwrap().len(), 33);
}

#[test]
fn first_node_is_a_member_and_uses_a_separate_owner_key() {
    let (node, owner) = pool();
    let membership = owner.membership();
    assert_eq!(membership.authorize(&node.id()).unwrap().name, "owner");
    assert_eq!(membership.membership().generation, 1);
    assert_ne!(
        membership.membership().owner.as_bytes(),
        node.id().as_bytes()
    );
}

#[test]
fn rejects_non_member_after_verifying_the_connection_proof() {
    let (_, owner) = pool();
    let stranger = NodeIdentity::generate().unwrap();
    let held = owner.membership();
    let pool_id = held.membership().pool;
    let nonce = generate_nonce().unwrap();
    let proof = stranger.connect_proof(pool_id, &nonce);
    let error = held.authorize_connect(&proof, &nonce).unwrap_err();
    assert!(
        matches!(error, PoolError::NotMember { node, pool, generation: 1 }
        if node == stranger.id() && pool == pool_id)
    );
    assert_eq!(
        error.to_string(),
        format!(
            "node {} is not a member of pool {pool_id} (generation 1)",
            stranger.id()
        )
    );
}

#[test]
fn connect_proof_is_bound_to_signer_nonce_and_pool() {
    let (node, owner) = pool();
    let held = owner.membership();
    let pool_id = held.membership().pool;
    let stranger = NodeIdentity::generate().unwrap();
    let nonce = generate_nonce().unwrap();
    let proof = node.connect_proof(pool_id, &nonce);
    assert_eq!(
        held.authorize_connect(&proof, &nonce).unwrap().node,
        node.id()
    );

    let mut forged = stranger.connect_proof(pool_id, &nonce);
    forged.node = node.id();
    let other_pool = node.connect_proof(PoolId::generate().unwrap(), &nonce);
    let other_nonce = generate_nonce().unwrap();
    for (proof, challenge) in [
        (&forged, &nonce),
        (&proof, &other_nonce),
        (&other_pool, &nonce),
    ] {
        assert!(matches!(
            held.authorize_connect(proof, challenge),
            Err(PoolError::ConnectSignature)
        ));
    }

    // The signature is checked even if the proof names a non-member.
    let mut forged = proof;
    forged.node = stranger.id();
    assert!(matches!(
        held.authorize_connect(&forged, &nonce),
        Err(PoolError::ConnectSignature)
    ));
}

#[test]
fn live_update_authorizes_joiner_then_revocation_blocks_the_same_proof() {
    let (_, mut owner) = pool();
    let first = owner.membership().clone();
    let node = NodeIdentity::generate().unwrap();
    let nonce = generate_nonce().unwrap();
    let proof = node.connect_proof(first.membership().pool, &nonce);
    assert!(matches!(
        first.authorize_connect(&proof, &nonce),
        Err(PoolError::NotMember { .. })
    ));

    let token = issue(&mut owner, 1);
    let (request, challenge) = request(&token, &node);
    let joined = owner.admit(&request, &challenge, NOW).unwrap();
    let replica = joined.verify_pinned(token.pool, token.owner).unwrap();
    let current = first.accept_update(&joined).unwrap();
    assert_eq!(replica.authorize(&node.id()).unwrap().name, "joiner");
    assert_eq!(
        current.authorize_connect(&proof, &nonce).unwrap().node,
        node.id()
    );

    let revoked = owner.revoke_member(&node.id()).unwrap();
    let current = current.accept_update(&revoked).unwrap();
    assert!(matches!(
        current.authorize_connect(&proof, &nonce),
        Err(PoolError::NotMember { generation: 3, .. })
    ));
    assert!(matches!(
        current.accept_update(&joined),
        Err(PoolError::OlderGeneration {
            incoming: 2,
            held: 3
        })
    ));
}

#[test]
fn same_generation_requires_identical_body() {
    let (node, owner) = pool();
    let key = SigningKey::from_bytes(&[42; 32]);
    let mut membership = owner.membership().membership().clone();
    membership.owner = OwnerKey::from_bytes(key.verifying_key().to_bytes()).unwrap();
    let compact = serde_json::to_string(&membership).unwrap();
    let original = fixture_signature(compact, &key);
    let held = original.verify().unwrap();
    assert_eq!(held.accept_update(&original).unwrap().signed(), &original);

    let pretty = serde_json::to_string_pretty(&membership).unwrap();
    let different = fixture_signature(pretty, &key);
    assert_eq!(
        different
            .verify()
            .unwrap()
            .authorize(&node.id())
            .unwrap()
            .name,
        "owner"
    );
    assert!(matches!(
        held.accept_update(&different),
        Err(PoolError::GenerationConflict(1))
    ));
    let mut bad_repeat = original;
    bad_repeat.signature = "00".repeat(64);
    assert!(matches!(
        held.accept_update(&bad_repeat),
        Err(PoolError::MembershipSignature)
    ));
}

#[test]
fn tampered_membership_body_and_bad_signature_are_rejected() {
    let (_, owner) = pool();
    let signed = owner.membership().signed();
    let mut tampered = signed.clone();
    tampered.body.push(' ');
    assert!(matches!(
        tampered.verify(),
        Err(PoolError::MembershipSignature)
    ));

    let mut bad = signed.clone();
    bad.signature = "00".repeat(64);
    assert!(matches!(bad.verify(), Err(PoolError::MembershipSignature)));
    bad.signature = "not hex".into();
    assert!(matches!(bad.verify(), Err(PoolError::MembershipSignature)));
}

#[test]
fn foreign_signer_for_same_pool_cannot_replace_pinned_membership() {
    let (_, owner) = pool();
    let held = owner.membership();
    let mut replacement = held.membership().clone();
    let key = SigningKey::from_bytes(&[42; 32]);
    let foreign_key = OwnerKey::from_bytes(key.verifying_key().to_bytes()).unwrap();
    replacement.owner = foreign_key;
    replacement.generation += 1;
    let foreign = fixture_signature(serde_json::to_string(&replacement).unwrap(), &key);
    assert!(foreign.verify().is_ok());
    for error in [
        held.accept_update(&foreign).unwrap_err(),
        foreign
            .verify_pinned(replacement.pool, held.membership().owner)
            .unwrap_err(),
    ] {
        assert!(matches!(error, PoolError::WrongOwner { found, .. } if found == foreign_key));
    }
}

#[test]
fn pinned_verification_rejects_a_different_pool() {
    let (_, owner) = pool();
    let held = owner.membership();
    let expected = PoolId::generate().unwrap();
    assert!(matches!(
        held.signed().verify_pinned(expected, held.membership().owner),
        Err(PoolError::WrongPool { expected: pool, .. }) if pool == expected
    ));
}

fn sign_fixture(membership: &Membership, key: &SigningKey) -> SignedMembership {
    fixture_signature(serde_json::to_string(membership).unwrap(), key)
}

#[test]
fn verifies_membership_structure_after_authenticating_its_bytes() {
    let (node, owner) = pool();
    let key = SigningKey::from_bytes(&[42; 32]);
    let mut valid = owner.membership().membership().clone();
    valid.owner = OwnerKey::from_bytes(key.verifying_key().to_bytes()).unwrap();
    let mut invalid = valid.clone();
    invalid.version = 2;
    let mut bad_signature = sign_fixture(&invalid, &key);
    bad_signature.signature.clear();
    assert!(matches!(
        bad_signature.verify(),
        Err(PoolError::MembershipSignature)
    ));
    assert!(matches!(
        sign_fixture(&invalid, &key).verify(),
        Err(PoolError::MembershipVersion(2))
    ));

    invalid = valid.clone();
    let outsider = NodeIdentity::generate().unwrap().id();
    invalid.owner_node = outsider;
    assert!(
        matches!(sign_fixture(&invalid, &key).verify(), Err(PoolError::OwnerNodeNotMember(id)) if id == outsider)
    );

    invalid = valid.clone();
    invalid.members.push(invalid.members[0].clone());
    assert!(
        matches!(sign_fixture(&invalid, &key).verify(), Err(PoolError::DuplicateMember(id)) if id == node.id())
    );

    let mut other = valid.members[0].clone();
    other.node = NodeIdentity::generate().unwrap().id();
    invalid.members = vec![valid.members[0].clone(), other];
    invalid
        .members
        .sort_by_key(|member| std::cmp::Reverse(member.node));
    assert!(matches!(
        sign_fixture(&invalid, &key).verify(),
        Err(PoolError::UnsortedMembers)
    ));

    invalid.members = vec![valid.members[0].clone(); 1025];
    assert!(matches!(
        sign_fixture(&invalid, &key).verify(),
        Err(PoolError::TooManyMembers)
    ));

    invalid = valid.clone();
    invalid.members[0].name = "é".repeat(33);
    assert!(matches!(
        sign_fixture(&invalid, &key).verify(),
        Err(PoolError::InvalidName("node"))
    ));

    let device = Device {
        name: "GPU".into(),
        memory_bytes: 8 << 30,
    };
    invalid = valid;
    invalid.members[0].devices = vec![device.clone(); 65];
    assert!(
        matches!(sign_fixture(&invalid, &key).verify(), Err(PoolError::TooManyDevices(id)) if id == node.id())
    );
    invalid.members[0].devices = vec![device];
    invalid.members[0].devices[0].name.clear();
    assert!(matches!(
        sign_fixture(&invalid, &key).verify(),
        Err(PoolError::InvalidName("device"))
    ));
}

#[test]
fn single_use_token_admits_once_and_never_travels_in_request() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 1);
    let node = NodeIdentity::generate().unwrap();
    let (join, nonce) = request(&token, &node);
    let body: Value = serde_json::from_str(&join.body).unwrap();
    assert!(body.get("secret").is_none());
    assert_eq!(body["token"], token.id.to_string());
    owner.admit(&join, &nonce, NOW).unwrap();
    let (second, nonce) = request(&token, &node);
    assert!(matches!(
        owner.admit(&second, &nonce, NOW),
        Err(PoolError::UsedToken)
    ));
    assert_eq!(owner.membership().membership().generation, 2);
}

#[test]
fn captured_request_cannot_answer_new_challenge() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 2);
    let (join, original) = request(&token, &NodeIdentity::generate().unwrap());
    owner.admit(&join, &original, NOW).unwrap();
    let challenge = generate_nonce().unwrap();
    assert!(matches!(
        owner.admit(&join, &challenge, NOW),
        Err(PoolError::WrongNonce)
    ));
}

#[test]
fn wrong_secret_and_wrong_signer_do_not_consume_token() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 1);
    let node = NodeIdentity::generate().unwrap();
    let mut wrong_secret = token.clone();
    wrong_secret.secret[0] ^= 1;
    let (wrong, nonce) = request(&wrong_secret, &node);
    assert!(matches!(
        owner.admit(&wrong, &nonce, NOW),
        Err(PoolError::JoinMac)
    ));

    let (valid, nonce) = request(&token, &node);
    let mut forged = valid.clone();
    let wrong_signer = NodeIdentity::generate().unwrap();
    let message = [b"bucle-join-v1\0".as_slice(), forged.body.as_bytes()].concat();
    forged.signature = hex(&wrong_signer.sign(&message));
    assert!(matches!(
        owner.admit(&forged, &nonce, NOW),
        Err(PoolError::JoinSignature)
    ));

    assert_eq!(owner.membership().membership().generation, 1);
    assert!(owner.membership().member(&node.id()).is_none());
    owner.admit(&valid, &nonce, NOW).unwrap();
}

#[test]
fn validly_authenticated_but_invalid_member_leaves_membership_and_token_unchanged() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 1);
    let node = NodeIdentity::generate().unwrap();
    let nonce = generate_nonce().unwrap();
    let invalid = JoinRequest::new(&token, nonce, &node, "", Vec::new()).unwrap();
    let before = owner.membership().signed().clone();
    assert!(matches!(
        owner.admit(&invalid, &nonce, NOW),
        Err(PoolError::InvalidName("node"))
    ));
    assert_eq!(owner.membership().signed(), &before);
    let (valid, challenge) = request(&token, &node);
    owner.admit(&valid, &challenge, NOW).unwrap();
    assert_eq!(owner.membership().membership().generation, 2);
}

#[test]
fn expired_revoked_unknown_and_wrong_pool_tokens_are_rejected() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 1);
    let node = NodeIdentity::generate().unwrap();
    let (join, nonce) = request(&token, &node);
    assert!(matches!(
        owner.admit(&join, &nonce, token.expires_at),
        Err(PoolError::ExpiredToken(110))
    ));
    owner.revoke_token(&token.id).unwrap();
    assert!(
        matches!(owner.admit(&join, &nonce, NOW), Err(PoolError::RevokedToken(id)) if id == token.id)
    );

    let mut unknown = token;
    unknown.id = TokenId::generate().unwrap();
    let (join, nonce) = request(&unknown, &node);
    assert!(
        matches!(owner.admit(&join, &nonce, NOW), Err(PoolError::UnknownToken(id)) if id == unknown.id)
    );
    assert!(matches!(
        owner.revoke_token(&unknown.id),
        Err(PoolError::UnknownToken(_))
    ));
    unknown.pool = PoolId::generate().unwrap();
    let (join, nonce) = request(&unknown, &node);
    assert!(matches!(
        owner.admit(&join, &nonce, NOW),
        Err(PoolError::WrongPool { .. })
    ));
}

#[test]
fn multi_use_token_admits_exactly_its_limit_and_keeps_members_sorted() {
    let (_, mut owner) = pool();
    let token = issue(&mut owner, 3);
    for _ in 0..3 {
        let node = NodeIdentity::generate().unwrap();
        let (join, nonce) = request(&token, &node);
        owner.admit(&join, &nonce, NOW).unwrap();
        assert!(owner.membership().authorize(&node.id()).is_ok());
    }
    let (join, nonce) = request(&token, &NodeIdentity::generate().unwrap());
    assert!(matches!(
        owner.admit(&join, &nonce, NOW),
        Err(PoolError::UsedToken)
    ));
    let membership = owner.membership().membership();
    assert_eq!(membership.members.len(), 4);
    assert_eq!(membership.generation, 4);
    assert!(membership.members.is_sorted_by_key(|member| member.node));
}

#[test]
fn rejoining_updates_member_and_rename_and_revoke_are_transactional() {
    let (owner_node, mut owner) = pool();
    let node = NodeIdentity::generate().unwrap();
    let token = issue(&mut owner, 2);
    let (join, nonce) = request(&token, &node);
    owner.admit(&join, &nonce, NOW).unwrap();
    let device = Device {
        name: "GPU".into(),
        memory_bytes: 8 << 30,
    };
    let nonce = generate_nonce().unwrap();
    let join = JoinRequest::new(&token, nonce, &node, "updated", vec![device.clone()]).unwrap();
    owner.admit(&join, &nonce, NOW).unwrap();
    let member = owner.membership().authorize(&node.id()).unwrap();
    assert_eq!(member.name, "updated");
    assert_eq!(member.devices, [device]);
    assert_eq!(owner.membership().membership().members.len(), 2);

    let before = owner.membership().signed().clone();
    let stranger = NodeIdentity::generate().unwrap();
    assert!(matches!(
        owner.revoke_member(&stranger.id()),
        Err(PoolError::NotMember { .. })
    ));
    assert!(matches!(
        owner.revoke_member(&owner_node.id()),
        Err(PoolError::RevokeOwner)
    ));
    assert!(matches!(
        owner.rename(&stranger.id(), "new"),
        Err(PoolError::NotMember { .. })
    ));
    assert!(matches!(
        owner.rename(&node.id(), ""),
        Err(PoolError::InvalidName("node"))
    ));
    assert_eq!(owner.membership().signed(), &before);
    let renamed = owner
        .rename(&node.id(), "renamed")
        .unwrap()
        .verify()
        .unwrap();
    assert_eq!(renamed.membership().generation, 4);
    assert_eq!(renamed.authorize(&node.id()).unwrap().name, "renamed");
}

#[test]
fn issuing_token_prunes_spent_and_expired_records_only_on_success() {
    let (_, mut owner) = pool();
    let elapsed = owner.issue_token(NOW, 1, 1).unwrap();
    let spent = issue(&mut owner, 1);
    let node = NodeIdentity::generate().unwrap();
    let (join, nonce) = request(&spent, &node);
    owner.admit(&join, &nonce, NOW).unwrap();

    assert!(matches!(
        owner.issue_token(NOW + 1, 0, 1),
        Err(PoolError::InvalidTokenLimits)
    ));
    assert!(matches!(
        owner.issue_token(NOW, 1, 0),
        Err(PoolError::InvalidTokenLimits)
    ));
    assert!(matches!(
        owner.issue_token(u64::MAX, 1, 1),
        Err(PoolError::TokenExpiryOverflow)
    ));
    assert!(matches!(
        owner.admit(&join, &nonce, NOW),
        Err(PoolError::UsedToken)
    ));
    let (expired, nonce) = request(&elapsed, &node);
    assert!(matches!(
        owner.admit(&expired, &nonce, NOW + 1),
        Err(PoolError::ExpiredToken(101))
    ));

    owner.issue_token(NOW + 1, 5, 1).unwrap();
    for token in [elapsed, spent] {
        assert!(
            matches!(owner.revoke_token(&token.id), Err(PoolError::UnknownToken(id)) if id == token.id)
        );
    }
}

#[test]
fn token_encoding_round_trips_and_rejects_garbage() {
    let (_, mut owner) = pool();
    let mut token = issue(&mut owner, 1);
    let encoded = token.encode().unwrap();
    assert_eq!(encoded, token.to_string());
    let payload = encoded.strip_prefix("bucle-join-").unwrap();
    assert!(
        payload
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    );
    assert_eq!(encoded.parse::<JoinToken>().unwrap(), token);
    for bad in [
        "garbage",
        "bucle-join-",
        "bucle-join-%%%%",
        "bucle-join-e30",
    ] {
        assert!(bad.parse::<JoinToken>().is_err());
    }
    token.addr = "no port".into();
    assert!(matches!(
        token.encode().unwrap().parse::<JoinToken>(),
        Err(PoolError::InvalidAddress)
    ));
}

#[test]
fn store_round_trips_public_membership_and_owner_state() {
    let root = private_tempdir();
    let dir = PoolDir::new(root.path());
    assert!(dir.load_membership().unwrap().is_none());
    assert!(dir.load_owner().unwrap().is_none());
    let (node, mut owner) = pool();
    let token = issue(&mut owner, 2);
    let revoked = issue(&mut owner, 1);
    owner.revoke_token(&revoked.id).unwrap();
    dir.save_owner(&owner).unwrap();
    dir.save_membership(owner.membership().signed()).unwrap();
    let mut replica = dir.load_membership().unwrap().unwrap();
    assert_eq!(replica.signed(), owner.membership().signed());
    assert_eq!(replica.authorize(&node.id()).unwrap().name, "owner");

    drop(owner);
    let mut loaded = dir.load_owner().unwrap().unwrap();
    assert_eq!(loaded.addr(), ADDR);
    assert_eq!(loaded.membership().signed(), replica.signed());
    assert!(matches!(
        loaded.revoke_member(&node.id()),
        Err(PoolError::RevokeOwner)
    ));
    let joiner = NodeIdentity::generate().unwrap();
    let (join, nonce) = request(&revoked, &joiner);
    assert!(matches!(
        loaded.admit(&join, &nonce, NOW),
        Err(PoolError::RevokedToken(_))
    ));
    let (join, nonce) = request(&token, &joiner);
    let signed = loaded.admit(&join, &nonce, NOW).unwrap();
    replica = replica.accept_update(&signed).unwrap();
    dir.save_membership(replica.signed()).unwrap();
    dir.save_owner(&loaded).unwrap();
    assert_eq!(dir.load_membership().unwrap().unwrap().signed(), &signed);
    let mut reloaded = dir.load_owner().unwrap().unwrap();
    assert_eq!(reloaded.membership().signed(), &signed);
    let (join, nonce) = request(&token, &joiner);
    reloaded.admit(&join, &nonce, NOW).unwrap();
    let (join, nonce) = request(&token, &joiner);
    assert!(matches!(
        reloaded.admit(&join, &nonce, NOW),
        Err(PoolError::UsedToken)
    ));
    assert_eq!(fs::read_dir(root.path().join("pool")).unwrap().count(), 2);
}

#[test]
fn store_checks_owner_secret_and_membership_signature_on_load() {
    let root = private_tempdir();
    let dir = PoolDir::new(root.path());
    let (_, owner) = pool();
    dir.save_owner(&owner).unwrap();
    dir.save_membership(owner.membership().signed()).unwrap();
    let mut invalid = owner.membership().signed().clone();
    invalid.signature.clear();
    assert!(matches!(
        dir.save_membership(&invalid),
        Err(PoolError::MembershipSignature)
    ));
    assert_eq!(
        dir.load_membership().unwrap().unwrap().signed(),
        owner.membership().signed()
    );
    let owner_file = root.path().join("pool/owner.json");
    let membership_file = root.path().join("pool/membership.json");
    let mut raw: Value = serde_json::from_slice(&fs::read(&owner_file).unwrap()).unwrap();
    raw["owner_secret"] = serde_json::to_value([42u8; 32]).unwrap();
    fs::write(&owner_file, serde_json::to_vec(&raw).unwrap()).unwrap();
    assert!(matches!(dir.load_owner(), Err(PoolError::StoredOwnerKey)));

    raw["membership"]["signature"] = Value::String("00".repeat(64));
    fs::write(&owner_file, serde_json::to_vec(&raw).unwrap()).unwrap();
    fs::write(
        &membership_file,
        serde_json::to_vec(&raw["membership"]).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        dir.load_owner(),
        Err(PoolError::MembershipSignature)
    ));
    assert!(matches!(
        dir.load_membership(),
        Err(PoolError::MembershipSignature)
    ));
}

#[cfg(unix)]
#[test]
fn private_files_keep_mode_0600_and_refuse_group_and_other_access() {
    use std::os::unix::fs::PermissionsExt;

    let root = private_tempdir();
    let path = root.path().join("config");
    let dir = PoolDir::new(&path);
    let node = dir.load_or_create_identity().unwrap();
    let owner = OwnerState::create(&node, "owner", Vec::new(), ADDR).unwrap();
    dir.save_owner(&owner).unwrap();
    dir.save_owner(&owner).unwrap();
    for private_dir in [&path, &path.join("pool")] {
        assert_eq!(
            fs::metadata(private_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
    let key = path.join("node.key");
    let owner_file = path.join("pool/owner.json");
    for private_file in [&key, &owner_file] {
        assert_eq!(
            fs::metadata(private_file).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    fs::set_permissions(&key, fs::Permissions::from_mode(0o640)).unwrap();
    fs::set_permissions(&owner_file, fs::Permissions::from_mode(0o604)).unwrap();
    assert!(
        matches!(dir.load_or_create_identity(), Err(PoolError::KeyPermissions(path)) if path == key)
    );
    assert!(matches!(dir.load_owner(), Err(PoolError::KeyPermissions(path)) if path == owner_file));
}

#[cfg(unix)]
#[test]
fn existing_group_or_world_accessible_directories_are_refused() {
    use std::os::unix::fs::PermissionsExt;

    let root = private_tempdir();
    let path = root.path().join("config");
    let dir = PoolDir::new(&path);
    let node = dir.load_or_create_identity().unwrap();
    let owner = OwnerState::create(&node, "owner", Vec::new(), ADDR).unwrap();
    dir.save_owner(&owner).unwrap();
    let pool = path.join("pool");

    fs::set_permissions(&path, fs::Permissions::from_mode(0o750)).unwrap();
    assert!(matches!(
        dir.load_or_create_identity(),
        Err(PoolError::Io {
            action: "use private directory",
            path: refused,
            source,
        }) if refused == path && source.kind() == io::ErrorKind::PermissionDenied
    ));

    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&pool, fs::Permissions::from_mode(0o705)).unwrap();
    assert!(matches!(
        dir.load_owner(),
        Err(PoolError::Io {
            action: "use private directory",
            path: refused,
            source,
        }) if refused == pool && source.kind() == io::ErrorKind::PermissionDenied
    ));
    assert!(matches!(
        dir.lock_owner(),
        Err(PoolError::Io {
            action: "use private directory",
            path: refused,
            source,
        }) if refused == pool && source.kind() == io::ErrorKind::PermissionDenied
    ));
}

#[test]
fn hostname_resolution_respects_the_connect_timeout() {
    let started = Instant::now();
    let result = crate::net::resolve_with("pool.example:4580", Duration::from_millis(100), |_| {
        thread::sleep(Duration::from_secs(2));
        Ok(vec!["127.0.0.1:4580".parse().unwrap()])
    });
    assert!(matches!(
        result,
        Err(PoolError::Network { source, .. }) if source.kind() == io::ErrorKind::TimedOut
    ));
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn refusals_send_generic_text_and_log_details_locally() {
    let (root, _member, _held) = enrollment();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            crate::net::serve_with(
                listener,
                PoolDir::new(root.path()),
                &shutdown,
                |event| events.lock().unwrap().push(event.to_owned()),
                1,
                |listener| listener.accept(),
            )
        });
        let stop = StopEnrollment {
            shutdown: &shutdown,
            addr,
        };
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream.write_all(b"not json\n").unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.contains(r#""type":"refused""#), "{line}");
        assert!(line.contains(r#""reason":"request refused""#), "{line}");
        assert!(!line.contains("invalid JSON"), "{line}");
        drop(stop);
        server.join().unwrap().unwrap();
    });
    let events = events.into_inner().unwrap();
    assert!(
        events
            .iter()
            .any(|event| event.starts_with("refused")
                && event.contains("invalid JSON for pool message")),
        "{events:?}"
    );
}

#[cfg(unix)]
#[test]
fn refusals_do_not_expose_local_paths() {
    use std::os::unix::fs::PermissionsExt;

    let (root, member, held) = enrollment();
    let pool = root.path().join("pool");
    fs::set_permissions(&pool, fs::Permissions::from_mode(0o755)).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            crate::net::serve_with(
                listener,
                PoolDir::new(root.path()),
                &shutdown,
                |event| events.lock().unwrap().push(event.to_owned()),
                1,
                |listener| listener.accept(),
            )
        });
        let stop = StopEnrollment {
            shutdown: &shutdown,
            addr,
        };
        let error = crate::net::fetch(&addr.to_string(), &member, &held).unwrap_err();
        let PoolError::Refused { reason } = error else {
            panic!("expected owner refusal, got {error}");
        };
        assert_eq!(reason, "request refused");
        drop(stop);
        server.join().unwrap().unwrap();
    });
    let events = events.into_inner().unwrap();
    assert!(
        events.iter().any(|event| event.starts_with("refused")
            && event.contains("use private directory")
            && event.contains("mode 0700")),
        "{events:?}"
    );
}
