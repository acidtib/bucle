use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bucle_pool::{OwnerState, PoolDir, PoolError, PoolId, net};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("bucle-pool-test-{}", PoolId::generate().unwrap()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("could not clean up {:?}: {error}", self.0);
        }
    }
}

struct StopServer<'a> {
    shutdown: &'a AtomicBool,
    addr: SocketAddr,
}

impl Drop for StopServer<'_> {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Err(error) = TcpStream::connect_timeout(&self.addr, Duration::from_secs(1)) {
            eprintln!("could not wake pool listener: {error}");
        }
    }
}

fn refusal(error: PoolError) -> String {
    match error {
        PoolError::Refused { reason } => reason,
        error => panic!("expected owner refusal, got {error}"),
    }
}

#[test]
fn join_fetch_and_refuse_on_loopback() {
    let owner_temp = TempDir::new();
    let member_temp = TempDir::new();
    let owner_dir = PoolDir::new(&owner_temp.0);
    let member_dir = PoolDir::new(&member_temp.0);
    let owner_node = owner_dir.load_or_create_identity().unwrap();
    let member_node = member_dir.load_or_create_identity().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let addr_text = addr.to_string();

    {
        let _lock = owner_dir.lock_owner().unwrap();
        let owner = OwnerState::create(&owner_node, "owner", Vec::new(), &addr_text).unwrap();
        owner_dir.save_owner(&owner).unwrap();
    }

    let shutdown = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());
    thread::scope(|scope| {
        let server = scope.spawn(|| {
            let server_dir = PoolDir::new(&owner_temp.0);
            net::serve_until(listener, server_dir, &shutdown, |event| {
                events.lock().unwrap().push(event.to_owned());
            })
        });
        let stop = StopServer {
            shutdown: &shutdown,
            addr,
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let (token, expired) = {
            let _lock = owner_dir.lock_owner().unwrap();
            let mut owner = owner_dir.load_owner().unwrap().unwrap();
            let token = owner.issue_token(now, 60, 1).unwrap();
            let expired = owner.issue_token(now - 60, 1, 1).unwrap();
            owner_dir.save_owner(&owner).unwrap();
            (token, expired)
        };

        let joined = net::join(&token, &member_node, "member", Vec::new()).unwrap();
        assert_eq!(joined.membership().generation, 2);
        assert_eq!(joined.membership().owner_node, owner_node.id());
        {
            let _lock = member_dir.lock_owner().unwrap();
            member_dir.save_member_addr(&token.addr).unwrap();
            member_dir.save_membership(joined.signed()).unwrap();
        }
        let held = member_dir.load_membership().unwrap().unwrap();
        let owner_addr = member_dir.load_member_addr().unwrap().unwrap();

        {
            let _lock = owner_dir.lock_owner().unwrap();
            let mut owner = owner_dir.load_owner().unwrap().unwrap();
            owner.rename(&member_node.id(), "renamed").unwrap();
            owner_dir.save_owner(&owner).unwrap();
        }
        let fetched = net::fetch(&owner_addr, &member_node, &held).unwrap();
        assert_eq!(fetched.membership().generation, 3);
        assert_eq!(fetched.membership().members.len(), 2);
        assert_eq!(fetched.authorize(&owner_node.id()).unwrap().name, "owner");
        assert_eq!(
            fetched.authorize(&member_node.id()).unwrap().name,
            "renamed"
        );
        assert!(owner_dir.load_membership().unwrap().is_none());
        assert_eq!(
            owner_dir
                .load_owner()
                .unwrap()
                .unwrap()
                .membership()
                .signed(),
            fetched.signed()
        );
        assert_eq!(
            refusal(net::join(&token, &member_node, "replay", Vec::new()).unwrap_err()),
            "join token already used"
        );

        {
            let _lock = owner_dir.lock_owner().unwrap();
            let mut owner = owner_dir.load_owner().unwrap().unwrap();
            owner.revoke_member(&member_node.id()).unwrap();
            owner_dir.save_owner(&owner).unwrap();
        }
        let stranger = bucle_pool::NodeIdentity::generate().unwrap();
        for node in [&member_node, &stranger] {
            assert_eq!(
                refusal(net::fetch(&owner_addr, node, &fetched).unwrap_err()),
                format!(
                    "node {} is not a member of pool {} (generation 4)",
                    node.id(),
                    token.pool
                )
            );
        }
        assert_eq!(
            refusal(net::join(&expired, &stranger, "expired", Vec::new()).unwrap_err()),
            format!("join token expired at {}", expired.expires_at)
        );

        for (input, reason) in [
            (b"not json\n".to_vec(), "invalid JSON for pool message"),
            (vec![b'x'; 64 * 1024], "64 KiB line limit"),
        ] {
            let mut stream = TcpStream::connect(addr).unwrap();
            let timeout = Some(Duration::from_secs(2));
            stream.set_read_timeout(timeout).unwrap();
            stream.set_write_timeout(timeout).unwrap();
            stream.write_all(&input).unwrap();
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert!(
                line.contains(r#""type":"refused""#) && line.contains(reason),
                "{line}"
            );
            assert_eq!(reader.read_line(&mut line).unwrap(), 0);
        }

        drop(stop);
        server.join().unwrap().unwrap();
    });

    let events = events.into_inner().unwrap();
    assert_eq!(events.len(), 8);
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("admitted"))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("served"))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.starts_with("refused"))
            .count(),
        6
    );
}
