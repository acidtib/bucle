use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use std::{env, fs};

use anyhow::{Context, Result, bail, ensure};
use bucle_pool::{
    Device, JoinToken, NodeId, OwnerState, PoolDir, PoolError, TokenId, VerifiedMembership,
    default_config_dir, net,
};
use clap::Subcommand;

const DEFAULT_PORT: u16 = 7741;
const STATUS_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Subcommand)]
pub enum PoolCommand {
    /// Create a pool and register this machine as its owner.
    Create {
        #[arg(long)]
        name: Option<String>,
        #[arg(long, value_name = "HOST:PORT")]
        addr: Option<String>,
    },
    /// Listen for join and membership requests on the owner machine.
    Serve {
        #[arg(long, value_name = "ADDR")]
        listen: Option<String>,
    },
    /// Issue a join token from the owner machine.
    Token {
        #[arg(long, default_value = "1h", value_parser = ttl_seconds)]
        ttl: u64,
        #[arg(long, default_value_t = 1)]
        uses: u32,
    },
    /// Join an existing pool with a token.
    Join {
        token: JoinToken,
        #[arg(long)]
        name: Option<String>,
    },
    /// Revoke a member or a join token from the owner machine.
    #[command(group(clap::ArgGroup::new("target").required(true).args(["node", "token"])))]
    Revoke {
        #[arg(value_name = "NODE")]
        node: Option<String>,
        #[arg(long, value_name = "ID")]
        token: Option<TokenId>,
    },
    /// Rename a member from the owner machine.
    Rename { node: String, name: String },
    /// Show pool membership and the devices each member registered.
    Status,
}

impl PoolCommand {
    pub fn run(&self) -> Result<()> {
        let dir = PoolDir::new(default_config_dir().context("locate Bucle config directory")?);
        match self {
            Self::Serve { listen } => serve(dir, listen.as_deref()),
            Self::Status => status(&dir),
            command => {
                let _lock = dir.lock_owner().context("lock pool state")?;
                command.mutate(&dir)
            }
        }
    }

    fn mutate(&self, dir: &PoolDir) -> Result<()> {
        match self {
            Self::Create { name, addr } => create(dir, name.as_deref(), addr.as_deref()),
            Self::Join { token, name } => join(dir, token, name.as_deref()),
            Self::Token { ttl, uses } => {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .context("read current time")?
                    .as_secs();
                let mut owner = load_owner(dir)?;
                let token = owner.issue_token(now, *ttl, *uses).context("issue token")?;
                dir.save_owner(&owner).context("save issued token")?;
                println!("{}", token.encode().context("encode join token")?);
                println!(
                    "Token {} expires at {} (Unix seconds)",
                    token.id, token.expires_at
                );
                Ok(())
            }
            Self::Revoke {
                token: Some(id), ..
            } => {
                let mut owner = load_owner(dir)?;
                owner.revoke_token(id).context("revoke join token")?;
                dir.save_owner(&owner).context("save revoked token")?;
                println!("Revoked token {id}");
                Ok(())
            }
            Self::Revoke {
                node: Some(node), ..
            } => {
                let mut owner = load_owner(dir)?;
                let id = resolve_node(owner.membership(), node)?;
                owner.revoke_member(&id).context("revoke pool member")?;
                dir.save_owner(&owner).context("save revocation")?;
                println!("Revoked node {id}");
                Ok(())
            }
            Self::Rename { node, name } => {
                let mut owner = load_owner(dir)?;
                let id = resolve_node(owner.membership(), node)?;
                owner.rename(&id, name).context("rename pool member")?;
                dir.save_owner(&owner).context("save renamed member")?;
                println!("Renamed node {id} to {name}");
                Ok(())
            }
            Self::Revoke { .. } => bail!("specify a node or --token ID"),
            Self::Serve { .. } | Self::Status => {
                bail!("this pool command does not change pool state")
            }
        }
    }
}

fn load_owner(dir: &PoolDir) -> Result<OwnerState> {
    dir.load_owner()
        .context("load pool owner state")?
        .context("this machine is not the pool owner")
}

fn require_unassigned(dir: &PoolDir) -> Result<()> {
    ensure!(
        dir.load_owner().context("load pool owner state")?.is_none()
            && dir
                .load_membership()
                .context("load pool membership")?
                .is_none(),
        "this machine already holds a pool"
    );
    Ok(())
}

fn create(dir: &PoolDir, name: Option<&str>, addr: Option<&str>) -> Result<()> {
    require_unassigned(dir)?;
    let node = dir
        .load_or_create_identity()
        .context("load node identity")?;
    let name = node_name(name)?;
    let addr = match addr {
        Some(addr) => addr.to_owned(),
        None => lan_addr()?,
    };
    let owner = OwnerState::create(&node, name, devices()?, addr).context("create pool")?;
    dir.save_owner(&owner).context("save pool owner state")?;
    println!(
        "Created pool {} at {}",
        owner.membership().membership().pool,
        owner.addr()
    );
    Ok(())
}

fn serve(dir: PoolDir, listen: Option<&str>) -> Result<()> {
    let owner = load_owner(&dir)?;
    let (_, port) = owner
        .addr()
        .rsplit_once(':')
        .context("owner address has no port")?;
    let default_listen = format!("0.0.0.0:{port}");
    let listen = listen.unwrap_or(&default_listen);
    let listener = TcpListener::bind(listen).with_context(|| format!("listen on {listen}"))?;
    println!("Listening for pool requests on {}", listener.local_addr()?);
    net::serve(listener, dir, |event| println!("{event}")).context("serve pool requests")
}

fn join(dir: &PoolDir, token: &JoinToken, name: Option<&str>) -> Result<()> {
    require_unassigned(dir)?;
    let node = dir
        .load_or_create_identity()
        .context("load node identity")?;
    let membership = net::join(token, &node, node_name(name)?, devices()?).context("join pool")?;
    // Publish the address first so a saved membership always has an address.
    dir.save_member_addr(&token.addr)
        .context("save pool owner address")?;
    dir.save_membership(membership.signed())
        .context("save pool membership")?;
    println!("Joined pool {} at {}", token.pool, token.addr);
    Ok(())
}

fn status(dir: &PoolDir) -> Result<()> {
    // Serialize refreshes so another status cannot overwrite a newer generation.
    let _lock = dir.lock_owner().context("lock pool state")?;
    if let Some(owner) = dir.load_owner().context("load pool owner state")? {
        let node = dir
            .load_or_create_identity()
            .context("load node identity")?;
        print_status(owner.membership(), owner.addr(), node.id());
        return Ok(());
    }
    let held = dir
        .load_membership()
        .context("load pool membership")?
        .context("this machine does not hold a pool")?;
    let addr = dir
        .load_member_addr()
        .context("load pool owner address")?
        .context("no owner address recorded for this pool")?;
    let node = dir
        .load_or_create_identity()
        .context("load node identity")?;
    let membership = match net::fetch_with_timeout(&addr, &node, &held, STATUS_TIMEOUT) {
        Ok(membership) => {
            if membership.membership().generation > held.membership().generation {
                dir.save_membership(membership.signed())
                    .context("save refreshed pool membership")?;
            }
            membership
        }
        Err(error @ PoolError::Network { .. }) => {
            eprintln!(
                "Pool owner at {addr} is unreachable; showing held generation {} ({error})",
                held.membership().generation
            );
            held
        }
        Err(error @ PoolError::Refused { .. }) => {
            return Err(error).context("this node is no longer a member");
        }
        Err(error) => return Err(error).context("refresh pool membership"),
    };
    print_status(&membership, &addr, node.id());
    Ok(())
}

fn print_status(held: &VerifiedMembership, addr: &str, local: NodeId) {
    let membership = held.membership();
    println!("Pool: {}", membership.pool);
    println!("Generation: {}", membership.generation);
    println!("Owner address: {addr}");
    for member in &membership.members {
        let this_node = if member.node == local {
            " [this node]"
        } else {
            ""
        };
        let owner_node = if member.node == membership.owner_node {
            " [owner]"
        } else {
            ""
        };
        let devices = member
            .devices
            .iter()
            .map(|device| {
                let gib = device.memory_bytes as f64 / (1_u64 << 30) as f64;
                format!("{} ({gib:.2} GiB)", device.name.escape_debug())
            })
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "{} {}{this_node}{owner_node}: {devices}",
            member.name.escape_debug(),
            member.node
        );
    }
}

fn resolve_node(held: &VerifiedMembership, target: &str) -> Result<NodeId> {
    ensure!(!target.is_empty(), "node selector cannot be empty");
    if let Ok(id) = target.parse::<NodeId>()
        && held.member(&id).is_some()
    {
        return Ok(id);
    }
    let mut matches = held
        .membership()
        .members
        .iter()
        .filter(|member| member.name == target || member.node.to_string().starts_with(target));
    let member = matches
        .next()
        .with_context(|| format!("no member matches {target:?}"))?;
    ensure!(
        matches.next().is_none(),
        "multiple members match {target:?}; use the full node ID"
    );
    Ok(member.node)
}

fn ttl_seconds(value: &str) -> Result<u64> {
    let (digits, suffix) = value
        .split_at_checked(value.len().saturating_sub(1))
        .context("TTL must have an s, m, h, or d suffix")?;
    let multiplier = match suffix {
        "s" => 1,
        "m" => 60,
        "h" => 60 * 60,
        "d" => 24 * 60 * 60,
        _ => bail!("TTL must have an s, m, h, or d suffix"),
    };
    let duration = digits
        .parse::<u64>()
        .context("TTL must be a positive whole number with an s, m, h, or d suffix")?;
    ensure!(duration > 0, "TTL must be positive");
    duration.checked_mul(multiplier).context("TTL is too large")
}

fn node_name(name: Option<&str>) -> Result<String> {
    if let Some(name) = name {
        return Ok(name.to_owned());
    }
    let hostname = fs::read_to_string("/etc/hostname")
        .ok()
        .into_iter()
        .chain(
            ["HOSTNAME", "COMPUTERNAME"]
                .into_iter()
                .filter_map(|key| env::var(key).ok()),
        )
        .find(|value| !value.trim().is_empty())
        .context("could not determine the hostname; pass --name")?;
    Ok(truncate_name(hostname.trim()).to_owned())
}

fn truncate_name(name: &str) -> &str {
    name.split_at(name.floor_char_boundary(64)).0
}

fn lan_addr() -> Result<String> {
    // UDP connect only selects an interface and does not send a packet.
    let addr = UdpSocket::bind("0.0.0.0:0")
        .and_then(|socket| {
            socket.connect("192.0.2.1:9")?;
            socket.local_addr()
        })
        .context("could not determine a LAN address; pass --addr HOST:PORT")?;
    Ok(SocketAddr::new(addr.ip(), DEFAULT_PORT).to_string())
}

fn devices() -> Result<Vec<Device>> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let memory_bytes = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            let total = info
                .lines()
                .find_map(|line| line.strip_prefix("MemTotal:"))?;
            total
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
        .unwrap_or(0);
    let cpu = vec![Device {
        name: format!("cpu ({threads} threads)"),
        memory_bytes,
    }];
    #[cfg(feature = "cuda")]
    return cuda_devices(cpu);
    #[cfg(not(feature = "cuda"))]
    Ok(cpu)
}

#[cfg(feature = "cuda")]
fn cuda_devices(mut devices: Vec<Device>) -> Result<Vec<Device>> {
    use cudarc::driver::{CudaContext, sys};

    // SAFETY: This only probes for a loadable CUDA driver.
    if !unsafe { sys::is_culib_present() } {
        eprintln!("CUDA devices skipped: could not find the CUDA driver library");
        return Ok(devices);
    }
    let count = match CudaContext::device_count() {
        Ok(count) => usize::try_from(count).context("invalid CUDA device count")?,
        Err(error) => {
            eprintln!("CUDA devices skipped: could not enumerate CUDA devices ({error})");
            return Ok(devices);
        }
    };
    for ordinal in 0..count {
        let device =
            CudaContext::new(ordinal).with_context(|| format!("open CUDA device {ordinal}"))?;
        let name = device
            .name()
            .with_context(|| format!("read CUDA device {ordinal} name"))?;
        let (_, total) = device
            .mem_get_info()
            .with_context(|| format!("read CUDA device {ordinal} memory"))?;
        devices.push(Device {
            name: truncate_name(&name).to_owned(),
            memory_bytes: total as u64,
        });
    }
    Ok(devices)
}
