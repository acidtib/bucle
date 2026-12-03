//! Filesystem storage for the node identity and pool state.

use std::env;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

use crate::identity::{encode_hex, random_bytes};
use crate::token::validate_address;
use crate::{
    NodeIdentity, OwnerState, PoolError, Result, SignedMembership, VerifiedMembership, json,
};

pub fn default_config_dir() -> Result<PathBuf> {
    fn env_path(key: &str) -> Option<PathBuf> {
        env::var_os(key)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    }

    if let Some(path) = env_path("BUCLE_CONFIG_DIR") {
        return Ok(path);
    }
    #[cfg(windows)]
    let fallback = || env_path("APPDATA");
    #[cfg(not(windows))]
    let fallback = || env_path("HOME").map(|home| home.join(".config"));
    env_path("XDG_CONFIG_HOME")
        .or_else(fallback)
        .map(|path| path.join("bucle"))
        .ok_or(PoolError::ConfigDirectory)
}

pub struct PoolDir {
    path: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct MemberFile {
    owner_addr: String,
}

impl PoolDir {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    fn check_private_dirs(&self) -> Result<()> {
        check_directory_permissions(&self.path)?;
        check_directory_permissions(&self.path.join("pool"))
    }

    /// Hold this file open across pool state changes, including the load and save.
    pub fn lock_owner(&self) -> Result<File> {
        self.check_private_dirs()?;
        let dir = self.path.join("pool");
        create_private_dir(&dir)?;
        let path = dir.join("owner.lock");
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        options.mode(0o600);
        let file = options
            .open(&path)
            .map_err(|source| io_error("open pool lock", &path, source))?;
        file.lock()
            .map_err(|source| io_error("lock pool state", &path, source))?;
        Ok(file)
    }

    pub fn load_member_addr(&self) -> Result<Option<String>> {
        self.check_private_dirs()?;
        let path = self.path.join("pool/member.json");
        let Some(file) = open_optional(&path, false)? else {
            return Ok(None);
        };
        let member: MemberFile = json(serde_json::from_reader(file), "member state")?;
        validate_address(&member.owner_addr)?;
        Ok(Some(member.owner_addr))
    }

    pub fn save_member_addr(&self, addr: &str) -> Result<()> {
        validate_address(addr)?;
        self.check_private_dirs()?;
        let dir = self.path.join("pool");
        let member = MemberFile {
            owner_addr: addr.to_owned(),
        };
        let bytes = json(serde_json::to_vec(&member), "member state")?;
        write_atomic(&dir, &dir.join("member.json"), &bytes, |temp, dest| {
            fs::rename(temp, dest)
        })
    }

    pub fn load_or_create_identity(&self) -> Result<NodeIdentity> {
        self.check_private_dirs()?;
        create_private_dir(&self.path)?;
        let path = self.path.join("node.key");
        if let Some(identity) = load_identity(&path)? {
            return Ok(identity);
        }

        let identity = NodeIdentity::generate()?;
        // Publish a complete file without replacing an identity created by a concurrent caller.
        write_atomic(&self.path, &path, identity.secret(), |temp, dest| {
            fs::hard_link(temp, dest)
        })
        .or_else(|error| match error {
            PoolError::Io {
                action: "publish file",
                source,
                ..
            } if source.kind() == io::ErrorKind::AlreadyExists => Ok(()),
            error => Err(error),
        })?;
        load_identity(&path)?.ok_or_else(|| {
            io_error(
                "read published node key",
                &path,
                io::Error::from(io::ErrorKind::NotFound),
            )
        })
    }

    /// Load and verify the stored document. Use `verify_pinned` on an initial join response
    /// before saving it here, and `accept_update` to check later generations before saving.
    pub fn load_membership(&self) -> Result<Option<VerifiedMembership>> {
        self.check_private_dirs()?;
        let path = self.path.join("pool/membership.json");
        let Some(file) = open_optional(&path, false)? else {
            return Ok(None);
        };
        let signed: SignedMembership = json(serde_json::from_reader(file), "signed membership")?;
        signed.verify().map(Some)
    }

    pub fn save_membership(&self, membership: &SignedMembership) -> Result<()> {
        membership.verify()?;
        self.check_private_dirs()?;
        let dir = self.path.join("pool");
        let bytes = json(serde_json::to_vec(membership), "signed membership")?;
        write_atomic(&dir, &dir.join("membership.json"), &bytes, |temp, dest| {
            fs::rename(temp, dest)
        })
    }

    pub fn load_owner(&self) -> Result<Option<OwnerState>> {
        self.check_private_dirs()?;
        let path = self.path.join("pool/owner.json");
        let Some(mut file) = open_optional(&path, true)? else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|source| io_error("read owner state", &path, source))?;
        OwnerState::decode_from_store(&bytes).map(Some)
    }

    pub fn save_owner(&self, owner: &OwnerState) -> Result<()> {
        // Do not commit a generation we cannot send to members.
        crate::net::check_membership_size(owner.membership().signed())?;
        self.check_private_dirs()?;
        let dir = self.path.join("pool");
        let bytes = owner.encode_for_store()?;
        write_atomic(&dir, &dir.join("owner.json"), &bytes, |temp, dest| {
            fs::rename(temp, dest)
        })
    }
}

fn load_identity(path: &Path) -> Result<Option<NodeIdentity>> {
    let Some(file) = open_optional(path, true)? else {
        return Ok(None);
    };
    let mut bytes = Vec::with_capacity(33);
    file.take(33)
        .read_to_end(&mut bytes)
        .map_err(|source| io_error("read node key", path, source))?;
    let secret = bytes
        .try_into()
        .map_err(|_| PoolError::NodeKeyLength(path.to_owned()))?;
    Ok(Some(NodeIdentity::from_secret(secret)))
}

fn open_optional(path: &Path, private: bool) -> Result<Option<File>> {
    if let Some(dir) = path.parent() {
        check_directory_permissions(dir)?;
    }
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(io_error("open file", path, source)),
    };
    if private {
        check_permissions(&file, path)?;
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn check_permissions(file: &File, path: &Path) -> Result<()> {
    let metadata = file
        .metadata()
        .map_err(|source| io_error("inspect key file permissions", path, source))?;
    if metadata.permissions().mode() & 0o077 != 0 {
        return Err(PoolError::KeyPermissions(path.to_owned()));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_permissions(_file: &File, _path: &Path) -> Result<()> {
    Ok(())
}

fn io_error(action: &'static str, path: &Path, source: io::Error) -> PoolError {
    PoolError::Io {
        action,
        path: path.to_owned(),
        source,
    }
}

fn create_private_dir(dir: &Path) -> Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    builder.mode(0o700);
    builder
        .create(dir)
        .map_err(|source| io_error("create private directory", dir, source))?;
    check_directory_permissions(dir)
}

#[cfg(unix)]
fn check_directory_permissions(dir: &Path) -> Result<()> {
    let metadata = match fs::metadata(dir) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(source) => return Err(io_error("inspect private directory", dir, source)),
    };
    if metadata.permissions().mode() & 0o077 != 0 {
        return Err(io_error(
            "use private directory",
            dir,
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "directory is accessible by group or others; restrict it to mode 0700",
            ),
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_directory_permissions(_dir: &Path) -> Result<()> {
    Ok(())
}

fn write_atomic(
    dir: &Path,
    dest: &Path,
    bytes: &[u8],
    publish: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> Result<()> {
    create_private_dir(dir)?;

    let name = encode_hex(&random_bytes::<16>()?);
    let temp = dir.join(format!(".bucle-{name}.tmp"));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options
        .open(&temp)
        .map_err(|source| io_error("create temporary file", &temp, source))?;

    let written = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|source| io_error("write and sync temporary file", &temp, source));
    drop(file);
    let published = written.and_then(|()| {
        publish(&temp, dest).map_err(|source| io_error("publish file", dest, source))
    });
    let cleaned = match fs::remove_file(&temp) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_error("remove temporary file", &temp, source)),
    };
    published.and(cleaned)
}
