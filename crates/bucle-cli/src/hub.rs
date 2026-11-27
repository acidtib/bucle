//! Model files from Hugging Face: `owner/repo`, `owner/repo:QUANT` or `owner/repo/path.gguf`.
//!
//! Files go into the standard Hugging Face cache, the one the `hf` CLI, `huggingface_hub` and
//! llama.cpp's `-hf` use, so a model fetched by any of them is reused here and the reverse:
//! `models--{owner}--{name}/blobs/{etag}` holds the content (an LFS file's etag is its
//! SHA-256), `snapshots/{commit}/{path}` links to it, and `refs/main` names the commit.
//! Downloads take the same `.locks/` file lock as `huggingface_hub`, resume after an
//! interruption, and are checked against the published SHA-256.

use std::{
    env,
    fs::{self, File, OpenOptions, TryLockError},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

const HUB: &str = "https://huggingface.co";
const REVISION: &str = "main";
/// Reconnections per download after a stall or a dropped connection.
const RETRIES: u32 = 5;
/// No byte for this long fails the read, so a dead connection is retried instead of hanging.
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// What a reference is fetched for, which decides the files it may pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Model,
    /// A DSpark drafter for `--draft`.
    Drafter,
}

impl Role {
    /// The quantization picked when a reference names none: the one Bucle is tested on.
    fn default_quant(self) -> &'static str {
        match self {
            Self::Model => "UD-Q4_K_XL",
            Self::Drafter => "Q8_0",
        }
    }

    /// Root GGUFs this role may pick by quantization.
    fn holds(self, path: &str) -> bool {
        let name = path.to_ascii_lowercase();
        let drafter = name.starts_with("dspark");
        !path.contains('/')
            && name.ends_with(".gguf")
            && match self {
                Self::Model => {
                    !drafter && !name.starts_with("mmproj") && !name.starts_with("imatrix")
                }
                Self::Drafter => drafter,
            }
    }
}

/// Which file of a repository a reference names.
#[derive(Debug, PartialEq, Eq)]
enum Selector {
    /// `owner/repo` alone.
    Default,
    /// `owner/repo:QUANT`: the root `.gguf` whose name ends in `-QUANT`.
    Quant(String),
    /// `owner/repo/path/to/file.gguf`.
    File(String),
}

#[derive(Debug, PartialEq, Eq)]
struct ModelRef {
    repo: String,
    selector: Selector,
    role: Role,
}

/// One file of a repository revision.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RemoteFile {
    path: String,
    size: u64,
    /// The cache's blob name: the SHA-256 for LFS files, the Git blob ID otherwise.
    etag: String,
    /// LFS files carry their SHA-256; small Git files only a size.
    sha256: Option<String>,
}

#[derive(Debug)]
struct Revision {
    commit: String,
    files: Vec<RemoteFile>,
}

/// A local path when it exists, otherwise a Hugging Face reference fetched into the cache.
pub fn local_or_pull(model: &str, role: Role) -> Result<PathBuf> {
    let path = Path::new(model);
    if path.exists() {
        return Ok(path.to_path_buf());
    }
    let missing = || {
        anyhow!(
            "no such file: {model} (a Hugging Face model is owner/repo, owner/repo:QUANT or \
             owner/repo/file.gguf)"
        )
    };
    let reference = ModelRef::parse(model, role).ok_or_else(missing)?;
    // `dir/sub/file.gguf` under a local directory is a mistyped path, not a repository.
    let local_dir = path
        .parent()
        .is_some_and(|dir| !dir.as_os_str().is_empty() && dir.is_dir());
    if matches!(reference.selector, Selector::File(_)) && local_dir {
        return Err(missing());
    }
    pull_ref(&reference)
}

/// Downloads a Hugging Face reference into the cache (if needed) and returns its path.
pub fn pull(model: &str, role: Role) -> Result<PathBuf> {
    let reference = ModelRef::parse(model, role).with_context(|| {
        format!("{model} is not owner/repo, owner/repo:QUANT or owner/repo/file.gguf")
    })?;
    pull_ref(&reference)
}

fn pull_ref(reference: &ModelRef) -> Result<PathBuf> {
    let cache = RepoCache::new(&hub_cache()?, &reference.repo);
    let client = Client::new();
    let revision = match client.revision(&reference.repo) {
        Ok(revision) => revision,
        Err(error) => {
            // Offline or unreachable: a file already cached for this reference still serves.
            if let Some(cached) = cache.cached(reference)? {
                eprintln!(
                    "warning: could not reach Hugging Face ({error:#}); using {}",
                    cached.display()
                );
                return Ok(cached);
            }
            return Err(error.context(format!(
                "could not reach Hugging Face for {}, and the cache holds no matching file",
                reference.repo
            )));
        }
    };
    let remote = reference.select(&revision.files, true)?;
    let snapshot = cache.snapshot(&revision.commit).join(&remote.path);
    // A snapshot file (a link, or a copy where symlinks are unavailable) already holds it.
    if !file_has_size(&snapshot, remote.size) {
        let _lock = cache.lock(&remote.etag)?;
        let blob = cache.blob(&remote.etag);
        if !file_has_size(&blob, remote.size) {
            let url = format!(
                "{}/{}/resolve/{}/{}",
                client.endpoint, reference.repo, revision.commit, remote.path
            );
            download(&client, &url, remote, &blob)?;
        }
        cache.link(&revision.commit, remote)?;
    }
    cache.write_ref(&revision.commit)?;
    Ok(snapshot)
}

fn file_has_size(path: &Path, size: u64) -> bool {
    fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() == size)
}

impl ModelRef {
    fn parse(text: &str, role: Role) -> Option<Self> {
        let valid = |part: &str| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        let (base, quant) = match text.split_once(':') {
            Some((base, quant)) => (base, Some(quant)),
            None => (text, None),
        };
        let mut parts = base.split('/');
        let (owner, name) = (parts.next()?, parts.next()?);
        let rest: Vec<&str> = parts.collect();
        if !valid(owner) || !valid(name) || !rest.iter().all(|part| valid(part)) {
            return None;
        }
        let repo = format!("{owner}/{name}");
        let selector = match (quant, rest.is_empty()) {
            (Some(quant), true) if valid(quant) => Selector::Quant(quant.to_string()),
            (None, true) if !name.ends_with(".gguf") => Selector::Default,
            (None, false) if base.ends_with(".gguf") => Selector::File(rest.join("/")),
            _ => return None,
        };
        Some(Self {
            repo,
            selector,
            role,
        })
    }

    /// Picks this reference's file from a revision's paths. With `lone_default`, a
    /// reference without a quantization also takes a repository's only candidate; the
    /// offline lookup passes false, since a cache holds only the files fetched so far.
    fn select<'a, F: AsRef<str>>(&self, files: &'a [F], lone_default: bool) -> Result<&'a F> {
        let file = match &self.selector {
            Selector::File(path) => files
                .iter()
                .find(|file| file.as_ref() == path)
                .with_context(|| format!("{} has no file {path}", self.repo))?,
            selector => {
                let candidates: Vec<&F> = files
                    .iter()
                    .filter(|file| self.role.holds(file.as_ref()))
                    .collect();
                let quant = match selector {
                    Selector::Quant(quant) => quant.as_str(),
                    _ => self.role.default_quant(),
                };
                let matches: Vec<&F> = candidates
                    .iter()
                    .copied()
                    .filter(|file| has_quant(file.as_ref(), quant))
                    .collect();
                match (matches.as_slice(), selector, candidates.as_slice()) {
                    ([file], _, _) => *file,
                    ([], Selector::Default, [file]) if lone_default => *file,
                    _ => {
                        let names: Vec<&str> =
                            candidates.iter().map(|file| file.as_ref()).collect();
                        bail!(
                            "{} has {} {} GGUF files matching {quant}; name one as {}:QUANT \
                             or {}/FILE. Files: {}",
                            self.repo,
                            matches.len(),
                            match self.role {
                                Role::Model => "model",
                                Role::Drafter => "DSpark",
                            },
                            self.repo,
                            self.repo,
                            if names.is_empty() {
                                "none".to_string()
                            } else {
                                names.join(", ")
                            }
                        )
                    }
                }
            }
        };
        ensure!(
            !is_split(file.as_ref()),
            "{} is part of a split GGUF, which Bucle does not load",
            file.as_ref()
        );
        Ok(file)
    }
}

impl AsRef<str> for RemoteFile {
    fn as_ref(&self) -> &str {
        &self.path
    }
}

fn has_quant(path: &str, quant: &str) -> bool {
    let name = path.to_ascii_lowercase();
    let stem = name.strip_suffix(".gguf").unwrap_or(&name);
    let quant = quant.to_ascii_lowercase();
    stem.strip_suffix(&quant)
        .is_some_and(|head| head.ends_with('-') || head.ends_with('.'))
}

fn is_split(path: &str) -> bool {
    let stem = path.strip_suffix(".gguf").unwrap_or(path);
    stem.rsplit_once("-of-").is_some_and(|(head, total)| {
        total.len() == 5
            && total.bytes().all(|b| b.is_ascii_digit())
            && head.rsplit_once('-').is_some_and(|(_, part)| {
                part.len() == 5 && part.bytes().all(|b| b.is_ascii_digit())
            })
    })
}

fn is_hash(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A repository path that stays inside a snapshot directory on every platform.
fn is_safe_path(path: &str) -> bool {
    !path.contains('\\')
        && !path.contains(':')
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// `GET /api/models/{repo}/revision/main?blobs=true`: the commit and every file with its size
/// and, for LFS files, SHA-256. The listing comes from the network (or an `HF_ENDPOINT`
/// mirror), so names and hashes are validated here, before any becomes a cache path.
fn parse_revision(text: &str) -> Result<Revision> {
    let revision: Value =
        serde_json::from_str(text).context("Hugging Face revision is not JSON")?;
    let commit = revision
        .get("sha")
        .and_then(Value::as_str)
        .filter(|sha| is_hash(sha, 40))
        .context("Hugging Face revision without a commit")?
        .to_ascii_lowercase();
    let siblings = revision
        .get("siblings")
        .and_then(Value::as_array)
        .context("Hugging Face revision without a file list")?;
    let mut files = Vec::new();
    for sibling in siblings {
        let path = sibling
            .get("rfilename")
            .and_then(Value::as_str)
            .context("file entry without a name")?;
        ensure!(
            is_safe_path(path),
            "unsafe file name in the listing: {path}"
        );
        let size = sibling
            .get("size")
            .and_then(Value::as_u64)
            .with_context(|| format!("file entry {path} without a size"))?;
        let sha256 = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256"))
            .and_then(Value::as_str)
            .filter(|sha| is_hash(sha, 64))
            .map(str::to_ascii_lowercase);
        let etag = match &sha256 {
            Some(sha256) => sha256.clone(),
            None => sibling
                .get("blobId")
                .and_then(Value::as_str)
                .filter(|id| is_hash(id, 40))
                .with_context(|| format!("file entry {path} without a blob ID"))?
                .to_ascii_lowercase(),
        };
        files.push(RemoteFile {
            path: path.to_string(),
            size,
            etag,
            sha256,
        });
    }
    Ok(Revision { commit, files })
}

/// `HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`.
fn hf_home() -> Result<PathBuf> {
    let var = |name| env::var_os(name).filter(|value| !value.is_empty());
    if let Some(home) = var("HF_HOME") {
        return Ok(PathBuf::from(home));
    }
    if let Some(cache) = var("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(cache).join("huggingface"));
    }
    let home = var("HOME").context("set HOME or HF_HUB_CACHE for the model cache")?;
    Ok(PathBuf::from(home).join(".cache").join("huggingface"))
}

/// `HF_HUB_CACHE`, else `$HF_HOME/hub`.
fn hub_cache() -> Result<PathBuf> {
    match env::var_os("HF_HUB_CACHE").filter(|value| !value.is_empty()) {
        Some(cache) => Ok(PathBuf::from(cache)),
        None => Ok(hf_home()?.join("hub")),
    }
}

/// `HF_TOKEN`, else the file at `HF_TOKEN_PATH`, else `$HF_HOME/token` (`hf auth login`).
fn token() -> Option<String> {
    if let Some(token) = env::var("HF_TOKEN").ok().filter(|token| !token.is_empty()) {
        return Some(token);
    }
    let path = match env::var_os("HF_TOKEN_PATH").filter(|path| !path.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => hf_home().ok()?.join("token"),
    };
    fs::read_to_string(path)
        .ok()
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// One repository's folder in the hub cache, and its lock folder.
struct RepoCache {
    dir: PathBuf,
    locks: PathBuf,
}

impl RepoCache {
    fn new(cache: &Path, repo: &str) -> Self {
        let name = format!("models--{}", repo.replace('/', "--"));
        Self {
            dir: cache.join(&name),
            locks: cache.join(".locks").join(name),
        }
    }

    fn blob(&self, etag: &str) -> PathBuf {
        self.dir.join("blobs").join(etag)
    }

    fn snapshot(&self, commit: &str) -> PathBuf {
        self.dir.join("snapshots").join(commit)
    }

    fn write_ref(&self, commit: &str) -> Result<()> {
        let refs = self.dir.join("refs");
        fs::create_dir_all(&refs)?;
        fs::write(refs.join(REVISION), commit)?;
        Ok(())
    }

    /// Holds `huggingface_hub`'s lock for one blob, so concurrent downloads of it (by Bucle
    /// or the `hf` CLI) wait for each other instead of writing one `.incomplete` file.
    fn lock(&self, etag: &str) -> Result<File> {
        fs::create_dir_all(&self.locks)?;
        let path = self.locks.join(format!("{etag}.lock"));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("could not open {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                eprintln!("waiting for another download of this file to finish");
                file.lock()?;
            }
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
        Ok(file)
    }

    /// Points `snapshots/{commit}/{path}` at the blob with a relative link, as the hub cache
    /// does, and returns it.
    fn link(&self, commit: &str, remote: &RemoteFile) -> Result<PathBuf> {
        let link = self.snapshot(commit).join(&remote.path);
        let parent = link.parent().context("snapshot path without a directory")?;
        fs::create_dir_all(parent)?;
        let depth = remote.path.matches('/').count() + 2;
        let target = PathBuf::from("../".repeat(depth))
            .join("blobs")
            .join(&remote.etag);
        if fs::symlink_metadata(&link).is_ok() {
            fs::remove_file(&link)?;
        }
        symlink(&target, &link).with_context(|| format!("could not link {}", link.display()))?;
        Ok(link)
    }

    /// A complete file in the cache for this reference, at the commit `refs/main` names.
    fn cached(&self, reference: &ModelRef) -> Result<Option<PathBuf>> {
        let Ok(commit) = fs::read_to_string(self.dir.join("refs").join(REVISION)) else {
            return Ok(None);
        };
        let snapshot = self.snapshot(commit.trim());
        let names: Vec<String> = match &reference.selector {
            Selector::File(path) => vec![path.clone()],
            _ => match fs::read_dir(&snapshot) {
                Ok(entries) => entries
                    .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
                    .collect(),
                Err(_) => return Ok(None),
            },
        };
        let Ok(name) = reference.select(&names, false) else {
            return Ok(None);
        };
        let path = snapshot.join(name);
        // `is_file` follows the link, so a dangling one (blob still downloading) is skipped.
        Ok(path.is_file().then_some(path))
    }
}

#[cfg(unix)]
fn symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(not(unix))]
fn symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    // Without symlinks the hub cache keeps a copy in the snapshot, as huggingface_hub does.
    // `pull_ref` finds the copy by size, so it is made once.
    let blob = link
        .parent()
        .map_or_else(|| target.to_path_buf(), |parent| parent.join(target));
    fs::copy(blob, link).map(|_| ())
}

fn incomplete_path(blob: &Path) -> PathBuf {
    let mut name = blob.as_os_str().to_owned();
    name.push(".incomplete");
    PathBuf::from(name)
}

/// Why one request of a download ended early.
enum Stopped {
    /// The connection: retried from the last byte written.
    Network(anyhow::Error),
    /// The disk or the data: not worth retrying.
    Fatal(anyhow::Error),
}

/// Downloads `url` into `blob` through `{blob}.incomplete`, resuming a partial file and
/// reconnecting after a stall or a dropped connection. The caller holds the blob's lock.
fn download(client: &Client, url: &str, remote: &RemoteFile, blob: &Path) -> Result<()> {
    let dir = blob.parent().context("blob path without a directory")?;
    fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
    let part = incomplete_path(blob);
    let name = remote.path.rsplit('/').next().unwrap_or(&remote.path);
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&part)
        .with_context(|| format!("could not open {}", part.display()))?;
    let mut have = file.metadata()?.len();
    if have > remote.size {
        file.set_len(0)?;
        have = 0;
    }
    let mut hasher = Sha256::new();
    if have > 0 {
        // Resume: the bytes already on disk count toward the checksum.
        eprintln!(
            "{name}: checking the {:.1} GB already downloaded",
            have as f64 / 1e9
        );
        hash_prefix(&part, have, &mut hasher)?;
    }
    let mut progress = Progress::new(name, have, remote.size);
    let mut failures = 0;
    while have < remote.size {
        let stopped = match receive(client, url, remote, &mut file, &mut hasher, &mut have) {
            Ok(()) if have < remote.size => Stopped::Network(anyhow!("connection closed early")),
            Ok(()) => break,
            Err(stopped) => stopped,
        };
        match stopped {
            Stopped::Network(error) if failures < RETRIES => {
                failures += 1;
                eprintln!("\n{name}: {error:#}; reconnecting ({failures} of {RETRIES})");
                thread::sleep(Duration::from_secs(1 << failures));
            }
            Stopped::Network(error) | Stopped::Fatal(error) => {
                progress.finish();
                return Err(error.context(format!(
                    "{name}: download stopped at {:.1} of {:.1} GB; run again to resume",
                    have as f64 / 1e9,
                    remote.size as f64 / 1e9
                )));
            }
        }
        progress.update(have);
    }
    progress.finish();
    drop(file);
    if let Some(expected) = &remote.sha256 {
        let actual = hex(&hasher.finalize());
        if &actual != expected {
            fs::remove_file(&part)?;
            bail!("{name} failed its SHA-256 check ({actual}, expected {expected}); removed it");
        }
    }
    fs::rename(&part, blob)
        .with_context(|| format!("could not move the download to {}", blob.display()))?;
    eprintln!("{name}: downloaded");
    Ok(())
}

/// One request: appends the body from byte `have` to `file`. `have` and `hasher` always
/// match what is on disk, so a retry continues where this one stopped.
fn receive(
    client: &Client,
    url: &str,
    remote: &RemoteFile,
    file: &mut File,
    hasher: &mut Sha256,
    have: &mut u64,
) -> Result<(), Stopped> {
    let name = remote.path.as_str();
    let (resumed, mut body) = client.get_from(url, *have).map_err(Stopped::Network)?;
    if !resumed && *have > 0 {
        // The server sent the whole file; start over.
        file.set_len(0)
            .map_err(|error| Stopped::Fatal(error.into()))?;
        *hasher = Sha256::new();
        *have = 0;
    }
    file.seek(SeekFrom::Start(*have))
        .map_err(|error| Stopped::Fatal(error.into()))?;
    let mut progress = Progress::quiet(name, *have, remote.size);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = match body.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => read,
            Err(error) => return Err(Stopped::Network(error.into())),
        };
        let chunk = buffer
            .get(..read)
            .ok_or_else(|| Stopped::Fatal(anyhow!("read past the buffer")))?;
        if *have + read as u64 > remote.size {
            return Err(Stopped::Fatal(anyhow!(
                "{name} is larger than Hugging Face lists"
            )));
        }
        // Unbuffered, so the file never lags `have` when the connection drops.
        file.write_all(chunk)
            .map_err(|error| Stopped::Fatal(error.into()))?;
        hasher.update(chunk);
        *have += read as u64;
        progress.update(*have);
    }
}

fn hash_prefix(path: &Path, len: u64, hasher: &mut Sha256) -> Result<()> {
    let mut file = File::open(path)?.take(len);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(());
        }
        hasher.update(buffer.get(..read).context("read past the buffer")?);
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

struct Progress<'a> {
    name: &'a str,
    total: u64,
    start: Instant,
    start_bytes: u64,
    shown: Instant,
}

impl<'a> Progress<'a> {
    fn new(name: &'a str, have: u64, total: u64) -> Self {
        if have > 0 && have < total {
            eprintln!("{name}: resuming at {:.1} GB", have as f64 / 1e9);
        }
        Self::quiet(name, have, total)
    }

    fn quiet(name: &'a str, have: u64, total: u64) -> Self {
        let now = Instant::now();
        Self {
            name,
            total,
            start: now,
            start_bytes: have,
            shown: now,
        }
    }

    fn update(&mut self, have: u64) {
        if self.shown.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.shown = Instant::now();
        let seconds = self.start.elapsed().as_secs_f64().max(1e-3);
        let rate = have.saturating_sub(self.start_bytes) as f64 / seconds;
        let name = self.name.rsplit('/').next().unwrap_or(self.name);
        eprint!(
            "\r{name}: {:.1} / {:.1} GB ({:.0}%), {:.0} MB/s   ",
            have as f64 / 1e9,
            self.total as f64 / 1e9,
            100.0 * have as f64 / self.total.max(1) as f64,
            rate / 1e6
        );
    }

    fn finish(&self) {
        if self.start_bytes < self.total {
            eprintln!();
        }
    }
}

struct Client {
    agent: ureq::Agent,
    /// `HF_ENDPOINT` (a mirror), else huggingface.co.
    endpoint: String,
    token: Option<String>,
}

impl Client {
    fn new() -> Self {
        // ureq never forwards Authorization across a redirect, so the token stays off the
        // signed CDN URLs that downloads redirect to. Only idle time is bounded: a slow
        // link still finishes, a dead one fails within IDLE_TIMEOUT and is retried.
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(IDLE_TIMEOUT))
            .timeout_per_read(Some(IDLE_TIMEOUT))
            .user_agent(concat!("bucle/", env!("CARGO_PKG_VERSION")))
            .http_status_as_error(false)
            .build()
            .into();
        let endpoint = env::var("HF_ENDPOINT")
            .ok()
            .filter(|endpoint| !endpoint.is_empty())
            .map_or_else(
                || HUB.to_string(),
                |endpoint| endpoint.trim_end_matches('/').to_string(),
            );
        Self {
            agent,
            endpoint,
            token: token(),
        }
    }

    fn request(&self, url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        let request = self.agent.get(url);
        match &self.token {
            Some(token) => request.header("Authorization", format!("Bearer {token}")),
            None => request,
        }
    }

    fn revision(&self, repo: &str) -> Result<Revision> {
        let url = format!(
            "{}/api/models/{repo}/revision/{REVISION}?blobs=true",
            self.endpoint
        );
        let mut response = self.request(&url).call()?;
        check_status(response.status().as_u16(), &url)?;
        // The default 10 MB limit fits any model card and file list.
        parse_revision(&response.body_mut().read_to_string()?)
            .with_context(|| format!("could not read {repo}'s file list"))
    }

    /// The body from byte `start` on, and whether the server honored the range.
    fn get_from(&self, url: &str, start: u64) -> Result<(bool, ureq::BodyReader<'static>)> {
        let mut request = self.request(url);
        if start > 0 {
            request = request.header("Range", format!("bytes={start}-"));
        }
        let response = request.call()?;
        let status = response.status().as_u16();
        check_status(status, url)?;
        Ok((status == 206, response.into_body().into_reader()))
    }
}

fn check_status(status: u16, url: &str) -> Result<()> {
    match status {
        200..=299 => Ok(()),
        401 | 403 => bail!(
            "Hugging Face refused {url} ({status}): the repository does not exist, or it is \
             gated or private (accept its terms on huggingface.co, then set HF_TOKEN or run \
             `hf auth login`)"
        ),
        404 => bail!("Hugging Face has no {url} (404)"),
        _ => bail!("Hugging Face returned {status} for {url}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(text: &str) -> ModelRef {
        ModelRef::parse(text, Role::Model).unwrap()
    }

    fn drafter(text: &str) -> ModelRef {
        ModelRef::parse(text, Role::Drafter).unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("bucle-hub-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    const UNSLOTH: [&str; 8] = [
        "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
        "dspark-Inkling-2-Mini-Q8_0_Old.gguf",
        "mmproj-F16.gguf",
        "imatrix.gguf",
        "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "README.md",
    ];

    #[test]
    fn parses_repo_quant_and_file_references() {
        assert_eq!(
            reference("unsloth/Inkling-2-Mini-GGUF"),
            ModelRef {
                repo: "unsloth/Inkling-2-Mini-GGUF".into(),
                selector: Selector::Default,
                role: Role::Model,
            }
        );
        assert_eq!(
            reference("unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL").selector,
            Selector::Quant("UD-Q4_K_XL".into())
        );
        assert_eq!(
            reference("unsloth/Inkling-2-Mini-GGUF/dspark/model.gguf").selector,
            Selector::File("dspark/model.gguf".into())
        );
        for local in [
            "model.gguf",
            "./models/model.gguf",
            "/abs/model.gguf",
            "models/model.gguf",
            "owner/repo/notes.txt",
            "owner/repo:",
            "owner//x.gguf",
            "owner/repo/../x.gguf",
        ] {
            assert_eq!(ModelRef::parse(local, Role::Model), None, "{local}");
        }
    }

    #[test]
    fn selects_the_quant_and_skips_projectors_and_drafters() -> Result<()> {
        let pick = |text: &str| reference(text).select(&UNSLOTH, true).copied();
        assert_eq!(pick("u/r:ud-q4_k_xl")?, "Inkling-2-Mini-UD-Q4_K_XL.gguf");
        assert_eq!(pick("u/r")?, "Inkling-2-Mini-UD-Q4_K_XL.gguf");
        assert_eq!(pick("u/r:Q4_K_M")?, "Inkling-2-Mini-UD-Q4_K_M.gguf");
        // Q8_0 only matches drafters, which are never a model pick.
        assert!(pick("u/r:Q8_0").is_err());
        assert!(pick("u/r:K_XL").is_err());
        assert_eq!(
            pick("u/r/dspark-Inkling-2-Mini-Q8_0.gguf")?,
            "dspark-Inkling-2-Mini-Q8_0.gguf"
        );
        Ok(())
    }

    #[test]
    fn drafter_references_pick_only_dspark_files() -> Result<()> {
        let pick = |text: &str| drafter(text).select(&UNSLOTH, true).copied();
        assert_eq!(pick("u/r")?, "dspark-Inkling-2-Mini-Q8_0.gguf");
        assert_eq!(pick("u/r:Q8_0_Old")?, "dspark-Inkling-2-Mini-Q8_0_Old.gguf");
        assert!(pick("u/r:UD-Q4_K_XL").is_err());
        Ok(())
    }

    #[test]
    fn a_lone_model_is_the_default_only_online_and_splits_are_refused() -> Result<()> {
        let lone = ["Other-Q5_K_M.gguf"];
        assert_eq!(*reference("u/r").select(&lone, true)?, "Other-Q5_K_M.gguf");
        // Offline, the cache may hold just one of the repository's files.
        assert!(reference("u/r").select(&lone, false).is_err());
        let split = ["Big-Q4_K_M-00001-of-00002.gguf"];
        assert!(is_split(split[0]));
        assert!(reference("u/r").select(&split, true).is_err());
        assert!(reference("u/r:Q4_K_M").select(&split, true).is_err());
        assert!(
            reference("u/r/Big-Q4_K_M-00001-of-00002.gguf")
                .select(&split, true)
                .is_err()
        );
        assert!(!is_split("Inkling-2-Mini-UD-Q4_K_XL.gguf"));
        Ok(())
    }

    #[test]
    fn parses_a_revision_with_lfs_checksums() -> Result<()> {
        let revision = r#"{"sha":"8078D149286EEC7193795413B9E0643DA6D11FA1","siblings":[
            {"rfilename":"README.md","blobId":"9756459c569a4eba5725034f97b0ad1663a072ad","size":4144},
            {"rfilename":"m-UD-Q4_K_XL.gguf","blobId":"82564d96f647d172d8726285329b86d6faec9b05",
             "size":17629760736,"lfs":{"sha256":
             "E64276656F072E9B2197A61723667CBDB71DA66A716FFD966E572C21088F3CD3",
             "size":17629760736,"pointerSize":136}}]}"#;
        let revision = parse_revision(revision)?;
        assert_eq!(revision.commit, "8078d149286eec7193795413b9e0643da6d11fa1");
        assert_eq!(revision.files[0].sha256, None);
        assert_eq!(
            revision.files[0].etag,
            "9756459c569a4eba5725034f97b0ad1663a072ad"
        );
        let model = &revision.files[1];
        assert_eq!(model.size, 17_629_760_736);
        assert_eq!(
            model.etag,
            "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"
        );
        assert_eq!(model.sha256.as_deref(), Some(model.etag.as_str()));
        Ok(())
    }

    #[test]
    fn refuses_file_names_that_leave_the_snapshot() {
        for name in [
            "../evil-UD-Q4_K_XL.gguf",
            "a/../../evil.gguf",
            "..\\..\\evil-UD-Q4_K_XL.gguf",
            "/etc/evil.gguf",
            "C:evil.gguf",
            "a//b.gguf",
            "./a.gguf",
        ] {
            let listing = format!(
                r#"{{"sha":"8078d149286eec7193795413b9e0643da6d11fa1","siblings":[
                {{"rfilename":{},"blobId":"9756459c569a4eba5725034f97b0ad1663a072ad","size":1}}]}}"#,
                serde_json::to_string(name).unwrap()
            );
            assert!(parse_revision(&listing).is_err(), "{name}");
        }
    }

    #[test]
    fn links_snapshots_to_blobs_like_the_hub_cache() -> Result<()> {
        let root = scratch("layout");
        let cache = RepoCache::new(&root, "unsloth/Inkling-2-Mini-GGUF");
        let commit = "8078d149286eec7193795413b9e0643da6d11fa1";
        let blob = cache.blob("abc123");
        fs::create_dir_all(blob.parent().unwrap())?;
        fs::write(&blob, b"gguf")?;
        let file = |path: &str| RemoteFile {
            path: path.into(),
            size: 4,
            etag: "abc123".into(),
            sha256: None,
        };
        // Nothing is cached until refs/main names a commit.
        assert_eq!(cache.cached(&reference("u/r:Q4_K_M"))?, None);
        let model = cache.link(commit, &file("m-Q4_K_M.gguf"))?;
        let nested = cache.link(commit, &file("dspark/d-Q8_0.gguf"))?;
        cache.write_ref(commit)?;
        let repo = root.join("models--unsloth--Inkling-2-Mini-GGUF");
        assert_eq!(
            model,
            repo.join("snapshots").join(commit).join("m-Q4_K_M.gguf")
        );
        assert_eq!(fs::read_link(&model)?, PathBuf::from("../../blobs/abc123"));
        assert_eq!(
            fs::read_link(&nested)?,
            PathBuf::from("../../../blobs/abc123")
        );
        assert_eq!(fs::read(&model)?, b"gguf");
        assert_eq!(fs::read(&nested)?, b"gguf");
        assert_eq!(fs::read_to_string(repo.join("refs/main"))?, commit);
        assert!(file_has_size(&model, 4) && !file_has_size(&model, 5));
        // Relinking replaces the link; the offline lookup finds both references.
        assert_eq!(cache.link(commit, &file("m-Q4_K_M.gguf"))?, model);
        assert_eq!(cache.cached(&reference("u/r:Q4_K_M"))?, Some(model));
        assert_eq!(
            cache.cached(&reference("u/r/dspark/d-Q8_0.gguf"))?,
            Some(nested)
        );
        assert_eq!(cache.cached(&reference("u/r:Q8_0"))?, None);
        // Offline, `u/r` means UD-Q4_K_XL, never the one model that happens to be cached.
        assert_eq!(cache.cached(&reference("u/r"))?, None);
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn a_second_lock_on_a_blob_waits_for_the_first() -> Result<()> {
        let root = scratch("lock");
        let cache = RepoCache::new(&root, "u/r");
        let first = cache.lock("abc123")?;
        let path = root.join(".locks/models--u--r/abc123.lock");
        let second = File::open(&path)?;
        assert!(matches!(second.try_lock(), Err(TryLockError::WouldBlock)));
        drop(first);
        assert!(second.try_lock().is_ok());
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    /// Answers GETs with `body`, honoring `Range: bytes=N-` unless `ranges` is off. With
    /// `cut`, the first answer stops after that many bytes, as a dropped connection does,
    /// and a second request is served.
    fn serve(
        body: Vec<u8>,
        ranges: bool,
        cut: Option<usize>,
    ) -> (String, std::thread::JoinHandle<()>) {
        use std::io::{BufRead, BufReader};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file.gguf", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            for request in 0..if cut.is_some() { 2 } else { 1 } {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut start = None;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        start = range.trim().trim_end_matches('-').parse::<usize>().ok();
                    }
                }
                let (status, bytes) = match start.filter(|_| ranges) {
                    Some(start) => ("206 Partial Content", &body[start..]),
                    None => ("200 OK", &body[..]),
                };
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    bytes.len()
                )
                .unwrap();
                let sent = match cut {
                    Some(cut) if request == 0 => &bytes[..cut],
                    _ => bytes,
                };
                // The client may give up on a cut answer first; that is the point.
                let _ = stream.write_all(sent);
            }
        });
        (url, handle)
    }

    fn remote(body: &[u8]) -> RemoteFile {
        let sha256 = hex(&Sha256::digest(body));
        RemoteFile {
            path: "file.gguf".into(),
            size: body.len() as u64,
            etag: sha256.clone(),
            sha256: Some(sha256),
        }
    }

    #[test]
    fn downloads_resume_reconnect_and_verify() -> Result<()> {
        let dir = scratch("download");
        let body: Vec<u8> = (0..3_000_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let client = Client::new();
        for (case, prefix, ranges, cut) in [
            ("fresh", 0, true, None),
            ("resume", 1_234_567, true, None),
            ("ignored", 1_234_567, false, None),
            ("dropped", 0, true, Some(2_000_000)),
        ] {
            let blob = dir.join(case);
            fs::write(incomplete_path(&blob), &body[..prefix])?;
            let (url, server) = serve(body.clone(), ranges, cut);
            download(&client, &url, &remote(&body), &blob)?;
            server.join().unwrap();
            assert_eq!(fs::read(&blob)?, body, "{case}");
            assert!(!incomplete_path(&blob).exists(), "{case}");
        }
        // A wrong checksum removes the download instead of keeping it.
        let blob = dir.join("bad");
        let mut wrong = remote(&body);
        wrong.sha256 = Some("0".repeat(64));
        let (url, server) = serve(body.clone(), true, None);
        assert!(download(&client, &url, &wrong, &blob).is_err());
        server.join().unwrap();
        assert!(!blob.exists() && !incomplete_path(&blob).exists());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
