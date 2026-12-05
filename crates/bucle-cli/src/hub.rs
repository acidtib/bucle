//! Model files from Hugging Face: `owner/repo`, `owner/repo:QUANT` or `owner/repo/path.gguf`.
//!
//! Files go into the standard Hugging Face cache, the one the `hf` CLI, `huggingface_hub` and
//! llama.cpp's `-hf` use, so a model fetched by any of them is reused here and the reverse:
//! `models--{owner}--{name}/blobs/{etag}` holds the content (an LFS file's etag is its
//! SHA-256), `snapshots/{commit}/{path}` links to it, and `refs/main` names the commit.
//! Downloads take the same `.locks/` file lock as `huggingface_hub`, resume after an
//! interruption, and are checked against the published SHA-256.

use std::{
    collections::BTreeSet,
    env,
    ffi::OsStr,
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, MutexGuard},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const HUB: &str = "https://huggingface.co";
const REVISION: &str = "main";
/// Reconnections per download after a stall or a dropped connection.
const RETRIES: u32 = 5;
/// No byte for this long fails the read, so a dead connection is retried instead of hanging.
const IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const CHUNK_SIZE: u64 = 64 << 20;
const DOWNLOAD_CONNECTIONS: &str = "BUCLE_DOWNLOAD_CONNECTIONS";
const DEFAULT_CONNECTIONS: usize = 8;
const RETRY_BASE: Duration = Duration::from_secs(1);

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
pub fn local_or_pull(model: &OsStr, role: Role) -> Result<PathBuf> {
    let path = Path::new(model);
    if path.exists() {
        return Ok(path.to_path_buf());
    }
    let missing = || {
        anyhow!(
            "no such file: {} (a Hugging Face model is owner/repo, owner/repo:QUANT or \
             owner/repo/file.gguf)",
            path.display()
        )
    };
    let reference = model
        .to_str()
        .and_then(|model| ModelRef::parse(model, role))
        .ok_or_else(missing)?;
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
            // An answer from the server (401, 404, a bad listing) is reported as it is.
            let unreachable = error.downcast_ref::<ureq::Error>().is_some();
            if unreachable && let Some(cached) = cache.cached(reference)? {
                eprintln!(
                    "warning: could not reach Hugging Face ({error:#}); using {}",
                    cached.display()
                );
                return Ok(cached);
            }
            if !unreachable {
                return Err(error);
            }
            return Err(error.context(format!(
                "could not reach Hugging Face for {}, and the cache holds no matching file",
                reference.repo
            )));
        }
    };
    let remote = reference.select(&revision.files, true)?;
    let snapshot = fetch(&client, &cache, &reference.repo, &revision.commit, remote)?;
    if reference.role == Role::Model
        && let Some(projector) = pick_projector(&revision.files)
        && let Err(error) = fetch(
            &client,
            &cache,
            &reference.repo,
            &revision.commit,
            projector,
        )
    {
        eprintln!(
            "warning: could not download the vision projector {}: {error:#}; images will be \
             replaced with a note",
            projector.path
        );
    }
    cache.write_ref(&revision.commit)?;
    Ok(snapshot)
}

fn fetch(
    client: &Client,
    cache: &RepoCache,
    repo: &str,
    commit: &str,
    remote: &RemoteFile,
) -> Result<PathBuf> {
    let snapshot = cache.snapshot(commit).join(&remote.path);
    if !file_has_size(&snapshot, remote.size) {
        let _lock = cache.lock(&remote.etag)?;
        let blob = cache.blob(&remote.etag);
        if !file_has_size(&blob, remote.size) {
            let url = format!(
                "{}/{repo}/resolve/{commit}/{}",
                client.endpoint,
                encode_path(&remote.path)
            );
            download(client, &url, remote, &blob)?;
        }
        cache.link(commit, remote)?;
    }
    Ok(snapshot)
}

pub(crate) fn pick_projector<F: AsRef<str>>(files: &[F]) -> Option<&F> {
    let rank = |name: &str| {
        let name = name.to_ascii_lowercase();
        if name.contains("bf16") {
            1
        } else if name.contains("f16") {
            0
        } else if name.contains("f32") {
            2
        } else if name.contains("q8_0") {
            3
        } else {
            4
        }
    };
    files
        .iter()
        .filter(|file| {
            let name = file.as_ref().to_ascii_lowercase();
            !name.contains('/') && name.starts_with("mmproj") && name.ends_with(".gguf")
        })
        .min_by(|left, right| {
            rank(left.as_ref())
                .cmp(&rank(right.as_ref()))
                .then_with(|| left.as_ref().cmp(right.as_ref()))
        })
}

const MAX_HEADER: u64 = 128 << 20;
const PLAN_FILE: &str = "bucle-plan";

fn plan_path(repo: &str) -> Result<PathBuf> {
    let reference = ModelRef::parse(repo, Role::Model)
        .filter(|reference| reference.selector == Selector::Default)
        .with_context(|| format!("{repo} is not owner/repo"))?;
    Ok(RepoCache::new(&hub_cache()?, &reference.repo)
        .dir
        .join(PLAN_FILE))
}

pub fn planned(repo: &str, identity: &str) -> Option<String> {
    let text = fs::read_to_string(plan_path(repo).ok()?).ok()?;
    parse_plan(&text, identity)
}

fn parse_plan(text: &str, identity: &str) -> Option<String> {
    let mut lines = text.lines();
    let name = lines.next()?.trim();
    let stored = lines.next()?.trim();
    (stored == identity && Role::Model.holds(name) && is_safe_path(name)).then(|| name.to_string())
}

pub fn remember_plan(repo: &str, name: &str, identity: &str) -> Result<()> {
    let path = plan_path(repo)?;
    fs::create_dir_all(path.parent().context("plan directory")?)?;
    fs::write(&path, format!("{name}\n{identity}\n"))
        .with_context(|| format!("write {}", path.display()))
}

pub struct HeaderSource {
    pub name: String,
    pub size: u64,
    origin: HeaderOrigin,
}

enum HeaderOrigin {
    Cache(PathBuf),
    Remote(String),
}

pub fn read_header<T>(
    mut reader: impl Read,
    size: u64,
    parse: impl Fn(&[u8], u64) -> Result<T>,
) -> Result<T> {
    let mut bytes = Vec::new();
    let mut limit: u64 = 1 << 20;
    loop {
        let want = limit.min(size).min(MAX_HEADER) - bytes.len() as u64;
        let read = (&mut reader).take(want).read_to_end(&mut bytes)? as u64;
        match parse(&bytes, size) {
            Ok(parsed) => return Ok(parsed),
            Err(error) if read < want || bytes.len() as u64 >= size.min(MAX_HEADER) => {
                return Err(error.context("could not read the GGUF header"));
            }
            Err(_) => limit *= 2,
        }
    }
}

pub fn read_file_header<T>(path: &Path, parse: impl Fn(&[u8], u64) -> Result<T>) -> Result<T> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let size = file.metadata()?.len();
    read_header(file, size, parse)
}

pub fn repo_header_sources(repo: &str) -> Result<Vec<HeaderSource>> {
    let reference = ModelRef::parse(repo, Role::Model)
        .filter(|reference| reference.selector == Selector::Default)
        .with_context(|| format!("{repo} is not owner/repo"))?;
    let client = Client::new();
    let revision = client.revision(&reference.repo)?;
    let cache = RepoCache::new(&hub_cache()?, &reference.repo);
    let mut sources = Vec::new();
    for remote in revision
        .files
        .iter()
        .filter(|file| Role::Model.holds(&file.path))
    {
        let local = [
            cache.snapshot(&revision.commit).join(&remote.path),
            cache.blob(&remote.etag),
        ]
        .into_iter()
        .find(|path| file_has_size(path, remote.size));
        let origin = match local {
            Some(path) => HeaderOrigin::Cache(path),
            None => HeaderOrigin::Remote(format!(
                "{}/{}/resolve/{}/{}",
                client.endpoint,
                reference.repo,
                revision.commit,
                encode_path(&remote.path)
            )),
        };
        sources.push(HeaderSource {
            name: remote.path.clone(),
            size: remote.size,
            origin,
        });
    }
    ensure!(!sources.is_empty(), "{repo} has no root GGUF model files");
    Ok(sources)
}

pub fn read_header_source<T>(
    source: &HeaderSource,
    parse: impl Fn(&[u8], u64) -> Result<T>,
) -> Result<T> {
    match &source.origin {
        HeaderOrigin::Cache(path) => read_file_header(path, parse),
        HeaderOrigin::Remote(url) => {
            let client = Client::new();
            client
                .get_from(url, 0)
                .and_then(|(_, body)| read_header(body, source.size, parse))
        }
    }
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
        if !valid(owner) || !valid(name) {
            return None;
        }
        let file = rest.join("/");
        if !rest.is_empty() && !is_safe_path(&file) {
            return None;
        }
        let repo = format!("{owner}/{name}");
        let selector = match (quant, rest.is_empty()) {
            (Some(quant), true) if valid(quant) => Selector::Quant(quant.to_string()),
            (None, true) if !name.ends_with(".gguf") => Selector::Default,
            (None, false) if file.to_ascii_lowercase().ends_with(".gguf") => Selector::File(file),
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

/// Percent-encodes a repository path for a URL, keeping its `/` separators, as
/// huggingface_hub does.
fn encode_path(path: &str) -> String {
    let mut url = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            url.push(char::from(byte));
        } else {
            url.push_str(&format!("%{byte:02X}"));
        }
    }
    url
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
/// mirror), so names and hashes are validated here, before any becomes a cache path. An
/// entry that fails is left out, so it can never be picked, and the rest stay usable.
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
        let Some(path) = sibling
            .get("rfilename")
            .and_then(Value::as_str)
            .filter(|path| is_safe_path(path))
        else {
            continue;
        };
        let Some(size) = sibling.get("size").and_then(Value::as_u64) else {
            continue;
        };
        let sha256 = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256"))
            .and_then(Value::as_str)
            .filter(|sha| is_hash(sha, 64))
            .map(str::to_ascii_lowercase);
        let etag = match &sha256 {
            Some(sha256) => sha256.clone(),
            None => match sibling
                .get("blobId")
                .and_then(Value::as_str)
                .filter(|id| is_hash(id, 40))
            {
                Some(id) => id.to_ascii_lowercase(),
                None => continue,
            },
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
    // Without symlinks the snapshot gets a hard link to the blob (a copy only where hard links
    // fail too), so the file is stored once. `pull_ref` finds it by size, so it is made once.
    let blob = link
        .parent()
        .map_or_else(|| target.to_path_buf(), |parent| parent.join(target));
    fs::hard_link(&blob, link).or_else(|_| fs::copy(&blob, link).map(|_| ()))
}

fn incomplete_path(blob: &Path) -> PathBuf {
    with_suffix(blob, ".incomplete")
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// Why one request of a download ended early.
enum Stopped {
    /// The connection: retried from the last byte written.
    Network(anyhow::Error),
    /// The disk or the data: not worth retrying.
    Fatal(anyhow::Error),
}

impl Stopped {
    fn fatal(error: impl Into<anyhow::Error>) -> Self {
        Self::Fatal(error.into())
    }

    fn request(error: anyhow::Error) -> Self {
        match error.downcast_ref::<HttpStatus>() {
            Some(status) if !status.retryable() => Self::Fatal(error),
            _ => Self::Network(error),
        }
    }
}

/// A `.incomplete` file with the SHA-256 and length of what it holds, kept in step so a
/// retry continues where the last request stopped.
struct Partial {
    file: File,
    hasher: Sha256,
    len: u64,
}

impl Partial {
    /// Opens `path`, hashing what an earlier run left in it (anything longer than `size`
    /// is dropped).
    fn open(path: &Path, size: u64, name: &str) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("could not open {}", path.display()))?;
        let mut partial = Self {
            file,
            hasher: Sha256::new(),
            len: 0,
        };
        let len = partial.file.metadata()?.len();
        if len > size {
            partial.restart()?;
        } else if len > 0 {
            eprintln!(
                "{name}: checking the {:.1} GB already downloaded",
                len as f64 / 1e9
            );
            update_hash((&partial.file).take(len), &mut partial.hasher)?;
            partial.len = len;
        }
        Ok(partial)
    }

    fn restart(&mut self) -> std::io::Result<()> {
        self.file.set_len(0)?;
        self.hasher = Sha256::new();
        self.len = 0;
        Ok(())
    }

    /// Unbuffered, so the file never lags `len` when the connection drops.
    fn append(&mut self, chunk: &[u8]) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(self.len))?;
        self.file.write_all(chunk)?;
        self.hasher.update(chunk);
        self.len += chunk.len() as u64;
        Ok(())
    }
}

/// Downloads `url` into `blob` through `{blob}.incomplete`, resuming a partial file and
/// reconnecting after a stall or a dropped connection. The caller holds the blob's lock.
fn download(client: &Client, url: &str, remote: &RemoteFile, blob: &Path) -> Result<()> {
    let connections = match env::var(DOWNLOAD_CONNECTIONS) {
        Ok(value) => parse_connections(&value)?,
        Err(env::VarError::NotPresent) => DEFAULT_CONNECTIONS,
        Err(error) => return Err(error).context(DOWNLOAD_CONNECTIONS),
    };
    download_with(client, url, remote, blob, CHUNK_SIZE, connections)
}

fn parse_connections(value: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .ok()
        .filter(|count| (1..=64).contains(count))
        .with_context(|| format!("{DOWNLOAD_CONNECTIONS} must be an integer from 1 to 64"))
}

enum DownloadMode {
    Stream,
    Parallel {
        chunk_size: u64,
        workers: usize,
        retry_base: Duration,
    },
}

fn download_with(
    client: &Client,
    url: &str,
    remote: &RemoteFile,
    blob: &Path,
    chunk_size: u64,
    connections: usize,
) -> Result<()> {
    let mode = if connections == 1 {
        DownloadMode::Stream
    } else {
        DownloadMode::Parallel {
            chunk_size,
            workers: connections,
            retry_base: RETRY_BASE,
        }
    };
    download_with_mode(client, url, remote, blob, mode)
}

fn download_with_mode(
    client: &Client,
    url: &str,
    remote: &RemoteFile,
    blob: &Path,
    mode: DownloadMode,
) -> Result<()> {
    let dir = blob.parent().context("blob path without a directory")?;
    fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
    let part = incomplete_path(blob);
    let parallel_part = with_suffix(blob, ".parallel.incomplete");
    let journal_path = with_suffix(&parallel_part, ".chunks");
    let name = remote.path.rsplit('/').next().unwrap_or(&remote.path);
    let stream_len = fs::metadata(&part).map_or(0, |metadata| metadata.len());
    if let DownloadMode::Parallel {
        chunk_size,
        workers,
        retry_base,
    } = mode
        && remote.size > chunk_size
        && (stream_len == 0
            || ChunkJournal::read_valid(&parallel_part, &journal_path, remote, chunk_size)?
                .is_some_and(|journal| journal.completed_bytes() > stream_len))
    {
        let journal = ChunkJournal::open(&parallel_part, &journal_path, remote, chunk_size)?;
        let have = journal.completed_bytes();
        let missing = journal.count() - journal.finished.len() as u64;
        let ranges_supported = !journal.finished.is_empty();
        let parallel = ParallelDownload {
            client,
            url,
            part: &parallel_part,
            journal_path: &journal_path,
            retry_base,
            changed: Condvar::new(),
            state: Mutex::new(ParallelState {
                journal,
                next: 0,
                have,
                ranges_supported,
                progress: Progress::new(name, have, remote.size),
                stop: None,
            }),
        };
        if parallel.run(workers.min(usize::try_from(missing).unwrap_or(usize::MAX)))? {
            let actual = if remote.sha256.is_some() {
                eprintln!("{name}: checking SHA-256");
                let mut hasher = Sha256::new();
                update_hash(File::open(&parallel_part)?, &mut hasher)?;
                Some(hex(&hasher.finalize()))
            } else {
                None
            };
            finish_download(
                &parallel_part,
                Some(&journal_path),
                blob,
                name,
                remote,
                actual,
            )?;
            remove_if_present(&part)?;
            return Ok(());
        }
        remove_if_present(&parallel_part)?;
        remove_if_present(&journal_path)?;
    }
    download_stream(client, url, remote, blob, &part, name)?;
    remove_if_present(&parallel_part)?;
    remove_if_present(&journal_path)?;
    remove_if_present(&with_suffix(&journal_path, ".tmp"))?;
    Ok(())
}

fn download_stream(
    client: &Client,
    url: &str,
    remote: &RemoteFile,
    blob: &Path,
    part: &Path,
    name: &str,
) -> Result<()> {
    let mut partial = Partial::open(part, remote.size, name)?;
    let mut progress = Progress::new(name, partial.len, remote.size);
    let mut failures = 0;
    while partial.len < remote.size {
        let before = partial.len;
        let result = receive(client, url, remote.size, &mut partial, &mut progress);
        if partial.len > before {
            // RETRIES counts consecutive failures; a connection that made progress resets it.
            failures = 0;
        }
        let stopped = match result {
            Ok(()) if partial.len < remote.size => {
                Stopped::Network(anyhow!("connection closed early"))
            }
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
                    partial.len as f64 / 1e9,
                    remote.size as f64 / 1e9
                )));
            }
        }
    }
    progress.finish();
    let Partial { file, hasher, .. } = partial;
    drop(file);
    let actual = remote.sha256.as_ref().map(|_| hex(&hasher.finalize()));
    finish_download(part, None, blob, name, remote, actual)
}

fn finish_download(
    part: &Path,
    journal: Option<&Path>,
    blob: &Path,
    name: &str,
    remote: &RemoteFile,
    actual: Option<String>,
) -> Result<()> {
    if let (Some(expected), Some(actual)) = (&remote.sha256, actual)
        && actual != *expected
    {
        fs::remove_file(part)?;
        if let Some(journal) = journal {
            remove_if_present(journal)?;
        }
        bail!("{name} failed its SHA-256 check ({actual}, expected {expected}); removed it");
    }
    fs::rename(part, blob)
        .with_context(|| format!("could not move the download to {}", blob.display()))?;
    if let Some(journal) = journal {
        remove_if_present(journal)?;
    }
    eprintln!("{name}: downloaded");
    Ok(())
}

/// One request: appends the body from byte `partial.len` on.
fn receive(
    client: &Client,
    url: &str,
    size: u64,
    partial: &mut Partial,
    progress: &mut Progress<'_>,
) -> Result<(), Stopped> {
    let (resumed, mut body) = client
        .get_from(url, partial.len)
        .map_err(Stopped::request)?;
    if !resumed && partial.len > 0 {
        // The server sent the whole file; start over.
        partial.restart().map_err(Stopped::fatal)?;
    }
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = match body.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => read,
            Err(error) => return Err(Stopped::Network(error.into())),
        };
        let chunk = buffer
            .get(..read)
            .ok_or_else(|| Stopped::fatal(anyhow!("read past the buffer")))?;
        if partial.len + read as u64 > size {
            return Err(Stopped::fatal(anyhow!(
                "{} is larger than Hugging Face lists",
                progress.name
            )));
        }
        partial.append(chunk).map_err(Stopped::fatal)?;
        progress.update(partial.len);
    }
}

#[derive(Deserialize, Serialize)]
struct ChunkJournal {
    size: u64,
    etag: String,
    chunk_size: u64,
    finished: BTreeSet<u64>,
}

impl ChunkJournal {
    fn read_valid(
        part: &Path,
        path: &Path,
        remote: &RemoteFile,
        chunk_size: u64,
    ) -> Result<Option<Self>> {
        match fs::read(path) {
            Ok(bytes) => {
                if let Ok(journal) = serde_json::from_slice::<Self>(&bytes)
                    && journal.size == remote.size
                    && journal.etag == remote.etag
                    && journal.chunk_size == chunk_size
                    && fs::metadata(part).is_ok_and(|metadata| {
                        metadata.is_file()
                            && metadata.len() <= remote.size
                            && journal.finished.last().is_none_or(|&index| {
                                index < journal.count()
                                    && journal.chunk(index).end <= metadata.len()
                            })
                    })
                {
                    return Ok(Some(journal));
                }
                Ok(None)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
        }
    }

    fn open(part: &Path, path: &Path, remote: &RemoteFile, chunk_size: u64) -> Result<Self> {
        let temp = with_suffix(path, ".tmp");
        remove_if_present(&temp)?;
        if let Some(journal) = Self::read_valid(part, path, remote, chunk_size)? {
            return Ok(journal);
        }
        remove_if_present(part)?;
        remove_if_present(path)?;
        File::create(part).with_context(|| format!("could not create {}", part.display()))?;
        let journal = Self {
            size: remote.size,
            etag: remote.etag.clone(),
            chunk_size,
            finished: BTreeSet::new(),
        };
        journal.save(path, &temp)?;
        Ok(journal)
    }

    fn count(&self) -> u64 {
        self.size.div_ceil(self.chunk_size)
    }

    fn chunk(&self, index: u64) -> Range<u64> {
        let start = index * self.chunk_size;
        start..start + self.chunk_size.min(self.size - start)
    }

    fn completed_bytes(&self) -> u64 {
        self.finished
            .iter()
            .map(|&index| {
                let chunk = self.chunk(index);
                chunk.end - chunk.start
            })
            .sum()
    }

    fn save(&self, path: &Path, temp: &Path) -> Result<()> {
        let mut file = File::create(temp)?;
        file.write_all(&serde_json::to_vec(self)?)?;
        file.sync_all()?;
        drop(file);
        fs::rename(temp, path).with_context(|| format!("could not update {}", path.display()))
    }
}

enum ParallelStop {
    Fallback,
    Failed(anyhow::Error),
}

struct ParallelState<'a> {
    journal: ChunkJournal,
    next: u64,
    have: u64,
    ranges_supported: bool,
    progress: Progress<'a>,
    stop: Option<ParallelStop>,
}

struct ParallelDownload<'a> {
    client: &'a Client,
    url: &'a str,
    part: &'a Path,
    journal_path: &'a Path,
    retry_base: Duration,
    changed: Condvar,
    state: Mutex<ParallelState<'a>>,
}

impl<'a> ParallelDownload<'a> {
    fn state(&self) -> Result<MutexGuard<'_, ParallelState<'a>>> {
        self.state
            .lock()
            .map_err(|_| anyhow!("download worker panicked"))
    }

    fn stop(&self, reason: ParallelStop) -> Result<()> {
        let mut state = self.state()?;
        if state.stop.is_none()
            || matches!(
                (&state.stop, &reason),
                (Some(ParallelStop::Fallback), ParallelStop::Failed(_))
            )
        {
            state.stop = Some(reason);
        }
        self.changed.notify_all();
        Ok(())
    }

    fn run(&self, workers: usize) -> Result<bool> {
        thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                if self.state()?.stop.is_some() {
                    break;
                }
                match thread::Builder::new().spawn_scoped(scope, || {
                    if let Err(error) = self.worker() {
                        self.stop(ParallelStop::Failed(error))?;
                    }
                    Ok::<_, anyhow::Error>(())
                }) {
                    Ok(handle) => handles.push(handle),
                    Err(error) => {
                        self.stop(ParallelStop::Failed(error.into()))?;
                        break;
                    }
                }
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow!("download worker panicked"))??;
            }
            Ok(())
        })?;
        let mut state = self.state()?;
        state.progress.finish();
        match state.stop.take() {
            None => Ok(true),
            Some(ParallelStop::Fallback) => Ok(false),
            Some(ParallelStop::Failed(error)) => {
                let hint = if error.downcast_ref::<UnsupportedRange>().is_some() {
                    format!(
                        "; run again to resume, or set {DOWNLOAD_CONNECTIONS}=1 to stream the whole file"
                    )
                } else {
                    "; run again to resume".to_string()
                };
                Err(error.context(format!(
                    "{}: download stopped at {:.1} of {:.1} GB{hint}",
                    state.progress.name,
                    state.journal.completed_bytes() as f64 / 1e9,
                    state.journal.size as f64 / 1e9
                )))
            }
        }
    }

    fn next_chunk(&self) -> Result<Option<(u64, Range<u64>)>> {
        let mut state = self.state()?;
        if state.stop.is_some() {
            return Ok(None);
        }
        let next = (state.next..state.journal.count())
            .find(|index| !state.journal.finished.contains(index));
        Ok(next.map(|index| {
            state.next = index + 1;
            (index, state.journal.chunk(index))
        }))
    }

    fn worker(&self) -> Result<()> {
        let mut file = OpenOptions::new().write(true).open(self.part)?;
        let mut buffer = vec![0; 1 << 20];
        let temp = with_suffix(self.journal_path, ".tmp");
        while let Some((index, mut chunk)) = self.next_chunk()? {
            let mut failures = 0;
            loop {
                let before = chunk.start;
                match self.receive_range(&mut file, &mut chunk, &mut buffer) {
                    Ok(true) => break,
                    Ok(false) => return Ok(()),
                    Err(Stopped::Fatal(error)) => return Err(error),
                    Err(Stopped::Network(error)) => {
                        if chunk.start > before {
                            failures = 0;
                        }
                        if failures == RETRIES {
                            return Err(error);
                        }
                        failures += 1;
                        let (state, _) = self
                            .changed
                            .wait_timeout_while(
                                self.state()?,
                                self.retry_base.saturating_mul(1 << failures),
                                |state| state.stop.is_none(),
                            )
                            .map_err(|_| anyhow!("download worker panicked"))?;
                        if state.stop.is_some() {
                            return Ok(());
                        }
                    }
                }
            }
            file.sync_data()?;
            let mut state = self.state()?;
            state.journal.finished.insert(index);
            if let Err(error) = state.journal.save(self.journal_path, &temp) {
                state.journal.finished.remove(&index);
                return Err(error);
            }
        }
        Ok(())
    }

    fn receive_range(
        &self,
        file: &mut File,
        chunk: &mut Range<u64>,
        buffer: &mut [u8],
    ) -> Result<bool, Stopped> {
        let size = {
            let state = self.state().map_err(Stopped::fatal)?;
            if state.stop.is_some() {
                return Ok(false);
            }
            state.journal.size
        };
        let mut body = match self
            .client
            .get_range(self.url, chunk.clone(), size)
            .map_err(Stopped::request)?
        {
            RangeReply::Body(body) => {
                let mut state = self.state().map_err(Stopped::fatal)?;
                if state.stop.is_some() {
                    return Ok(false);
                }
                state.ranges_supported = true;
                body
            }
            RangeReply::Unsupported(reason) => {
                let mut state = self.state().map_err(Stopped::fatal)?;
                if state.stop.is_some() {
                    return Ok(false);
                }
                if state.ranges_supported {
                    return Err(Stopped::Network(UnsupportedRange(reason).into()));
                }
                state.stop = Some(ParallelStop::Fallback);
                self.changed.notify_all();
                return Ok(false);
            }
        };
        while !chunk.is_empty() {
            if self.state().map_err(Stopped::fatal)?.stop.is_some() {
                return Ok(false);
            }
            let want = (chunk.end - chunk.start).min(buffer.len() as u64) as usize;
            let read = body
                .read(
                    buffer
                        .get_mut(..want)
                        .context("read past the buffer")
                        .map_err(Stopped::fatal)?,
                )
                .map_err(|error| Stopped::Network(error.into()))?;
            if read == 0 {
                return Err(Stopped::Network(anyhow!("connection closed early")));
            }
            let bytes = buffer
                .get(..read)
                .context("read past the buffer")
                .map_err(Stopped::fatal)?;
            write_at(file, bytes, chunk.start).map_err(Stopped::fatal)?;
            chunk.start += read as u64;
            let mut state = self.state().map_err(Stopped::fatal)?;
            state.have += read as u64;
            let have = state.have;
            state.progress.update(have);
        }
        Ok(true)
    }
}

fn write_at(file: &mut File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        #[cfg(unix)]
        let written = std::os::unix::fs::FileExt::write_at(file, bytes, offset);
        #[cfg(windows)]
        let written = std::os::windows::fs::FileExt::seek_write(file, bytes, offset);
        #[cfg(not(any(unix, windows)))]
        let written = file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| file.write(bytes));
        match written {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(count) => {
                offset += count as u64;
                bytes = bytes.get(count..).ok_or(io::ErrorKind::InvalidData)?;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn update_hash(mut reader: impl Read, hasher: &mut Sha256) -> Result<()> {
    let mut buffer = vec![0; 1 << 20];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => hasher.update(buffer.get(..read).context("read past the buffer")?),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
}

/// One `\r` status line on stderr, redrawn at most twice a second.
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
        eprint!(
            "\r{}: {:.1} / {:.1} GB ({:.0}%), {:.0} MB/s   ",
            self.name,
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

enum RangeReply {
    Body(ureq::BodyReader<'static>),
    Unsupported(String),
}

#[derive(Debug)]
struct UnsupportedRange(String);

impl std::fmt::Display for UnsupportedRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UnsupportedRange {}

struct Client {
    agent: ureq::Agent,
    /// `HF_ENDPOINT` (a mirror), else huggingface.co.
    endpoint: String,
    token: Option<String>,
}

impl Client {
    fn agent() -> ureq::Agent {
        // The token follows same-host redirects (a renamed repository) but stays off the
        // signed CDN URLs that downloads redirect to. Only idle time is bounded: a slow link
        // still finishes, a dead one fails within IDLE_TIMEOUT and is retried.
        ureq::Agent::config_builder()
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(IDLE_TIMEOUT))
            .timeout_per_read(Some(IDLE_TIMEOUT))
            .user_agent(concat!("bucle/", env!("CARGO_PKG_VERSION")))
            .http_status_as_error(false)
            .build()
            .into()
    }

    fn new() -> Self {
        let endpoint = env::var("HF_ENDPOINT")
            .ok()
            .filter(|endpoint| !endpoint.is_empty())
            .map_or_else(
                || HUB.to_string(),
                |endpoint| endpoint.trim_end_matches('/').to_string(),
            );
        Self {
            agent: Self::agent(),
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

    fn get_range(&self, url: &str, chunk: Range<u64>, size: u64) -> Result<RangeReply> {
        let range = format!("{}-{}", chunk.start, chunk.end - 1);
        let response = self
            .request(url)
            .header("Range", format!("bytes={range}"))
            .call()?;
        let status = response.status().as_u16();
        check_status(status, url)?;
        if status != 206 {
            return Ok(RangeReply::Unsupported(format!(
                "Hugging Face answered {status} instead of 206 for bytes={range} of {url}"
            )));
        }
        let expected = format!("bytes {range}/{size}");
        let actual = response
            .headers()
            .get("content-range")
            .and_then(|value| value.to_str().ok());
        if actual != Some(expected.as_str()) {
            return Ok(RangeReply::Unsupported(format!(
                "Hugging Face answered Content-Range {} instead of {expected} for {url}",
                actual.unwrap_or("none")
            )));
        }
        Ok(RangeReply::Body(response.into_body().into_reader()))
    }

    /// The body from byte `start` on, and whether the server honored the range. A partial
    /// answer that starts anywhere else is dropped for the whole file.
    fn get_from(&self, url: &str, start: u64) -> Result<(bool, ureq::BodyReader<'static>)> {
        let mut request = self.request(url);
        if start > 0 {
            request = request.header("Range", format!("bytes={start}-"));
        }
        let response = request.call()?;
        let status = response.status().as_u16();
        check_status(status, url)?;
        if status != 206 {
            return Ok((false, response.into_body().into_reader()));
        }
        let range_start = response
            .headers()
            .get("content-range")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("bytes "))
            .and_then(|value| value.split_once('-'))
            .and_then(|(first, _)| first.trim().parse::<u64>().ok());
        if range_start == Some(start) {
            return Ok((true, response.into_body().into_reader()));
        }
        // Close the misplaced answer before asking for the whole file.
        drop(response);
        let response = self.request(url).call()?;
        let status = response.status().as_u16();
        check_status(status, url)?;
        ensure!(
            status == 200,
            "Hugging Face answered {status} for the whole of {url}"
        );
        Ok((false, response.into_body().into_reader()))
    }
}

/// A non-success answer, typed so callers can tell it from a connection error.
#[derive(Debug)]
struct HttpStatus {
    status: u16,
    message: String,
}

impl HttpStatus {
    /// Server errors, timeouts and rate limits may pass; other client errors will not.
    fn retryable(&self) -> bool {
        self.status >= 500 || matches!(self.status, 408 | 429)
    }
}

impl std::fmt::Display for HttpStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for HttpStatus {}

fn check_status(status: u16, url: &str) -> Result<()> {
    let message = match status {
        200..=299 => return Ok(()),
        401 | 403 => format!(
            "Hugging Face refused {url} ({status}): the repository does not exist, or it is \
             gated or private (accept its terms on huggingface.co, then set HF_TOKEN or run \
             `hf auth login`)"
        ),
        404 => format!("Hugging Face has no {url} (404)"),
        _ => format!("Hugging Face returned {status} for {url}"),
    };
    Err(HttpStatus { status, message }.into())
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
    fn plans_are_used_only_for_the_same_hardware() -> Result<()> {
        let identity = "test card 8589934592; host RAM 64 GiB";
        let name = "Inkling-2-Mini-UD-Q4_K_XL.gguf";
        let stored = |name: &str, identity: &str| format!("{name}\n{identity}\n");
        assert_eq!(
            parse_plan(&stored(name, identity), identity).as_deref(),
            Some(name)
        );
        assert_eq!(
            parse_plan(
                &stored(name, identity),
                "other card 8589934592; host RAM 64 GiB"
            ),
            None
        );
        assert_eq!(parse_plan(name, identity), None);
        assert_eq!(
            parse_plan(&stored("..\\evil.gguf", identity), identity),
            None
        );
        Ok(())
    }

    #[test]
    fn parses_file_names_with_spaces_and_plus() -> Result<()> {
        for name in [
            "Inkling 2 Mini+UD-Q4_K_XL.gguf",
            "modèle-Inkling+2 Mini-UD-Q4_K_XL.GGUF",
        ] {
            assert!(Role::Model.holds(name) && is_safe_path(name), "{name}");
            let parsed = reference(&format!("unsloth/Inkling-2-Mini-GGUF/{name}"));
            assert_eq!(parsed.selector, Selector::File(name.into()), "{name}");
            assert_eq!(parsed.select(&[name], true)?, &name);
        }
        Ok(())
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
    fn picks_the_f16_projector_first() {
        assert_eq!(pick_projector(&UNSLOTH).copied(), Some("mmproj-F16.gguf"));
        let files = [
            "mmproj-Inkling-2-Mini-Q8_0.gguf",
            "mmproj-BF16.gguf",
            "mmproj-F32.gguf",
            "mmproj-F16.gguf",
            "sub/mmproj-F16.gguf",
            "Inkling-2-Mini-F16.gguf",
        ];
        assert_eq!(pick_projector(&files).copied(), Some("mmproj-F16.gguf"));
        assert_eq!(
            pick_projector(&files[..3]).copied(),
            Some("mmproj-BF16.gguf")
        );
        assert_eq!(pick_projector(&files[..1]).copied(), Some(files[0]));
        assert_eq!(pick_projector(&files[4..]).copied(), None);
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
    fn leaves_out_file_names_that_leave_the_snapshot() -> Result<()> {
        let mut siblings = vec![serde_json::json!({
            "rfilename": "m-UD-Q4_K_XL.gguf",
            "blobId": "9756459c569a4eba5725034f97b0ad1663a072ad",
            "size": 1
        })];
        for name in [
            "../evil-UD-Q4_K_XL.gguf",
            "a/../../evil.gguf",
            "..\\..\\evil-UD-Q4_K_XL.gguf",
            "/etc/evil.gguf",
            "C:evil.gguf",
            "a//b.gguf",
            "./a.gguf",
        ] {
            siblings.push(serde_json::json!({
                "rfilename": name,
                "blobId": "9756459c569a4eba5725034f97b0ad1663a072ad",
                "size": 1
            }));
        }
        // Entries without a size or blob ID are left out too.
        siblings.push(serde_json::json!({"rfilename": "no-size.gguf", "blobId": "x"}));
        let listing = serde_json::json!({
            "sha": "8078d149286eec7193795413b9e0643da6d11fa1",
            "siblings": siblings
        });
        let revision = parse_revision(&listing.to_string())?;
        let names: Vec<&str> = revision
            .files
            .iter()
            .map(|file| file.path.as_str())
            .collect();
        assert_eq!(names, ["m-UD-Q4_K_XL.gguf"]);
        Ok(())
    }

    #[test]
    fn encodes_file_names_for_urls() {
        assert_eq!(
            encode_path("Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf"),
            "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf"
        );
        assert_eq!(
            encode_path("My Model#1?-Q4.gguf"),
            "My%20Model%231%3F-Q4.gguf"
        );
        assert_eq!(encode_path("modèle.gguf"), "mod%C3%A8le.gguf");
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
        // Elsewhere the snapshot holds a hard link, which has no target to read.
        #[cfg(unix)]
        {
            assert_eq!(fs::read_link(&model)?, PathBuf::from("../../blobs/abc123"));
            assert_eq!(
                fs::read_link(&nested)?,
                PathBuf::from("../../../blobs/abc123")
            );
        }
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

    #[derive(Clone, Copy)]
    enum Mode {
        Ranges,
        IgnoreRanges,
        /// The first answer stops after this many bytes, as a dropped connection does.
        Cut(usize),
        /// Answers a range request with 206 from byte 0, as a broken mirror might.
        WrongRange,
        StatusAfter(usize, u16),
        IgnoreAt(usize),
        WrongRangeAt(usize),
    }

    /// Answers GETs with `body` as `mode` says; returns the URL, and the server thread with
    /// the number of requests it answered.
    fn serve(body: Vec<u8>, mode: Mode) -> (String, thread::JoinHandle<usize>) {
        let requests = match mode {
            Mode::Cut(_) | Mode::WrongRange => 2,
            _ => 1,
        };
        let (url, server) = serve_requests(body, mode, requests, 1);
        (url, thread::spawn(move || server.join().unwrap().len()))
    }

    type RequestedRange = Option<(usize, Option<usize>)>;

    fn serve_requests(
        body: Vec<u8>,
        mode: Mode,
        requests: usize,
        concurrent: usize,
    ) -> (String, thread::JoinHandle<Vec<RequestedRange>>) {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/file.gguf", listener.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let accept = || {
                let start = Instant::now();
                loop {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            stream.set_nonblocking(false).unwrap();
                            stream
                                .set_read_timeout(Some(Duration::from_secs(5)))
                                .unwrap();
                            stream
                                .set_write_timeout(Some(Duration::from_secs(5)))
                                .unwrap();
                            return stream;
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            assert!(start.elapsed() < Duration::from_secs(5), "missing request");
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("{error}"),
                    }
                }
            };
            let mut pending = (0..concurrent)
                .map(|_| accept())
                .collect::<Vec<_>>()
                .into_iter();
            let mut seen = Vec::new();
            for request in 0..requests {
                let stream = pending.next().unwrap_or_else(&accept);
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut requested = None;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (start, end) = range.trim().split_once('-').unwrap();
                        requested = Some((start.parse().unwrap(), end.parse().ok()));
                    }
                }
                seen.push(requested);
                let (status, range, bytes) = match (mode, requested) {
                    (Mode::StatusAfter(after, status), _) if request >= after => {
                        (format!("{status} Refused"), None, &body[..0])
                    }
                    (Mode::WrongRange, Some(_)) => (
                        "206 Partial Content".into(),
                        Some((0, body.len() - 1)),
                        &body[..],
                    ),
                    (Mode::WrongRangeAt(at), Some(_)) if request == at => (
                        "206 Partial Content".into(),
                        Some((0, body.len() - 1)),
                        &body[..],
                    ),
                    (Mode::IgnoreAt(at), _) if request == at => ("200 OK".into(), None, &body[..]),
                    (Mode::IgnoreRanges, _) | (_, None) => ("200 OK".into(), None, &body[..]),
                    (_, Some((start, end))) => {
                        let end = end.unwrap_or(body.len() - 1);
                        (
                            "206 Partial Content".into(),
                            Some((start, end)),
                            &body[start..=end],
                        )
                    }
                };
                let mut stream = stream;
                let range = range.map_or(String::new(), |(start, end)| {
                    format!("Content-Range: bytes {start}-{end}/{}\r\n", body.len())
                });
                // The client may hang up early (a dropped range, a refusal); that is the point.
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\n{range}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    bytes.len()
                );
                let sent = match mode {
                    Mode::Cut(cut) if request == 0 => &bytes[..cut],
                    _ => bytes,
                };
                let _ = stream.write_all(sent);
            }
            seen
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

    fn local_client() -> Client {
        Client {
            agent: Client::agent(),
            endpoint: String::new(),
            token: None,
        }
    }

    #[test]
    fn downloads_resume_reconnect_and_verify() -> Result<()> {
        let dir = scratch("download");
        let body: Vec<u8> = (0..3_000_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let client = local_client();
        for (case, prefix, mode) in [
            ("fresh", 0, Mode::Ranges),
            ("resume", 1_234_567, Mode::Ranges),
            ("ignored", 1_234_567, Mode::IgnoreRanges),
            ("dropped", 0, Mode::Cut(2_000_000)),
            ("misplaced", 1_234_567, Mode::WrongRange),
        ] {
            let blob = dir.join(case);
            fs::write(incomplete_path(&blob), &body[..prefix])?;
            let (url, server) = serve(body.clone(), mode);
            download_with(&client, &url, &remote(&body), &blob, CHUNK_SIZE, 8)?;
            server.join().unwrap();
            assert_eq!(fs::read(&blob)?, body, "{case}");
            assert!(!incomplete_path(&blob).exists(), "{case}");
        }
        // A wrong checksum removes the download instead of keeping it.
        let blob = dir.join("bad");
        let mut wrong = remote(&body);
        wrong.sha256 = Some("0".repeat(64));
        let (url, server) = serve(body.clone(), Mode::Ranges);
        assert!(download_with(&client, &url, &wrong, &blob, CHUNK_SIZE, 8).is_err());
        server.join().unwrap();
        assert!(!blob.exists() && !incomplete_path(&blob).exists());
        // A refusal fails at once: one request, no reconnection backoff.
        let started = Instant::now();
        let (url, server) = serve(body.clone(), Mode::StatusAfter(0, 403));
        let error = download_with(
            &client,
            &url,
            &remote(&body),
            &dir.join("refused"),
            CHUNK_SIZE,
            8,
        )
        .unwrap_err();
        assert_eq!(server.join().unwrap(), 1);
        assert!(format!("{error:#}").contains("refused"), "{error:#}");
        assert!(started.elapsed() < Duration::from_secs(1));
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn plans_chunks_and_validates_connection_counts() {
        let mut journal = ChunkJournal {
            size: 2 * CHUNK_SIZE + 7,
            etag: "etag".into(),
            chunk_size: CHUNK_SIZE,
            finished: BTreeSet::new(),
        };
        assert_eq!(journal.count(), 3);
        assert_eq!(journal.chunk(0), 0..CHUNK_SIZE);
        assert_eq!(journal.chunk(1), CHUNK_SIZE..2 * CHUNK_SIZE);
        assert_eq!(journal.chunk(2), 2 * CHUNK_SIZE..journal.size);
        journal.size = 2 * CHUNK_SIZE;
        assert_eq!(journal.count(), 2);
        journal.size = u64::MAX;
        assert_eq!(journal.chunk(journal.count() - 1).end, u64::MAX);
        for count in ["1", "8", "64"] {
            assert_eq!(
                parse_connections(count).unwrap(),
                count.parse::<usize>().unwrap()
            );
        }
        for count in ["", "-1", "0", "65", "many"] {
            assert!(parse_connections(count).is_err());
        }
    }

    #[test]
    fn chunk_journal_round_trips_and_discards_mismatches() -> Result<()> {
        let dir = scratch("journal");
        let part = dir.join("part");
        let path = dir.join("chunks");
        let mut remote = remote(b"abcdefghij");
        for mismatch in ["etag", "size", "chunk size", "length"] {
            let mut journal = ChunkJournal::open(&part, &path, &remote, 4)?;
            let mut file = OpenOptions::new().write(true).open(&part)?;
            write_at(&mut file, b"ij", 8)?;
            file.sync_data()?;
            drop(file);
            journal.finished.insert(2);
            journal.save(&path, &with_suffix(&path, ".tmp"))?;
            let resumed = ChunkJournal::open(&part, &path, &remote, 4)?;
            assert_eq!(resumed.finished, BTreeSet::from([2]));
            assert_eq!(resumed.completed_bytes(), 2);
            let mut chunk_size = 4;
            match mismatch {
                "etag" => remote.etag.push('x'),
                "size" => remote.size += 1,
                "chunk size" => chunk_size += 1,
                _ => File::create(&part)?.set_len(9)?,
            }
            let restarted = ChunkJournal::open(&part, &path, &remote, chunk_size)?;
            assert!(restarted.finished.is_empty(), "{mismatch}");
            assert_eq!(fs::metadata(&part)?.len(), 0, "{mismatch}");
            remote = self::remote(b"abcdefghij");
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn downloads_ranges_in_parallel_and_resumes_missing_chunks() -> Result<()> {
        let dir = scratch("parallel");
        let client = local_client();
        let body = b"abcdefghijklmn";
        let remote = remote(body);
        for resume in [false, true] {
            let blob = dir.join(if resume { "resumed" } else { "fresh" });
            let part = with_suffix(&blob, ".parallel.incomplete");
            let path = with_suffix(&part, ".chunks");
            let mut expected = vec![
                Some((0, Some(3))),
                Some((4, Some(7))),
                Some((8, Some(11))),
                Some((12, Some(13))),
            ];
            if resume {
                let mut journal = ChunkJournal::open(&part, &path, &remote, 4)?;
                let mut file = OpenOptions::new().write(true).open(&part)?;
                for index in [1, 3] {
                    let range = journal.chunk(index);
                    write_at(
                        &mut file,
                        &body[range.start as usize..range.end as usize],
                        range.start,
                    )?;
                    journal.finished.insert(index);
                }
                file.sync_data()?;
                journal.save(&path, &with_suffix(&path, ".tmp"))?;
                expected.retain(|range| matches!(range, Some((0 | 8, _))));
            }
            let (url, server) = serve_requests(body.to_vec(), Mode::Ranges, expected.len(), 2);
            download_with(&client, &url, &remote, &blob, 4, 2)?;
            let mut seen = server.join().unwrap();
            seen.sort_unstable();
            assert_eq!(seen, expected);
            assert_eq!(fs::read(blob)?, body);
            assert!(!part.exists() && !path.exists());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn parallel_mode(chunk_size: u64, workers: usize, retry_base: Duration) -> DownloadMode {
        DownloadMode::Parallel {
            chunk_size,
            workers,
            retry_base,
        }
    }

    #[test]
    fn ranged_download_falls_back_and_retries_dropped_connections() -> Result<()> {
        let dir = scratch("range-fallback");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        let first = Some((0, Some(3)));
        for (case, mode, expected) in [
            ("ignored", Mode::IgnoreRanges, vec![first, None]),
            ("wrong", Mode::WrongRange, vec![first, None]),
            (
                "cut",
                Mode::Cut(2),
                vec![
                    first,
                    Some((2, Some(3))),
                    Some((4, Some(7))),
                    Some((8, Some(8))),
                ],
            ),
        ] {
            let blob = dir.join(case);
            let (url, server) = serve_requests(body.to_vec(), mode, expected.len(), 1);
            download_with_mode(
                &client,
                &url,
                &remote,
                &blob,
                parallel_mode(4, 1, RETRY_BASE),
            )?;
            assert_eq!(server.join().unwrap(), expected);
            assert_eq!(fs::read(&blob)?, body);
            let part = with_suffix(&blob, ".parallel.incomplete");
            assert!(!part.exists() && !with_suffix(&part, ".chunks").exists());
            assert!(!incomplete_path(&blob).exists());
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn write_finished_chunks(
        part: &Path,
        path: &Path,
        remote: &RemoteFile,
        body: &[u8],
        chunk_size: u64,
        indices: &[u64],
    ) -> Result<()> {
        let mut journal = ChunkJournal::open(part, path, remote, chunk_size)?;
        let mut file = OpenOptions::new().write(true).open(part)?;
        for &index in indices {
            let range = journal.chunk(index);
            write_at(
                &mut file,
                &body[range.start as usize..range.end as usize],
                range.start,
            )?;
            journal.finished.insert(index);
        }
        file.sync_data()?;
        drop(file);
        journal.save(path, &with_suffix(path, ".tmp"))
    }

    #[test]
    fn one_ignored_range_keeps_the_finished_chunks() -> Result<()> {
        let dir = scratch("range-transient");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        let blob = dir.join("transient");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        write_finished_chunks(&part, &path, &remote, body, 4, &[0, 1])?;
        let (url, server) = serve_requests(body.to_vec(), Mode::IgnoreAt(0), 2, 1);
        download_with(&client, &url, &remote, &blob, 4, 2)?;
        assert_eq!(
            server.join().unwrap(),
            [Some((8, Some(8))), Some((8, Some(8)))]
        );
        assert_eq!(fs::read(&blob)?, body);
        assert!(!part.exists() && !path.exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn mid_download_unexpected_range_retries_without_wiping_progress() -> Result<()> {
        let dir = scratch("range-mid-transient");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        for (case, mode) in [
            ("ignored", Mode::IgnoreAt(1)),
            ("wrong", Mode::WrongRangeAt(1)),
        ] {
            let blob = dir.join(case);
            let part = with_suffix(&blob, ".parallel.incomplete");
            let path = with_suffix(&part, ".chunks");
            let expected = vec![
                Some((0, Some(3))),
                Some((4, Some(7))),
                Some((4, Some(7))),
                Some((8, Some(8))),
            ];
            let (url, server) = serve_requests(body.to_vec(), mode, expected.len(), 1);
            download_with_mode(
                &client,
                &url,
                &remote,
                &blob,
                parallel_mode(4, 1, Duration::ZERO),
            )?;
            assert_eq!(server.join().unwrap(), expected, "{case}");
            assert_eq!(fs::read(&blob)?, body, "{case}");
            assert!(!part.exists() && !path.exists(), "{case}");
            assert!(!incomplete_path(&blob).exists(), "{case}");
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn persistent_range_failure_after_progress_preserves_finished_chunks() -> Result<()> {
        let dir = scratch("range-persistent");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        for (case, mode, needle) in [
            ("ignored", Mode::IgnoreRanges, "answered 200 instead of 206"),
            ("wrong", Mode::WrongRange, "Content-Range bytes 0-8/9"),
        ] {
            let blob = dir.join(case);
            let part = with_suffix(&blob, ".parallel.incomplete");
            let path = with_suffix(&part, ".chunks");
            write_finished_chunks(&part, &path, &remote, body, 4, &[0, 1])?;
            let attempts = RETRIES as usize + 1;
            let (url, server) = serve_requests(body.to_vec(), mode, attempts, 1);
            let error = download_with_mode(
                &client,
                &url,
                &remote,
                &blob,
                parallel_mode(4, 2, Duration::ZERO),
            )
            .unwrap_err();
            assert_eq!(
                server.join().unwrap(),
                vec![Some((8, Some(8))); attempts],
                "{case}"
            );
            assert!(format!("{error:#}").contains(needle), "{case}: {error:#}");
            assert!(
                error.to_string().contains("run again to resume"),
                "{case}: {error:#}"
            );
            assert!(
                error.to_string().contains("BUCLE_DOWNLOAD_CONNECTIONS=1"),
                "{case}: {error:#}"
            );
            assert!(!blob.exists() && !incomplete_path(&blob).exists(), "{case}");
            assert!(part.exists() && path.exists(), "{case}");
            let journal = ChunkJournal::open(&part, &path, &remote, 4)?;
            assert_eq!(journal.finished, BTreeSet::from([0, 1]), "{case}");
            let (url, server) = serve_requests(body.to_vec(), Mode::Ranges, 1, 1);
            download_with_mode(
                &client,
                &url,
                &remote,
                &blob,
                parallel_mode(4, 2, Duration::ZERO),
            )?;
            assert_eq!(server.join().unwrap(), [Some((8, Some(8)))], "{case}");
            assert_eq!(fs::read(&blob)?, body, "{case}");
            assert!(!part.exists() && !path.exists(), "{case}");
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn single_connection_streams_without_wiping_saved_chunks() -> Result<()> {
        let dir = scratch("stream-recovery");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        let blob = dir.join("recover");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        write_finished_chunks(&part, &path, &remote, body, 4, &[0, 1])?;

        let (url, server) = serve_requests(body.to_vec(), Mode::StatusAfter(0, 403), 1, 1);
        let error = download_with(&client, &url, &remote, &blob, 4, 1).unwrap_err();
        assert_eq!(server.join().unwrap(), [None]);
        assert!(format!("{error:#}").contains("refused"), "{error:#}");
        assert!(!blob.exists() && part.exists() && path.exists());
        assert_eq!(
            ChunkJournal::open(&part, &path, &remote, 4)?.finished,
            BTreeSet::from([0, 1])
        );

        let mut wrong = remote.clone();
        wrong.sha256 = Some("0".repeat(64));
        let (url, server) = serve_requests(body.to_vec(), Mode::IgnoreRanges, 1, 1);
        let error = download_with(&client, &url, &wrong, &blob, 4, 1).unwrap_err();
        assert_eq!(server.join().unwrap(), [None]);
        assert!(error.to_string().contains("failed its SHA-256 check"));
        assert!(!blob.exists() && !incomplete_path(&blob).exists());
        assert!(part.exists() && path.exists());
        assert_eq!(
            ChunkJournal::open(&part, &path, &remote, 4)?.finished,
            BTreeSet::from([0, 1])
        );

        fs::write(incomplete_path(&blob), &body[..2])?;
        let (url, server) = serve_requests(body.to_vec(), Mode::Ranges, 1, 1);
        download_with(&client, &url, &remote, &blob, 4, 2)?;
        assert_eq!(server.join().unwrap(), [Some((8, Some(8)))]);
        assert_eq!(fs::read(&blob)?, body);
        assert!(!part.exists() && !path.exists() && !incomplete_path(&blob).exists());

        let blob = dir.join("stream-finish");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        write_finished_chunks(&part, &path, &remote, body, 4, &[0, 1])?;
        let (url, server) = serve_requests(body.to_vec(), Mode::IgnoreRanges, 1, 1);
        download_with(&client, &url, &remote, &blob, 4, 1)?;
        assert_eq!(server.join().unwrap(), [None]);
        assert_eq!(fs::read(&blob)?, body);
        assert!(!part.exists() && !path.exists() && !incomplete_path(&blob).exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn concurrent_resume_retries_transient_range_fallback() -> Result<()> {
        let dir = scratch("range-concurrent");
        let client = local_client();
        let body = b"abcdefghijklmn";
        let remote = remote(body);
        let blob = dir.join("concurrent");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        write_finished_chunks(&part, &path, &remote, body, 4, &[0, 3])?;
        let (url, server) = serve_requests(body.to_vec(), Mode::IgnoreAt(0), 3, 2);
        download_with_mode(
            &client,
            &url,
            &remote,
            &blob,
            parallel_mode(4, 2, Duration::ZERO),
        )?;
        let seen = server.join().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen.contains(&Some((4, Some(7)))));
        assert!(seen.contains(&Some((8, Some(11)))));
        assert!(seen.iter().all(Option::is_some));
        assert_eq!(fs::read(&blob)?, body);
        assert!(!part.exists() && !path.exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn stalled_first_206_blocks_fallback_before_any_chunk_is_saved() -> Result<()> {
        use std::io::{BufRead, BufReader};
        use std::net::{TcpListener, TcpStream};

        let dir = scratch("range-stalled-206");
        let client = local_client();
        let body = b"abcdefghijklmn".to_vec();
        let remote = remote(&body);
        let blob = dir.join("stalled");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let url = format!("http://{}/file.gguf", listener.local_addr()?);
        let server_body = body.clone();
        let server_part = part.clone();
        let server_path = path.clone();
        let server_remote = remote.clone();
        let server = thread::spawn(move || -> Vec<RequestedRange> {
            let accept = || -> TcpStream {
                let start = Instant::now();
                loop {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            stream.set_nonblocking(false).unwrap();
                            stream
                                .set_read_timeout(Some(Duration::from_secs(5)))
                                .unwrap();
                            stream
                                .set_write_timeout(Some(Duration::from_secs(5)))
                                .unwrap();
                            return stream;
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            assert!(start.elapsed() < Duration::from_secs(5), "missing request");
                            thread::sleep(Duration::from_millis(1));
                        }
                        Err(error) => panic!("{error}"),
                    }
                }
            };
            let read_range = |stream: &TcpStream| -> RequestedRange {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut requested = None;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (start, end) = range.trim().split_once('-').unwrap();
                        requested = Some((start.parse().unwrap(), end.parse().ok()));
                    }
                }
                requested
            };
            let send_206 = |stream: &mut TcpStream, start: usize, end: usize| {
                let bytes = &server_body[start..=end];
                write!(
                    stream,
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    server_body.len(),
                    bytes.len()
                )
                .unwrap();
                stream.write_all(bytes).unwrap();
            };

            let mut seen = Vec::new();
            let mut stream0 = accept();
            let mut stream1 = accept();
            let range0 = read_range(&stream0);
            let range1 = read_range(&stream1);
            seen.push(range0);
            seen.push(range1);
            let (s0, Some(e0)) = range0.unwrap() else {
                panic!("expected bounded range on first request");
            };
            let (s1, Some(e1)) = range1.unwrap() else {
                panic!("expected bounded range on second request");
            };

            write!(
                stream0,
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s0}-{e0}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                server_body.len(),
                e0 - s0 + 1
            )
            .unwrap();
            stream0.write_all(&server_body[s0..s0 + 1]).unwrap();
            stream0.flush().unwrap();

            let wait = Instant::now();
            while !fs::metadata(&server_part).is_ok_and(|metadata| metadata.len() > 0) {
                assert!(
                    wait.elapsed() < Duration::from_secs(5),
                    "first worker did not write"
                );
                thread::sleep(Duration::from_millis(1));
            }
            let journal = ChunkJournal::read_valid(&server_part, &server_path, &server_remote, 4)
                .unwrap()
                .unwrap();
            assert!(journal.finished.is_empty());

            let _ = write!(
                stream1,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                server_body.len()
            );
            let _ = stream1.write_all(&server_body);
            drop(stream1);

            let mut stream2 = accept();
            let range2 = read_range(&stream2);
            seen.push(range2);
            assert_eq!(range2, range1);
            let journal = ChunkJournal::read_valid(&server_part, &server_path, &server_remote, 4)
                .unwrap()
                .unwrap();
            assert!(journal.finished.is_empty());

            stream0.write_all(&server_body[s0 + 1..=e0]).unwrap();
            drop(stream0);
            send_206(&mut stream2, s1, e1);
            drop(stream2);

            for _ in 0..2 {
                let mut stream = accept();
                let range = read_range(&stream);
                seen.push(range);
                let (start, Some(end)) = range.unwrap() else {
                    panic!("expected bounded range");
                };
                send_206(&mut stream, start, end);
            }
            seen
        });

        download_with_mode(
            &client,
            &url,
            &remote,
            &blob,
            parallel_mode(4, 2, Duration::ZERO),
        )?;
        let seen = server.join().unwrap();
        assert_eq!(seen.len(), 5);
        assert!(seen.iter().all(Option::is_some));
        assert!(seen.contains(&Some((0, Some(3)))));
        assert!(seen.contains(&Some((4, Some(7)))));
        assert!(seen.contains(&Some((8, Some(11)))));
        assert!(seen.contains(&Some((12, Some(13)))));
        assert_eq!(fs::read(&blob)?, body);
        assert!(!part.exists() && !path.exists() && !incomplete_path(&blob).exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn ranged_download_removes_checksum_mismatch_and_resumes_after_refusal() -> Result<()> {
        let dir = scratch("range-errors");
        let client = local_client();
        let body = b"abcdefghi";
        let remote = remote(body);
        let mut wrong = remote.clone();
        wrong.sha256 = Some("0".repeat(64));
        let blob = dir.join("mismatch");
        let part = with_suffix(&blob, ".parallel.incomplete");
        let path = with_suffix(&part, ".chunks");
        let (url, server) = serve_requests(body.to_vec(), Mode::Ranges, 3, 2);
        let error = download_with(&client, &url, &wrong, &blob, 4, 2).unwrap_err();
        assert_eq!(server.join().unwrap().len(), 3);
        assert!(error.to_string().contains("failed its SHA-256 check"));
        assert!(!blob.exists() && !part.exists() && !path.exists());

        let (url, server) = serve_requests(body.to_vec(), Mode::StatusAfter(1, 403), 2, 1);
        let error = download_with_mode(
            &client,
            &url,
            &remote,
            &blob,
            parallel_mode(4, 1, RETRY_BASE),
        )
        .unwrap_err();
        assert_eq!(
            server.join().unwrap(),
            [Some((0, Some(3))), Some((4, Some(7)))]
        );
        assert!(format!("{error:#}").contains("refused"));
        assert!(error.to_string().contains("run again to resume"));
        assert!(!error.to_string().contains("BUCLE_DOWNLOAD_CONNECTIONS=1"));
        assert!(!blob.exists() && part.exists() && path.exists());
        let (url, server) = serve_requests(body.to_vec(), Mode::Ranges, 2, 1);
        download_with_mode(
            &client,
            &url,
            &remote,
            &blob,
            parallel_mode(4, 1, RETRY_BASE),
        )?;
        assert_eq!(
            server.join().unwrap(),
            [Some((4, Some(7))), Some((8, Some(8)))]
        );
        assert_eq!(fs::read(blob)?, body);
        assert!(!part.exists() && !path.exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
