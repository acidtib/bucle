//! Saved prefix states on disk (#71), so a new session, another client or a restarted
//! server loads the system and tools prefix instead of prefilling it again.
//!
//! A file is named by a hash of the prefix tokens and of everything the state depends
//! on (the identity: model and drafter files, the bucle binary, K/V and prefill
//! formats). Its header repeats the identity and the tokens, so a hash collision cannot
//! load the wrong state, and the engine checks the state's shape again before using it.

use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, Result, bail, ensure};
use bucle_engine::cuda::{PrefixSize, PrefixState};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"BUCLEPF2";
const TRAILER: &[u8; 8] = b"BUCLEEND";
const FIXED_BYTES: u64 = MAGIC.len() as u64 + 32 + 8 + 8 + 8 + 8 + 32 + TRAILER.len() as u64 + 8;
const EXTENSION: &str = "prefix";
const LOCK_FILE: &str = ".lock";
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
/// Shorter prefixes are cheap to prefill and not worth a file.
pub(crate) const MIN_TOKENS: usize = 64;
/// Bytes of each identity file that are hashed, besides its size and modification time.
const HASHED_HEAD: u64 = 1 << 20;
const ABANDONED_AFTER: Duration = Duration::from_secs(60 * 60);

pub(crate) struct PrefixCache {
    dir: PathBuf,
    max_bytes: u64,
    identity: [u8; 32],
    writer: Option<(PathBuf, JoinHandle<()>)>,
}

/// Hashes a file's path, size, modification time and first MiB.
pub(crate) fn hash_file(hasher: &mut Sha256, path: &Path) -> Result<()> {
    let path = path
        .canonicalize()
        .with_context(|| format!("resolve {}", path.display()))?;
    let metadata = fs::metadata(&path)?;
    let modified = metadata
        .modified()?
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    hasher.update(path.as_os_str().as_encoded_bytes());
    hasher.update(metadata.len().to_le_bytes());
    hasher.update(modified.as_nanos().to_le_bytes());
    let mut head = Vec::new();
    File::open(&path)?
        .take(HASHED_HEAD)
        .read_to_end(&mut head)?;
    hasher.update(Sha256::digest(&head));
    Ok(())
}

fn abandoned(entry: &fs::DirEntry) -> bool {
    entry
        .metadata()
        .and_then(|metadata| metadata.modified())
        .is_ok_and(|modified| modified.elapsed().is_ok_and(|age| age >= ABANDONED_AFTER))
}

pub(crate) fn binary_hash() -> Result<[u8; 32]> {
    let binary = std::env::current_exe().context("locate the bucle binary")?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut File::open(&binary)?, &mut hasher)?;
    Ok(hasher.finalize().into())
}

pub(crate) fn bucle_cache_dir() -> Result<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|value| !value.is_empty());
    let root = if let Some(cache) = var("XDG_CACHE_HOME") {
        PathBuf::from(cache)
    } else if let Some(home) = var("HOME") {
        PathBuf::from(home).join(".cache")
    } else if let Some(local) = var("LOCALAPPDATA") {
        PathBuf::from(local)
    } else {
        anyhow::bail!("set XDG_CACHE_HOME or HOME for the bucle cache");
    };
    Ok(root.join("bucle"))
}

impl PrefixCache {
    /// `files` and `settings` are everything a saved state depends on besides its
    /// tokens. The running binary is always included: kernels and numerics change with
    /// it.
    pub fn new(dir: PathBuf, max_mib: u64, files: &[&Path], settings: &str) -> Result<Self> {
        fs::create_dir_all(&dir)
            .with_context(|| format!("create prefix cache {}", dir.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(MAGIC);
        hasher.update(binary_hash()?);
        for file in files {
            hash_file(&mut hasher, file)?;
        }
        hasher.update(settings.as_bytes());
        // Leftovers from a crash while writing.
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|extension| extension == "tmp")
                && abandoned(&entry)
                && let Err(error) = fs::remove_file(&path)
                && error.kind() != ErrorKind::NotFound
            {
                return Err(error).with_context(|| format!("remove {}", path.display()));
            }
        }
        Ok(Self {
            dir,
            max_bytes: max_mib.saturating_mul(1 << 20),
            identity: hasher.finalize().into(),
            writer: None,
        })
    }

    fn path(&self, tokens: &[usize], shape: &[u64]) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(self.identity);
        hasher.update((shape.len() as u64).to_le_bytes());
        for &word in shape {
            hasher.update(word.to_le_bytes());
        }
        for &token in tokens {
            hasher.update((token as u64).to_le_bytes());
        }
        let name: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        self.dir.join(format!("{name}.{EXTENSION}"))
    }

    /// The saved state for exactly `tokens`, if a valid file exists. Problems are
    /// logged; an invalid file is removed.
    pub fn load(&mut self, tokens: &[usize], shape: &[u64]) -> Option<PrefixState> {
        let path = self.path(tokens, shape);
        if self
            .writer
            .as_ref()
            .is_some_and(|(writing, _)| *writing == path)
        {
            self.wait_for_writer();
        }
        if !path.exists() {
            return None;
        }
        let start = Instant::now();
        let read = read_file(&path, &self.identity, tokens).and_then(|state| {
            ensure!(
                state.shape == shape,
                "state shape differs from this engine's"
            );
            Ok(state)
        });
        match read {
            Ok(state) => {
                // Mark it recently used for eviction.
                if let Err(error) = File::options()
                    .append(true)
                    .open(&path)
                    .and_then(|file| file.set_modified(SystemTime::now()))
                {
                    eprintln!("prefix cache: could not touch {}: {error}", path.display());
                }
                eprintln!(
                    "prefix cache: read {} tokens in {:.2} s",
                    tokens.len(),
                    start.elapsed().as_secs_f64()
                );
                Some(state)
            }
            Err(error) => {
                eprintln!(
                    "prefix cache: ignoring {}: {error:#}; prefilling instead",
                    path.display()
                );
                if let Err(error) = fs::remove_file(&path) {
                    eprintln!("prefix cache: could not remove it: {error}");
                }
                None
            }
        }
    }

    /// Writes `state` for `tokens` in the background, unless a file already exists.
    pub fn admits(&self, tokens: &[usize], shape: &[u64], size: PrefixSize) -> bool {
        serialized_bytes(tokens.len(), shape.len(), size.blobs, size.bytes)
            .is_some_and(|total| total <= self.max_bytes)
    }

    pub fn discard(&mut self, tokens: &[usize], shape: &[u64]) {
        self.wait_for_writer();
        let path = self.path(tokens, shape);
        if let Err(error) = fs::remove_file(&path)
            && error.kind() != ErrorKind::NotFound
        {
            eprintln!("prefix cache: could not remove {}: {error}", path.display());
        }
    }

    pub fn store(&mut self, tokens: Vec<usize>, state: PrefixState) {
        self.wait_for_writer();
        let path = self.path(&tokens, &state.shape);
        if path.exists() {
            return;
        }
        let Some(size) = state_file_bytes(&tokens, &state) else {
            eprintln!(
                "prefix cache: {} tokens exceed the {} MiB budget; not saved",
                tokens.len(),
                self.max_bytes >> 20
            );
            return;
        };
        if size > self.max_bytes {
            eprintln!(
                "prefix cache: {} tokens need {} MiB, over the {} MiB budget; not saved",
                tokens.len(),
                size.div_ceil(1 << 20),
                self.max_bytes >> 20
            );
            return;
        }
        let identity = self.identity;
        let (dir, max_bytes) = (self.dir.clone(), self.max_bytes);
        let target = path.clone();
        let handle = thread::spawn(move || {
            let start = Instant::now();
            match write_temp(&path, &identity, &tokens, &state) {
                Ok((temporary, bytes)) => match publish(&dir, max_bytes, &temporary, &path) {
                    Ok(()) => eprintln!(
                        "prefix cache: saved {} tokens ({} MiB) in {:.2} s",
                        tokens.len(),
                        bytes >> 20,
                        start.elapsed().as_secs_f64()
                    ),
                    Err(error) => {
                        remove_temp(&temporary);
                        eprintln!("prefix cache: could not save: {error:#}");
                    }
                },
                Err(error) => {
                    eprintln!("prefix cache: could not save: {error:#}");
                    if let Err(error) = lock_and_evict(&dir, max_bytes) {
                        eprintln!("prefix cache: could not trim {}: {error:#}", dir.display());
                    }
                }
            }
        });
        self.writer = Some((target, handle));
    }

    fn wait_for_writer(&mut self) {
        if let Some((_, writer)) = self.writer.take()
            && writer.join().is_err()
        {
            eprintln!("prefix cache: the writer thread panicked");
        }
    }
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.wait_for_writer();
    }
}

/// Drops a file's pages from the page cache, so a saved state does not push the GGUF
/// or the expert mirror out of RAM.
fn drop_cached_pages(file: &File) {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: The descriptor is open for the call; advice never affects contents.
        let result =
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if result != 0 {
            eprintln!("prefix cache: posix_fadvise failed: {result}");
        }
    }
    #[cfg(not(unix))]
    let _ = file;
}

fn serialized_bytes(tokens: usize, shape: usize, blobs: usize, payload_bytes: u64) -> Option<u64> {
    let token_bytes = u64::try_from(tokens).ok()?.checked_mul(4)?;
    let shape_bytes = u64::try_from(shape).ok()?.checked_mul(8)?;
    let blob_headers = u64::try_from(blobs).ok()?.checked_mul(8)?;
    FIXED_BYTES
        .checked_add(token_bytes)?
        .checked_add(shape_bytes)?
        .checked_add(blob_headers)?
        .checked_add(payload_bytes)
}

fn state_file_bytes(tokens: &[usize], state: &PrefixState) -> Option<u64> {
    let mut payload_bytes = 0u64;
    for blob in &state.blobs {
        payload_bytes = payload_bytes.checked_add(u64::try_from(blob.len()).ok()?)?;
    }
    serialized_bytes(
        tokens.len(),
        state.shape.len(),
        state.blobs.len(),
        payload_bytes,
    )
}

fn remove_temp(path: &Path) {
    if let Err(error) = fs::remove_file(path)
        && error.kind() != ErrorKind::NotFound
    {
        eprintln!("prefix cache: could not remove {}: {error}", path.display());
    }
}

fn lock_dir(dir: &Path) -> Result<File> {
    let path = dir.join(LOCK_FILE);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    file.lock()
        .with_context(|| format!("lock {}", path.display()))?;
    Ok(file)
}

fn lock_and_evict(dir: &Path, max_bytes: u64) -> Result<()> {
    let _lock = lock_dir(dir)?;
    evict(dir, max_bytes, None)
}

fn publish(dir: &Path, max_bytes: u64, temporary: &Path, path: &Path) -> Result<()> {
    let _lock = lock_dir(dir)?;
    if path.exists() {
        remove_temp(temporary);
    } else {
        fs::rename(temporary, path)?;
    }
    if let Err(error) = evict(dir, max_bytes, Some(path)) {
        eprintln!("prefix cache: could not trim {}: {error:#}", dir.display());
    }
    Ok(())
}

fn write_temp(
    path: &Path,
    identity: &[u8; 32],
    tokens: &[usize],
    state: &PrefixState,
) -> Result<(PathBuf, u64)> {
    let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let written = (|| -> Result<u64> {
        let file = File::create(&temporary)?;
        let mut out = BufWriter::with_capacity(1 << 20, &file);
        let mut length = 0u64;
        let mut digest = Sha256::new();
        let mut put = |bytes: &[u8]| -> Result<()> {
            out.write_all(bytes)?;
            digest.update(bytes);
            length += bytes.len() as u64;
            Ok(())
        };
        put(MAGIC)?;
        put(identity)?;
        put(&(tokens.len() as u64).to_le_bytes())?;
        for &token in tokens {
            put(&u32::try_from(token)?.to_le_bytes())?;
        }
        put(&(state.position as u64).to_le_bytes())?;
        put(&(state.shape.len() as u64).to_le_bytes())?;
        for word in &state.shape {
            put(&word.to_le_bytes())?;
        }
        put(&(state.blobs.len() as u64).to_le_bytes())?;
        for blob in &state.blobs {
            put(&(blob.len() as u64).to_le_bytes())?;
            put(blob)?;
        }
        let digest: [u8; 32] = digest.finalize().into();
        out.write_all(&digest)?;
        length += 32;
        out.write_all(TRAILER)?;
        out.write_all(&length.to_le_bytes())?;
        out.flush()?;
        drop(out);
        file.sync_all()?;
        drop_cached_pages(&file);
        Ok(length + 16)
    })();
    match written {
        Ok(bytes) => Ok((temporary, bytes)),
        Err(error) => {
            remove_temp(&temporary);
            Err(error)
        }
    }
}

struct Reader<R: Read> {
    inner: R,
    digest: Sha256,
    remaining: u64,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, len: usize) -> Result<Vec<u8>> {
        let len = u64::try_from(len).context("a length runs past the end of the file")?;
        ensure!(
            len <= self.remaining,
            "a length runs past the end of the file"
        );
        let mut bytes = vec![0; usize::try_from(len)?];
        self.inner.read_exact(&mut bytes)?;
        self.digest.update(&bytes);
        self.remaining -= len;
        Ok(bytes)
    }

    fn word(&mut self) -> Result<u64> {
        ensure!(
            self.remaining >= 8,
            "a length runs past the end of the file"
        );
        let mut bytes = [0; 8];
        self.inner.read_exact(&mut bytes)?;
        self.digest.update(bytes);
        self.remaining -= 8;
        Ok(u64::from_le_bytes(bytes))
    }

    /// A count or length, bounded by what is left in the file.
    fn size(&mut self, unit: u64) -> Result<usize> {
        let size = self.word()?;
        let bytes = size
            .checked_mul(unit)
            .context("a length runs past the end of the file")?;
        ensure!(
            bytes <= self.remaining,
            "a length runs past the end of the file"
        );
        Ok(usize::try_from(size)?)
    }
}

fn read_file(path: &Path, identity: &[u8; 32], tokens: &[usize]) -> Result<PrefixState> {
    let mut file = File::open(path)?;
    let total = file.metadata()?.len();
    ensure!(total >= 16, "too short");
    let body = total - 16;
    {
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(body))?;
        let mut trailer = [0; 16];
        file.read_exact(&mut trailer)?;
        let (magic, length) = trailer.split_at(8);
        ensure!(
            magic == TRAILER && u64::from_le_bytes(length.try_into()?) == body,
            "incomplete (no valid trailer)"
        );
        file.seek(SeekFrom::Start(0))?;
    }
    ensure!(body >= 32, "too short");
    let mut reader = Reader {
        inner: BufReader::with_capacity(1 << 20, (&file).take(body - 32)),
        digest: Sha256::new(),
        remaining: body - 32,
    };
    ensure!(reader.bytes(8)? == MAGIC, "not a bucle prefix file");
    ensure!(
        reader.bytes(32)? == identity,
        "saved for another model or build"
    );
    let count = reader.size(4)?;
    let saved = reader.bytes(
        count
            .checked_mul(4)
            .context("a length runs past the end of the file")?,
    )?;
    let matches = count == tokens.len()
        && saved
            .as_chunks::<4>()
            .0
            .iter()
            .zip(tokens)
            .all(|(bytes, &token)| {
                u32::try_from(token).is_ok_and(|token| *bytes == token.to_le_bytes())
            });
    if !matches {
        bail!("saved for different tokens");
    }
    let position = usize::try_from(reader.word()?)?;
    ensure!(
        position == tokens.len(),
        "position {position} does not match its {} tokens",
        tokens.len()
    );
    let shape_len = reader.size(8)?;
    let shape = (0..shape_len)
        .map(|_| reader.word())
        .collect::<Result<Vec<_>>>()?;
    let blob_count = reader.size(8)?;
    let mut blobs = Vec::new();
    for _ in 0..blob_count {
        let len = reader.size(1)?;
        blobs.push(reader.bytes(len)?);
    }
    let mut rest = [0; 1];
    ensure!(
        reader.inner.read(&mut rest)? == 0,
        "data past the last blob"
    );
    let mut stored = [0; 32];
    (&file).take(32).read_exact(&mut stored)?;
    ensure!(
        stored == <[u8; 32]>::from(reader.digest.finalize()),
        "checksum mismatch"
    );
    drop_cached_pages(&file);
    Ok(PrefixState {
        position,
        shape,
        blobs,
    })
}

/// Removes the least recently used files until the directory fits `max_bytes`.
fn evict(dir: &Path, max_bytes: u64, keep: Option<&Path>) -> Result<()> {
    let keep = keep.and_then(Path::file_name);
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path
            .extension()
            .is_some_and(|extension| extension == EXTENSION)
        {
            let metadata = match entry.metadata() {
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                metadata => metadata?,
            };
            let preserve = keep.is_some_and(|name| path.file_name() == Some(name));
            files.push((preserve, metadata.modified()?, metadata.len(), path));
        }
    }
    files.sort();
    let mut total: u64 = files.iter().map(|(_, _, len, _)| len).sum();
    for (_, _, len, path) in files {
        if total <= max_bytes {
            break;
        }
        match fs::remove_file(&path) {
            Err(error) if error.kind() != ErrorKind::NotFound => {
                return Err(error).with_context(|| format!("remove {}", path.display()));
            }
            _ => total -= len,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> PrefixState {
        PrefixState {
            position: 3,
            shape: vec![1, 3, 64],
            blobs: vec![vec![1, 2, 3], Vec::new(), vec![9; 1000]],
        }
    }

    fn cache(dir: &Path, max_mib: u64) -> Result<PrefixCache> {
        let model = dir.join("model.gguf");
        fs::write(&model, b"weights")?;
        PrefixCache::new(dir.join("cache"), max_mib, &[&model], "f16")
    }

    fn temp_dir(name: &str) -> Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!("bucle-prefix-{name}-{}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn round_trips_and_rejects_other_tokens() -> Result<()> {
        let dir = temp_dir("round")?;
        let mut cache = cache(&dir, 64)?;
        assert!(cache.load(&[1, 2, 3], &state().shape).is_none());
        cache.store(vec![1, 2, 3], state());
        let loaded = cache
            .load(&[1, 2, 3], &state().shape)
            .context("saved state")?;
        assert_eq!(loaded.position, 3);
        assert_eq!(loaded.shape, state().shape);
        assert_eq!(loaded.blobs, state().blobs);
        assert!(cache.load(&[1, 2, 4], &state().shape).is_none());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn truncated_and_foreign_files_are_removed() -> Result<()> {
        let dir = temp_dir("bad")?;
        let mut cache = cache(&dir, 64)?;
        cache.store(vec![5; 10], state());
        cache.wait_for_writer();
        let path = cache.path(&[5; 10], &state().shape);
        let bytes = fs::read(&path)?;
        fs::write(&path, &bytes[..bytes.len() - 1])?;
        assert!(cache.load(&[5; 10], &state().shape).is_none());
        assert!(!path.exists());
        // A different identity (another model file) names a different file.
        let model = dir.join("model.gguf");
        cache.store(vec![5; 10], state());
        cache.wait_for_writer();
        fs::write(&model, b"other weights")?;
        let mut other = PrefixCache::new(dir.join("cache"), 64, &[&model], "f16")?;
        assert!(other.load(&[5; 10], &state().shape).is_none());
        assert!(path.exists());
        let left = dir.join("cache/left.tmp");
        let live = dir.join("cache/live.tmp");
        fs::write(&left, b"partial")?;
        File::options()
            .append(true)
            .open(&left)?
            .set_modified(SystemTime::now() - ABANDONED_AFTER)?;
        fs::write(&live, b"another process writing")?;
        drop(PrefixCache::new(dir.join("cache"), 64, &[&model], "f16")?);
        assert!(!left.exists());
        assert!(live.exists());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn corrupted_payload_and_wrong_position_are_rejected() -> Result<()> {
        let dir = temp_dir("corrupt")?;
        let mut cache = cache(&dir, 64)?;
        let tokens = vec![7; 3];
        cache.store(tokens.clone(), state());
        cache.wait_for_writer();
        let path = cache.path(&tokens, &state().shape);
        let mut bytes = fs::read(&path)?;
        let blob = bytes.len() - 16 - 32 - 10;
        bytes[blob] ^= 1;
        fs::write(&path, &bytes)?;
        let error = read_file(&path, &cache.identity, &tokens)
            .err()
            .map(|e| e.to_string());
        assert!(
            error.as_deref().is_some_and(|e| e.contains("checksum")),
            "{error:?}"
        );
        assert!(cache.load(&tokens, &state().shape).is_none());
        assert!(!path.exists());
        let moved = PrefixState {
            position: 4,
            ..state()
        };
        cache.store(tokens.clone(), moved);
        cache.wait_for_writer();
        let error = read_file(&path, &cache.identity, &tokens)
            .err()
            .map(|e| e.to_string());
        assert!(
            error.as_deref().is_some_and(|e| e.contains("position")),
            "{error:?}"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn crafted_prefix(identity: &[u8; 32], tokens: &[usize], shape: &[u64]) -> Result<Vec<u8>> {
        let mut content = Vec::new();
        content.extend_from_slice(MAGIC);
        content.extend_from_slice(identity);
        content.extend_from_slice(&u64::try_from(tokens.len())?.to_le_bytes());
        for &token in tokens {
            content.extend_from_slice(&u32::try_from(token)?.to_le_bytes());
        }
        content.extend_from_slice(&u64::try_from(tokens.len())?.to_le_bytes());
        content.extend_from_slice(&u64::try_from(shape.len())?.to_le_bytes());
        for word in shape {
            content.extend_from_slice(&word.to_le_bytes());
        }
        Ok(content)
    }

    fn sealed(content: Vec<u8>) -> Result<Vec<u8>> {
        let body = u64::try_from(content.len())?
            .checked_add(32)
            .context("crafted file body")?;
        let mut file = content;
        file.extend_from_slice(&[0; 32]);
        file.extend_from_slice(TRAILER);
        file.extend_from_slice(&body.to_le_bytes());
        Ok(file)
    }

    fn length_error(path: &Path, identity: &[u8; 32], tokens: &[usize]) -> Option<String> {
        read_file(path, identity, tokens)
            .err()
            .map(|error| error.to_string())
    }

    #[test]
    fn blob_count_past_the_bytes_left_is_rejected_before_reading() -> Result<()> {
        let dir = temp_dir("count")?;
        let cache = cache(&dir, 64)?;
        let tokens = vec![7; 3];
        let shape = state().shape;
        let pad = 1 << 20;
        let pad_bytes = u64::try_from(pad)?;
        let mut content = crafted_prefix(&cache.identity, &tokens, &shape)?;
        let body = u64::try_from(content.len())?
            .checked_add(8)
            .and_then(|length| length.checked_add(pad_bytes))
            .and_then(|length| length.checked_add(32))
            .context("crafted body length")?;
        content.extend_from_slice(&(body / 8).to_le_bytes());
        content.resize(content.len() + pad, 0);
        let path = dir.join("count.prefix");
        fs::write(&path, sealed(content)?)?;
        let error = length_error(&path, &cache.identity, &tokens);
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("runs past the end of the file")),
            "{error:?}"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn blob_length_past_the_bytes_left_is_rejected_before_reading() -> Result<()> {
        let dir = temp_dir("length")?;
        let cache = cache(&dir, 64)?;
        let tokens = vec![7; 3];
        let shape = state().shape;
        let pad = 1 << 20;
        let mut content = crafted_prefix(&cache.identity, &tokens, &shape)?;
        content.extend_from_slice(&1u64.to_le_bytes());
        let length_at = content.len();
        content.extend_from_slice(&0u64.to_le_bytes());
        content.resize(content.len() + pad, 0);
        let body = u64::try_from(content.len())?
            .checked_add(32)
            .context("crafted body length")?;
        let length_at_end = length_at.checked_add(8).context("blob length field")?;
        content
            .get_mut(length_at..length_at_end)
            .context("blob length field")?
            .copy_from_slice(&body.to_le_bytes());
        let path = dir.join("length.prefix");
        fs::write(&path, sealed(content)?)?;
        let error = length_error(&path, &cache.identity, &tokens);
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("runs past the end of the file")),
            "{error:?}"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn other_shapes_get_their_own_file_and_rejected_files_are_replaced() -> Result<()> {
        let dir = temp_dir("shape")?;
        let mut cache = cache(&dir, 64)?;
        let tokens = vec![4; 3];
        cache.store(tokens.clone(), state());
        cache.wait_for_writer();
        let wider = PrefixState {
            shape: vec![1, 3, 128],
            blobs: vec![vec![8; 20]],
            ..state()
        };
        assert!(cache.load(&tokens, &wider.shape).is_none());
        cache.store(tokens.clone(), wider);
        cache.wait_for_writer();
        let loaded = cache.load(&tokens, &[1, 3, 128]).context("wider state")?;
        assert_eq!(loaded.blobs, vec![vec![8; 20]]);
        assert_eq!(
            cache.load(&tokens, &state().shape).map(|state| state.blobs),
            Some(state().blobs)
        );
        let path = cache.path(&tokens, &state().shape);
        fs::write(&path, fs::read(cache.path(&tokens, &[1, 3, 128]))?)?;
        assert!(cache.load(&tokens, &state().shape).is_none());
        assert!(!path.exists());
        cache.store(tokens.clone(), state());
        cache.wait_for_writer();
        cache.discard(&tokens, &state().shape);
        assert!(!path.exists());
        let fresh = PrefixState {
            blobs: vec![vec![6; 5]],
            ..state()
        };
        cache.store(tokens.clone(), fresh);
        cache.wait_for_writer();
        assert_eq!(
            cache.load(&tokens, &state().shape).map(|state| state.blobs),
            Some(vec![vec![6; 5]])
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn states_over_the_budget_are_not_written() -> Result<()> {
        let dir = temp_dir("budget")?;
        let mut cache = cache(&dir, 1)?;
        let large = PrefixState {
            blobs: vec![vec![0; 2 << 20]],
            ..state()
        };
        assert!(!cache.admits(
            &[1, 2, 3],
            &large.shape,
            PrefixSize {
                blobs: 1,
                bytes: 2 << 20,
            }
        ));
        cache.store(vec![1, 2, 3], large);
        assert!(cache.writer.is_none());
        assert!(!cache.path(&[1, 2, 3], &state().shape).exists());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn admitted_state_at_the_budget_survives_its_own_eviction() -> Result<()> {
        let dir = temp_dir("budget-exact")?;
        let budget = 1u64 << 20;
        let mut cache = cache(&dir, 1)?;
        let tokens = vec![1, 2, 3];
        let shape = state().shape;
        let path = cache.path(&tokens, &shape);

        let raw_budget = PrefixState {
            position: tokens.len(),
            shape: shape.clone(),
            blobs: vec![vec![0xab; budget as usize]],
        };
        assert!(!cache.admits(
            &tokens,
            &shape,
            PrefixSize {
                blobs: 1,
                bytes: budget,
            }
        ));
        cache.store(tokens.clone(), raw_budget);
        assert!(cache.writer.is_none());
        assert!(!path.exists());

        let overhead = serialized_bytes(tokens.len(), shape.len(), 3, 0).context("overhead")?;
        let payload = usize::try_from(budget - overhead)?;
        let over_by_one = PrefixState {
            position: tokens.len(),
            shape: shape.clone(),
            blobs: vec![vec![1; 10], Vec::new(), vec![2; payload - 9]],
        };
        assert_eq!(state_file_bytes(&tokens, &over_by_one), Some(budget + 1));
        assert!(!cache.admits(
            &tokens,
            &shape,
            PrefixSize {
                blobs: 3,
                bytes: (payload + 1) as u64,
            }
        ));
        cache.store(tokens.clone(), over_by_one);
        assert!(cache.writer.is_none());
        assert!(!path.exists());

        let exact = PrefixState {
            position: tokens.len(),
            shape: shape.clone(),
            blobs: vec![vec![1; 10], Vec::new(), vec![2; payload - 10]],
        };
        assert_eq!(state_file_bytes(&tokens, &exact), Some(budget));
        assert!(cache.admits(
            &tokens,
            &shape,
            PrefixSize {
                blobs: 3,
                bytes: payload as u64,
            }
        ));
        let expected_blobs = exact.blobs.clone();
        cache.store(tokens.clone(), exact);
        assert!(cache.writer.is_some());
        cache.wait_for_writer();
        assert!(path.exists());
        assert_eq!(fs::metadata(&path)?.len(), budget);
        let loaded = cache.load(&tokens, &shape).context("exact budget state")?;
        assert_eq!(loaded.blobs, expected_blobs);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn serialized_size_matches_written_file_and_rejects_overflow() -> Result<()> {
        let dir = temp_dir("size")?;
        let cache = cache(&dir, 64)?;
        let cases = [
            (
                Vec::new(),
                PrefixState {
                    position: 0,
                    shape: Vec::new(),
                    blobs: Vec::new(),
                },
            ),
            (vec![1, 2, 3], state()),
            (
                vec![42; 17],
                PrefixState {
                    position: 17,
                    shape: vec![1, 2, 3, 4, 5],
                    blobs: vec![Vec::new(), vec![7; 33], vec![8; 99], vec![9; 1]],
                },
            ),
        ];
        for (index, (tokens, sample)) in cases.iter().enumerate() {
            let path = dir.join(format!("case-{index}.prefix"));
            let (temp, written) = write_temp(&path, &cache.identity, tokens, sample)?;
            assert_eq!(state_file_bytes(tokens, sample), Some(written));
            assert_eq!(fs::metadata(&temp)?.len(), written);
            fs::remove_file(&temp)?;
        }
        assert_eq!(serialized_bytes(1, 1, 1, u64::MAX), None);
        let huge = PrefixCache {
            dir: dir.join("huge"),
            max_bytes: u64::MAX,
            identity: cache.identity,
            writer: None,
        };
        assert!(!huge.admits(
            &[1, 2, 3],
            &[1, 3, 64],
            PrefixSize {
                blobs: 1,
                bytes: u64::MAX,
            }
        ));
        let mut zero = PrefixCache {
            dir: dir.join("zero"),
            max_bytes: 0,
            identity: cache.identity,
            writer: None,
        };
        assert!(!zero.admits(&[], &[], PrefixSize { blobs: 0, bytes: 0 }));
        zero.store(
            Vec::new(),
            PrefixState {
                position: 0,
                shape: Vec::new(),
                blobs: Vec::new(),
            },
        );
        assert!(zero.writer.is_none());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn eviction_removes_the_least_recently_used() -> Result<()> {
        let dir = temp_dir("evict")?;
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir)?;
        let old = cache_dir.join("old.prefix");
        let new = cache_dir.join("new.prefix");
        fs::write(&old, vec![0; 700 << 10])?;
        File::options()
            .append(true)
            .open(&old)?
            .set_modified(SystemTime::UNIX_EPOCH)?;
        fs::write(&new, vec![0; 700 << 10])?;
        evict(&cache_dir, 1 << 20, None)?;
        assert!(!old.exists());
        assert!(new.exists());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn eviction_preserves_newly_saved_file_with_equal_timestamps() -> Result<()> {
        let dir = temp_dir("evict-keep")?;
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&cache_dir)?;
        let existing = cache_dir.join("zzz.prefix");
        let fresh = cache_dir.join("aaa.prefix");
        let now = SystemTime::now();
        for path in [&existing, &fresh] {
            fs::write(path, vec![0; 700 << 10])?;
            File::options().append(true).open(path)?.set_modified(now)?;
        }
        evict(&cache_dir, 1 << 20, Some(&fresh))?;
        assert!(!existing.exists());
        assert!(fresh.exists());

        let mut cache = cache(&dir, 1)?;
        let stale = dir.join("cache/stale.prefix");
        fs::write(&stale, vec![0; 512 << 10])?;
        let tokens = vec![9, 8, 7];
        let shape = state().shape;
        let overhead = serialized_bytes(tokens.len(), shape.len(), 1, 0).context("overhead")?;
        let exact = PrefixState {
            position: tokens.len(),
            shape: shape.clone(),
            blobs: vec![vec![5; usize::try_from((1u64 << 20) - overhead)?]],
        };
        let target = cache.path(&tokens, &shape);
        cache.store(tokens.clone(), exact);
        cache.wait_for_writer();
        assert!(!stale.exists());
        assert!(target.exists());
        assert!(cache.load(&tokens, &shape).is_some());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn concurrent_writers_do_not_evict_each_others_files() -> Result<()> {
        use std::{
            fs::TryLockError,
            sync::{Arc, Barrier},
        };

        let dir = temp_dir("concurrent")?;
        let budget = 1u64 << 20;
        let shape = state().shape;
        let identity = [0x5a; 32];

        let lock_test = dir.join("lock-test");
        fs::create_dir_all(&lock_test)?;
        let held = lock_dir(&lock_test)?;
        let probe = OpenOptions::new()
            .write(true)
            .open(lock_test.join(LOCK_FILE))?;
        assert!(matches!(probe.try_lock(), Err(TryLockError::WouldBlock)));
        drop(held);
        probe.try_lock()?;
        drop(probe);

        for round in 0..20usize {
            let cache_dir = dir.join(format!("round-{round}"));
            fs::create_dir_all(&cache_dir)?;
            let tokens_a = vec![round, 1, 2];
            let tokens_b = vec![round, 3, 4];
            let state_a = PrefixState {
                position: 3,
                shape: shape.clone(),
                blobs: vec![vec![0x11; 700 << 10]],
            };
            let state_b = PrefixState {
                position: 3,
                shape: shape.clone(),
                blobs: vec![vec![0x22; 700 << 10]],
            };
            let path_a = cache_dir.join("aaa.prefix");
            let path_b = cache_dir.join("zzz.prefix");
            let (tmp_a, _) = write_temp(&path_a, &identity, &tokens_a, &state_a)?;
            let (tmp_b, _) = write_temp(&path_b, &identity, &tokens_b, &state_b)?;
            let barrier = Arc::new(Barrier::new(2));
            let spawn = |tmp: PathBuf, target: PathBuf, dir: PathBuf, gate: Arc<Barrier>| {
                thread::spawn(move || {
                    gate.wait();
                    publish(&dir, budget, &tmp, &target)
                })
            };
            let first = spawn(
                tmp_a,
                path_a.clone(),
                cache_dir.clone(),
                Arc::clone(&barrier),
            );
            let second = spawn(tmp_b, path_b.clone(), cache_dir.clone(), barrier);
            first.join().expect("first publisher panicked")?;
            second.join().expect("second publisher panicked")?;

            let surviving: Vec<_> = fs::read_dir(&cache_dir)?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().is_some_and(|ext| ext == EXTENSION))
                .collect();
            assert_eq!(surviving.len(), 1, "round {round}: {surviving:?}");
            let total: u64 = surviving
                .iter()
                .map(|path| fs::metadata(path).map(|meta| meta.len()))
                .collect::<std::io::Result<Vec<_>>>()?
                .into_iter()
                .sum();
            assert!(total <= budget);
            let saved = surviving.first().context("surviving prefix")?;
            let (tokens, expected) = if saved == &path_a {
                (&tokens_a, 0x11u8)
            } else {
                (&tokens_b, 0x22u8)
            };
            let loaded = read_file(saved, &identity, tokens)?;
            assert_eq!(loaded.blobs, vec![vec![expected; 700 << 10]]);
        }

        let shared = dir.join("shared");
        fs::create_dir_all(&shared)?;
        let mut first = PrefixCache {
            dir: shared.clone(),
            max_bytes: budget,
            identity,
            writer: None,
        };
        let mut second = PrefixCache {
            dir: shared.clone(),
            max_bytes: budget,
            identity,
            writer: None,
        };
        let same_tokens = vec![99, 98, 97];
        let same_state = || PrefixState {
            position: 3,
            shape: shape.clone(),
            blobs: vec![vec![0x33; 700 << 10]],
        };
        first.store(same_tokens.clone(), same_state());
        second.store(same_tokens.clone(), same_state());
        first.wait_for_writer();
        second.wait_for_writer();
        assert_eq!(
            first.load(&same_tokens, &shape).map(|loaded| loaded.blobs),
            Some(same_state().blobs)
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
