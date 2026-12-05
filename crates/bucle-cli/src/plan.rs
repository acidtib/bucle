use std::{
    collections::BTreeMap,
    io::IsTerminal,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use bucle_engine::{
    cuda::{
        CudaState, INITIAL_KV_TOKENS, LARGE_CHUNK_GROWTH,
        vision::{planned_vram_bytes, planned_weight_bytes},
    },
    layout::ExpertLayout,
    vision::MAX_TOKENS,
};
use clap::Args;
use cudarc::driver::CudaContext;

use crate::{
    hub,
    startup::{MIB, available_bytes, check_primary_vram, first_page_bytes, fixed_bytes},
};

const GIB: f64 = (1u64 << 30) as f64;
const SPEED_MARGIN: f64 = 0.8;
const HEADER_WORKERS: usize = 8;
const PROGRESS_CLEAR: usize = 48;

pub const DEFAULT_SOURCES: [&str; 2] = [
    "unsloth/Inkling-2-Mini-GGUF",
    "ggml-org/Inkling-2-Mini-GGUF",
];

#[derive(Args)]
pub struct PlanArgs {
    #[arg(
        help = "owner/repo, or local GGUF files and directories holding them. Defaults to the Inkling 2 Mini repositories (unsloth/Inkling-2-Mini-GGUF and ggml-org/Inkling-2-Mini-GGUF)"
    )]
    sources: Vec<String>,
    #[arg(
        long,
        help = "Plan for this much available host RAM, in GiB, instead of what is available now"
    )]
    ram_gib: Option<f64>,
    #[arg(
        long,
        num_args = 1..,
        help = "Plan for GPUs with this much expert cache each, in MiB, instead of the GPUs here"
    )]
    gpu_mib: Vec<u64>,
}

struct Routes {
    decode_tokens: usize,
    visits: usize,
    experts: usize,
    total: Vec<Vec<u64>>,
    decode: Vec<Vec<u64>>,
}

fn numbers<T: std::str::FromStr>(line: Option<&str>) -> Result<Vec<T>>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    Ok(line
        .context("short table")?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?)
}

impl Routes {
    fn recorded() -> Result<Self> {
        Self::parse(include_str!("plan_routes.txt"))
    }

    fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let head: Vec<usize> = numbers(lines.next())?;
        let [_, decode_tokens, visits, experts] = head[..] else {
            bail!("route table header");
        };
        let mut table = || -> Result<Vec<Vec<u64>>> {
            (0..visits)
                .map(|_| {
                    let row: Vec<u64> = numbers(lines.next())?;
                    ensure!(row.len() == experts, "route table row width");
                    Ok(row)
                })
                .collect()
        };
        let total = table()?;
        let decode = table()?;
        ensure!(decode_tokens > 0, "route table without decode tokens");
        Ok(Self {
            decode_tokens,
            visits,
            experts,
            total,
            decode,
        })
    }
}

struct Quality {
    size: u64,
    name: String,
    kl: [f64; 3],
}

fn measured_quality() -> Result<Vec<Quality>> {
    include_str!("plan_quality.txt")
        .lines()
        .map(|line| {
            let mut parts = line.split_whitespace();
            let size = parts.next().context("quality size")?.parse()?;
            let name = parts.next().context("quality name")?.to_string();
            let kl: Vec<f64> = parts.map(str::parse).collect::<Result<_, _>>()?;
            let kl: [f64; 3] = kl.try_into().ok().context("quality KL columns")?;
            Ok(Quality { size, name, kl })
        })
        .collect()
}

struct Gpu {
    ordinal: usize,
    name: String,
    total_bytes: u64,
    bandwidth: Option<u64>,
    display: bool,
    free: usize,
    total: usize,
}

enum Gpus {
    Given(Vec<u64>),
    Detected(Vec<Gpu>),
}

struct Pool {
    gpus: Gpus,
    host_available: u64,
    headroom: u64,
}

fn probe_devices() -> Result<Vec<Gpu>> {
    let probes = crate::gpus::probe_all()?;
    probes
        .iter()
        .map(|probe| -> Result<Gpu> {
            let device = CudaContext::new(probe.ordinal)
                .with_context(|| format!("open CUDA device {} for plan", probe.ordinal))?;
            let (free, total) = device
                .mem_get_info()
                .with_context(|| format!("read VRAM on CUDA device {}", probe.ordinal))?;
            Ok(Gpu {
                ordinal: probe.ordinal,
                name: probe.name.clone(),
                total_bytes: probe.total_bytes,
                bandwidth: probe.bandwidth,
                display: probe.display,
                free,
                total,
            })
        })
        .collect()
}

impl Pool {
    fn detect(ram_gib: Option<f64>, gpu_mib: &[u64]) -> Result<Self> {
        let (_, available, headroom) = CudaState::host_memory()?;
        let host_available = match ram_gib {
            Some(gib) => {
                ensure!(gib > 0.0 && gib.is_finite(), "--ram-gib must be positive");
                (gib * GIB) as u64
            }
            None => available,
        };
        if gpu_mib.is_empty() {
            Self::from_devices(probe_devices()?, host_available, headroom)
        } else {
            Ok(Self {
                gpus: Gpus::Given(gpu_mib.iter().map(|mib| mib * MIB as u64).collect()),
                host_available,
                headroom,
            })
        }
    }

    fn from_devices(devices: Vec<Gpu>, host_available: u64, headroom: u64) -> Result<Self> {
        crate::gpus::ensure_devices(devices.len())?;
        Ok(Self {
            gpus: Gpus::Detected(devices),
            host_available,
            headroom,
        })
    }

    fn budgets(&self, layout: &ExpertLayout) -> Result<Vec<u64>> {
        let devices = match &self.gpus {
            Gpus::Given(bytes) => return Ok(bytes.clone()),
            Gpus::Detected(devices) => devices,
        };
        let ring_bytes = usize::try_from(layout.sliding_row_bytes)
            .context("sliding-window ring too large")?
            .checked_mul(LARGE_CHUNK_GROWTH)
            .context("sliding-window ring too large")?;
        let fixed = fixed_bytes(
            layout.dense_bytes(),
            false,
            ring_bytes,
            0,
            planned_vram_bytes(),
        )?;
        let bytes_per_token = usize::try_from(layout.kv_bytes_per_token)
            .context("K/V row too large for this platform")?;
        devices
            .iter()
            .map(|device| -> Result<u64> {
                let available = available_bytes(
                    device.ordinal,
                    device.free,
                    device.total,
                    fixed,
                    device.display,
                );
                let first_page = if device.ordinal == 0 {
                    let page =
                        first_page_bytes(None, INITIAL_KV_TOKENS, available, bytes_per_token)?;
                    check_primary_vram(
                        &device.name,
                        device.total_bytes,
                        fixed,
                        device.display,
                        page,
                    )?;
                    page
                } else {
                    0
                };
                u64::try_from(available.saturating_sub(first_page))
                    .context("GPU budget too large for this platform")
            })
            .collect()
    }

    fn bandwidths(&self) -> Vec<Option<u64>> {
        match &self.gpus {
            Gpus::Given(bytes) => vec![None; bytes.len()],
            Gpus::Detected(devices) => devices.iter().map(|device| device.bandwidth).collect(),
        }
    }
}

struct Class {
    expert_bytes: u64,
    routes: f64,
    hits: f64,
}

struct Estimate {
    slots: Vec<usize>,
    gpu_expert_bytes: u64,
    decode_hits: f64,
    classes: Vec<Class>,
}

fn estimate(layout: &ExpertLayout, gpu_bytes: &[u64], routes: &Routes) -> Result<Estimate> {
    ensure!(
        routes.visits == layout.visit_layers.len()
            && layout
                .layers
                .iter()
                .all(|layer| layer.experts == routes.experts),
        "the recorded routes are for another model shape"
    );
    let mut counts = vec![vec![(0u64, 0u64); routes.experts]; layout.layers.len()];
    for ((&layer, total), decode) in layout
        .visit_layers
        .iter()
        .zip(&routes.total)
        .zip(&routes.decode)
    {
        let row = counts.get_mut(layer).context("visit layer")?;
        for ((slot, &total), &decode) in row.iter_mut().zip(total).zip(decode) {
            slot.0 += total;
            slot.1 += decode;
        }
    }
    let mut groups: BTreeMap<(String, String, u64), Vec<usize>> = BTreeMap::new();
    for (index, layer) in layout.layers.iter().enumerate() {
        groups
            .entry((
                layer.gate_up.clone(),
                layer.down.clone(),
                layer.expert_bytes,
            ))
            .or_default()
            .push(index);
    }
    let mut slots = vec![0usize; gpu_bytes.len()];
    let mut gpu_expert_bytes = 0;
    let mut classes = Vec::new();
    for ((_, _, stride), layers) in groups {
        ensure!(stride > 0, "empty experts");
        let demand = stride * routes.experts as u64 * layers.len() as u64;
        let mut remaining = demand / stride;
        let mut class_slots = 0;
        for (device, &budget) in slots.iter_mut().zip(gpu_bytes) {
            let share = (u128::from(budget) * u128::from(demand)
                / u128::from(layout.expert_bytes.max(1))) as u64;
            let count = (share / stride).min(remaining);
            remaining -= count;
            *device += count as usize;
            class_slots += count;
        }
        gpu_expert_bytes += class_slots * stride;
        let mut ranked: Vec<(u64, u64)> = layers
            .iter()
            .filter_map(|&layer| counts.get(layer))
            .flatten()
            .copied()
            .collect();
        ranked.sort_unstable_by(|left, right| right.cmp(left));
        let routes_total: u64 = ranked.iter().map(|&(_, decode)| decode).sum();
        let hits: u64 = ranked
            .iter()
            .take(class_slots as usize)
            .map(|&(_, decode)| decode)
            .sum();
        let per_token = routes.decode_tokens as f64;
        classes.push(Class {
            expert_bytes: stride,
            routes: routes_total as f64 / per_token,
            hits: hits as f64 / per_token,
        });
    }
    let routes_total: f64 = classes.iter().map(|class| class.routes).sum();
    let hits: f64 = classes.iter().map(|class| class.hits).sum();
    Ok(Estimate {
        slots,
        gpu_expert_bytes,
        decode_hits: hits / routes_total.max(f64::MIN_POSITIVE),
        classes,
    })
}

struct Speed {
    base_ms: f64,
    ms_per_missed_mib: f64,
}

const ONE_CARD: Speed = Speed {
    base_ms: 43.9,
    ms_per_missed_mib: 0.0161,
};

const MORE_CARDS: Speed = Speed {
    base_ms: 31.9,
    ms_per_missed_mib: 0.0457,
};

const REFERENCE_BANDWIDTH: f64 = 320_320_000_000.0;
const MIN_BANDWIDTH_SCALE: f64 = 0.1;
const MAX_BANDWIDTH_SCALE: f64 = 10.0;

fn bandwidth_scale(slots: &[usize], bandwidths: &[Option<u64>]) -> f64 {
    let mut slowest: Option<u64> = None;
    for (&used, bandwidth) in slots.iter().zip(bandwidths) {
        if used == 0 {
            continue;
        }
        let Some(bandwidth) = bandwidth else {
            return 1.0;
        };
        slowest = Some(slowest.map_or(*bandwidth, |slowest| slowest.min(*bandwidth)));
    }
    let Some(slowest) = slowest.filter(|&slowest| slowest > 0) else {
        return 1.0;
    };
    (REFERENCE_BANDWIDTH / slowest as f64).clamp(MIN_BANDWIDTH_SCALE, MAX_BANDWIDTH_SCALE)
}

fn decode_ms(estimate: &Estimate, bandwidths: &[Option<u64>]) -> f64 {
    let cards = estimate.slots.iter().filter(|&&slots| slots > 0).count();
    let speed = if cards > 1 { MORE_CARDS } else { ONE_CARD };
    let missed_mib: f64 = estimate
        .classes
        .iter()
        .map(|class| (class.routes - class.hits) * class.expert_bytes as f64 / MIB as f64)
        .sum();
    speed.base_ms * bandwidth_scale(&estimate.slots, bandwidths)
        + speed.ms_per_missed_mib * missed_mib
}

struct Row {
    name: String,
    size: u64,
    layout: Result<ExpertLayout>,
}

struct Pending {
    name: String,
    size: u64,
    source: Source,
}

enum Source {
    Remote(hub::HeaderSource),
    Local(PathBuf),
}

struct HeaderProgress {
    total: usize,
    done: Mutex<usize>,
    enabled: bool,
}

impl HeaderProgress {
    fn new(total: usize) -> Self {
        let enabled = total > 0 && std::io::stderr().is_terminal();
        if enabled {
            eprint!("\rReading GGUF headers: 0/{total}");
        }
        Self {
            total,
            done: Mutex::new(0),
            enabled,
        }
    }

    fn finished_one(&self) {
        let mut done = match self.done.lock() {
            Ok(done) => done,
            Err(poisoned) => poisoned.into_inner(),
        };
        *done += 1;
        if self.enabled {
            eprint!("\rReading GGUF headers: {}/{}", *done, self.total);
        }
    }
}

impl Drop for HeaderProgress {
    fn drop(&mut self) {
        if self.enabled {
            eprint!("\r{}\r", " ".repeat(PROGRESS_CLEAR));
        }
    }
}

fn local_pending(path: &Path) -> Result<Vec<Pending>> {
    let mut paths = Vec::new();
    if path.is_dir() {
        let mut found: Vec<_> = std::fs::read_dir(path)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "gguf"))
            .collect();
        found.sort();
        paths.extend(found);
    } else {
        paths.push(path.to_path_buf());
    }
    paths
        .into_iter()
        .map(|path| {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let size = std::fs::metadata(&path)?.len();
            Ok(Pending {
                name,
                size,
                source: Source::Local(path),
            })
        })
        .collect()
}

fn read_pending(pending: &Pending) -> Row {
    let layout = match &pending.source {
        Source::Remote(source) => hub::read_header_source(source, ExpertLayout::read),
        Source::Local(path) => hub::read_file_header(path, ExpertLayout::read),
    };
    Row {
        name: pending.name.clone(),
        size: pending.size,
        layout,
    }
}

fn rows(sources: &[String]) -> Result<Vec<Row>> {
    let mut per_source: Vec<Option<Vec<Pending>>> = (0..sources.len()).map(|_| None).collect();
    let mut remotes = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        let path = Path::new(source);
        if path.exists() {
            per_source[index] = Some(local_pending(path)?);
        } else {
            remotes.push((index, source));
        }
    }
    let fetched: Vec<Result<Vec<hub::HeaderSource>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = remotes
            .iter()
            .map(|&(_, source)| scope.spawn(move || hub::repo_header_sources(source)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| anyhow!("reading a repository's file list stopped"))?
            })
            .collect()
    });
    for ((index, source), fetched) in remotes.iter().zip(fetched) {
        let headers = fetched?;
        per_source[*index] = Some(
            headers
                .into_iter()
                .map(|header| Pending {
                    name: if sources.len() > 1 {
                        format!("{source}/{}", header.name)
                    } else {
                        header.name.clone()
                    },
                    size: header.size,
                    source: Source::Remote(header),
                })
                .collect(),
        );
    }
    let pending: Vec<Pending> = per_source
        .into_iter()
        .map(|source| source.context("missing header sources"))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    let total = pending.len();
    let progress = HeaderProgress::new(total);
    let next = AtomicUsize::new(0);
    let workers = total.min(HEADER_WORKERS);
    let read: Vec<(usize, Row)> = std::thread::scope(|scope| -> Result<Vec<(usize, Row)>> {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut rows = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(pending) = pending.get(index) else {
                            break;
                        };
                        rows.push((index, read_pending(pending)));
                        progress.finished_one();
                    }
                    rows
                })
            })
            .collect();
        let mut rows = Vec::with_capacity(total);
        for handle in handles {
            let mut done = handle
                .join()
                .map_err(|_| anyhow!("reading a GGUF header stopped"))?;
            rows.append(&mut done);
        }
        Ok(rows)
    })?;
    drop(progress);
    let mut read = read;
    read.sort_unstable_by_key(|(index, _)| *index);
    Ok(read.into_iter().map(|(_, row)| row).collect())
}

pub struct Usable {
    pub speed: f64,
    pub quality: Option<(String, [f64; 3])>,
    pub bits: f64,
}

pub struct Candidate {
    pub name: String,
    pub size: u64,
    pub usable: Result<Usable>,
}

fn candidates(
    sources: &[String],
    ram_gib: Option<f64>,
    gpu_mib: &[u64],
) -> Result<(Pool, Vec<Candidate>, Vec<Estimate>)> {
    let routes = Routes::recorded()?;
    let quality = measured_quality()?;
    let rows = rows(sources)?;
    let pool = Pool::detect(ram_gib, gpu_mib)?;
    let bandwidths = pool.bandwidths();
    let mut candidates = Vec::new();
    let mut estimates = Vec::new();
    for row in rows {
        let usable = (|| -> Result<_> {
            let layout = row.layout?;
            ensure!(layout.cuda(), "no CUDA kernel for its expert formats");
            let gpu_bytes = pool.budgets(&layout)?;
            let estimate = estimate(&layout, &gpu_bytes, &routes)?;
            let needed =
                layout.file_bytes.saturating_sub(estimate.gpu_expert_bytes) + pool.headroom;
            ensure!(
                needed <= pool.host_available,
                "needs {:.1} GiB of host RAM",
                needed as f64 / GIB
            );
            let kl = quality
                .iter()
                .find(|quality| quality.size == row.size)
                .map(|quality| (quality.name.clone(), quality.kl));
            let speed = 1000.0 / decode_ms(&estimate, &bandwidths);
            let bits = layout.bits_per_expert_weight();
            estimates.push(estimate);
            Ok(Usable {
                speed,
                quality: kl,
                bits,
            })
        })();
        candidates.push(Candidate {
            name: row.name,
            size: row.size,
            usable,
        });
    }
    Ok((pool, candidates, estimates))
}

fn mean(kl: &[f64; 3]) -> f64 {
    kl.iter().sum::<f64>() / kl.len() as f64
}

struct TableRow {
    name: String,
    gib: f64,
    bits: Option<f64>,
    speed: Option<f64>,
    hits: Option<f64>,
    kl: Option<f64>,
    note: Option<String>,
    picked: bool,
}

struct Cells {
    file: String,
    gib: String,
    bits: String,
    speed: String,
    hits: String,
    kl: String,
    note: String,
    picked: bool,
}

fn short_name(name: &str) -> String {
    let mut parts = name.split('/');
    let first = parts.next().unwrap_or(name);
    let rest: Vec<&str> = parts.collect();
    let file = rest.last().copied().unwrap_or(first);
    let stem = match file.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case("gguf") => stem,
        _ => file,
    };
    let quant = stem.strip_prefix("Inkling-2-Mini-").unwrap_or(stem);
    if rest.is_empty() {
        quant.to_owned()
    } else {
        format!("{first}/{quant}")
    }
}

fn short_names(rows: &[TableRow]) -> Vec<String> {
    let mut labels: Vec<String> = rows.iter().map(|row| short_name(&row.name)).collect();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for label in &labels {
        *counts.entry(label.clone()).or_default() += 1;
    }
    for (row, label) in rows.iter().zip(&mut labels) {
        if counts.get(label).copied().unwrap_or(0) > 1 {
            *label = row.name.clone();
        }
    }
    labels
}

fn render_table(rows: &[TableRow]) -> String {
    let labels = short_names(rows);
    let cells: Vec<Cells> = rows
        .iter()
        .zip(labels)
        .map(|(row, file)| Cells {
            file,
            gib: format!("{:.1}", row.gib),
            bits: row
                .bits
                .map_or_else(|| "-".to_owned(), |bits| format!("{bits:.2}")),
            speed: row
                .speed
                .map_or_else(|| "-".to_owned(), |speed| format!("{speed:.1}")),
            hits: row
                .hits
                .map_or_else(|| "-".to_owned(), |hits| format!("{:.1}%", 100.0 * hits)),
            kl: row
                .kl
                .map_or_else(|| "-".to_owned(), |kl| format!("{kl:.4}")),
            note: row.note.clone().unwrap_or_default(),
            picked: row.picked,
        })
        .collect();
    let show_note = cells.iter().any(|row| !row.note.is_empty());
    let mut file_width = "File".len();
    let mut gib_width = "GiB".len();
    let mut bits_width = "bpw".len();
    let mut speed_width = "est tok/s".len();
    let mut hits_width = "decode hits".len();
    let mut kl_width = "mean KL".len();
    let mut note_width = "Note".len();
    for row in &cells {
        file_width = file_width.max(row.file.chars().count());
        gib_width = gib_width.max(row.gib.len());
        bits_width = bits_width.max(row.bits.len());
        speed_width = speed_width.max(row.speed.len());
        hits_width = hits_width.max(row.hits.len());
        kl_width = kl_width.max(row.kl.len());
        note_width = note_width.max(row.note.len());
    }
    let mut out = String::new();
    let mut header = format!(
        "   {:<file_width$}  {:>gib_width$}  {:>bits_width$}  {:>speed_width$}  {:>hits_width$}  {:>kl_width$}",
        "File", "GiB", "bpw", "est tok/s", "decode hits", "mean KL",
    );
    if show_note {
        header.push_str(&format!("  {:<note_width$}", "Note"));
    }
    out.push_str(header.trim_end());
    out.push('\n');
    for row in &cells {
        let marker = if row.picked { "*" } else { " " };
        let mut line = format!(
            "{marker}  {:<file_width$}  {:>gib_width$}  {:>bits_width$}  {:>speed_width$}  {:>hits_width$}  {:>kl_width$}",
            row.file, row.gib, row.bits, row.speed, row.hits, row.kl,
        );
        if show_note {
            line.push_str(&format!("  {:<note_width$}", row.note));
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

fn short_reason(error: &anyhow::Error) -> String {
    let text = format!("{error:#}");
    if text.contains("no CUDA kernel") {
        "no CUDA kernel".to_owned()
    } else if let Some(start) = text.find("needs ")
        && let Some(end) = text[start..].find(" of host RAM")
    {
        format!("{} RAM", &text[start..start + end])
    } else if text.contains("another model shape") {
        "other model shape".to_owned()
    } else if text.contains("needs at least") {
        "too big for GPU 0".to_owned()
    } else if text.contains("unsupported") {
        "unsupported type".to_owned()
    } else if text.contains("could not read the GGUF header") {
        "unreadable header".to_owned()
    } else {
        "cannot run".to_owned()
    }
}

pub fn pick(candidates: &[Candidate]) -> Option<&Candidate> {
    let usable: Vec<_> = candidates
        .iter()
        .filter_map(|candidate| Some((candidate, candidate.usable.as_ref().ok()?)))
        .collect();
    let fastest = usable
        .iter()
        .map(|(_, usable)| usable.speed)
        .fold(0.0, f64::max);
    usable
        .into_iter()
        .filter(|(_, usable)| usable.speed >= SPEED_MARGIN * fastest)
        .min_by(
            |(_, left), (_, right)| match (&left.quality, &right.quality) {
                (Some((_, left)), Some((_, right))) => mean(left).total_cmp(&mean(right)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => right.bits.total_cmp(&left.bits),
            },
        )
        .map(|(candidate, _)| candidate)
}

pub fn resolve_model(model: &std::ffi::OsStr, replan: bool) -> Result<std::path::PathBuf> {
    let repo = model
        .to_str()
        .filter(|text| !Path::new(text).exists() && !text.contains(':'))
        .filter(|text| text.split('/').count() == 2);
    if let Some(repo) = repo {
        let identity = hardware_identity()?;
        let remembered = if replan {
            None
        } else {
            hub::planned(repo, &identity)
        };
        let planned = match remembered {
            Some(name) => Some(name),
            None => match choose(&[repo.to_string()]) {
                Ok(name) => {
                    eprintln!("bucle plan picked {name} for this machine");
                    hub::remember_plan(repo, &name, &identity)?;
                    Some(name)
                }
                Err(error) => {
                    eprintln!("warning: could not plan a quant for {repo} ({error:#})");
                    None
                }
            },
        };
        if let Some(name) = planned {
            return hub::pull(&format!("{repo}/{name}"), hub::Role::Model);
        }
    }
    hub::local_or_pull(model, hub::Role::Model)
}

fn hardware_identity() -> Result<String> {
    let probes = crate::gpus::probe_all()?;
    crate::gpus::ensure_devices(probes.len())?;
    let (total, _, _) = CudaState::host_memory()?;
    let gpus: Vec<String> = probes
        .iter()
        .map(|probe| format!("{} {}", probe.name, probe.total_bytes))
        .collect();
    Ok(format!("{}; host RAM {} GiB", gpus.join(", "), total >> 30))
}

pub fn choose(sources: &[String]) -> Result<String> {
    let (_, candidates, _) = candidates(sources, None, &[])?;
    Ok(pick(&candidates)
        .context("no file fits this machine")?
        .name
        .clone())
}

fn plan_sources(sources: &[String]) -> Vec<String> {
    if sources.is_empty() {
        DEFAULT_SOURCES
            .iter()
            .map(|source| (*source).to_owned())
            .collect()
    } else {
        sources.to_vec()
    }
}

fn vision_line() -> String {
    format!(
        "Vision encoder: {:.2} GiB on GPU 0 at {} image tokens ({:.2} GiB weights)",
        planned_vram_bytes() as f64 / GIB,
        MAX_TOKENS,
        planned_weight_bytes() as f64 / GIB
    )
}

pub fn plan(args: &PlanArgs) -> Result<()> {
    let sources = plan_sources(&args.sources);
    let (pool, candidates, estimates) = candidates(&sources, args.ram_gib, &args.gpu_mib)?;
    let gpus = match &pool.gpus {
        Gpus::Given(bytes) => format!(
            "Expert cache: {}",
            bytes
                .iter()
                .enumerate()
                .map(|(ordinal, bytes)| format!("GPU {ordinal} {:.1} GiB", *bytes as f64 / GIB))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Gpus::Detected(devices) => devices
            .iter()
            .map(|device| {
                format!(
                    "GPU {} {:.1} GiB free",
                    device.ordinal,
                    device.free as f64 / GIB
                )
            })
            .collect::<Vec<_>>()
            .join(", "),
    };
    println!(
        "{gpus}; host RAM available {:.1} GiB",
        pool.host_available as f64 / GIB
    );
    let picked = pick(&candidates);
    let mut estimates = estimates.iter();
    let mut table = Vec::new();
    for candidate in &candidates {
        let mut row = TableRow {
            name: candidate.name.clone(),
            gib: candidate.size as f64 / GIB,
            bits: None,
            speed: None,
            hits: None,
            kl: None,
            note: None,
            picked: picked.is_some_and(|picked| picked.name == candidate.name),
        };
        match &candidate.usable {
            Ok(usable) => {
                let estimate = estimates.next().context("estimate per usable file")?;
                row.bits = Some(usable.bits);
                row.speed = Some(usable.speed);
                row.hits = Some(estimate.decode_hits);
                row.kl = usable.quality.as_ref().map(|(_, kl)| mean(kl));
            }
            Err(error) => row.note = Some(short_reason(error)),
        }
        table.push(row);
    }
    print!("{}", render_table(&table));
    println!("\n{}", vision_line());
    let failed: Vec<_> = candidates
        .iter()
        .filter_map(|candidate| Some((candidate, candidate.usable.as_ref().err()?)))
        .filter(|(_, error)| {
            let reason = short_reason(error);
            reason != "no CUDA kernel" && reason != "too big for GPU 0" && !reason.ends_with(" RAM")
        })
        .collect();
    if !failed.is_empty() {
        println!("\nDetails:");
        for (candidate, error) in failed {
            println!("  {}: {error:#}", candidate.name);
        }
    }
    match picked {
        Some(candidate) => println!(
            "\nPick: {} (lowest measured KL within {:.0}% of the fastest estimate)",
            candidate.name,
            100.0 * (1.0 - SPEED_MARGIN)
        ),
        None => println!("\nNo file fits this machine."),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn plan_without_sources_uses_the_inkling_repositories() {
        assert_eq!(
            super::plan_sources(&[]),
            [
                "unsloth/Inkling-2-Mini-GGUF",
                "ggml-org/Inkling-2-Mini-GGUF"
            ]
        );
        let given = vec!["owner/repo".to_owned()];
        assert_eq!(super::plan_sources(&given), given);
    }

    use bucle_engine::layout::LayerExperts;

    use super::*;

    fn layout(expert_mib: u64) -> ExpertLayout {
        let layer = LayerExperts {
            experts: 128,
            used: 8,
            visits: 0,
            gate_up: "GgmlNv4".into(),
            down: "GgmlNv4".into(),
            expert_bytes: expert_mib * MIB as u64,
            cuda: true,
        };
        let layers = vec![layer; 24];
        let visit_layers: Vec<usize> = (0..6)
            .chain((0..3).flat_map(|_| 6..18))
            .chain(18..24)
            .collect();
        let expert_bytes = 24 * 128 * expert_mib * MIB as u64;
        ExpertLayout {
            file_bytes: expert_bytes + (2 << 30),
            expert_bytes,
            expert_values: expert_bytes,
            dense_gpu_bytes: 2 << 30,
            layers,
            visit_layers,
            sliding_row_bytes: 0,
            kv_bytes_per_token: 0,
        }
    }

    fn budgets(gpu_mib: &[u64]) -> Vec<u64> {
        gpu_mib.iter().map(|mib| mib * MIB as u64).collect()
    }

    #[test]
    fn zero_gpus_are_rejected_when_detecting_pool() {
        let Err(error) = Pool::from_devices(Vec::new(), 64 << 30, 2 << 30) else {
            panic!("a pool with no GPUs was accepted");
        };
        assert_eq!(error.to_string(), crate::gpus::NO_DEVICES_MESSAGE);
    }

    #[test]
    fn detected_pool_sizes_gpu_budgets_per_file_layout() -> Result<()> {
        let gpu = Gpu {
            ordinal: 0,
            name: "test card".to_owned(),
            total_bytes: 8 << 30,
            bandwidth: None,
            display: false,
            free: 7 << 30,
            total: 8 << 30,
        };
        let pool = Pool::from_devices(vec![gpu], 64 << 30, 2 << 30)?;
        let small = layout(5);
        let mut large = layout(5);
        large.dense_gpu_bytes = 3 << 30;
        let small = pool.budgets(&small)?;
        let large = pool.budgets(&large)?;
        assert_eq!(small.len(), 1);
        assert_eq!(large.len(), 1);
        assert_eq!(small[0], large[0] + (1 << 30));
        Ok(())
    }

    #[test]
    fn recorded_routes_parse() -> Result<()> {
        let routes = Routes::recorded()?;
        assert_eq!(
            (routes.visits, routes.experts, routes.decode_tokens),
            (48, 128, 128)
        );
        let decode: u64 = routes.decode.iter().flatten().sum();
        assert_eq!(decode, 128 * 48 * 8);
        Ok(())
    }

    #[test]
    fn hits_grow_with_the_cache_and_stop_at_every_expert() -> Result<()> {
        let routes = Routes::recorded()?;
        let layout = layout(5);
        let none = estimate(&layout, &budgets(&[0]), &routes)?;
        let one = estimate(&layout, &budgets(&[4000]), &routes)?;
        let two = estimate(&layout, &budgets(&[4000, 7000]), &routes)?;
        let all = estimate(&layout, &budgets(&[100_000]), &routes)?;
        assert_eq!(none.decode_hits, 0.0);
        assert!(0.0 < one.decode_hits && one.decode_hits < two.decode_hits);
        assert_eq!(all.decode_hits, 1.0);
        assert_eq!(all.slots, vec![24 * 128]);
        assert!(
            decode_ms(&none, &[None]) > decode_ms(&one, &[None])
                && decode_ms(&one, &[None]) > decode_ms(&all, &[None])
        );
        Ok(())
    }

    fn decode_estimate(slots: Vec<usize>, routes: f64, hits: f64) -> Estimate {
        Estimate {
            slots,
            gpu_expert_bytes: 0,
            decode_hits: 0.0,
            classes: vec![Class {
                expert_bytes: MIB as u64,
                routes,
                hits,
            }],
        }
    }

    #[test]
    fn bandwidth_scales_the_base_decode_time_and_leaves_misses() {
        let estimate = decode_estimate(vec![1], 2.0, 0.0);
        let miss = ONE_CARD.ms_per_missed_mib * 2.0;
        let at_reference = decode_ms(&estimate, &[Some(REFERENCE_BANDWIDTH as u64)]);
        assert!((at_reference - ONE_CARD.base_ms - miss).abs() < 1e-9);
        let twice = decode_ms(&estimate, &[Some(2 * 320_320_000_000)]);
        assert!((twice - ONE_CARD.base_ms / 2.0 - miss).abs() < 1e-9);
        assert!((at_reference - twice - ONE_CARD.base_ms / 2.0).abs() < 1e-9);
    }

    #[test]
    fn unknown_bandwidth_keeps_todays_numbers() {
        let estimate = decode_estimate(vec![1], 2.0, 2.0);
        let today = decode_ms(&estimate, &[None]);
        assert_eq!(today, ONE_CARD.base_ms);
        assert_eq!(decode_ms(&estimate, &[]), today);
        let given = Pool {
            gpus: Gpus::Given(vec![MIB as u64]),
            host_available: 0,
            headroom: 0,
        };
        assert_eq!(given.bandwidths(), vec![None]);
    }

    #[test]
    fn slowest_card_holding_slots_sets_the_scale() {
        let estimate = decode_estimate(vec![1, 1], 1.0, 1.0);
        let bandwidths = [Some(2 * 320_320_000_000), Some(160_160_000_000)];
        let slow = decode_ms(&estimate, &bandwidths);
        assert!((slow - 2.0 * MORE_CARDS.base_ms).abs() < 1e-9);
        let idle_fast = decode_estimate(vec![1, 0], 1.0, 1.0);
        let fast = decode_ms(&idle_fast, &bandwidths);
        assert!((fast - ONE_CARD.base_ms / 2.0).abs() < 1e-9);
    }

    #[test]
    fn bandwidth_scale_is_clamped() {
        let estimate = decode_estimate(vec![1], 1.0, 1.0);
        assert_eq!(
            decode_ms(&estimate, &[Some(1)]),
            ONE_CARD.base_ms * MAX_BANDWIDTH_SCALE
        );
        assert_eq!(
            decode_ms(&estimate, &[Some(u64::MAX)]),
            ONE_CARD.base_ms * MIN_BANDWIDTH_SCALE
        );
    }

    #[test]
    fn pick_takes_the_best_measured_quality_within_the_margin() {
        let candidate = |name: &str, speed: f64, kl: Option<f64>, bits: f64| Candidate {
            name: name.into(),
            size: 0,
            usable: Ok(Usable {
                speed,
                quality: kl.map(|kl| (name.into(), [kl; 3])),
                bits,
            }),
        };
        let candidates = [
            candidate("fast", 30.0, Some(0.2), 3.0),
            candidate("good", 25.0, Some(0.04), 5.0),
            candidate("best but slow", 15.0, Some(0.0), 8.5),
            candidate("unmeasured", 29.0, None, 6.0),
            Candidate {
                name: "too big".into(),
                size: 0,
                usable: Err(anyhow::anyhow!("needs RAM")),
            },
        ];
        assert_eq!(pick(&candidates).map(|c| c.name.as_str()), Some("good"));
        let unmeasured = [
            candidate("three", 30.0, None, 3.0),
            candidate("five", 28.0, None, 5.0),
        ];
        assert_eq!(pick(&unmeasured).map(|c| c.name.as_str()), Some("five"));
        assert!(pick(&candidates[4..]).is_none());
    }

    #[test]
    fn short_names_drop_the_model_prefix() {
        assert_eq!(short_name("Inkling-2-Mini-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL");
        assert_eq!(
            short_name("unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"),
            "unsloth/UD-Q4_K_XL"
        );
        assert_eq!(
            short_name("ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-NVFP4.gguf"),
            "ggml-org/NVFP4"
        );
    }

    #[test]
    fn table_aligns_columns_and_marks_the_pick() {
        let rows = [
            TableRow {
                name: "unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf".into(),
                gib: 16.4,
                bits: Some(4.85),
                speed: Some(30.2),
                hits: Some(0.923),
                kl: Some(0.0453),
                note: None,
                picked: true,
            },
            TableRow {
                name: "ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-BF16.gguf".into(),
                gib: 48.6,
                bits: None,
                speed: None,
                hits: None,
                kl: None,
                note: Some("no CUDA kernel".into()),
                picked: false,
            },
        ];
        let table = render_table(&rows);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].starts_with("* "));
        assert!(lines[2].starts_with("  "));
        assert!(lines[1].contains("unsloth/UD-Q4_K_XL"));
        assert!(lines[2].contains("ggml-org/BF16"));
        assert!(!table.contains("Inkling-2-Mini-GGUF/"));
        assert!(lines[2].contains("no CUDA kernel"));
        assert!(lines[2].contains("48.6"));
        assert!(lines[1].contains("92.3%"));
        assert!(lines[1].contains("0.0453"));
        assert!(table.lines().all(|line| line.len() <= 110));
        let end = |line: &str, text: &str| line.find(text).map(|start| start + text.len());
        for (header, value) in [
            ("GiB", "16.4"),
            ("bpw", "4.85"),
            ("est tok/s", "30.2"),
            ("decode hits", "92.3%"),
            ("mean KL", "0.0453"),
        ] {
            assert_eq!(end(lines[0], header), end(lines[1], value), "{header}");
        }
        assert_eq!(end(lines[0], "GiB"), end(lines[2], "48.6"));
        assert_eq!(lines[0].find("File"), Some(3));
        assert_eq!(lines[1].find("unsloth/UD-Q4_K_XL"), Some(3));
        assert_eq!(lines[2].find("ggml-org/BF16"), Some(3));
    }

    #[test]
    fn duplicate_short_names_keep_the_repository() {
        let row = |name: &str| TableRow {
            name: name.into(),
            gib: 1.0,
            bits: Some(1.0),
            speed: Some(1.0),
            hits: Some(1.0),
            kl: None,
            note: None,
            picked: false,
        };
        let table = render_table(&[
            row("owner/first/Inkling-2-Mini-UD-Q4_K_XL.gguf"),
            row("owner/second/Inkling-2-Mini-UD-Q4_K_XL.gguf"),
        ]);
        assert!(table.contains("owner/first/Inkling-2-Mini-UD-Q4_K_XL.gguf"));
        assert!(table.contains("owner/second/Inkling-2-Mini-UD-Q4_K_XL.gguf"));
    }
}
