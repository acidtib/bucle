use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, bail, ensure};
use bucle_engine::{
    cuda::{CudaState, INITIAL_KV_TOKENS, LARGE_CHUNK_GROWTH},
    layout::ExpertLayout,
};
use clap::Args;
use cudarc::driver::CudaContext;

use crate::{
    hub,
    startup::{MIB, available_bytes, check_primary_vram, first_page_bytes, fixed_bytes},
};

const GIB: f64 = (1u64 << 30) as f64;
const SPEED_MARGIN: f64 = 0.8;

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

struct Pool {
    gpu_bytes: Vec<u64>,
    host_available: u64,
    headroom: u64,
}

impl Pool {
    fn detect(layout: &ExpertLayout, ram_gib: Option<f64>, gpu_mib: &[u64]) -> Result<Self> {
        let (_, available, headroom) = CudaState::host_memory()?;
        let host_available = match ram_gib {
            Some(gib) => {
                ensure!(gib > 0.0 && gib.is_finite(), "--ram-gib must be positive");
                (gib * GIB) as u64
            }
            None => available,
        };
        if !gpu_mib.is_empty() {
            return Ok(Self {
                gpu_bytes: gpu_mib.iter().map(|mib| mib * MIB as u64).collect(),
                host_available,
                headroom,
            });
        }
        let ring_bytes = usize::try_from(layout.sliding_row_bytes)
            .context("sliding-window ring too large")?
            .checked_mul(LARGE_CHUNK_GROWTH)
            .context("sliding-window ring too large")?;
        let fixed = fixed_bytes(layout.dense_bytes(), false, ring_bytes, 0)?;
        let bytes_per_token = usize::try_from(layout.kv_bytes_per_token)
            .context("K/V row too large for this platform")?;
        let probes = crate::gpus::probe_all()?;
        let gpu_bytes = probes
            .iter()
            .map(|probe| -> Result<u64> {
                let device = CudaContext::new(probe.ordinal)
                    .with_context(|| format!("open CUDA device {} for plan", probe.ordinal))?;
                let (free, total) = device
                    .mem_get_info()
                    .with_context(|| format!("read VRAM on CUDA device {}", probe.ordinal))?;
                let available = available_bytes(probe.ordinal, free, total, fixed, probe.display);
                let first_page = if probe.ordinal == 0 {
                    let page =
                        first_page_bytes(None, INITIAL_KV_TOKENS, available, bytes_per_token)?;
                    check_primary_vram(&probe.name, probe.total_bytes, fixed, probe.display, page)?;
                    page
                } else {
                    0
                };
                u64::try_from(available.saturating_sub(first_page))
                    .context("GPU budget too large for this platform")
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            gpu_bytes,
            host_available,
            headroom,
        })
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

fn estimate(layout: &ExpertLayout, pool: &Pool, routes: &Routes) -> Result<Estimate> {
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
    let mut slots = vec![0usize; pool.gpu_bytes.len()];
    let mut gpu_expert_bytes = 0;
    let mut classes = Vec::new();
    for ((_, _, stride), layers) in groups {
        ensure!(stride > 0, "empty experts");
        let demand = stride * routes.experts as u64 * layers.len() as u64;
        let mut remaining = demand / stride;
        let mut class_slots = 0;
        for (device, &budget) in slots.iter_mut().zip(&pool.gpu_bytes) {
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

fn decode_ms(estimate: &Estimate) -> f64 {
    let cards = estimate.slots.iter().filter(|&&slots| slots > 0).count();
    let speed = if cards > 1 { MORE_CARDS } else { ONE_CARD };
    let missed_mib: f64 = estimate
        .classes
        .iter()
        .map(|class| (class.routes - class.hits) * class.expert_bytes as f64 / MIB as f64)
        .sum();
    speed.base_ms + speed.ms_per_missed_mib * missed_mib
}

struct Row {
    name: String,
    size: u64,
    layout: Result<ExpertLayout>,
}

fn rows(sources: &[String]) -> Result<Vec<Row>> {
    let parse = |bytes: &[u8], size: u64| ExpertLayout::read(bytes, size);
    let mut rows = Vec::new();
    for source in sources {
        let path = Path::new(source);
        if !path.exists() {
            rows.extend(
                hub::read_repo_headers(source, parse)?
                    .into_iter()
                    .map(|file| Row {
                        name: if sources.len() > 1 {
                            format!("{source}/{}", file.name)
                        } else {
                            file.name
                        },
                        size: file.size,
                        layout: file.parsed,
                    }),
            );
            continue;
        }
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
        for path in paths {
            rows.push(Row {
                name: path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                size: std::fs::metadata(&path)?.len(),
                layout: hub::read_file_header(&path, parse),
            });
        }
    }
    Ok(rows)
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
    let reference = rows
        .iter()
        .find_map(|row| row.layout.as_ref().ok())
        .context("no file has a readable Inkling 2 Mini GGUF header")?;
    let pool = Pool::detect(reference, ram_gib, gpu_mib)?;
    let mut candidates = Vec::new();
    let mut estimates = Vec::new();
    for row in rows {
        let usable = (|| -> Result<_> {
            let layout = row.layout?;
            ensure!(layout.cuda(), "no CUDA kernel for its expert formats");
            let estimate = estimate(&layout, &pool, &routes)?;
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
            let speed = 1000.0 / decode_ms(&estimate);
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
        let remembered = if replan { None } else { hub::planned(repo) };
        let planned = match remembered {
            Some(name) => Some(name),
            None => match choose(&[repo.to_string()]) {
                Ok(name) => {
                    eprintln!("bucle plan picked {name} for this machine");
                    hub::remember_plan(repo, &name)?;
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

pub fn plan(args: &PlanArgs) -> Result<()> {
    let sources = plan_sources(&args.sources);
    let (pool, candidates, estimates) = candidates(&sources, args.ram_gib, &args.gpu_mib)?;
    let gpus: Vec<String> = pool
        .gpu_bytes
        .iter()
        .enumerate()
        .map(|(ordinal, bytes)| format!("GPU {ordinal} {:.1} GiB", *bytes as f64 / GIB))
        .collect();
    println!(
        "Expert cache: {}; host RAM available {:.1} GiB",
        gpus.join(", "),
        pool.host_available as f64 / GIB
    );
    println!(
        "| File | GiB | Bits/weight | Slots | Decode hits | Decode tok/s (est.) | Mean KL vs Q8_0 (prose, code, agent) | Note |"
    );
    println!("|---|---:|---:|---|---:|---:|---|---|");
    let mut estimates = estimates.iter();
    for candidate in &candidates {
        let size = candidate.size as f64 / GIB;
        match &candidate.usable {
            Ok(Usable {
                speed,
                quality: kl,
                bits,
            }) => {
                let estimate = estimates.next().context("estimate per usable file")?;
                let kl = kl
                    .as_ref()
                    .map_or("not measured".to_string(), |(name, kl)| {
                        let [prose, code, agent] = kl;
                        format!("{:.4} ({prose}, {code}, {agent}; {name})", mean(kl))
                    });
                println!(
                    "| {} | {size:.1} | {bits:.2} | {:?} | {:.1}% | {speed:.1} | {kl} | |",
                    candidate.name,
                    estimate.slots,
                    100.0 * estimate.decode_hits
                );
            }
            Err(error) => println!("| {} | {size:.1} | | | | | | {error:#} |", candidate.name),
        }
    }
    match pick(&candidates) {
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

    fn pool(gpu_mib: &[u64]) -> Pool {
        Pool {
            gpu_bytes: gpu_mib.iter().map(|mib| mib * MIB as u64).collect(),
            host_available: 64 << 30,
            headroom: 2 << 30,
        }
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
        let none = estimate(&layout, &pool(&[0]), &routes)?;
        let one = estimate(&layout, &pool(&[4000]), &routes)?;
        let two = estimate(&layout, &pool(&[4000, 7000]), &routes)?;
        let all = estimate(&layout, &pool(&[100_000]), &routes)?;
        assert_eq!(none.decode_hits, 0.0);
        assert!(0.0 < one.decode_hits && one.decode_hits < two.decode_hits);
        assert_eq!(all.decode_hits, 1.0);
        assert_eq!(all.slots, vec![24 * 128]);
        assert!(decode_ms(&none) > decode_ms(&one) && decode_ms(&one) > decode_ms(&all));
        Ok(())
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
}
