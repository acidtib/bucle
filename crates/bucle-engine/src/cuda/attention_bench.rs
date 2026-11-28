use std::{env, fs, io::ErrorKind, num::NonZeroU32, path::PathBuf};

use anyhow::{Context, Result, bail, ensure};
use half::f16;

use super::tests::samples;
use super::{CUevent_flags, Device, KV_PAGE, KvBuffer, KvFormat, KvPages, partial_page_len};

const BATCH: u32 = 2048;
const HEADS: u32 = 24;
const KV_HEADS: u32 = 8;
const WIDTH: u32 = 128;
const REL_WIDTH: u32 = 16;
const FULL_EXTENT: u32 = 1024;
const SLIDING_WINDOW: u32 = 1024;
const WARMUP: u32 = 3;

#[test]
#[ignore = "benchmark; one CUDA device"]
fn attention_bench() -> Result<()> {
    let iterations = match env::var("BUCLE_ATTN_ITERS") {
        Ok(value) => value
            .parse::<NonZeroU32>()
            .context("BUCLE_ATTN_ITERS must be a positive integer")?
            .get(),
        Err(env::VarError::NotPresent) => 20,
        Err(error) => return Err(error).context("reading BUCLE_ATTN_ITERS"),
    };
    let save = env::var_os("BUCLE_ATTN_SAVE").map(PathBuf::from);
    let compare = env::var_os("BUCLE_ATTN_CMP").map(PathBuf::from);
    let device = Device::new(0)?;
    for (name, end, sliding, compare_required) in [
        ("full-8192", 8192, false, true),
        ("full-32768", 32768, false, true),
        ("full-131072", 131_072, false, false),
        ("full-262144", 262_144, false, false),
        ("sliding-1024", 8192, true, true),
    ] {
        let bytes = benchmark(&device, name, end, sliding, iterations)
            .with_context(|| format!("benchmarking {name}"))?;
        let filename = format!("{name}.bin");
        if let Some(dir) = &compare {
            let path = dir.join(&filename);
            match fs::read(&path) {
                Ok(expected) => {
                    compare_bytes(&bytes, &expected)
                        .with_context(|| format!("{name} against {}", path.display()))?;
                    println!("{name}: byte-identical to {}", path.display());
                }
                Err(error) if !compare_required && error.kind() == ErrorKind::NotFound => {
                    println!("{name}: no saved baseline at {}", path.display());
                }
                Err(error) => {
                    return Err(error).with_context(|| format!("reading {}", path.display()));
                }
            }
        }
        if let Some(dir) = &save {
            fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            let path = dir.join(&filename);
            fs::write(&path, &bytes).with_context(|| format!("writing {}", path.display()))?;
            println!("{name}: saved {} bytes to {}", bytes.len(), path.display());
        }
    }
    Ok(())
}

fn benchmark(
    device: &Device,
    name: &str,
    end: u32,
    sliding: bool,
    iterations: u32,
) -> Result<Vec<u8>> {
    let position = end - BATCH;
    let (window, extent) = if sliding {
        (SLIDING_WINDOW, SLIDING_WINDOW)
    } else {
        (end, FULL_EXTENT)
    };
    // The sliding case uses a wrapped ring with a full window for every query.
    let capacity = if sliding { window + BATCH - 1 } else { end } as usize;
    let page_rows = if sliding { capacity } else { KV_PAGE };
    let pages = capacity.div_ceil(page_rows);
    let kv_width = (KV_HEADS * WIDTH) as usize;
    let mut kv = KvPages::new(device, KvFormat::F16, kv_width, capacity, page_rows, pages)?;
    let stream = &device.stream;
    for (index, page) in kv.pages.iter_mut().enumerate() {
        let (KvBuffer::F16(keys), KvBuffer::F16(values)) = (&mut page.keys, &mut page.values)
        else {
            bail!("expected FP16 K/V pages");
        };
        let seed = 5 + 2 * index as u32;
        for (seed, buffer) in [(seed, keys), (seed + 1, values)] {
            let input: Vec<_> = samples(seed, buffer.len())
                .into_iter()
                .map(|value| f16::from_f32(value).to_bits())
                .collect();
            stream.memcpy_htod(&input, buffer)?;
        }
    }

    let rows = (BATCH * HEADS) as usize;
    let q = stream.clone_htod(&samples(1, rows * WIDTH as usize))?;
    let relative = stream.clone_htod(&samples(2, rows * REL_WIDTH as usize))?;
    let sinks = stream.clone_htod(&samples(3, rows))?;
    let table = stream.clone_htod(&samples(4, (extent * REL_WIDTH) as usize))?;
    let shape = [WIDTH, HEADS, KV_HEADS, REL_WIDTH, extent, window];
    let mut partials = device.buffer(partial_page_len(shape, BATCH) * pages)?;
    let mut launch = || {
        device.attend_partials(
            [&q, &relative, &sinks, &table],
            &kv,
            shape,
            (position, BATCH, sliding),
            &mut partials,
        )
    };

    for _ in 0..WARMUP {
        launch()?;
    }
    let timing = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let start = stream.record_event(timing)?;
    for _ in 0..iterations {
        launch()?;
    }
    let stop = stream.record_event(timing)?;
    let ms = f64::from(start.elapsed_ms(&stop)?) / f64::from(iterations);

    // QK and PV each count a multiply and an add per visible key and channel.
    let visible_keys: u64 = (position..end)
        .map(|pos| u64::from((pos + 1).min(window)))
        .sum();
    let flops = u64::from(4 * HEADS * WIDTH) * visible_keys;
    let gflops = flops as f64 / (ms * 1e6);
    let bytes: Vec<u8> = stream
        .clone_dtoh(&partials)?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let hash = bytes.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    println!(
        "{name}: {BATCH} queries ending at {end} keys, window {window}, \
         {iterations} iterations, {ms:.3} ms/chunk, \
         {gflops:.1} GFLOP/s, FNV-1a={hash:016x}"
    );
    Ok(bytes)
}

fn compare_bytes(actual: &[u8], expected: &[u8]) -> Result<()> {
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            actual == expected,
            "first differing byte at index {index}: got {actual:#04x}, expected {expected:#04x}"
        );
    }
    ensure!(
        actual.len() == expected.len(),
        "first differing byte at index {}: length mismatch, got {} bytes, expected {}",
        actual.len().min(expected.len()),
        actual.len(),
        expected.len()
    );
    Ok(())
}
