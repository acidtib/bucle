use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use bucle_engine::vision::{self, Projector};
use serde_json::json;

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let cuda = args.first().is_some_and(|arg| arg == "--cuda");
    if cuda {
        args.remove(0);
    }
    ensure!(
        args.len() == 3,
        "usage: vision_dump [--cuda] MMPROJ IMAGE OUT_PREFIX"
    );
    let mmproj = Path::new(&args[0]);
    let image_path = Path::new(&args[1]);
    let prefix = PathBuf::from(&args[2]);
    let total_start = Instant::now();

    if let Some(parent) = prefix.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }

    let bytes = fs::read(image_path)
        .with_context(|| format!("read vision image {}", image_path.display()))?;
    let decode_start = Instant::now();
    let image = vision::decode(&bytes)?;
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    let preprocess_start = Instant::now();
    let pixels = vision::preprocess(&image)?;
    let preprocess_seconds = preprocess_start.elapsed().as_secs_f64();
    let n_tokens = vision::tokens(image.width, image.height)?;
    let (grid_nx, grid_ny) = token_grid(pixels.width(), pixels.height(), n_tokens)?;

    let model = Projector::load(mmproj)?;
    let n_embd = model.output_width();
    let (embeddings, encode_seconds, vram) = if cuda {
        encode_cuda(&model, &pixels)?
    } else {
        let encode_start = Instant::now();
        let embeddings = model.encode(&pixels);
        (embeddings, encode_start.elapsed().as_secs_f64(), None)
    };
    ensure!(
        embeddings.len() == n_tokens * n_embd,
        "expected {} embedding values for {n_tokens} tokens of width {n_embd}, got {}",
        n_tokens * n_embd,
        embeddings.len()
    );
    ensure!(
        embeddings.iter().all(|value| value.is_finite()),
        "vision encoder produced a non-finite embedding"
    );

    let embd_path = appended(&prefix, ".embd.f32");
    let pixels_path = appended(&prefix, ".pixels.f32");
    let json_path = appended(&prefix, ".json");
    write_floats(&embd_path, &embeddings)?;
    write_floats(&pixels_path, pixels.data())?;

    let document = json!({
        "image": image_path.display().to_string(),
        "backend": if cuda { "cuda" } else { "cpu" },
        "vram_bytes": vram.map(|(resident, _)| resident),
        "peak_vram_bytes": vram.map(|(_, peak)| peak),
        "mmproj": mmproj.display().to_string(),
        "width": image.width,
        "height": image.height,
        "preprocessed_nx": pixels.width(),
        "preprocessed_ny": pixels.height(),
        "n_tokens": n_tokens,
        "n_embd": n_embd,
        "token_grid_nx": grid_nx,
        "token_grid_ny": grid_ny,
        "embd_file": embd_path.display().to_string(),
        "embd_layout": "row-major [n_tokens, n_embd] float32 little-endian",
        "pixels_file": pixels_path.display().to_string(),
        "pixels_layout": "row-major [ny, nx, 3] RGB float32 little-endian, (byte/255 - mean) / std, right and bottom padding filled with -1 before normalization",
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "timing_seconds": {
            "decode": decode_seconds,
            "preprocess": preprocess_seconds,
            "encode": encode_seconds,
            "total": total_start.elapsed().as_secs_f64(),
        },
    });
    let encoded = serde_json::to_vec_pretty(&document).context("serialize vision dump metadata")?;
    fs::write(&json_path, encoded)
        .with_context(|| format!("write vision dump metadata {}", json_path.display()))?;

    eprintln!(
        "image {} decoded {}x{} preprocessed {}x{} tokens {} grid {}x{} embd {} decode {:.3}s preprocess {:.3}s encode {:.3}s",
        image_path.display(),
        image.width,
        image.height,
        pixels.width(),
        pixels.height(),
        n_tokens,
        grid_nx,
        grid_ny,
        n_embd,
        decode_seconds,
        preprocess_seconds,
        encode_seconds
    );
    Ok(())
}

type Encoded = (Vec<f32>, f64, Option<(usize, usize)>);

#[cfg(feature = "cuda")]
fn encode_cuda(model: &Projector, pixels: &vision::Pixels) -> Result<Encoded> {
    let encoder = bucle_engine::cuda::vision::VisionEncoder::new(model, 0)?;
    encoder.encode(pixels)?;
    let start = Instant::now();
    let embeddings = encoder.encode(pixels)?;
    let seconds = start.elapsed().as_secs_f64();
    let vram = (encoder.vram_bytes(), encoder.peak_vram_bytes(pixels)?);
    Ok((embeddings, seconds, Some(vram)))
}

#[cfg(not(feature = "cuda"))]
fn encode_cuda(_: &Projector, _: &vision::Pixels) -> Result<Encoded> {
    bail!("vision_dump --cuda needs a build with --features cuda")
}

fn appended(prefix: &Path, suffix: &str) -> PathBuf {
    let mut path = prefix.as_os_str().to_owned();
    path.push(suffix);
    PathBuf::from(path)
}

fn token_grid(width: usize, height: usize, tokens: usize) -> Result<(usize, usize)> {
    for edge in (1..=width.min(height)).rev() {
        if !width.is_multiple_of(edge) || !height.is_multiple_of(edge) {
            continue;
        }
        let (nx, ny) = (width / edge, height / edge);
        if nx.checked_mul(ny) == Some(tokens) {
            return Ok((nx, ny));
        }
    }
    bail!("no token grid for a {width}x{height} preprocessing result with {tokens} tokens")
}

fn write_floats(path: &Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).with_context(|| format!("write float dump {}", path.display()))
}
