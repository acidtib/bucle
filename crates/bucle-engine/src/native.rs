//! Native NVFP4/MXFP8 routed experts from the official safetensors checkpoint.
//!
//! The GGUF stores experts as Q8_0, re-quantized from an FP32 decode of the native
//! weights. The native formats are the precision the model was trained in, at about
//! half the bytes. `convert` rewrites the checkpoint's experts once into a sidecar file
//! of self-contained rows (see `Kind::Nv4` and `Kind::Mx8`); `attach` maps that file and
//! points each layer's expert tensors at it. Dense weights still come from the GGUF.
//!
//! Sidecar layout, little-endian: magic `BUCLEXP1`, u32 version, u32 layer count, then
//! one 32-byte record per layer (u32 kind, u32 experts, u32 hidden, u32 inter, u64
//! gate/up offset, u64 down offset), with tensors at 4 KiB-aligned offsets.

use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;

use crate::{
    Model, gguf,
    tensor::{Kind, Tensor, e4m3},
};

const MAGIC: &[u8; 8] = b"BUCLEXP1";
const VERSION: u32 = 1;
const ALIGN: u64 = 4096;
const RECORD: usize = 32;
const KIND_NV4: u32 = 1;
const KIND_MX8: u32 = 2;

struct SafeTensor<'a> {
    dtype: String,
    shape: Vec<usize>,
    bytes: &'a [u8],
}

/// A safetensors entry: dtype, shape, and byte range within the data section.
type Entry = (String, Vec<usize>, (usize, usize));

struct Checkpoint {
    map: Mmap,
    data_start: usize,
    header: HashMap<String, Entry>,
}

impl Checkpoint {
    fn open(path: &Path) -> Result<Self> {
        let map = gguf::map(path)?;
        let (len, rest) = map
            .split_first_chunk::<8>()
            .context("truncated safetensors header")?;
        let len = usize::try_from(u64::from_le_bytes(*len))?;
        let text = rest.get(..len).context("truncated safetensors header")?;
        let json: serde_json::Value = serde_json::from_slice(text)?;
        let mut header = HashMap::new();
        for (name, entry) in json.as_object().context("safetensors header")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = entry
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .context("dtype")?
                .to_owned();
            let shape = entry
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .context("shape")?
                .iter()
                .map(|dim| dim.as_u64().map(|dim| dim as usize).context("shape"))
                .collect::<Result<Vec<_>>>()?;
            let offsets = entry
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .context("offsets")?;
            let start = offsets.first().and_then(|x| x.as_u64()).context("offset")?;
            let end = offsets.get(1).and_then(|x| x.as_u64()).context("offset")?;
            header.insert(name.clone(), (dtype, shape, (start as usize, end as usize)));
        }
        Ok(Self {
            data_start: 8 + len,
            map,
            header,
        })
    }

    fn tensor(&self, name: &str) -> Result<SafeTensor<'_>> {
        let (dtype, shape, (start, end)) = self
            .header
            .get(name)
            .with_context(|| format!("checkpoint has no tensor {name}"))?;
        let bytes = self
            .map
            .get(self.data_start + start..self.data_start + end)
            .with_context(|| format!("{name} extends beyond the file"))?;
        Ok(SafeTensor {
            dtype: dtype.clone(),
            shape: shape.clone(),
            bytes,
        })
    }
}

fn expect(tensor: &SafeTensor, name: &str, dtype: &str, shape: &[usize]) -> Result<()> {
    ensure!(
        tensor.dtype == dtype && tensor.shape == shape,
        "{name}: expected {dtype} {shape:?}, found {} {:?}",
        tensor.dtype,
        tensor.shape
    );
    Ok(())
}

fn f32s(tensor: &SafeTensor) -> Vec<f32> {
    tensor
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| f32::from_le_bytes(word))
        .collect()
}

/// Native row of output row `row`. Native `w13` interleaves gate and up rows (even rows
/// gate, odd rows up), while Bucle and the GGUF store all gate rows, then all up rows.
fn native_row(row: usize, inter: usize, fused: bool) -> usize {
    match (fused, row < inter) {
        (false, _) => row,
        (true, true) => 2 * row,
        (true, false) => 2 * (row - inter) + 1,
    }
}

fn row_at<'a>(
    bytes: &'a [u8],
    width: usize,
    source: usize,
    divisor: usize,
    prefix: &str,
) -> Result<&'a [u8]> {
    let len = width / divisor;
    let start = source
        .checked_mul(width)
        .with_context(|| format!("{prefix}: expert row {source} is too large"))?
        / divisor;
    bytes
        .get(start..)
        .and_then(|bytes| bytes.get(..len))
        .with_context(|| format!("{prefix}: expert row {source} is out of range"))
}

/// Convert one expert matrix into sidecar rows. `rows` and `width` are per expert.
fn convert_matrix(
    checkpoint: &Checkpoint,
    prefix: &str,
    kind: u32,
    experts: usize,
    rows: usize,
    width: usize,
    inter: usize,
) -> Result<Vec<u8>> {
    let fused = prefix.ends_with("w13_weight");
    let weight = checkpoint.tensor(prefix)?;
    let scale = checkpoint.tensor(&format!("{prefix}_scale"))?;
    let tensor_kind = if kind == KIND_NV4 {
        Kind::Nv4
    } else {
        Kind::Mx8
    };
    let out_row = Tensor::new(tensor_kind, &[width], 0)?.range().len();
    let expert_bytes = rows
        .checked_mul(out_row)
        .with_context(|| format!("{prefix}: expert matrix is too large"))?;
    ensure!(expert_bytes > 0, "{prefix}: empty expert matrix");
    let out_len = experts
        .checked_mul(expert_bytes)
        .with_context(|| format!("{prefix}: expert matrix is too large"))?;
    let mut out = vec![0u8; out_len];
    if kind == KIND_NV4 {
        expect(&weight, prefix, "U8", &[experts, rows, width / 2])?;
        expect(&scale, prefix, "F8_E4M3", &[experts, rows, width / 16])?;
        let amax = f32s(&checkpoint.tensor(&format!("{prefix}_amax"))?);
        let denominator = f32s(&checkpoint.tensor(&format!("{prefix}_outer_scale_denominator"))?);
        let denominator = *denominator
            .first()
            .context("missing outer scale denominator")?;
        ensure!(
            amax.len() == experts,
            "{prefix}_amax has {} entries",
            amax.len()
        );
        ensure!(
            denominator.is_finite() && denominator > 0.0,
            "{prefix}: outer scale denominator must be finite and positive"
        );
        ensure!(
            amax.iter().all(|a| a.is_finite() && *a >= 0.0),
            "{prefix}: amax must be finite and nonnegative"
        );
        ensure!(
            scale.bytes.iter().all(|&byte| !e4m3(byte).is_nan()),
            "{prefix}: E4M3 block scale is NaN"
        );
        out.par_chunks_exact_mut(expert_bytes)
            .enumerate()
            .try_for_each(|(expert, dest)| -> Result<()> {
                let factor = *amax
                    .get(expert)
                    .with_context(|| format!("{prefix}: amax has no entry for expert {expert}"))?
                    / denominator;
                for (row, dest) in dest.chunks_exact_mut(out_row).enumerate() {
                    let source = expert
                        .checked_mul(rows)
                        .and_then(|source| source.checked_add(native_row(row, inter, fused)))
                        .with_context(|| format!("{prefix}: expert {expert} row {row}"))?;
                    let values = row_at(weight.bytes, width, source, 2, prefix)?;
                    let scales = row_at(scale.bytes, width, source, 16, prefix)?;
                    let (head, blocks) = dest
                        .split_at_mut_checked(4)
                        .with_context(|| format!("{prefix}: expert {expert} row {row}"))?;
                    head.copy_from_slice(&factor.to_le_bytes());
                    for ((block, &scale), packed) in blocks
                        .as_chunks_mut::<9>()
                        .0
                        .iter_mut()
                        .zip(scales)
                        .zip(values.as_chunks::<8>().0)
                    {
                        block[0] = scale;
                        block[1..].copy_from_slice(packed);
                    }
                }
                Ok(())
            })?;
    } else {
        expect(&weight, prefix, "F8_E4M3", &[experts, rows, width])?;
        expect(&scale, prefix, "U8", &[experts, rows, width / 32])?;
        ensure!(
            scale.bytes.iter().all(|&byte| byte != 255),
            "{prefix}: E8M0 scale byte 255 is NaN"
        );
        ensure!(
            weight.bytes.iter().all(|&byte| !e4m3(byte).is_nan()),
            "{prefix}: E4M3 weight is NaN"
        );
        out.par_chunks_exact_mut(expert_bytes)
            .enumerate()
            .try_for_each(|(expert, dest)| -> Result<()> {
                for (row, dest) in dest.chunks_exact_mut(out_row).enumerate() {
                    let source = expert
                        .checked_mul(rows)
                        .and_then(|source| source.checked_add(native_row(row, inter, fused)))
                        .with_context(|| format!("{prefix}: expert {expert} row {row}"))?;
                    let values = row_at(weight.bytes, width, source, 1, prefix)?;
                    let scales = row_at(scale.bytes, width, source, 32, prefix)?;
                    for ((block, &scale), chunk) in dest
                        .as_chunks_mut::<33>()
                        .0
                        .iter_mut()
                        .zip(scales)
                        .zip(values.as_chunks::<32>().0)
                    {
                        block[0] = scale;
                        block[1..].copy_from_slice(chunk);
                    }
                }
                Ok(())
            })?;
    }
    Ok(out)
}

/// Convert the routed experts of `model` from the native checkpoint directory into a
/// sidecar file at `out`. Shapes are checked against the GGUF model.
pub fn convert(model: &Model, checkpoint_dir: &Path, out: &Path) -> Result<()> {
    let checkpoint = Checkpoint::open(&checkpoint_dir.join("model-00001-of-00001.safetensors"))?;
    let hidden = model.config.width;
    let mut file = BufWriter::new(
        File::create(out).with_context(|| format!("could not create {}", out.display()))?,
    );
    let layers = model.layers.len();
    let header_len = 16 + layers * RECORD;
    file.write_all(&vec![0; header_len])?;
    let mut records = Vec::with_capacity(layers);
    for (index, layer) in model.layers.iter().enumerate() {
        let experts = layer.router.rows();
        let inter = layer.expert_width;
        let prefix = format!("model.llm.layers.{index}.mlp.experts");
        let kind = match checkpoint
            .tensor(&format!("{prefix}.w13_weight"))?
            .dtype
            .as_str()
        {
            "U8" => KIND_NV4,
            "F8_E4M3" => KIND_MX8,
            other => bail!("{prefix}.w13_weight: unsupported dtype {other}"),
        };
        let mut offsets = [0u64; 2];
        for (slot, (name, rows, width)) in [
            ("w13_weight", 2 * inter, hidden),
            ("w2_weight", hidden, inter),
        ]
        .into_iter()
        .enumerate()
        {
            let bytes = convert_matrix(
                &checkpoint,
                &format!("{prefix}.{name}"),
                kind,
                experts,
                rows,
                width,
                inter,
            )?;
            let position = file.stream_position()?.next_multiple_of(ALIGN);
            file.seek(SeekFrom::Start(position))?;
            file.write_all(&bytes)?;
            *offsets
                .get_mut(slot)
                .with_context(|| format!("{prefix}: expert matrix slot {slot}"))? = position;
        }
        eprintln!(
            "converted layer {index} ({})",
            if kind == KIND_NV4 { "NVFP4" } else { "MXFP8" }
        );
        records.push((kind, experts, inter, offsets));
    }
    file.seek(SeekFrom::Start(0))?;
    file.write_all(MAGIC)?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&u32::try_from(layers)?.to_le_bytes())?;
    for (kind, experts, inter, [gate_up, down]) in records {
        file.write_all(&kind.to_le_bytes())?;
        file.write_all(&u32::try_from(experts)?.to_le_bytes())?;
        file.write_all(&u32::try_from(hidden)?.to_le_bytes())?;
        file.write_all(&u32::try_from(inter)?.to_le_bytes())?;
        file.write_all(&gate_up.to_le_bytes())?;
        file.write_all(&down.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        *bytes
            .get(at..at + 4)
            .context("truncated sidecar")?
            .first_chunk()
            .context("sidecar")?,
    ))
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        *bytes
            .get(at..at + 8)
            .context("truncated sidecar")?
            .first_chunk()
            .context("sidecar")?,
    ))
}

/// Map a sidecar written by `convert` and point every layer's expert tensors at it.
pub fn attach(model: &mut Model, path: &Path) -> Result<()> {
    let map = gguf::map(path)?;
    ensure!(
        map.get(..8) == Some(&MAGIC[..]),
        "{} is not a Bucle expert file",
        path.display()
    );
    ensure!(
        u32_at(&map, 8)? == VERSION,
        "unsupported expert file version"
    );
    let layers = usize::try_from(u32_at(&map, 12)?)?;
    ensure!(
        layers == model.layers.len(),
        "expert file has {layers} layers, model has {}",
        model.layers.len()
    );
    let hidden = model.config.width;
    for (index, layer) in model.layers.iter_mut().enumerate() {
        let record = 16 + index * RECORD;
        let kind = match u32_at(&map, record)? {
            KIND_NV4 => Kind::Nv4,
            KIND_MX8 => Kind::Mx8,
            other => bail!("layer {index}: unknown expert kind {other}"),
        };
        let experts = usize::try_from(u32_at(&map, record + 4)?)?;
        ensure!(
            experts == layer.router.rows()
                && usize::try_from(u32_at(&map, record + 8)?)? == hidden
                && usize::try_from(u32_at(&map, record + 12)?)? == layer.expert_width,
            "layer {index}: expert file shapes do not match the model"
        );
        let inter = layer.expert_width;
        let mut gate_up = Tensor::new(kind, &[hidden, 2 * inter, experts], 0)?;
        gate_up.locate(usize::try_from(u64_at(&map, record + 16)?)?, map.len())?;
        let mut down = Tensor::new(kind, &[inter, hidden, experts], 0)?;
        down.locate(usize::try_from(u64_at(&map, record + 24)?)?, map.len())?;
        layer.gate_up = gate_up;
        layer.down = down;
    }
    model.experts = Some(map);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_weight_row_is_an_error() {
        let dir = std::env::temp_dir().join(format!("bucle-native-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model-00001-of-00001.safetensors");
        let header = serde_json::json!({
            "w2_weight": {"dtype": "U8", "shape": [1, 1, 8], "data_offsets": [0, 4]},
            "w2_weight_scale": {"dtype": "F8_E4M3", "shape": [1, 1, 1], "data_offsets": [4, 5]},
            "w2_weight_amax": {"dtype": "F32", "shape": [1], "data_offsets": [5, 9]},
            "w2_weight_outer_scale_denominator": {"dtype": "F32", "shape": [1], "data_offsets": [9, 13]},
        });
        let json = serde_json::to_vec(&header).unwrap();
        let mut bytes = u64::try_from(json.len()).unwrap().to_le_bytes().to_vec();
        bytes.extend(&json);
        bytes.extend([0u8; 4]);
        bytes.push(0);
        bytes.extend(1f32.to_le_bytes());
        bytes.extend(1f32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let checkpoint = Checkpoint::open(&path).unwrap();
        let error = convert_matrix(&checkpoint, "w2_weight", KIND_NV4, 1, 1, 16, 1).unwrap_err();
        assert!(error.to_string().contains("w2_weight"));
        assert!(error.to_string().contains("out of range"));
        drop(checkpoint);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
