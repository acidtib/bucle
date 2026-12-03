use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::f16;

use crate::{
    model::Layer,
    tensor::{Kind, Tensor},
};

use super::{AttentionFormat, Vector, device::Device};

pub(super) struct Matrix {
    pub(super) data: CudaSlice<u8>,
    pub(super) kind: u32,
    pub(super) width: u32,
    pub(super) rows: u32,
}

/// Device layout code for Q8_0 repacked by [`repack_q8`].
pub(super) const KIND_Q8_REPACKED: u32 = 4;
/// Device layout code for native NVFP4 repacked by [`repack_nv4`].
pub(super) const KIND_NV4_REPACKED: u32 = 5;
/// Device layout code for native MXFP8 repacked by [`repack_mx8`].
pub(super) const KIND_MX8_REPACKED: u32 = 6;
/// Device layout code for an F32 matrix stored column-major (`Device::stacked`).
pub(super) const KIND_F32_COLUMNS: u32 = 7;
/// IQ4_NL codes row-major, eight consecutive values per u32 (low nibble first),
/// then FP16 scales row-major (one per 32 values). There is no per-row factor.
pub(super) const KIND_NL4_REPACKED: u32 = 8;
/// Q5_0 in three row-major planes: consecutive low nibbles (low nibble first),
/// then fifth-bit masks (one LE u32 per 32 values, first value in bit 0),
/// then one FP16 scale per 32 values. Codes decode as (code - 16) * scale.
pub(super) const KIND_Q5_REPACKED: u32 = 9;
/// Q4_K: row-major planes, with 128 code bytes then 16 scale bytes per 256
/// values. Each code word holds eight low nibbles (columns 0..4 in the low
/// nibbles of its four bytes, columns 4..8 in the high nibbles). The scale
/// record is four LE u32s: the two GGUF FP16 factors, the low scale nibbles,
/// the low minimum nibbles, and the high two bits of each (scales before minima).
pub(super) const KIND_Q4_K: u32 = 10;
/// Q5_K: Q4_K with an extra plane between the nibbles and scale records.
/// Each 32-value group has a LE u32 of high bits: byte `i` holds the high
/// bit of columns `i, i+4, ...` in increasing bit order.
pub(super) const KIND_Q5_K: u32 = 11;
/// Q6_K: same nibble plane, with a LE u32 of high bits per 16 values
/// (two bits per code, interleaved as in Q5_K). Then come the signed scale
/// bytes (one per 16 values) and the original FP16 factors (one per 256).
/// The unsigned six-bit code is biased by 32.
pub(super) const KIND_Q6_K: u32 = 12;
/// IQ2_XXS: FP32 row factors; 64 payload bytes per block; FP16 block scales.
/// Payload: 32 one-byte grid indices, then eight LE u32 control words (each
/// has four 7-bit sign codes followed by a 4-bit scale code, low bits first).
/// The payload and scale planes both store 256-value blocks in row-major order.
pub(super) const KIND_IQ2_XXS: u32 = 13;
/// IQ2_XS: FP32 row factors; 72 packed bytes per block (grid/sign codes and
/// scale nibbles in GGUF order); then one FP16 scale per 256-value block.
pub(super) const KIND_IQ2_XS: u32 = 14;
/// IQ2_S: FP32 row factors; 80 payload bytes per block; FP16 block scales.
/// Payload: 32 pairs `[low grid index, signs]`, then eight pairs `[high grid
/// bits, scale codes]`. Each high byte holds four 2-bit grid fields; each
/// scale byte holds two nibbles, low bits first. Both planes are row-major.
pub(super) const KIND_IQ2_S: u32 = 15;
/// IQ3_XXS: FP32 row factors; 96 packed bytes per block (32 pairs of four-value
/// grid indices, then eight sign/scale words); then one FP16 scale per block.
pub(super) const KIND_IQ3_XXS: u32 = 16;
/// Widest F32 matrix that `Device::stacked` stores column-major.
const NARROW_WIDTH: usize = 128;
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;
const Q5_BLOCK_BYTES: usize = 22;

/// Rearrange the GGUF bits for word loads without expanding the matrix.
fn repack_k(raw: &[u8], kind: u32) -> Result<Vec<u8>> {
    let (high_bytes, scale_bytes) = match kind {
        KIND_Q4_K => (0, 16),
        KIND_Q5_K => (32, 16),
        KIND_Q6_K => (64, 18),
        _ => anyhow::bail!("invalid K-quant repack kind"),
    };
    let block_bytes = 128 + high_bytes + scale_bytes;
    ensure!(
        raw.len().is_multiple_of(block_bytes),
        "truncated K-quant block"
    );
    let blocks = raw.len() / block_bytes;
    let mut packed = vec![0; raw.len()];
    let (low_plane, tail) = packed.split_at_mut(128 * blocks);
    let (high_plane, metadata) = tail.split_at_mut(high_bytes * blocks);
    let (scales, bases) = if kind == KIND_Q6_K {
        metadata.split_at_mut(16 * blocks)
    } else {
        metadata.split_at_mut(metadata.len())
    };

    for (index, ((block, low_out), scale_out)) in raw
        .chunks_exact(block_bytes)
        .zip(low_plane.as_chunks_mut::<128>().0)
        .zip(scales.as_chunks_mut::<16>().0)
        .enumerate()
    {
        let (low, high) = if kind == KIND_Q6_K {
            let (low, extra) = block.split_first_chunk::<128>().context("Q6_K low bits")?;
            let (high, metadata) = extra.split_first_chunk::<64>().context("Q6_K high bits")?;
            let (scale, base) = metadata.split_first_chunk::<16>().context("Q6_K scales")?;
            scale_out.copy_from_slice(scale);
            bases
                .get_mut(index * 2..index * 2 + 2)
                .context("Q6_K factor")?
                .copy_from_slice(base);
            (low, high.as_slice())
        } else {
            let (metadata, codes) = block.split_first_chunk::<16>().context("K-quant scales")?;
            let (high, low) = codes
                .split_last_chunk::<128>()
                .context("K-quant low bits")?;
            repack_k_affine_scales(metadata, scale_out);
            (low, high)
        };

        let group_width = if kind == KIND_Q6_K { 16 } else { 32 };
        let high_bits = if kind == KIND_Q6_K { 2 } else { 1 };
        let high_out = high_plane
            .get_mut(index * high_bytes..(index + 1) * high_bytes)
            .context("K-quant high plane")?;
        for (word, out) in low_out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let first = word * 8;
            for (byte, out) in out.iter_mut().enumerate() {
                let column = first + byte;
                let (offset, shift) = if kind == KIND_Q6_K {
                    (column / 128 * 64 + column % 64, column % 128 / 64 * 4)
                } else {
                    (column / 64 * 32 + column % 32, column % 64 / 32 * 4)
                };
                let lo = *low.get(offset).context("K-quant nibble")? >> shift;
                let hi = *low.get(offset + 4).context("K-quant nibble")? >> shift;
                *out = (lo & 15) | (hi << 4);
            }
        }
        for (group, word) in high_out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut packed_high = 0u32;
            for column in 0..group_width {
                let (offset, shift) = if kind == KIND_Q6_K {
                    (group / 8 * 32 + group % 2 * 16 + column, group % 8 / 2 * 2)
                } else {
                    (column, group)
                };
                let bits = (*high.get(offset).context("K-quant high code")? >> shift)
                    & ((1 << high_bits) - 1);
                packed_high |= u32::from(bits) << (column % 4 * 8 + column / 4 * high_bits);
            }
            *word = packed_high.to_le_bytes();
        }
    }
    Ok(packed)
}

fn repack_k_affine_scales(input: &[u8; 16], out: &mut [u8; 16]) {
    let [d0, d1, m0, m1, a, b, c, d, e, f, g, h, i, j, k, l] = *input;
    let mut scale_low = 0u32;
    let mut min_low = 0u32;
    let mut high = 0u32;
    let first = [a, b, c, d].into_iter().zip([e, f, g, h]);
    let last = [a, b, c, d]
        .into_iter()
        .zip([e, f, g, h])
        .zip([i, j, k, l])
        .map(|((scale, minimum), low)| {
            (
                (low & 15) | ((scale >> 6) << 4),
                (low >> 4) | ((minimum >> 6) << 4),
            )
        });
    for (group, (scale, minimum)) in first.chain(last).enumerate() {
        scale_low |= u32::from(scale & 15) << (4 * group);
        min_low |= u32::from(minimum & 15) << (4 * group);
        high |=
            (u32::from((scale >> 4) & 3) | (u32::from((minimum >> 4) & 3) << 16)) << (2 * group);
    }
    out.copy_from_slice(
        [
            [d0, d1, m0, m1],
            scale_low.to_le_bytes(),
            min_low.to_le_bytes(),
            high.to_le_bytes(),
        ]
        .as_flattened(),
    );
}

/// Whether a Q8_0 matrix of this width can use the repacked projection kernels,
/// where each warp step covers 128 values.
pub(super) fn repackable(width: usize) -> bool {
    width.is_multiple_of(128)
}

fn nv4_factor_start(rows: usize, width: usize) -> usize {
    (rows * (width / 2 + width / 16)).next_multiple_of(4)
}

/// Rewrite sidecar NVFP4 rows (FP32 factor, then 9-byte blocks of one E4M3 scale and
/// eight packed bytes) as all packed values row-major, then all scale bytes, then one
/// FP32 factor per row, for the `nv4r` kernels. The output has the same size.
fn repack_nv4(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / 16;
    let row_bytes = 4 + blocks * 9;
    ensure!(
        width.is_multiple_of(16)
            && raw.len() == rows * row_bytes
            && out.len() == raw.len().next_multiple_of(4),
        "NVFP4 repack shape mismatch"
    );
    let values_len = rows * width / 2;
    let (values, rest) = out.split_at_mut(values_len);
    let (scales, factors) = rest.split_at_mut(nv4_factor_start(rows, width) - values_len);
    for (((row, values), scales), factor) in raw
        .chunks_exact(row_bytes)
        .zip(values.chunks_exact_mut(width / 2))
        .zip(scales.chunks_exact_mut(blocks))
        .zip(factors.as_chunks_mut::<4>().0)
    {
        let (head, row) = row.split_at(4);
        factor.copy_from_slice(head);
        for ((block, value), scale) in row
            .as_chunks::<9>()
            .0
            .iter()
            .zip(values.as_chunks_mut::<8>().0)
            .zip(scales.iter_mut())
        {
            let [first, rest @ ..] = block;
            *scale = *first;
            value.copy_from_slice(rest);
        }
    }
    Ok(())
}

/// Rewrite sidecar MXFP8 rows (33-byte blocks of one E8M0 scale and 32 values) as all
/// values row-major, then all scale bytes, for the `mx8r` kernels.
fn repack_mx8(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / 32;
    ensure!(
        width.is_multiple_of(32) && raw.len() == rows * blocks * 33 && out.len() == raw.len(),
        "MXFP8 repack shape mismatch"
    );
    let (values, scales) = out.split_at_mut(rows * width);
    for ((block, value), scale) in raw
        .as_chunks::<33>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<32>().0)
        .zip(scales.iter_mut())
    {
        let [first, rest @ ..] = block;
        *scale = *first;
        value.copy_from_slice(rest);
    }
    Ok(())
}

/// Bytes of an expert matrix once repacked, including any added FP32 row factors.
pub(super) fn repacked_len(kind: Kind, raw_len: usize, rows: usize) -> usize {
    match kind {
        Kind::Nv4 => raw_len.next_multiple_of(4),
        Kind::GgmlNv4 => raw_len.next_multiple_of(4) + 4 * rows,
        Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs => raw_len + 4 * rows,
        _ => raw_len,
    }
}

pub(super) fn expert_kind(kind: Kind) -> Option<u32> {
    Some(match kind {
        Kind::Q8 => KIND_Q8_REPACKED,
        Kind::Nv4 | Kind::GgmlNv4 => KIND_NV4_REPACKED,
        Kind::Mx8 => KIND_MX8_REPACKED,
        Kind::Iq4Nl => KIND_NL4_REPACKED,
        Kind::Iq2Xxs => KIND_IQ2_XXS,
        Kind::Iq2Xs => KIND_IQ2_XS,
        Kind::Iq2S => KIND_IQ2_S,
        Kind::Iq3Xxs => KIND_IQ3_XXS,
        Kind::Q5K => KIND_Q5_K,
        _ => return None,
    })
}

fn write_factors(out: &mut [u8], factor: f32) {
    for row in out.as_chunks_mut::<4>().0 {
        *row = factor.to_le_bytes();
    }
}

/// Rewrite GGML NVFP4 rows (`Kind::GgmlNv4`) in the `nv4r` layout of `repack_nv4`:
/// values row-major with value `2k` in the low nibble of byte `k`, then one E4M3 scale
/// byte per 16 values, then `factor` once per row. The codes and scales are the same
/// bytes, so the device decodes the same weights as for the checkpoint's `Nv4` rows.
fn repack_ggml_nv4(
    raw: &[u8],
    width: usize,
    rows: usize,
    out: &mut [u8],
    factor: f32,
) -> Result<()> {
    ensure!(
        width.is_multiple_of(64)
            && raw.len() == rows * width / 64 * 36
            && out.len() == repacked_len(Kind::GgmlNv4, raw.len(), rows),
        "GGML NVFP4 repack shape mismatch"
    );
    let (values, rest) = out.split_at_mut(rows * width / 2);
    let (scales, factors) = rest.split_at_mut(nv4_factor_start(rows, width) - rows * width / 2);
    for (block, (values, scales)) in raw.as_chunks::<36>().0.iter().zip(
        values
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(scales.as_chunks_mut::<4>().0),
    ) {
        let (block_scales, packed) = block.split_at(4);
        scales.copy_from_slice(block_scales);
        for (sub, packed) in packed.as_chunks::<8>().0.iter().enumerate() {
            let nibble = |value: usize| {
                let byte = packed[value % 8];
                if value < 8 { byte & 15 } else { byte >> 4 }
            };
            for pair in 0..8 {
                values[sub * 8 + pair] = nibble(2 * pair) | nibble(2 * pair + 1) << 4;
            }
        }
    }
    for row in factors.as_chunks_mut::<4>().0 {
        row.copy_from_slice(&factor.to_le_bytes());
    }
    Ok(())
}

/// Split GGML IQ4_NL blocks into packed values and scales. In GGML the low
/// nibbles come from the first half of the block, the high nibbles from the second.
fn repack_nl4(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    ensure!(
        width.is_multiple_of(32) && raw.len() == rows * (width / 32) * 18 && out.len() == raw.len(),
        "IQ4_NL repack shape mismatch"
    );
    let (values, scales) = out.split_at_mut(rows * (width / 2));
    for ((block, value), scale) in raw
        .as_chunks::<18>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<16>().0)
        .zip(scales.as_chunks_mut::<2>().0)
    {
        let [low, high, codes @ ..] = block;
        *scale = [*low, *high];
        let (lo, hi) = value.split_at_mut(8);
        for ((&[a, b], lo), hi) in codes.as_chunks::<2>().0.iter().zip(lo).zip(hi) {
            *lo = (a & 15) | (b << 4);
            *hi = (a >> 4) | (b & 0xf0);
        }
    }
    Ok(())
}

/// Move the FP16 scales out of the IQ blocks so packed words stay aligned without
/// padding each block. The factor plane goes first so it too is always aligned.
fn repack_iq<const BYTES: usize>(
    raw: &[u8],
    width: usize,
    rows: usize,
    out: &mut [u8],
    factor: f32,
) -> Result<()> {
    let blocks = rows * (width / 256);
    ensure!(
        width.is_multiple_of(256) && raw.len() == blocks * BYTES,
        "IQ expert repack shape mismatch"
    );
    let (factors, out) = out.split_at_mut(rows * 4);
    let (quants, scales) = out.split_at_mut(blocks * (BYTES - 2));
    for ((block, quants), scale) in raw
        .as_chunks::<BYTES>()
        .0
        .iter()
        .zip(quants.chunks_exact_mut(BYTES - 2))
        .zip(scales.as_chunks_mut::<2>().0)
    {
        let (d, packed) = block.split_at(2);
        scale.copy_from_slice(d);
        match BYTES {
            66 => {
                let (indices, sign_scales) = quants.split_at_mut(32);
                for ((gguf, indices), sign_scale) in packed
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(indices.as_chunks_mut::<4>().0)
                    .zip(sign_scales.as_chunks_mut::<4>().0)
                {
                    let (grid, control) = gguf.split_at(4);
                    indices.copy_from_slice(grid);
                    sign_scale.copy_from_slice(control);
                }
            }
            82 => {
                let (low, packed) = packed.split_at(32);
                let (signs, packed) = packed.split_at(32);
                let (high, scale_codes) = packed.split_at(8);
                let (codes, controls) = quants.split_at_mut(64);
                for (out, (&low, &signs)) in codes
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(low.iter().zip(signs))
                {
                    *out = [low, signs];
                }
                for (out, (&high, &scale)) in controls
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(high.iter().zip(scale_codes))
                {
                    *out = [high, scale];
                }
            }
            _ => quants.copy_from_slice(packed),
        }
    }
    write_factors(factors, factor);
    Ok(())
}

/// Repack an expert matrix for the device kernels, returning the device layout code.
/// `factor` is used by `GgmlNv4` and the compact IQ formats.
pub(super) fn repack_expert(
    kind: Kind,
    raw: &[u8],
    (width, rows): (usize, usize),
    out: &mut [u8],
    factor: f32,
) -> Result<u32> {
    let code = expert_kind(kind).with_context(|| format!("unsupported expert format {kind:?}"))?;
    ensure!(
        out.len() == repacked_len(kind, raw.len(), rows),
        "expert repack size mismatch"
    );
    match kind {
        Kind::Q8 => repack_q8(raw, width, rows, out)?,
        Kind::Iq4Nl => repack_nl4(raw, width, rows, out)?,
        Kind::Nv4 => repack_nv4(raw, width, rows, out)?,
        Kind::GgmlNv4 => repack_ggml_nv4(raw, width, rows, out, factor)?,
        Kind::Mx8 => repack_mx8(raw, width, rows, out)?,
        Kind::Iq2Xxs => repack_iq::<66>(raw, width, rows, out, factor)?,
        Kind::Iq2Xs => repack_iq::<74>(raw, width, rows, out, factor)?,
        Kind::Iq2S => repack_iq::<82>(raw, width, rows, out, factor)?,
        Kind::Iq3Xxs => repack_iq::<98>(raw, width, rows, out, factor)?,
        Kind::Q5K => out.copy_from_slice(&repack_k(raw, KIND_Q5_K)?),
        _ => anyhow::bail!("unsupported expert format {kind:?}"),
    }
    Ok(code)
}

/// Both upload paths use the same bytes and factor from the mapped expert tensor.
pub(super) fn repack_expert_part(
    tensor: Tensor,
    map: &[u8],
    expert: usize,
    shape: (usize, usize),
    out: &mut [u8],
) -> Result<u32> {
    repack_expert(
        tensor.shape().0,
        tensor.expert_bytes(map, expert, shape.1)?,
        shape,
        out,
        tensor.expert_rows(map)?.factor(expert)?,
    )
}

/// Rewrite GGUF Q8_0 rows (34-byte blocks: fp16 scale, 32 int8 values) as all int8
/// values row-major followed by all fp16 scales, so the device kernels can use
/// aligned 4-byte loads. The output has the same size as the input.
pub(super) fn repack_q8(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / Q8_BLOCK;
    ensure!(
        width.is_multiple_of(Q8_BLOCK)
            && raw.len() == rows * blocks * Q8_BLOCK_BYTES
            && out.len() == raw.len(),
        "Q8_0 repack shape mismatch"
    );
    let (values, scales) = out.split_at_mut(rows * width);
    for ((block, value), scale) in raw
        .as_chunks::<Q8_BLOCK_BYTES>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<Q8_BLOCK>().0)
        .zip(scales.as_chunks_mut::<2>().0)
    {
        let (head, tail) = block.split_at(2);
        scale.copy_from_slice(head);
        value.copy_from_slice(tail);
    }
    Ok(())
}

/// ggml's quantize_row_q5_0_ref rule. Keep the sign of the first maximum,
/// and compute codes with the unrounded FP32 scale and truncation after +16.5.
fn quantize_q5(values: [f32; Q8_BLOCK]) -> ([u8; Q8_BLOCK], f16) {
    let max =
        values.iter().copied().fold(
            0.0f32,
            |max, value| {
                if value.abs() > max.abs() { value } else { max }
            },
        );
    let scale = max / -16.0;
    let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    let codes = values.map(|value| ((value * inverse + 16.5) as u8).min(31));
    (codes, f16::from_f32(scale))
}

/// Requantize Q8_0 through FP32 and write Q5_0 directly into the three device planes.
fn requantize_q5(raw: &[u8], width: usize, rows: usize) -> Result<Vec<u8>> {
    let blocks = rows * (width / Q8_BLOCK);
    ensure!(
        width.is_multiple_of(Q8_BLOCK) && raw.len() == blocks * Q8_BLOCK_BYTES,
        "Q5_0 requantization shape mismatch"
    );
    let mut packed = vec![0; blocks * Q5_BLOCK_BYTES];
    let (low, rest) = packed.split_at_mut(blocks * 16);
    let (high, scales) = rest.split_at_mut(blocks * 4);
    for (((block, low), high), scale) in raw
        .as_chunks::<Q8_BLOCK_BYTES>()
        .0
        .iter()
        .zip(low.as_chunks_mut::<16>().0)
        .zip(high.as_chunks_mut::<4>().0)
        .zip(scales.as_chunks_mut::<2>().0)
    {
        let [lo, hi, values @ ..] = *block;
        let d = f16::from_le_bytes([lo, hi]).to_f32();
        ensure!(d.is_finite(), "non-finite Q8_0 scale in attention weights");
        let (codes, d) = quantize_q5(values.map(|x| f32::from(x as i8) * d));
        let mut mask = 0u32;
        for (pair, (&[a, b], byte)) in codes.as_chunks::<2>().0.iter().zip(low).enumerate() {
            *byte = (a & 15) | (b << 4);
            mask |= u32::from((a >> 4) | ((b >> 4) << 1)) << (2 * pair);
        }
        *high = mask.to_le_bytes();
        *scale = d.to_le_bytes();
    }
    Ok(packed)
}

impl Layer {
    fn attention_projections(&self) -> [Tensor; 7] {
        [
            self.q,
            self.k,
            self.v,
            self.attention_out,
            self.gate,
            self.sink,
            self.relative,
        ]
    }
}

pub(super) fn attention_bytes_saved(layer: &Layer) -> usize {
    layer
        .attention_projections()
        .into_iter()
        .chain(layer.dynamic.into_iter().flatten())
        .filter(|tensor| matches!(tensor.shape().0, Kind::Q8))
        .map(|tensor| tensor.range().len() / Q8_BLOCK_BYTES * (Q8_BLOCK_BYTES - Q5_BLOCK_BYTES))
        .sum()
}

pub(super) struct Controller {
    pub(super) down: Matrix,
    /// Gain rows, then forget rows: both read the same hidden vector, so one launch
    /// computes both, each row exactly as on its own.
    pub(super) gain_forget: Matrix,
}

pub(super) struct LayerWeights {
    pub(super) q: Matrix,
    pub(super) k: Matrix,
    pub(super) v: Matrix,
    pub(super) attention_out: Matrix,
    pub(super) gate: Matrix,
    pub(super) sink: Matrix,
    pub(super) relative: Matrix,
    pub(super) relative_bias: Vector,
    pub(super) q_scale: Vector,
    pub(super) relative_scale: Vector,
    pub(super) conv: [Vector; 4],
    pub(super) dynamic: Option<[Matrix; 2]>,
    pub(super) attention_norm: [Vector; 3],
    pub(super) attention_query: Option<Vector>,
    pub(super) mlp_query: Vector,
    pub(super) mlp_norm: Vector,
    pub(super) router: Matrix,
    pub(super) router_bias: Option<Vector>,
    pub(super) messages: Option<(Vector, [Controller; 4])>,
}

impl Device {
    pub(super) fn attention_matrix(
        &self,
        map: &[u8],
        tensor: Tensor,
        format: AttentionFormat,
    ) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        if format != AttentionFormat::Q5 || !matches!(kind, Kind::Q8) {
            return self.matrix(map, tensor);
        }
        let raw = map.get(tensor.range()).context("invalid tensor range")?;
        let packed = requantize_q5(raw, width, rows)?;
        Ok(Matrix {
            data: self.stream.clone_htod(&packed)?,
            kind: KIND_Q5_REPACKED,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    /// Upload a projection matrix, repacking Q8_0 for the aligned kernels when the
    /// width allows it.
    pub(super) fn matrix(&self, map: &[u8], tensor: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        if !(matches!(kind, Kind::Q8) && repackable(width)) {
            return self.matrix_raw(map, tensor);
        }
        let raw = map.get(tensor.range()).context("invalid tensor range")?;
        let mut packed = vec![0; raw.len()];
        repack_q8(raw, width, rows, &mut packed)?;
        Ok(Matrix {
            data: self.stream.clone_htod(&packed)?,
            kind: KIND_Q8_REPACKED,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    /// Uploads `first` with `second`'s rows appended. Both take the same input.
    pub(super) fn stacked(&self, map: &[u8], first: Tensor, second: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = first.shape();
        let (second_kind, second_width, second_rows) = second.shape();
        ensure!(
            std::mem::discriminant(&kind) == std::mem::discriminant(&second_kind)
                && width == second_width,
            "stacked matrices need one format and width"
        );
        let mut bytes = map
            .get(first.range())
            .context("invalid tensor range")?
            .to_vec();
        bytes.extend_from_slice(map.get(second.range()).context("invalid tensor range")?);
        let rows = rows + second_rows;
        if !(matches!(kind, Kind::F32) && width <= NARROW_WIDTH) {
            return self.matrix(&bytes, Tensor::new(kind, &[width, rows], 0)?);
        }
        // Narrow rows (the controllers' gain and forget, 64 columns) left a warp per row
        // reading 256 bytes; column-major lets one thread per row read coalesced.
        let mut columns = vec![0u8; bytes.len()];
        for (row, values) in bytes.chunks_exact(width * 4).enumerate() {
            for (column, value) in values.as_chunks::<4>().0.iter().enumerate() {
                let start = (column * rows + row) * 4;
                columns
                    .get_mut(start..start + 4)
                    .context("column-major matrix size")?
                    .copy_from_slice(value);
            }
        }
        Ok(Matrix {
            data: self.stream.clone_htod(&columns)?,
            kind: KIND_F32_COLUMNS,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    /// Upload a gatherable matrix. K-quants share a repack with the projection kernels.
    pub(super) fn matrix_raw(&self, map: &[u8], tensor: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        let kind = match kind {
            Kind::F32 => 0,
            Kind::F16 => 1,
            Kind::BF16 => 2,
            Kind::Q8 => 3,
            Kind::Q4K => KIND_Q4_K,
            Kind::Q5K => KIND_Q5_K,
            Kind::Q6K => KIND_Q6_K,
            Kind::Nv4 | Kind::Mx8 | Kind::GgmlNv4 => {
                anyhow::bail!("native expert formats are not dense CUDA matrices")
            }
            Kind::Iq4Nl => anyhow::bail!("IQ4_NL is not supported for dense CUDA matrices"),
            Kind::Iq1S => anyhow::bail!("IQ1_S is not supported on CUDA"),
            Kind::Mxfp4 => anyhow::bail!("MXFP4 is not supported on CUDA"),
            Kind::Q2 => anyhow::bail!("Q2_0 is not supported on CUDA"),
            Kind::Q3K
            | Kind::Iq2Xxs
            | Kind::Iq2Xs
            | Kind::Iq2S
            | Kind::Iq3Xxs
            | Kind::Iq3S
            | Kind::Iq4Xs => {
                let values = tensor.values(map)?;
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                return Ok(Matrix {
                    data: self.stream.clone_htod(&bytes)?,
                    kind: 0,
                    width: u32::try_from(width).context("CUDA matrix is too wide")?,
                    rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
                });
            }
        };
        let raw = map.get(tensor.range()).context("invalid tensor range")?;
        let data = if matches!(kind, KIND_Q4_K | KIND_Q5_K | KIND_Q6_K) {
            self.stream.clone_htod(&repack_k(raw, kind)?)?
        } else {
            self.stream.clone_htod(raw)?
        };
        Ok(Matrix {
            data,
            kind,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    pub(super) fn layer(
        &self,
        map: &[u8],
        layer: &Layer,
        format: AttentionFormat,
    ) -> Result<LayerWeights> {
        let matrix = |name, tensor| {
            self.attention_matrix(map, tensor, format)
                .with_context(|| format!("could not upload {name}.weight"))
        };
        let vector = |values: &[f32]| Ok::<_, anyhow::Error>(self.stream.clone_htod(values)?);
        let [q, k, v, attention_out, gate, sink, relative] = layer.attention_projections();
        let [conv_k, conv_v, conv_attention, conv_mlp] = &layer.conv;
        let [norm_q, norm_k, norm_v] = &layer.attention_norm;
        Ok(LayerWeights {
            q: matrix("attn_q", q)?,
            k: matrix("attn_k", k)?,
            v: matrix("attn_v", v)?,
            attention_out: matrix("attn_output", attention_out)?,
            gate: matrix("attn_gate", gate)?,
            sink: matrix("attn_sink_proj", sink)?,
            relative: matrix("attn_rel", relative)?,
            relative_bias: vector(&layer.relative_bias)?,
            q_scale: vector(&layer.q_scale)?,
            relative_scale: vector(&layer.relative_scale)?,
            conv: [
                vector(conv_k)?,
                vector(conv_v)?,
                vector(conv_attention)?,
                vector(conv_mlp)?,
            ],
            dynamic: layer
                .dynamic
                .map(|[k, v]| {
                    Ok::<_, anyhow::Error>([
                        matrix("attn_k_conv_proj", k)?,
                        matrix("attn_v_conv_proj", v)?,
                    ])
                })
                .transpose()?,
            attention_norm: [vector(norm_q)?, vector(norm_k)?, vector(norm_v)?],
            attention_query: layer
                .attention_query
                .map(|tensor| vector(&tensor.values(map)?))
                .transpose()?,
            mlp_query: vector(&layer.mlp_query)?,
            mlp_norm: vector(&layer.mlp_norm)?,
            router: self.matrix(map, layer.router).context("could not upload ffn_gate_inp.weight")?,
            router_bias: layer.router_bias.as_deref().map(vector).transpose()?,
            messages: layer
                .loop_weights
                .as_ref()
                .map(|weights| -> Result<_> {
                    let controller = |stream, (down, gain, forget): (Tensor, Tensor, Tensor)| {
                        for (name, tensor) in [("gain", gain), ("forget", forget)] {
                            ensure!(
                                !matches!(tensor.shape().0, Kind::Iq4Nl),
                                "IQ4_NL is not supported for dense CUDA matrix loop_{stream}_ctrl_{name}.weight"
                            );
                        }
                        Ok::<_, anyhow::Error>(Controller {
                            down: self.matrix(map, down).with_context(|| {
                                format!("could not upload loop_{stream}_ctrl_down.weight")
                            })?,
                            gain_forget: self.stacked(map, gain, forget)?,
                        })
                    };
                    let [q, k, v, mlp] = weights.controllers;
                    Ok((
                        vector(&weights.queries.values(map)?)?,
                        [
                            controller("q", q)?,
                            controller("k", k)?,
                            controller("v", v)?,
                            controller("ffn", mlp)?,
                        ],
                    ))
                })
                .transpose()?,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn layout_and_kernels_agree_on_expert_kinds() {
        let kinds = (0..64)
            .filter_map(|id| Kind::from_ggml(id).ok())
            .chain([Kind::Nv4, Kind::Mx8]);
        for kind in kinds {
            assert_eq!(expert_kind(kind).is_some(), kind.cuda_expert(), "{kind:?}");
        }
    }
    use crate::tensor::IQ4_NL_VALUES;

    fn cuda_iq_grid(name: &str, size: usize) -> Vec<u64> {
        let source = include_str!("../../kernels/inference.cu");
        let (_, table) = source
            .split_once(&format!("{name}[{size}] = {{"))
            .expect("CUDA IQ codebook declaration");
        let (entries, _) = table.split_once("};").expect("CUDA IQ codebook end");
        let table: Vec<_> = entries
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                let hex = entry
                    .strip_prefix("0x")
                    .and_then(|entry| entry.strip_suffix("ULL"))
                    .expect("CUDA IQ codebook hex literal");
                u64::from_str_radix(hex, 16).expect("CUDA IQ codebook entry")
            })
            .collect();
        assert_eq!(table.len(), size);
        table
    }

    // Mirror iq_load_grid and iq_signed_bytes, using the CUDA codebook.
    fn iq2_device_group(kind: Kind, packed: &[u8], group: usize, grid: &[u64], d: f32) -> [f32; 8] {
        let subblock = group / 4;
        let pair = group % 4;
        let (index, signs, scale_code) = match kind {
            Kind::Iq2Xxs => {
                let word = u32::from_le_bytes(packed[32..].as_chunks::<4>().0[subblock]);
                let code = (word >> (7 * pair)) & 127;
                let signs = code | ((code.count_ones() & 1) << 7);
                (usize::from(packed[group]), signs, word >> 28)
            }
            Kind::Iq2S => {
                let codes = u16::from_le_bytes(packed.as_chunks::<2>().0[group]);
                let control = u16::from_le_bytes(packed[64..].as_chunks::<2>().0[subblock]);
                let high = (control >> (2 * pair)) & 3;
                let scale_code = (control >> (8 + 4 * (pair / 2))) & 15;
                (
                    usize::from((codes & 255) | (high << 8)),
                    u32::from(codes >> 8),
                    u32::from(scale_code),
                )
            }
            _ => unreachable!("not a repacked IQ2 format"),
        };
        let scale = d * (0.5 + scale_code as f32) * 0.25;
        let grid = grid[index];
        let signed = |grid: u32, signs: u32| {
            let ones = ((signs & 15) * 0x00204081) & 0x01010101;
            // Each byte of `ones` is 0 or 1: multiplying by 255 mirrors
            // sign replication with prmt.b32 without cross-byte carries.
            let mask = ones * 255;
            (grid ^ mask) + ones
        };
        let lo = signed(grid as u32, signs).to_le_bytes();
        let hi = signed((grid >> 32) as u32, signs >> 4).to_le_bytes();
        let mut values = [0.0; 8];
        for (value, code) in values.iter_mut().zip(lo.into_iter().chain(hi)) {
            *value = scale * f32::from(code as i8);
        }
        values
    }

    #[test]
    fn iq2_repacked_weights_match_tensor_rows_bit_for_bit() -> Result<()> {
        let (width, rows) = (768, 31);
        let blocks = width / 256;
        let mut rng = 0x71bd_93acu32;
        let mut next_byte = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8
        };
        for (kind, bytes, code, grid) in [
            (
                Kind::Iq2Xxs,
                66,
                KIND_IQ2_XXS,
                cuda_iq_grid("iq2xxs_grid", 256),
            ),
            (Kind::Iq2S, 82, KIND_IQ2_S, cuda_iq_grid("iq2s_grid", 1024)),
        ] {
            let mut raw: Vec<_> = (0..rows * blocks * bytes).map(|_| next_byte()).collect();
            for block in raw.chunks_exact_mut(bytes) {
                // Arbitrary payload bits are valid; keep random FP16 scales finite.
                if block[1] & 0x7c == 0x7c {
                    block[1] ^= 0x04;
                }
            }
            raw[..2].copy_from_slice(&0x8000u16.to_le_bytes());
            let tensor = Tensor::new(kind, &[width, rows], 0)?;
            let mut packed = vec![0; repacked_len(kind, raw.len(), rows)];
            assert_eq!(
                repack_expert(kind, &raw, (width, rows), &mut packed, 1.0)?,
                code
            );
            let (payload, scales) = packed[rows * 4..].split_at(rows * blocks * (bytes - 2));
            let scales = scales.as_chunks::<2>().0;
            for row in 0..rows {
                let expected = tensor.row(&raw, row)?;
                assert_eq!(expected.len(), width);
                for chunk in 0..width / 8 {
                    let block = row * blocks + chunk / 32;
                    let start = block * (bytes - 2);
                    let d = f16::from_le_bytes(scales[block]).to_f32();
                    let actual = iq2_device_group(
                        kind,
                        &payload[start..start + bytes - 2],
                        chunk % 32,
                        &grid,
                        d,
                    );
                    for (lane, value) in actual.into_iter().enumerate() {
                        let column = chunk * 8 + lane;
                        assert_eq!(
                            value.to_bits(),
                            expected[column].to_bits(),
                            "{kind:?}, row {row}, col {column}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // Direct port of ggml's quantize_row_q5_0_ref, retaining the GGML block layout.
    fn ggml_q5_block(x: &[f32; 32]) -> ([u8; 2], u32, [u8; 16]) {
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in x {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qh = 0;
        let mut qs = [0; 16];
        for j in 0..16 {
            let xi0 = 31i8.min((x[j] * id + 16.5) as i8) as u8;
            let xi1 = 31i8.min((x[j + 16] * id + 16.5) as i8) as u8;
            qs[j] = (xi0 & 15) | ((xi1 & 15) << 4);
            qh |= u32::from((xi0 & 16) >> 4) << j;
            qh |= u32::from((xi1 & 16) >> 4) << (j + 16);
        }
        (f16::from_f32(d).to_le_bytes(), qh, qs)
    }

    fn ggml_q5_code(qh: u32, qs: &[u8; 16], j: usize) -> u8 {
        let nibble = if j < 16 { qs[j] & 15 } else { qs[j - 16] >> 4 };
        nibble | (((qh >> j) & 1) as u8) << 4
    }

    /// Q8_0 -> FP32 -> canonical Q5_0 -> FP32, for CPU expectations in GPU tests.
    pub(in crate::cuda) fn ggml_q5_values(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<Q8_BLOCK_BYTES>()
            .0
            .iter()
            .flat_map(|&[lo, hi, values @ ..]| {
                let d = f16::from_le_bytes([lo, hi]).to_f32();
                let (d, qh, qs) = ggml_q5_block(&values.map(|x| f32::from(x as i8) * d));
                let d = f16::from_le_bytes(d).to_f32();
                (0..32).map(move |j| f32::from(ggml_q5_code(qh, &qs, j) as i8 - 16) * d)
            })
            .collect()
    }

    #[test]
    fn q5_quantizer_matches_ggml_reference() {
        let mixed = std::array::from_fn(|j| j as f32 - 15.5);
        let mut positive_first = mixed;
        positive_first[..2].copy_from_slice(&[16.0, -16.0]);
        let mut negative_first = mixed;
        negative_first[..2].copy_from_slice(&[-16.0, 16.0]);
        for input in [
            [-0.0; 32],
            positive_first,
            negative_first,
            mixed,
            mixed.map(|v| v * 0.000_017),
        ] {
            let (codes, scale) = quantize_q5(input);
            let (d, qh, qs) = ggml_q5_block(&input);
            assert_eq!(scale.to_le_bytes(), d);
            for (j, code) in codes.into_iter().enumerate() {
                assert_eq!(code, ggml_q5_code(qh, &qs, j), "code {j}, input {input:?}");
            }
        }
    }

    #[test]
    fn q5_repack_matches_ggml_dequantization_bit_for_bit() -> Result<()> {
        let (width, rows) = (96, 5);
        let blocks = rows * (width / 32);
        let raw: Vec<u8> = (0..blocks)
            .flat_map(|block| {
                let d = [0u16, 1, 0xad32, 0x3921, 0x5710][block % 5];
                d.to_le_bytes()
                    .into_iter()
                    .chain((0..32).map(move |j| (block * 19 + j * 47) as u8))
            })
            .collect();
        let packed = requantize_q5(&raw, width, rows)?;
        assert_eq!(packed.len(), blocks * 22);
        let (low, rest) = packed.split_at(blocks * 16);
        let (high, scales) = rest.split_at(blocks * 4);
        let actual = (0..blocks).flat_map(|block| {
            let high = u32::from_le_bytes(high.as_chunks::<4>().0[block]);
            let d = f16::from_le_bytes(scales.as_chunks::<2>().0[block]).to_f32();
            (0..32).map(move |j| {
                let byte = low[block * 16 + j / 2];
                let code = ((byte >> (4 * (j % 2))) & 15) | (((high >> j) & 1) as u8) << 4;
                f32::from(code as i8 - 16) * d
            })
        });
        assert!(
            actual
                .map(f32::to_bits)
                .eq(ggml_q5_values(&raw).into_iter().map(f32::to_bits))
        );
        Ok(())
    }

    #[test]
    fn iq4_nl_repacked_weights_match_tensor_rows_bit_for_bit() -> Result<()> {
        let (width, rows) = (96, 5);
        let blocks = width / 32;
        let raw: Vec<u8> = (0..rows * blocks)
            .flat_map(|block| {
                let bits = [0x8000u16, 1, 0xad32, 0x3921, 0x5710][block % 5];
                bits.to_le_bytes().into_iter().chain((0..16).map(move |j| {
                    let lo = (block + j) % 16;
                    let hi = (3 * block + 5 * j + 1) % 16;
                    (lo | (hi << 4)) as u8
                }))
            })
            .collect();
        let tensor = Tensor::new(Kind::Iq4Nl, &[width, rows], 0)?;
        let len = repacked_len(Kind::Iq4Nl, raw.len(), rows);
        assert_eq!(len, rows * blocks * 18);
        let mut packed = vec![0; len];
        assert_eq!(
            repack_expert(Kind::Iq4Nl, &raw, (width, rows), &mut packed, 1.0)?,
            KIND_NL4_REPACKED
        );
        let (values, scales) = packed.split_at(rows * width / 2);
        for row in 0..rows {
            let expected = tensor.row(&raw, row)?;
            for (column, value) in expected.into_iter().enumerate() {
                let index = row * width + column;
                let word = u32::from_le_bytes(values.as_chunks::<4>().0[index / 8]);
                let code = ((word >> (4 * (index % 8))) & 15) as usize;
                let scale = f16::from_le_bytes(scales.as_chunks::<2>().0[index / 32]).to_f32();
                let actual = scale * f32::from(IQ4_NL_VALUES[code]);
                assert_eq!(value.to_bits(), actual.to_bits(), "row {row}, col {column}");
            }
        }
        Ok(())
    }
}
