use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

use crate::{
    model::Layer,
    tensor::{Kind, Tensor},
};

use super::{Vector, device::Device};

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
/// Widest F32 matrix that `Device::stacked` stores column-major.
const NARROW_WIDTH: usize = 128;
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// Whether a Q8_0 matrix of this width can use the repacked projection kernels,
/// where each warp step covers 128 values.
pub(super) fn repackable(width: usize) -> bool {
    width.is_multiple_of(128)
}

/// Rewrite sidecar NVFP4 rows (FP32 factor, then 9-byte blocks of one E4M3 scale and
/// eight packed bytes) as all packed values row-major, then all scale bytes, then one
/// FP32 factor per row, for the `nv4r` kernels. The output has the same size.
fn repack_nv4(raw: &[u8], width: usize, rows: usize, out: &mut [u8]) -> Result<()> {
    let blocks = width / 16;
    let row_bytes = 4 + blocks * 9;
    ensure!(
        width.is_multiple_of(16) && raw.len() == rows * row_bytes && out.len() == raw.len(),
        "NVFP4 repack shape mismatch"
    );
    let (values, rest) = out.split_at_mut(rows * width / 2);
    let (scales, factors) = rest.split_at_mut(rows * blocks);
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

/// Bytes of an expert matrix once repacked: `GgmlNv4` gains the per-row factor that
/// `Nv4` rows carry and the device layout expects. IQ4_NL only rearranges its
/// 18 bytes per block, so its length is unchanged.
pub(super) fn repacked_len(kind: Kind, raw_len: usize, rows: usize) -> usize {
    match kind {
        Kind::GgmlNv4 => raw_len + 4 * rows,
        _ => raw_len,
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
    let (scales, factors) = rest.split_at_mut(rows * width / 16);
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

/// Repack an expert matrix for the device kernels, returning the device layout code.
/// `factor` is the expert's factor for `GgmlNv4` and unused otherwise.
pub(super) fn repack_expert(
    kind: Kind,
    raw: &[u8],
    (width, rows): (usize, usize),
    out: &mut [u8],
    factor: f32,
) -> Result<u32> {
    match kind {
        Kind::Q8 => repack_q8(raw, width, rows, out).map(|()| KIND_Q8_REPACKED),
        Kind::Nv4 => repack_nv4(raw, width, rows, out).map(|()| KIND_NV4_REPACKED),
        Kind::GgmlNv4 => repack_ggml_nv4(raw, width, rows, out, factor).map(|()| KIND_NV4_REPACKED),
        Kind::Mx8 => repack_mx8(raw, width, rows, out).map(|()| KIND_MX8_REPACKED),
        Kind::Iq4Nl => repack_nl4(raw, width, rows, out).map(|()| KIND_NL4_REPACKED),
        _ => anyhow::bail!("unsupported expert format {kind:?}"),
    }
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

    /// Upload a matrix in its GGUF layout, as the row-gather kernel expects.
    pub(super) fn matrix_raw(&self, map: &[u8], tensor: Tensor) -> Result<Matrix> {
        let (kind, width, rows) = tensor.shape();
        let kind = match kind {
            Kind::F32 => 0,
            Kind::F16 => 1,
            Kind::BF16 => 2,
            Kind::Q8 => 3,
            Kind::Nv4 | Kind::Mx8 | Kind::GgmlNv4 => {
                anyhow::bail!("native expert formats are not dense CUDA matrices")
            }
            Kind::Iq4Nl => anyhow::bail!("IQ4_NL is not supported for dense CUDA matrices"),
        };
        Ok(Matrix {
            data: self
                .stream
                .clone_htod(map.get(tensor.range()).context("invalid tensor range")?)?,
            kind,
            width: u32::try_from(width).context("CUDA matrix is too wide")?,
            rows: u32::try_from(rows).context("CUDA matrix has too many rows")?,
        })
    }

    pub(super) fn layer(&self, map: &[u8], layer: &Layer) -> Result<LayerWeights> {
        let matrix = |name, tensor| {
            self.matrix(map, tensor)
                .with_context(|| format!("could not upload {name}.weight"))
        };
        let vector = |values: &[f32]| Ok::<_, anyhow::Error>(self.stream.clone_htod(values)?);
        let [conv_k, conv_v, conv_attention, conv_mlp] = &layer.conv;
        let [norm_q, norm_k, norm_v] = &layer.attention_norm;
        Ok(LayerWeights {
            q: matrix("attn_q", layer.q)?,
            k: matrix("attn_k", layer.k)?,
            v: matrix("attn_v", layer.v)?,
            attention_out: matrix("attn_output", layer.attention_out)?,
            gate: matrix("attn_gate", layer.gate)?,
            sink: matrix("attn_sink_proj", layer.sink)?,
            relative: matrix("attn_rel", layer.relative)?,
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
            router: matrix("ffn_gate_inp", layer.router)?,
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
mod tests {
    use super::*;
    use crate::tensor::IQ4_NL_VALUES;
    use half::f16;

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
            repack_expert(Kind::Iq4Nl, &raw, (width, rows), &mut packed, f32::NAN)?,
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
