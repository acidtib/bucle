use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

mod iq_grids;
mod super_blocks;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    F32,
    F16,
    BF16,
    Q8,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq3S,
    Iq2S,
    Iq1S,
    /// GGML IQ4_NL (type 20): an FP16 scale and 16 packed bytes per 32 values.
    /// Byte `j` holds value `j` in its low nibble and `j + 16` in its high nibble.
    Iq4Nl,
    Iq4Xs,
    /// Native NVFP4, converted by `native.rs`: each row starts with the expert's FP32
    /// factor `amax / outer_scale_denominator`, then 9-byte blocks of one E4M3 scale and
    /// 16 E2M1 values packed two per byte, low nibble first.
    Nv4,
    /// Native MXFP8, converted by `native.rs`: 33-byte blocks of one E8M0 scale and 32
    /// E4M3 values.
    Mx8,
    /// GGML NVFP4 (type 40), as in Unsloth's GGUFs: 36-byte blocks of 64 values, four
    /// E4M3 scales (one per 16 values) then 32 bytes where byte `j` of sub-block `s`
    /// holds value `16 s + j` in its low nibble and `16 s + j + 8` in its high nibble.
    /// The expert's FP32 factor is a separate `.scale` tensor (`Tensor::with_factors`).
    /// GGML decodes a scale as `E4M3 / 2` and a value as `2 * E2M1`, so each weight
    /// equals the checkpoint's `E2M1 * E4M3 * factor`, as for `Nv4`.
    GgmlNv4,
    Mxfp4,
    Q2,
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// GGML's `kvalues_iq4nl` from `ggml-common.h`.
pub(crate) const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const MXFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// E4M3FN as in the checkpoint: no infinities, 0x7F and 0xFF are NaN. Built from exact
/// bit patterns so every value matches the reference decode.
pub(crate) const fn e4m3(byte: u8) -> f32 {
    let exponent = ((byte & 0x7F) >> 3) as i32;
    let mantissa = (byte & 7) as f32;
    let magnitude = if byte & 0x7F == 0x7F {
        f32::NAN
    } else if exponent == 0 {
        mantissa * f32::from_bits((127 - 9) << 23)
    } else {
        (1.0 + mantissa / 8.0) * f32::from_bits(((exponent - 7 + 127) as u32) << 23)
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Half of each E4M3 value, the NVFP4 block scale as the AVX2 tile applies it. A table
/// lookup replaces the branchy scalar decode, which limited one core to about 2.4 GB/s
/// of NVFP4 rows; the values are bit-identical to `e4m3(byte) * 0.5`.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
static E4M3_HALF: [f32; 256] = {
    let mut table = [0.0; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = e4m3(byte as u8) * 0.5;
        byte += 1;
    }
    table
};

/// E8M0 power-of-two scale. Byte 255 is NaN and is rejected at conversion.
pub(crate) fn e8m0(byte: u8) -> f32 {
    if byte == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(u32::from(byte) << 23)
    }
}

fn e8m0_half(byte: u8) -> f32 {
    if byte < 2 {
        f32::from_bits((1 << 21) << byte)
    } else {
        f32::from_bits((u32::from(byte) - 1) << 23)
    }
}

impl Kind {
    #[cfg(feature = "cuda")]
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q8 => "Q8_0",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq4Xs => "IQ4_XS",
            Self::Nv4 => "NVFP4_NATIVE",
            Self::Mx8 => "MXFP8",
            Self::GgmlNv4 => "NVFP4",
            Self::Mxfp4 => "MXFP4",
            Self::Q2 => "Q2_0",
        }
    }

    pub(crate) fn dense_cuda_f32(self) -> bool {
        matches!(
            self,
            Self::Q3K
                | Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq2S
                | Self::Iq3Xxs
                | Self::Iq3S
                | Self::Iq4Xs
        )
    }

    pub(crate) fn cuda_expert(self) -> bool {
        matches!(
            self,
            Self::Q8
                | Self::Nv4
                | Self::GgmlNv4
                | Self::Mx8
                | Self::Iq4Nl
                | Self::Iq2Xxs
                | Self::Iq2Xs
                | Self::Iq2S
                | Self::Iq3Xxs
                | Self::Q5K
        )
    }

    pub fn from_ggml(kind: u32) -> Result<Self> {
        match kind {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            23 => Ok(Self::Iq4Xs),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            30 => Ok(Self::BF16),
            39 => Ok(Self::Mxfp4),
            40 => Ok(Self::GgmlNv4),
            42 => Ok(Self::Q2),
            _ => bail!("unsupported GGML tensor type {kind}"),
        }
    }

    /// Values per block, bytes per block, and bytes of per-row header.
    fn layout(self) -> (usize, usize, usize) {
        match self {
            Self::F32 => (1, 4, 0),
            Self::F16 | Self::BF16 => (1, 2, 0),
            Self::Q8 => (32, 34, 0),
            Self::Q3K => super_blocks::Q3_K.layout(),
            Self::Q4K => super_blocks::Q4_K.layout(),
            Self::Q5K => super_blocks::Q5_K.layout(),
            Self::Q6K => super_blocks::Q6_K.layout(),
            Self::Iq2Xxs => super_blocks::IQ2_XXS.layout(),
            Self::Iq2Xs => super_blocks::IQ2_XS.layout(),
            Self::Iq3Xxs => super_blocks::IQ3_XXS.layout(),
            Self::Iq3S => super_blocks::IQ3_S.layout(),
            Self::Iq2S => super_blocks::IQ2_S.layout(),
            Self::Iq1S => super_blocks::IQ1_S.layout(),
            Self::Iq4Xs => super_blocks::IQ4_XS.layout(),
            Self::Iq4Nl => (32, 18, 0),
            Self::Nv4 => (16, 9, 4),
            Self::Mx8 => (32, 33, 0),
            Self::GgmlNv4 => (64, 36, 0),
            Self::Mxfp4 => (32, 17, 0),
            Self::Q2 => (64, 18, 0),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Tensor {
    kind: Kind,
    width: usize,
    row_bytes: usize,
    rows: usize,
    offset: usize,
    len: usize,
    /// Map offset of the per-expert FP32 factors and rows per expert, for expert
    /// tensors with a `.scale` tensor (always for `GgmlNv4`).
    factors: Option<(usize, usize)>,
}

impl Tensor {
    pub fn rows(self) -> usize {
        self.rows
    }

    pub(crate) fn kind(self) -> Kind {
        self.kind
    }

    #[cfg(feature = "cuda")]
    pub fn shape(self) -> (Kind, usize, usize) {
        (self.kind, self.width, self.rows)
    }

    pub fn new(kind: Kind, dims: &[usize], offset: usize) -> Result<Self> {
        let (&width, outer) = dims.split_first().context("empty tensor shape")?;
        ensure!(width > 0 && !outer.contains(&0), "zero tensor dimension");
        let (block, size, header) = kind.layout();
        ensure!(
            width.is_multiple_of(block),
            "tensor row is not block aligned"
        );
        let row_bytes = (width / block)
            .checked_mul(size)
            .and_then(|bytes| bytes.checked_add(header))
            .context("row too large")?;
        let rows = outer
            .iter()
            .try_fold(1usize, |product, &dim| product.checked_mul(dim))
            .context("too many rows")?;
        let len = row_bytes.checked_mul(rows).context("tensor too large")?;
        Ok(Self {
            kind,
            width,
            row_bytes,
            rows,
            offset,
            len,
            factors: None,
        })
    }

    /// Attaches an expert tensor's per-expert factors, the F32 `scale` tensor with one
    /// value per expert. Unsloth's GGUFs carry one for NVFP4 (required) and for other
    /// expert formats (optional, as in llama.cpp, which scales each expert's output).
    pub fn with_factors(mut self, scale: Tensor, experts: usize) -> Result<Self> {
        ensure!(
            !matches!(self.kind, Kind::Nv4)
                && matches!(scale.kind, Kind::F32)
                && scale.width * scale.rows == experts
                && experts > 0
                && self.rows.is_multiple_of(experts),
            "expert scales need one F32 value per expert"
        );
        self.factors = Some((scale.offset, self.rows / experts));
        Ok(self)
    }

    pub fn needs_factors(self) -> bool {
        matches!(self.kind, Kind::GgmlNv4)
    }

    /// The factor that scales `row` (1 for formats that carry none or embed it).
    fn factor(self, map: &[u8], row: usize) -> Result<f32> {
        let Some((offset, rows_per_expert)) = self.factors else {
            ensure!(!self.needs_factors(), "NVFP4 tensor has no expert scales");
            return Ok(1.0);
        };
        let start = offset + row / rows_per_expert * 4;
        let bytes = map
            .get(start..start + 4)
            .context("expert scale out of range")?;
        Ok(f32::from_le_bytes(bytes.try_into()?))
    }

    pub fn locate(&mut self, start: usize, file_len: usize) -> Result<()> {
        self.offset = start
            .checked_add(self.offset)
            .context("tensor offset overflow")?;
        ensure!(
            self.offset <= file_len && self.len <= file_len - self.offset,
            "tensor extends beyond file"
        );
        Ok(())
    }

    pub fn range(self) -> Range<usize> {
        self.offset..self.offset + self.len
    }

    fn row_bytes(self, map: &[u8], rows: Range<usize>) -> Result<&[u8]> {
        ensure!(rows.end <= self.rows, "tensor row out of bounds");
        map.get(self.offset + rows.start * self.row_bytes..self.offset + rows.end * self.row_bytes)
            .context("tensor row range")
    }

    pub fn row(self, map: &[u8], row: usize) -> Result<Vec<f32>> {
        let bytes = self.row_bytes(map, row..row + 1)?;
        let mut values = Vec::with_capacity(self.width);
        match self.kind {
            Kind::F32 => values.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| f32::from_le_bytes(word)),
            ),
            Kind::F16 => values.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&word| f16::from_le_bytes(word).to_f32()),
            ),
            Kind::BF16 => values.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&word| bf16::from_le_bytes(word).to_f32()),
            ),
            Kind::Q8 => {
                for block in bytes.as_chunks::<34>().0 {
                    let [low, high, quants @ ..] = block;
                    let scale = f16::from_le_bytes([*low, *high]).to_f32();
                    values.extend(quants.iter().map(|&value| scale * value as i8 as f32));
                }
            }
            Kind::Q3K
            | Kind::Q4K
            | Kind::Q5K
            | Kind::Q6K
            | Kind::Iq2Xxs
            | Kind::Iq2Xs
            | Kind::Iq3Xxs
            | Kind::Iq3S
            | Kind::Iq2S
            | Kind::Iq1S
            | Kind::Iq4Xs => values.extend(super_blocks::weights(self.kind, bytes)),
            Kind::Iq4Nl => values.extend(bytes.as_chunks::<18>().0.iter().flat_map(iq4nl_weights)),
            Kind::Nv4 | Kind::Mx8 => values.extend(native_weights(self.kind, bytes)),
            Kind::GgmlNv4 => values.extend(ggml_nv4_weights(bytes, self.factor(map, row)?)),
            Kind::Mxfp4 => values.extend(mxfp4_weights(bytes)),
            Kind::Q2 => values.extend(q2_weights(bytes)),
        }
        // Other formats scale the decoded weights; without a `.scale` tensor this is 1.
        if !matches!(self.kind, Kind::GgmlNv4) && self.factors.is_some() {
            let factor = self.factor(map, row)?;
            values.iter_mut().for_each(|value| *value *= factor);
        }
        Ok(values)
    }

    pub fn values(self, map: &[u8]) -> Result<Vec<f32>> {
        let mut result = Vec::with_capacity(self.width * self.rows);
        for row in 0..self.rows {
            result.extend(self.row(map, row)?);
        }
        Ok(result)
    }

    pub fn matvec(self, map: &[u8], input: &[f32]) -> Result<Vec<f32>> {
        self.project(map, input, 0..self.rows)
    }

    pub fn project(self, map: &[u8], input: &[f32], rows: Range<usize>) -> Result<Vec<f32>> {
        let first = rows.start;
        let bytes = self.row_bytes(map, rows)?;
        let dot = |(index, row): (usize, &[u8])| {
            Ok(self.dot_row(row, input, self.factor(map, first + index)?))
        };
        if bytes.len() >= 1 << 18 {
            bytes
                .par_chunks_exact(self.row_bytes)
                .enumerate()
                .with_min_len(32)
                .map(dot)
                .collect()
        } else {
            bytes
                .chunks_exact(self.row_bytes)
                .enumerate()
                .map(dot)
                .collect()
        }
    }

    #[cfg(feature = "cuda")]
    pub fn expert_bytes(self, map: &[u8], expert: usize, rows: usize) -> Result<&[u8]> {
        self.row_bytes(map, expert * rows..(expert + 1) * rows)
    }

    #[cfg(feature = "cuda")]
    pub fn expert_rows(self, map: &[u8]) -> Result<ExpertRows<'_>> {
        Ok(ExpertRows {
            tensor: self,
            map,
            bytes: self.row_bytes(map, 0..self.rows)?,
            #[cfg(target_arch = "x86_64")]
            avx2: matches!(
                self.kind,
                Kind::Q8
                    | Kind::Iq4Nl
                    | Kind::Nv4
                    | Kind::Mx8
                    | Kind::GgmlNv4
                    | Kind::Iq2Xxs
                    | Kind::Iq2Xs
                    | Kind::Iq2S
                    | Kind::Iq3Xxs
                    | Kind::Q5K
            ) && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("f16c"),
        })
    }

    /// `factor` scales the finished dot (as llama.cpp scales each expert's output), except
    /// for `GgmlNv4`, which applies it per weight. It is 1 without a `.scale` tensor.
    ///
    /// For IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS the CPU oracle rounds differently from
    /// the former sequential sum: it accumulates eight FP32 lanes and then adds them
    /// in order, matching the AVX2 expert tiles at every tile width.
    fn dot_row(self, row: &[u8], input: &[f32], factor: f32) -> f32 {
        if matches!(self.kind, Kind::GgmlNv4) {
            return ggml_nv4_weights(row, factor)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum();
        }
        self.unscaled_dot(row, input) * factor
    }

    fn unscaled_dot(self, row: &[u8], input: &[f32]) -> f32 {
        match self.kind {
            Kind::F32 => row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(input)
                .map(|(&word, x)| f32::from_le_bytes(word) * x)
                .sum(),
            Kind::F16 => row
                .as_chunks::<2>()
                .0
                .iter()
                .zip(input)
                .map(|(&word, x)| f16::from_le_bytes(word).to_f32() * x)
                .sum(),
            Kind::BF16 => row
                .as_chunks::<2>()
                .0
                .iter()
                .zip(input)
                .map(|(&word, x)| bf16::from_le_bytes(word).to_f32() * x)
                .sum(),
            Kind::Q8 => row
                .as_chunks::<34>()
                .0
                .iter()
                .zip(input.as_chunks::<32>().0)
                .map(|(block, x)| {
                    let [low, high, quants @ ..] = block;
                    // Apply the shared scale after the block dot. Inputs and accumulators stay FP32.
                    f16::from_le_bytes([*low, *high]).to_f32()
                        * quants
                            .iter()
                            .zip(x)
                            .map(|(&q, x)| q as i8 as f32 * x)
                            .sum::<f32>()
                })
                .sum(),
            Kind::Q3K
            | Kind::Q4K
            | Kind::Q5K
            | Kind::Q6K
            | Kind::Iq3S
            | Kind::Iq1S
            | Kind::Iq4Xs => super_blocks::weights(self.kind, row)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
            Kind::Mxfp4 => mxfp4_weights(row)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
            Kind::Q2 => q2_weights(row)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
            Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs => {
                let mut lanes = [0.0; 8];
                for (index, (weight, x)) in
                    super_blocks::weights(self.kind, row).zip(input).enumerate()
                {
                    if let Some(sum) = lanes.get_mut(index % 8) {
                        *sum += weight * x;
                    }
                }
                lanes.into_iter().sum()
            }
            // Sum in value order within each block, then in block order as for Q8.
            // Decode each weight first to match GGML's FP32 dequantization.
            Kind::Iq4Nl => row
                .as_chunks::<18>()
                .0
                .iter()
                .zip(input.as_chunks::<32>().0)
                .map(|(block, x)| {
                    iq4nl_weights(block)
                        .zip(x)
                        .map(|(weight, x)| weight * x)
                        .sum::<f32>()
                })
                .sum(),
            // Each weight is decoded exactly as the reference converter does, then the
            // dot is the same sequential FP32 sum as for F32 rows.
            Kind::Nv4 | Kind::Mx8 => native_weights(self.kind, row)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
            Kind::GgmlNv4 => ggml_nv4_weights(row, 1.0)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
        }
    }
}

fn iq4nl_weights(block: &[u8; 18]) -> impl Iterator<Item = f32> + '_ {
    let [low, high, packed @ ..] = block;
    let scale = f16::from_le_bytes([*low, *high]).to_f32();
    let lookup = move |nibble: u8| {
        scale * f32::from(IQ4_NL_VALUES.get(usize::from(nibble)).copied().unwrap_or(0))
    };
    packed
        .iter()
        .map(move |byte| lookup(byte & 15))
        .chain(packed.iter().map(move |byte| lookup(byte >> 4)))
}

fn mxfp4_weights(row: &[u8]) -> impl Iterator<Item = f32> + '_ {
    row.as_chunks::<17>()
        .0
        .iter()
        .filter_map(|block| block.split_first_chunk::<1>())
        .flat_map(|(scale, packed)| {
            let scale = e8m0_half(scale.first().copied().unwrap_or(0));
            let magnitude = move |code: u8| {
                f32::from(MXFP4_VALUES.get(usize::from(code)).copied().unwrap_or(0)) * scale
            };
            let low = packed.iter().map(move |&byte| magnitude(byte & 15));
            let high = packed.iter().map(move |&byte| magnitude(byte >> 4));
            low.chain(high)
        })
}

fn q2_weights(row: &[u8]) -> impl Iterator<Item = f32> + '_ {
    row.as_chunks::<18>()
        .0
        .iter()
        .filter_map(|block| block.split_first_chunk::<2>())
        .flat_map(|(scale, packed)| {
            let scale = f16::from_le_bytes(*scale).to_f32();
            (0..64).map(move |index| {
                let byte = packed.get(index / 4).copied().unwrap_or(0);
                let code = (byte >> (2 * (index % 4))) & 3;
                f32::from(i16::from(code) - 1) * scale
            })
        })
}

/// Decode one `GgmlNv4` row in order, each weight as `(E2M1 * E4M3 scale) * factor`
/// like `native_weights`, so a row equal to the checkpoint's decodes bit for bit.
fn ggml_nv4_weights(row: &[u8], factor: f32) -> impl Iterator<Item = f32> + '_ {
    row.as_chunks::<36>().0.iter().flat_map(move |block| {
        let (scales, packed) = block.split_at(4);
        (0..64).map(move |index| {
            let (sub, value) = (index / 16, index % 16);
            let byte = packed.get(sub * 8 + value % 8).copied().unwrap_or(0);
            let code = if value < 8 { byte & 15 } else { byte >> 4 };
            let scale = e4m3(scales.get(sub).copied().unwrap_or(0));
            (E2M1[usize::from(code)] * scale) * factor
        })
    })
}

/// Decode one native row in order. NVFP4 is `(E2M1 * E4M3 scale) * factor` per weight,
/// where the first product is exact; MXFP8 is `E4M3 * 2^(scale - 127)`, also exact.
fn native_weights(kind: Kind, row: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let (factor, blocks, size) = match kind {
        Kind::Nv4 => match row.split_first_chunk::<4>() {
            Some((head, blocks)) => (f32::from_le_bytes(*head), blocks, 9),
            None => (0.0, &[][..], 9),
        },
        _ => (1.0, row, 33),
    };
    blocks.chunks_exact(size).flat_map(move |block| {
        let (scale, values) = block.split_at(1);
        let nv4 = size == 9;
        let scale = if nv4 { e4m3(scale[0]) } else { e8m0(scale[0]) };
        values.iter().flat_map(move |&byte| {
            if nv4 {
                let low = (E2M1[usize::from(byte & 15)] * scale) * factor;
                let high = (E2M1[usize::from(byte >> 4)] * scale) * factor;
                [Some(low), Some(high)]
            } else {
                [Some(e4m3(byte) * scale), None]
            }
            .into_iter()
            .flatten()
        })
    })
}

#[cfg(feature = "cuda")]
pub(crate) struct ExpertRows<'a> {
    tensor: Tensor,
    map: &'a [u8],
    bytes: &'a [u8],
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

#[cfg(feature = "cuda")]
impl<'a> ExpertRows<'a> {
    pub fn rows(&self, range: Range<usize>) -> Result<impl Iterator<Item = &'a [u8]> + use<'a>> {
        let size = self.tensor.row_bytes;
        Ok(self
            .bytes
            .get(range.start * size..range.end * size)
            .context("expert row range")?
            .chunks_exact(size))
    }

    /// The factor of `expert`'s rows, passed to `dot` (1 unless the format keeps it
    /// outside the rows).
    pub fn factor(&self, expert: usize) -> Result<f32> {
        let rows_per_expert = self.tensor.factors.map_or(1, |(_, rows)| rows);
        self.tensor.factor(self.map, expert * rows_per_expert)
    }

    pub fn dot(&self, row: &[u8], inputs: &[&[f32]], output: &mut [f32], factor: f32) {
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // Tiles hold at most eight tokens (registers); wider groups run in tiles of
            // eight. Each token's sum does not depend on the tile width.
            for (inputs, output) in inputs.chunks(8).zip(output.chunks_mut(8)) {
                macro_rules! tile {
                    ($width:literal) => {
                        if let Ok(inputs) = <&[&[f32]; $width]>::try_from(inputs) {
                            // SAFETY: The CPU features were detected and the expert's
                            // activations and rows have matching block-aligned widths.
                            let result = unsafe {
                                match self.tensor.kind {
                                    // Native NVFP4 rows embed their factor (1 here).
                                    Kind::Nv4 => nv4_tile(row, inputs),
                                    // Applying the factor to each lane sum matches
                                    // `nv4_tile`, which does the same in `lane_sums`.
                                    Kind::GgmlNv4 => {
                                        ggml_nv4_tile(row, inputs).map(|sum| sum * factor)
                                    }
                                    Kind::Mx8 => mx8_tile(row, inputs).map(|sum| sum * factor),
                                    Kind::Iq4Nl => iq4nl_tile(row, inputs).map(|sum| sum * factor),
                                    Kind::Iq2Xxs => {
                                        iq2_xxs_tile(row, inputs).map(|sum| sum * factor)
                                    }
                                    Kind::Iq2Xs => iq2_xs_tile(row, inputs).map(|sum| sum * factor),
                                    Kind::Iq2S => iq2_s_tile(row, inputs).map(|sum| sum * factor),
                                    Kind::Iq3Xxs => {
                                        iq3_xxs_tile(row, inputs).map(|sum| sum * factor)
                                    }
                                    Kind::Q8 => q8_tile(row, inputs).map(|sum| sum * factor),
                                    Kind::Q5K => match q5_k_tile(row, inputs) {
                                        Some(sums) => sums.map(|sum| sum * factor),
                                        None => inputs
                                            .map(|input| self.tensor.dot_row(row, input, factor)),
                                    },
                                    _ => {
                                        inputs.map(|input| self.tensor.dot_row(row, input, factor))
                                    }
                                }
                            };
                            for (dest, value) in output.iter_mut().zip(result) {
                                *dest = value;
                            }
                            continue;
                        }
                    };
                }
                tile!(1);
                tile!(2);
                tile!(3);
                tile!(4);
                tile!(5);
                tile!(6);
                tile!(7);
                tile!(8);
            }
            return;
        }
        for (dest, input) in output.iter_mut().zip(inputs) {
            *dest = self.tensor.dot_row(row, input, factor);
        }
    }
}

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_tile<const TOKENS: usize>(row: &[u8], inputs: &[&[f32]; TOKENS]) -> [f32; TOKENS] {
    use std::arch::x86_64::*;

    // Keep scaled partial sums by lane until the end of the row. This changes
    // the reduction tree from the oracle, but keeps it independent of tile size.
    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<32>().0.iter());
    for block in row.as_chunks::<34>().0 {
        let [low, high, quants @ ..] = block;
        let bits = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*low, *high])));
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(bits));
        // SAFETY: Each load stays inside this block's 32 quantized weights.
        let quant = |offset| unsafe {
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                quants.as_ptr().add(offset).cast(),
            )))
        };
        let w0 = quant(0);
        let w1 = quant(8);
        let w2 = quant(16);
        let w3 = quant(24);
        for (input, sum) in inputs.iter_mut().zip(&mut sums) {
            if let Some(input) = input.next() {
                // SAFETY: Each load stays inside the 32 FP32 activations.
                let load = |offset| unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                let first = _mm256_add_ps(_mm256_mul_ps(w0, load(0)), _mm256_mul_ps(w1, load(8)));
                let last = _mm256_add_ps(_mm256_mul_ps(w2, load(16)), _mm256_mul_ps(w3, load(24)));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, _mm256_add_ps(first, last)));
            }
        }
    }
    sums.map(|sum| {
        let mut lanes = [0.0; 8];
        // SAFETY: The unaligned store writes exactly eight floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
        lanes.into_iter().sum()
    })
}

/// IQ4_NL rows use a byte shuffle to decode both halves. As in `q8_tile`, a
/// lane-wise reduction with the scale applied after the partial dot rounds
/// differently from the scalar oracle but is independent of tile width.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn iq4nl_tile<const TOKENS: usize>(row: &[u8], inputs: &[&[f32]; TOKENS]) -> [f32; TOKENS] {
    use std::arch::x86_64::*;

    // SAFETY: The unaligned load reads exactly the 16 table entries.
    let table = unsafe { _mm_loadu_si128(IQ4_NL_VALUES.as_ptr().cast()) };
    let nibble = _mm_set1_epi8(0x0F);
    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<32>().0.iter());
    for block in row.as_chunks::<18>().0 {
        let [lo, hi, packed @ ..] = block;
        let bits = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*lo, *hi])));
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(bits));
        // SAFETY: The unaligned load reads exactly the block's 16 packed bytes.
        let bytes = unsafe { _mm_loadu_si128(packed.as_ptr().cast()) };
        let low = _mm_shuffle_epi8(table, _mm_and_si128(bytes, nibble));
        let high = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble));
        let quant = |codes| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
        let w0 = quant(low);
        let w1 = quant(_mm_srli_si128(low, 8));
        let w2 = quant(high);
        let w3 = quant(_mm_srli_si128(high, 8));
        for (input, sum) in inputs.iter_mut().zip(&mut sums) {
            if let Some(input) = input.next() {
                // SAFETY: Each load stays inside the block's 32 FP32 activations.
                let load = |offset| unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                let first = _mm256_add_ps(_mm256_mul_ps(w0, load(0)), _mm256_mul_ps(w1, load(8)));
                let last = _mm256_add_ps(_mm256_mul_ps(w2, load(16)), _mm256_mul_ps(w3, load(24)));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, _mm256_add_ps(first, last)));
            }
        }
    }
    // SAFETY: AVX2 was detected by the caller.
    unsafe { lane_sums(sums, 1.0) }
}

// Only the packed fields differ among these formats. Decode each grid once,
// then reuse its exact FP32 weights for every token in the tile.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
macro_rules! iq_tile {
    ($tile:ident, $format:ident, $groups:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $tile<const TOKENS: usize>(
            row: &[u8],
            inputs: &[&[f32]; TOKENS],
        ) -> [f32; TOKENS] {
            use std::arch::x86_64::*;

            let mut sums = [_mm256_setzero_ps(); TOKENS];
            let mut inputs = inputs.map(|input| input.as_chunks::<8>().0.iter());
            let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
            let sign_bit = _mm256_set1_epi32(i32::MIN);
            let one = _mm256_set1_ps(1.0);
            for block in row.as_chunks::<{ super_blocks::$format.layout().1 }>().0 {
                super_blocks::$groups(block, |grid, signs, scale| {
                    let bytes = _mm_cvtsi64_si128(grid as i64);
                    let magnitude = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                    let signs = _mm256_sllv_epi32(_mm256_set1_epi32(i32::from(signs)), shifts);
                    let signs =
                        _mm256_or_ps(one, _mm256_castsi256_ps(_mm256_and_si256(signs, sign_bit)));
                    let weights =
                        _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(scale), magnitude), signs);
                    for (input, sum) in inputs.iter_mut().zip(&mut sums) {
                        if let Some(input) = input.next() {
                            // SAFETY: This chunk contains all eight FP32 activations.
                            let x = unsafe { _mm256_loadu_ps(input.as_ptr()) };
                            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weights, x));
                        }
                    }
                });
            }
            // SAFETY: The caller detected AVX2.
            unsafe { lane_sums(sums, 1.0) }
        }
    };
}

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
iq_tile!(iq2_xxs_tile, IQ2_XXS, iq2_xxs_groups);
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
iq_tile!(iq2_xs_tile, IQ2_XS, iq2_xs_groups);
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
iq_tile!(iq2_s_tile, IQ2_S, iq2_s_groups);
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
iq_tile!(iq3_xxs_tile, IQ3_XXS, iq3_xxs_groups);

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn q5_k_tile<const TOKENS: usize>(
    row: &[u8],
    inputs: &[&[f32]; TOKENS],
) -> Option<[f32; TOKENS]> {
    use std::arch::x86_64::*;

    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<8>().0.iter());
    let nibble = _mm256_set1_epi8(15);
    let one = _mm256_set1_epi8(1);
    for block in row.as_chunks::<176>().0 {
        let groups = super_blocks::q4_q5_k_groups(block)?;
        let (high, low) = block.get(16..)?.split_at_checked(32)?;
        let high = unsafe { _mm256_loadu_si256(high.as_ptr().cast()) };
        for (group, (scale, minimum)) in groups.into_iter().enumerate() {
            let pair = low.get(group / 2 * 32..group / 2 * 32 + 32)?;
            let pair = unsafe { _mm256_loadu_si256(pair.as_ptr().cast()) };
            let shift = _mm_cvtsi32_si128(4 * (group as i32 % 2));
            let low_bits = _mm256_and_si256(_mm256_srl_epi16(pair, shift), nibble);
            let high_bits =
                _mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(group as i32)), one);
            let codes = _mm256_or_si256(low_bits, _mm256_slli_epi16(high_bits, 4));
            let mut bytes = [0u8; 32];
            unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), codes) };
            let (scale, minimum) = (_mm256_set1_ps(scale), _mm256_set1_ps(minimum));
            for codes in bytes.as_chunks::<8>().0 {
                let codes = unsafe { _mm_loadl_epi64(codes.as_ptr().cast()) };
                let values = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes));
                let weights = _mm256_sub_ps(_mm256_mul_ps(scale, values), minimum);
                for (input, sum) in inputs.iter_mut().zip(&mut sums) {
                    if let Some(input) = input.next() {
                        let x = unsafe { _mm256_loadu_ps(input.as_ptr()) };
                        *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weights, x));
                    }
                }
            }
        }
    }
    Some(unsafe { lane_sums(sums, 1.0) })
}

/// Horizontal sum of each token's eight lanes, as in `q8_tile`.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn lane_sums<const TOKENS: usize>(
    sums: [std::arch::x86_64::__m256; TOKENS],
    factor: f32,
) -> [f32; TOKENS] {
    use std::arch::x86_64::*;
    sums.map(|sum| {
        let mut lanes = [0.0; 8];
        // SAFETY: The unaligned store writes exactly eight floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
        lanes.into_iter().sum::<f32>() * factor
    })
}

/// NVFP4 rows (see `Kind::Nv4`). A byte shuffle maps each nibble to `2 * E2M1`, which is
/// an integer in -12..=12, so the block dot runs on exact small integers in FP32 and the
/// block scale `E4M3 / 2` and the expert factor are applied afterwards. That rounds
/// differently from the oracle's per-weight decode but keeps the same order for every
/// tile size.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn nv4_tile<const TOKENS: usize>(row: &[u8], inputs: &[&[f32]; TOKENS]) -> [f32; TOKENS] {
    use std::arch::x86_64::*;

    let Some((factor, blocks)) = row.split_first_chunk::<4>() else {
        return [0.0; TOKENS];
    };
    let factor = f32::from_le_bytes(*factor);
    let table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let nibble = _mm_set1_epi8(0x0F);
    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<16>().0.iter());
    for block in blocks.as_chunks::<9>().0 {
        let [scale, packed @ ..] = block;
        let scale = _mm256_set1_ps(E4M3_HALF[usize::from(*scale)]);
        // SAFETY: The load reads exactly this block's eight packed bytes.
        let bytes = unsafe { _mm_loadl_epi64(packed.as_ptr().cast()) };
        let low = _mm_and_si128(bytes, nibble);
        let high = _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble);
        // Value 2k is the low nibble of byte k and value 2k + 1 its high nibble.
        let codes = _mm_shuffle_epi8(table, _mm_unpacklo_epi8(low, high));
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(codes, 8)));
        for (input, sum) in inputs.iter_mut().zip(&mut sums) {
            if let Some(input) = input.next() {
                // SAFETY: Each load stays inside the block's 16 FP32 activations.
                let load = |offset| unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                let block = _mm256_add_ps(_mm256_mul_ps(w0, load(0)), _mm256_mul_ps(w1, load(8)));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, block));
            }
        }
    }
    // SAFETY: AVX2 was detected by the caller.
    unsafe { lane_sums(sums, factor) }
}

/// `GgmlNv4` rows without the expert factor: the same block arithmetic and order as
/// `nv4_tile` (16 values per scale, low and high eight then summed), so equal weights
/// give bit-identical sums. Here the low nibbles of a sub-block's eight bytes are its
/// first eight values and the high nibbles the next eight, so no interleave is needed.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn ggml_nv4_tile<const TOKENS: usize>(
    row: &[u8],
    inputs: &[&[f32]; TOKENS],
) -> [f32; TOKENS] {
    use std::arch::x86_64::*;

    let table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let nibble = _mm_set1_epi8(0x0F);
    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<16>().0.iter());
    for block in row.as_chunks::<36>().0 {
        let (scales, packed) = block.split_at(4);
        for (scale, packed) in scales.iter().zip(packed.as_chunks::<8>().0) {
            let scale = _mm256_set1_ps(E4M3_HALF[usize::from(*scale)]);
            // SAFETY: The load reads exactly this sub-block's eight packed bytes.
            let bytes = unsafe { _mm_loadl_epi64(packed.as_ptr().cast()) };
            let low = _mm_shuffle_epi8(table, _mm_and_si128(bytes, nibble));
            let high = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble));
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low));
            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(high));
            for (input, sum) in inputs.iter_mut().zip(&mut sums) {
                if let Some(input) = input.next() {
                    // SAFETY: Each load stays inside the sub-block's 16 FP32 activations.
                    let load = |offset| unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                    let block =
                        _mm256_add_ps(_mm256_mul_ps(w0, load(0)), _mm256_mul_ps(w1, load(8)));
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, block));
                }
            }
        }
    }
    // SAFETY: AVX2 was detected by the caller.
    unsafe { lane_sums(sums, 1.0) }
}

/// MXFP8 rows (see `Kind::Mx8`). Moving an E4M3 byte's sign to bit 15 and its other
/// seven bits to bits 7..14 gives the FP16 encoding of `value / 256`, subnormals
/// included, so F16C converts eight values at a time. The factor 256 joins the E8M0
/// block scale.
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn mx8_tile<const TOKENS: usize>(row: &[u8], inputs: &[&[f32]; TOKENS]) -> [f32; TOKENS] {
    use std::arch::x86_64::*;

    let sign = _mm256_set1_epi16(0x80);
    let magnitude = _mm256_set1_epi16(0x7F);
    let mut sums = [_mm256_setzero_ps(); TOKENS];
    let mut inputs = inputs.map(|input| input.as_chunks::<32>().0.iter());
    for block in row.as_chunks::<33>().0 {
        let [scale, values @ ..] = block;
        let scale = _mm256_set1_ps(e8m0(*scale) * 256.0);
        let half = |offset: usize| {
            // SAFETY: The load reads 16 of this block's 32 value bytes.
            let bytes = unsafe { _mm_loadu_si128(values.as_ptr().add(offset).cast()) };
            let wide = _mm256_cvtepu8_epi16(bytes);
            let bits = _mm256_or_si256(
                _mm256_slli_epi16(_mm256_and_si256(wide, sign), 8),
                _mm256_slli_epi16(_mm256_and_si256(wide, magnitude), 7),
            );
            (
                _mm256_cvtph_ps(_mm256_castsi256_si128(bits)),
                _mm256_cvtph_ps(_mm256_extracti128_si256(bits, 1)),
            )
        };
        let (w0, w1) = half(0);
        let (w2, w3) = half(16);
        for (input, sum) in inputs.iter_mut().zip(&mut sums) {
            if let Some(input) = input.next() {
                // SAFETY: Each load stays inside the block's 32 FP32 activations.
                let load = |offset| unsafe { _mm256_loadu_ps(input.as_ptr().add(offset)) };
                let first = _mm256_add_ps(_mm256_mul_ps(w0, load(0)), _mm256_mul_ps(w1, load(8)));
                let last = _mm256_add_ps(_mm256_mul_ps(w2, load(16)), _mm256_mul_ps(w3, load(24)));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, _mm256_add_ps(first, last)));
            }
        }
    }
    // SAFETY: AVX2 was detected by the caller.
    unsafe { lane_sums(sums, 1.0) }
}

/// Rewrites checkpoint `Nv4` rows in the `GgmlNv4` layout, dropping the factor.
#[cfg(all(test, feature = "cuda", target_arch = "x86_64"))]
pub(crate) fn nv4_rows_to_ggml(rows: &[u8], width: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows.chunks_exact(4 + width / 16 * 9) {
        let blocks: Vec<&[u8; 9]> = row[4..].as_chunks::<9>().0.iter().collect();
        for group in blocks.as_chunks::<4>().0 {
            out.extend(group.iter().map(|block| block[0]));
            for block in group {
                let nibble = |value: usize| {
                    let byte = block[1 + value / 2];
                    if value.is_multiple_of(2) {
                        byte & 15
                    } else {
                        byte >> 4
                    }
                };
                out.extend((0..8).map(|j| nibble(j) | nibble(j + 8) << 4));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {

    use super::*;

    fn check_ggml_dequant(id: u32, fixture: &[u8]) {
        let kind = Kind::from_ggml(id).unwrap();
        let width = 2 * 256;
        let rows = 2;
        let mut tensor = Tensor::new(kind, &[width, rows], 0).unwrap();
        let packed_len = fixture.len() - width * rows * size_of::<f32>();
        let (packed, reference) = fixture.split_at(packed_len);
        tensor.locate(0, packed.len()).unwrap();
        assert_eq!(tensor.range(), 0..packed.len());
        assert!(Tensor::new(kind, &[width - 1], 0).is_err());

        let iq_tiles = matches!(kind, Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs);
        let input: Vec<_> = (0..width).map(|i| (i % 7) as f32 - 3.0).collect();
        let projected = tensor.matvec(packed, &input).unwrap();
        for (row, (reference, projected)) in reference
            .chunks_exact(width * size_of::<f32>())
            .zip(projected)
            .enumerate()
        {
            let values = tensor.row(packed, row).unwrap();
            assert_eq!(values.len(), width);
            let reference = reference.as_chunks::<4>().0;
            for (index, (&actual, &expected)) in values.iter().zip(reference).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    u32::from_le_bytes(expected),
                    "{kind:?} row {row}, value {index}"
                );
            }
            let products = || {
                reference
                    .iter()
                    .zip(&input)
                    .map(|(&weight, x)| f32::from_le_bytes(weight) * x)
            };
            let dot: f32 = if iq_tiles {
                (0..8)
                    .map(|lane| products().skip(lane).step_by(8).sum::<f32>())
                    .sum()
            } else {
                products().sum()
            };
            assert_eq!(projected.to_bits(), dot.to_bits(), "{kind:?} row {row}");
        }

        #[cfg(all(feature = "cuda", target_arch = "x86_64"))]
        if iq_tiles || matches!(kind, Kind::Q5K) {
            check_ggml_iq_tiles(tensor, packed, reference);
        }
    }

    #[cfg(all(feature = "cuda", target_arch = "x86_64"))]
    fn check_ggml_iq_tiles(tensor: Tensor, packed: &[u8], reference: &[u8]) {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        let experts = tensor.expert_rows(packed).unwrap();
        assert!(experts.avx2);

        let mut state = 0x2545_f491_u32;
        let inputs: [Vec<f32>; 8] = std::array::from_fn(|_| {
            (0..tensor.width)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state % 2001) as f32 / 1000.0 - 1.0
                })
                .collect()
        });
        let inputs = inputs.each_ref().map(Vec::as_slice);
        let factor = 0.37_f32;
        for (row, reference) in experts
            .rows(0..tensor.rows)
            .unwrap()
            .zip(reference.chunks_exact(tensor.width * size_of::<f32>()))
        {
            let singles = inputs.map(|input| {
                let mut single = [0.0];
                experts.dot(row, &[input], &mut single, factor);
                if !matches!(tensor.kind, Kind::Q5K) {
                    let oracle = tensor.dot_row(row, input, factor);
                    assert_eq!(single[0].to_bits(), oracle.to_bits());
                }
                let exact = reference
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(input)
                    .map(|(&weight, &x)| f64::from(f32::from_le_bytes(weight)) * f64::from(x))
                    .sum::<f64>()
                    * f64::from(factor);
                assert!(
                    (f64::from(single[0]) - exact).abs() <= 1e-5 * exact.abs(),
                    "{:?}: {} vs f64 dot {exact}",
                    tensor.kind,
                    single[0],
                );
                single[0].to_bits()
            });
            for tokens in 1..=8 {
                let mut tile = [0.0; 8];
                experts.dot(row, &inputs[..tokens], &mut tile[..tokens], factor);
                for (actual, single) in tile[..tokens].iter().zip(singles) {
                    assert_eq!(actual.to_bits(), single, "{tokens}-token tile");
                }
            }
        }
    }

    macro_rules! ggml_dequant_test {
        ($test:ident, $id:literal, $fixture:literal) => {
            #[test]
            fn $test() {
                check_ggml_dequant(
                    $id,
                    include_bytes!(concat!("../tests/fixtures/ggml-dequant/", $fixture, ".bin")),
                );
            }
        };
    }

    ggml_dequant_test!(ggml_dequant_q3_k, 11, "q3_k");
    ggml_dequant_test!(ggml_dequant_q4_k, 12, "q4_k");
    ggml_dequant_test!(ggml_dequant_q5_k, 13, "q5_k");
    ggml_dequant_test!(ggml_dequant_q6_k, 14, "q6_k");
    ggml_dequant_test!(ggml_dequant_iq2_xxs, 16, "iq2_xxs");
    ggml_dequant_test!(ggml_dequant_iq4_xs, 23, "iq4_xs");
    ggml_dequant_test!(ggml_dequant_iq2_xs, 17, "iq2_xs");
    ggml_dequant_test!(ggml_dequant_iq3_xxs, 18, "iq3_xxs");
    ggml_dequant_test!(ggml_dequant_iq3_s, 21, "iq3_s");
    ggml_dequant_test!(ggml_dequant_iq2_s, 22, "iq2_s");
    ggml_dequant_test!(ggml_dequant_iq1_s, 19, "iq1_s");
    ggml_dequant_test!(ggml_dequant_mxfp4, 39, "mxfp4");
    ggml_dequant_test!(ggml_dequant_q2_0, 42, "q2_0");

    #[test]
    fn q8_has_signed_values_and_per_block_scale() {
        let mut bytes = Vec::new();
        for (scale, quant) in [(0.5, -4i8), (2.0, 3)] {
            bytes.extend(f16::from_f32(scale).to_le_bytes());
            bytes.extend([quant as u8; 32]);
        }
        let tensor = Tensor::new(Kind::Q8, &[64], 0).unwrap();
        assert_eq!(
            tensor.row(&bytes, 0).unwrap(),
            [[-2.; 32], [6.; 32]].concat()
        );
        assert_eq!(tensor.matvec(&bytes, &[1.; 64]).unwrap(), [128.]);
        assert!(Tensor::new(Kind::Q8, &[33], 0).is_err());
        assert!(tensor.matvec(&bytes[..67], &[1.; 64]).is_err());
    }

    #[test]
    fn iq4nl_decodes_both_nibbles_in_value_order() {
        let kind = Kind::from_ggml(20).unwrap();
        let tensor = Tensor::new(kind, &[64], 0).unwrap();
        assert!(matches!(kind, Kind::Iq4Nl));
        assert_eq!(tensor.range(), 0..36);
        assert!(Tensor::new(kind, &[33], 0).is_err());

        // The low nibbles ascend and the high nibbles descend in each block.
        let packed = [
            0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d,
            0x1e, 0x0f,
        ];
        let reference = [
            -127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89.,
            113.,
        ];
        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for (scale, bits) in [(0.5, 0x3800u16), (-1.5, 0xbe00)] {
            bytes.extend(bits.to_le_bytes());
            bytes.extend(packed);
            expected.extend(
                reference
                    .iter()
                    .chain(reference.iter().rev())
                    .map(|x| scale * x),
            );
        }
        assert_eq!(tensor.row(&bytes, 0).unwrap(), expected);
        let input: [f32; 64] = std::array::from_fn(|i| (i as f32 - 30.0) / 19.0);
        let dot = expected
            .as_chunks::<32>()
            .0
            .iter()
            .zip(input.as_chunks::<32>().0)
            .map(|(weights, x)| weights.iter().zip(x).map(|(w, x)| w * x).sum::<f32>())
            .sum::<f32>();
        assert_eq!(tensor.dot_row(&bytes, &input, 1.0).to_bits(), dot.to_bits());
    }

    #[test]
    fn native_formats_decode_exactly() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x08), 0.015625);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert_eq!(e4m3(0x7E), 448.0);
        assert_eq!(e4m3(0xB8), -1.0);
        assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(0), 2f32.powi(-127));

        // NVFP4: factor 0.75, then one block with scale 2.0 (0x40). The low nibble is the
        // even value: byte 0x71 holds 0.5 (code 1), then 6.0 (code 7).
        let mut row = 0.75f32.to_le_bytes().to_vec();
        row.push(0x40);
        // 0x8F: -6.0 then -0.0. 0x2A: code 10 (-1.0) then code 2 (1.0).
        row.extend([0x71, 0x8F, 0, 0, 0, 0, 0, 0x2A]);
        let tensor = Tensor::new(Kind::Nv4, &[16], 0).unwrap();
        let values = tensor.row(&row, 0).unwrap();
        let expected = [
            0.5, 6.0, -6.0, -0.0, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1.0, 1.0,
        ];
        let expected: Vec<f32> = expected.iter().map(|x| (x * 2.0) * 0.75).collect();
        assert_eq!(values, expected);
        assert_eq!(
            tensor.matvec(&row, &[1.0; 16]).unwrap(),
            [expected.iter().sum::<f32>()]
        );

        // MXFP8: scale 2^1 (byte 128) applied to E4M3 values.
        let mut row = vec![128];
        row.extend([0x38; 16]);
        row.extend([0xB8; 16]);
        let tensor = Tensor::new(Kind::Mx8, &[32], 0).unwrap();
        assert_eq!(
            tensor.row(&row, 0).unwrap(),
            [[2.0; 16], [-2.0; 16]].concat()
        );
    }

    #[cfg(all(feature = "cuda", target_arch = "x86_64"))]
    #[test]
    fn native_avx2_tiles_match_the_oracle_and_each_other() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        let width = 128;
        let rows = 3;
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let inputs: Vec<Vec<f32>> = (0..8)
            .map(|_| {
                (0..width)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect()
            })
            .collect();
        let nv4: Vec<u8> = (0..rows)
            .flat_map(|_| {
                let mut row = 0.37f32.to_le_bytes().to_vec();
                for _ in 0..width / 16 {
                    row.push(0x30 + (next() % 16) as u8);
                    row.extend((0..8).map(|_| next() as u8));
                }
                row
            })
            .collect();
        let mx8: Vec<u8> = (0..rows)
            .flat_map(|_| {
                let mut row = Vec::new();
                for _ in 0..width / 32 {
                    row.push(120 + (next() % 8) as u8);
                    row.extend((0..32).map(|_| {
                        let byte = next() as u8;
                        if byte & 0x7F == 0x7F { byte ^ 1 } else { byte }
                    }));
                }
                row
            })
            .collect();
        for (kind, bytes) in [(Kind::Nv4, nv4), (Kind::Mx8, mx8)] {
            let tensor = Tensor::new(kind, &[width, rows], 0).unwrap();
            let experts = tensor.expert_rows(&bytes).unwrap();
            let all: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
            for row in experts.rows(0..rows).unwrap() {
                let mut batched = [0.0; 8];
                experts.dot(row, &all, &mut batched, 1.0);
                for (input, batched) in all.iter().zip(batched) {
                    let mut single = [0.0];
                    experts.dot(row, &[input], &mut single, 1.0);
                    assert_eq!(
                        single[0].to_bits(),
                        batched.to_bits(),
                        "{kind:?} tile sizes differ"
                    );
                    let oracle = tensor.dot_row(row, input, 1.0);
                    assert!(
                        (batched - oracle).abs() <= 1e-5 * oracle.abs().max(1.0),
                        "{kind:?}: {batched} vs oracle {oracle}"
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "cuda", target_arch = "x86_64"))]
    #[test]
    fn iq4nl_avx2_tile_matches_oracle_at_every_width() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        let (width, rows) = (128, 3);
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut bytes = Vec::new();
        for i in 0..rows * width / 32 {
            let scale = (if i % 2 == 0 { 1.0 } else { -1.0 }) * (next() % 31 + 1) as f32 / 2048.0;
            bytes.extend(f16::from_f32(scale).to_le_bytes());
            bytes.extend((0..16).map(|_| next() as u8));
        }
        let inputs: Vec<Vec<f32>> = (0..8)
            .map(|_| {
                (0..width)
                    .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                    .collect()
            })
            .collect();
        let inputs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let tensor = Tensor::new(Kind::Iq4Nl, &[width, rows], 0).unwrap();
        let experts = tensor.expert_rows(&bytes).unwrap();
        assert!(experts.avx2);
        for row in experts.rows(0..rows).unwrap() {
            let singles: Vec<_> = inputs
                .iter()
                .map(|&input| {
                    let mut output = [0.0];
                    experts.dot(row, &[input], &mut output, 1.0);
                    output[0].to_bits()
                })
                .collect();
            for tokens in 1..=8 {
                let mut tile = [0.0; 8];
                let tile = &mut tile[..tokens];
                experts.dot(row, &inputs[..tokens], tile, 1.0);
                for ((&actual, &input), &single) in tile.iter().zip(&inputs).zip(&singles) {
                    assert_eq!(actual.to_bits(), single, "{tokens}-token tile");
                    let oracle = tensor.dot_row(row, input, 1.0);
                    assert!(
                        (actual - oracle).abs() <= 1e-5 * oracle.abs().max(1.0),
                        "{tokens}-token tile: {actual} vs oracle {oracle}"
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "cuda", target_arch = "x86_64"))]
    #[test]
    fn ggml_nvfp4_matches_checkpoint_nvfp4_bit_for_bit() {
        let (width, rows, factor) = (128, 3, 0.37f32);
        let mut state = 0x1234_5678_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let nv4: Vec<u8> = (0..rows)
            .flat_map(|_| {
                let mut row = factor.to_le_bytes().to_vec();
                for _ in 0..width / 16 {
                    row.push(0x30 + (next() % 16) as u8);
                    row.extend((0..8).map(|_| next() as u8));
                }
                row
            })
            .collect();
        // The same rows in the GGML layout, then one factor (one expert).
        let mut ggml = nv4_rows_to_ggml(&nv4, width);
        let scale_offset = ggml.len();
        ggml.extend(factor.to_le_bytes());
        let checkpoint = Tensor::new(Kind::Nv4, &[width, rows], 0).unwrap();
        let scale = Tensor::new(Kind::F32, &[1], scale_offset).unwrap();
        let tensor = Tensor::new(Kind::GgmlNv4, &[width, rows], 0)
            .unwrap()
            .with_factors(scale, 1)
            .unwrap();
        let input: Vec<f32> = (0..width)
            .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(
            bits(tensor.values(&ggml).unwrap()),
            bits(checkpoint.values(&nv4).unwrap())
        );
        assert_eq!(
            bits(tensor.matvec(&ggml, &input).unwrap()),
            bits(checkpoint.matvec(&nv4, &input).unwrap())
        );
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            let (ours, theirs) = (
                tensor.expert_rows(&ggml).unwrap(),
                checkpoint.expert_rows(&nv4).unwrap(),
            );
            let factor = ours.factor(0).unwrap();
            for (left, right) in ours
                .rows(0..rows)
                .unwrap()
                .zip(theirs.rows(0..rows).unwrap())
            {
                let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
                let inputs = [input.as_slice(); 3];
                ours.dot(left, &inputs, &mut a, factor);
                theirs.dot(right, &inputs, &mut b, 1.0);
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn scalar_formats_are_read_as_little_endian() {
        let values = [0.5_f32, -2.0];
        let formats = [
            (Kind::F32, values.map(f32::to_le_bytes).concat()),
            (
                Kind::F16,
                values
                    .map(|value| f16::from_f32(value).to_le_bytes())
                    .concat(),
            ),
            (
                Kind::BF16,
                values
                    .map(|value| bf16::from_f32(value).to_le_bytes())
                    .concat(),
            ),
        ];
        for (kind, bytes) in formats {
            let tensor = Tensor::new(kind, &[2], 0).unwrap();
            assert_eq!(tensor.row(&bytes, 0).unwrap(), values);
            assert_eq!(tensor.matvec(&bytes, &[2., 3.]).unwrap(), [-5.]);
        }
    }
}
