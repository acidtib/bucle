use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    F32,
    F16,
    BF16,
    Q8,
    /// Native NVFP4, converted by `native.rs`: each row starts with the expert's FP32
    /// factor `amax / outer_scale_denominator`, then 9-byte blocks of one E4M3 scale and
    /// 16 E2M1 values packed two per byte, low nibble first.
    Nv4,
    /// Native MXFP8, converted by `native.rs`: 33-byte blocks of one E8M0 scale and 32
    /// E4M3 values.
    Mx8,
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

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

impl Kind {
    pub fn from_ggml(kind: u32) -> Result<Self> {
        match kind {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8),
            30 => Ok(Self::BF16),
            _ => bail!("unsupported GGML tensor type {kind}"),
        }
    }

    /// Values per block, bytes per block, and bytes of per-row header.
    fn layout(self) -> (usize, usize, usize) {
        match self {
            Self::F32 => (1, 4, 0),
            Self::F16 | Self::BF16 => (1, 2, 0),
            Self::Q8 => (32, 34, 0),
            Self::Nv4 => (16, 9, 4),
            Self::Mx8 => (32, 33, 0),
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
}

impl Tensor {
    pub fn rows(self) -> usize {
        self.rows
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
        })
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
            Kind::Nv4 | Kind::Mx8 => values.extend(native_weights(self.kind, bytes)),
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
        let bytes = self.row_bytes(map, rows)?;
        let dot = |row: &[u8]| self.dot_row(row, input);
        Ok(if bytes.len() >= 1 << 18 {
            bytes
                .par_chunks_exact(self.row_bytes)
                .with_min_len(32)
                .map(dot)
                .collect()
        } else {
            bytes.chunks_exact(self.row_bytes).map(dot).collect()
        })
    }

    #[cfg(feature = "cuda")]
    pub fn expert_bytes(self, map: &[u8], expert: usize, rows: usize) -> Result<&[u8]> {
        self.row_bytes(map, expert * rows..(expert + 1) * rows)
    }

    #[cfg(feature = "cuda")]
    pub fn expert_rows(self, map: &[u8]) -> Result<ExpertRows<'_>> {
        Ok(ExpertRows {
            tensor: self,
            bytes: self.row_bytes(map, 0..self.rows)?,
            #[cfg(target_arch = "x86_64")]
            avx2: matches!(self.kind, Kind::Q8 | Kind::Nv4 | Kind::Mx8)
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("f16c"),
        })
    }

    fn dot_row(self, row: &[u8], input: &[f32]) -> f32 {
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
            // Each weight is decoded exactly as the reference converter does, then the
            // dot is the same sequential FP32 sum as for F32 rows.
            Kind::Nv4 | Kind::Mx8 => native_weights(self.kind, row)
                .zip(input)
                .map(|(weight, x)| weight * x)
                .sum(),
        }
    }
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

    pub fn dot(&self, row: &[u8], inputs: &[&[f32]], output: &mut [f32]) {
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
                                    Kind::Nv4 => nv4_tile(row, inputs),
                                    Kind::Mx8 => mx8_tile(row, inputs),
                                    _ => q8_tile(row, inputs),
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
            *dest = self.tensor.dot_row(row, input);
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

#[cfg(test)]
mod tests {

    use super::*;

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
                experts.dot(row, &all, &mut batched);
                for (input, batched) in all.iter().zip(batched) {
                    let mut single = [0.0];
                    experts.dot(row, &[input], &mut single);
                    assert_eq!(
                        single[0].to_bits(),
                        batched.to_bits(),
                        "{kind:?} tile sizes differ"
                    );
                    let oracle = tensor.dot_row(row, input);
                    assert!(
                        (batched - oracle).abs() <= 1e-5 * oracle.abs().max(1.0),
                        "{kind:?}: {batched} vs oracle {oracle}"
                    );
                }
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
