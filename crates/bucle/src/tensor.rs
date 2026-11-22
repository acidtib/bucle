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

    fn layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q8 => (32, 34),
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
        let (block, size) = kind.layout();
        ensure!(
            width.is_multiple_of(block),
            "tensor row is not block aligned"
        );
        let row_bytes = (width / block).checked_mul(size).context("row too large")?;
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
    pub fn expert_project(self, map: &[u8], input: &[f32], rows: Range<usize>) -> Result<Vec<f32>> {
        #[cfg(target_arch = "x86_64")]
        if matches!(self.kind, Kind::Q8)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("f16c")
        {
            let bytes = self.row_bytes(map, rows)?;
            return Ok(bytes
                .par_chunks_exact(self.row_bytes)
                .with_min_len(32)
                // SAFETY: AVX2 and F16C were detected and the tensor is block aligned.
                .map(|row| unsafe { q8_avx2(row, input) })
                .collect());
        }
        self.project(map, input, rows)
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
        }
    }
}

#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
fn q8_avx2(row: &[u8], input: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut sum = 0.0;
    for (block, x) in row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let [low, high, quants @ ..] = block;
        let bits = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes([*low, *high])));
        let scale = _mm_cvtss_f32(_mm_cvtph_ps(bits));
        let mut lanes = _mm256_setzero_ps();
        for (quants, values) in quants.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
            // SAFETY: Both unaligned loads read exactly one eight-element chunk.
            unsafe {
                let q = _mm_loadl_epi64(quants.as_ptr().cast());
                let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                lanes = _mm256_add_ps(lanes, _mm256_mul_ps(q, _mm256_loadu_ps(values.as_ptr())));
            }
        }
        let mut products = [0.0; 8];
        // SAFETY: The unaligned store writes exactly eight floats.
        unsafe { _mm256_storeu_ps(products.as_mut_ptr(), lanes) };
        // Keep the oracle's block scaling and accumulation order. Only the
        // 32 products within each block are regrouped into SIMD lanes.
        sum += scale * products.into_iter().sum::<f32>();
    }
    sum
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
