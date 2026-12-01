//! CPU decoders for the 256-value GGML blocks. Field order follows
//! `ggml-common.h`; FP32 arithmetic follows `dequantize_row_*` in `ggml-quants.c`.

use half::f16;

use super::{Kind, iq_grids::*};

const VALUES: usize = 256;
const IQ1S_DELTA: f32 = 0.125;
type Decode = fn(&[u8]) -> Option<[f32; VALUES]>;

pub(super) struct Format {
    bytes: usize,
    decode: Decode,
}

impl Format {
    const fn new(bytes: usize, decode: Decode) -> Self {
        Self { bytes, decode }
    }

    pub(super) const fn layout(self) -> (usize, usize, usize) {
        (VALUES, self.bytes, 0)
    }
}

pub(super) const Q3_K: Format = Format::new(110, q3_k);
pub(super) const Q4_K: Format = Format::new(144, |block| q4_q5_k(block, 0));
pub(super) const Q5_K: Format = Format::new(176, |block| q4_q5_k(block, 32));
pub(super) const Q6_K: Format = Format::new(210, q6_k);
pub(super) const IQ2_XXS: Format = Format::new(66, iq2_xxs);
pub(super) const IQ2_XS: Format = Format::new(74, iq2_xs);
pub(super) const IQ3_XXS: Format = Format::new(98, iq3_xxs);
pub(super) const IQ3_S: Format = Format::new(110, iq3_s);
pub(super) const IQ2_S: Format = Format::new(82, iq2_s);
pub(super) const IQ4_XS: Format = Format::new(136, iq4_xs);
pub(super) const IQ1_S: Format = Format::new(50, iq1_s);

pub(super) fn weights(kind: Kind, row: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let format = match kind {
        Kind::Q3K => Some(Q3_K),
        Kind::Q4K => Some(Q4_K),
        Kind::Q5K => Some(Q5_K),
        Kind::Q6K => Some(Q6_K),
        Kind::Iq2Xxs => Some(IQ2_XXS),
        Kind::Iq2Xs => Some(IQ2_XS),
        Kind::Iq3Xxs => Some(IQ3_XXS),
        Kind::Iq3S => Some(IQ3_S),
        Kind::Iq2S => Some(IQ2_S),
        Kind::Iq1S => Some(IQ1_S),
        Kind::Iq4Xs => Some(IQ4_XS),
        _ => None,
    };
    // The row width and byte count have already been validated with the same layout.
    format
        .into_iter()
        .flat_map(move |format| row.chunks_exact(format.bytes).filter_map(format.decode))
        .flatten()
}

fn at<T: Copy + Default>(values: &[T], index: usize) -> T {
    // Indices come from fixed-size block loops or masked codebook indices.
    values.get(index).copied().unwrap_or_default()
}

fn half_scale(word: &[u8; 2]) -> f32 {
    f16::from_le_bytes(*word).to_f32()
}

fn q3_k(block: &[u8]) -> Option<[f32; VALUES]> {
    let (high, block) = block.split_first_chunk::<32>()?;
    let (low, block) = block.split_first_chunk::<64>()?;
    let (scales_low, block) = block.split_first_chunk::<8>()?;
    let (scales_high, d) = block.split_first_chunk::<4>()?;
    let d = half_scale(d.try_into().ok()?);
    Some(std::array::from_fn(|index| {
        let group = index / 16;
        let lo = (at(scales_low, group % 8) >> (4 * (group / 8))) & 15;
        let hi = (at(scales_high, group % 4) >> (2 * (group / 4))) & 3;
        let scale = d * f32::from(i16::from(lo | hi << 4) - 32);

        let lane = index % 32;
        let plane = index / 32;
        let quant = (at(low, 32 * (plane / 4) + lane) >> (2 * (plane % 4))) & 3;
        let offset = if at(high, lane) & (1 << plane) == 0 {
            4
        } else {
            0
        };
        scale * f32::from(i16::from(quant) - offset)
    }))
}

pub(super) fn q4_q5_k_groups(block: &[u8]) -> Option<[(f32, f32); 8]> {
    let (d, block) = block.split_first_chunk::<2>()?;
    let (min, block) = block.split_first_chunk::<2>()?;
    let scales = block.first_chunk::<12>()?;
    let (d, min) = (half_scale(d), half_scale(min));
    Some(std::array::from_fn(|group| {
        // The first four scale/min pairs store six low bits each. The next
        // four use the remaining two bits plus the nibbles in the last bytes.
        let (scale_code, min_code) = if group < 4 {
            (at(scales, group) & 63, at(scales, group + 4) & 63)
        } else {
            let packed = at(scales, group + 4);
            (
                (packed & 15) | (at(scales, group - 4) >> 6) << 4,
                (packed >> 4) | (at(scales, group) >> 6) << 4,
            )
        };
        (d * f32::from(scale_code), min * f32::from(min_code))
    }))
}

fn q4_q5_k(block: &[u8], high_bytes: usize) -> Option<[f32; VALUES]> {
    let groups = q4_q5_k_groups(block)?;
    let (high, low) = block.get(16..)?.split_at_checked(high_bytes)?;

    let mut values = [0.0; VALUES];
    for ((group, out), (scale, minimum)) in values
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .enumerate()
        .zip(groups)
    {
        for (lane, out) in out.iter_mut().enumerate() {
            let packed = at(low, (group / 2) * 32 + lane);
            let low_bits = (packed >> (4 * (group % 2))) & 15;
            // Q4_K has no high-bit field, so it contributes zero.
            let high_bit = ((at(high, lane) >> group) & 1) << 4;
            *out = scale * f32::from(low_bits | high_bit) - minimum;
        }
    }
    Some(values)
}

fn q6_k(block: &[u8]) -> Option<[f32; VALUES]> {
    let (low, block) = block.split_first_chunk::<128>()?;
    let (high, block) = block.split_first_chunk::<64>()?;
    let (scales, d) = block.split_first_chunk::<16>()?;
    let d = half_scale(d.try_into().ok()?);
    Some(std::array::from_fn(|index| {
        let half = index / 128;
        let plane = (index % 128) / 32;
        let low_bits = (at(low, half * 64 + index % 64) >> (4 * (plane / 2))) & 15;
        let high_bits = (at(high, half * 32 + index % 32) >> (2 * plane)) & 3;
        let scale = d * f32::from(at(scales, index / 16) as i8);
        scale * f32::from(i16::from(low_bits | high_bits << 4) - 32)
    }))
}

fn signed_grid(out: &mut [f32; 8], grid: u64, signs: u8, scale: f32) {
    for ((out, magnitude), mask) in out.iter_mut().zip(grid.to_le_bytes()).zip(KMASK_IQ2XS) {
        let sign = if signs & mask != 0 { -1.0 } else { 1.0 };
        *out = scale * f32::from(magnitude) * sign;
    }
}

fn grid_pair(first: u32, second: u32) -> u64 {
    u64::from(first) | (u64::from(second) << 32)
}

fn packed_signs(word: u32, group: usize) -> u8 {
    at(&KSIGNS_IQ2XS, ((word >> (7 * group)) & 127) as usize)
}

fn scale_nibble(byte: u8, group: usize) -> f32 {
    f32::from((byte >> (4 * group)) & 15)
}

// The scalar decoder and AVX2 tiles read the same grid, sign and scale for
// every eight-weight group. Keep the packed field interpretation here.
#[inline]
pub(super) fn iq2_xxs_groups(block: &[u8; 66], mut group: impl FnMut(u64, u8, f32)) {
    let [lo, hi, quants @ ..] = block;
    let d = half_scale(&[*lo, *hi]);
    for packed in quants.as_chunks::<8>().0 {
        let [g0, g1, g2, g3, b0, b1, b2, b3] = *packed;
        let word = u32::from_le_bytes([b0, b1, b2, b3]);
        let scale = d * (0.5 + (word >> 28) as f32) * 0.25;
        for (index_in_chunk, index) in [g0, g1, g2, g3].into_iter().enumerate() {
            group(
                at(&IQ2XXS_GRID, usize::from(index)),
                packed_signs(word, index_in_chunk),
                scale,
            );
        }
    }
}

#[inline]
pub(super) fn iq2_xs_groups(block: &[u8; 74], mut group: impl FnMut(u64, u8, f32)) {
    let [lo, hi, packed @ ..] = block;
    let (quants, scales) = packed.split_at(64);
    let d = half_scale(&[*lo, *hi]);
    for (&scales, quants) in scales.iter().zip(quants.as_chunks::<8>().0) {
        for (sub, quants) in quants.as_chunks::<4>().0.iter().enumerate() {
            let scale = d * (0.5 + scale_nibble(scales, sub)) * 0.25;
            for &packed in quants.as_chunks::<2>().0 {
                let code = u16::from_le_bytes(packed);
                group(
                    at(&IQ2XS_GRID, usize::from(code & 511)),
                    at(&KSIGNS_IQ2XS, usize::from(code >> 9)),
                    scale,
                );
            }
        }
    }
}

#[inline]
pub(super) fn iq2_s_groups(block: &[u8; 82], mut group: impl FnMut(u64, u8, f32)) {
    let [lo, hi, packed @ ..] = block;
    let (low, packed) = packed.split_at(32);
    let (signs, packed) = packed.split_at(32);
    let (high, scales) = packed.split_at(8);
    let d = half_scale(&[*lo, *hi]);
    for (((&high, &scales), low), signs) in high
        .iter()
        .zip(scales)
        .zip(low.as_chunks::<4>().0)
        .zip(signs.as_chunks::<4>().0)
    {
        for (index_in_chunk, (&low, &signs)) in low.iter().zip(signs).enumerate() {
            let high = (high >> (2 * index_in_chunk)) & 3;
            let index = usize::from(low) | (usize::from(high) << 8);
            let scale = d * (0.5 + scale_nibble(scales, index_in_chunk / 2)) * 0.25;
            group(at(&IQ2S_GRID, index), signs, scale);
        }
    }
}

#[inline]
pub(super) fn iq3_xxs_groups(block: &[u8; 98], mut group: impl FnMut(u64, u8, f32)) {
    let [lo, hi, packed @ ..] = block;
    let (quants, scales_and_signs) = packed.split_at(64);
    let d = half_scale(&[*lo, *hi]);
    for (quants, &packed) in quants
        .as_chunks::<8>()
        .0
        .iter()
        .zip(scales_and_signs.as_chunks::<4>().0)
    {
        let word = u32::from_le_bytes(packed);
        let scale = d * (0.5 + (word >> 28) as f32) * 0.5;
        for (index_in_chunk, &[first, second]) in quants.as_chunks::<2>().0.iter().enumerate() {
            let first = at(&IQ3XXS_GRID, usize::from(first));
            let second = at(&IQ3XXS_GRID, usize::from(second));
            group(
                grid_pair(first, second),
                packed_signs(word, index_in_chunk),
                scale,
            );
        }
    }
}

fn write_iq_groups(values: &mut [f32; VALUES]) -> impl FnMut(u64, u8, f32) + '_ {
    let mut outputs = values.as_chunks_mut::<8>().0.iter_mut();
    move |grid, signs, scale| {
        if let Some(out) = outputs.next() {
            signed_grid(out, grid, signs, scale);
        }
    }
}

fn iq4_xs(block: &[u8]) -> Option<[f32; VALUES]> {
    let (d, block) = block.split_first_chunk::<2>()?;
    let (scales_high, block) = block.split_first_chunk::<2>()?;
    let (scales_low, quants) = block.split_first_chunk::<4>()?;
    let d = half_scale(d);
    let scales_high = u16::from_le_bytes(*scales_high);
    let mut values = [0.0; VALUES];
    for (group, out) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let low = (at(scales_low, group / 2) >> (4 * (group % 2))) & 15;
        let high = ((scales_high >> (2 * group)) & 3) as u8;
        let scale = d * f32::from(i16::from(low | high << 4) - 32);
        for lane in 0..16 {
            let packed = at(quants, group * 16 + lane);
            let value = |nibble: u8| f32::from(at(&super::IQ4_NL_VALUES, usize::from(nibble)));
            if let Some(out) = out.get_mut(lane) {
                *out = scale * value(packed & 15);
            }
            if let Some(out) = out.get_mut(lane + 16) {
                *out = scale * value(packed >> 4);
            }
        }
    }
    Some(values)
}

fn iq1_s(block: &[u8]) -> Option<[f32; VALUES]> {
    let (d, block) = block.split_first_chunk::<2>()?;
    let (quants, high) = block.split_at_checked(32)?;
    let d = half_scale(d);
    let mut values = [0.0; VALUES];
    for (group, (word, out)) in high
        .as_chunks::<2>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<32>().0.iter_mut())
        .enumerate()
    {
        let qh = u16::from_le_bytes(*word);
        let scale = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for (sub, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let code = usize::from(at(quants, 4 * group + sub))
                | (usize::from((qh >> (3 * sub)) & 7) << 8);
            let grid = at(&IQ1S_GRID, code);
            for (value, byte) in out.iter_mut().zip(grid.to_le_bytes()) {
                *value = scale * (f32::from(byte as i8) + delta);
            }
        }
    }
    Some(values)
}

fn iq2_xxs(block: &[u8]) -> Option<[f32; VALUES]> {
    let mut values = [0.0; VALUES];
    iq2_xxs_groups(block.try_into().ok()?, write_iq_groups(&mut values));
    Some(values)
}

fn iq2_xs(block: &[u8]) -> Option<[f32; VALUES]> {
    let mut values = [0.0; VALUES];
    iq2_xs_groups(block.try_into().ok()?, write_iq_groups(&mut values));
    Some(values)
}

fn iq2_s(block: &[u8]) -> Option<[f32; VALUES]> {
    let mut values = [0.0; VALUES];
    iq2_s_groups(block.try_into().ok()?, write_iq_groups(&mut values));
    Some(values)
}

fn iq3_xxs(block: &[u8]) -> Option<[f32; VALUES]> {
    let mut values = [0.0; VALUES];
    iq3_xxs_groups(block.try_into().ok()?, write_iq_groups(&mut values));
    Some(values)
}

fn iq3_s(block: &[u8]) -> Option<[f32; VALUES]> {
    let (d, block) = block.split_first_chunk::<2>()?;
    let (low, block) = block.split_first_chunk::<64>()?;
    let (high, block) = block.split_first_chunk::<8>()?;
    let (signs, scales) = block.split_first_chunk::<32>()?;
    let d = half_scale(d);
    let mut values = [0.0; VALUES];
    for (group, ((out, &[first, second]), &signs)) in values
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(low.as_chunks::<2>().0)
        .zip(signs)
        .enumerate()
    {
        let high_bits = at(high, group / 4) >> (2 * (group % 4));
        let first = usize::from(first) | (usize::from(high_bits & 1) << 8);
        let second = usize::from(second) | (usize::from(high_bits & 2) << 7);
        let scale = d * (1.0 + 2.0 * scale_nibble(at(scales, group / 8), (group / 4) % 2));
        signed_grid(
            out,
            grid_pair(at(&IQ3S_GRID, first), at(&IQ3S_GRID, second)),
            signs,
            scale,
        );
    }
    Some(values)
}
