use rayon::prelude::*;

use super::{
    CHANNELS, HEAD_WIDTH, NORM_EPSILON, PATCH, PATCH_WIDTH, POSITION_EDGE, Pixels, Projector,
    WIDTH,
    weights::{Linear, Norm, PANEL_WIDTH},
};

const ROPE_THETA: f32 = 10000.0;

#[cfg_attr(not(windows), link(name = "m"))]
unsafe extern "C" {
    fn erff(value: f32) -> f32;
}

impl Projector {
    pub fn encode(&self, pixels: &Pixels) -> Vec<f32> {
        let patch_columns = pixels.width() / PATCH;
        let patch_rows = pixels.height() / PATCH;
        let patch_inputs = patchify(pixels, patch_columns, patch_rows);
        let mut patches = self.patch.apply(&patch_inputs);
        drop(patch_inputs);
        add_positions(
            &self.positions,
            &mut patches,
            POSITION_EDGE,
            patch_columns,
            patch_rows,
            WIDTH,
        );

        let mut hidden = Vec::with_capacity(patches.len() + WIDTH);
        hidden.extend(
            self.class_embedding
                .iter()
                .zip(&self.class_position)
                .map(|(embedding, position)| embedding + position),
        );
        hidden.append(&mut patches);
        self.pre_norm.apply(&mut hidden);
        let rope = rope_cache(patch_columns, patch_rows, HEAD_WIDTH);

        for block in &self.blocks {
            let mut normalized = hidden.clone();
            block.norm1.apply(&mut normalized);
            let mut query = block.query.apply(&normalized);
            let mut key = block.key.apply(&normalized);
            let value = block.value.apply(&normalized);
            apply_rope(&mut query, &rope, WIDTH, HEAD_WIDTH);
            apply_rope(&mut key, &rope, WIDTH, HEAD_WIDTH);
            let attended = attention(&query, &key, &value);
            let projected = block.attention_out.apply(&attended);
            add_scaled_residual(&mut hidden, &projected, &block.scale1);

            normalized.copy_from_slice(&hidden);
            block.norm2.apply(&mut normalized);
            let mut expanded = block.ffn_up.apply(&normalized);
            gelu(&mut expanded);
            let contracted = block.ffn_down.apply(&expanded);
            add_scaled_residual(&mut hidden, &contracted, &block.scale2);
        }

        let patch_embeddings = hidden
            .split_at_checked(WIDTH)
            .map_or(&[][..], |(_, patches)| patches);
        let merged = merge_patches(patch_embeddings, patch_columns, WIDTH);
        let mut projected = self.projector_up.apply(&merged);
        gelu(&mut projected);
        self.projector_down.apply(&projected)
    }
}

pub(crate) fn patchify(pixels: &Pixels, columns: usize, rows: usize) -> Vec<f32> {
    let mut result = vec![0.0; columns * rows * PATCH_WIDTH];
    let stride = pixels.width() * CHANNELS;
    result
        .par_chunks_exact_mut(PATCH_WIDTH)
        .enumerate()
        .for_each(|(index, patch)| {
            let x = index % columns;
            let y = index / columns;
            for (channel, dst) in patch
                .as_chunks_mut::<{ PATCH * PATCH }>()
                .0
                .iter_mut()
                .enumerate()
            {
                for (dst_row, src_row) in dst.as_chunks_mut::<PATCH>().0.iter_mut().zip(
                    pixels
                        .data()
                        .chunks_exact(stride)
                        .skip(y * PATCH)
                        .take(PATCH),
                ) {
                    let source = src_row
                        .iter()
                        .skip(x * PATCH * CHANNELS + channel)
                        .step_by(CHANNELS);
                    for (value, &pixel) in dst_row.iter_mut().zip(source) {
                        *value = pixel;
                    }
                }
            }
        });
    result
}

fn bilinear_axis(index: usize, input: usize, output: usize) -> (usize, usize, f32) {
    let scale = output as f32 / input as f32;
    let coordinate = (index as f32 + 0.5) / scale - 0.5;
    let lower = coordinate.floor() as isize;
    let clamp = |point: isize| point.clamp(0, input as isize - 1) as usize;
    let start = clamp(lower);
    let end = clamp(lower + 1);
    (start, end, (coordinate - start as f32).clamp(0.0, 1.0))
}

fn add_positions(
    positions: &[f32],
    patches: &mut [f32],
    source_edge: usize,
    columns: usize,
    rows: usize,
    width: usize,
) {
    if columns == source_edge && rows == source_edge {
        for (patch, &position) in patches.iter_mut().zip(positions) {
            *patch += position;
        }
        return;
    }
    let row = |x, y| {
        let start = (y * source_edge + x) * width;
        positions.get(start..start + width).unwrap_or_default()
    };
    patches
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(patch_index, patch)| {
            let (x0, x1, dx) = bilinear_axis(patch_index % columns, source_edge, columns);
            let (y0, y1, dy) = bilinear_axis(patch_index / columns, source_edge, rows);
            let top = row(x0, y0).iter().zip(row(x1, y0));
            let bottom = row(x0, y1).iter().zip(row(x1, y1));
            for (value, ((&a, &b), (&c, &d))) in patch.iter_mut().zip(top.zip(bottom)) {
                *value += a * (1.0 - dx) * (1.0 - dy)
                    + b * dx * (1.0 - dy)
                    + c * (1.0 - dx) * dy
                    + d * dx * dy;
            }
        });
}

fn merge_patches(patches: &[f32], columns: usize, width: usize) -> Vec<f32> {
    let mut merged = Vec::with_capacity(patches.len());
    let mut row_pairs = patches.chunks_exact(2 * columns * width);
    for rows in &mut row_pairs {
        if let Some((top, bottom)) = rows.split_at_checked(columns * width) {
            for (top, bottom) in top
                .chunks_exact(2 * width)
                .zip(bottom.chunks_exact(2 * width))
            {
                merged.extend_from_slice(top);
                merged.extend_from_slice(bottom);
            }
        }
    }
    merged
}

fn positions(columns: usize, rows: usize) -> impl Iterator<Item = (usize, usize)> {
    std::iter::once((0, 0)).chain((1..=rows).flat_map(move |y| (1..=columns).map(move |x| (x, y))))
}

pub(crate) fn rope_cache(columns: usize, rows: usize, head_width: usize) -> Vec<(f32, f32)> {
    let axis_width = head_width / 2;
    let scale = ROPE_THETA.powf(-2.0 / axis_width as f32);
    positions(columns, rows)
        .flat_map(|(x, y)| {
            [x, y].into_iter().flat_map(move |position| {
                let mut theta = position as f32;
                (0..axis_width / 2).map(move |_| {
                    let (sin, cos) = theta.sin_cos();
                    theta *= scale;
                    (cos, sin)
                })
            })
        })
        .collect()
}

fn apply_rope(values: &mut [f32], cache: &[(f32, f32)], width: usize, head_width: usize) {
    values
        .par_chunks_exact_mut(width)
        .zip(cache.par_chunks_exact(head_width / 2))
        .for_each(|(token, rotation)| {
            for head in token.chunks_exact_mut(head_width) {
                for (pair, &(cos, sin)) in head.as_chunks_mut::<2>().0.iter_mut().zip(rotation) {
                    let [a, b] = *pair;
                    *pair = [a * cos - b * sin, a * sin + b * cos];
                }
            }
        });
}

fn head_major(values: &[f32]) -> Vec<f32> {
    let tokens = values.len() / WIDTH;
    let mut result = vec![0.0; values.len()];
    result
        .par_chunks_exact_mut(tokens * HEAD_WIDTH)
        .enumerate()
        .for_each(|(head, dst)| {
            let source = values
                .as_chunks::<HEAD_WIDTH>()
                .0
                .iter()
                .skip(head)
                .step_by(WIDTH / HEAD_WIDTH);
            for (dst, src) in dst.as_chunks_mut::<HEAD_WIDTH>().0.iter_mut().zip(source) {
                *dst = *src;
            }
        });
    result
}

fn attention(query: &[f32], key: &[f32], value: &[f32]) -> Vec<f32> {
    let tokens = query.len() / WIDTH;
    let stride = tokens * HEAD_WIDTH;
    let keys = head_major(key);
    let values = head_major(value);
    let scale = (HEAD_WIDTH as f32).sqrt().recip();
    let mut output = vec![0.0; query.len()];
    output
        .par_chunks_exact_mut(WIDTH)
        .zip(query.par_chunks_exact(WIDTH))
        .for_each_init(
            || vec![0.0; tokens],
            |scores, (out, query)| {
                let query_heads = query.as_chunks::<HEAD_WIDTH>().0;
                let output_heads = out.as_chunks_mut::<HEAD_WIDTH>().0;
                for ((dst, q), (keys, values)) in output_heads
                    .iter_mut()
                    .zip(query_heads)
                    .zip(keys.chunks_exact(stride).zip(values.chunks_exact(stride)))
                {
                    let mut max = f32::NEG_INFINITY;
                    for (score, key) in scores.iter_mut().zip(keys.as_chunks::<HEAD_WIDTH>().0) {
                        *score = dot_head(q, key) * scale;
                        max = max.max(*score);
                    }
                    let sum: f32 = scores
                        .iter_mut()
                        .map(|score| {
                            *score = (*score - max).exp();
                            *score
                        })
                        .sum();
                    let inverse = sum.recip();
                    for (&score, value) in scores.iter().zip(values.as_chunks::<HEAD_WIDTH>().0) {
                        let probability = score * inverse;
                        for (output, &value) in dst.iter_mut().zip(value) {
                            *output += probability * value;
                        }
                    }
                }
            },
        );
    output
}

fn dot_head(a: &[f32; HEAD_WIDTH], b: &[f32; HEAD_WIDTH]) -> f32 {
    let mut lanes = [0.0; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for ((sum, &x), &y) in lanes.iter_mut().zip(a).zip(b) {
            *sum += x * y;
        }
    }
    lanes.into_iter().sum()
}

impl Norm {
    fn apply(&self, values: &mut [f32]) {
        let width = self.weight.len();
        values.par_chunks_exact_mut(width).for_each(|row| {
            let mean = row.iter().sum::<f32>() / width as f32;
            let variance = row
                .iter_mut()
                .map(|value| {
                    *value -= mean;
                    *value * *value
                })
                .sum::<f32>()
                / width as f32;
            let scale = (variance + NORM_EPSILON).sqrt().recip();
            for (value, (&weight, &bias)) in row.iter_mut().zip(self.weight.iter().zip(&self.bias))
            {
                *value = *value * scale * weight + bias;
            }
        });
    }
}

fn add_scaled_residual(hidden: &mut [f32], update: &[f32], scale: &[f32]) {
    hidden
        .par_chunks_exact_mut(scale.len())
        .zip(update.par_chunks_exact(scale.len()))
        .for_each(|(hidden, update)| {
            for (hidden, (&update, &scale)) in hidden.iter_mut().zip(update.iter().zip(scale)) {
                *hidden += update * scale;
            }
        });
}

pub(crate) fn gelu(values: &mut [f32]) {
    values.par_chunks_mut(2048).for_each(|chunk| {
        for value in chunk {
            let x = *value;
            *value = 0.5 * x * (1.0 + unsafe { erff(x * std::f32::consts::FRAC_1_SQRT_2) });
        }
    });
}

impl Linear {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let rows = input.len() / self.input_width;
        let width = self.output_width();
        let mut panels = vec![[0.0; PANEL_WIDTH]; rows * width / PANEL_WIDTH];
        let multiply = panel_multiply();
        panels
            .par_chunks_exact_mut(rows)
            .zip(self.weights.par_chunks_exact(self.input_width))
            .for_each(|(output, weights)| {
                let (groups, tail) = output.as_chunks_mut::<4>();
                let mut inputs = input.chunks_exact(4 * self.input_width);
                for (output, source) in groups.iter_mut().zip(&mut inputs) {
                    let mut source = source.chunks_exact(self.input_width);
                    let rows = std::array::from_fn(|_| source.next().unwrap_or_default());
                    *output = multiply(weights, rows);
                }
                for (output, source) in tail
                    .iter_mut()
                    .zip(inputs.remainder().chunks_exact(self.input_width))
                {
                    *output = multiply_row(weights, source);
                }
            });

        let mut output = vec![0.0; rows * width];
        output
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(row, out)| {
                for (dst, src) in out
                    .as_chunks_mut::<PANEL_WIDTH>()
                    .0
                    .iter_mut()
                    .zip(panels.iter().skip(row).step_by(rows))
                {
                    *dst = *src;
                }
                if let Some(bias) = &self.bias {
                    for (value, &bias) in out.iter_mut().zip(bias) {
                        *value += bias;
                    }
                }
            });
        output
    }
}

type Panel = [f32; PANEL_WIDTH];
type Multiply = fn(&[Panel], [&[f32]; 4]) -> [Panel; 4];

fn multiply_row(weights: &[Panel], input: &[f32]) -> Panel {
    let mut output = [0.0; PANEL_WIDTH];
    for (weight, &input) in weights.iter().zip(input) {
        for (sum, &weight) in output.iter_mut().zip(weight) {
            *sum += weight * input;
        }
    }
    output
}

fn multiply_portable(weights: &[Panel], rows: [&[f32]; 4]) -> [Panel; 4] {
    rows.map(|row| multiply_row(weights, row))
}

fn panel_multiply() -> Multiply {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma") {
        return |weights, rows| unsafe { multiply_fma(weights, rows) };
    }
    multiply_portable
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn multiply_fma(weights: &[Panel], [a, b, c, d]: [&[f32]; 4]) -> [Panel; 4] {
    use std::arch::x86_64::*;

    let mut row_a = _mm256_setzero_ps();
    let mut row_b = _mm256_setzero_ps();
    let mut row_c = _mm256_setzero_ps();
    let mut row_d = _mm256_setzero_ps();
    for ((weight, (&a, &b)), (&c, &d)) in weights.iter().zip(a.iter().zip(b)).zip(c.iter().zip(d)) {
        let weight = unsafe { _mm256_loadu_ps(weight.as_ptr()) };
        row_a = _mm256_fmadd_ps(weight, _mm256_set1_ps(a), row_a);
        row_b = _mm256_fmadd_ps(weight, _mm256_set1_ps(b), row_b);
        row_c = _mm256_fmadd_ps(weight, _mm256_set1_ps(c), row_c);
        row_d = _mm256_fmadd_ps(weight, _mm256_set1_ps(d), row_d);
    }
    let mut output = [[0.0; PANEL_WIDTH]; 4];
    for (dst, row) in output.iter_mut().zip([row_a, row_b, row_c, row_d]) {
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), row) };
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_order() {
        let patches: Vec<_> = (0..24).map(|value| value as f32).collect();
        assert_eq!(
            merge_patches(&patches, 6, 1),
            [
                0., 1., 6., 7., 2., 3., 8., 9., 4., 5., 10., 11., 12., 13., 18., 19., 14., 15.,
                20., 21., 16., 17., 22., 23.
            ]
        );
    }

    #[test]
    fn rope_positions_and_adjacent_pairs() {
        assert_eq!(
            positions(3, 2).collect::<Vec<_>>(),
            [(0, 0), (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2)]
        );
        let cache = rope_cache(2, 1, 8);
        let mut values = [1., 0., 1., 0., 1., 0., 1., 0.].repeat(3);
        apply_rope(&mut values, &cache, 8, 8);
        let expected = [(0f32, 0f32), (1f32, 1f32), (2f32, 1f32)]
            .into_iter()
            .flat_map(|(x, y)| [x, x * 0.01, y, y * 0.01])
            .flat_map(|angle| [angle.cos(), angle.sin()]);
        for (actual, expected) in values.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn bilinear_uses_half_pixel_centers() {
        let mut patches = [0.; 8];
        add_positions(&[0., 4., 8., 12.], &mut patches, 2, 4, 2, 1);
        assert_eq!(patches, [0., 1., 3., 4., 8., 9., 11., 12.]);
        let mut patch = [0.];
        add_positions(&[0., 4., 8., 12.], &mut patch, 2, 1, 1, 1);
        assert_eq!(patch, [6.]);
    }
}
