use rayon::prelude::*;

use super::{
    CHANNELS, HEAD_WIDTH, HEADS, NORM_EPSILON, PATCH, PATCH_WIDTH, POSITION_EDGE, Pixels,
    Projector, WIDTH,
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

const QUERY_BLOCK: usize = 64;
const KEY_BLOCK: usize = 256;
const HEAD_PANELS: usize = HEAD_WIDTH / PANEL_WIDTH;

fn pack_keys(key: &[f32], tokens: usize, panels: usize) -> Vec<Panel> {
    let mut packed = vec![[0.0; PANEL_WIDTH]; HEADS * panels * HEAD_WIDTH];
    packed
        .par_chunks_exact_mut(panels * HEAD_WIDTH)
        .enumerate()
        .for_each(|(head, dst)| {
            for (panel, dst) in dst.as_chunks_mut::<HEAD_WIDTH>().0.iter_mut().enumerate() {
                for lane in 0..PANEL_WIDTH {
                    let token = panel * PANEL_WIDTH + lane;
                    if token >= tokens {
                        continue;
                    }
                    let start = token * WIDTH + head * HEAD_WIDTH;
                    let source = key.get(start..start + HEAD_WIDTH).unwrap_or_default();
                    for (dst, &value) in dst.iter_mut().zip(source) {
                        if let Some(dst) = dst.get_mut(lane) {
                            *dst = value;
                        }
                    }
                }
            }
        });
    packed
}

fn pack_values(value: &[f32], padded: usize) -> Vec<Panel> {
    let mut packed = vec![[0.0; PANEL_WIDTH]; HEADS * HEAD_PANELS * padded];
    packed
        .par_chunks_exact_mut(padded)
        .enumerate()
        .for_each(|(index, dst)| {
            let column = index * PANEL_WIDTH;
            for (dst, token) in dst.iter_mut().zip(value.as_chunks::<WIDTH>().0) {
                if let Some(source) = token.get(column..column + PANEL_WIDTH) {
                    dst.copy_from_slice(source);
                }
            }
        });
    packed
}

struct Scratch {
    query: Vec<f32>,
    scores: Vec<f32>,
    product: Vec<f32>,
    accumulator: Vec<f32>,
    max: Vec<f32>,
    sum: Vec<f64>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            query: vec![0.0; QUERY_BLOCK * HEAD_WIDTH],
            scores: vec![0.0; QUERY_BLOCK * KEY_BLOCK],
            product: vec![0.0; QUERY_BLOCK * HEAD_WIDTH],
            accumulator: vec![0.0; QUERY_BLOCK * HEAD_WIDTH],
            max: vec![0.0; QUERY_BLOCK],
            sum: vec![0.0; QUERY_BLOCK],
        }
    }
}

fn attention(query: &[f32], key: &[f32], value: &[f32]) -> Vec<f32> {
    let tokens = query.len() / WIDTH;
    let key_panels = tokens.div_ceil(PANEL_WIDTH);
    let padded = key_panels * PANEL_WIDTH;
    let keys = pack_keys(key, tokens, key_panels);
    let values = pack_values(value, padded);
    let scale = (HEAD_WIDTH as f32).sqrt().recip();
    let tile = tile_kernel();
    let mut output = vec![0.0; query.len()];
    output
        .par_chunks_mut(QUERY_BLOCK * WIDTH)
        .zip(query.par_chunks(QUERY_BLOCK * WIDTH))
        .for_each_init(Scratch::new, |scratch, (out, query)| {
            let rows = query.len() / WIDTH;
            for head in 0..HEADS {
                attend_head(
                    scratch,
                    AttentionHead {
                        tile,
                        query,
                        rows,
                        head,
                        tokens,
                        keys: keys
                            .get(head * key_panels * HEAD_WIDTH..)
                            .unwrap_or_default(),
                        values: values
                            .get(head * HEAD_PANELS * padded..)
                            .unwrap_or_default(),
                        padded,
                        scale,
                    },
                );
                for ((out, accumulated), &sum) in out
                    .as_chunks_mut::<WIDTH>()
                    .0
                    .iter_mut()
                    .zip(scratch.accumulator.as_chunks::<HEAD_WIDTH>().0)
                    .zip(&scratch.sum)
                {
                    let inverse = (1.0 / sum) as f32;
                    let start = head * HEAD_WIDTH;
                    if let Some(out) = out.get_mut(start..start + HEAD_WIDTH) {
                        for (out, &value) in out.iter_mut().zip(accumulated) {
                            *out = value * inverse;
                        }
                    }
                }
            }
        });
    output
}

struct AttentionHead<'a> {
    tile: Tile,
    query: &'a [f32],
    rows: usize,
    head: usize,
    tokens: usize,
    keys: &'a [Panel],
    values: &'a [Panel],
    padded: usize,
    scale: f32,
}

fn attend_head(scratch: &mut Scratch, job: AttentionHead) {
    let Scratch {
        query,
        scores,
        product,
        accumulator,
        max,
        sum,
    } = scratch;
    let query = query.get_mut(..job.rows * HEAD_WIDTH).unwrap_or_default();
    for (dst, source) in query
        .as_chunks_mut::<HEAD_WIDTH>()
        .0
        .iter_mut()
        .zip(job.query.as_chunks::<WIDTH>().0)
    {
        let start = job.head * HEAD_WIDTH;
        if let Some(source) = source.get(start..start + HEAD_WIDTH) {
            dst.copy_from_slice(source);
        }
    }
    max.fill(f32::NEG_INFINITY);
    sum.fill(0.0);
    accumulator.fill(0.0);
    let product = product.get_mut(..job.rows * HEAD_WIDTH).unwrap_or_default();

    for start in (0..job.padded).step_by(KEY_BLOCK) {
        let block = KEY_BLOCK.min(job.padded - start);
        let valid = job.tokens.saturating_sub(start).min(block);
        let first_panel = start / PANEL_WIDTH;
        let scores = scores.get_mut(..job.rows * block).unwrap_or_default();
        multiply_into(
            job.tile,
            query,
            HEAD_WIDTH,
            block / PANEL_WIDTH,
            |panel| {
                let start = (first_panel + panel) * HEAD_WIDTH;
                job.keys.get(start..start + HEAD_WIDTH).unwrap_or_default()
            },
            scores,
        );
        for (((row, max), sum), accumulated) in scores
            .chunks_exact_mut(block)
            .zip(max.iter_mut())
            .zip(sum.iter_mut())
            .zip(accumulator.as_chunks_mut::<HEAD_WIDTH>().0)
        {
            let Some((live, padding)) = row.split_at_mut_checked(valid) else {
                continue;
            };
            padding.fill(0.0);
            let block_max = live
                .iter_mut()
                .map(|score| {
                    *score *= job.scale;
                    *score
                })
                .fold(f32::NEG_INFINITY, f32::max);
            let new_max = max.max(block_max);
            let alpha = (*max - new_max).exp();
            let partial: f64 = live
                .iter_mut()
                .map(|score| {
                    *score = (*score - new_max).exp();
                    f64::from(*score)
                })
                .sum();
            *sum = *sum * f64::from(alpha) + partial;
            *max = new_max;
            for value in accumulated {
                *value *= alpha;
            }
        }
        multiply_into(
            job.tile,
            scores,
            block,
            HEAD_PANELS,
            |panel| {
                let start = panel * job.padded + start;
                job.values.get(start..start + block).unwrap_or_default()
            },
            product,
        );
        for (accumulated, &value) in accumulator.iter_mut().zip(product.iter()) {
            *accumulated += value;
        }
    }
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

const ROW_BLOCK: usize = 64;

impl Linear {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let inner = self.input_width;
        let rows = input.len() / inner;
        let width = self.output_width();
        let panel_count = width / PANEL_WIDTH;
        let row_block = rows
            .div_ceil(2 * rayon::current_num_threads())
            .next_multiple_of(TILE_ROWS)
            .clamp(TILE_ROWS, ROW_BLOCK);
        let tile = tile_kernel();
        let mut output = vec![0.0; rows * width];
        output
            .par_chunks_mut(row_block * width)
            .zip(input.par_chunks(row_block * inner))
            .for_each(|(out, input)| {
                multiply_into(
                    tile,
                    input,
                    inner,
                    panel_count,
                    |panel| {
                        let start = panel * inner;
                        self.weights.get(start..start + inner).unwrap_or_default()
                    },
                    out,
                );
                if let Some(bias) = &self.bias {
                    for row in out.chunks_exact_mut(width) {
                        for (value, &bias) in row.iter_mut().zip(bias) {
                            *value += bias;
                        }
                    }
                }
            });
        output
    }
}

type Panel = [f32; PANEL_WIDTH];
const TILE_ROWS: usize = 4;
const TILE_PANELS: usize = 2;
type Tile = fn([&[f32]; TILE_ROWS], [&[Panel]; TILE_PANELS]) -> [[Panel; TILE_PANELS]; TILE_ROWS];

fn multiply_into<'a>(
    tile: Tile,
    input: &[f32],
    inner: usize,
    panel_count: usize,
    panel: impl Fn(usize) -> &'a [Panel],
    output: &mut [f32],
) {
    let width = panel_count * PANEL_WIDTH;
    for first in (0..panel_count).step_by(TILE_PANELS) {
        let columns: [usize; TILE_PANELS] =
            std::array::from_fn(|offset| (first + offset).min(panel_count - 1));
        let panels = columns.map(&panel);
        for (source, out) in input
            .chunks(TILE_ROWS * inner)
            .zip(output.chunks_mut(TILE_ROWS * width))
        {
            let first_row = source.get(..inner).unwrap_or_default();
            let mut source = source.chunks_exact(inner);
            let rows = std::array::from_fn(|_| source.next().unwrap_or(first_row));
            let result = tile(rows, panels);
            for (out, result) in out.chunks_exact_mut(width).zip(result) {
                for (&column, values) in columns.iter().zip(result) {
                    let start = column * PANEL_WIDTH;
                    if let Some(out) = out.get_mut(start..start + PANEL_WIDTH) {
                        out.copy_from_slice(&values);
                    }
                }
            }
        }
    }
}

fn tile_portable(
    rows: [&[f32]; TILE_ROWS],
    panels: [&[Panel]; TILE_PANELS],
) -> [[Panel; TILE_PANELS]; TILE_ROWS] {
    rows.map(|row| {
        panels.map(|weights| {
            let mut output = [0.0; PANEL_WIDTH];
            for (weight, &input) in weights.iter().zip(row) {
                for (sum, &weight) in output.iter_mut().zip(weight) {
                    *sum += weight * input;
                }
            }
            output
        })
    })
}

fn tile_kernel() -> Tile {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma") {
        return |rows, panels| unsafe { tile_fma(rows, panels) };
    }
    tile_portable
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn tile_fma(
    [a, b, c, d]: [&[f32]; TILE_ROWS],
    [left, right]: [&[Panel]; TILE_PANELS],
) -> [[Panel; TILE_PANELS]; TILE_ROWS] {
    use std::arch::x86_64::*;

    let mut sums = [_mm256_setzero_ps(); TILE_ROWS * TILE_PANELS];
    for ((left, right), ((&a, &b), (&c, &d))) in left
        .iter()
        .zip(right)
        .zip(a.iter().zip(b).zip(c.iter().zip(d)))
    {
        let left = unsafe { _mm256_loadu_ps(left.as_ptr()) };
        let right = unsafe { _mm256_loadu_ps(right.as_ptr()) };
        for (sums, input) in sums
            .as_chunks_mut::<TILE_PANELS>()
            .0
            .iter_mut()
            .zip([a, b, c, d])
        {
            let input = _mm256_set1_ps(input);
            sums[0] = _mm256_fmadd_ps(left, input, sums[0]);
            sums[1] = _mm256_fmadd_ps(right, input, sums[1]);
        }
    }
    let mut output = [[[0.0; PANEL_WIDTH]; TILE_PANELS]; TILE_ROWS];
    for (dst, sum) in output.as_flattened_mut().iter_mut().zip(sums) {
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), sum) };
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn linear_matches_naive_on_edge_shapes() {
        let (inner, outputs) = (13, 3 * PANEL_WIDTH);
        let weights = samples(3, inner * outputs);
        let bias = samples(5, outputs);
        let linear = Linear::pack(weights.clone(), inner, Some(bias.clone()));
        for rows in [1, 4, 5, 9, 70] {
            let input = samples(rows as u64, rows * inner);
            let output = linear.apply(&input);
            assert_eq!(output.len(), rows * outputs);
            for (row, actual) in input.chunks_exact(inner).zip(output.chunks_exact(outputs)) {
                for ((weight, &bias), &actual) in weights.chunks_exact(inner).zip(&bias).zip(actual)
                {
                    let expected: f64 = row
                        .iter()
                        .zip(weight)
                        .map(|(&x, &w)| f64::from(x) * f64::from(w))
                        .sum::<f64>()
                        + f64::from(bias);
                    assert!((f64::from(actual) - expected).abs() < 1e-5, "{rows} rows");
                }
            }
        }
    }

    #[test]
    fn tiled_attention_matches_full_softmax() {
        for tokens in [1, 7, 37, KEY_BLOCK + QUERY_BLOCK + 3] {
            let elements = tokens * WIDTH;
            let query: Vec<_> = samples(11, elements).iter().map(|x| x * 4.0).collect();
            let key: Vec<_> = samples(13, elements).iter().map(|x| x * 4.0).collect();
            let value = samples(17, elements);
            let output = attention(&query, &key, &value);
            assert_eq!(output.len(), elements);
            let scale = (HEAD_WIDTH as f64).sqrt().recip();
            for head in 0..HEADS {
                let slice = |data: &[f32], token: usize| {
                    let start = token * WIDTH + head * HEAD_WIDTH;
                    data[start..start + HEAD_WIDTH].to_vec()
                };
                for token in 0..tokens {
                    let q = slice(&query, token);
                    let scores: Vec<f64> = (0..tokens)
                        .map(|other| {
                            let dot: f64 = q
                                .iter()
                                .zip(slice(&key, other))
                                .map(|(&a, b)| f64::from(a) * f64::from(b))
                                .sum();
                            dot * scale
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let sum: f64 = weights.iter().sum();
                    let mut expected = [0.0f64; HEAD_WIDTH];
                    for (other, weight) in weights.iter().enumerate() {
                        for (expected, &value) in expected.iter_mut().zip(&slice(&value, other)) {
                            *expected += weight / sum * f64::from(value);
                        }
                    }
                    for (channel, (&actual, &expected)) in
                        slice(&output, token).iter().zip(&expected).enumerate()
                    {
                        assert!(
                            (f64::from(actual) - expected).abs() < 1e-5,
                            "{tokens} tokens, head {head}, token {token}, channel {channel}"
                        );
                    }
                }
            }
        }
    }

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
