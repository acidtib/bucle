use std::{ops::Range, time::Instant};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::{forward::situ_value, model::Config, tensor::ExpertRows};

use super::{ExpertTiming, workers::for_each_chunk};

const ROW_BLOCK: usize = 32;
/// Decode and other tiny visits merge serially: rayon's dispatch costs more than
/// the merge when the visit holds only a row or two.
const MERGE_PARALLEL_MIN_TOKENS: usize = 4;
/// `chunk_merge` route sources besides a packed row index (`kernels/inference.cu`).
pub(super) const MERGE_LOCAL: u32 = 0xffff_fffe;
pub(super) const MERGE_SKIPPED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RouteSplit {
    pub local: usize,
    pub peer: usize,
    pub cpu: usize,
}

pub(super) struct ExpertWeights<'a> {
    pub gate_up: ExpertRows<'a>,
    pub down: ExpertRows<'a>,
    pub hidden: usize,
    pub top: usize,
}

#[derive(Default)]
pub(super) struct ExpertWork {
    routes: Vec<(u32, usize)>,
    pub groups: Vec<Group>,
    ranks: Vec<RouteOutput>,
    cpu_groups: Vec<usize>,
    /// Empty on the ordinary path; otherwise maps token indices to compact input rows.
    cpu_row_by_token: Vec<usize>,
    /// Values per row in `activated` and `cpu_output`: the widest CPU group of the
    /// visit. Sizing lanes to the chunk instead made decode (one lane) move 64 times
    /// the data it uses.
    lanes: usize,
    activated: Vec<f32>,
    projected_inputs: Vec<f32>,
    cpu_output: Vec<f32>,
}

/// One device's expert output rows for a visit: indexed by route, or packed in the
/// device's own order with `packed[route]` naming the row.
#[derive(Clone, Copy)]
pub(super) struct GpuRows<'a> {
    values: &'a [f32],
    packed: Option<&'a [u32]>,
    by_token: bool,
}

impl<'a> GpuRows<'a> {
    pub fn by_route(values: &'a [f32]) -> Self {
        Self {
            values,
            packed: None,
            by_token: false,
        }
    }

    pub fn packed(values: &'a [f32], rows: &'a [u32]) -> Self {
        Self {
            values,
            packed: Some(rows),
            by_token: false,
        }
    }

    pub fn by_token(values: &'a [f32]) -> Self {
        Self {
            values,
            packed: None,
            by_token: true,
        }
    }

    fn token_row(self, token: usize, width: usize) -> Option<&'a [f32]> {
        let start = token.checked_mul(width)?;
        self.values.get(start..start.checked_add(width)?)
    }

    fn row(self, route: usize, width: usize) -> Option<&'a [f32]> {
        if self.by_token {
            return None;
        }
        let index = match self.packed {
            None => route,
            Some(rows) => *rows.get(route)? as usize,
        };
        let start = index.checked_mul(width)?;
        self.values.get(start..start.checked_add(width)?)
    }
}

#[derive(Clone, Copy)]
enum RouteOutput {
    Cpu(usize, usize),
    /// A cache hit, computed on this CUDA device.
    Gpu(usize),
    Skipped,
}

#[derive(Default)]
pub(super) struct Group {
    pub expert: usize,
    pub routes: Range<usize>,
    pub best_place: usize,
    pub cache_slot: Option<usize>,
    pub cache_device: usize,
    pub skipped: bool,
}

impl ExpertWork {
    pub fn group(&mut self, choices: &[u32], top: usize) {
        self.cpu_row_by_token.clear();
        self.routes.clear();
        self.routes.extend(choices.iter().copied().zip(0..));
        self.routes.sort_unstable();
        self.groups.clear();
        let mut start = 0;
        for routes in self.routes.chunk_by(|left, right| left.0 == right.0) {
            let Some(&(expert, rank)) = routes.first() else {
                break;
            };
            let end = start + routes.len();
            self.groups.push(Group {
                expert: expert as usize,
                routes: start..end,
                best_place: routes
                    .iter()
                    .skip(1)
                    .fold(rank % top, |best, &(_, rank)| best.min(rank % top)),
                cache_slot: None,
                cache_device: 0,
                skipped: false,
            });
            start = end;
        }
    }

    pub fn mark_skip(group: &mut Group, skip: Option<usize>) {
        group.skipped = group.cache_slot.is_none() && skip.is_some_and(|n| group.best_place >= n);
    }

    pub fn route_positions(&self, group: &Group) -> Result<impl Iterator<Item = usize> + '_> {
        Ok(self
            .routes
            .get(group.routes.clone())
            .context("expert route group")?
            .iter()
            .map(|&(_, rank)| rank))
    }

    /// Gather each token needed by a CPU expert once, in token order. A token
    /// routed to several CPU experts still uses the same input row in each group.
    pub fn cpu_input_rows(&mut self, top: usize) -> Result<Vec<u32>> {
        let mut rows = vec![usize::MAX; self.routes.len() / top];
        for group in &self.groups {
            if group.cache_slot.is_none() && !group.skipped {
                for rank in self.route_positions(group)? {
                    *rows.get_mut(rank / top).context("CPU expert token")? = 0;
                }
            }
        }
        let mut indices = Vec::new();
        for (token, row) in rows.iter_mut().enumerate() {
            if *row == 0 {
                *row = indices.len();
                indices.push(token as u32);
            }
        }
        self.cpu_row_by_token = rows;
        Ok(indices)
    }

    pub fn compute(
        &mut self,
        config: &Config,
        weights: &ExpertWeights<'_>,
        inputs: &[f32],
        timing: Option<&mut ExpertTiming>,
    ) -> Result<()> {
        let width = config.width;
        let ExpertWeights {
            ref gate_up,
            ref down,
            hidden,
            top,
        } = *weights;
        self.cpu_groups.clear();
        self.ranks.resize(self.routes.len(), RouteOutput::Gpu(0));
        for (index, group) in self.groups.iter().enumerate() {
            let cpu_index = self.cpu_groups.len();
            if group.cache_slot.is_none() && !group.skipped {
                self.cpu_groups.push(index);
            }
            let routes = self
                .routes
                .get(group.routes.clone())
                .context("expert route group")?;
            for (lane, &(_, rank)) in routes.iter().enumerate() {
                // Route positions form a permutation of all ranks in the visit.
                let rank = self.ranks.get_mut(rank).context("expert rank")?;
                *rank = if group.skipped {
                    RouteOutput::Skipped
                } else if group.cache_slot.is_some() {
                    RouteOutput::Gpu(group.cache_device)
                } else {
                    RouteOutput::Cpu(cpu_index, lane)
                };
            }
        }

        let hidden_stride = hidden.next_multiple_of(ROW_BLOCK);
        let width_stride = width.next_multiple_of(ROW_BLOCK);
        let count = self.cpu_groups.len();
        let mut lanes = 1;
        for &index in &self.cpu_groups {
            lanes = lanes.max(self.groups.get(index).context("CPU group")?.routes.len());
        }
        self.lanes = lanes;
        self.activated.resize(count * hidden_stride * lanes, 0.0);
        self.cpu_output.resize(count * width_stride * lanes, 0.0);
        if count == 0 {
            return Ok(());
        }
        if lanes > 1 {
            self.projected_inputs.resize(count * lanes * hidden, 0.0);
        }

        let projection_begin = Instant::now();
        let first_worker = std::sync::OnceLock::new();
        let profile = timing.is_some();
        let groups = &self.groups;
        let routes = &self.routes;
        let cpu_groups = &self.cpu_groups;
        let cpu_row_by_token = &self.cpu_row_by_token;
        for_each_chunk(&mut self.activated, ROW_BLOCK * lanes, |job, output| {
            if profile {
                first_worker.get_or_init(Instant::now);
            }
            let row = job * ROW_BLOCK % hidden_stride;
            let cpu_index = job * ROW_BLOCK / hidden_stride;
            let group_index = cpu_groups.get(cpu_index).context("gate job")?;
            let group = groups.get(*group_index).context("gate expert group")?;
            let ranks = routes
                .get(group.routes.clone())
                .context("gate input ranks")?;
            // Keep decode and small visits on the stack. Wider groups can
            // spill to the heap, and `dot` still tiles them itself.
            let mut stack_inputs = [&[][..]; ROW_BLOCK];
            let mut stack_up = [0.0; ROW_BLOCK];
            let (mut wide_inputs, mut wide_up);
            let (input_rows, up_values) = if let (Some(input_rows), Some(up_values)) = (
                stack_inputs.get_mut(..ranks.len()),
                stack_up.get_mut(..ranks.len()),
            ) {
                (input_rows, up_values)
            } else {
                wide_inputs = vec![&[][..]; ranks.len()];
                wide_up = vec![0.0; ranks.len()];
                (wide_inputs.as_mut_slice(), wide_up.as_mut_slice())
            };
            for (input, &(_, rank)) in input_rows.iter_mut().zip(ranks) {
                let token = rank / top;
                let row = if cpu_row_by_token.is_empty() {
                    token
                } else {
                    *cpu_row_by_token
                        .get(token)
                        .filter(|&&row| row != usize::MAX)
                        .context("missing gathered CPU expert row")?
                };
                let start = row * width;
                *input = inputs.get(start..start + width).context("gate input row")?;
            }
            let rows = ROW_BLOCK.min(hidden - row);
            let start = group.expert * 2 * hidden + row;
            let factor = gate_up.factor(group.expert)?;
            let gates = gate_up.rows(start..start + rows)?;
            let ups = gate_up.rows(start + hidden..start + hidden + rows)?;
            for (output, (gate, up)) in output.chunks_exact_mut(lanes).zip(gates.zip(ups)) {
                gate_up.dot(gate, input_rows, output, factor);
                gate_up.dot(up, input_rows, up_values, factor);
                for (gate, &up) in output.iter_mut().zip(up_values.iter()) {
                    *gate = situ_value(config, *gate, up);
                }
            }
            Ok(())
        })?;

        let (projected_inputs, input_stride) = if lanes == 1 {
            // With one lane the group's activations are already contiguous.
            (self.activated.as_slice(), hidden_stride)
        } else {
            let activated = &self.activated;
            for_each_chunk(
                &mut self.projected_inputs,
                lanes * hidden,
                |cpu_index, inputs| {
                    let stride = hidden_stride * lanes;
                    let start = cpu_index * stride;
                    let output = activated
                        .get(start..start + stride)
                        .context("transpose expert group")?;
                    for (lane, inputs) in inputs.chunks_exact_mut(hidden).enumerate() {
                        for (dest, row) in inputs.iter_mut().zip(output.chunks_exact(lanes)) {
                            if let Some(&value) = row.get(lane) {
                                *dest = value;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            (self.projected_inputs.as_slice(), lanes * hidden)
        };

        for_each_chunk(&mut self.cpu_output, ROW_BLOCK * lanes, |job, output| {
            let row = job * ROW_BLOCK % width_stride;
            let cpu_index = job * ROW_BLOCK / width_stride;
            let group_index = cpu_groups.get(cpu_index).context("down job")?;
            let group = groups.get(*group_index).context("down expert group")?;
            let input_begin = cpu_index * input_stride;
            let inputs = projected_inputs
                .get(input_begin..input_begin + group.routes.len() * hidden)
                .context("down input rows")?;
            let wide_inputs;
            let inputs = if group.routes.len() == 1 {
                &[inputs][..]
            } else {
                wide_inputs = inputs.chunks_exact(hidden).collect::<Vec<_>>();
                wide_inputs.as_slice()
            };
            let rows = ROW_BLOCK.min(width - row);
            let start = group.expert * width + row;
            let factor = down.factor(group.expert)?;
            for (output, row) in output
                .chunks_exact_mut(lanes)
                .zip(down.rows(start..start + rows)?)
            {
                down.dot(row, inputs, output, factor);
            }
            Ok(())
        })?;
        if let (Some(timing), Some(&first)) = (timing, first_worker.get()) {
            timing.dispatch += first.duration_since(projection_begin).as_secs_f64();
            timing.projection_span += first.elapsed().as_secs_f64();
        }
        Ok(())
    }

    pub fn merge(
        &self,
        width: usize,
        top: usize,
        scales: &[f32],
        gpu_outputs: &[Option<GpuRows<'_>>],
        output: &mut [f32],
    ) -> Result<()> {
        // `output` has room for every route row, but only `top` routes per token
        // are merged; the token count is the shortest of the three inputs.
        let tokens = (output.len() / width)
            .min(self.ranks.len() / top)
            .min(scales.len() / top);
        if tokens < MERGE_PARALLEL_MIN_TOKENS {
            for (token, (dest, (ranks, scales))) in output
                .chunks_exact_mut(width)
                .zip(self.ranks.chunks_exact(top).zip(scales.chunks_exact(top)))
                .enumerate()
            {
                self.merge_token(token, top, ranks, scales, gpu_outputs, dest)?;
            }
            return Ok(());
        }
        // Each task owns whole output rows, so a token zeroes and accumulates its
        // routes in the same order as the serial loop. Rows are independent, so
        // the split cannot reorder any FP32 additions.
        output
            .par_chunks_mut(width)
            .enumerate()
            .zip(self.ranks.par_chunks(top))
            .zip(scales.par_chunks(top))
            .try_for_each(|(((token, dest), ranks), scales)| {
                self.merge_token(token, top, ranks, scales, gpu_outputs, dest)
            })
    }

    fn merge_token(
        &self,
        token: usize,
        top: usize,
        ranks: &[RouteOutput],
        scales: &[f32],
        gpu_outputs: &[Option<GpuRows<'_>>],
        dest: &mut [f32],
    ) -> Result<()> {
        let width = dest.len();
        dest.fill(0.0);
        for rows in gpu_outputs.iter().flatten().filter(|rows| rows.by_token) {
            let subtotal = rows
                .token_row(token, width)
                .context("GPU expert subtotal")?;
            for (dest, value) in dest.iter_mut().zip(subtotal) {
                *dest += value;
            }
        }
        // Route rank controls the FP32 accumulation order across both devices.
        for (rank, (&source, &scale)) in ranks.iter().zip(scales).enumerate() {
            match source {
                RouteOutput::Cpu(group, lane) => {
                    for (dest, value) in dest.iter_mut().zip(self.cpu_row(width, group, lane)?) {
                        *dest += value * scale;
                    }
                }
                RouteOutput::Gpu(device)
                    if gpu_outputs
                        .get(device)
                        .copied()
                        .flatten()
                        .is_some_and(|rows| rows.by_token) => {}
                RouteOutput::Gpu(device) => {
                    let values = gpu_outputs
                        .get(device)
                        .copied()
                        .flatten()
                        .and_then(|rows| rows.row(token * top + rank, width))
                        .context("GPU expert output")?;
                    for (dest, value) in dest.iter_mut().zip(values) {
                        *dest += value * scale;
                    }
                }
                // Tail-skip drops the contribution without renormalizing the router scales.
                RouteOutput::Skipped => {}
            }
        }
        Ok(())
    }

    fn cpu_row(
        &self,
        width: usize,
        group: usize,
        lane: usize,
    ) -> Result<impl Iterator<Item = &f32>> {
        let lanes = self.lanes;
        ensure!(lane < lanes, "expert output lane {lane} outside {lanes}");
        let start = group * width.next_multiple_of(ROW_BLOCK) * lanes;
        let values = self
            .cpu_output
            .get(start..start + width * lanes)
            .context("expert output")?;
        // `lanes` values per element, element-major.
        Ok(values.iter().skip(lane).step_by(lanes))
    }

    /// Routes whose rows are on the primary GPU, and the CPU and peer routes, skips
    /// excluded. Counts the plan, so it is ready before `compute` assigns ranks.
    pub fn primary_split(&self) -> RouteSplit {
        self.groups.iter().filter(|group| !group.skipped).fold(
            RouteSplit::default(),
            |mut split, group| {
                let count = group.routes.len();
                match (group.cache_slot, group.cache_device) {
                    (Some(_), 0) => split.local += count,
                    (Some(_), _) => split.peer += count,
                    (None, _) => split.cpu += count,
                }
                split
            },
        )
    }

    /// For a merge on the primary GPU (`chunk_merge`): each route's source, and the CPU
    /// and peer rows packed in route order. Returns the number of packed rows.
    pub(super) fn write_foreign_rows(
        &self,
        width: usize,
        peer_outputs: &[Option<GpuRows<'_>>],
        sources: &mut [u32],
        rows: &mut [f32],
        peer_subtotals: bool,
    ) -> Result<usize> {
        ensure!(sources.len() == self.ranks.len(), "merge source shape");
        let mut foreign = Vec::new();
        for (route, (source, &rank)) in sources.iter_mut().zip(&self.ranks).enumerate() {
            *source = match rank {
                RouteOutput::Gpu(0) => MERGE_LOCAL,
                RouteOutput::Skipped => MERGE_SKIPPED,
                RouteOutput::Gpu(_) if peer_subtotals => MERGE_SKIPPED,
                RouteOutput::Cpu(..) | RouteOutput::Gpu(_) => {
                    foreign.push((route, rank));
                    (foreign.len() - 1) as u32
                }
            };
        }
        let rows = rows
            .get_mut(..foreign.len() * width)
            .context("foreign expert rows")?;
        rows.par_chunks_mut(width)
            .zip(&foreign)
            .try_for_each(|(dest, &(route, rank))| {
                match rank {
                    RouteOutput::Cpu(group, lane) => {
                        for (dest, value) in dest.iter_mut().zip(self.cpu_row(width, group, lane)?)
                        {
                            *dest = *value;
                        }
                    }
                    RouteOutput::Gpu(device) => {
                        let values = peer_outputs
                            .get(device)
                            .copied()
                            .flatten()
                            .and_then(|rows| rows.row(route, width))
                            .context("peer expert output")?;
                        dest.copy_from_slice(values);
                    }
                    RouteOutput::Skipped => {}
                }
                Ok::<_, anyhow::Error>(())
            })?;
        Ok(foreign.len())
    }

    /// Writes unscaled CPU rows at their original route ranks for device merge.
    pub(super) fn write_cpu_rows(&self, width: usize, output: &mut [f32]) -> Result<()> {
        ensure!(
            output.len() == width * self.ranks.len(),
            "decode CPU output shape"
        );
        for (rank, dest) in self.ranks.iter().zip(output.chunks_exact_mut(width)) {
            if let &RouteOutput::Cpu(group, lane) = rank {
                for (dest, value) in dest.iter_mut().zip(self.cpu_row(width, group, lane)?) {
                    *dest = *value;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_input_rows_are_unique_ordered_and_exclude_hits_and_skips() -> Result<()> {
        let mut work = ExpertWork::default();
        work.group(&[1, 2, 0, 0, 2, 3, 3, 0, 0, 0, 1, 3], 2);
        for group in &mut work.groups {
            group.cache_slot = (group.expert == 0).then_some(0);
            group.skipped = group.expert == 3;
        }
        assert_eq!(work.cpu_input_rows(2)?, [0, 2, 5]);
        assert_eq!(
            work.cpu_row_by_token,
            [0, usize::MAX, 1, usize::MAX, usize::MAX, 2]
        );
        for group in &mut work.groups {
            group.cache_slot = Some(0);
        }
        assert!(work.cpu_input_rows(2)?.is_empty());
        work.group(&[0, 1], 2);
        assert!(work.cpu_row_by_token.is_empty());
        Ok(())
    }
    #[test]
    fn grouping_preserves_every_route_rank() -> Result<()> {
        let mut work = ExpertWork::default();
        work.group(&[5, 3, 1, 3, 5, 1], 3);
        let groups = work
            .groups
            .iter()
            .map(|group| {
                Ok((
                    group.expert,
                    group.best_place,
                    work.route_positions(group)?.collect::<Vec<_>>(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            groups,
            [(1, 2, vec![2, 5]), (3, 0, vec![1, 3]), (5, 0, vec![0, 4])]
        );
        Ok(())
    }

    #[test]
    fn only_tail_misses_are_skipped() {
        let mut work = ExpertWork::default();
        work.group(&[0, 1, 2, 1, 3, 2], 3);
        work.groups[3].cache_slot = Some(0);
        for group in &mut work.groups {
            ExpertWork::mark_skip(group, Some(1));
        }
        let skipped: Vec<_> = work
            .groups
            .iter()
            .filter(|group| group.skipped)
            .map(|group| group.expert)
            .collect();
        assert_eq!(skipped, [2]);
    }

    #[test]
    fn compute_and_merge_omit_skipped_routes_without_reordering() -> Result<()> {
        use crate::tensor::{Kind, Tensor};

        let (width, hidden, top) = (1, 1, 4);
        let config = Config {
            width,
            context: 1,
            vocab: 1,
            block: 1,
            window: 1,
            kernel: 1,
            rel_width: 1,
            rel_extent: 1,
            log_floor: 1.0,
            log_alpha: 0.0,
            epsilon: 1e-6,
            qk_clip: 1.0,
            rel_clip: 1.0,
            expert_scale: 1.0,
            beta: 4.0,
            linear_beta: 25.0,
            softcap: 0.0,
        };
        // Expert 3 has no weights. Compute must never try to read them.
        let gate = Tensor::new(Kind::F32, &[width, 2 * hidden, 3], 0)?;
        let down = Tensor::new(Kind::F32, &[hidden, width, 3], gate.range().end)?;
        let down_weights = [1e20_f32, 1.0, 1e20];
        let bytes: Vec<_> = [1.0_f32; 6]
            .into_iter()
            .chain(down_weights)
            .flat_map(f32::to_le_bytes)
            .collect();
        let weights = ExpertWeights {
            gate_up: gate.expert_rows(&bytes)?,
            down: down.expert_rows(&bytes)?,
            hidden,
            top,
        };
        let mut work = ExpertWork::default();
        let choices = [2, 0, 1, 3];
        let scales = [0.5, -0.5, 0.125, f32::NAN];
        work.group(&choices, top);
        for group in &mut work.groups {
            ExpertWork::mark_skip(group, Some(3));
        }
        work.compute(&config, &weights, &[1.0], None)?;
        assert_eq!(work.cpu_groups.len(), 3);
        assert!(matches!(work.ranks[3], RouteOutput::Skipped));
        let mut output = [0.0];
        work.merge(width, top, &scales, &[], &mut output)?;
        // In rank order the two large terms cancel before adding the small one.
        // Expert order would lose the small term to rounding.
        let activated = situ_value(&config, 1.0, 1.0);
        let mut expected = 0.0_f32;
        for (&expert, &scale) in choices.iter().zip(&scales).take(3) {
            expected += (down_weights[expert as usize] * activated) * scale;
        }
        assert!(expected > 0.0);
        assert_eq!(output[0].to_bits(), expected.to_bits());
        Ok(())
    }

    #[test]
    fn wide_projection_matches_single_lane_bit_for_bit() -> Result<()> {
        use crate::tensor::{Kind, Tensor};

        let (width, hidden, top, tokens) = (35, 37, 2, ROW_BLOCK + 1);
        let config = Config {
            width,
            context: tokens,
            vocab: 1,
            block: 1,
            window: 1,
            kernel: 1,
            rel_width: 1,
            rel_extent: 1,
            log_floor: 1.0,
            log_alpha: 0.0,
            epsilon: 1e-6,
            qk_clip: 1.0,
            rel_clip: 1.0,
            expert_scale: 1.0,
            beta: 4.0,
            linear_beta: 25.0,
            softcap: 0.0,
        };
        let gate = Tensor::new(Kind::F32, &[width, 2 * hidden, 3], 0)?;
        let down = Tensor::new(Kind::F32, &[hidden, width, 3], gate.range().end)?;
        let bytes: Vec<_> = (0..down.range().end / size_of::<f32>())
            .flat_map(|i| (((i * 31 % 97) as f32 - 48.0) / 128.0).to_le_bytes())
            .collect();
        let weights = ExpertWeights {
            gate_up: gate.expert_rows(&bytes)?,
            down: down.expert_rows(&bytes)?,
            hidden,
            top,
        };
        // One group exceeds the stack scratch, while the two other groups
        // have fewer routes than the visit's lane count.
        let choices: Vec<_> = (0..tokens).flat_map(|i| [0, 1 + (i % 2) as u32]).collect();
        let scales: Vec<_> = (0..tokens).flat_map(|_| [0.75, 0.25]).collect();
        let inputs: Vec<_> = (0..tokens * width)
            .map(|i| (i as f32 / 9.0).sin())
            .collect();
        let mut work = ExpertWork::default();
        work.group(&choices, top);
        work.compute(&config, &weights, &inputs, None)?;
        let mut wide = vec![0.0; tokens * width];
        work.merge(width, top, &scales, &[], &mut wide)?;

        // Reuse the same work area to cover switching from wide to single lane.
        let mut narrow = vec![0.0; width];
        for (token, input) in inputs.chunks_exact(width).enumerate() {
            let start = token * top;
            work.group(&choices[start..start + top], top);
            work.compute(&config, &weights, input, None)?;
            work.merge(width, top, &scales[start..start + top], &[], &mut narrow)?;
            let start = token * width;
            for (&actual, &expected) in wide[start..start + width].iter().zip(&narrow) {
                assert_eq!(actual.to_bits(), expected.to_bits(), "token {token}");
            }
        }
        Ok(())
    }

    fn serial_reference(
        work: &ExpertWork,
        width: usize,
        top: usize,
        scales: &[f32],
        gpu_outputs: &[Option<&[f32]>],
        tokens: usize,
    ) -> Vec<f32> {
        let stride = width.next_multiple_of(ROW_BLOCK);
        let mut output = vec![0.0; tokens * width];
        for (token, dest) in output.chunks_exact_mut(width).enumerate() {
            dest.fill(0.0);
            let ranks = &work.ranks[token * top..(token + 1) * top];
            let token_scales = &scales[token * top..(token + 1) * top];
            for (rank, (&source, &scale)) in ranks.iter().zip(token_scales).enumerate() {
                match source {
                    RouteOutput::Cpu(group, lane) => {
                        for (element, dest) in dest.iter_mut().enumerate() {
                            let value = work.cpu_output
                                [group * stride * work.lanes + element * work.lanes + lane];
                            *dest += value * scale;
                        }
                    }
                    RouteOutput::Gpu(device) => {
                        let values = gpu_outputs[device].expect("test GPU output");
                        let start = (token * top + rank) * width;
                        for (dest, value) in dest.iter_mut().zip(&values[start..start + width]) {
                            *dest += value * scale;
                        }
                    }
                    RouteOutput::Skipped => {}
                }
            }
        }
        output
    }

    #[test]
    fn merge_matches_serial_reference_bit_for_bit() -> Result<()> {
        // `width` is not a multiple of `ROW_BLOCK`, so the padded lane layout is
        // exercised. Every token mixes CPU and GPU routes in an unsorted order.
        let width: usize = 37;
        let top: usize = 4;
        let lanes: usize = 3;
        let batch: usize = 9;
        let route_scales = [0.5, -1.25, 0.75, 2.0];
        let mut ranks = Vec::new();
        let mut scales = Vec::new();
        for token in 0..batch {
            ranks.extend(match token % 2 {
                0 => [
                    RouteOutput::Cpu(0, 0),
                    RouteOutput::Gpu(0),
                    RouteOutput::Cpu(1, 1),
                    RouteOutput::Gpu(1),
                ],
                _ => [
                    RouteOutput::Gpu(1),
                    RouteOutput::Cpu(1, 2),
                    RouteOutput::Cpu(0, 1),
                    RouteOutput::Gpu(0),
                ],
            });
            scales.extend(route_scales);
        }
        let cpu_output: Vec<f32> = (0..2 * width.next_multiple_of(ROW_BLOCK) * lanes)
            .map(|index| (index % 31) as f32 - 15.0)
            .collect();
        let first_device: Vec<f32> = (0..batch * top * width)
            .map(|index| (index % 17) as f32 * 0.5 - 3.0)
            .collect();
        let second_device: Vec<f32> = (0..batch * top * width)
            .map(|index| ((index * 7) % 23) as f32 - 11.0)
            .collect();
        let work = ExpertWork {
            ranks,
            lanes,
            cpu_output,
            ..Default::default()
        };
        let gpu_outputs = [
            Some(first_device.as_slice()),
            Some(second_device.as_slice()),
        ];
        let expected = serial_reference(&work, width, top, &scales, &gpu_outputs, batch);
        let gpu_outputs = gpu_outputs.map(|rows| rows.map(GpuRows::by_route));
        for tokens in [
            1,
            MERGE_PARALLEL_MIN_TOKENS - 1,
            MERGE_PARALLEL_MIN_TOKENS,
            batch,
        ] {
            let mut output = vec![0.0; tokens * width];
            work.merge(width, top, &scales, &gpu_outputs, &mut output)?;
            for (actual, expected) in output.iter().zip(&expected[..tokens * width]) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        // The caller hands `merge` room for every route row, not just one row
        // per token. Only the rows of the merged tokens may be written.
        let mut padded = vec![f32::NAN; top * batch * width];
        work.merge(width, top, &scales, &gpu_outputs, &mut padded)?;
        for (actual, expected) in padded[..batch * width].iter().zip(&expected) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert!(padded[batch * width..].iter().all(|value| value.is_nan()));
        Ok(())
    }

    #[test]
    fn device_merge_sources_match_merge_bits() -> Result<()> {
        let (width, lanes, top, tokens): (usize, usize, usize, usize) = (37, 2, 3, 2);
        let work = ExpertWork {
            ranks: vec![
                RouteOutput::Gpu(0),
                RouteOutput::Cpu(1, 1),
                RouteOutput::Gpu(1),
                RouteOutput::Skipped,
                RouteOutput::Cpu(0, 0),
                RouteOutput::Gpu(0),
            ],
            lanes,
            cpu_output: (0..2 * width.next_multiple_of(ROW_BLOCK) * lanes)
                .map(|i| (i as f32 - 117.0) / 17.0)
                .collect(),
            ..Default::default()
        };
        let local: Vec<f32> = (0..top * tokens * width)
            .map(|i| (i % 13) as f32 * 0.37 - 2.0)
            .collect();
        let peer: Vec<f32> = (0..top * tokens * width)
            .map(|i| ((i * 5) % 19) as f32 * -0.21 + 1.5)
            .collect();
        let scales = [0.375, -0.125, 1.333, 0.7, 0.21, -0.9];
        let outputs = [
            Some(GpuRows::by_route(&local)),
            Some(GpuRows::by_route(&peer)),
        ];
        let mut expected = vec![0.0; tokens * width];
        work.merge(width, top, &scales, &outputs, &mut expected)?;
        // The peer's only route (2) downloaded packed gives the same merge.
        let peer_packed = peer[2 * width..3 * width].to_vec();
        let peer_rows = [u32::MAX, u32::MAX, 0, u32::MAX, u32::MAX, u32::MAX];
        let packed_outputs = [
            Some(GpuRows::by_route(&local)),
            Some(GpuRows::packed(&peer_packed, &peer_rows)),
        ];
        let mut from_packed = vec![0.0; tokens * width];
        work.merge(width, top, &scales, &packed_outputs, &mut from_packed)?;

        let mut sources = vec![0; top * tokens];
        let mut rows = vec![f32::NAN; top * tokens * width];
        let packed =
            work.write_foreign_rows(width, &packed_outputs, &mut sources, &mut rows, false)?;
        assert_eq!(packed, 3);
        assert_eq!(sources, [MERGE_LOCAL, 0, 1, MERGE_SKIPPED, 2, MERGE_LOCAL]);
        // `chunk_merge`, column by column.
        let mut actual = vec![0.0f32; tokens * width];
        for (token, dest) in actual.chunks_exact_mut(width).enumerate() {
            for (col, dest) in dest.iter_mut().enumerate() {
                for route in token * top..(token + 1) * top {
                    let value = match sources[route] {
                        MERGE_SKIPPED => continue,
                        MERGE_LOCAL => local[route * width + col],
                        row => rows[row as usize * width + col],
                    };
                    *dest += value * scales[route];
                }
            }
        }
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(bits(&from_packed), bits(&expected));

        let mut subtotal = vec![0.0f32; tokens * width];
        for (token, dest) in subtotal.chunks_exact_mut(width).enumerate() {
            for (col, dest) in dest.iter_mut().enumerate() {
                for route in token * top..(token + 1) * top {
                    if matches!(work.ranks[route], RouteOutput::Gpu(1)) {
                        *dest += peer[route * width + col] * scales[route];
                    }
                }
            }
        }
        let subtotal_outputs = [
            Some(GpuRows::by_route(&local)),
            Some(GpuRows::by_token(&subtotal)),
        ];
        let mut expected = vec![0.0; tokens * width];
        work.merge(width, top, &scales, &subtotal_outputs, &mut expected)?;
        let packed = work.write_foreign_rows(width, &[], &mut sources, &mut rows, true)?;
        assert_eq!(packed, 2);
        assert_eq!(
            sources,
            [MERGE_LOCAL, 0, MERGE_SKIPPED, MERGE_SKIPPED, 1, MERGE_LOCAL]
        );
        let mut actual = subtotal.clone();
        for (token, dest) in actual.chunks_exact_mut(width).enumerate() {
            for (col, dest) in dest.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                sum += *dest;
                for route in token * top..(token + 1) * top {
                    let value = match sources[route] {
                        MERGE_SKIPPED => continue,
                        MERGE_LOCAL => local[route * width + col],
                        row => rows[row as usize * width + col],
                    };
                    sum += value * scales[route];
                }
                *dest = sum;
            }
        }
        assert_eq!(bits(&actual), bits(&expected));
        Ok(())
    }

    #[test]
    fn decode_cpu_rows_match_merge_bits() -> Result<()> {
        let width: usize = 37;
        let lanes = 2;
        let top = 4;
        let work = ExpertWork {
            ranks: vec![
                RouteOutput::Cpu(1, 1),
                RouteOutput::Gpu(0),
                RouteOutput::Cpu(0, 0),
                RouteOutput::Cpu(1, 0),
            ],
            lanes,
            cpu_output: (0..2 * width.next_multiple_of(ROW_BLOCK) * lanes)
                .map(|i| (i as f32 - 117.0) / 17.0)
                .collect(),
            ..Default::default()
        };
        let gpu = vec![7.25; top * width];
        let mut rows = vec![f32::NAN; top * width];
        work.write_cpu_rows(width, &mut rows)?;
        assert!(rows[width..2 * width].iter().all(|value| value.is_nan()));
        let scales = [0.375, -0.125, 1.333, 0.7];
        let mut expected = vec![0.0; width];
        work.merge(
            width,
            top,
            &scales,
            &[Some(GpuRows::by_route(&gpu))],
            &mut expected,
        )?;
        let mut actual = vec![0.0f32; width];
        for (rank, (row, scale)) in rows.chunks_exact(width).zip(scales).enumerate() {
            let row = if rank == 1 {
                &gpu[width..2 * width]
            } else {
                row
            };
            for (dest, value) in actual.iter_mut().zip(row) {
                *dest += value * scale;
            }
        }
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }
}
