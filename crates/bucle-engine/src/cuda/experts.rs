use std::{ops::Range, time::Instant};

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::{forward::situ_value, model::Config, tensor::ExpertRows};

use super::{BATCH, ExpertTiming};

const ROW_BLOCK: usize = 32;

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
    /// Values per row in `activated` and `cpu_output`: the widest CPU group of the
    /// visit. Sizing lanes to the chunk instead made decode (one lane) move 64 times
    /// the data it uses.
    lanes: usize,
    activated: Vec<f32>,
    projected_inputs: Vec<f32>,
    cpu_output: Vec<f32>,
}

#[derive(Clone, Copy)]
enum RouteOutput {
    Cpu(usize, usize),
    /// A cache hit, computed on this CUDA device.
    Gpu(usize),
}

pub(super) struct Group {
    pub expert: usize,
    pub routes: Range<usize>,
    pub cache_slot: Option<usize>,
    pub cache_device: usize,
}

impl ExpertWork {
    pub fn group(&mut self, choices: &[u32]) {
        self.routes.clear();
        self.routes.extend(choices.iter().copied().zip(0..));
        self.routes.sort_unstable();
        self.groups.clear();
        let mut start = 0;
        for routes in self.routes.chunk_by(|left, right| left.0 == right.0) {
            let Some(&(expert, _)) = routes.first() else {
                break;
            };
            let end = start + routes.len();
            self.groups.push(Group {
                expert: expert as usize,
                routes: start..end,
                cache_slot: None,
                cache_device: 0,
            });
            start = end;
        }
    }

    pub fn route_positions(&self, group: &Group) -> Result<impl Iterator<Item = usize> + '_> {
        Ok(self
            .routes
            .get(group.routes.clone())
            .context("expert route group")?
            .iter()
            .map(|&(_, rank)| rank))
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
            if group.cache_slot.is_none() {
                self.cpu_groups.push(index);
            }
            let routes = self
                .routes
                .get(group.routes.clone())
                .context("expert route group")?;
            for (lane, &(_, rank)) in routes.iter().enumerate() {
                // Route positions form a permutation of all ranks in the visit.
                let rank = self.ranks.get_mut(rank).context("expert rank")?;
                *rank = if group.cache_slot.is_some() {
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
        self.projected_inputs.resize(count * lanes * hidden, 0.0);
        self.cpu_output.resize(count * width_stride * lanes, 0.0);
        if count == 0 {
            return Ok(());
        }

        let projection_begin = Instant::now();
        let first_worker = std::sync::OnceLock::new();
        let profile = timing.is_some();
        let groups = &self.groups;
        let routes = &self.routes;
        let cpu_groups = &self.cpu_groups;
        self.activated
            .par_chunks_exact_mut(ROW_BLOCK * lanes)
            .enumerate()
            .try_for_each(|(job, output)| -> Result<()> {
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
                let mut token_inputs = [&[][..]; BATCH];
                for (dest, &(_, rank)) in token_inputs.iter_mut().zip(ranks) {
                    let start = rank / top * width;
                    *dest = inputs.get(start..start + width).context("gate input row")?;
                }
                let inputs = token_inputs.get(..ranks.len()).context("gate input tile")?;
                let rows = ROW_BLOCK.min(hidden - row);
                let start = group.expert * 2 * hidden + row;
                let factor = gate_up.factor(group.expert)?;
                let gates = gate_up.rows(start..start + rows)?;
                let ups = gate_up.rows(start + hidden..start + hidden + rows)?;
                for (output, (gate, up)) in output.chunks_exact_mut(lanes).zip(gates.zip(ups)) {
                    let mut up_values = [0.0; BATCH];
                    gate_up.dot(gate, inputs, output, factor);
                    gate_up.dot(up, inputs, &mut up_values, factor);
                    for (gate, up) in output.iter_mut().zip(up_values).take(inputs.len()) {
                        *gate = situ_value(config, *gate, up);
                    }
                }
                Ok(())
            })?;

        self.projected_inputs
            .par_chunks_exact_mut(lanes * hidden)
            .zip(self.activated.par_chunks_exact(hidden_stride * lanes))
            .for_each(|(inputs, output)| {
                for (lane, inputs) in inputs.chunks_exact_mut(hidden).enumerate() {
                    for (dest, row) in inputs.iter_mut().zip(output.chunks_exact(lanes)) {
                        if let Some(&value) = row.get(lane) {
                            *dest = value;
                        }
                    }
                }
            });

        let projected_inputs = &self.projected_inputs;
        self.cpu_output
            .par_chunks_exact_mut(ROW_BLOCK * lanes)
            .enumerate()
            .try_for_each(|(job, output)| -> Result<()> {
                let row = job * ROW_BLOCK % width_stride;
                let cpu_index = job * ROW_BLOCK / width_stride;
                let group_index = cpu_groups.get(cpu_index).context("down job")?;
                let group = groups.get(*group_index).context("down expert group")?;
                let input_begin = cpu_index * lanes * hidden;
                let inputs = projected_inputs
                    .get(input_begin..input_begin + group.routes.len() * hidden)
                    .context("down input rows")?;
                let mut token_inputs = [&[][..]; BATCH];
                for (dest, input) in token_inputs.iter_mut().zip(inputs.chunks_exact(hidden)) {
                    *dest = input;
                }
                let inputs = token_inputs
                    .get(..group.routes.len())
                    .context("down input tile")?;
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
        gpu_outputs: [Option<&[f32]>; 2],
        output: &mut [f32],
    ) -> Result<()> {
        let stride = width.next_multiple_of(ROW_BLOCK);
        for (token, (dest, (ranks, scales))) in output
            .chunks_exact_mut(width)
            .zip(self.ranks.chunks_exact(top).zip(scales.chunks_exact(top)))
            .enumerate()
        {
            dest.fill(0.0);
            // Route rank controls the FP32 accumulation order across both devices.
            for (rank, (&source, &scale)) in ranks.iter().zip(scales).enumerate() {
                match source {
                    RouteOutput::Cpu(group, lane) => {
                        let lanes = self.lanes;
                        let start = group * stride * lanes;
                        let values = self
                            .cpu_output
                            .get(start..start + width * lanes)
                            .context("expert output")?;
                        for (dest, value) in dest.iter_mut().zip(values.chunks_exact(lanes)) {
                            *dest += value.get(lane).context("expert output lane")? * scale;
                        }
                    }
                    RouteOutput::Gpu(device) => {
                        let start = (token * top + rank) * width;
                        let values = gpu_outputs
                            .get(device)
                            .copied()
                            .flatten()
                            .and_then(|values| values.get(start..start + width))
                            .context("GPU expert output")?;
                        for (dest, value) in dest.iter_mut().zip(values) {
                            *dest += value * scale;
                        }
                    }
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
    fn grouping_preserves_every_route_rank() -> Result<()> {
        let mut work = ExpertWork::default();
        work.group(&[5, 3, 3, 1, 1, 5]);
        let groups = work
            .groups
            .iter()
            .map(|group| {
                Ok((
                    group.expert,
                    work.route_positions(group)?.collect::<Vec<_>>(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(groups, [(1, vec![3, 4]), (3, vec![1, 2]), (5, vec![0, 5])]);
        Ok(())
    }
}
