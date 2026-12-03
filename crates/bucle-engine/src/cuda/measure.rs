use std::time::Instant;

use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, PushKernelArg, sys::CUevent_flags};

use crate::{
    Model,
    model::{Config, Layer},
};

use super::{
    DeviceCosts, ExpertCosts, HostCosts, Vector,
    device::{Device, THREADS, grid, launch},
    expert_cache::{ExpertTask, expert_part_bytes, expert_shapes, expert_task_words},
    expert_formats,
    experts::{ExpertWeights, ExpertWork},
    pool::Pool,
    weights::repack_expert_part,
};

const EXPERTS: usize = 8;
const TOKENS: usize = 64;
const UPLOAD_BYTES: usize = 64 * 1024 * 1024;
const PEER_TOKENS: usize = 256;
const RUNS: usize = 5;

fn median(mut run: impl FnMut() -> Result<u64>) -> Result<u64> {
    let mut times = [0; RUNS];
    for time in &mut times {
        *time = run()?;
    }
    times.sort_unstable();
    times
        .get(RUNS / 2)
        .copied()
        .context("missing median sample")
}

fn gpu_ns(stream: &CudaStream, mut run: impl FnMut() -> Result<()>) -> Result<u64> {
    run()?;
    stream.synchronize()?;
    let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
    let start = stream.context().new_event(flags)?;
    let end = stream.context().new_event(flags)?;
    median(|| {
        start.record(stream)?;
        run()?;
        end.record(stream)?;
        Ok((f64::from(start.elapsed_ms(&end)?) * 1_000_000.0).ceil() as u64)
    })
}

fn cpu_cost(model: &Model, layer: &Layer) -> Result<HostCosts> {
    let weights = ExpertWeights {
        gate_up: layer.gate_up.expert_rows(model.expert_map())?,
        down: layer.down.expert_rows(model.expert_map())?,
        hidden: layer.expert_width,
        top: 1,
    };
    let inputs = vec![0.125; TOKENS * model.config.width];
    let mut work = ExpertWork::default();
    work.group(&[0; TOKENS], weights.top);
    work.cpu_input_rows(weights.top)?;
    work.compute(&model.config, &weights, &inputs, None)?;
    let ns = median(|| {
        let start = Instant::now();
        work.compute(&model.config, &weights, &inputs, None)?;
        Ok(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
    })?;
    Ok(HostCosts {
        cpu_ns_per_route: ns.div_ceil(TOKENS as u64).max(1),
    })
}

struct PackedExpert {
    gate: Vec<u8>,
    down: Vec<u8>,
    kinds: (u32, u32),
}

fn repack(model: &Model, layer: &Layer, count: usize) -> Result<Vec<PackedExpert>> {
    let (gate_shape, down_shape) = expert_shapes(model, layer);
    let (gate_bytes, down_bytes) = expert_part_bytes(model, layer);
    let map = model.expert_map();
    (0..count)
        .map(|expert| {
            let mut gate = vec![0; gate_bytes];
            let mut down = vec![0; down_bytes];
            let kinds = (
                repack_expert_part(layer.gate_up, map, expert, gate_shape, &mut gate)?,
                repack_expert_part(layer.down, map, expert, down_shape, &mut down)?,
            );
            Ok(PackedExpert { gate, down, kinds })
        })
        .collect()
}

struct ExpertBatch {
    tasks: CudaSlice<u64>,
    gates: Vector,
    active: Vector,
    values: Vector,
    experts: u32,
    tokens: u32,
}

impl ExpertBatch {
    fn new(
        device: &Device,
        weights: &[(CudaSlice<u8>, CudaSlice<u8>)],
        (width, hidden): (usize, usize),
        tokens: usize,
    ) -> Result<Self> {
        let routes = tokens * weights.len();
        let tasks = weights
            .iter()
            .enumerate()
            .map(|(expert, (gate, down))| ExpertTask {
                gate_up: gate.device_ptr(&device.stream).0,
                down: down.device_ptr(&device.stream).0,
                start: (expert * tokens) as u32,
                count: tokens as u32,
            })
            .collect();
        Ok(Self {
            tasks: device
                .stream
                .clone_htod(&expert_task_words(&[tasks, Vec::new()]))?,
            gates: device.buffer(2 * hidden * routes)?,
            active: device.buffer(hidden * routes)?,
            values: device.buffer(width * routes)?,
            experts: weights.len() as u32,
            tokens: tokens as u32,
        })
    }

    fn run(
        &mut self,
        device: &Device,
        input: &Vector,
        config: &Config,
        hidden: u32,
        kinds: (u32, u32),
    ) -> Result<()> {
        let width = config.width as u32;
        let split = 2 * self.experts as usize;
        let tiled = self.tokens > 1;
        let shape = (self.tokens, self.experts);
        device.experts(
            kinds.0,
            &self.tasks.try_slice(..split).context("sample gate tasks")?,
            &input.as_view(),
            &mut self.gates,
            (width, 2 * hidden),
            shape,
            (tiled, !tiled),
        )?;
        launch!(
            device,
            expert_situ,
            grid(hidden.div_ceil(THREADS), self.tokens * self.experts, 0),
            &self.gates,
            &mut self.active,
            &hidden,
            &config.beta,
            &config.linear_beta
        );
        device.experts(
            kinds.1,
            &self.tasks.try_slice(split..).context("sample down tasks")?,
            &self.active.as_view(),
            &mut self.values,
            (hidden, width),
            shape,
            (tiled, false),
        )
    }
}

fn expert_ns(
    device: &Device,
    config: &Config,
    layer: &Layer,
    packed: &[PackedExpert],
    prefill_experts: usize,
) -> Result<(u64, u64)> {
    let stream = &device.stream;
    let weights = packed
        .iter()
        .map(|expert| {
            Ok((
                stream.clone_htod(&expert.gate)?,
                stream.clone_htod(&expert.down)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let kinds = packed
        .first()
        .context("no packed experts to measure")?
        .kinds;
    let width = config.width as u32;
    let hidden = layer.expert_width as u32;
    let dims = (config.width, layer.expert_width);
    let input_row = vec![0.125f32; config.width];

    let prefill = {
        let mut batch = ExpertBatch::new(
            device,
            weights
                .get(..prefill_experts)
                .context("prefill sample experts")?,
            dims,
            TOKENS,
        )?;
        let routes = batch.tokens * batch.experts;
        let ranks = (0..batch.experts)
            .flat_map(|expert| (0..batch.tokens).map(move |token| token * batch.experts + expert))
            .collect::<Vec<_>>();
        let input = stream.clone_htod(&input_row.repeat(TOKENS))?;
        let ranks = stream.clone_htod(&ranks)?;
        let mut gathered = device.buffer(config.width * routes as usize)?;
        let mut output = device.buffer::<f32>(config.width * routes as usize)?;
        let rows_grid = grid(width.div_ceil(THREADS), routes, 0);
        let elapsed = gpu_ns(stream, || {
            launch!(
                device,
                expert_gather,
                rows_grid,
                &input,
                &ranks,
                &mut gathered,
                &0u32,
                &width,
                &batch.experts
            );
            batch.run(device, &gathered, config, hidden, kinds)?;
            launch!(
                device,
                expert_scatter,
                rows_grid,
                &batch.values,
                &ranks,
                &mut output,
                &0u32,
                &width
            );
            Ok(())
        })?;
        elapsed.div_ceil(u64::from(routes)).max(1)
    };

    let decode_experts = layer.experts_used;
    let mut batch = ExpertBatch::new(
        device,
        weights
            .get(..decode_experts)
            .context("decode sample experts")?,
        dims,
        1,
    )?;
    let input = stream.clone_htod(&input_row)?;
    let decode = gpu_ns(stream, || batch.run(device, &input, config, hidden, kinds))?;
    Ok((prefill, decode.div_ceil(decode_experts as u64).max(1)))
}

fn upload_cost(device: &Device) -> Result<u64> {
    let host = device.pinned::<u8>(UPLOAD_BYTES)?;
    let mut target = device.buffer(UPLOAD_BYTES)?;
    let ns = gpu_ns(&device.stream, || {
        Ok(device.stream.memcpy_htod(&host, &mut target)?)
    })?;
    Ok(ns
        .saturating_mul(1_000)
        .div_ceil(UPLOAD_BYTES as u64)
        .max(1))
}

fn peer_cost(device: &Device, source: &Vector) -> Result<u64> {
    let stream = &device.stream;
    let mut target = device.buffer(source.len())?;
    let mut host = device.pinned::<f32>(source.len())?;
    let measured = gpu_ns(stream, || {
        stream.memcpy_dtod(source, &mut target)?;
        Ok(stream.memcpy_dtoh(&target, &mut host)?)
    });
    let synchronized = stream.synchronize();
    let ns = measured?;
    synchronized?;
    let bytes = 2 * host.num_bytes() as u64;
    Ok(ns.saturating_mul(1_000).div_ceil(bytes).max(1))
}

fn copy_costs(device: &Device, peer_source: Option<&Vector>) -> Result<(u64, Option<u64>)> {
    let upload_ps_per_byte = upload_cost(device)?;
    let peer_ps_per_byte = peer_source
        .map(|source| peer_cost(device, source))
        .transpose()?;
    Ok((upload_ps_per_byte, peer_ps_per_byte))
}

pub(super) fn costs(pool: &Pool, model: &Model) -> Result<(Vec<DeviceCosts>, HostCosts)> {
    let formats = expert_formats(model);
    let first = formats
        .first()
        .context("model has no expert layer to measure")?;
    let layer = model
        .layers
        .get(first.first_layer)
        .context("first expert layer of the model")?;
    let primary = pool.primary().on_new_stream()?;
    let mut devices = Vec::with_capacity(pool.len());
    devices.push(primary);
    for (ordinal, device) in pool.peers() {
        devices.push(
            device
                .on_new_stream()
                .with_context(|| format!("measure CUDA device {ordinal} costs"))?,
        );
    }
    let measured = (|| {
        let source = if devices.len() > 1 {
            let primary = devices.first().context("missing primary CUDA device")?;
            Some(
                primary
                    .stream
                    .alloc_zeros::<f32>(model.config.width * PEER_TOKENS)?,
            )
        } else {
            None
        };
        let mut copies = Vec::with_capacity(devices.len());
        for (ordinal, device) in devices.iter().enumerate() {
            let peer_source = if ordinal == 0 { None } else { source.as_ref() };
            copies.push(copy_costs(device, peer_source)?);
        }
        let mut experts = (0..devices.len())
            .map(|_| Vec::with_capacity(formats.len()))
            .collect::<Vec<Vec<ExpertCosts>>>();
        for format in &formats {
            let layer = model
                .layers
                .get(format.first_layer)
                .with_context(|| format!("first layer of expert format {}", format.format))?;
            let prefill_experts = EXPERTS.min(layer.router.rows());
            let packed = repack(model, layer, prefill_experts.max(layer.experts_used))?;
            for (ordinal, device) in devices.iter().enumerate() {
                let (prefill_ns_per_route, decode_ns_per_hit) =
                    expert_ns(device, &model.config, layer, &packed, prefill_experts)
                        .with_context(|| {
                            format!(
                                "measure CUDA device {ordinal} expert format {}",
                                format.format
                            )
                        })?;
                experts
                    .get_mut(ordinal)
                    .context("expert cost device")?
                    .push(ExpertCosts {
                        format: format.format.clone(),
                        prefill_ns_per_route,
                        decode_ns_per_hit,
                    });
            }
        }
        Ok::<_, anyhow::Error>(
            devices
                .iter()
                .zip(copies)
                .zip(experts)
                .map(
                    |((_, (upload_ps_per_byte, peer_ps_per_byte)), experts)| DeviceCosts {
                        experts,
                        upload_ps_per_byte,
                        peer_ps_per_byte,
                    },
                )
                .collect::<Vec<_>>(),
        )
    })();
    let synchronized = devices
        .iter()
        .try_for_each(|device| device.stream.synchronize());
    let devices = measured?;
    synchronized?;
    Ok((devices, cpu_cost(model, layer)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{CudaState, profile::validate_costs};

    fn free_vram(pool: &Pool) -> Result<Vec<usize>> {
        pool.devices()
            .map(|device| {
                let context = device.stream.context();
                context.synchronize()?;
                Ok(context.mem_get_info()?.0)
            })
            .collect()
    }

    #[test]
    #[ignore = "requires BUCLE_TEST_MODEL and two CUDA devices"]
    fn measure_costs_preserves_state_and_releases_vram() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let model = Model::load(path)?;
        let mut state = CudaState::with_expert_cache(&model, 64, false, &[64, 64])?;
        let before = state.estimated_costs();
        let formats = super::super::expert_formats(&model);
        assert!(!formats.is_empty());
        let free = free_vram(&state.stage.pool)?;
        let (devices, host) = state.measure_costs(&model)?;
        assert_eq!(free_vram(&state.stage.pool)?, free);
        assert_eq!(state.estimated_costs(), before);
        assert_eq!(state.position, 0);
        validate_costs(&devices, 2, &formats)?;
        for device in &devices {
            assert_eq!(device.experts.len(), formats.len());
            assert!(
                device
                    .experts
                    .iter()
                    .zip(&formats)
                    .all(|(cost, format)| cost.format == format.format)
            );
        }
        assert!(host.cpu_ns_per_route > 0);
        assert!(state.apply_costs(&devices[..1]).is_err());
        let mut invalid = devices.clone();
        invalid[1].experts[0].decode_ns_per_hit = 0;
        assert!(state.apply_costs(&invalid).is_err());
        assert_eq!(state.estimated_costs(), before);
        state.apply_costs(&devices)?;
        let after = state.estimated_costs();
        for ((before, after), costs) in before.iter().zip(&after).zip(&devices) {
            assert_eq!(after.experts.len(), formats.len());
            for ((before, after), cost) in before
                .experts
                .iter()
                .zip(&after.experts)
                .zip(&costs.experts)
            {
                assert_eq!(after.format, cost.format);
                assert_eq!(after.prefill_ns_per_route, before.prefill_ns_per_route);
                assert_eq!(after.decode_ns_per_hit, before.decode_ns_per_hit);
            }
            assert_eq!(after.upload_ps_per_byte, costs.upload_ps_per_byte);
            assert_eq!(after.peer_ps_per_byte, costs.peer_ps_per_byte);
        }
        Ok(())
    }
}
