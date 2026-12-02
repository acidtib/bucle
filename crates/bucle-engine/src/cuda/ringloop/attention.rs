use anyhow::{Context, Result, ensure};
use cudarc::driver::PushKernelArg;

use super::{Device, Layer, RingLoopCudaState, THREADS, Vector, grid, launch, ringloop};
use crate::KvFormat;
use crate::cuda::{ATTEND_SPLIT, ContextCapacity, FULL_PREFILL_PAIR_BUDGET, KvPages, SPLIT_BATCH};

const TILED_HEADS: u32 = 32;

pub(super) struct Attention {
    pub(super) slots: Vec<Slot>,
    shape: Shape,
    frequencies: Vector,
}

pub(super) struct Slot {
    pub(super) layer: usize,
    pub(super) pages: KvPages,
    pub(super) written: u32,
}

struct Shape {
    width: u32,
    heads: u32,
    kv_heads: u32,
    rope_half: u32,
    epsilon: f32,
}

pub(super) struct Qkv {
    pub(super) queries: Vector,
    pub(super) keys: Vector,
    pub(super) values: Vector,
}

impl RingLoopCudaState {
    pub fn attention(&mut self, slot: usize, position: usize, normed: &[f32]) -> Result<Vec<f32>> {
        let (input, batch) = self.upload_hidden(normed)?;
        let position = u32::try_from(position).context("invalid RingLoop attention position")?;
        let slot = self
            .attention
            .slots
            .get_mut(slot)
            .context("invalid RingLoop visit slot")?;
        let layer = self
            .layers
            .get(slot.layer)
            .context("invalid physical layer")?;
        let shape = &self.attention.shape;
        let device = &self.device;
        let end = slot.end(position, batch)?;
        let qkv = shape.project(
            device,
            layer,
            &input,
            &self.attention.frequencies,
            (position, batch),
        )?;
        let output = slot.attend(device, shape, &qkv, (position, batch, end))?;
        let output = device.mat(&layer.attention_output, &output, (batch, false))?;
        let output = device.stream.clone_dtoh(&output)?;
        slot.written = end;
        Ok(output)
    }
}

impl Attention {
    pub(super) fn new(
        device: &Device,
        model: &ringloop::RingLoopModel,
        capacity: usize,
        page_rows: usize,
    ) -> Result<Self> {
        let config = model.config();
        ensure!(
            config.head_width == THREADS as usize && config.heads / config.kv_heads <= 4,
            "RingLoop CUDA requires 128 channels per head and at most four query heads per K/V head"
        );
        let heads = u32::try_from(config.heads)?;
        let kv_heads = u32::try_from(config.kv_heads)?;
        ensure!(
            u64::from(heads) + 2 * u64::from(kv_heads) <= u64::from(u32::MAX / THREADS),
            "RingLoop CUDA QKV row is too wide"
        );
        ensure!(
            (1..=config.context).contains(&capacity)
                && capacity.div_ceil(ATTEND_SPLIT as usize) <= u16::MAX as usize,
            "RingLoop CUDA context capacity {capacity} is out of range"
        );
        ensure!(
            page_rows > 0 && page_rows.is_multiple_of(ATTEND_SPLIT as usize),
            "RingLoop CUDA K/V page size must be a multiple of {ATTEND_SPLIT}"
        );
        let context = ContextCapacity {
            limit: capacity,
            page_rows,
            pages: 0,
            rotated: None,
            full_prefill: &[],
        };
        let slots = model
            .schedule()
            .physical_by_slot()
            .iter()
            .map(|&layer| {
                Ok(Slot {
                    layer,
                    pages: KvPages::planned(
                        device,
                        KvFormat::F32,
                        config.kv_heads * config.head_width,
                        context,
                        None,
                    )?,
                    written: 0,
                })
            })
            .collect::<Result<_>>()?;
        let frequencies: Vec<_> = (0..config.rope_width / 2)
            .map(|i| {
                config
                    .rope_base
                    .powf(-2.0 * i as f32 / config.rope_width as f32)
            })
            .collect();
        Ok(Self {
            slots,
            shape: Shape {
                width: THREADS,
                heads,
                kv_heads,
                rope_half: frequencies.len() as u32,
                epsilon: config.epsilon,
            },
            frequencies: device.stream.clone_htod(&frequencies)?,
        })
    }

    #[cfg(test)]
    pub(super) fn project(
        &self,
        device: &Device,
        layer: &Layer,
        input: &Vector,
        chunk: (u32, u32),
    ) -> Result<Qkv> {
        self.shape
            .project(device, layer, input, &self.frequencies, chunk)
    }
}

impl Shape {
    fn project(
        &self,
        device: &Device,
        layer: &Layer,
        input: &Vector,
        frequencies: &Vector,
        (position, batch): (u32, u32),
    ) -> Result<Qkv> {
        let qkv = device.mat(&layer.qkv, input, (batch, false))?;
        let kv_len = (self.width * self.kv_heads) as usize * batch as usize;
        let mut queries = device.buffer(input.len())?;
        let mut keys = device.buffer(kv_len)?;
        let mut values = device.buffer(kv_len)?;
        launch!(
            device,
            ringloop_qkv,
            grid(self.heads + 2 * self.kv_heads, batch, 0),
            &qkv,
            &layer.q_norm,
            &layer.k_norm,
            frequencies,
            &mut queries,
            &mut keys,
            &mut values,
            &self.heads,
            &self.kv_heads,
            &self.rope_half,
            &self.epsilon,
            &position
        );
        Ok(Qkv {
            queries,
            keys,
            values,
        })
    }
}

impl Slot {
    fn end(&self, position: u32, batch: u32) -> Result<u32> {
        ensure!(
            position == self.written,
            "RingLoop visit slot expects position {}, got {position}",
            self.written
        );
        position
            .checked_add(batch)
            .filter(|&end| end <= self.pages.capacity)
            .context("RingLoop CUDA context capacity exceeded")
    }

    fn attend(
        &mut self,
        device: &Device,
        shape: &Shape,
        qkv: &Qkv,
        (position, batch, end): (u32, u32, u32),
    ) -> Result<Vector> {
        let kv = &mut self.pages;
        let pages = kv.active(end);
        kv.add_pages(device, pages as usize)?;
        device.append_kv(&qkv.keys, &qkv.values, kv, (position, batch))?;

        let Shape {
            width,
            heads,
            kv_heads,
            ..
        } = *shape;
        let state_len = (width as usize + 2) * heads as usize * batch as usize;
        let partial = if batch <= SPLIT_BATCH {
            let splits = end.div_ceil(ATTEND_SPLIT);
            let mut blocks = device.buffer::<f32>(state_len * splits as usize)?;
            let mut dims = grid(kv_heads, batch, 0);
            dims.grid_dim.2 = splits;
            launch!(
                device,
                ringloop_attend_split,
                dims,
                &qkv.queries,
                &kv.table,
                &mut blocks,
                &kv.page_rows,
                &heads,
                &kv_heads,
                &position
            );
            if splits == 1 {
                blocks
            } else {
                let mut partial = device.buffer::<f32>(state_len * pages as usize)?;
                let per_page = kv.page_rows / ATTEND_SPLIT;
                let mut dims = grid(heads, batch, per_page.min(splits) * 4);
                dims.grid_dim.2 = pages;
                launch!(
                    device,
                    attend_page,
                    dims,
                    &blocks,
                    &mut partial,
                    &width,
                    &heads,
                    &splits,
                    &per_page,
                    &kv.index_address
                );
                partial
            }
        } else {
            let mut partial = device.buffer::<f32>(state_len * pages as usize)?;
            let tokens = TILED_HEADS / (heads / kv_heads);
            let mut dims = grid(kv_heads, 1, 0);
            dims.block_dim.0 = 2 * THREADS;
            dims.grid_dim.2 = pages;
            let blocks = batch.div_ceil(tokens);
            let blocks_per_launch =
                (FULL_PREFILL_PAIR_BUDGET / (u64::from(tokens) * u64::from(end))).max(1) as u32;
            let mut first = 0;
            while first < blocks {
                dims.grid_dim.1 = blocks_per_launch.min(blocks - first);
                launch!(
                    device,
                    ringloop_attend_tiled,
                    dims,
                    &qkv.queries,
                    &kv.table,
                    &mut partial,
                    &kv.page_rows,
                    &heads,
                    &kv_heads,
                    &position,
                    &batch,
                    &tokens,
                    &first
                );
                first += dims.grid_dim.1;
            }
            partial
        };
        let mut output = device.buffer(qkv.queries.len())?;
        launch!(
            device,
            ringloop_attend_merge,
            grid(heads, batch, 0),
            &partial,
            &mut output,
            &heads,
            &pages
        );
        Ok(output)
    }
}
