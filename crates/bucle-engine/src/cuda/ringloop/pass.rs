use std::ops::Range;

use anyhow::{Context, Result, ensure};
use cudarc::driver::{LaunchConfig, PushKernelArg};

use super::{Controller, Device, RingLoopCudaState, THREADS, Vector, grid, launch, ringloop};
use crate::{cuda::MIX_THREADS, schedule::Visit};

pub(super) struct PassSchedule {
    visits: Vec<Visit>,
    core: Range<usize>,
    passes: usize,
}

pub struct PassBank {
    values: Vector,
    width: u32,
    batch: u32,
    depth: u32,
}

pub struct ControlledInput {
    pub message: Vector,
    pub delta: Vector,
    pub norm_input: Vector,
}

#[derive(Clone, Copy)]
enum Site {
    Attention,
    Ffn,
}

impl PassSchedule {
    pub(super) fn new(model: &ringloop::RingLoopModel) -> Self {
        let config = model.config();
        Self {
            visits: model.schedule().visits().to_vec(),
            core: config.loop_start..config.loop_end,
            passes: config.passes,
        }
    }
}

impl RingLoopCudaState {
    pub fn run_chunk(
        &mut self,
        mut hidden: Vector,
        mut run_visit: impl FnMut(&mut Self, Visit, Vector, Option<&PassBank>) -> Result<Vector>,
    ) -> Result<Vector> {
        let len = hidden.len();
        let batch = self.hidden_batch(len)?;
        let width = self.head.width;
        let core = self.pass_schedule.core.clone();
        let passes = self.pass_schedule.passes;
        let mut prelude = None;
        let mut previous_bank = None;
        let mut current_bank = None;
        for index in 0..self.pass_schedule.visits.len() {
            let visit = self
                .pass_schedule
                .visits
                .get(index)
                .copied()
                .context("missing RingLoop visit")?;
            if passes > 1 && visit.layer == core.start {
                if visit.pass == 0 {
                    prelude = Some(self.device.stream.clone_dtod(&hidden)?);
                } else {
                    hidden = self
                        .device
                        .stream
                        .clone_dtod(prelude.as_ref().context("missing RingLoop prelude")?)?;
                    std::mem::swap(&mut previous_bank, &mut current_bank);
                }
            }
            let bank = if visit.pass > 0 {
                Some(
                    previous_bank
                        .as_ref()
                        .context("missing RingLoop pass bank")?,
                )
            } else {
                None
            };
            hidden = run_visit(self, visit, hidden, bank)?;
            ensure!(hidden.len() == len, "invalid RingLoop visit output shape");
            if core.contains(&visit.layer) && visit.pass + 1 < passes {
                if current_bank.is_none() {
                    current_bank = Some(PassBank::new(&self.device, width, batch, core.len())?);
                }
                let bank = current_bank
                    .as_mut()
                    .context("missing RingLoop pass bank")?;
                bank.store(&self.device, visit.layer - core.start, &hidden)?;
            }
        }
        Ok(hidden)
    }

    pub fn prepare_attention_input(
        &self,
        visit: Visit,
        input: &Vector,
        bank: Option<&PassBank>,
    ) -> Result<Option<ControlledInput>> {
        self.prepare_input(visit, input, bank, Site::Attention)
    }

    pub fn prepare_ffn_input(
        &self,
        visit: Visit,
        input: &Vector,
        bank: Option<&PassBank>,
    ) -> Result<Option<ControlledInput>> {
        self.prepare_input(visit, input, bank, Site::Ffn)
    }

    fn prepare_input(
        &self,
        visit: Visit,
        input: &Vector,
        bank: Option<&PassBank>,
        site: Site,
    ) -> Result<Option<ControlledInput>> {
        let layer = self
            .layers
            .get(visit.layer)
            .context("invalid physical layer")?;
        let Some(weights) = layer.loop_weights.as_ref().filter(|_| visit.pass > 0) else {
            return Ok(None);
        };
        let bank = bank.context("missing RingLoop pass bank")?;
        let width = self.head.width;
        let batch = self.hidden_batch(input.len())?;
        ensure!(
            bank.width == width && bank.batch == batch,
            "RingLoop pass bank and controller input shapes differ"
        );
        let (query_row, controller) = match site {
            Site::Attention => (0, &weights.attention),
            Site::Ffn => (1, &weights.ffn),
        };
        let message = bank.read(&self.device, &weights.message_queries, query_row)?;
        controller
            .apply(&self.device, input, message, width, batch)
            .map(Some)
    }
}

impl PassBank {
    fn new(device: &Device, width: u32, batch: u32, depth: usize) -> Result<Self> {
        let count = (width as usize * batch as usize)
            .checked_mul(depth)
            .context("RingLoop pass bank size overflow")?;
        Ok(Self {
            values: device.buffer(count)?,
            width,
            batch,
            depth: u32::try_from(depth)?,
        })
    }

    fn store(&mut self, device: &Device, depth: usize, rows: &Vector) -> Result<()> {
        let len = self.width as usize * self.batch as usize;
        let mut destination = self
            .values
            .try_slice_mut(depth * len..(depth + 1) * len)
            .context("invalid RingLoop bank depth")?;
        device.stream.memcpy_dtod(rows, &mut destination)?;
        Ok(())
    }

    fn read(&self, device: &Device, queries: &Vector, row: usize) -> Result<Vector> {
        let width = self.width as usize;
        let query = queries
            .try_slice(row * width..(row + 1) * width)
            .context("missing RingLoop message query")?;
        let mut scores = device.buffer::<f32>(self.depth as usize * self.batch as usize)?;
        let mut message = device.buffer(width * self.batch as usize)?;
        launch!(
            device,
            ringloop_bank_scores,
            grid(self.depth, self.batch, 0),
            &self.values,
            &query,
            &mut scores,
            &self.width
        );
        launch!(
            device,
            ringloop_bank_read,
            grid(self.width.div_ceil(THREADS), self.batch, self.depth * 4),
            &self.values,
            &scores,
            &mut message,
            &self.width,
            &self.depth
        );
        Ok(message)
    }
}

impl Controller {
    fn apply(
        &self,
        device: &Device,
        input: &Vector,
        message: Vector,
        width: u32,
        batch: u32,
    ) -> Result<ControlledInput> {
        let len = input.len();
        let mut pair = device.buffer::<f32>(2 * len)?;
        launch!(
            device,
            controller_pair,
            LaunchConfig {
                grid_dim: (batch, 2, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            input,
            &message,
            &mut pair,
            &width
        );
        let rank = device.mat(&self.down, &pair, (batch, false))?;
        let gain_forget = device.mat(&self.gain_forget, &rank, (batch, false))?;
        let mut delta = device.buffer(len)?;
        let mut norm_input = device.buffer(len)?;
        launch!(
            device,
            ringloop_controller_blend,
            grid(width.div_ceil(THREADS), batch, 0),
            input,
            &message,
            &gain_forget,
            &mut delta,
            &mut norm_input,
            &width
        );
        Ok(ControlledInput {
            message,
            delta,
            norm_input,
        })
    }
}
