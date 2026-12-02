use anyhow::{Context, Result, ensure};
use cudarc::driver::PushKernelArg;

use super::{Device, Matrix, PrefillActivations, THREADS, Vector, grid, launch};
use crate::{ringloop, tensor::Tensor};

mod attention;
mod pass;
#[cfg(test)]
mod tests;

pub struct RingLoopCudaState {
    device: Device,
    embedding: Matrix,
    output_norm: Vector,
    head: Matrix,
    layers: Vec<Layer>,
    attention: attention::Attention,
    pass_schedule: pass::PassSchedule,
    epsilon: f32,
}

struct Layer {
    attention_norm: Vector,
    qkv: Matrix,
    q_norm: Vector,
    k_norm: Vector,
    attention_output: Matrix,
    ffn_norm: Vector,
    ffn: Ffn,
    loop_weights: Option<LoopWeights>,
}

enum Ffn {
    Dense(Projection),
    Moe {
        router: Matrix,
        expert_bias: Vector,
        shared: Projection,
    },
}

struct Projection {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

struct LoopWeights {
    message_queries: Vector,
    attention: Controller,
    ffn: Controller,
}

struct Controller {
    down: Matrix,
    gain_forget: Matrix,
}

impl RingLoopCudaState {
    pub fn new(model: &ringloop::RingLoopModel) -> Result<Self> {
        Self::with_context(model, model.config().context)
    }

    pub fn with_context(model: &ringloop::RingLoopModel, capacity: usize) -> Result<Self> {
        Self::with_page_rows(model, capacity, super::KV_PAGE)
    }

    fn with_page_rows(
        model: &ringloop::RingLoopModel,
        capacity: usize,
        page_rows: usize,
    ) -> Result<Self> {
        let mut device = Device::new(0)?;
        device.prefill_activations = PrefillActivations::F32;
        let attention = attention::Attention::new(&device, model, capacity, page_rows)?;
        let weights = &model.weights;
        let map = &weights.map;
        let embedding = device
            .matrix_raw(map, weights.embedding)
            .context("uploading RingLoop token embedding")?;
        let output_norm = upload_vector(&device, map, weights.output_norm)
            .context("uploading RingLoop output norm")?;
        let head = device
            .matrix(map, weights.head)
            .context("uploading RingLoop head")?;
        let layers = weights
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                Layer::upload(&device, map, layer)
                    .with_context(|| format!("uploading RingLoop physical layer {index}"))
            })
            .collect::<Result<_>>()?;
        device.stream.synchronize()?;
        Ok(Self {
            device,
            embedding,
            output_norm,
            head,
            layers,
            attention,
            pass_schedule: pass::PassSchedule::new(model),
            epsilon: model.config().epsilon,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.embedding.data.len()
            + vector_bytes(&self.output_norm)
            + self.head.data.len()
            + self.layers.iter().map(Layer::weight_bytes).sum::<usize>()
    }

    pub fn embedding(&self, ids: &[usize]) -> Result<Vec<f32>> {
        Self::batch_size(ids.len())?;
        ensure!(
            ids.iter().all(|&id| id < self.embedding.rows as usize),
            "token ID outside vocabulary 0..{}",
            self.embedding.rows
        );
        let output = self.device.gather(&self.embedding, ids)?;
        Ok(self.device.stream.clone_dtoh(&output)?)
    }

    pub fn rms_norm(&self, input: &[f32]) -> Result<Vec<f32>> {
        let width = self.head.width;
        let (input, batch) = self.upload_hidden(input)?;
        let output = self.device.norm(
            &input,
            Some(&self.output_norm),
            (width, batch),
            self.epsilon,
        )?;
        Ok(self.device.stream.clone_dtoh(&output)?)
    }

    pub fn dense_or_shared_ffn(&self, layer: usize, input: &[f32]) -> Result<Vec<f32>> {
        let layer = self.layers.get(layer).context("invalid physical layer")?;
        let projection = match &layer.ffn {
            Ffn::Dense(dense) => dense,
            Ffn::Moe { shared, .. } => shared,
        };
        let (input, batch) = self.upload_hidden(input)?;
        let output = projection.swiglu(&self.device, &input, batch)?;
        Ok(self.device.stream.clone_dtoh(&output)?)
    }

    pub fn head(&self, input: &[f32]) -> Result<Vec<f32>> {
        let (input, batch) = self.upload_hidden(input)?;
        let output = self.device.mat(&self.head, &input, (batch, false))?;
        Ok(self.device.stream.clone_dtoh(&output)?)
    }

    fn upload_hidden(&self, input: &[f32]) -> Result<(Vector, u32)> {
        let batch = self.hidden_batch(input.len())?;
        Ok((self.device.stream.clone_htod(input)?, batch))
    }

    fn hidden_batch(&self, len: usize) -> Result<u32> {
        let width = self.head.width as usize;
        ensure!(
            len <= u32::MAX as usize && len.is_multiple_of(width),
            "expected complete RingLoop hidden rows of width {width} within the CUDA size limit"
        );
        Self::batch_size(len / width)
    }

    fn batch_size(rows: usize) -> Result<u32> {
        ensure!(
            (1..=u16::MAX as usize).contains(&rows),
            "CUDA batch must contain 1 to {} rows",
            u16::MAX
        );
        Ok(rows as u32)
    }
}

impl Layer {
    fn upload(device: &Device, map: &[u8], layer: &ringloop::Layer) -> Result<Self> {
        let vector = |tensor| upload_vector(device, map, tensor);
        let matrix = |tensor| device.matrix(map, tensor);
        let ffn = match &layer.ffn {
            ringloop::Ffn::Dense(dense) => Ffn::Dense(Projection::upload(device, map, dense)?),
            ringloop::Ffn::Moe {
                router,
                expert_bias,
                shared,
                ..
            } => Ffn::Moe {
                router: matrix(*router)?,
                expert_bias: vector(*expert_bias)?,
                shared: Projection::upload(device, map, shared)?,
            },
        };
        let loop_weights = layer
            .loop_weights
            .as_ref()
            .map(|weights| -> Result<_> {
                let controller = |controller: &ringloop::Controller| -> Result<_> {
                    Ok(Controller {
                        down: matrix(controller.down)?,
                        gain_forget: device.stacked(map, controller.gain, controller.forget)?,
                    })
                };
                Ok(LoopWeights {
                    message_queries: vector(weights.message_queries)?,
                    attention: controller(&weights.attention)?,
                    ffn: controller(&weights.ffn)?,
                })
            })
            .transpose()?;
        Ok(Self {
            attention_norm: vector(layer.attention_norm)?,
            qkv: matrix(layer.qkv)?,
            q_norm: vector(layer.q_norm)?,
            k_norm: vector(layer.k_norm)?,
            attention_output: matrix(layer.attention_output)?,
            ffn_norm: vector(layer.ffn_norm)?,
            ffn,
            loop_weights,
        })
    }

    fn weight_bytes(&self) -> usize {
        let ffn = match &self.ffn {
            Ffn::Dense(dense) => dense.weight_bytes(),
            Ffn::Moe {
                router,
                expert_bias,
                shared,
            } => router.data.len() + vector_bytes(expert_bias) + shared.weight_bytes(),
        };
        let loop_bytes = self.loop_weights.as_ref().map_or(0, |weights| {
            vector_bytes(&weights.message_queries)
                + weights.attention.weight_bytes()
                + weights.ffn.weight_bytes()
        });
        vector_bytes(&self.attention_norm)
            + self.qkv.data.len()
            + vector_bytes(&self.q_norm)
            + vector_bytes(&self.k_norm)
            + self.attention_output.data.len()
            + vector_bytes(&self.ffn_norm)
            + ffn
            + loop_bytes
    }
}

impl Projection {
    fn upload(device: &Device, map: &[u8], projection: &ringloop::Projection) -> Result<Self> {
        Ok(Self {
            gate: device.matrix(map, projection.gate)?,
            up: device.matrix(map, projection.up)?,
            down: device.matrix(map, projection.down)?,
        })
    }

    fn swiglu(&self, device: &Device, input: &Vector, batch: u32) -> Result<Vector> {
        let shape = (batch, false);
        let mut gate = device.mat(&self.gate, input, shape)?;
        let up = device.mat(&self.up, input, shape)?;
        let width = self.gate.rows;
        launch!(
            device,
            ringloop_swiglu,
            grid(width.div_ceil(THREADS), batch, 0),
            &mut gate,
            &up,
            &width
        );
        device.mat(&self.down, &gate, shape)
    }

    fn weight_bytes(&self) -> usize {
        self.gate.data.len() + self.up.data.len() + self.down.data.len()
    }
}

impl Controller {
    fn weight_bytes(&self) -> usize {
        self.down.data.len() + self.gain_forget.data.len()
    }
}

fn upload_vector(device: &Device, map: &[u8], tensor: Tensor) -> Result<Vector> {
    Ok(device.stream.clone_htod(&tensor.values(map)?)?)
}

fn vector_bytes(vector: &Vector) -> usize {
    vector.len() * size_of::<f32>()
}
