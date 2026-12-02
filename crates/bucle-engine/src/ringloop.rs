use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::{
    gguf::{self, Gguf, Value},
    schedule::Schedule,
    tensor::{Kind, Tensor},
};

const ARCHITECTURE: &str = "bailingmoe2_loop";

pub struct RingLoopModel {
    config: RingLoopConfig,
    schedule: Schedule,
    #[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
    pub(crate) weights: Weights,
}

#[derive(Debug, PartialEq)]
pub struct RingLoopConfig {
    pub width: usize,
    pub context: usize,
    pub vocab: usize,
    pub layers: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub rope_width: usize,
    pub rope_base: f32,
    pub epsilon: f32,
    pub dense_layers: usize,
    pub dense_width: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_width: usize,
    pub expert_groups: usize,
    pub expert_groups_used: usize,
    pub shared_experts: usize,
    pub shared_width: usize,
    pub expert_scale: f32,
}

struct Metadata<'a>(&'a HashMap<&'a str, Value<'a>>);

impl Metadata<'_> {
    fn count(&self, key: &str) -> Result<usize> {
        let key = format!("{ARCHITECTURE}.{key}");
        match self.0.get(key.as_str()) {
            Some(Value::U32(value)) => Ok(usize::try_from(*value)?),
            _ => bail!("expected uint32 metadata: {key}"),
        }
    }

    fn positive_float(&self, key: &str) -> Result<f32> {
        let key = format!("{ARCHITECTURE}.{key}");
        match self.0.get(key.as_str()) {
            Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
            _ => bail!("expected positive finite float32 metadata: {key}"),
        }
    }
}

impl RingLoopConfig {
    fn read(metadata: Metadata<'_>) -> Result<(Self, Schedule)> {
        let config = Self {
            width: metadata.count("embedding_length")?,
            context: metadata.count("context_length")?,
            vocab: metadata.count("vocab_size")?,
            layers: metadata.count("block_count")?,
            loop_start: metadata.count("loop.start")?,
            loop_end: metadata.count("loop.end")?,
            passes: metadata.count("loop.count")?,
            gate_rank: metadata.count("loop.gate_rank")?,
            heads: metadata.count("attention.head_count")?,
            kv_heads: metadata.count("attention.head_count_kv")?,
            head_width: metadata.count("attention.key_length")?,
            rope_width: metadata.count("rope.dimension_count")?,
            rope_base: metadata.positive_float("rope.freq_base")?,
            epsilon: metadata.positive_float("attention.layer_norm_rms_epsilon")?,
            dense_layers: metadata.count("leading_dense_block_count")?,
            dense_width: metadata.count("feed_forward_length")?,
            experts: metadata.count("expert_count")?,
            experts_used: metadata.count("expert_used_count")?,
            expert_width: metadata.count("expert_feed_forward_length")?,
            expert_groups: metadata.count("expert_group_count")?,
            expert_groups_used: metadata.count("expert_group_used_count")?,
            shared_experts: metadata.count("expert_shared_count")?,
            shared_width: metadata.count("expert_shared_feed_forward_length")?,
            expert_scale: metadata.positive_float("expert_weights_scale")?,
        };
        ensure!(
            config.width > 0 && config.context > 0 && config.vocab > 0,
            "{ARCHITECTURE}: embedding_length, context_length and vocab_size must be positive"
        );
        ensure!(
            config.gate_rank > 0,
            "{ARCHITECTURE}: loop.gate_rank must be positive"
        );
        let schedule = Schedule::new(
            config.loop_start,
            config.loop_end,
            config.passes,
            config.layers,
        )
        .with_context(|| {
            format!(
                "{ARCHITECTURE}: invalid loop schedule [{}, {}) with {} passes for {} layers",
                config.loop_start, config.loop_end, config.passes, config.layers
            )
        })?;
        ensure!(
            config.heads > 0
                && config.kv_heads > 0
                && config.width.is_multiple_of(config.heads)
                && config.heads.is_multiple_of(config.kv_heads),
            "{ARCHITECTURE}: invalid attention head counts for embedding_length"
        );
        ensure!(
            config.head_width == config.width / config.heads
                && metadata.count("attention.value_length")? == config.head_width,
            "{ARCHITECTURE}: invalid attention.key_length or attention.value_length"
        );
        ensure!(
            config.rope_width > 0
                && config.rope_width <= config.head_width
                && config.rope_width.is_multiple_of(2),
            "{ARCHITECTURE}: rope.dimension_count must be even and within the head width"
        );
        ensure!(
            config.dense_layers <= config.layers
                && (config.dense_layers == 0 || config.dense_width > 0),
            "{ARCHITECTURE}: invalid leading_dense_block_count or feed_forward_length"
        );
        ensure!(
            config.experts > 0
                && config.expert_width > 0
                && (1..=config.experts).contains(&config.experts_used),
            "{ARCHITECTURE}: invalid expert_count, expert_used_count or expert_feed_forward_length"
        );
        ensure!(
            config.expert_groups > 0
                && config.experts.is_multiple_of(config.expert_groups)
                && (1..=config.expert_groups).contains(&config.expert_groups_used),
            "{ARCHITECTURE}: invalid expert_group_count or expert_group_used_count"
        );
        let experts_per_group = config.experts / config.expert_groups;
        ensure!(
            (config.expert_groups == 1 || experts_per_group >= 2)
                && config.experts_used <= config.expert_groups_used * experts_per_group,
            "{ARCHITECTURE}: expert group sizes cannot supply the requested routing counts"
        );
        ensure!(
            config.shared_experts > 0
                && config.shared_width > 0
                && config.shared_width.is_multiple_of(config.shared_experts),
            "{ARCHITECTURE}: invalid expert_shared_count or expert_shared_feed_forward_length"
        );
        ensure!(
            metadata.count("expert_gating_func")? == 2,
            "{ARCHITECTURE}: expert_gating_func must be sigmoid (2)"
        );
        ensure!(
            matches!(
                metadata.0.get("bailingmoe2_loop.expert_weights_norm"),
                Some(Value::Bool(true))
            ),
            "{ARCHITECTURE}: expert_weights_norm must be true"
        );
        Ok((config, schedule))
    }
}

impl RingLoopModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let map = gguf::map(path.as_ref())?;
        let mut gguf = Gguf::parse_as(&map, ARCHITECTURE)?;
        let (config, schedule) = RingLoopConfig::read(Metadata(&gguf.metadata))?;
        if let Some(tokens) = gguf.metadata.get("tokenizer.ggml.tokens") {
            ensure!(
                matches!(tokens, Value::List(8, count, _) if *count == config.vocab),
                "tokenizer.ggml.tokens must be a string array of length {}",
                config.vocab
            );
        }
        let embedding = take_tensor(
            &mut gguf,
            "token_embd.weight",
            &[config.width, config.vocab],
        )?;
        let output_norm = take_tensor(&mut gguf, "output_norm.weight", &[config.width])?;
        let head = take_tensor(&mut gguf, "output.weight", &[config.width, config.vocab])?;
        let shapes = LayerShapes::new(&config)?;
        let layers = (0..config.layers)
            .map(|layer| Layer::load(&mut gguf, &config, &shapes, layer))
            .collect::<Result<Vec<_>>>()?;
        if let Some(name) = gguf.tensors.keys().min() {
            bail!("unknown tensor {name}");
        }
        Ok(Self {
            config,
            schedule,
            weights: Weights {
                map,
                embedding,
                output_norm,
                head,
                layers,
            },
        })
    }

    pub fn config(&self) -> &RingLoopConfig {
        &self.config
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
pub(crate) struct Weights {
    pub map: Mmap,
    pub embedding: Tensor,
    pub output_norm: Tensor,
    pub head: Tensor,
    pub layers: Vec<Layer>,
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
pub(crate) struct Layer {
    pub attention_norm: Tensor,
    pub qkv: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attention_output: Tensor,
    pub ffn_norm: Tensor,
    pub ffn: Ffn,
    pub loop_weights: Option<LoopWeights>,
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
#[allow(
    clippy::large_enum_variant,
    reason = "Most layers use MoE; keeping tensor descriptors inline avoids per-layer allocations"
)]
pub(crate) enum Ffn {
    Dense(Projection),
    Moe {
        router: Tensor,
        expert_bias: Tensor,
        routed: Projection,
        shared: Projection,
    },
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
pub(crate) struct Projection {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
pub(crate) struct LoopWeights {
    pub message_queries: Tensor,
    pub attention: Controller,
    pub ffn: Controller,
}

#[allow(dead_code, reason = "RingLoop forward pass is implemented separately")]
pub(crate) struct Controller {
    pub down: Tensor,
    pub forget: Tensor,
    pub gain: Tensor,
}

struct LayerShapes {
    qkv_width: usize,
    controller_input_width: usize,
}

impl LayerShapes {
    fn new(config: &RingLoopConfig) -> Result<Self> {
        let qkv_width = config
            .head_width
            .checked_mul(config.kv_heads)
            .and_then(|width| width.checked_mul(2))
            .and_then(|width| width.checked_add(config.width))
            .context("attention QKV width overflow")?;
        let controller_input_width = config
            .width
            .checked_mul(2)
            .context("loop controller input width overflow")?;
        Ok(Self {
            qkv_width,
            controller_input_width,
        })
    }
}

impl Layer {
    fn load(
        gguf: &mut Gguf<'_>,
        config: &RingLoopConfig,
        shapes: &LayerShapes,
        layer: usize,
    ) -> Result<Self> {
        let mut tensor =
            |suffix, shape: &[usize]| take_tensor(gguf, &format!("blk.{layer}.{suffix}"), shape);
        let width = config.width;
        let attention_norm = tensor("attn_norm.weight", &[width])?;
        let qkv = tensor("attn_qkv.weight", &[width, shapes.qkv_width])?;
        let q_norm = tensor("attn_q_norm.weight", &[config.head_width])?;
        let k_norm = tensor("attn_k_norm.weight", &[config.head_width])?;
        let attention_output = tensor("attn_output.weight", &[width, width])?;
        let ffn_norm = tensor("ffn_norm.weight", &[width])?;
        let ffn = if layer < config.dense_layers {
            let dense = config.dense_width;
            Ffn::Dense(Projection {
                gate: tensor("ffn_gate.weight", &[width, dense])?,
                up: tensor("ffn_up.weight", &[width, dense])?,
                down: tensor("ffn_down.weight", &[dense, width])?,
            })
        } else {
            let expert = config.expert_width;
            let experts = config.experts;
            let shared = config.shared_width;
            Ffn::Moe {
                router: tensor("ffn_gate_inp.weight", &[width, experts])?,
                routed: Projection {
                    gate: tensor("ffn_gate_exps.weight", &[width, expert, experts])?,
                    up: tensor("ffn_up_exps.weight", &[width, expert, experts])?,
                    down: tensor("ffn_down_exps.weight", &[expert, width, experts])?,
                },
                shared: Projection {
                    gate: tensor("ffn_gate_shexp.weight", &[width, shared])?,
                    up: tensor("ffn_up_shexp.weight", &[width, shared])?,
                    down: tensor("ffn_down_shexp.weight", &[shared, width])?,
                },
                expert_bias: take_f32(gguf, &format!("blk.{layer}.exp_probs_b.bias"), &[experts])?,
            }
        };
        let loop_weights = (config.loop_start..config.loop_end)
            .contains(&layer)
            .then(|| LoopWeights::load(gguf, config, shapes, layer))
            .transpose()?;
        Ok(Self {
            attention_norm,
            qkv,
            q_norm,
            k_norm,
            attention_output,
            ffn_norm,
            ffn,
            loop_weights,
        })
    }
}

impl LoopWeights {
    fn load(
        gguf: &mut Gguf<'_>,
        config: &RingLoopConfig,
        shapes: &LayerShapes,
        layer: usize,
    ) -> Result<Self> {
        let message_queries = take_f32(
            gguf,
            &format!("blk.{layer}.loop_msg_query.weight"),
            &[config.width, 2],
        )?;
        let mut controller = |site| {
            let mut tensor = |matrix, shape: &[usize]| {
                take_f32(
                    gguf,
                    &format!("blk.{layer}.loop_{site}_ctrl_{matrix}.weight"),
                    shape,
                )
            };
            let output_shape = [config.gate_rank, config.width];
            Ok::<_, anyhow::Error>(Controller {
                down: tensor("down", &[shapes.controller_input_width, config.gate_rank])?,
                forget: tensor("forget", &output_shape)?,
                gain: tensor("gain", &output_shape)?,
            })
        };
        Ok(Self {
            message_queries,
            attention: controller("attn")?,
            ffn: controller("ffn")?,
        })
    }
}

fn take_tensor(gguf: &mut Gguf<'_>, name: &str, shape: &[usize]) -> Result<Tensor> {
    let tensor = gguf.tensor(name, shape)?;
    ensure!(
        !matches!(tensor.kind(), Kind::GgmlNv4),
        "{name}: GGML NVFP4 requires separate scale tensors"
    );
    gguf.tensors.remove(name);
    Ok(tensor)
}

fn take_f32(gguf: &mut Gguf<'_>, name: &str, shape: &[usize]) -> Result<Tensor> {
    let tensor = take_tensor(gguf, name, shape)?;
    ensure!(
        matches!(tensor.kind(), Kind::F32),
        "{name}: expected F32, got {:?}",
        tensor.kind()
    );
    Ok(tensor)
}

#[cfg(test)]
mod tests;
