use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

use crate::{
    gguf::{self, Gguf, Reader, Value},
    schedule::Schedule,
    state::State,
    tensor::Tensor,
};

pub struct Model {
    pub(crate) map: Mmap,
    /// Native expert sidecar from `native::attach`; experts read from the GGUF without it.
    pub(crate) experts: Option<Mmap>,
    pub(crate) config: Config,
    pub(crate) schedule: Schedule,
    varying: bool,
    default_passes: usize,
    pub(crate) layers: Vec<Layer>,
    pub(crate) embedding: Tensor,
    pub(crate) embedding_norm: Vec<f32>,
    pub(crate) output: Tensor,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output_query: Vec<f32>,
}

pub(crate) struct Config {
    pub width: usize,
    pub context: usize,
    pub vocab: usize,
    pub block: usize,
    pub window: usize,
    pub kernel: usize,
    pub rel_width: usize,
    pub rel_extent: usize,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub epsilon: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub expert_scale: f32,
    pub beta: f32,
    pub linear_beta: f32,
    pub softcap: f32,
}

/// The stored format of the K/V cache. Every format computes attention in FP32: F16
/// rounds each stored element, Q8 stores llama.cpp's Q8_0 (int8 codes and one FP16 scale
/// per 32 consecutive elements of a row), and Q4 stores rotated 4-bit codes with
/// one FP16 scale per 32 elements. Both quantized formats dequantize each load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    F16,
    Q8,
    Q4,
    Q6,
}

impl KvFormat {
    /// Elements one Q8 scale covers.
    pub const Q8_BLOCK: usize = 32;
    pub const Q4_BLOCK: usize = 32;
    pub const Q6_HEAD_WIDTH: usize = 128;

    #[cfg(feature = "cuda")]
    pub(crate) fn rotated(self) -> bool {
        matches!(self, Self::Q4 | Self::Q6)
    }

    /// Bytes of one stored K or V row of `width` elements. Quantized rows must
    /// contain whole blocks.
    pub fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::F32 => width * std::mem::size_of::<f32>(),
            Self::F16 => width * std::mem::size_of::<half::f16>(),
            Self::Q8 => width + width / Self::Q8_BLOCK * std::mem::size_of::<half::f16>(),
            Self::Q4 => width / 2 + width / Self::Q4_BLOCK * std::mem::size_of::<half::f16>(),
            Self::Q6 => width / 4 * 3 + width / Self::Q6_HEAD_WIDTH * std::mem::size_of::<f32>(),
        }
    }

    pub(crate) fn validate_head_width(self, width: usize) -> Result<()> {
        ensure!(
            self != Self::Q8 || width.is_multiple_of(Self::Q8_BLOCK),
            "--kv-format q8_0 needs a K/V head width that is a multiple of {}, got {width}",
            Self::Q8_BLOCK
        );
        ensure!(
            self != Self::Q4 || (width.is_power_of_two() && width.is_multiple_of(Self::Q4_BLOCK)),
            "--kv-format q4_0 needs a power-of-two full-attention head width that is a multiple of {}, got {width}",
            Self::Q4_BLOCK
        );
        ensure!(
            self != Self::Q6 || width == Self::Q6_HEAD_WIDTH,
            "--kv-format q6_g needs a full-attention head width of {}, got {width}",
            Self::Q6_HEAD_WIDTH
        );
        Ok(())
    }
}

pub(crate) struct Layer {
    pub sliding: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub expert_width: usize,
    pub experts_used: usize,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub attention_out: Tensor,
    pub gate: Tensor,
    pub sink: Tensor,
    pub relative: Tensor,
    pub relative_bias: Vec<f32>,
    pub q_scale: Vec<f32>,
    pub relative_scale: Vec<f32>,
    pub conv: [Vec<f32>; 4],
    pub dynamic: Option<[Tensor; 2]>,
    pub attention_norm: [Vec<f32>; 3],
    pub attention_query: Option<Tensor>,
    pub mlp_query: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub router: Tensor,
    pub router_bias: Option<Vec<f32>>,
    pub gate_up: Tensor,
    pub down: Tensor,
    pub loop_weights: Option<LoopWeights>,
}

impl Layer {
    pub fn kv_width(&self) -> usize {
        self.head_width * self.kv_heads
    }
}

pub(crate) struct LoopWeights {
    pub queries: Tensor,
    pub controllers: [(Tensor, Tensor, Tensor); 4],
}

pub(crate) struct Metadata<'a>(pub(crate) &'a Gguf<'a>);

impl Metadata<'_> {
    pub(crate) fn get(&self, key: &str) -> Option<&Value<'_>> {
        self.0.metadata.get(format!("inkling2_loop.{key}").as_str())
    }

    pub(crate) fn count(&self, key: &str) -> Result<usize> {
        self.count_or(key, None)
    }

    pub(crate) fn count_or(&self, key: &str, default: Option<usize>) -> Result<usize> {
        match self.get(key) {
            Some(Value::U32(value)) => Ok(*value as usize),
            None if default.is_some() => default.context("missing count default"),
            _ => bail!("expected uint32 metadata: inkling2_loop.{key}"),
        }
    }

    pub(crate) fn counts(
        &self,
        key: &str,
        layers: usize,
        default: Option<usize>,
    ) -> Result<Vec<usize>> {
        match self.get(key) {
            Some(Value::List(kind @ (4 | 5), count, bytes)) if *count == layers => {
                let mut reader = Reader(bytes);
                (0..layers)
                    .map(|_| {
                        let value = reader.u32()?;
                        ensure!(
                            *kind == 4 || value <= i32::MAX as u32,
                            "negative dimension: inkling2_loop.{key}"
                        );
                        Ok(value as usize)
                    })
                    .collect()
            }
            _ => Ok(vec![self.count_or(key, default)?; layers]),
        }
    }

    fn flag(&self, key: &str) -> Result<bool> {
        match self.get(key) {
            None => Ok(false),
            Some(Value::Bool(value)) => Ok(*value),
            _ => bail!("expected bool metadata: inkling2_loop.{key}"),
        }
    }

    fn float(&self, key: &str, default: Option<f32>, positive: bool) -> Result<f32> {
        let value = match self.get(key) {
            Some(Value::F32(value)) => *value,
            None if default.is_some() => default.context("missing float default")?,
            _ => bail!("expected float32 metadata: inkling2_loop.{key}"),
        };
        ensure!(
            value.is_finite() && if positive { value > 0.0 } else { value >= 0.0 },
            "invalid inkling2_loop.{key}: {value}"
        );
        Ok(value)
    }
}

/// Bytes per token from each slot's `(sliding, K/V width)`, excluding sliding rings.
pub(crate) fn kv_bytes_per_token(
    slots: impl IntoIterator<Item = (bool, usize)>,
    format: KvFormat,
) -> Result<usize> {
    let mut bytes: usize = 0;
    for (sliding, width) in slots {
        if !sliding {
            bytes = bytes
                .checked_add(2 * format.row_bytes(width))
                .context("KV cache size overflow")?;
        }
    }
    Ok(bytes)
}

impl Model {
    /// Load an immutable GGUF file. Do not modify or truncate it while the model is in use.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let map = gguf::map(path.as_ref())?;
        let gguf = Gguf::parse(&map)?;
        let metadata = Metadata(&gguf);
        let config = Config {
            width: metadata.count("embedding_length")?,
            context: metadata.count("context_length")?,
            vocab: metadata.count("vocab_size_unpadded")?,
            block: metadata.count("attn_res.block_size")?,
            window: metadata.count("attention.sliding_window")?,
            kernel: metadata.count("shortconv.l_cache")?,
            rel_width: metadata.count("attention.relative_length")?,
            rel_extent: metadata.count("attention.relative_extent")?,
            log_floor: metadata.count("attention.log_scale_floor")? as f32,
            log_alpha: metadata.float("attention.log_scale_alpha", None, false)?,
            epsilon: metadata.float("attention.layer_norm_rms_epsilon", None, true)?,
            qk_clip: metadata.float("attention.qk_clip", None, true)?,
            rel_clip: metadata.float("attention.relative_clip", None, true)?,
            expert_scale: metadata.float("expert_weights_scale", Some(1.0), false)?,
            beta: metadata.float("activation.situ_beta", None, true)?,
            linear_beta: metadata.float("activation.situ_linear_beta", None, true)?,
            softcap: metadata.float("final_logit_softcapping", Some(0.0), false)?,
        };
        let padded = metadata.count("vocab_size")?;
        ensure!(
            [
                config.width,
                config.context,
                config.vocab,
                config.block,
                config.window,
                config.rel_width,
                config.rel_extent
            ]
            .into_iter()
            .all(|value| value > 0)
                && config.log_floor > 0.0
                && config.vocab <= padded
                && (2..=64).contains(&config.kernel)
                && config.window <= i32::MAX as usize
                && config.rel_extent <= i32::MAX as usize,
            "inkling2_loop: invalid dimensions, vocabulary, or convolution size"
        );
        ensure!(
            matches!(gguf.metadata.get("tokenizer.ggml.tokens"), Some(Value::List(8, count, _)) if *count == config.vocab),
            "tokenizer size must equal the unpadded vocabulary"
        );
        let count = metadata.count("block_count")?;
        let start = metadata.count("loop.start")?;
        let end = metadata.count("loop.end")?;
        let passes = metadata.count("loop.count")?;
        let rank = metadata.count("loop.gate_rank")?;
        let varying = metadata.flag("loop.varying")?;
        ensure!(
            start.is_multiple_of(config.block)
                && end.is_multiple_of(config.block)
                && rank > 0
                && passes >= if varying { 1 } else { 2 },
            "invalid loop core, pass count, or gate rank"
        );
        ensure!(
            metadata.count_or("nextn_predict_layers", Some(0))? == 0,
            "nextn layers are unsupported"
        );
        ensure!(
            metadata.count_or("expert_shared_count", Some(0))? == 0
                && metadata.count_or("expert_group_count", Some(1))? <= 1,
            "shared or grouped experts are unsupported"
        );
        let schedule = Schedule::new(start, end, passes, count)?;
        let sliding = match metadata.get("attention.sliding_window_pattern") {
            Some(Value::List(7, length, bytes)) if *length == count => {
                let mut reader = Reader(bytes);
                (0..count)
                    .map(|_| reader.boolean())
                    .collect::<Result<Vec<_>>>()?
            }
            _ => bail!("invalid sliding-window pattern"),
        };
        let heads = metadata.counts("attention.head_count", count, None)?;
        let kv_heads = metadata.counts("attention.head_count_kv", count, None)?;
        let expert_width = metadata.counts("expert_feed_forward_length", count, None)?;
        let experts = metadata.count("expert_count")?;
        ensure!(
            (1..=1024).contains(&experts),
            "invalid expert count: {experts}"
        );
        let experts_used = metadata.counts("expert_used_count", count, None)?;
        let embedding = gguf.tensor("token_embd.weight", &[config.width, padded])?;
        let output = gguf.tensor("output.weight", &[config.width, padded])?;
        let embedding_norm = gguf
            .tensor("token_embd_norm.weight", &[config.width])?
            .values(&map)?;
        let output_norm = gguf
            .tensor("output_norm.weight", &[config.width])?
            .values(&map)?;
        let output_query = gguf
            .tensor("output_res_query.weight", &[config.width])?
            .values(&map)?;
        let mut layers = Vec::with_capacity(count);
        for (layer, (((sliding, heads), kv_heads), (expert_width, experts_used))) in sliding
            .into_iter()
            .zip(heads)
            .zip(kv_heads)
            .zip(expert_width.into_iter().zip(experts_used))
            .enumerate()
        {
            ensure!(
                heads > 0
                    && kv_heads > 0
                    && heads.is_multiple_of(kv_heads)
                    && expert_width > 0
                    && experts_used > 0
                    && experts_used <= experts,
                "layer {layer}: invalid attention or expert dimensions"
            );
            let key_width =
                metadata.count_or("attention.key_length", Some(config.width / heads))?;
            let value_width =
                metadata.count_or("attention.value_length", Some(config.width / heads))?;
            let (head_width, value_width) = if sliding {
                (
                    metadata.count_or("attention.key_length_swa", Some(key_width))?,
                    metadata.count_or("attention.value_length_swa", Some(value_width))?,
                )
            } else {
                (key_width, value_width)
            };
            ensure!(
                head_width > 0 && head_width == value_width,
                "layer {layer}: invalid head widths"
            );
            let query_width = heads
                .checked_mul(head_width)
                .context("attention width overflow")?;
            let kv_width = kv_heads * head_width;
            let history =
                (kv_width as u128 + config.width as u128) * 2 * (config.kernel - 1) as u128;
            ensure!(
                history <= u32::MAX as u128,
                "layer {layer}: convolution state is too large"
            );
            let weight = |name: &str, shape: &[usize]| {
                gguf.tensor(&format!("blk.{layer}.{name}.weight"), shape)
            };
            let small = |name, shape: &[usize]| weight(name, shape)?.values(&map);
            // Unsloth's GGUFs keep each expert's FP32 factor in a `.scale` tensor next
            // to the weights: required for NVFP4, optional for other formats.
            let expert_weight = |name: &str, shape: &[usize]| -> Result<_> {
                let tensor = weight(name, shape)?;
                let scale_name = format!("blk.{layer}.{name}.scale");
                let Some((_, scale)) = gguf.tensors.get(scale_name.as_str()) else {
                    ensure!(!tensor.needs_factors(), "missing tensor {scale_name}");
                    return Ok(tensor);
                };
                tensor
                    .with_factors(*scale, experts)
                    .with_context(|| format!("layer {layer}: {name}"))
            };
            let width = config.width;
            let extent = if sliding {
                config.window
            } else {
                config.rel_extent
            };
            let (attention_norm, dynamic) = if sliding {
                let norm = small("attn_norm", &[width])?;
                ([norm.clone(), norm.clone(), norm], None)
            } else {
                (
                    [
                        small("attn_q_inp_norm", &[width])?,
                        small("attn_k_inp_norm", &[width])?,
                        small("attn_v_inp_norm", &[width])?,
                    ],
                    Some([
                        weight("attn_k_conv_proj", &[width, config.kernel * kv_heads])?,
                        weight("attn_v_conv_proj", &[width, config.kernel * kv_heads])?,
                    ]),
                )
            };
            let loop_weights = if (start..end).contains(&layer) {
                let controller = |stream| -> Result<_> {
                    Ok((
                        weight(&format!("loop_{stream}_ctrl_down"), &[2 * width, rank])?,
                        weight(&format!("loop_{stream}_ctrl_gain"), &[rank, width])?,
                        weight(&format!("loop_{stream}_ctrl_forget"), &[rank, width])?,
                    ))
                };
                Some(LoopWeights {
                    queries: weight("loop_msg_query", &[width, 4])?,
                    controllers: [
                        controller("q")?,
                        controller("k")?,
                        controller("v")?,
                        controller("ffn")?,
                    ],
                })
            } else {
                None
            };
            let bias_name = format!("blk.{layer}.exp_probs_b.bias");
            layers.push(Layer {
                sliding,
                heads,
                kv_heads,
                head_width,
                expert_width,
                experts_used,
                attention_norm,
                dynamic,
                loop_weights,
                q: weight("attn_q", &[width, query_width])?,
                k: weight("attn_k", &[width, kv_width])?,
                v: weight("attn_v", &[width, kv_width])?,
                attention_out: weight("attn_output", &[query_width, width])?,
                gate: weight("attn_gate", &[width, query_width])?,
                sink: weight("attn_sink_proj", &[width, heads])?,
                relative: weight(
                    "attn_rel",
                    &[
                        width,
                        config
                            .rel_width
                            .checked_mul(heads)
                            .context("relative width overflow")?,
                    ],
                )?,
                relative_bias: small("attn_rel_bias", &[config.rel_width, extent])?,
                q_scale: small("attn_q_clip", &[head_width, heads])?,
                relative_scale: small("attn_rel_clip", &[config.rel_width, heads])?,
                conv: [
                    small("attn_k_conv", &[config.kernel, kv_width])?,
                    small("attn_v_conv", &[config.kernel, kv_width])?,
                    small("attn_post_conv", &[config.kernel, width])?,
                    small("ffn_post_conv", &[config.kernel, width])?,
                ],
                attention_query: (layer > 0)
                    .then(|| weight("attn_res_query", &[width, if sliding { 1 } else { 3 }]))
                    .transpose()?,
                mlp_query: small("ffn_res_query", &[width])?,
                mlp_norm: small("ffn_norm", &[width])?,
                router: weight("ffn_gate_inp", &[width, experts])?,
                router_bias: gguf
                    .tensors
                    .contains_key(bias_name.as_str())
                    .then(|| gguf.tensor(&bias_name, &[experts])?.values(&map))
                    .transpose()?,
                gate_up: expert_weight("ffn_gate_up_exps", &[width, 2 * expert_width, experts])?,
                down: expert_weight("ffn_down_exps", &[expert_width, width, experts])?,
            });
        }
        Ok(Self {
            map,
            experts: None,
            config,
            schedule,
            varying,
            default_passes: passes,
            layers,
            embedding,
            embedding_norm,
            output,
            output_norm,
            output_query,
        })
    }

    /// Bytes that the layers' `gate_up` and `down` tensors index into.
    pub(crate) fn expert_map(&self) -> &[u8] {
        self.experts.as_deref().unwrap_or(&self.map)
    }

    /// Length of the mapped GGUF, excluding any native expert sidecar.
    #[cfg(feature = "cuda")]
    pub(crate) fn gguf_file_bytes(&self) -> u64 {
        self.map.len() as u64
    }

    /// Use routed experts from a sidecar written by `convert_experts` instead of the
    /// GGUF's Q8_0 experts.
    pub fn attach_experts(&mut self, path: impl AsRef<Path>) -> Result<()> {
        crate::native::attach(self, path.as_ref())
    }

    /// Convert the native checkpoint's routed experts into a sidecar for `attach_experts`.
    pub fn convert_experts(
        &self,
        checkpoint: impl AsRef<Path>,
        out: impl AsRef<Path>,
    ) -> Result<()> {
        crate::native::convert(self, checkpoint.as_ref(), out.as_ref())
    }

    /// Decode the first `count` rows of one expert's `gate_up` (or `down`) matrix.
    pub fn expert_rows(
        &self,
        layer: usize,
        expert: usize,
        down: bool,
        count: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let layer = self.layers.get(layer).context("no such layer")?;
        ensure!(expert < layer.router.rows(), "no such expert");
        let (tensor, rows) = if down {
            (layer.down, self.config.width)
        } else {
            (layer.gate_up, 2 * layer.expert_width)
        };
        (expert * rows..expert * rows + count.min(rows))
            .map(|row| tensor.row(self.expert_map(), row))
            .collect()
    }

    /// Bytes of full-attention K/V each token of context capacity adds in `format`.
    /// Sliding-window rings stop at the window and belong to the fixed cost.
    pub fn context_bytes_per_token(&self, format: KvFormat) -> Result<usize> {
        let slots = self
            .schedule
            .physical_by_slot()
            .iter()
            .map(|&layer| {
                let layer = self.layers.get(layer).context("invalid slot layer")?;
                if !layer.sliding || format == KvFormat::Q8 {
                    format.validate_head_width(layer.head_width)?;
                }
                Ok((layer.sliding, layer.kv_width()))
            })
            .collect::<Result<Vec<_>>>()?;
        kv_bytes_per_token(slots, format)
    }

    /// The trained context length from the GGUF.
    pub fn context_length(&self) -> usize {
        self.config.context
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub fn width(&self) -> usize {
        self.config.width
    }

    pub fn default_passes(&self) -> usize {
        self.default_passes
    }

    pub fn set_passes(&mut self, passes: usize) -> Result<()> {
        if passes == self.schedule.passes() {
            return Ok(());
        }
        ensure!(
            self.varying,
            "this checkpoint has a fixed loop of {} passes; a pass override needs a \
             variable-loop checkpoint (loop.varying)",
            self.default_passes
        );
        ensure!(
            passes >= 1,
            "the pass count must be at least 1; got {passes}"
        );
        self.schedule = self.schedule.with_passes(passes)?;
        Ok(())
    }

    pub fn state(&self) -> State<'_> {
        State::new(self)
    }
}

// Exercise the mirror planner and Linux memory parsers even without the CUDA backend.
#[cfg(all(test, not(feature = "cuda")))]
#[path = "cuda/host_memory.rs"]
mod host_memory;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF"]
    fn fixed_loop_checkpoint_rejects_a_pass_override() -> Result<()> {
        let path =
            std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
        let mut model = Model::load(&path)?;
        let passes = model.default_passes();
        assert_eq!(model.schedule().passes(), passes);
        model.set_passes(passes)?;
        let error = model.set_passes(passes + 1).unwrap_err().to_string();
        assert!(error.contains("fixed loop"), "{error}");
        assert_eq!(model.schedule().passes(), passes);
        Ok(())
    }

    #[test]
    fn layer_counts_accept_nonnegative_i32_arrays() {
        let bytes = [24i32, 8, -1].map(i32::to_le_bytes).concat();
        let gguf = Gguf {
            metadata: [
                ("inkling2_loop.heads", Value::List(5, 2, &bytes[..8])),
                ("inkling2_loop.invalid", Value::List(5, 3, &bytes)),
            ]
            .into(),
            tensors: Default::default(),
        };
        let metadata = Metadata(&gguf);
        assert_eq!(metadata.counts("heads", 2, None).unwrap(), [24, 8]);
        assert!(metadata.counts("heads", 3, None).is_err());
        assert!(metadata.counts("invalid", 3, None).is_err());
    }

    #[test]
    fn context_bytes_per_token_follows_the_format() -> Result<()> {
        // Eight full-attention slots of width 1,024 (64 KiB per token in F32), a ninth
        // of 512, and a sliding slot that stops at its window and adds nothing.
        let slots = (0..8)
            .map(|_| (false, 1024))
            .chain([(true, 1024), (false, 512)])
            .collect::<Vec<_>>();
        let f32_bytes = kv_bytes_per_token(slots.iter().copied(), KvFormat::F32)?;
        let f16_bytes = kv_bytes_per_token(slots.iter().copied(), KvFormat::F16)?;
        let q8_bytes = kv_bytes_per_token(slots.iter().copied(), KvFormat::Q8)?;
        let q4_bytes = kv_bytes_per_token(slots.iter().copied(), KvFormat::Q4)?;
        let q6_bytes = kv_bytes_per_token(slots, KvFormat::Q6)?;
        assert_eq!(f32_bytes, (8 * 1024 + 512) * 2 * 4);
        assert_eq!(f16_bytes, f32_bytes / 2);
        // One byte per element plus a two-byte scale per 32: 34/128 of F32.
        assert_eq!(q8_bytes, f32_bytes * 34 / 128);
        assert_eq!(q4_bytes, (8 * 1024 + 512) * 2 / 32 * 18);
        assert_eq!(q6_bytes, (8 * 1024 + 512) * 2 / 128 * 100);
        Ok(())
    }

    #[test]
    fn q8_rows_and_head_widths() {
        assert_eq!(KvFormat::Q8.row_bytes(32), 34);
        assert_eq!(KvFormat::Q8.row_bytes(1024), 1088);
        assert!(KvFormat::Q8.validate_head_width(32).is_ok());
        assert!(KvFormat::Q8.validate_head_width(1024).is_ok());
        for width in [16, 48, 80] {
            let error = KvFormat::Q8.validate_head_width(width).unwrap_err();
            assert!(error.to_string().contains("--kv-format q8_0"));
        }
    }

    #[test]
    fn q4_rows_and_head_widths() {
        assert_eq!(KvFormat::Q4.row_bytes(32), 18);
        assert_eq!(KvFormat::Q4.row_bytes(1024), 576);
        assert_eq!(
            8 * 2 * KvFormat::Q4.row_bytes(1024) * 262_144,
            2304 * 1024 * 1024usize
        );
        assert!(KvFormat::Q4.validate_head_width(128).is_ok());
        for width in [0, 16, 96] {
            let error = KvFormat::Q4.validate_head_width(width).unwrap_err();
            assert!(error.to_string().contains("--kv-format q4_0"));
        }
    }

    #[test]
    fn q6_rows_and_head_widths() {
        assert_eq!(KvFormat::Q6.row_bytes(128), 100);
        assert_eq!(KvFormat::Q6.row_bytes(1024), 800);
        assert_eq!(
            8 * 2 * KvFormat::Q6.row_bytes(1024) * 262_144,
            3200 * 1024 * 1024usize
        );
        assert!(KvFormat::Q6.validate_head_width(128).is_ok());
        for width in [0, 32, 96, 256] {
            let error = KvFormat::Q6.validate_head_width(width).unwrap_err();
            assert!(error.to_string().contains("--kv-format q6_g"));
        }
    }
}
