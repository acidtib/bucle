use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::{
    gguf::{Gguf, Value, map},
    tensor::Kind,
};

use super::*;

pub(crate) const PANEL_WIDTH: usize = 8;

pub struct Projector {
    pub(crate) class_embedding: Vec<f32>,
    pub(crate) class_position: Vec<f32>,
    pub(crate) patch: Linear,
    pub(crate) positions: Vec<f32>,
    pub(crate) pre_norm: Norm,
    pub(crate) blocks: Vec<Block>,
    pub(crate) projector_up: Linear,
    pub(crate) projector_down: Linear,
}

pub(crate) struct Norm {
    pub(crate) weight: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

pub(crate) struct Linear {
    pub(crate) input_width: usize,
    pub(crate) weights: Vec<[f32; PANEL_WIDTH]>,
    pub(crate) bias: Option<Vec<f32>>,
}

pub(crate) struct Block {
    pub(crate) norm1: Norm,
    pub(crate) query: Linear,
    pub(crate) key: Linear,
    pub(crate) value: Linear,
    pub(crate) attention_out: Linear,
    pub(crate) scale1: Vec<f32>,
    pub(crate) norm2: Norm,
    pub(crate) ffn_up: Linear,
    pub(crate) ffn_down: Linear,
    pub(crate) scale2: Vec<f32>,
}

impl Projector {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = map(path)?;
        Self::from_gguf(&bytes).with_context(|| format!("load vision projector {}", path.display()))
    }

    fn from_gguf(bytes: &[u8]) -> Result<Self> {
        let gguf = Gguf::parse_as(bytes, "clip")?;
        validate_metadata(&gguf)?;
        let reader = Weights { gguf, bytes };
        let class_embedding = reader.tensor("v.class_embd", &[WIDTH])?;
        let class_position = reader.tensor("v.class_position_embd.weight", &[WIDTH])?;
        let patch_bias = reader
            .gguf
            .tensors
            .contains_key("v.patch_embd.bias")
            .then(|| reader.tensor("v.patch_embd.bias", &[WIDTH]))
            .transpose()?;
        let patch = Linear::pack(
            reader.tensor("v.patch_embd.weight", &[PATCH, PATCH, CHANNELS, WIDTH])?,
            PATCH_WIDTH,
            patch_bias,
        );
        let positions = reader.tensor("v.position_embd.weight", &[WIDTH, POSITION_EDGE.pow(2)])?;
        let pre_norm = reader.norm("v.pre_ln")?;
        let projector_up = reader.linear("mm.1", MERGED_WIDTH, MERGED_WIDTH, false)?;
        let projector_down = reader.linear("mm.2", MERGED_WIDTH, OUTPUT_WIDTH, false)?;
        let blocks = (0..BLOCKS)
            .map(|index| reader.block(index))
            .collect::<Result<_>>()?;
        Ok(Self {
            class_embedding,
            class_position,
            patch,
            positions,
            pre_norm,
            blocks,
            projector_up,
            projector_down,
        })
    }

    pub fn output_width(&self) -> usize {
        self.projector_down.output_width()
    }

    pub fn check_output_width(&self, hidden_size: usize) -> Result<()> {
        let width = self.output_width();
        ensure!(
            width == hidden_size,
            "vision projector output width {width} does not match text model hidden size {hidden_size}"
        );
        Ok(())
    }
}

impl Linear {
    pub(crate) fn pack(weights: Vec<f32>, input_width: usize, bias: Option<Vec<f32>>) -> Self {
        let mut panels = Vec::with_capacity(weights.len() / PANEL_WIDTH);
        for panel in weights.chunks_exact(input_width * PANEL_WIDTH) {
            for input in 0..input_width {
                let mut column = [0.0; PANEL_WIDTH];
                for (slot, &value) in column
                    .iter_mut()
                    .zip(panel.iter().skip(input).step_by(input_width))
                {
                    *slot = value;
                }
                panels.push(column);
            }
        }
        Self {
            input_width,
            weights: panels,
            bias,
        }
    }

    pub(crate) fn output_width(&self) -> usize {
        self.weights.len() / self.input_width * PANEL_WIDTH
    }
}

struct Weights<'a> {
    gguf: Gguf<'a>,
    bytes: &'a [u8],
}

impl Weights<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.gguf.tensor(name, shape)?;
        ensure!(
            matches!(tensor.kind(), Kind::F32 | Kind::F16 | Kind::BF16 | Kind::Q8),
            "{name}: expected F32, F16, BF16 or Q8_0, got {:?}",
            tensor.kind()
        );
        let values = tensor.values(self.bytes).with_context(|| name.to_owned())?;
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "{name}: non-finite weight"
        );
        Ok(values)
    }

    fn linear(&self, name: &str, input: usize, output: usize, bias: bool) -> Result<Linear> {
        let weights = self.tensor(&format!("{name}.weight"), &[input, output])?;
        let bias_name = format!("{name}.bias");
        ensure!(
            bias || !self.gguf.tensors.contains_key(bias_name.as_str()),
            "{bias_name}: Inkling 2 Mini projector has no bias"
        );
        let bias = bias
            .then(|| self.tensor(&bias_name, &[output]))
            .transpose()?;
        Ok(Linear::pack(weights, input, bias))
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            weight: self.tensor(&format!("{name}.weight"), &[WIDTH])?,
            bias: self.tensor(&format!("{name}.bias"), &[WIDTH])?,
        })
    }

    fn block(&self, index: usize) -> Result<Block> {
        let name = format!("v.blk.{index}");
        Ok(Block {
            norm1: self.norm(&format!("{name}.ln1"))?,
            query: self.linear(&format!("{name}.attn_q"), WIDTH, WIDTH, true)?,
            key: self.linear(&format!("{name}.attn_k"), WIDTH, WIDTH, true)?,
            value: self.linear(&format!("{name}.attn_v"), WIDTH, WIDTH, true)?,
            attention_out: self.linear(&format!("{name}.attn_out"), WIDTH, WIDTH, true)?,
            scale1: self.tensor(&format!("{name}.ls1.weight"), &[WIDTH])?,
            norm2: self.norm(&format!("{name}.ln2"))?,
            ffn_up: self.linear(&format!("{name}.ffn_up"), WIDTH, FFN_WIDTH, true)?,
            ffn_down: self.linear(&format!("{name}.ffn_down"), FFN_WIDTH, WIDTH, true)?,
            scale2: self.tensor(&format!("{name}.ls2.weight"), &[WIDTH])?,
        })
    }
}

fn validate_metadata(gguf: &Gguf<'_>) -> Result<()> {
    let metadata = &gguf.metadata;
    let projector = metadata.get("clip.vision.projector_type");
    ensure!(
        matches!(projector, Some(Value::Text("inkling2v"))),
        "clip.vision.projector_type: expected inkling2v, got {projector:?}"
    );
    ensure!(
        matches!(
            metadata.get("clip.has_vision_encoder"),
            Some(Value::Bool(true))
        ),
        "clip.has_vision_encoder: expected true"
    );
    for (name, expected) in [
        ("image_size", IMAGE_SIZE),
        ("patch_size", PATCH),
        ("embedding_length", WIDTH),
        ("feed_forward_length", FFN_WIDTH),
        ("block_count", BLOCKS),
        ("attention.head_count", HEADS),
        ("spatial_merge_size", MERGE),
        ("projection_dim", OUTPUT_WIDTH),
    ] {
        let key = format!("clip.vision.{name}");
        let actual = metadata.get(key.as_str());
        ensure!(
            matches!(actual, Some(Value::U32(value)) if *value as usize == expected),
            "{key}: expected {expected}, got {actual:?}"
        );
    }
    let key = "clip.vision.attention.layer_norm_epsilon";
    let actual = metadata.get(key);
    ensure!(
        matches!(actual, Some(Value::F32(value)) if *value == NORM_EPSILON),
        "{key}: expected {NORM_EPSILON}, got {actual:?}"
    );
    for (key, expected) in [
        ("clip.vision.image_mean", IMAGE_MEAN),
        ("clip.vision.image_std", IMAGE_STD),
    ] {
        ensure!(
            matches!(metadata.get(key), Some(Value::List(6, CHANNELS, values))
                if values.as_chunks::<4>().0.iter().all(|&value| f32::from_le_bytes(value) == expected)),
            "{key}: expected {CHANNELS} copies of {expected}"
        );
    }
    Ok(())
}
