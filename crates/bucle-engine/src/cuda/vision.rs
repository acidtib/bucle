use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut, PushKernelArg};
use half::f16;
use rayon::prelude::*;
use std::sync::Arc;

use super::{Device, Half, THREADS, Vector, grid, launch};
use crate::vision::{
    BLOCKS, FFN_WIDTH, HEAD_WIDTH, HEADS, MAX_TOKENS, MERGE, MERGED_WIDTH, NORM_EPSILON,
    OUTPUT_WIDTH, PATCH, PATCH_WIDTH, POSITION_EDGE, Pixels, Projector, WIDTH,
    encoder::{patchify, rope_cache},
    weights::{Block, Linear, Norm, PANEL_WIDTH},
};

const WEIGHT_PANEL: usize = 32;
const ATTENTION_QUERIES: u32 = 16;

pub struct VisionEncoder {
    device: Device,
    patch: Matrix,
    class_embedding: Vector,
    class_position: Vector,
    positions: Vector,
    pre_norm: LayerNorm,
    blocks: Vec<VisionBlock>,
    projector_up: Matrix,
    projector_down: Matrix,
}

struct VisionBlock {
    norm1: LayerNorm,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    attention_out: Matrix,
    scale1: Vector,
    norm2: LayerNorm,
    ffn_up: Matrix,
    ffn_down: Matrix,
    scale2: Vector,
}

pub(super) struct Matrix {
    weights: CudaSlice<Half>,
    bias: Option<Vector>,
    inner: u32,
    rows: u32,
}

pub(super) struct LayerNorm {
    weight: Vector,
    bias: Vector,
}

struct ImageGrid {
    columns: usize,
    rows: usize,
    tokens: usize,
}

const fn work_bytes(image_tokens: usize) -> usize {
    let patch_tokens = image_tokens * MERGE * MERGE;
    let tokens = patch_tokens + 1;
    let patch = patch_tokens * PATCH_WIDTH + tokens * WIDTH;
    let blocks = tokens * (3 * WIDTH + FFN_WIDTH + HEAD_WIDTH);
    let projector = tokens * (WIDTH + FFN_WIDTH) + image_tokens * OUTPUT_WIDTH;
    let largest = if patch > blocks { patch } else { blocks };
    let largest = if projector > largest {
        projector
    } else {
        largest
    };
    largest * size_of::<f32>()
}

const fn matrix_bytes(inner: usize, rows: usize, bias: bool) -> usize {
    rows.next_multiple_of(WEIGHT_PANEL) * inner * size_of::<Half>()
        + if bias { rows * size_of::<f32>() } else { 0 }
}

const fn resident_bytes() -> usize {
    let vector = WIDTH * size_of::<f32>();
    let norm = 2 * vector;
    let block = 2 * norm
        + 4 * matrix_bytes(WIDTH, WIDTH, true)
        + matrix_bytes(WIDTH, FFN_WIDTH, true)
        + matrix_bytes(FFN_WIDTH, WIDTH, true)
        + 2 * vector;
    matrix_bytes(PATCH_WIDTH, WIDTH, true)
        + 2 * vector
        + POSITION_EDGE * POSITION_EDGE * vector
        + norm
        + BLOCKS * block
        + matrix_bytes(MERGED_WIDTH, MERGED_WIDTH, false)
        + matrix_bytes(MERGED_WIDTH, OUTPUT_WIDTH, false)
}

pub const fn planned_vram_bytes() -> usize {
    resident_bytes() + work_bytes(MAX_TOKENS)
}

pub const fn planned_weight_bytes() -> usize {
    resident_bytes()
}

impl ImageGrid {
    fn new(pixels: &Pixels) -> Result<Self> {
        let edge = PATCH * MERGE;
        ensure!(
            pixels.width().is_multiple_of(edge) && pixels.height().is_multiple_of(edge),
            "vision dimensions must be multiples of {edge}"
        );
        let tokens = (pixels.width() / edge)
            .checked_mul(pixels.height() / edge)
            .filter(|&tokens| (1..=MAX_TOKENS).contains(&tokens))
            .with_context(|| format!("vision image must have 1 to {MAX_TOKENS} output tokens"))?;
        Ok(Self {
            columns: pixels.width() / PATCH,
            rows: pixels.height() / PATCH,
            tokens,
        })
    }

    fn patch_tokens(&self) -> usize {
        self.tokens * MERGE * MERGE
    }
}

impl VisionEncoder {
    pub fn new(projector: &Projector, ordinal: usize) -> Result<Self> {
        Self::from_device(projector, Device::new(ordinal)?)
    }

    pub(super) fn from_device(projector: &Projector, device: Device) -> Result<Self> {
        let upload = |values: &[f32]| Ok::<_, anyhow::Error>(device.stream.clone_htod(values)?);
        Ok(Self {
            patch: Matrix::upload(&device, &projector.patch)?,
            class_embedding: upload(&projector.class_embedding)?,
            class_position: upload(&projector.class_position)?,
            positions: upload(&projector.positions)?,
            pre_norm: LayerNorm::upload(&device, &projector.pre_norm)?,
            blocks: projector
                .blocks
                .iter()
                .map(|block| VisionBlock::upload(&device, block))
                .collect::<Result<_>>()?,
            projector_up: Matrix::upload(&device, &projector.projector_up)?,
            projector_down: Matrix::upload(&device, &projector.projector_down)?,
            device,
        })
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.device.stream
    }

    pub fn vram_bytes(&self) -> usize {
        self.patch.vram_bytes()
            + self.class_embedding.num_bytes()
            + self.class_position.num_bytes()
            + self.positions.num_bytes()
            + self.pre_norm.vram_bytes()
            + self
                .blocks
                .iter()
                .map(VisionBlock::vram_bytes)
                .sum::<usize>()
            + self.projector_up.vram_bytes()
            + self.projector_down.vram_bytes()
    }

    pub fn peak_vram_bytes(&self, pixels: &Pixels) -> Result<usize> {
        let image = ImageGrid::new(pixels)?;
        Ok(self.vram_bytes() + work_bytes(image.tokens))
    }

    pub fn encode(&self, pixels: &Pixels) -> Result<Vec<f32>> {
        let output = self.encode_device(pixels)?;
        let host = self.stream().clone_dtoh(&output)?;
        self.stream()
            .synchronize()
            .context("download CUDA vision embeddings")?;
        Ok(host)
    }

    pub fn encode_device(&self, pixels: &Pixels) -> Result<CudaSlice<f32>> {
        let image = ImageGrid::new(pixels)?;
        let device = &self.device;
        let tokens = image.patch_tokens() + 1;
        let elements = tokens * WIDTH;
        let mut hidden = device
            .buffer(elements)
            .context("allocate vision hidden state")?;
        {
            let patches = patchify(pixels, image.columns, image.rows);
            let input = device.stream.clone_htod(&patches)?;
            let mut patch_output = hidden
                .try_slice_mut(WIDTH..)
                .context("vision patch output")?;
            self.patch.gemm(
                device,
                &input.as_view(),
                &mut patch_output,
                image.patch_tokens() as u32,
                false,
            )?;
        }
        let columns = image.columns as u32;
        let rows = image.rows as u32;
        launch!(
            device,
            vision_init,
            element_grid(elements),
            &mut hidden,
            &self.class_embedding,
            &self.class_position,
            &self.positions,
            &columns,
            &rows,
            &(POSITION_EDGE as u32),
            &(WIDTH as u32)
        );

        let mut work = device
            .buffer(elements)
            .context("allocate vision work buffer")?;
        let mut scratch = device
            .buffer(tokens * FFN_WIDTH)
            .context("allocate vision projection scratch")?;
        {
            let mut update = device
                .buffer(elements)
                .context("allocate vision residual update")?;
            let rotation: Vec<_> = rope_cache(image.columns, image.rows, HEAD_WIDTH)
                .into_iter()
                .flat_map(|(cos, sin)| [cos, sin])
                .collect();
            let rotation = device.stream.clone_htod(&rotation)?;
            self.pre_norm
                .apply(device, &hidden, &mut work, tokens as u32, WIDTH as u32)?;
            std::mem::swap(&mut hidden, &mut work);
            for block in &self.blocks {
                block.apply(
                    device,
                    &mut hidden,
                    &mut work,
                    &mut update,
                    &mut scratch,
                    &rotation,
                )?;
            }
        }
        let merged_elements = image.tokens * MERGED_WIDTH;
        device.merge_vision(&hidden, &mut scratch, merged_elements, image.columns, WIDTH)?;
        drop(hidden);
        let merged = scratch
            .try_slice(..merged_elements)
            .context("vision merged patches")?;
        self.projector_up.gemm(
            device,
            &merged,
            &mut work.as_view_mut(),
            image.tokens as u32,
            true,
        )?;
        let mut output = device
            .buffer(image.tokens * OUTPUT_WIDTH)
            .context("allocate vision embeddings")?;
        self.projector_down.gemm(
            device,
            &work.as_view(),
            &mut output.as_view_mut(),
            image.tokens as u32,
            false,
        )?;
        device
            .stream
            .synchronize()
            .context("complete CUDA vision encode")?;
        Ok(output)
    }
}

impl VisionBlock {
    fn upload(device: &Device, block: &Block) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::upload(device, &block.norm1)?,
            query: Matrix::upload(device, &block.query)?,
            key: Matrix::upload(device, &block.key)?,
            value: Matrix::upload(device, &block.value)?,
            attention_out: Matrix::upload(device, &block.attention_out)?,
            scale1: device.stream.clone_htod(&block.scale1)?,
            norm2: LayerNorm::upload(device, &block.norm2)?,
            ffn_up: Matrix::upload(device, &block.ffn_up)?,
            ffn_down: Matrix::upload(device, &block.ffn_down)?,
            scale2: device.stream.clone_htod(&block.scale2)?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.norm1.vram_bytes()
            + self.norm2.vram_bytes()
            + self.query.vram_bytes()
            + self.key.vram_bytes()
            + self.value.vram_bytes()
            + self.attention_out.vram_bytes()
            + self.ffn_up.vram_bytes()
            + self.ffn_down.vram_bytes()
            + self.scale1.num_bytes()
            + self.scale2.num_bytes()
    }

    fn apply(
        &self,
        device: &Device,
        hidden: &mut Vector,
        work: &mut Vector,
        update: &mut Vector,
        scratch: &mut Vector,
        rotation: &Vector,
    ) -> Result<()> {
        let elements = hidden.len();
        let tokens = (elements / WIDTH) as u32;
        self.norm1
            .apply(device, hidden, work, tokens, WIDTH as u32)?;
        for (plane, projection) in [&self.query, &self.key, &self.value]
            .into_iter()
            .enumerate()
        {
            let start = plane * elements;
            let mut output = scratch
                .try_slice_mut(start..start + elements)
                .context("vision Q/K/V plane")?;
            projection.gemm(device, &work.as_view(), &mut output, tokens, false)?;
        }
        device.rotate_vision(scratch, rotation, elements)?;
        device.attend_vision(scratch, work, tokens, HEADS as u32)?;
        self.attention_out.gemm(
            device,
            &work.as_view(),
            &mut update.as_view_mut(),
            tokens,
            false,
        )?;
        device.residual_vision(hidden, update, &self.scale1)?;

        self.norm2
            .apply(device, hidden, work, tokens, WIDTH as u32)?;
        self.ffn_up.gemm(
            device,
            &work.as_view(),
            &mut scratch.as_view_mut(),
            tokens,
            true,
        )?;
        self.ffn_down.gemm(
            device,
            &scratch.as_view(),
            &mut update.as_view_mut(),
            tokens,
            false,
        )?;
        device.residual_vision(hidden, update, &self.scale2)
    }
}

impl Matrix {
    pub(super) fn upload(device: &Device, linear: &Linear) -> Result<Self> {
        let inner = linear.input_width;
        let rows = linear.output_width();
        let mut packed = vec![0; rows.next_multiple_of(WEIGHT_PANEL) * inner];
        packed
            .par_chunks_exact_mut(inner * WEIGHT_PANEL)
            .zip(
                linear
                    .weights
                    .par_chunks(inner * (WEIGHT_PANEL / PANEL_WIDTH)),
            )
            .for_each(|(packed, weights)| {
                for (panel, weights) in weights.chunks_exact(inner).enumerate() {
                    for (dst, src) in packed
                        .as_chunks_mut::<WEIGHT_PANEL>()
                        .0
                        .iter_mut()
                        .zip(weights)
                    {
                        for (dst, &value) in dst.iter_mut().skip(panel * PANEL_WIDTH).zip(src) {
                            *dst = f16::from_f32(value).to_bits();
                        }
                    }
                }
            });
        Self::from_packed(device, &packed, (inner, rows), linear.bias.as_deref())
    }

    pub(super) fn from_packed(
        device: &Device,
        packed: &[Half],
        (inner, rows): (usize, usize),
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        ensure!(
            packed.par_iter().all(|bits| bits & 0x7c00 != 0x7c00),
            "vision matrix has a weight outside the FP16 range"
        );
        Ok(Self {
            weights: device.stream.clone_htod(packed)?,
            bias: bias
                .map(|values| device.stream.clone_htod(values))
                .transpose()?,
            inner: inner as u32,
            rows: rows as u32,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.weights.num_bytes() + self.bias.as_ref().map_or(0, CudaSlice::num_bytes)
    }

    pub(super) fn gemm(
        &self,
        device: &Device,
        input: &CudaView<'_, f32>,
        output: &mut CudaViewMut<'_, f32>,
        tokens: u32,
        gelu: bool,
    ) -> Result<()> {
        let (tile_tokens, tile_rows) = if tokens <= 8 { (8, 32) } else { (32, 64) };
        let bias = self.bias.as_ref().map(CudaSlice::as_view);
        let has_bias = u32::from(self.bias.is_some());
        let gelu = u32::from(gelu);
        launch!(
            device,
            vision_gemm,
            grid(
                self.rows.div_ceil(tile_rows),
                tokens.div_ceil(tile_tokens),
                0
            ),
            input,
            &self.weights,
            bias.as_ref().unwrap_or(input),
            output,
            &tokens,
            &self.inner,
            &self.rows,
            &has_bias,
            &gelu
        );
        Ok(())
    }
}

impl LayerNorm {
    pub(super) fn upload(device: &Device, norm: &Norm) -> Result<Self> {
        Ok(Self {
            weight: device.stream.clone_htod(&norm.weight)?,
            bias: device.stream.clone_htod(&norm.bias)?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.weight.num_bytes() + self.bias.num_bytes()
    }

    pub(super) fn apply(
        &self,
        device: &Device,
        input: &Vector,
        output: &mut Vector,
        tokens: u32,
        width: u32,
    ) -> Result<()> {
        launch!(
            device,
            vision_layer_norm,
            grid(tokens, 1, 0),
            input,
            &self.weight,
            &self.bias,
            output,
            &width,
            &NORM_EPSILON
        );
        Ok(())
    }
}

impl Device {
    pub(super) fn rotate_vision(
        &self,
        qkv: &mut Vector,
        rotation: &Vector,
        elements: usize,
    ) -> Result<()> {
        let count = elements as u32;
        launch!(
            self,
            vision_rope,
            element_grid(elements / 2),
            qkv,
            rotation,
            &count,
            &(WIDTH as u32),
            &(HEAD_WIDTH as u32)
        );
        Ok(())
    }

    pub(super) fn attend_vision(
        &self,
        qkv: &Vector,
        output: &mut Vector,
        tokens: u32,
        heads: u32,
    ) -> Result<()> {
        let width = heads * HEAD_WIDTH as u32;
        launch!(
            self,
            vision_attention,
            grid(tokens.div_ceil(ATTENTION_QUERIES), heads, 0),
            qkv,
            output,
            &tokens,
            &width
        );
        Ok(())
    }

    pub(super) fn residual_vision(
        &self,
        hidden: &mut Vector,
        update: &Vector,
        scale: &Vector,
    ) -> Result<()> {
        let elements = hidden.len();
        let count = elements as u32;
        let width = scale.len() as u32;
        launch!(
            self,
            vision_residual,
            element_grid(elements),
            hidden,
            update,
            scale,
            &count,
            &width
        );
        Ok(())
    }

    pub(super) fn merge_vision(
        &self,
        hidden: &Vector,
        output: &mut Vector,
        elements: usize,
        columns: usize,
        width: usize,
    ) -> Result<()> {
        let count = elements as u32;
        let columns = columns as u32;
        let width = width as u32;
        launch!(
            self,
            vision_merge,
            element_grid(elements),
            hidden,
            output,
            &count,
            &columns,
            &width
        );
        Ok(())
    }
}

fn element_grid(elements: usize) -> cudarc::driver::LaunchConfig {
    grid((elements as u32).div_ceil(THREADS), 1, 0)
}
