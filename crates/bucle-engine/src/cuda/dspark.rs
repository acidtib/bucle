//! DSpark drafter for speculative decoding (Unsloth's `dspark-Inkling-2-Mini` GGUF,
//! architecture `dflash`).
//!
//! The drafter reads the target's residual stream at a few visits ("taps"). For every
//! committed token it mixes those taps per layer into context keys and values. To
//! draft, it runs a block of `block` rows (the next token's embedding, then mask
//! embeddings) through its layers without a causal mask, and a small recurrent head
//! turns the mask rows into draft tokens one at a time through the target's output
//! head. Drafts only steer speculation: the target verifies every token, so the
//! recurrent head scores just the top `CANDIDATES` tokens of each row's base logits.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use memmap2::Mmap;

use super::{
    Vector,
    device::{Device, THREADS, grid},
    prefix::{InvalidPrefix, Plain},
    weights::{KIND_Q8_REPACKED, Matrix},
};
use crate::{
    Model,
    gguf::{self, Gguf, Value},
    tensor::Tensor,
};

/// Base-logit candidates per draft row that the recurrent head rescores.
const CANDIDATES: usize = 64;

struct Layer {
    local: bool,
    attn_norm: Vector,
    ffn_norm: Vector,
    context_norm: Vector,
    q_norm: Vector,
    k_norm: Vector,
    context_k_norm: Vector,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    context_k: Matrix,
    context_v: Matrix,
    out: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    fuse: Vector,
    keys: Vector,
    values: Vector,
}

/// VRAM the drafter may use on GPU 0, weights and context K/V; memory planning reserves it.
pub const DRAFTER_VRAM_MIB: usize = 600;

pub(crate) struct Dspark {
    map: Mmap,
    layers: Vec<Layer>,
    pub taps: Vec<usize>,
    block: usize,
    width: usize,
    heads: u32,
    kv_heads: u32,
    head_width: u32,
    window: usize,
    theta: f32,
    epsilon: f32,
    rank: usize,
    capacity: usize,
    mask: Vector,
    norm: Vector,
    recurrent_norm: Vector,
    recurrent_fuse: Vector,
    previous: Tensor,
    /// The recurrent head's projections, BF16 on the device: one small matrix-vector
    /// product per draft step (7.8 MB and 1.2 MB), too slow to run on the host.
    joint: Matrix,
    joint_bias: Vec<f32>,
    hidden_out: Matrix,
    hidden_out_bias: Vec<f32>,
    /// Committed tokens whose context keys and values are cached.
    pub context: usize,
    written: usize,
    /// The recurrent head's conditioning: the last committed token's mixed taps.
    feature: Vec<f32>,
}

fn key<'a>(gguf: &'a Gguf, name: &str) -> Option<&'a Value<'a>> {
    gguf.metadata.get(format!("dflash.{name}").as_str())
}

fn count(gguf: &Gguf, name: &str) -> Result<usize> {
    match key(gguf, name) {
        Some(Value::U32(value)) => Ok(*value as usize),
        _ => bail!("DSpark GGUF: expected uint32 dflash.{name}"),
    }
}

fn float(gguf: &Gguf, name: &str) -> Result<f32> {
    match key(gguf, name) {
        Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
        _ => bail!("DSpark GGUF: expected positive float32 dflash.{name}"),
    }
}

fn validate_heads(heads: usize, kv_heads: usize, head_width: usize, width: usize) -> Result<()> {
    ensure!(
        heads > 0,
        "DSpark GGUF: dflash.attention.head_count is zero"
    );
    ensure!(
        kv_heads > 0,
        "DSpark GGUF: dflash.attention.head_count_kv is zero"
    );
    ensure!(
        head_width == THREADS as usize,
        "DSpark GGUF: head width {head_width} does not match the kernel's {THREADS}"
    );
    ensure!(
        heads.is_multiple_of(kv_heads),
        "DSpark GGUF: attention head count {heads} is not a multiple of the K/V head count {kv_heads}"
    );
    ensure!(
        heads * head_width <= 4 * width,
        "DSpark GGUF: {heads} heads of width {head_width} exceed the embedding width {width}"
    );
    Ok(())
}

fn prefix_head(
    head: &[u8],
    width: usize,
    capacity: usize,
    position: usize,
) -> Result<(usize, &[u8])> {
    ensure!(
        head.len() == 16 + 4 * width,
        InvalidPrefix("saved prefix: wrong DSpark feature size")
    );
    let (context, rest) = head.split_at(8);
    let (written, feature) = rest.split_at(8);
    let context = usize::try_from(u64::from_le_bytes(context.try_into()?))?;
    let written = usize::try_from(u64::from_le_bytes(written.try_into()?))?;
    ensure!(
        context == position,
        InvalidPrefix("saved prefix: DSpark context does not match the prefix position")
    );
    ensure!(
        written <= context && written <= capacity,
        InvalidPrefix("saved prefix: DSpark rows past its context")
    );
    Ok((written, feature))
}

/// Integer list (u32 or i32 elements) or boolean list as values.
fn list(gguf: &Gguf, name: &str) -> Result<Vec<u32>> {
    match key(gguf, name) {
        Some(Value::List(4 | 5, count, bytes)) => Ok(bytes
            .get(..count * 4)
            .context("DSpark GGUF: list range")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()),
        Some(Value::List(7, count, bytes)) => Ok(bytes
            .get(..*count)
            .context("DSpark GGUF: list range")?
            .iter()
            .map(|&byte| u32::from(byte))
            .collect()),
        _ => bail!("DSpark GGUF: expected list dflash.{name}"),
    }
}

fn softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|x| x / sum).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Dspark {
    /// Loads the drafter for `model` with room for up to `capacity` context tokens: as
    /// many as its K/V fits in `DRAFTER_VRAM_MIB` after its weights. Past that the
    /// drafter returns no drafts and verification decodes plainly, which never changes
    /// the output: every draft is verified.
    pub fn load(device: &Device, model: &Model, path: &Path, capacity: usize) -> Result<Self> {
        let map = gguf::map(path)?;
        let file = Gguf::parse_as(&map, "dflash")?;
        let width = count(&file, "embedding_length")?;
        ensure!(
            width == model.config.width,
            "DSpark width {width} does not match the target ({})",
            model.config.width
        );
        let layer_count = count(&file, "block_count")?;
        let heads = count(&file, "attention.head_count")?;
        let kv_heads = count(&file, "attention.head_count_kv")?;
        let head_width = count(&file, "attention.key_length")?;
        let ffn = count(&file, "feed_forward_length")?;
        let rank = count(&file, "dspark.markov_rank")?;
        let block = count(&file, "block_size")?;
        let window = count(&file, "attention.sliding_window")?;
        let theta = float(&file, "rope.freq_base")?;
        let epsilon = float(&file, "attention.layer_norm_rms_epsilon")?;
        let taps: Vec<usize> = list(&file, "target_layers")?
            .into_iter()
            .map(|tap| tap as usize)
            .collect();
        let pattern = list(&file, "attention.sliding_window_pattern")?;
        let visits = model.schedule.visits().len();
        validate_heads(heads, kv_heads, head_width, width)?;
        ensure!(
            (2..=16).contains(&block)
                && !taps.is_empty()
                && taps.windows(2).all(|pair| pair[0] < pair[1])
                && taps.last() == Some(&visits)
                && !pattern.is_empty(),
            "unsupported DSpark block, taps or sliding window pattern"
        );
        let tensor = |name: &str, shape: &[usize]| file.tensor(name, shape);
        let matrix = |name: &str, shape: &[usize]| -> Result<Matrix> {
            let matrix = device
                .matrix(&map, tensor(name, shape)?)
                .with_context(|| format!("could not upload DSpark matrix {name}"))?;
            ensure!(
                matrix.kind == KIND_Q8_REPACKED,
                "DSpark: {name} must be a repackable Q8_0 matrix"
            );
            Ok(matrix)
        };
        let values = |name: &str, shape: &[usize]| tensor(name, shape)?.values(&map);
        let upload = |values: &[f32]| Ok::<_, anyhow::Error>(device.stream.clone_htod(values)?);
        // Per-head norm weights are shared by the heads; the normalize kernel reads one
        // weight row per head.
        let per_head = |name: &str, heads: usize| -> Result<Vector> {
            let row = values(name, &[head_width])?;
            upload(&row.repeat(heads))
        };
        let fuse = values("dspark_fuse.weight", &[taps.len(), layer_count + 1])?;
        let fuse: Vec<Vec<f32>> = fuse.chunks_exact(taps.len()).map(softmax).collect();
        let kv_width = kv_heads * head_width;
        // Context keys and values: FP32, two per layer.
        let per_token = layer_count * 2 * kv_width * std::mem::size_of::<f32>();
        let kv_budget = (DRAFTER_VRAM_MIB * 1024 * 1024).saturating_sub(map.len());
        let capacity = capacity.min(kv_budget / per_token.max(1)).max(block + 1);
        let mut layers = Vec::with_capacity(layer_count);
        for index in 0..layer_count {
            let name = |part: &str| format!("blk.{index}.{part}.weight");
            layers.push(Layer {
                local: pattern.get(index % pattern.len()).copied() == Some(1),
                attn_norm: upload(&values(&name("attn_norm"), &[width])?)?,
                ffn_norm: upload(&values(&name("ffn_norm"), &[width])?)?,
                context_norm: upload(&values(&name("dflare_norm"), &[width])?)?,
                q_norm: per_head(&name("attn_q_norm"), heads)?,
                k_norm: per_head(&name("attn_k_norm"), kv_heads)?,
                context_k_norm: per_head(&name("attn_k_ctx_norm"), kv_heads)?,
                q: matrix(&name("attn_q"), &[width, heads * head_width])?,
                k: matrix(&name("attn_k"), &[width, kv_width])?,
                v: matrix(&name("attn_v"), &[width, kv_width])?,
                context_k: matrix(&name("attn_k_ctx"), &[width, kv_width])?,
                context_v: matrix(&name("attn_v_ctx"), &[width, kv_width])?,
                out: matrix(&name("attn_output"), &[heads * head_width, width])?,
                gate: matrix(&name("ffn_gate"), &[width, ffn])?,
                up: matrix(&name("ffn_up"), &[width, ffn])?,
                down: matrix(&name("ffn_down"), &[ffn, width])?,
                fuse: upload(fuse.get(index).context("DSpark fuse row")?)?,
                keys: device.buffer(capacity * kv_width)?,
                values: device.buffer(capacity * kv_width)?,
            });
        }
        let vocab = model.config.vocab;
        let previous = tensor("markov_w1.weight", &[rank, count(&file, "vocab_size")?])?;
        ensure!(previous.rows() >= vocab, "DSpark vocabulary is too small");
        Ok(Self {
            layers,
            taps,
            block,
            width,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            head_width: head_width as u32,
            window,
            theta,
            epsilon,
            rank,
            capacity,
            mask: upload(&values("mask_embd.weight", &[width])?)?,
            norm: upload(&values("output_norm.weight", &[width])?)?,
            recurrent_norm: upload(&values("dspark_norm.weight", &[width])?)?,
            recurrent_fuse: upload(fuse.get(layer_count).context("DSpark fuse row")?)?,
            previous,
            joint: device.matrix_raw(
                &map,
                tensor("joint_proj.weight", &[2 * (width + rank), 3 * rank])?,
            )?,
            joint_bias: values("joint_proj.bias", &[3 * rank])?,
            hidden_out: device
                .matrix_raw(&map, tensor("dspark_hidden_out.weight", &[rank, width])?)?,
            hidden_out_bias: values("dspark_hidden_out.bias", &[width])?,
            context: 0,
            written: 0,
            feature: vec![0.0; width],
            map,
        })
    }

    fn mix(
        &self,
        device: &Device,
        features: (&Vector, usize),
        weights: &Vector,
        rows: u32,
    ) -> Result<Vector> {
        let (features, stride) = features;
        let width = self.width as u32;
        let taps = self.taps.len() as u32;
        let stride = stride as u32;
        let mut out = device.buffer(self.width * rows as usize)?;
        let mut args = device.stream.launch_builder(&device.feature_mix);
        args.arg(features)
            .arg(weights)
            .arg(&mut out)
            .arg(&width)
            .arg(&taps)
            .arg(&stride);
        // SAFETY: `features` holds `taps` blocks of `stride` rows of `width`, rows < stride.
        unsafe { args.launch(grid(width.div_ceil(THREADS), rows, 0)) }.context("feature_mix")?;
        Ok(out)
    }

    fn rope(
        &self,
        device: &Device,
        x: &mut Vector,
        heads: u32,
        rows: u32,
        position: usize,
    ) -> Result<()> {
        let width = self.head_width;
        let position = position as u32;
        let mut args = device.stream.launch_builder(&device.rope);
        args.arg(x)
            .arg(&heads)
            .arg(&width)
            .arg(&position)
            .arg(&self.theta);
        let config = LaunchConfig {
            grid_dim: (heads, rows, 1),
            block_dim: (width / 2, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `x` holds `rows` x `heads` heads of `width` values.
        unsafe { args.launch(config) }.context("rope")?;
        Ok(())
    }

    /// The committed length and recurrent conditioning, for `CudaState::checkpoint`.
    /// Context keys and values are positional, so rows below the length stay valid.
    pub(super) fn saved(&self) -> (usize, Vec<f32>) {
        (self.context, self.feature.clone())
    }

    /// What a saved prefix's drafter blobs depend on: layers, K/V width, K/V rows and
    /// feature width.
    pub(super) fn prefix_shape(&self) -> [u64; 4] {
        [
            self.layers.len() as u64,
            u64::from(self.kv_heads * self.head_width),
            self.capacity as u64,
            self.width as u64,
        ]
    }

    pub(super) fn prefix_size(&self) -> super::PrefixSize {
        super::prefix::dspark_prefix_size(
            self.layers.len(),
            self.kv_heads * self.head_width,
            self.feature.len(),
            self.written,
            self.context,
        )
    }

    /// The context count and feature, then each layer's cached keys and values (FP32,
    /// little-endian), for a prefix saved to disk. Unlike `saved`, which only marks a
    /// rewind point, this includes the K/V rows.
    pub(super) fn save_prefix(&self, device: &Device) -> Result<Vec<Vec<u8>>> {
        let rows = self.written.min(self.context);
        let len = rows * (self.kv_heads * self.head_width) as usize;
        let mut head = (self.context as u64).to_le_bytes().to_vec();
        head.extend((rows as u64).to_le_bytes());
        head.extend(Plain::encode(&self.feature));
        let mut blobs = vec![head];
        for layer in &self.layers {
            for cache in [&layer.keys, &layer.values] {
                let view = cache.try_slice(0..len).context("DSpark prefix rows")?;
                let values = device.stream.clone_dtoh(&view)?;
                blobs.push(Plain::encode(&values));
            }
        }
        Ok(blobs)
    }

    /// Restores what `save_prefix` wrote. The caller has checked `prefix_shape`.
    pub(super) fn load_prefix(
        &mut self,
        device: &Device,
        position: usize,
        blobs: &[Vec<u8>],
    ) -> Result<()> {
        ensure!(
            blobs.len() == 1 + 2 * self.layers.len(),
            InvalidPrefix("saved prefix: wrong DSpark blob count")
        );
        let (head, caches) = blobs
            .split_first()
            .ok_or(InvalidPrefix("saved prefix: DSpark state"))?;
        let (written, feature) = prefix_head(head, self.width, self.capacity, position)?;
        let len = written * (self.kv_heads * self.head_width) as usize;
        for (layer, pair) in self.layers.iter_mut().zip(caches.as_chunks::<2>().0) {
            for (cache, bytes) in [&mut layer.keys, &mut layer.values].into_iter().zip(pair) {
                ensure!(
                    bytes.len() == 4 * len,
                    InvalidPrefix("saved prefix: wrong DSpark K/V size")
                );
                let values = f32::decode(bytes)?;
                let mut view = cache.try_slice_mut(0..len).context("DSpark prefix rows")?;
                device.stream.memcpy_htod(&values, &mut view)?;
                // The pageable source is freed at the end of this iteration.
                device.stream.synchronize()?;
            }
        }
        self.feature = f32::decode(feature)?;
        self.context = position;
        self.written = written;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.context = 0;
        self.written = 0;
        self.feature.fill(0.0);
    }

    /// Whether `rows` more context tokens, plus a draft block, would pass the K/V.
    fn exhausted(&self, rows: usize) -> bool {
        self.context + rows + self.block > self.capacity
    }

    pub(super) fn can_draft(&self) -> bool {
        !self.exhausted(0)
    }

    #[cfg(test)]
    pub(super) fn cap_context(&mut self, rows: usize) {
        self.capacity = self.capacity.min(rows).max(self.block + 1);
    }

    pub(super) fn usable_context(&self) -> usize {
        self.capacity - self.block
    }

    pub(super) fn restore(&mut self, (context, feature): &(usize, Vec<f32>)) {
        self.context = *context;
        self.written = self.written.min(*context);
        self.feature.clone_from(feature);
    }

    /// Adds `rows` committed tokens at `position` from the target's taps (`features`,
    /// tap-major with `stride` rows per tap).
    pub fn extend(
        &mut self,
        device: &Device,
        features: &Vector,
        (stride, rows, position): (usize, usize, usize),
    ) -> Result<()> {
        ensure!(rows > 0 && rows <= stride, "DSpark: invalid feature rows");
        ensure!(position == self.context, "DSpark context out of order");
        if self.exhausted(rows) {
            // Past the drafter's K/V: keep the position so a rewind below it resumes.
            self.context += rows;
            return Ok(());
        }
        let batch = rows as u32;
        let kv_width = (self.kv_heads * self.head_width) as usize;
        for index in 0..self.layers.len() {
            let layer = &self.layers[index];
            let mixed = self.mix(device, (features, stride), &layer.fuse, batch)?;
            let context = device.norm(
                &mixed,
                Some(&layer.context_norm),
                (self.width as u32, batch),
                self.epsilon,
            )?;
            let [k, v] = <[Vector; 2]>::try_from(device.mats(
                &[&layer.context_k, &layer.context_v],
                &context,
                (batch, false),
            )?)
            .map_err(|_| anyhow::anyhow!("DSpark context projections"))?;
            let mut k = device.norm(
                &k,
                Some(&layer.context_k_norm),
                (self.head_width, batch),
                self.epsilon,
            )?;
            self.rope(device, &mut k, self.kv_heads, batch, position)?;
            let layer = &mut self.layers[index];
            let range = position * kv_width..(position + rows) * kv_width;
            device.stream.memcpy_dtod(
                &k,
                &mut layer
                    .keys
                    .try_slice_mut(range.clone())
                    .context("DSpark key cache")?,
            )?;
            device.stream.memcpy_dtod(
                &v,
                &mut layer
                    .values
                    .try_slice_mut(range)
                    .context("DSpark value cache")?,
            )?;
        }
        // The recurrent head conditions on the newest committed token only.
        let mixed = self.mix(device, (features, stride), &self.recurrent_fuse, batch)?;
        let last = mixed
            .try_slice((rows - 1) * self.width..rows * self.width)
            .context("DSpark feature row")?;
        let mut row = device.buffer(self.width)?;
        device.stream.memcpy_dtod(&last, &mut row)?;
        let row = device.norm(
            &row,
            Some(&self.recurrent_norm),
            (self.width as u32, 1),
            self.epsilon,
        )?;
        self.feature = device.stream.clone_dtoh(&row)?;
        if self.written == position {
            self.written = position + rows;
        }
        self.context += rows;
        Ok(())
    }

    /// Up to `count` (at most `block - 1`) draft tokens following `anchor`, whose position
    /// is `self.context`. `embedded` is the target's normed embedding of `anchor`.
    pub fn draft(
        &self,
        device: &Device,
        model: &Model,
        (embedded, output): (&Vector, &Matrix),
        anchor: usize,
        count: usize,
    ) -> Result<Vec<usize>> {
        if self.exhausted(0) {
            return Ok(Vec::new());
        }
        let rows = self.block;
        let batch = rows as u32;
        let width = self.width;
        let mut x = device.buffer(rows * width)?;
        device.stream.memcpy_dtod(
            embedded,
            &mut x.try_slice_mut(0..width).context("DSpark anchor row")?,
        )?;
        for row in 1..rows {
            device.stream.memcpy_dtod(
                &self.mask,
                &mut x
                    .try_slice_mut(row * width..(row + 1) * width)
                    .context("DSpark mask row")?,
            )?;
        }
        let position = self.context;
        for layer in &self.layers {
            let normed = device.norm(
                &x,
                Some(&layer.attn_norm),
                (width as u32, batch),
                self.epsilon,
            )?;
            let [q, k, v] = <[Vector; 3]>::try_from(device.mats(
                &[&layer.q, &layer.k, &layer.v],
                &normed,
                (batch, false),
            )?)
            .map_err(|_| anyhow::anyhow!("DSpark block projections"))?;
            let mut q = device.norm(
                &q,
                Some(&layer.q_norm),
                (self.head_width, batch),
                self.epsilon,
            )?;
            let mut k = device.norm(
                &k,
                Some(&layer.k_norm),
                (self.head_width, batch),
                self.epsilon,
            )?;
            self.rope(device, &mut q, self.heads, batch, position)?;
            self.rope(device, &mut k, self.kv_heads, batch, position)?;
            let first = if layer.local {
                position.saturating_sub(self.window)
            } else {
                0
            };
            // Key ranges per block: the draft block attends to the whole context.
            const SPLIT: u32 = 256;
            let total = (position - first + rows) as u32;
            let splits = total.div_ceil(SPLIT);
            let mut partial = device.buffer::<f32>(
                (batch * self.heads * splits) as usize * (self.head_width as usize + 2),
            )?;
            let (first, last) = (first as u32, position as u32);
            let mut args = device.stream.launch_builder(&device.draft_attend);
            args.arg(&q)
                .arg(&layer.keys)
                .arg(&layer.values)
                .arg(&k)
                .arg(&v)
                .arg(&mut partial)
                .arg(&self.head_width)
                .arg(&self.heads)
                .arg(&self.kv_heads)
                .arg(&batch)
                .arg(&first)
                .arg(&last)
                .arg(&SPLIT);
            let config = LaunchConfig {
                grid_dim: (self.heads, batch, splits),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the caches hold `last` committed rows; the block holds `batch` rows;
            // `partial` holds one state per (row, head, split).
            unsafe { args.launch(config) }.context("draft_attend")?;
            let mut attention = device.buffer(q.len())?;
            let mut args = device.stream.launch_builder(&device.attend_combine);
            args.arg(&partial)
                .arg(&mut attention)
                .arg(&self.head_width)
                .arg(&self.heads)
                .arg(&splits);
            // SAFETY: `partial` holds `splits` states per query; every split has keys.
            unsafe { args.launch(grid(self.heads, batch, 0)) }.context("draft combine")?;
            let projected = device.mat(&layer.out, &attention, (batch, false))?;
            x = device.pointwise(&x, &projected, false)?;
            let normed = device.norm(
                &x,
                Some(&layer.ffn_norm),
                (width as u32, batch),
                self.epsilon,
            )?;
            let [gate, up] = <[Vector; 2]>::try_from(device.mats(
                &[&layer.gate, &layer.up],
                &normed,
                (batch, false),
            )?)
            .map_err(|_| anyhow::anyhow!("DSpark feed-forward projections"))?;
            let len = gate.len();
            let mut activated = device.buffer(len)?;
            let mut args = device.stream.launch_builder(&device.swiglu);
            args.arg(&gate).arg(&up).arg(&mut activated).arg(&len);
            // SAFETY: all three buffers hold `len` values.
            unsafe { args.launch(grid((len as u32).div_ceil(THREADS), 1, 0)) }.context("swiglu")?;
            let down = device.mat(&layer.down, &activated, (batch, false))?;
            x = device.pointwise(&x, &down, false)?;
        }
        let x = device.norm(&x, Some(&self.norm), (width as u32, batch), self.epsilon)?;
        // Mask rows only: row r + 1 proposes the token after r drafts.
        let drafts = count.min(rows - 1);
        if drafts == 0 {
            return Ok(Vec::new());
        }
        let masks = x
            .try_slice(width..(1 + drafts) * width)
            .context("DSpark mask rows")?;
        let mut hidden = device.buffer(drafts * width)?;
        device.stream.memcpy_dtod(&masks, &mut hidden)?;
        let vocab = model.config.vocab as u32;
        let logits = device.project(output, &hidden, (drafts as u32, false), vocab, 0.0)?;
        let logits = device.stream.clone_dtoh(&logits)?;
        let hidden = device.stream.clone_dtoh(&hidden)?;

        let mut tokens = Vec::with_capacity(drafts);
        let mut state = vec![0.0f32; self.rank];
        let mut last = anchor;
        for (row, (logits, hidden)) in logits
            .chunks_exact(vocab as usize)
            .zip(hidden.chunks_exact(width))
            .enumerate()
        {
            let previous = self.previous.row(&self.map, last)?;
            let mut input = Vec::with_capacity(2 * (self.rank + width));
            input.extend(&state);
            input.extend(&previous);
            input.extend(hidden);
            input.extend(&self.feature);
            let input = device.stream.clone_htod(&input)?;
            let gates =
                device
                    .stream
                    .clone_dtoh(&device.mat(&self.joint, &input, (1, false))?)?;
            let rank = self.rank;
            let mut latent = Vec::with_capacity(rank);
            for i in 0..rank {
                let keep = sigmoid(gates[i] + self.joint_bias[i]);
                let update = (gates[rank + i] + self.joint_bias[rank + i]).tanh();
                state[i] = keep * state[i] + (1.0 - keep) * update;
                latent.push((gates[2 * rank + i] + self.joint_bias[2 * rank + i]).tanh());
            }
            // Corrected logits are output . (hidden + hidden_out(latent)); score the
            // top base-logit candidates with it.
            let latent_gpu = device.stream.clone_htod(&latent)?;
            let correction = device.stream.clone_dtoh(&device.mat(
                &self.hidden_out,
                &latent_gpu,
                (1, false),
            )?)?;
            let corrected: Vec<f32> = hidden
                .iter()
                .zip(&correction)
                .zip(&self.hidden_out_bias)
                .map(|((h, c), b)| h + c + b)
                .collect();
            let mut candidates: Vec<usize> = (0..logits.len()).collect();
            let keep = CANDIDATES.min(candidates.len());
            candidates.select_nth_unstable_by(keep - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            let mut best = (f32::NEG_INFINITY, 0);
            for &candidate in &candidates[..keep] {
                let score =
                    model
                        .output
                        .project(&model.map, &corrected, candidate..candidate + 1)?;
                let score = score.first().copied().unwrap_or(f32::NEG_INFINITY);
                if score > best.0 || (score == best.0 && candidate < best.1) {
                    best = (score, candidate);
                }
            }
            last = best.1;
            tokens.push(last);
            if row + 1 == drafts {
                break;
            }
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix_blob(context: u64, written: u64, width: usize) -> Vec<u8> {
        let mut blob = context.to_le_bytes().to_vec();
        blob.extend(written.to_le_bytes());
        blob.extend((0..width).flat_map(|_| 0.0f32.to_le_bytes()));
        blob
    }

    #[test]
    fn rejects_zero_head_counts() {
        let head_width = THREADS as usize;
        let width = 2 * head_width;
        assert!(validate_heads(2, 1, head_width, width).is_ok());
        for (heads, kv_heads) in [(0, 1), (2, 0), (0, 0)] {
            let error = validate_heads(heads, kv_heads, head_width, width).unwrap_err();
            assert!(error.to_string().contains("zero"), "{error}");
        }
    }

    #[test]
    fn rejects_prefix_context_that_mismatches_position() {
        let width = 4;
        let blob = prefix_blob(8, 5, width);
        let error = prefix_head(&blob, width, 16, 7).unwrap_err();
        assert!(error.downcast_ref::<InvalidPrefix>().is_some());
        assert!(error.to_string().contains("context"), "{error}");
        let (written, feature) = prefix_head(&blob, width, 16, 8).unwrap();
        assert_eq!(written, 5);
        assert_eq!(f32::decode(feature).unwrap(), vec![0.0; width]);
    }

    #[test]
    fn rejects_prefix_rows_past_context_or_capacity() {
        let width = 4;
        for (context, written, capacity) in [(8, 9, 16), (8, 5, 4)] {
            let blob = prefix_blob(context, written, width);
            let error = prefix_head(&blob, width, capacity, context as usize).unwrap_err();
            assert!(error.downcast_ref::<InvalidPrefix>().is_some());
        }
    }

    #[test]
    fn accepts_prefix_context_past_capacity_from_an_exhausted_drafter() {
        let width = 4;
        let blob = prefix_blob(20, 5, width);
        let (written, _) = prefix_head(&blob, width, 16, 20).unwrap();
        assert_eq!(written, 5);
    }
}
