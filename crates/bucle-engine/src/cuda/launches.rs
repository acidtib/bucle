use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaSlice, CudaView, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};

use crate::model::Layer;

use super::{
    ATTEND_GROUP, ATTEND_RELATIVE, ATTEND_SPLIT, COLUMNS_TILE, Chunk, ContextCapacity, Controller,
    Device, FULL_PREFILL_PAIR_BUDGET, Hidden, KIND_F32_COLUMNS, KIND_IQ2_S, KIND_IQ2_XS,
    KIND_IQ2_XXS, KIND_IQ3_XXS, KIND_MX8_REPACKED, KIND_NL4_REPACKED, KIND_NV4_REPACKED, KIND_Q4_K,
    KIND_Q5_K, KIND_Q5_REPACKED, KIND_Q6_K, KIND_Q8_REPACKED, KvFormat, KvPages, MAX_PROJECTIONS,
    MIX_THREADS, Matrix, Model, PeerSlot, PrefillActivations, Projections, Q8Activations,
    SPLIT_BATCH, Slot, Sources, THREADS, TILE_ROWS, TILE_THREADS, TILE_TOKENS, TILED_MIN_BATCH,
    TILED_QUERIES, TILED_RELATIVE, Vector, WIDE_ROW_TILE, WIDE_ROWS, WIDE_THREADS, grid, launch,
    launch_kv, partial_page_len,
};

impl Device {
    pub(super) fn slot(
        &self,
        model: &Model,
        (layer, sliding_rows): (&Layer, usize),
        context: ContextCapacity<'_>,
        format: KvFormat,
        indices: Option<&[u32]>,
        (peers, host): (Vec<PeerSlot>, Option<KvPages>),
    ) -> Result<Slot> {
        // A chunk appends all K/V before attention, so leave room for its
        // future positions without evicting keys needed by its first token.
        let context = if layer.sliding {
            let ring = context.limit.min(sliding_rows);
            ContextCapacity {
                limit: ring,
                page_rows: ring,
                pages: 1,
                rotated: None,
                full_prefill: &[],
            }
        } else {
            context
        };
        let alloc = |len| self.stream.alloc_zeros::<f32>(len);
        let kv = layer.kv_width();
        let past = model.config.kernel - 1;
        let hidden = model.config.width;
        let format = if layer.sliding && format.rotated() {
            KvFormat::F16
        } else {
            format
        };
        // Q8 scales cover 32 consecutive channels of one row.
        ensure!(
            format != KvFormat::Q8 || kv.is_multiple_of(KvFormat::Q8_BLOCK),
            "--kv-format q8_0 needs K/V widths that are multiples of {}, got {kv}",
            KvFormat::Q8_BLOCK
        );
        // Attention reads only positions already written by append_kv.
        Ok(Slot {
            kv: KvPages::planned(self, format, kv, context, indices)?,
            peers,
            host,
            sliding: layer.sliding,
            conv: [
                alloc(kv * past)?,
                alloc(kv * past)?,
                alloc(hidden * past)?,
                alloc(hidden * past)?,
            ],
        })
    }

    pub(super) fn gather(&self, matrix: &Matrix, ids: &[usize]) -> Result<Vector> {
        let batch = ids.len() as u32;
        let ids = self
            .stream
            .clone_htod(&ids.iter().map(|&id| id as u32).collect::<Vec<_>>())?;
        let mut out = self.buffer(matrix.width as usize * batch as usize)?;
        launch!(
            self,
            embedding,
            grid(matrix.width.div_ceil(THREADS), batch, 0),
            &matrix.data,
            &ids,
            &mut out,
            &matrix.kind,
            &matrix.width,
            &matrix.rows
        );
        Ok(out)
    }

    pub(super) fn quantize_prefill(&self, input: &CudaView<f32>) -> Result<Q8Activations> {
        const BLOCK: u32 = 32;
        let len = u32::try_from(input.len()).context("prefill activation size exceeds u32")?;
        ensure!(
            len > 0 && len.is_multiple_of(BLOCK),
            "prefill activations need complete blocks of {BLOCK} values"
        );
        let blocks = len / BLOCK;
        let mut codes = self.buffer(len as usize)?;
        let mut scales = self.buffer(blocks as usize)?;
        launch!(
            self,
            quantize_prefill_q8,
            grid(len.div_ceil(THREADS), 1, 0),
            input,
            &mut codes,
            &mut scales,
            &blocks
        );
        Ok(Q8Activations { codes, scales })
    }

    pub(super) fn project(
        &self,
        matrix: &Matrix,
        input: &Vector,
        (batch, tiled): (u32, bool),
        rows: u32,
        cap: f32,
    ) -> Result<Vector> {
        let mut out = self.buffer(rows as usize * batch as usize)?;
        let blocks = rows.div_ceil(THREADS / 32);
        let tiled_kernel = match matrix.kind {
            KIND_Q8_REPACKED => Some(&self.tiled_q8r),
            KIND_Q5_REPACKED => Some(&self.tiled_q5r),
            KIND_Q4_K => Some(&self.tiled_q4k),
            KIND_Q5_K => Some(&self.tiled_q5k),
            KIND_Q6_K => Some(&self.tiled_q6k),
            KIND_NV4_REPACKED => Some(&self.tiled_nv4r),
            KIND_NL4_REPACKED => Some(&self.tiled_nl4r),
            KIND_IQ2_XXS => Some(&self.tiled_iq2xxs),
            KIND_IQ2_XS => Some(&self.tiled_iq2xs),
            KIND_IQ2_S => Some(&self.tiled_iq2s),
            KIND_IQ3_XXS => Some(&self.tiled_iq3xxs),
            KIND_MX8_REPACKED => Some(&self.tiled_mx8r),
            _ => None,
        }
        .filter(|_| tiled && batch >= TILED_MIN_BATCH && matrix.width.is_multiple_of(32));
        if let Some(kernel) = tiled_kernel {
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(TILE_ROWS), batch.div_ceil(TILE_TOKENS), 1),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let dp4a_kernel = match matrix.kind {
                KIND_Q8_REPACKED => Some(&self.tiled_q8r_dp4a),
                KIND_Q4_K => Some(&self.tiled_q4k_dp4a),
                KIND_Q5_K => Some(&self.tiled_q5k_dp4a),
                KIND_Q6_K => Some(&self.tiled_q6k_dp4a),
                _ => None,
            };
            if let Some(kernel) =
                dp4a_kernel.filter(|_| self.prefill_activations == PrefillActivations::Q8)
            {
                let Q8Activations { codes, scales } = self.quantize_prefill(&input.as_view())?;
                let mut args = self.stream.launch_builder(kernel);
                args.arg(&matrix.data)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&mut out)
                    .arg(&matrix.width)
                    .arg(&matrix.rows)
                    .arg(&rows)
                    .arg(&batch)
                    .arg(&cap);
                // SAFETY: matches the dp4a kernels' signature. There is one code
                // per input value, one scale per 32 values, and `rows` outputs per token.
                unsafe { args.launch(config) }.context("tiled dp4a projection")?;
                return Ok(out);
            }
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.width)
                .arg(&matrix.rows)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the tiled kernels' signature, with live buffers sized
            // for `rows` outputs per token and width % 32 == 0.
            unsafe { args.launch(config) }.context("tiled projection")?;
            return Ok(out);
        }
        let specialized = match matrix.kind {
            KIND_Q8_REPACKED => Some((&self.matvec_q8r, &self.matbatch_q8r)),
            KIND_Q5_REPACKED => Some((&self.matvec_q5r, &self.matbatch_q5r)),
            KIND_Q4_K => Some((&self.matvec_q4k, &self.matbatch_q4k)),
            KIND_Q5_K => Some((&self.matvec_q5k, &self.matbatch_q5k)),
            KIND_Q6_K => Some((&self.matvec_q6k, &self.matbatch_q6k)),
            KIND_NV4_REPACKED => Some((&self.matvec_nv4r, &self.matbatch_nv4r)),
            KIND_NL4_REPACKED => Some((&self.matvec_nl4r, &self.matbatch_nl4r)),
            KIND_IQ2_XXS => Some((&self.matvec_iq2xxs, &self.matbatch_iq2xxs)),
            KIND_IQ2_XS => Some((&self.matvec_iq2xs, &self.matbatch_iq2xs)),
            KIND_IQ2_S => Some((&self.matvec_iq2s, &self.matbatch_iq2s)),
            KIND_IQ3_XXS => Some((&self.matvec_iq3xxs, &self.matbatch_iq3xxs)),
            KIND_MX8_REPACKED => Some((&self.matvec_mx8r, &self.matbatch_mx8r)),
            _ => None,
        };
        if let Some((single, batched)) = specialized {
            // The batched Q8_0 kernel gives each warp two rows and reuses each input
            // load across them, so its blocks cover 8 rows instead of 4.
            let (kernel, tile, row_blocks) = if batch == 1 {
                (single, 1, blocks)
            } else if matrix.kind == KIND_Q8_REPACKED {
                (batched, 4, rows.div_ceil((THREADS / 32) * 2))
            } else {
                (batched, 4, blocks)
            };
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.width)
                .arg(&matrix.rows)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the shared signature of the specialized projection kernels,
            // with live buffers sized for `rows` outputs per token.
            unsafe { args.launch(grid(row_blocks, batch.div_ceil(tile), 0)) }
                .context("specialized projection")?;
        } else if matrix.kind <= 2 && rows <= WIDE_ROWS {
            // Prefill blocks take WIDE_ROW_TILE rows (`matbatch_wide_tiles`, bit-identical).
            let (kernel, row_tile) = if batch == 1 {
                (&self.matvec_wide, 1)
            } else {
                (&self.matbatch_wide_tiles, WIDE_ROW_TILE)
            };
            let tile = if batch == 1 { 1 } else { 4 };
            let mut args = self.stream.launch_builder(kernel);
            args.arg(&matrix.data)
                .arg(input)
                .arg(&mut out)
                .arg(&matrix.kind)
                .arg(&matrix.width)
                .arg(&rows)
                .arg(&batch)
                .arg(&cap);
            // SAFETY: matches the CUDA signature of matvec_wide and matbatch_wide_tiles, with
            // live buffers sized for `rows` outputs per token.
            // 512 threads: a block reads a whole 2,304- or 4,608-column row, and with 128
            // threads too few loads were in flight (11.6 us for the controllers' 64 rows).
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(row_tile), batch.div_ceil(tile), 1),
                block_dim: (WIDE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }.context("matvec_wide")?;
        } else if matrix.kind == KIND_F32_COLUMNS {
            ensure!(cap == 0.0, "column-major matrices take no soft cap");
            if batch == 1 {
                launch!(
                    self,
                    matvec_columns,
                    grid(rows.div_ceil(THREADS), 1, 0),
                    &matrix.data,
                    input,
                    &mut out,
                    &matrix.width,
                    &rows
                );
            } else {
                launch!(
                    self,
                    matbatch_columns,
                    grid(rows.div_ceil(THREADS), batch.div_ceil(COLUMNS_TILE), 0),
                    &matrix.data,
                    input,
                    &mut out,
                    &matrix.width,
                    &rows,
                    &batch
                );
            }
        } else if batch == 1 {
            launch!(
                self,
                matvec,
                grid(blocks, 1, 0),
                &matrix.data,
                input,
                &mut out,
                &matrix.kind,
                &matrix.width,
                &rows,
                &batch,
                &cap
            );
        } else {
            launch!(
                self,
                matbatch,
                grid(blocks, batch.div_ceil(4), 0),
                &matrix.data,
                input,
                &mut out,
                &matrix.kind,
                &matrix.width,
                &rows,
                &batch,
                &cap
            );
        }
        Ok(out)
    }

    /// Grouped projection for all cached experts of one visit (`ExpertTask` in the
    /// kernels): `tasks` holds two words per expert, `packed` input rows in total, at
    /// most `widest` per expert. Each expert's rows match a `project` call on its slot.
    /// `tiled` selects the tiled kernels, for tasks of at least `TILED_MIN_BATCH` rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts(
        &self,
        kind: u32,
        tasks: &CudaView<u64>,
        input: &CudaView<f32>,
        out: &mut Vector,
        (width, rows): (u32, u32),
        (widest, experts): (u32, u32),
        (tiled, shared_input): (bool, bool),
    ) -> Result<()> {
        if experts == 0 {
            return Ok(());
        }
        let (single, batched, tiled_kernel) = match kind {
            KIND_Q8_REPACKED => (
                if shared_input {
                    &self.experts_shared_q8r
                } else {
                    &self.experts_q8r
                },
                &self.experts_batch_q8r,
                &self.experts_tiled_q8r,
            ),
            KIND_NV4_REPACKED => (
                if shared_input {
                    &self.experts_shared_nv4r
                } else {
                    &self.experts_nv4r
                },
                &self.experts_batch_nv4r,
                &self.experts_tiled_nv4r,
            ),
            KIND_NL4_REPACKED => (
                if shared_input {
                    &self.experts_shared_nl4r
                } else {
                    &self.experts_nl4r
                },
                &self.experts_batch_nl4r,
                &self.experts_tiled_nl4r,
            ),
            KIND_IQ2_XXS => (
                if shared_input {
                    &self.experts_shared_iq2xxs
                } else {
                    &self.experts_iq2xxs
                },
                &self.experts_batch_iq2xxs,
                &self.experts_tiled_iq2xxs,
            ),
            KIND_IQ2_XS => (
                if shared_input {
                    &self.experts_shared_iq2xs
                } else {
                    &self.experts_iq2xs
                },
                &self.experts_batch_iq2xs,
                &self.experts_tiled_iq2xs,
            ),
            KIND_IQ2_S => (
                if shared_input {
                    &self.experts_shared_iq2s
                } else {
                    &self.experts_iq2s
                },
                &self.experts_batch_iq2s,
                &self.experts_tiled_iq2s,
            ),
            KIND_IQ3_XXS => (
                if shared_input {
                    &self.experts_shared_iq3xxs
                } else {
                    &self.experts_iq3xxs
                },
                &self.experts_batch_iq3xxs,
                &self.experts_tiled_iq3xxs,
            ),
            KIND_Q5_K => (
                if shared_input {
                    &self.experts_shared_q5k
                } else {
                    &self.experts_q5k
                },
                &self.experts_batch_q5k,
                &self.experts_tiled_q5k,
            ),
            KIND_MX8_REPACKED => (
                if shared_input {
                    &self.experts_shared_mx8r
                } else {
                    &self.experts_mx8r
                },
                &self.experts_batch_mx8r,
                &self.experts_tiled_mx8r,
            ),
            _ => bail!("cached experts must use a repacked format"),
        };
        let (kernel, config) = if tiled {
            ensure!(
                width.is_multiple_of(32),
                "tiled experts need width % 32 == 0"
            );
            let config = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(TILE_ROWS),
                    widest.div_ceil(TILE_TOKENS),
                    experts,
                ),
                block_dim: (TILE_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            (tiled_kernel, config)
        } else {
            let (kernel, tile) = if widest == 1 {
                (single, 1)
            } else {
                (batched, 4)
            };
            let config = LaunchConfig {
                grid_dim: (rows.div_ceil(THREADS / 32), widest.div_ceil(tile), experts),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            (kernel, config)
        };
        if tiled && self.prefill_activations == PrefillActivations::Q8 {
            let dp4a = match kind {
                KIND_Q8_REPACKED => Some(&self.experts_tiled_q8r_dp4a),
                KIND_NV4_REPACKED => Some(&self.experts_tiled_nv4r_dp4a),
                KIND_IQ2_XXS => Some(&self.experts_tiled_iq2xxs_dp4a),
                KIND_IQ2_XS => Some(&self.experts_tiled_iq2xs_dp4a),
                KIND_IQ2_S => Some(&self.experts_tiled_iq2s_dp4a),
                KIND_IQ3_XXS => Some(&self.experts_tiled_iq3xxs_dp4a),
                KIND_Q5_K => Some(&self.experts_tiled_q5k_dp4a),
                _ => None,
            };
            if let Some(kernel) = dp4a {
                let Q8Activations { codes, scales } = self.quantize_prefill(input)?;
                let mut args = self.stream.launch_builder(kernel);
                args.arg(tasks)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(out)
                    .arg(&width)
                    .arg(&rows);
                // SAFETY: same task and output layout as the FP32 launch below. The
                // quantized input keeps the packed row order with one scale per 32 codes.
                unsafe { args.launch(config) }.context("grouped dp4a expert projection")?;
                return Ok(());
            }
        }
        let mut args = self.stream.launch_builder(kernel);
        args.arg(tasks).arg(input).arg(out).arg(&width).arg(&rows);
        // SAFETY: matches the grouped kernels' signature. Every task points at a live
        // slot of this format holding `rows` rows of `width`, and its run of packed rows
        // lies inside `out`. The input rows are packed the same way unless a one-token
        // visit supplies one shared row to all experts.
        unsafe { args.launch(config) }.context("grouped expert projection")?;
        Ok(())
    }

    pub(super) fn mat(
        &self,
        matrix: &Matrix,
        input: &Vector,
        batch: (u32, bool),
    ) -> Result<Vector> {
        self.project(matrix, input, batch, matrix.rows, 0.0)
    }

    /// Projects one input through several matrices. Repacked matrices of one format and width
    /// share a launch: about half of a decode visit's projections are small (sinks 24
    /// rows, dynamic convolution 32, relative 384), and a launch costs about 6 us however
    /// little it reads. Outputs are bit-identical to `mat`.
    pub(super) fn mats(
        &self,
        matrices: &[&Matrix],
        input: &Vector,
        (batch, tiled): (u32, bool),
    ) -> Result<Vec<Vector>> {
        let shared = matrices.first().filter(|first| {
            matrices.len() <= MAX_PROJECTIONS
                && matches!(first.kind, KIND_Q8_REPACKED | KIND_Q5_REPACKED)
                && matrices
                    .iter()
                    .all(|matrix| matrix.kind == first.kind && matrix.width == first.width)
        });
        let Some(first) = shared else {
            return matrices
                .iter()
                .map(|matrix| self.mat(matrix, input, (batch, tiled)))
                .collect();
        };
        let mut outputs = matrices
            .iter()
            .map(|matrix| self.buffer(matrix.rows as usize * batch as usize))
            .collect::<Result<Vec<Vector>>>()?;
        let mut projections = Projections::default();
        let mut most_rows = 0;
        for (index, (matrix, output)) in matrices.iter().zip(&mut outputs).enumerate() {
            // Event tracking is off (`Device::new`), so the guards record nothing and
            // the stream order alone orders these buffers.
            projections.weights[index] = matrix.data.device_ptr(&self.stream).0;
            projections.out[index] = output.device_ptr_mut(&self.stream).0;
            projections.stored[index] = matrix.rows;
            most_rows = most_rows.max(matrix.rows);
        }
        let tiled = tiled
            && batch >= TILED_MIN_BATCH
            && matrices.iter().all(|m| m.width.is_multiple_of(32));
        let q5 = first.kind == KIND_Q5_REPACKED;
        let (kernel, tile) = match (q5, tiled, batch == 1) {
            (false, true, _) => (&self.tiled_multi_q8r, TILE_TOKENS),
            (true, true, _) => (&self.tiled_multi_q5r, TILE_TOKENS),
            (false, false, true) => (&self.matvec_multi_q8r, 1),
            (true, false, true) => (&self.matvec_multi_q5r, 1),
            (false, false, false) => (&self.matbatch_multi_q8r, 4),
            (true, false, false) => (&self.matbatch_multi_q5r, 4),
        };
        let width = first.width;
        let (row_blocks, threads) = if tiled {
            (most_rows.div_ceil(TILE_ROWS), TILE_THREADS)
        } else if batch == 1 || q5 {
            (most_rows.div_ceil(THREADS / 32), THREADS)
        } else {
            // `matbatch_multi_q8r` gives each warp two rows and reuses the input loads.
            (most_rows.div_ceil((THREADS / 32) * 2), THREADS)
        };
        let config = LaunchConfig {
            grid_dim: (row_blocks, batch.div_ceil(tile), matrices.len() as u32),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        if tiled && !q5 && self.prefill_activations == PrefillActivations::Q8 {
            let Q8Activations { codes, scales } = self.quantize_prefill(&input.as_view())?;
            launch!(
                self,
                tiled_multi_q8r_dp4a,
                config,
                &projections,
                &codes,
                &scales,
                &width,
                &batch
            );
            return Ok(outputs);
        }
        let mut args = self.stream.launch_builder(kernel);
        args.arg(&projections).arg(input).arg(&width).arg(&batch);
        // SAFETY: matches `Projections` and the multi-projection kernels; every pointer
        // is a live matrix or an output sized for its rows times `batch`.
        unsafe { args.launch(config) }.context("multi-matrix projection")?;
        Ok(outputs)
    }

    pub(super) fn norm(
        &self,
        input: &Vector,
        weight: Option<&Vector>,
        shape: (u32, u32),
        epsilon: f32,
    ) -> Result<Vector> {
        self.normalize(input, weight, shape, (epsilon, 0.0), (1.0, 0.0, 0))
    }

    pub(super) fn normalize(
        &self,
        input: &Vector,
        weight: Option<&Vector>,
        (width, batch): (u32, u32),
        (epsilon, limit): (f32, f32),
        (floor, alpha, pos): (f32, f32, u32),
    ) -> Result<Vector> {
        let mut out = self.buffer(input.len())?;
        let heads = input.len() as u32 / (width * batch);
        let has_weight = u32::from(weight.is_some());
        let clip = u32::from(limit > 0.0);
        // One block per head; a single-head row is a full hidden row, so it gets the
        // wide block. This changes that row's reduction order, within the gates.
        let config = if heads == 1 {
            LaunchConfig {
                grid_dim: (1, batch, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            grid(heads, batch, 0)
        };
        launch!(
            self,
            normalize,
            config,
            input,
            weight.unwrap_or(input),
            &mut out,
            &width,
            &heads,
            &has_weight,
            &clip,
            &epsilon,
            &limit,
            &floor,
            &alpha,
            &pos
        );
        Ok(out)
    }

    /// Packs `blocks` oldest first, the layout `Sources` reads newest first.
    pub(super) fn pack(&self, blocks: &[Hidden], len: usize) -> Result<Vector> {
        let mut packed = self.buffer(len * blocks.len().max(1))?;
        for (index, block) in blocks.iter().enumerate() {
            let mut view = packed
                .try_slice_mut(index * len..(index + 1) * len)
                .context("invalid mix source")?;
            self.stream.memcpy_dtod(block.as_ref(), &mut view)?;
        }
        Ok(packed)
    }

    pub(super) fn mix(
        &self,
        sources: Sources<'_>,
        query: (&Vector, usize),
        width: u32,
        batch: u32,
    ) -> Result<Vector> {
        let len = width as usize * batch as usize;
        let blocks = sources.blocks as u32;
        let count = blocks + u32::from(sources.partial.is_some());
        ensure!(
            sources.stack.len() >= sources.blocks * len,
            "mix block stack is too small"
        );
        // Without a partial sum the kernels never read it; any live buffer will do.
        let partial = sources.partial.unwrap_or(sources.stack);
        let start = query.1 * width as usize;
        let query = query
            .0
            .try_slice(start..start + width as usize)
            .context("missing query row")?;
        let mut scores: Vector = self.buffer(2 * count as usize * batch as usize)?;
        launch!(
            self,
            mix_scores,
            LaunchConfig {
                grid_dim: (batch, count, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            sources.stack,
            partial,
            &query,
            &mut scores,
            &width,
            &batch,
            &blocks,
            &count
        );
        let mut out = self.buffer(len)?;
        launch!(
            self,
            mix_blend,
            LaunchConfig {
                grid_dim: (width.div_ceil(THREADS), batch, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 2 * count * 4,
            },
            sources.stack,
            partial,
            &scores,
            &mut out,
            &width,
            &batch,
            &blocks,
            &count
        );
        Ok(out)
    }

    pub(super) fn control(
        &self,
        dest: &Vector,
        message: &Vector,
        controller: &Controller,
        batch: u32,
    ) -> Result<Vector> {
        let len = dest.len();
        let width = (len / batch as usize) as u32;
        let mut pair = self.buffer(len * 2)?;
        launch!(
            self,
            controller_pair,
            LaunchConfig {
                grid_dim: (batch, 2, 1),
                block_dim: (MIX_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            dest,
            message,
            &mut pair,
            &width
        );
        let hidden = self.mat(&controller.down, &pair, (batch, false))?;
        let gain_forget = self.mat(&controller.gain_forget, &hidden, (batch, false))?;
        let mut out = self.buffer(len)?;
        launch!(
            self,
            blend,
            grid((len as u32).div_ceil(THREADS), 1, 0),
            dest,
            message,
            &gain_forget,
            &mut out,
            &width,
            &len
        );
        Ok(out)
    }

    pub(super) fn conv(
        &self,
        input: &Vector,
        weights: &Vector,
        history: &mut Vector,
        dynamic: Option<(&Vector, u32)>,
        chunk: Chunk,
        kernel: u32,
    ) -> Result<Vector> {
        let mut out = self.buffer(input.len())?;
        let channels = (input.len() / chunk.batch as usize) as u32;
        let (taps, head_width) = dynamic.unwrap_or((input, 0));
        let keep = u32::from(chunk.keep_history);
        launch!(
            self,
            convolve,
            grid(channels.div_ceil(THREADS), 1, 0),
            input,
            weights,
            taps,
            history,
            &mut out,
            &channels,
            &kernel,
            &head_width,
            &chunk.position,
            &chunk.batch,
            &keep
        );
        Ok(out)
    }

    pub(super) fn copy(&self, vector: &Vector) -> Result<Vector> {
        let mut out = self.buffer(vector.len())?;
        self.stream.memcpy_dtod(vector, &mut out)?;
        Ok(out)
    }

    /// Appends `rows` of K and V at `position`, converting to the cache's stored type.
    pub(super) fn append_kv(
        &self,
        k: &Vector,
        v: &Vector,
        kv: &KvPages,
        (position, rows): (u32, u32),
    ) -> Result<()> {
        self.append_rows([k, v], kv, (position, rows), 0, u32::MAX)
    }

    pub(super) fn append_span(
        &self,
        k: &Vector,
        v: &Vector,
        kv: &KvPages,
        chunk: Chunk,
        rows: std::ops::Range<u32>,
        local: u32,
    ) -> Result<()> {
        self.append_rows(
            [k, v],
            kv,
            (chunk.position + rows.start, rows.end - rows.start),
            rows.start,
            local,
        )
    }

    pub(super) fn append_rows(
        &self,
        [k, v]: [&Vector; 2],
        kv: &KvPages,
        (position, rows): (u32, u32),
        source_row: u32,
        local: u32,
    ) -> Result<()> {
        let width = kv.width as u32;
        if let Some((head_width, _)) = &kv.rotated {
            let dispatch = kv.rotated_dispatch(self)?;
            let mut dims = grid(width / head_width, rows, 2 * head_width * 4);
            dims.block_dim.0 = *head_width;
            launch!(
                dispatch,
                append_rotated,
                dims,
                k,
                v,
                &kv.table,
                &kv.page_rows,
                &kv.capacity,
                &kv.index_address,
                &width,
                &position,
                &source_row,
                &local,
                head_width
            );
            return Ok(());
        }
        // THREADS is whole warps and Q8 widths are whole blocks, so each warp of
        // append_kv_q8 quantizes one block.
        launch_kv!(
            self,
            [append_kv, append_kv_f16, append_kv_q8],
            grid(width.div_ceil(THREADS), rows, 0),
            [k, v],
            kv,
            [&width, &position, &source_row, &local]
        );
        Ok(())
    }

    pub(super) fn rotate_q4(
        &self,
        input: &Vector,
        kv: &KvPages,
        heads: u32,
        batch: u32,
    ) -> Result<Vector> {
        let (width, _) = kv
            .rotated
            .as_ref()
            .context("missing rotated K/V head width")?;
        let dispatch = kv.rotated_dispatch(self)?;
        let mut dims = grid(heads, batch, 4 * width);
        dims.block_dim.0 = *width;
        let mut out = self.buffer(input.len())?;
        launch!(dispatch, rotate_q4, dims, input, &mut out, width);
        Ok(out)
    }

    /// Attention for `batch` queries at `position`. `inputs` are q, relative, sinks and
    /// the relative bias table; `shape` is (head width, heads, KV heads, relative width,
    /// extent, window).
    pub(super) fn attend(
        &self,
        inputs: [&Vector; 4],
        kv: &KvPages,
        shape: [u32; 6],
        (position, batch, sliding): (u32, u32, bool),
    ) -> Result<Vector> {
        let pages = if sliding {
            1
        } else {
            (position + batch).div_ceil(kv.page_rows)
        };
        let mut partial = self.buffer::<f32>(partial_page_len(shape, batch) * pages as usize)?;
        self.attend_partials(inputs, kv, shape, (position, batch, sliding), &mut partial)?;
        let [q, ..] = inputs;
        self.merge_partials(q, shape, batch, pages, &partial)
    }

    pub(super) fn attend_partials(
        &self,
        inputs: [&Vector; 4],
        kv: &KvPages,
        shape: [u32; 6],
        (position, batch, sliding): (u32, u32, bool),
        partial: &mut Vector,
    ) -> Result<()> {
        let [q, relative, sinks, table] = inputs;
        let [width, heads, kv_heads, rel_width, extent, window] = shape;
        let group = heads / kv_heads;
        let end = position + batch;
        let pages = if sliding { 1 } else { kv.active(end) };
        if batch > SPLIT_BATCH
            && width == THREADS
            && rel_width == TILED_RELATIVE
            && group <= TILED_QUERIES
        {
            // A prefill chunk: tile queries so each key and value row is read once per
            // block instead of once per (token, head). Full-attention visits use twice
            // the warps and rows per block: their tiles start at page boundaries, so
            // every query sees the same tiles in the same order. A ring's tiles start
            // at the block's lowest key, so sliding visits keep the 128-thread shape.
            let scale = if sliding { 1 } else { 2 };
            let tokens = scale * TILED_QUERIES / group;
            let mut grid = grid(kv_heads, batch.div_ceil(tokens), 0);
            grid.grid_dim.2 = pages;
            grid.block_dim.0 = scale * THREADS;
            if sliding {
                launch_kv!(
                    self,
                    [
                        attend_tiled,
                        attend_tiled_f16,
                        attend_tiled_q8,
                        attend_tiled_rotated
                    ],
                    grid,
                    [q, relative, sinks, table],
                    kv,
                    [
                        partial, &width, &heads, &kv_heads, &rel_width, &extent, &window,
                        &position, &batch, &tokens, &1u32,
                    ]
                );
            } else {
                let kernel = kv
                    .rotated
                    .as_ref()
                    .map(|(_, kernels)| &kernels.attend_tiled_full_rotated)
                    .or(kv.full_prefill.as_ref())
                    .context("missing full-attention prefill kernel on page device")?;
                let blocks = grid.grid_dim.1;
                let mut first_block = 0;
                while first_block < blocks {
                    // Use the last query's exclusive key end for every query in this
                    // launch, even when the device owns only some of those pages.
                    let first_token = first_block * tokens;
                    let next_block = (first_block + 1..=blocks)
                        .take_while(|&block| {
                            let end_token = block.saturating_mul(tokens).min(batch);
                            u64::from(end_token - first_token) * u64::from(position + end_token)
                                <= FULL_PREFILL_PAIR_BUDGET
                        })
                        .last()
                        .context("one full-attention query block exceeds the launch budget")?;
                    grid.grid_dim.1 = next_block - first_block;
                    let mut args = self.stream.launch_builder(kernel);
                    args.arg(q)
                        .arg(relative)
                        .arg(sinks)
                        .arg(table)
                        .arg(&kv.table)
                        .arg(&kv.page_rows)
                        .arg(&kv.capacity)
                        .arg(&kv.index_address)
                        .arg(&mut *partial)
                        .arg(&width)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&rel_width)
                        .arg(&extent)
                        .arg(&window)
                        .arg(&position)
                        .arg(&batch)
                        .arg(&tokens)
                        .arg(&first_block);
                    // SAFETY: Arguments match the full-attention CUDA signature. The
                    // blocks write disjoint query rows in the original partial buffer.
                    unsafe { args.launch(grid) }.context("attend_tiled_full")?;
                    first_block = next_block;
                }
            }
        } else {
            // Larger chunks already fill the GPU with query heads. Keep the fallback
            // block as wide as the window for a ring or one full page otherwise.
            let split = if batch <= SPLIT_BATCH {
                ATTEND_SPLIT
            } else if sliding {
                window
            } else {
                kv.page_rows
            };
            let gqa = width == THREADS
                && rel_width <= ATTEND_RELATIVE
                && split <= ATTEND_SPLIT
                && heads % kv_heads == 0
                && group <= ATTEND_GROUP;
            let first_block = if sliding {
                (position + 1).saturating_sub(window) / split
            } else {
                0
            };
            let total_blocks = if let Some(&last) = kv.active_indices(end).last() {
                // Every earlier local page has a full set of blocks, but the last
                // local page is short only if it is also the last global page seen.
                let last_rows = (end - last * kv.page_rows).min(kv.page_rows);
                (pages - 1) * (kv.page_rows / split) + last_rows.div_ceil(split)
            } else {
                end.div_ceil(split) - first_block
            };
            let blocks_per_page = if sliding {
                total_blocks
            } else {
                kv.page_rows / split
            };
            let mut blocks =
                self.buffer::<f32>(partial_page_len(shape, batch) * total_blocks as usize)?;
            let mut dims = grid(if gqa { kv_heads } else { heads }, batch, 0);
            dims.grid_dim.2 = total_blocks;
            if gqa {
                // One block per KV head serves the whole GQA group.
                launch_kv!(
                    self,
                    [
                        attend_split,
                        attend_split_f16,
                        attend_split_q8,
                        attend_split_rotated
                    ],
                    dims,
                    [q, relative, sinks, table],
                    kv,
                    [
                        &mut blocks,
                        &width,
                        &heads,
                        &kv_heads,
                        &rel_width,
                        &extent,
                        &window,
                        &position,
                        &split,
                        &first_block,
                    ]
                );
            } else {
                launch_kv!(
                    self,
                    [attend, attend_f16, attend_q8, attend_rotated],
                    dims,
                    [q, relative, sinks, table],
                    kv,
                    [
                        &mut blocks,
                        &width,
                        &heads,
                        &kv_heads,
                        &rel_width,
                        &extent,
                        &window,
                        &position,
                        &split,
                        &first_block,
                    ]
                );
            }
            let mut page_grid = grid(heads, batch, blocks_per_page.min(total_blocks) * 4);
            page_grid.grid_dim.2 = pages;
            launch!(
                self,
                attend_page,
                page_grid,
                &blocks,
                partial,
                &width,
                &heads,
                &total_blocks,
                &blocks_per_page,
                &kv.index_address
            );
        }
        Ok(())
    }

    pub(super) fn merge_partials(
        &self,
        q: &Vector,
        shape: [u32; 6],
        batch: u32,
        pages: u32,
        partial: &Vector,
    ) -> Result<Vector> {
        let [width, heads, ..] = shape;
        let mut out = self.buffer(q.len())?;
        launch!(
            self,
            attend_merge,
            grid(heads, batch, 0),
            partial,
            &mut out,
            &width,
            &heads,
            &pages
        );
        Ok(out)
    }

    pub(super) fn pointwise(&self, left: &Vector, right: &Vector, gate: bool) -> Result<Vector> {
        let len = left.len();
        let mut out = self.buffer(len)?;
        let dims = grid((len as u32).div_ceil(THREADS), 1, 0);
        if gate {
            launch!(self, gate, dims, left, right, &mut out, &len);
        } else {
            launch!(self, add, dims, left, right, &mut out, &len);
        }
        Ok(out)
    }

    pub(super) fn routes(
        &self,
        logits: &Vector,
        bias: Option<&Vector>,
        forced: Option<&CudaSlice<u32>>,
        (experts, top, batch): (u32, u32, u32),
        scale: f32,
    ) -> Result<(CudaSlice<u32>, Vector)> {
        // `route_top` in the kernel.
        ensure!(
            top <= 64,
            "at most 64 experts per token are supported on CUDA"
        );
        let len = top as usize * batch as usize;
        let mut chosen = self.buffer(len)?;
        let mut weights = self.buffer(len)?;
        let unused = self.buffer::<u32>(1)?;
        let has_bias = u32::from(bias.is_some());
        let has_forced = u32::from(forced.is_some());
        launch!(
            self,
            route,
            grid(batch, 1, experts * 8),
            logits,
            bias.unwrap_or(logits),
            forced.unwrap_or(&unused),
            &mut chosen,
            &mut weights,
            &experts,
            &top,
            &has_bias,
            &has_forced,
            &scale
        );
        Ok((chosen, weights))
    }
}
