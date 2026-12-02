use std::{ops::Range, path::PathBuf};

use super::*;
use crate::{
    cuda::KvBuffer,
    ringloop::{
        Ffn, RingLoopModel,
        forward::{Bank as CpuBank, Slot as CpuSlot, loop_norm, rms_norm, rotate},
    },
};

const NORM_REL_L2: f64 = 3e-6;
const PROJECTION_REL_L2: f64 = 1e-5;
const BATCH: usize = 5;
const QKV_REL_L2: f64 = 2e-5;
const ATTENTION_REL_L2: f64 = 3e-5;
const MESSAGE_REL_L2: f64 = 1e-5;
const DELTA_REL_L2: f64 = 3e-5;
const NORM_INPUT_REL_L2: f64 = 1e-5;

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_MODEL"]
fn ringloop_q4_k_m_dense_primitives() -> Result<()> {
    compare_checkpoint("BUCLE_RINGLOOP_MODEL", 717_569_024)
}

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_BF16_MODEL"]
fn ringloop_bf16_dense_primitives() -> Result<()> {
    compare_checkpoint("BUCLE_RINGLOOP_BF16_MODEL", 1_971_862_528)
}

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_MODEL"]
fn ringloop_q4_k_m_full_causal_attention() -> Result<()> {
    compare_attention("BUCLE_RINGLOOP_MODEL")
}

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_BF16_MODEL"]
fn ringloop_bf16_full_causal_attention() -> Result<()> {
    compare_attention("BUCLE_RINGLOOP_BF16_MODEL")
}

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_MODEL"]
fn ringloop_q4_k_m_pass_bank_controllers() -> Result<()> {
    compare_pass_bank("BUCLE_RINGLOOP_MODEL")
}

#[test]
#[ignore = "requires CUDA and BUCLE_RINGLOOP_BF16_MODEL"]
fn ringloop_bf16_pass_bank_controllers() -> Result<()> {
    compare_pass_bank("BUCLE_RINGLOOP_BF16_MODEL")
}

fn load_checkpoint(variable: &str) -> Result<RingLoopModel> {
    let path = std::env::var_os(variable)
        .map(PathBuf::from)
        .with_context(|| format!("{variable} must point to the RingLoop GGUF"))?;
    ensure!(path.is_absolute(), "{variable} must be an absolute path");
    RingLoopModel::load(path)
}

fn compare_pass_bank(variable: &str) -> Result<()> {
    let model = load_checkpoint(variable)?;
    let config = model.config();
    let visits = model.schedule().visits();
    let width = config.width;
    let core = config.loop_start..config.loop_end;
    assert_eq!(config.gate_rank, 64);
    assert!(config.passes >= 2 && core.len() >= 2 && config.loop_end < config.layers);
    let mut gpu = RingLoopCudaState::new(&model)?;
    for batch in [1, BATCH] {
        let initial = pass_fixture(width, batch, 0);
        let outputs: Vec<_> = visits
            .iter()
            .map(|visit| pass_fixture(width, batch, visit.slot + 1))
            .collect();
        let mut banks: Vec<Vec<CpuBank>> = (1..config.passes)
            .map(|_| (0..batch).map(|_| CpuBank::default()).collect())
            .collect();
        for (visit, output) in visits.iter().zip(&outputs) {
            if core.contains(&visit.layer) && visit.pass + 1 < config.passes {
                for (bank, row) in banks[visit.pass].iter_mut().zip(output.chunks_exact(width)) {
                    bank.push(row);
                }
            }
        }
        let (input, _) = gpu.upload_hidden(&initial)?;
        let mut index = 0;
        let result = gpu.run_chunk(input, |gpu, visit, input, bank| {
            assert_eq!(visit, visits[index]);
            let expected = if visit.layer == core.start && visit.pass > 0 {
                &outputs[core.start - 1]
            } else if index == 0 {
                &initial
            } else {
                &outputs[index - 1]
            };
            assert_eq!(gpu.device.stream.clone_dtoh(&input)?, *expected);
            if visit.pass == 0 {
                assert!(bank.is_none());
                assert!(gpu.prepare_attention_input(visit, &input, bank)?.is_none());
                assert!(gpu.prepare_ffn_input(visit, &input, bank)?.is_none());
            } else if visit.layer == core.start || visit.layer + 1 == core.end {
                let ffn_input = pass_fixture(width, batch, visits.len() + visit.slot);
                let (device_ffn, _) = gpu.upload_hidden(&ffn_input)?;
                let attention = gpu
                    .prepare_attention_input(visit, &input, bank)?
                    .context("missing adapted attention input")?;
                let ffn = gpu
                    .prepare_ffn_input(visit, &device_ffn, bank)?
                    .context("missing adapted FFN input")?;
                let weights = model.weights.layers[visit.layer]
                    .loop_weights
                    .as_ref()
                    .context("missing CPU loop weights")?;
                let map = &model.weights.map;
                let mode = format!("batch {batch}, pass {}, layer {}", visit.pass, visit.layer);
                for (query_row, (site, rows, controller, prepared)) in [
                    ("attention", expected, &weights.attention, attention),
                    ("FFN", &ffn_input, &weights.ffn, ffn),
                ]
                .into_iter()
                .enumerate()
                {
                    let query = weights.message_queries.row(map, query_row)?;
                    let messages = gpu.device.stream.clone_dtoh(&prepared.message)?;
                    let deltas = gpu.device.stream.clone_dtoh(&prepared.delta)?;
                    let norm_inputs = gpu.device.stream.clone_dtoh(&prepared.norm_input)?;
                    assert_eq!(messages.len(), rows.len());
                    assert_eq!(deltas.len(), rows.len());
                    assert_eq!(norm_inputs.len(), rows.len());
                    for (token, (row, bank)) in rows
                        .chunks_exact(width)
                        .zip(&banks[visit.pass - 1])
                        .enumerate()
                    {
                        let range = token * width..(token + 1) * width;
                        let message = bank.read(&query);
                        let delta = controller_delta(controller, map, row, &message)?;
                        let norm_input = controller.apply(map, row, &message)?;
                        for (name, actual, expected, tolerance) in [
                            ("message", &messages, message, MESSAGE_REL_L2),
                            ("delta", &deltas, delta, DELTA_REL_L2),
                            ("norm input", &norm_inputs, norm_input, NORM_INPUT_REL_L2),
                        ] {
                            assert_rel_l2(
                                &format!("{site} {name}"),
                                token,
                                &mode,
                                &actual[range.clone()],
                                &expected,
                                tolerance,
                            );
                        }
                    }
                }
                assert_eq!(gpu.device.stream.clone_dtoh(&input)?, *expected);
                assert_eq!(gpu.device.stream.clone_dtoh(&device_ffn)?, ffn_input);
            }
            let output = gpu.device.stream.clone_htod(&outputs[index])?;
            index += 1;
            Ok(output)
        })?;
        assert_eq!(index, visits.len());
        assert_eq!(
            gpu.device.stream.clone_dtoh(&result)?,
            *outputs.last().context("missing coda output")?
        );
    }
    Ok(())
}

fn pass_fixture(width: usize, batch: usize, seed: usize) -> Vec<f32> {
    (0..batch)
        .flat_map(|token| {
            let offset = seed * 59 + token * 127;
            let scale = (1 + (seed + 3 * token) % 7) as f32 / 512.0;
            (0..width).map(move |channel| {
                let code = (channel * (47 + 2 * seed + 4 * token) + offset) % 509;
                (code as f32 - 254.0) * scale
            })
        })
        .collect()
}

fn controller_delta(
    controller: &ringloop::Controller,
    map: &[u8],
    input: &[f32],
    message: &[f32],
) -> Result<Vec<f32>> {
    let pair: Vec<_> = loop_norm(input).chain(loop_norm(message)).collect();
    let rank = controller.down.matvec(map, &pair)?;
    let forget = controller.forget.matvec(map, &rank)?;
    let gain = controller.gain.matvec(map, &rank)?;
    Ok(input
        .iter()
        .zip(message)
        .zip(forget.into_iter().zip(gain))
        .map(|((&x, &msg), (forget, gain))| -forget.tanh() * x + gain.tanh() * msg)
        .collect())
}

fn compare_checkpoint(variable: &str, weight_bytes: usize) -> Result<()> {
    let model = load_checkpoint(variable)?;
    let gpu = RingLoopCudaState::new(&model)?;
    assert_eq!(gpu.weight_bytes(), weight_bytes);
    let config = model.config();
    let cpu = &model.weights;
    let map = &cpu.map;

    let ids = [0, 1, config.vocab - 2, config.vocab - 1, 2];
    let mut embeddings = Vec::new();
    for id in ids {
        let expected = cpu.embedding.row(map, id)?;
        assert_eq!(gpu.embedding(&[id])?, expected, "embedding token {id}");
        embeddings.extend(expected);
    }
    assert_eq!(gpu.embedding(&ids)?, embeddings, "batched embedding");

    let input: Vec<_> = (0..BATCH)
        .flat_map(|row| {
            (0..config.width).map(move |column| {
                let code = (column * (53 + 2 * row) + 31 * row) % 257;
                (code as f32 - 128.0) / (128.0 * (row + 1) as f32)
            })
        })
        .collect();
    let output_norm = cpu.output_norm.row(map, 0)?;
    compare(
        "RMSNorm",
        &input,
        config.width,
        config.width,
        NORM_REL_L2,
        |row| {
            let mut row = row.to_vec();
            rms_norm(&mut row, &output_norm, config.epsilon);
            Ok(row)
        },
        |rows| gpu.rms_norm(rows),
    )?;

    let Ffn::Dense(dense) = &cpu.layers[0].ffn else {
        anyhow::bail!("expected a dense FFN at layer 0");
    };
    compare(
        "dense layer 0 FFN",
        &input,
        config.width,
        config.width,
        PROJECTION_REL_L2,
        |row| dense.swiglu(map, row, config.dense_width, 0),
        |rows| gpu.dense_or_shared_ffn(0, rows),
    )?;
    let shared_layer = config.dense_layers;
    let Ffn::Moe { shared, .. } = &cpu.layers[shared_layer].ffn else {
        anyhow::bail!("expected a shared expert at layer {shared_layer}");
    };
    compare(
        "shared expert",
        &input,
        config.width,
        config.width,
        PROJECTION_REL_L2,
        |row| shared.swiglu(map, row, config.shared_width, 0),
        |rows| gpu.dense_or_shared_ffn(shared_layer, rows),
    )?;
    compare(
        "raw head logits",
        &input,
        config.width,
        config.vocab,
        PROJECTION_REL_L2,
        |row| cpu.head.matvec(map, row),
        |rows| gpu.head(rows),
    )
}

fn compare_attention(variable: &str) -> Result<()> {
    let model = load_checkpoint(variable)?;
    let config = model.config();
    let visits = model.schedule().visits();
    let mut gpu = RingLoopCudaState::with_page_rows(&model, 45, 32)?;
    assert_eq!(
        (config.heads, config.kv_heads, config.head_width),
        (16, 4, 128)
    );
    assert_eq!((config.rope_width, config.rope_base), (64, 600_000.0));
    assert_eq!(gpu.attention.slots.len(), 30);
    let mut seen = [false; 30];
    for visit in visits {
        assert!(!seen[visit.slot]);
        seen[visit.slot] = true;
        assert_eq!(gpu.attention.slots[visit.slot].layer, visit.layer);
    }
    assert!(seen.into_iter().all(|slot| slot));
    let first = visits
        .iter()
        .find(|visit| visit.layer == config.loop_start && visit.pass == 0)
        .context("missing first loop visit")?;
    let second = visits
        .iter()
        .find(|visit| visit.layer == first.layer && visit.pass == 1)
        .context("missing second visit of the same physical layer")?;
    let primary = AttentionOracle::new(&model, first.layer, 45, 0)?;
    let other = AttentionOracle::new(&model, second.layer, 4, 71)?;
    other.check_chunk(&mut gpu, second.slot, 0..3, "other visit")?;

    let all = primary.check_chunk(&mut gpu, first.slot, 0..45, "one-shot prefill")?;
    assert_eq!(gpu.attention.slots[first.slot].pages.pages.len(), 2);
    gpu.attention.slots[first.slot].written = 0;
    for range in [0..1, 1..31, 31..35, 35..44, 44..45] {
        let actual = primary.check_chunk(&mut gpu, first.slot, range.clone(), "chunked")?;
        assert_rel_l2(
            "causal chunk invariance",
            range.start,
            "one-shot vs chunked",
            &actual,
            &all[range.start * config.width..range.end * config.width],
            ATTENTION_REL_L2,
        );
    }
    other.check_chunk(&mut gpu, second.slot, 3..4, "other visit decode")?;
    assert_eq!(gpu.attention.slots[first.slot].written, 45);
    assert_eq!(gpu.attention.slots[second.slot].written, 4);
    assert!(
        gpu.attention(first.slot, 45, &primary.input[..config.width])
            .is_err()
    );
    assert!(
        gpu.attention(second.slot, 5, &primary.input[..config.width])
            .is_err()
    );
    for (slot, cache) in gpu.attention.slots.iter().enumerate() {
        if slot != first.slot && slot != second.slot {
            assert_eq!(cache.written, 0);
            assert!(cache.pages.pages.is_empty());
        }
    }
    Ok(())
}

struct AttentionOracle {
    input: Vec<f32>,
    queries: Vec<f32>,
    cache: CpuSlot,
    output: Vec<f32>,
    width: usize,
    kv_width: usize,
}

impl AttentionOracle {
    fn new(model: &RingLoopModel, layer: usize, rows: usize, seed: usize) -> Result<Self> {
        let config = model.config();
        let map = &model.weights.map;
        let layer = &model.weights.layers[layer];
        let input_norm = layer.attention_norm.row(map, 0)?;
        let q_norm = layer.q_norm.row(map, 0)?;
        let frequencies: Vec<_> = (0..config.rope_width / 2)
            .map(|i| {
                config
                    .rope_base
                    .powf(-2.0 * i as f32 / config.rope_width as f32)
            })
            .collect();
        let mut oracle = Self {
            input: Vec::new(),
            queries: Vec::new(),
            cache: CpuSlot::default(),
            output: Vec::new(),
            width: config.width,
            kv_width: config.kv_heads * config.head_width,
        };
        for position in 0..rows {
            let row = position + seed;
            let mut input: Vec<_> = (0..config.width)
                .map(|column| {
                    let code = (column * (53 + 2 * row) + 31 * row) % 257;
                    (code as f32 - 128.0) / 128.0
                })
                .collect();
            rms_norm(&mut input, &input_norm, config.epsilon);
            let phases: Vec<_> = frequencies
                .iter()
                .map(|frequency| (position as f32 * frequency).sin_cos())
                .collect();
            let mut qkv = layer.qkv.matvec(map, &input)?;
            for head in qkv[..config.width].chunks_exact_mut(config.head_width) {
                rms_norm(head, &q_norm, config.epsilon);
                rotate(head, &phases);
            }
            oracle.queries.extend_from_slice(&qkv[..config.width]);
            oracle
                .output
                .extend(layer.attention(model, &input, &mut oracle.cache, &phases)?);
            oracle.input.extend(input);
        }
        Ok(oracle)
    }

    fn check_chunk(
        &self,
        gpu: &mut RingLoopCudaState,
        slot: usize,
        rows: Range<usize>,
        mode: &str,
    ) -> Result<Vec<f32>> {
        let start = rows.start;
        let hidden = rows.start * self.width..rows.end * self.width;
        let kv = rows.start * self.kv_width..rows.end * self.kv_width;
        let input = &self.input[hidden.clone()];
        let (device_input, batch) = gpu.upload_hidden(input)?;
        let layer = gpu.attention.slots[slot].layer;
        let qkv = gpu.attention.project(
            &gpu.device,
            &gpu.layers[layer],
            &device_input,
            (start as u32, batch),
        )?;
        for (name, vector, expected) in [
            (
                "queries after RMSNorm and RoPE",
                &qkv.queries,
                &self.queries[hidden.clone()],
            ),
            (
                "keys after RMSNorm and RoPE",
                &qkv.keys,
                &self.cache.keys[kv.clone()],
            ),
            ("raw values", &qkv.values, &self.cache.values[kv]),
        ] {
            let actual = gpu.device.stream.clone_dtoh(vector)?;
            assert_eq!(actual.len(), expected.len(), "{name} {mode} shape");
            let width = expected.len() / rows.len();
            for (index, (actual, expected)) in actual
                .chunks_exact(width)
                .zip(expected.chunks_exact(width))
                .enumerate()
            {
                assert_rel_l2(name, start + index, mode, actual, expected, QKV_REL_L2);
            }
        }
        let output = gpu.attention(slot, start, input)?;
        assert_eq!(output.len(), hidden.len());
        for (index, (actual, expected)) in output
            .chunks_exact(self.width)
            .zip(self.output[hidden].chunks_exact(self.width))
            .enumerate()
        {
            assert_rel_l2(
                "attention output",
                start + index,
                mode,
                actual,
                expected,
                ATTENTION_REL_L2,
            );
        }

        let cache = &gpu.attention.slots[slot].pages;
        let page_rows = cache.page_rows as usize;
        for page in 0..rows.end.div_ceil(page_rows) {
            let first = page * page_rows;
            let len = (rows.end - first).min(page_rows) * self.kv_width;
            let offset = first * self.kv_width;
            let buffers = &cache.pages[page];
            for (name, buffer, expected) in [
                (
                    "appended keys",
                    &buffers.keys,
                    &self.cache.keys[offset..offset + len],
                ),
                (
                    "appended values",
                    &buffers.values,
                    &self.cache.values[offset..offset + len],
                ),
            ] {
                let KvBuffer::F32(buffer) = buffer else {
                    anyhow::bail!("expected FP32 cache");
                };
                let actual = gpu.device.stream.clone_dtoh(&buffer.slice(..len))?;
                for (index, (actual, expected)) in actual
                    .chunks_exact(self.kv_width)
                    .zip(expected.chunks_exact(self.kv_width))
                    .enumerate()
                {
                    assert_rel_l2(name, first + index, mode, actual, expected, QKV_REL_L2);
                }
            }
        }
        Ok(output)
    }
}

fn compare(
    name: &str,
    input: &[f32],
    input_width: usize,
    output_width: usize,
    tolerance: f64,
    cpu: impl Fn(&[f32]) -> Result<Vec<f32>>,
    gpu: impl Fn(&[f32]) -> Result<Vec<f32>>,
) -> Result<()> {
    let batch = gpu(input)?;
    assert_eq!(batch.len(), BATCH * output_width, "{name} batch shape");
    for (row, (input, batched)) in input
        .chunks_exact(input_width)
        .zip(batch.chunks_exact(output_width))
        .enumerate()
    {
        let expected = cpu(input)?;
        assert_eq!(expected.len(), output_width);
        assert_rel_l2(name, row, "single", &gpu(input)?, &expected, tolerance);
        assert_rel_l2(name, row, "batched", batched, &expected, tolerance);
    }
    Ok(())
}

fn assert_rel_l2(
    name: &str,
    row: usize,
    mode: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: f64,
) {
    assert_eq!(actual.len(), expected.len(), "{name} {mode} row {row}");
    let (error, scale) =
        actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0), |(error, scale), (&actual, &expected)| {
                let expected = f64::from(expected);
                let delta = f64::from(actual) - expected;
                (error + delta * delta, scale + expected * expected)
            });
    let relative = (error / scale).sqrt();
    assert!(
        relative <= tolerance,
        "{name} {mode} row {row}: relative L2 {relative:.3e} exceeds {tolerance:.3e}"
    );
}
