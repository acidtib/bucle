use std::path::PathBuf;

use super::*;
use crate::ringloop::{Ffn, RingLoopModel, forward::rms_norm};

const NORM_REL_L2: f64 = 3e-6;
const PROJECTION_REL_L2: f64 = 1e-5;
const BATCH: usize = 5;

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

fn compare_checkpoint(variable: &str, weight_bytes: usize) -> Result<()> {
    let path = std::env::var_os(variable)
        .map(PathBuf::from)
        .with_context(|| format!("{variable} must point to the RingLoop GGUF"))?;
    ensure!(path.is_absolute(), "{variable} must be an absolute path");
    let model = RingLoopModel::load(path)?;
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
