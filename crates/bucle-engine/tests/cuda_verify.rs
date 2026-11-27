#![cfg(feature = "cuda")]

use anyhow::{Context, Result, ensure};
use bucle_engine::{Model, cuda::CudaState};

fn relative_l2(expected: &[f32], actual: &[f32]) -> f64 {
    let (diff, norm) = expected
        .iter()
        .zip(actual)
        .fold((0.0, 0.0), |(diff, norm), (&e, &a)| {
            let (e, a) = (f64::from(e), f64::from(a));
            (diff + (e - a).powi(2), norm + e * e)
        });
    (diff / norm).sqrt()
}

fn argmax(row: &[f32]) -> Option<usize> {
    row.iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
}

/// With a warm expert cache on every visible GPU, a verification chunk's rows must match
/// decoding the same tokens one at a time. The two can place an expert on a different
/// device and use the batched dense kernels, which only changes rounding, hence the
/// tolerance (measured about 1e-7).
#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn verify_rows_match_sequential_decode_with_the_cache_on() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let devices = cudarc::driver::CudaContext::device_count()? as usize;
    let mut state = CudaState::with_expert_cache(&model, 512, false, &vec![2048; devices])?;
    let prompt = [
        13225, 11, 2375, 0, 198, 47, 787, 4328, 13225, 11, 2375, 0, 198, 47, 787, 4328, 220, 3923,
        40, 1092, 2375, 11, 198, 198,
    ];
    state.prefill(&prompt)?;
    // Warm the decode path and its slot table before the comparison.
    for &id in &[198, 47, 787] {
        state.decode(id)?;
    }
    state.checkpoint()?;
    for tokens in [
        &[4328, 13225][..],
        &[220, 3923, 40, 1092],
        &[11, 198, 47, 787, 2375, 0, 198, 40],
    ] {
        let verified = state.verify(tokens)?;
        state.commit(tokens.len())?;
        state.rewind()?;
        let decoded = tokens
            .iter()
            .map(|&id| state.decode(id))
            .collect::<Result<Vec<_>>>()?;
        state.rewind()?;
        ensure!(verified.len() == tokens.len(), "one verify row per token");
        for (index, (expected, actual)) in decoded.iter().zip(&verified).enumerate() {
            let error = relative_l2(expected, actual);
            eprintln!(
                "{} tokens, row {index}: relative L2 {error:.3e}",
                tokens.len()
            );
            ensure!(
                error < 1e-4,
                "verify row {index} of {} differs",
                tokens.len()
            );
            ensure!(
                argmax(expected) == argmax(actual),
                "verify row {index} argmax differs"
            );
        }
    }
    Ok(())
}
