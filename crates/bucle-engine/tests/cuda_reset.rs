#![cfg(feature = "cuda")]

use anyhow::{Context, Result};
use bucle_engine::{
    Model,
    cuda::{CudaState, LARGE_CHUNK_GROWTH},
};

const PREFILL_CHUNK: usize = 256;

fn cuda_state(model: &Model, capacity: usize, expert_cache_mib: usize) -> Result<CudaState<'_>> {
    if expert_cache_mib == 0 {
        CudaState::new(model, capacity, false)
    } else {
        CudaState::with_expert_cache(model, capacity, false, &[expert_cache_mib])
    }
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn reset_restores_byte_identical_logits() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    // Keep expert placement fixed. Moving a route from CPU to GPU changes its
    // reduction order, independently of the sequence reset.
    let mut state = cuda_state(&model, 32, 0)?;
    let has_drafter = if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFT") {
        state.attach_drafter(path.as_ref())?;
        true
    } else {
        false
    };
    let prompt = [13225, 11, 2375, 0, 198, 47, 787, 4328];
    let decode = |state: &mut CudaState<'_>| -> Result<_> {
        prompt
            .iter()
            .map(|&id| state.decode(id))
            .collect::<Result<Vec<_>>>()
    };
    let reference = decode(&mut state)?;
    let drafts = has_drafter.then(|| state.draft(198, 3)).transpose()?;
    state.checkpoint()?;
    assert_eq!(state.checkpoint_position(), Some(prompt.len()));
    state.record_routes();
    state.verify(&[198, 47])?;
    state.reset()?;
    assert!(state.take_routes().is_empty());
    assert_eq!(state.checkpoint_position(), None);
    assert!(state.rewind().is_err());

    let repeated = decode(&mut state)?;
    for (index, (expected, actual)) in reference.iter().zip(&repeated).enumerate() {
        assert_eq!(expected.len(), actual.len());
        assert!(
            expected
                .iter()
                .zip(actual)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "logits differ after reset at prompt position {index}"
        );
    }
    if let Some(drafts) = drafts {
        assert_eq!(drafts, state.draft(198, 3)?);
    }
    state.verify(&[198])?;
    state.commit(1)?;
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn reset_with_a_warm_expert_cache() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let mut state = cuda_state(&model, 132, 512)?;
    assert!(state.expert_pool().iter().any(|device| device.slots > 0));
    let prompt = [13225, 11, 2375];
    let fresh = prompt
        .iter()
        .map(|&id| state.decode(id))
        .collect::<Result<Vec<_>>>()?;
    state.prefill_last(&[13225; 128])?;
    state.decode(13225)?;
    state.reset()?;
    for (position, (&id, expected)) in prompt.iter().zip(&fresh).enumerate() {
        let actual = state.decode(id)?;
        assert_eq!(actual.len(), expected.len());
        let (diff, norm) =
            expected
                .iter()
                .zip(&actual)
                .fold((0.0, 0.0), |(diff, norm), (&expected, &actual)| {
                    let (expected, actual) = (f64::from(expected), f64::from(actual));
                    (diff + (expected - actual).powi(2), norm + expected.powi(2))
                });
        let error = (diff / norm).sqrt();
        assert!(
            error < 1e-4,
            "warm-cache reset differs at position {position}: relative L2 {error:.3e}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn rewind_restores_byte_identical_logits() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    // Past the sliding ring (window + 63 rows, window 1,024 in the spec), so the tokens
    // after the checkpoint overwrite ring rows that the rewound sequence still attends to.
    let window = 1024;
    let ring = window + PREFILL_CHUNK + LARGE_CHUNK_GROWTH - 1;
    let prompt = tokens(window + 76, 1);
    let abandoned = tokens(ring - window + 32, 2);
    let resumed = tokens(8, 3);
    let capacity = prompt.len() + abandoned.len() + 2;
    let mut state = cuda_state(&model, capacity, 0)?;
    let has_drafter = if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFT") {
        state.attach_drafter(path.as_ref())?;
        true
    } else {
        false
    };
    // Only the last row matters; whole-prompt logit rows would take gigabytes.
    state.prefill_last(&prompt)?;
    let fresh = state.prefill(&resumed)?;
    let fresh_drafts = has_drafter.then(|| state.draft(198, 3)).transpose()?;

    state.reset()?;
    state.prefill_last(&prompt)?;
    state.checkpoint()?;
    assert_eq!(state.checkpoint_position(), Some(prompt.len()));
    for _ in 0..2 {
        state.prefill_last(&abandoned)?;
        state.verify(&[198, 47])?;
        state.commit(1)?;
        state.rewind()?;
        assert_eq!(state.checkpoint_position(), Some(prompt.len()));
        let rewound = state.prefill(&resumed)?;
        assert_eq!(rewound.len(), fresh.len());
        for (index, (expected, actual)) in fresh.iter().zip(&rewound).enumerate() {
            assert_eq!(actual.len(), expected.len());
            assert!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(left, right)| left.to_bits() == right.to_bits()),
                "logits differ after rewind at resumed position {index}"
            );
        }
        if let Some(drafts) = &fresh_drafts {
            assert_eq!(drafts, &state.draft(198, 3)?);
        }
        state.rewind()?;
    }
    Ok(())
}

fn tokens(count: usize, seed: usize) -> Vec<usize> {
    (0..count)
        .map(|index| 100 + (index * 7919 + seed) % 50_000)
        .collect()
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn prefill_last_matches_the_last_prefill_row() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let prompt = tokens(2 * PREFILL_CHUNK + 8, 0);
    let mut state = cuda_state(&model, prompt.len() + 16, 0)?;
    let has_drafter = if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFT") {
        state.attach_drafter(path.as_ref())?;
        true
    } else {
        false
    };
    // Three chunks, so the earlier ones skip the output projection.
    let mut rows = state.prefill(&prompt)?;
    assert_eq!(rows.len(), prompt.len());
    let expected = rows.pop().context("prefill rows")?;
    drop(rows);
    let drafts = has_drafter.then(|| state.draft(198, 3)).transpose()?;
    state.reset()?;
    let last = state.prefill_last(&prompt)?;
    assert!(
        expected
            .iter()
            .zip(&last)
            .all(|(left, right)| left.to_bits() == right.to_bits())
            && expected.len() == last.len(),
        "last-row prefill differs from the full prefill"
    );
    // The drafter taps every row of the normed output, including skipped chunks.
    if let Some(drafts) = drafts {
        assert_eq!(drafts, state.draft(198, 3)?);
    }
    Ok(())
}
