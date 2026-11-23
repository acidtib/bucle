#![cfg(feature = "cuda")]

use anyhow::{Context, Result, bail};
use bucle_engine::{
    Model,
    cuda::{CudaState, StagePlan},
};

/// BUCLE_TEST_STAGES: unset or 1 runs on one device, 2 splits prelude/coda and core across two devices.
fn cuda_state(model: &Model, capacity: usize, expert_cache_mib: usize) -> Result<CudaState<'_>> {
    let two_stages = match std::env::var("BUCLE_TEST_STAGES") {
        Ok(value) if value == "1" => false,
        Ok(value) if value == "2" => true,
        Ok(value) => bail!("BUCLE_TEST_STAGES must be unset, 1 or 2, got {value:?}"),
        Err(std::env::VarError::NotPresent) => false,
        Err(error) => return Err(error.into()),
    };
    if two_stages {
        CudaState::with_stages(
            model,
            capacity,
            false,
            &[
                StagePlan {
                    ordinal: 0,
                    expert_cache_mib,
                },
                StagePlan {
                    ordinal: 1,
                    expert_cache_mib,
                },
            ],
        )
    } else if expert_cache_mib == 0 {
        CudaState::new(model, capacity, false)
    } else {
        CudaState::with_expert_cache(model, capacity, false, (expert_cache_mib, 0))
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
    state.record_routes();
    state.verify(&[198, 47])?;
    state.reset()?;
    assert!(state.take_routes().is_empty());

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
    state.prefill(&[13225; 129])?;
    state.reset()?;
    assert!(state.decode(13225)?.iter().all(|logit| logit.is_finite()));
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
    let capacity = window + 200;
    let mut state = cuda_state(&model, capacity, 0)?;
    let has_drafter = if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFT") {
        state.attach_drafter(path.as_ref())?;
        true
    } else {
        false
    };
    let tokens = |count: usize, seed: usize| -> Vec<usize> {
        (0..count)
            .map(|index| 100 + (index * 7919 + seed) % 50_000)
            .collect()
    };
    let prompt = tokens(window + 76, 1);
    let abandoned = tokens(80, 2);
    let resumed = tokens(8, 3);
    // Only the last row matters; whole-prompt logit rows would take gigabytes.
    let prefill = |state: &mut CudaState<'_>, ids: &[usize]| -> Result<Vec<Vec<f32>>> {
        let mut rows = Vec::new();
        for chunk in ids.chunks(64) {
            rows = state.prefill(chunk)?;
        }
        Ok(rows)
    };

    prefill(&mut state, &prompt)?;
    let fresh = state.prefill(&resumed)?;
    let fresh_drafts = has_drafter.then(|| state.draft(198, 3)).transpose()?;

    state.reset()?;
    assert!(state.checkpoint_position().is_none());
    prefill(&mut state, &prompt)?;
    state.checkpoint()?;
    for _ in 0..2 {
        prefill(&mut state, &abandoned)?;
        state.verify(&[198, 47])?;
        state.commit(1)?;
        state.rewind()?;
        assert_eq!(state.checkpoint_position(), Some(prompt.len()));
        let rewound = state.prefill(&resumed)?;
        for (index, (expected, actual)) in fresh.iter().zip(&rewound).enumerate() {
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

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn prefill_last_matches_the_last_prefill_row() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let mut state = cuda_state(&model, 256, 0)?;
    let has_drafter = if let Some(path) = std::env::var_os("BUCLE_TEST_DRAFT") {
        state.attach_drafter(path.as_ref())?;
        true
    } else {
        false
    };
    // Three chunks, so the earlier ones skip the output projection.
    let prompt: Vec<usize> = (0..150)
        .map(|index| 100 + (index * 7919) % 50_000)
        .collect();
    let all = state.prefill(&prompt)?;
    let expected = all.last().context("prefill rows")?.clone();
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
