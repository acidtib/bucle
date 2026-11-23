#![cfg(feature = "cuda")]

use anyhow::{Context, Result};
use bucle_engine::{Model, cuda::CudaState};

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn reset_restores_byte_identical_logits() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    // Keep expert placement fixed. Moving a route from CPU to GPU changes its
    // reduction order, independently of the sequence reset.
    let mut state = CudaState::new(&model, 32, false)?;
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
    let mut state = CudaState::with_expert_cache(&model, 132, false, (512, 0))?;
    state.prefill(&[13225; 129])?;
    state.reset()?;
    assert!(state.decode(13225)?.iter().all(|logit| logit.is_finite()));
    Ok(())
}
