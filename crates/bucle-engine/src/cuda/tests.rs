use super::weights::{
    repack_expert, repack_expert_part, repack_q8, repacked_len, tests::ggml_q5_values,
};
use super::*;
use crate::prefill_reference::{E2M1_INT8, quantize_block};
use crate::tensor::{Kind, Tensor};
use cudarc::driver::{CudaContext, DriverError, sys::CUresult};
use half::{bf16, f16};

#[test]
fn unsupported_ptx_and_missing_binary_errors_name_the_minimum_driver() {
    for code in [
        CUresult::CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU,
    ] {
        let error = kernel_load_error(DriverError(code))
            .context("could not load the CUDA kernels for this GPU");
        assert!(is_driver_too_old(&error));
        let message = format!("{error:#}");
        assert!(message.contains("driver is too old for this GPU"));
        assert!(message.contains(MIN_DRIVER));
        assert!(message.contains(" or newer"));
    }
}

#[test]
fn other_kernel_load_errors_are_not_driver_errors() {
    let error = kernel_load_error(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE))
        .context("could not load the CUDA kernels for this GPU");
    assert!(!is_driver_too_old(&error));
    let cause = error
        .root_cause()
        .downcast_ref::<DriverError>()
        .expect("original driver error");
    assert_eq!(cause.0, CUresult::CUDA_ERROR_INVALID_VALUE);
    if unsafe { cudarc::driver::sys::is_culib_present() } {
        let message = format!("{error:#}");
        assert!(!message.contains("driver is too old for this GPU"));
        assert!(!message.contains(MIN_DRIVER));
    }
}

#[test]
fn prefill_loan_chunk_matches_the_measured_cache_table() {
    let per_token = 1 << 20;
    let slot_bytes = 4 << 20;
    let staging = 1024 << 20;
    let cases = [
        (512usize, 67usize, None),
        (768, 123, Some(512)),
        (1024, 178, Some(512)),
        (1536, 290, Some(512)),
        (2048, 402, Some(1024)),
        (3072, 624, Some(2048)),
    ];
    for (cache_mib, slots, expected) in cases {
        let lendable = slots * slot_bytes;
        let chosen = prefill_loan_chunk(8451, per_token, lendable, |_, bytes| {
            let slots = bytes
                .saturating_add(staging)
                .div_ceil(slot_bytes)
                .min(slots);
            Ok((slots, slots))
        })
        .unwrap();
        assert_eq!(chosen, expected, "cache {cache_mib} MiB");
    }
}

#[test]
fn prefill_loan_chunk_needs_more_slots_for_a_larger_chunk() {
    let slots = [300usize; 3];
    let mut next = slots.iter();
    let chosen = prefill_loan_chunk(8451, 1 << 20, usize::MAX, |_, _| {
        let slots = next.next().copied().unwrap_or(usize::MAX);
        Ok((slots, slots))
    })
    .unwrap();
    assert_eq!(chosen, Some(512));
}

#[test]
fn prefill_loan_chunk_enforces_the_slot_ratio() {
    let lendable = 1 << 30;
    assert_eq!(
        prefill_loan_chunk(8451, 1, lendable, |_, _| Ok((112, 112))).unwrap(),
        None
    );
    assert_eq!(
        prefill_loan_chunk(8451, 1, lendable, |_, _| Ok((113, 113))).unwrap(),
        Some(512)
    );
}

#[test]
fn prefill_loan_chunk_counts_unallocated_budget_toward_the_slot_ratio() {
    let mut growth = [268usize, 331, 446].into_iter();
    let chosen = prefill_loan_chunk(8451, 1, usize::MAX, |_, _| {
        let slots = growth.next().unwrap_or(usize::MAX);
        Ok((slots, slots))
    })
    .unwrap();
    assert_eq!(chosen, Some(1024));
    let mut growth = [268usize, 331, 446].into_iter();
    let chosen = prefill_loan_chunk(8451, 1, usize::MAX, |_, _| {
        let slots = growth.next().unwrap_or(usize::MAX);
        Ok((slots, slots + 2000))
    })
    .unwrap();
    assert_eq!(chosen, Some(2048));
}

#[test]
fn prefill_loan_chunk_uses_the_largest_fitting_chunk_with_enough_slots() {
    let per_token = 1 << 20;
    let slot_bytes = 4 << 20;
    let staging = 1024 << 20;
    let lendable = 2048 << 20;
    let chosen = prefill_loan_chunk(8451, per_token, lendable, |_, bytes| {
        let slots = bytes.saturating_add(staging).div_ceil(slot_bytes).min(402);
        Ok((slots, slots))
    })
    .unwrap();
    assert_eq!(chosen, Some(1024));
    assert_eq!(
        prefill_loan_chunk(8451, per_token, slot_bytes, |_, _| Ok((402, 402))).unwrap(),
        None
    );
    assert_eq!(
        prefill_loan_chunk(PREFILL_CHUNK, per_token, lendable, |_, _| Ok((402, 402))).unwrap(),
        None
    );
}

#[test]
#[ignore = "benchmark; requires BUCLE_TEST_MODEL"]
fn cpu_decode_miss_throughput() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let width = model.config.width;
    let input = vec![0.01f32; width];
    for misses in [1, 2, 4, 8] {
        let mut work = ExpertWork::default();
        let (mut visits, mut bytes) = (0usize, 0usize);
        let start = Instant::now();
        for round in 0..4 {
            for layer in &model.layers {
                let top = layer.experts_used;
                let experts = layer.router.rows();
                let expert_bytes =
                    (layer.gate_up.range().len() + layer.down.range().len()) / experts;
                for visit in 0..experts / misses {
                    let chosen = (0..top)
                        .map(|rank| ((visit * misses + rank + round) % experts) as u32)
                        .collect::<Vec<_>>();
                    work.group(&chosen, top);
                    for group in &mut work.groups {
                        let rank = chosen
                            .iter()
                            .position(|&id| id as usize == group.expert)
                            .context("chosen expert")?;
                        group.cache_slot = (rank >= misses).then_some(0);
                    }
                    compute_experts(&model, layer, &mut work, None, Vec::new(), &input, None)?;
                    visits += 1;
                    bytes += misses * expert_bytes;
                }
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "{misses} CPU experts per visit: {:.3} ms per visit, {:.1} GB/s of weights",
            1000.0 * seconds / visits as f64,
            bytes as f64 / seconds / 1e9
        );
    }
    Ok(())
}

pub(super) fn device() -> Result<Option<Device>> {
    let count = if unsafe { cudarc::driver::sys::is_culib_present() } {
        match CudaContext::device_count() {
            Err(cudarc::driver::DriverError(
                cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE,
            )) => 0,
            count => count?,
        }
    } else {
        0
    };
    if count == 0 {
        eprintln!("skipping GPU kernel test: CUDA device unavailable");
        return Ok(None);
    }
    Device::new(0).map(Some)
}

#[test]
fn trace_requires_output_hidden_for_drafter_taps() {
    assert!(!needs_output_hidden(true, false));
    assert!(needs_output_hidden(true, true));
    assert!(needs_output_hidden(false, false));
    assert!(needs_output_hidden(false, true));
}

#[test]
fn token_validation_rejects_ids_outside_unpadded_vocabulary() -> Result<()> {
    validate_token_ids(&[0, 4], 5)?;
    for id in [5, usize::MAX] {
        let error = validate_token_ids(&[id], 5).unwrap_err();
        assert_eq!(error.to_string(), "token ID outside unpadded vocabulary");
    }
    assert!(validate_token_ids(&[0, 5], 5).is_err());
    Ok(())
}

#[test]
fn failed_forward_poisons_sequence_until_recovery() -> Result<()> {
    let mut sequence = SequenceHealth::default();
    sequence.ensure_usable()?;
    assert_eq!(sequence.finish(Ok(2))?, 2);
    sequence.ensure_usable()?;

    let error = sequence
        .finish::<()>(Err(anyhow::anyhow!("visit failed")))
        .unwrap_err();
    assert_eq!(error.to_string(), "visit failed");
    assert!(sequence.ensure_usable().is_err());
    sequence.finish(Ok(()))?;
    assert!(sequence.ensure_usable().is_err());

    sequence = SequenceHealth::default();
    sequence.ensure_usable()
}

#[test]
#[ignore = "requires BUCLE_TEST_MODEL and a CUDA device"]
fn failed_prefill_blocks_forward_until_reset_or_rewind() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let mut state = CudaState::new(&model, 16, false)?;
    let prefix = [13225, 11];
    let suffix = [2375, 198];
    let fail_slot = model.schedule.visits()[1].slot;
    let poison_error = "CUDA sequence unusable after a forward error; reset or rewind it";
    let bits = |row: Vec<f32>| row.into_iter().map(f32::to_bits).collect::<Vec<_>>();

    assert!(state.prefill_last(&[model.config.vocab]).is_err());
    state.prefill_last(&prefix)?;
    state.checkpoint()?;
    let expected = bits(state.prefill_last(&suffix)?);

    for rewind in [true, false] {
        state.rewind()?;
        let slots = state.stage.slots.split_off(fail_slot);
        let error = state.prefill_last(&suffix).unwrap_err();
        state.stage.slots.extend(slots);
        assert_eq!(error.to_string(), "invalid cache slot");
        assert_eq!(state.position, prefix.len());
        assert_eq!(
            state.prefill_last(&suffix).unwrap_err().to_string(),
            poison_error
        );
        assert_eq!(
            state.decode(suffix[0]).unwrap_err().to_string(),
            poison_error
        );
        assert_eq!(state.verify(&suffix).unwrap_err().to_string(), poison_error);
        assert_eq!(state.checkpoint().unwrap_err().to_string(), poison_error);

        if rewind {
            state.rewind()?;
        } else {
            state.reset()?;
            state.prefill_last(&prefix)?;
        }
        assert_eq!(bits(state.prefill_last(&suffix)?), expected);
    }
    Ok(())
}

fn drafter_test_models() -> Result<(Model, std::path::PathBuf)> {
    let target =
        std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let draft = std::env::var_os("BUCLE_TEST_DRAFT").context("set BUCLE_TEST_DRAFT to the GGUF")?;
    Ok((Model::load(target)?, draft.into()))
}

#[test]
#[ignore = "requires BUCLE_TEST_MODEL, BUCLE_TEST_DRAFT and a CUDA device"]
fn draft_rejects_out_of_range_anchors_even_when_exhausted() -> Result<()> {
    let (model, draft) = drafter_test_models()?;
    let mut state = CudaState::new(&model, 16, false)?;
    state.attach_drafter(&draft)?;
    state
        .drafter
        .as_mut()
        .context("missing drafter")?
        .cap_context(1);
    state.prefill_last(&[13225, 11])?;
    assert!(state.draft(model.config.vocab - 1, 1)?.is_empty());
    for anchor in [model.config.vocab, usize::MAX] {
        let error = state.draft(anchor, 1).unwrap_err();
        assert_eq!(error.to_string(), "token ID outside unpadded vocabulary");
    }
    Ok(())
}

#[test]
#[ignore = "requires BUCLE_TEST_MODEL, BUCLE_TEST_DRAFT and a CUDA device"]
fn trace_and_prefill_feed_the_same_drafter_context() -> Result<()> {
    let (model, draft) = drafter_test_models()?;
    let mut state = CudaState::new(&model, 16, false)?;
    state.attach_drafter(&draft)?;
    let prompt = [13225, 11, 2375];
    state.prefill_last(&prompt)?;
    let expected = state.drafter.as_ref().context("missing drafter")?.saved();
    let drafts = state.draft(0, 2)?;
    assert_eq!(expected.0, prompt.len());
    assert!(!drafts.is_empty());

    state.reset()?;
    let trace = state.trace(&prompt)?;
    assert_eq!(trace.len(), prompt.len());
    let actual = state.drafter.as_ref().context("missing drafter")?.saved();
    assert!(actual == expected, "trace fed different drafter features");
    assert_eq!(state.draft(0, 2)?, drafts);
    Ok(())
}

#[test]
#[ignore = "requires BUCLE_TEST_MODEL, BUCLE_TEST_DRAFT and a CUDA device"]
fn rewind_to_checkpoint_before_drafter_attachment_restores_empty_context() -> Result<()> {
    let (model, draft) = drafter_test_models()?;
    let mut state = CudaState::new(&model, 16, false)?;
    state.checkpoint()?;
    state.attach_drafter(&draft)?;
    let empty = state.drafter.as_ref().context("missing drafter")?.saved();
    let prompt = [13225, 11, 2375];
    let expected = state.prefill_last(&prompt)?;

    state.rewind()?;
    let restored = state.drafter.as_ref().context("missing drafter")?.saved();
    assert!(
        restored == empty,
        "rewind did not clear the drafter context"
    );
    let actual = state.prefill_last(&prompt)?;
    assert!(
        actual
            .iter()
            .map(|v| v.to_bits())
            .eq(expected.iter().map(|v| v.to_bits())),
        "replaying the prompt after rewind changed logits"
    );
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn cached_decode_is_bit_deterministic() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let decode = || -> Result<Vec<u32>> {
        let mut state = CudaState::with_expert_cache(&model, 16, false, &[512])?;
        state.prefill_last(&[13225, 11, 2375])?;
        let prefill_hits = state
            .stage
            .expert_cache
            .as_ref()
            .context("missing test cache")?
            .stats
            .hits;
        let mut bits = Vec::new();
        for token in [0, 198, 47] {
            bits.extend(state.decode(token)?.into_iter().map(f32::to_bits));
        }
        assert!(
            state
                .stage
                .expert_cache
                .as_ref()
                .context("missing test cache")?
                .stats
                .hits
                > prefill_hits
        );
        Ok(bits)
    };
    assert!(
        decode()? == decode()?,
        "cache-on decode logits differ between runs"
    );
    Ok(())
}

fn peer_page_logits(model: &Model, ordinals: Vec<usize>, budgets: &[usize]) -> Result<Vec<u32>> {
    placed_page_logits(
        model,
        ordinals.into_iter().map(KvLocation::Gpu).collect(),
        budgets,
    )
}

fn placed_page_logits(
    model: &Model,
    locations: Vec<KvLocation>,
    budgets: &[usize],
) -> Result<Vec<u32>> {
    Ok(placed_page_run(model, locations, budgets, None)?.0)
}

type PageRoutes = (Vec<usize>, Vec<usize>);

fn placed_page_run(
    model: &Model,
    locations: Vec<KvLocation>,
    budgets: &[usize],
    pinned: Option<&PageRoutes>,
) -> Result<(Vec<u32>, PageRoutes)> {
    let page_rows = 2 * ATTEND_SPLIT as usize;
    let mut plan = KvPlan::with_locations(3 * page_rows + 5, locations);
    plan.page_rows = page_rows;
    let loans = if budgets.iter().any(|&budget| budget != 0) {
        plan.bytes_from_page(
            1,
            budgets.len(),
            model.context_bytes_per_token(KvFormat::F16)?,
        )?
    } else {
        vec![0; budgets.len()]
    };
    let mut state = CudaState::with_page_plan(
        model,
        plan,
        1,
        false,
        (budgets, &loans),
        KvFormat::F16,
        (AttentionFormat::Q8, PrefillActivations::F32),
    )?;
    let force = |state: &mut CudaState, routes: &[usize]| -> Result<()> {
        let ids = routes
            .iter()
            .map(|&id| i32::try_from(id))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        state.force_routes(&ids)
    };
    let checkpoint = page_rows - 1;
    match pinned {
        Some((first, _)) => force(&mut state, first)?,
        None => state.record_routes(),
    }
    let mut bits = Vec::new();
    let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
    record(state.prefill_last(&vec![13225; checkpoint])?);
    assert_eq!(state.context.pages, 1);
    state.checkpoint()?;
    for row in state.prefill(&vec![2375; 2 * page_rows])? {
        record(row);
    }
    assert_eq!(state.context.pages, 3);
    for token in [0, 198, 47] {
        record(state.decode(token)?);
    }
    assert_eq!(state.context.pages, 4);
    let first = state.take_routes();
    state.rewind()?;
    match pinned {
        Some((first, replay)) => {
            let per_token = first.len() / (checkpoint + 2 * page_rows + 3);
            let mut routes = first[..checkpoint * per_token].to_vec();
            routes.extend_from_slice(replay);
            force(&mut state, &routes)?;
        }
        None => state.record_routes(),
    }
    record(state.prefill_last(&[2375, 198])?);
    record(state.decode(47)?);
    let replay = state.take_routes();
    Ok((bits, (first, replay)))
}

fn peer_page_test_model() -> Result<Option<Model>> {
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Ok(None);
    }
    let count = match CudaContext::device_count() {
        Err(cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE)) => 0,
        count => count?,
    };
    if count < 2 {
        return Ok(None);
    }
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    Ok(Some(Model::load(path)?))
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
fn peer_page_placement_preserves_logits() -> Result<()> {
    let Some(model) = peer_page_test_model()? else {
        return Ok(());
    };
    let baseline = peer_page_logits(&model, vec![0, 0, 0, 0], &[0, 0])?;
    for plan in [vec![0, 1, 0, 1], vec![0, 1, 1, 1]] {
        assert!(
            baseline == peer_page_logits(&model, plan.clone(), &[0, 0])?,
            "K/V placement {plan:?} changed logit bits"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
fn peer_page_placement_repeats_with_cached_experts() -> Result<()> {
    let Some(model) = peer_page_test_model()? else {
        return Ok(());
    };
    for plan in [vec![0, 0, 0, 0], vec![0, 1, 0, 1], vec![0, 1, 1, 1]] {
        let run = || peer_page_logits(&model, plan.clone(), &[512 << 20, 512 << 20]);
        assert!(run()? == run()?, "cached logit bits differ for {plan:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires BUCLE_TEST_MODEL and one CUDA device"]
fn host_page_placement_matches_gpu_logits_and_repeats() -> Result<()> {
    use KvLocation::{Gpu, Host};
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let (baseline, routes) = placed_page_run(&model, vec![Gpu(0); 4], &[0], None)?;
    let run = || {
        placed_page_run(
            &model,
            vec![Gpu(0), Host, Gpu(0), Host],
            &[0],
            Some(&routes),
        )
        .map(|(bits, _)| bits)
    };
    let actual = run()?;
    assert!(
        actual == run()?,
        "host placement changed logit bits between runs"
    );
    assert_eq!(baseline.len(), actual.len());
    let vocab = model.config.vocab;
    assert_eq!(baseline.len() % vocab, 0);
    for (row, (baseline, actual)) in baseline.chunks(vocab).zip(actual.chunks(vocab)).enumerate() {
        let floats = |bits: &[u32]| bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
        let baseline = floats(baseline);
        let actual = floats(actual);
        let argmax = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        assert_eq!(argmax(&baseline), argmax(&actual), "row {row}");
        let norm = baseline.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
        let error = baseline
            .iter()
            .zip(&actual)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>();
        let relative = (error / norm.max(1e-24)).sqrt();
        assert!(relative < 1e-4, "row {row}: relative L2 {relative}");
    }
    Ok(())
}

#[test]
fn loop_contrast_matches_the_formula_bit_for_bit() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let strong: Vec<f32> = (0..1000)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.173)
        .collect();
    let weak: Vec<f32> = (0..1000)
        .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.119)
        .collect();
    let weight = 0.3f32;
    let (a, b) = (
        device.stream.clone_htod(&strong)?,
        device.stream.clone_htod(&weak)?,
    );
    let mut out = device.buffer::<f32>(strong.len())?;
    let len = strong.len();
    launch!(
        device,
        loop_contrast,
        grid((len as u32).div_ceil(THREADS), 1, 0),
        &a,
        &b,
        &mut out,
        &weight,
        &len
    );
    let gpu = device.stream.clone_dtoh(&out)?;
    for ((g, s), w) in gpu.iter().zip(&strong).zip(&weak) {
        assert_eq!(g.to_bits(), (s + weight * (s - w)).to_bits());
    }
    Ok(())
}

#[test]
fn context_capacity_grows_by_whole_pages_without_doubling() -> Result<()> {
    let limit = 43_008;
    let initial = ContextCapacity::new(limit, 1);
    assert_eq!(initial.max_pages(), 6);
    assert_eq!(initial.for_call(0, 1024)?, 1);
    assert_eq!(initial.for_call(KV_PAGE - 1, 1)?, 1);
    assert_eq!(initial.for_call(KV_PAGE, 1)?, 2);
    assert_eq!(initial.for_call(0, 20_000)?, 3);
    let later = ContextCapacity::new(limit, 3);
    assert_eq!(later.for_call(3 * KV_PAGE, 1)?, 4);
    assert_eq!(later.for_call(limit - 1, 1)?, 6);
    assert_eq!(later.for_call(1, 1)?, 3);
    assert!(later.for_call(limit, 1).is_err());
    assert!(later.for_call(usize::MAX, 1).is_err());
    assert_eq!(ContextCapacity::new(limit, 6).allocated_rows(), limit);
    let short = ContextCapacity::new(13, 1);
    assert_eq!(short.max_pages(), 1);
    assert_eq!(short.allocated_rows(), 13);
    assert_eq!(short.for_call(12, 1)?, 1);
    assert!(short.for_call(12, 2).is_err());
    Ok(())
}

#[test]
fn context_capacity_stops_at_the_limit_and_lends_only_unallocated_rows() -> Result<()> {
    let token_bytes = 32 * 1024;
    for (limit, expected_page_rows) in [
        (4, &[4][..]),
        (KV_PAGE, &[KV_PAGE][..]),
        (KV_PAGE + 275, &[KV_PAGE, 275][..]),
        (3 * KV_PAGE + 1024, &[KV_PAGE, KV_PAGE, KV_PAGE, 1024][..]),
    ] {
        let plan = KvPlan::new(limit, vec![0; expected_page_rows.len()]);
        assert_eq!(
            ContextCapacity::new(limit, 1).max_pages(),
            expected_page_rows.len()
        );
        let mut allocated = 0;
        for (page, &rows) in expected_page_rows.iter().enumerate() {
            assert_eq!(page_len(limit, KV_PAGE, page), rows);
            allocated += rows;
            let context = ContextCapacity::new(limit, page + 1);
            assert_eq!(context.allocated_rows(), allocated);
            assert_eq!(
                plan.bytes_from_page(context.pages, 1, token_bytes)?,
                [(limit - allocated) * token_bytes]
            );
        }
    }
    Ok(())
}

#[test]
fn state_requires_per_device_loans_for_unallocated_pages() -> Result<()> {
    let page_rows = 256;
    let token_bytes = 32 * 1024;
    let plan = KvPlan::with_page_rows(3 * page_rows + 5, vec![0, 1, 1, 0], page_rows);
    let bases = [0, 512 << 20, 0];
    let loans = [5 * token_bytes, page_rows * token_bytes, 0];
    assert!(validate_expert_memory(
        &plan,
        2,
        token_bytes,
        &bases,
        &loans
    )?);
    let incorrect = [loans[1], loans[0], 0];
    assert!(validate_expert_memory(&plan, 2, token_bytes, &bases, &incorrect).is_err());
    assert!(!validate_expert_memory(
        &plan,
        2,
        token_bytes,
        &[0; 3],
        &[0; 3]
    )?);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn greedy_argmax_breaks_ties_low_and_rejects_nonfinite() -> Result<()> {
    let device = Device::new(0)?;
    let pick = |values: &[f32]| -> Result<Result<usize>> {
        let logits = device.stream.clone_htod(values)?;
        let found = launch_greedy_argmax(&device, &logits, values.len())?;
        Ok(greedy_token(
            &device.stream.clone_dtoh(&found)?,
            values.len(),
        ))
    };
    let host = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|(left_id, left), (right_id, right)| {
                left.total_cmp(right).then(right_id.cmp(left_id))
            })
            .map(|(id, _)| id)
    };
    let mut wide: Vec<f32> = (0..200_058)
        .map(|i| ((i * 7919) % 1000) as f32 * 0.01)
        .collect();
    wide[150_000] = 12.5;
    wide[199_999] = 12.5;
    let cases: [&[f32]; 5] = [
        &[1.0, 3.0, -0.0, 3.0, 0.0],
        &[-0.0, 0.0],
        &[0.0, -0.0],
        &[-5.0, -5.0, -7.0],
        &wide,
    ];
    for values in cases {
        assert_eq!(Some(pick(values)??), host(values));
    }
    assert!(pick(&[1.0, f32::NAN, 2.0])?.is_err());
    assert!(pick(&[1.0, f32::INFINITY])?.is_err());
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn greedy_decode_matches_host_argmax_of_the_same_row() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let mut plain = CudaState::with_expert_cache(&model, 16, false, &[512])?;
    let mut greedy = CudaState::with_expert_cache(&model, 16, false, &[512])?;
    let prompt = [13225, 11, 2375];
    let first = plain.prefill_last(&prompt)?;
    greedy.prefill_last(&prompt)?;
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|(left_id, left), (right_id, right)| {
                left.total_cmp(right).then(right_id.cmp(left_id))
            })
            .map(|(id, _)| id)
            .context("empty row")
    };
    let mut next = argmax(&first)?;
    for _ in 0..6 {
        let row = plain.decode(next)?;
        let picked = greedy.decode_greedy(next)?;
        let kept = greedy.greedy_logits()?;
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&kept), bits(&row));
        assert_eq!(picked, argmax(&row)?);
        next = picked;
    }
    greedy.reset()?;
    assert!(greedy.greedy_logits().is_err());
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn verify_uses_warm_expert_cache() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let mut state = CudaState::with_expert_cache(&model, 32, false, &[512])?;
    let cache_hits = |state: &CudaState<'_>| -> Result<usize> {
        let cache = state.stage.expert_cache.as_ref().context("expert cache")?;
        Ok(cache.stats.hits)
    };
    state.prefill_last(&[13225, 11, 2375, 0, 198, 47, 787, 4328].repeat(3))?;
    let tokens = [13225, 11, 2375, 0];
    state.checkpoint()?;
    let before_decode = cache_hits(&state)?;
    for id in tokens {
        state.decode(id)?;
    }
    assert!(cache_hits(&state)? > before_decode, "no cached decode hits");
    state.rewind()?;
    let before_verify = cache_hits(&state)?;
    state.verify(&tokens)?;
    assert!(cache_hits(&state)? > before_verify, "no cached verify hits");
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn wrapped_sliding_ring_matches_unwrapped_ring() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let ring = model.config.window + PREFILL_CHUNK_MAX - 1;
    let pattern = [13225, 11, 2375, 0, 198, 47, 787, 4328];
    let tokens: Vec<usize> = pattern.iter().copied().cycle().take(ring + 700).collect();
    let (prompt, tail) = tokens.split_at(ring + 100);
    let long: Vec<usize> = pattern.iter().copied().cycle().skip(3).take(ring).collect();
    let limit = prompt.len() + long.len() + 16;
    let page_rows = ATTEND_SPLIT as usize;
    for format in [KvFormat::F32, KvFormat::F16] {
        let run = |sliding_rows: Option<usize>| -> Result<(Vec<u32>, bool)> {
            let mut plan =
                KvPlan::with_page_rows(limit, vec![0; page_count(limit, page_rows)], page_rows);
            plan.sliding_rows = sliding_rows;
            let mut state = CudaState::with_page_plan(
                &model,
                plan,
                page_count(limit, page_rows),
                false,
                (&[0], &[0]),
                format,
                (AttentionFormat::Q8, PrefillActivations::F32),
            )?;
            let wraps = state
                .stage
                .slots
                .iter()
                .any(|slot| slot.sliding && (slot.kv.capacity as usize) < tokens.len());
            let mut bits = Vec::new();
            let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
            for piece in prompt.chunks(500) {
                record(state.prefill_last(piece)?);
            }
            state.checkpoint()?;
            for replay in [false, true] {
                record(state.decode(47)?);
                for row in state.verify(&[787, 4328, 13225, 11])? {
                    record(row);
                }
                state.commit(2)?;
                record(state.decode(2375)?);
                if !replay {
                    state.rewind()?;
                    assert_eq!(state.position, prompt.len());
                }
            }
            let saved = |state: &CudaState| {
                state
                    .checkpoint
                    .as_ref()
                    .is_some_and(|checkpoint| checkpoint.rings_saved)
            };
            assert!(!saved(&state));
            state.rewind()?;
            for piece in long.chunks(500) {
                record(state.prefill_last(piece)?);
            }
            assert_eq!(saved(&state), wraps);
            state.rewind()?;
            assert_eq!(state.position, prompt.len());
            for piece in tail.chunks(300) {
                record(state.prefill_last(piece)?);
            }
            record(state.decode(198)?);
            Ok((bits, wraps))
        };
        let (wrapped, wraps) = run(None)?;
        assert!(wraps, "{format:?} default sliding ring did not wrap");
        let (reference, reference_wraps) = run(Some(limit))?;
        assert!(
            !reference_wraps,
            "{format:?} reference sliding ring wrapped"
        );
        assert!(
            wrapped == reference,
            "{format:?} physical sliding ring wrap changed logit bits"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn growing_kv_matches_full_kv_without_expert_cache() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let limit = model.config.window + PREFILL_CHUNK_MAX + 1;
    let page_rows = ATTEND_SPLIT as usize;
    for format in [KvFormat::F32, KvFormat::F16, KvFormat::Q8] {
        let run = |pages| -> Result<Vec<u32>> {
            let plan =
                KvPlan::with_page_rows(limit, vec![0; page_count(limit, page_rows)], page_rows);
            let mut state = CudaState::with_page_plan(
                &model,
                plan,
                pages,
                false,
                (&[0], &[0]),
                format,
                (AttentionFormat::Q8, PrefillActivations::F32),
            )?;
            let mut bits = Vec::new();
            let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
            record(state.prefill_last(&[13225; ATTEND_SPLIT as usize - 1])?);
            state.checkpoint()?;
            let saved = state.checkpoint.as_ref().context("test checkpoint")?;
            assert!(saved.stage.rings.is_empty() && !saved.rings_saved);
            for replay in [false, true] {
                record(state.prefill_last(&[2375, 198])?);
                assert_eq!(state.context.pages, pages.max(if replay { 3 } else { 2 }));
                record(state.decode(47)?);
                assert_eq!(state.context.pages, pages.max(if replay { 3 } else { 2 }));
                for row in state.verify(&[198; ATTEND_SPLIT as usize - 1])? {
                    record(row);
                }
                assert_eq!(state.context.pages, pages.max(3));
                if pages == 1 {
                    assert!(
                        state
                            .prefill_last(&[11; VERIFY_TOKENS])
                            .expect_err("pending verify must block growth")
                            .to_string()
                            .contains("unresolved verification")
                    );
                }
                state.commit(1)?;
                assert_eq!(state.position, page_rows + 3);
                record(state.decode(11)?);
                state.rewind()?;
                assert_eq!(state.position, page_rows - 1);
            }
            Ok(bits)
        };
        let growing = run(1)?;
        assert!(
            growing == run(page_count(limit, page_rows))?,
            "{format:?} K/V growth changed logit bits"
        );
        let first_row = model.config.vocab;
        let replay = growing.get(first_row..).context("missing growth logits")?;
        let (first, second) = replay.split_at(replay.len() / 2);
        assert!(
            first == second,
            "{format:?} rewind changed logit bits after growth"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn cached_decode_repeats_after_kv_growth() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let run = || -> Result<Vec<u32>> {
        let plan = KvPlan::with_page_rows(768, vec![0; 3], 256);
        let loans = plan.bytes_from_page(1, 1, model.context_bytes_per_token(KvFormat::F32)?)?;
        let mut state = CudaState::with_page_plan(
            &model,
            plan,
            1,
            false,
            (&[512 << 20], &loans),
            KvFormat::F32,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )?;
        let slots = |state: &CudaState<'_>| {
            state
                .expert_pool()
                .into_iter()
                .find(|device| device.ordinal == 0)
                .map(|device| (device.slots, device.staging_slots))
                .context("missing GPU 0 expert pool")
        };
        let (initial, staged) = slots(&state)?;
        let mut bits = Vec::new();
        let mut record = |row: Vec<f32>| bits.extend(row.into_iter().map(f32::to_bits));
        for prompt in [[13225; 256], [2375; 256]] {
            record(state.prefill_last(&prompt)?);
        }
        assert_eq!(state.context.pages, 2);
        let (after_prefill, staged_after_prefill) = slots(&state)?;
        assert!(after_prefill < initial);
        assert_eq!(staged_after_prefill, staged);
        for token in [0, 198, 47] {
            record(state.decode(token)?);
        }
        assert_eq!(state.context.pages, 3);
        let (after_decode, staged_after_decode) = slots(&state)?;
        assert!(after_decode < after_prefill);
        assert_eq!(staged_after_decode, staged);
        Ok(bits)
    };
    assert!(
        run()? == run()?,
        "cache-on K/V growth changed logit bits between runs"
    );
    Ok(())
}

fn assert_streamed_prefill_repeats(model: &Model, devices: usize) -> Result<()> {
    const TOKENS: usize = 3000;
    let prompt: Vec<_> = [13225, 11, 2375, 198, 47, 0]
        .into_iter()
        .cycle()
        .take(TOKENS)
        .collect();
    let run = || -> Result<Vec<u32>> {
        let pages = page_count(TOKENS, KV_PAGE);
        let mut state = CudaState::with_page_plan(
            model,
            KvPlan::new(TOKENS, vec![0; pages]),
            pages,
            false,
            (&vec![3072 << 20; devices], &vec![0; devices]),
            KvFormat::F16,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )?;
        let row = state.prefill_last(&prompt)?;
        let cache = state
            .stage
            .expert_cache
            .as_ref()
            .context("missing expert cache")?;
        assert!(cache.stats.staged_routes > 0, "prefill did not use staging");
        Ok(row.into_iter().map(f32::to_bits).collect())
    };
    assert!(
        run()? == run()?,
        "streamed prefill logit bits differ on {devices} device(s)"
    );
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn streamed_prefill_is_bit_deterministic_on_one_device() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    assert_streamed_prefill_repeats(&Model::load(path)?, 1)
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and two CUDA devices"]
fn streamed_prefill_is_bit_deterministic_on_two_devices() -> Result<()> {
    let Some(model) = peer_page_test_model()? else {
        return Ok(());
    };
    assert_streamed_prefill_repeats(&model, 2)
}

#[test]
fn small_f32_projections_match_single_rows_bit_for_bit() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let batch = 37;
    for (width, rows) in [(2304, 64), (4608, 37), (64, 300)] {
        let bytes: Vec<u8> = samples((width + rows) as u32, width * rows)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let matrix = if width <= 128 {
            let first = rows / 3;
            device.stacked(
                &bytes,
                Tensor::new(Kind::F32, &[width, first], 0)?,
                Tensor::new(Kind::F32, &[width, rows - first], width * first * 4)?,
            )?
        } else {
            device.matrix(&bytes, Tensor::new(Kind::F32, &[width, rows], 0)?)?
        };
        let input = samples(7, width * batch);
        let all = device.stream.clone_htod(&input)?;
        let batched =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
        for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
            let single = device.stream.clone_htod(token)?;
            let decoded = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
            assert_eq!(bits(&decoded), bits(row), "width {width}, rows {rows}");
        }
    }
    Ok(())
}

pub(super) fn samples(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as f32 - 32768.0) / 32768.0
        })
        .collect()
}

fn near(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 8e-6 * (1.0 + expected.abs()),
            "{index}: {actual} vs {expected}"
        );
    }
}

fn near_half(actual: &[f32], expected: &[f32]) {
    let tolerance = 32.0 * f32::from(f16::EPSILON);
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < tolerance * (1.0 + expected.abs()),
            "{index}: {actual} vs {expected}"
        );
    }
}

fn q8_round_trip(values: &[f32]) -> Vec<f32> {
    values
        .chunks(KvFormat::Q8_BLOCK)
        .flat_map(|block| {
            let scale = block.iter().fold(0.0f32, |a, x| a.max(x.abs())) / 127.0;
            let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            let stored = f32::from(f16::from_f32(scale));
            block.iter().map(move |x| (x * inverse).round() * stored)
        })
        .collect()
}

fn rotated_reference(values: &[f32], width: usize) -> Vec<f32> {
    let mut rotated = values.to_vec();
    for head in rotated.chunks_exact_mut(width) {
        let mut step = 1;
        while step < width {
            for group in head.chunks_exact_mut(2 * step) {
                let (lo, hi) = group.split_at_mut(step);
                for (a, b) in lo.iter_mut().zip(hi) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            step *= 2;
        }
        let scale = 1.0 / (width as f32).sqrt();
        for x in head {
            *x *= scale;
        }
    }
    rotated
}

fn q4_reference(values: &[f32], width: usize) -> (Vec<u8>, Vec<u16>, Vec<f32>) {
    let rotated = rotated_reference(values, width);
    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut decoded = Vec::new();
    for block in rotated.as_chunks::<{ KvFormat::Q4_BLOCK }>().0 {
        let mut peak = 0.0_f32;
        for &x in block {
            if x.abs() > peak.abs() {
                peak = x;
            }
        }
        let d = peak / -8.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        let half = f16::from_f32(d);
        scales.push(half.to_bits());
        let code = |x| 15.min((x * id + 8.5) as u8);
        for &[lo, hi] in block.as_chunks::<2>().0 {
            let (lo, hi) = (code(lo), code(hi));
            packed.push(lo | (hi << 4));
            decoded.extend([lo, hi].map(|c| (f32::from(c) - 8.0) * f32::from(half)));
        }
    }
    (packed, scales, decoded)
}

fn q6_reference(values: &[f32]) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    const WIDTH: usize = KvFormat::Q6_HEAD_WIDTH;
    let rotated = rotated_reference(values, WIDTH);
    let sum = |values: [f32; WIDTH]| {
        values.as_chunks::<32>().0.iter().fold(0.0, |total, warp| {
            let mut warp = *warp;
            for offset in [16, 8, 4, 2, 1] {
                let (lo, hi) = warp.split_at_mut(offset);
                for (a, b) in lo.iter_mut().zip(hi) {
                    *a += *b;
                }
            }
            total + warp[0]
        })
    };
    let mut packed = Vec::new();
    let mut gains = Vec::new();
    let mut decoded = Vec::new();
    for &head in rotated.as_chunks::<WIDTH>().0 {
        let rms = (sum(head.map(|x| x * x)) / WIDTH as f32).sqrt();
        let codes = head.map(|x| {
            let target = if rms > 0.0 {
                x.abs() / rms * 127.0 / 3.7463
            } else {
                0.0
            };
            let best = host_attention::Q6_LEVELS
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (f32::from(**a) - target)
                        .abs()
                        .total_cmp(&(f32::from(**b) - target).abs())
                })
                .unwrap()
                .0 as u32;
            best | if x < 0.0 { 32 } else { 0 }
        });
        let levels = codes.map(|code| {
            let level = f32::from(host_attention::Q6_LEVELS[(code & 31) as usize]);
            if code & 32 == 0 { level } else { -level }
        });
        let numerator = sum(std::array::from_fn(|i| head[i] * levels[i]));
        let denominator = sum(levels.map(|level| level * level));
        let gain = if denominator > 0.0 {
            numerator / denominator
        } else {
            0.0
        };
        gains.push(gain);
        for &[a, b, c, d] in codes.as_chunks::<4>().0 {
            let bytes = (a | (b << 6) | (c << 12) | (d << 18)).to_le_bytes();
            packed.extend_from_slice(&bytes[..3]);
        }
        decoded.extend(levels.map(|level| gain * level));
    }
    (packed, gains, decoded)
}

fn rotated_pages(
    device: &Device,
    format: KvFormat,
    width: usize,
    heads: usize,
    capacity: usize,
    page_rows: usize,
    pages: usize,
) -> Result<KvPages> {
    format.validate_head_width(width)?;
    let kernels = [(
        device.stream.context().ordinal(),
        Arc::new(RotatedKernels::load(device, format)?),
    )];
    KvPages::planned(
        device,
        format,
        width * heads,
        ContextCapacity {
            limit: capacity,
            page_rows,
            pages,
            rotated: Some(RotatedAllocation {
                head_width: width as u32,
                kernels: &kernels,
            }),
            full_prefill: &[],
        },
        None,
    )
}

#[test]
#[ignore = "requires a CUDA device"]
fn q4_append_and_load_match_cpu_bits() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let (width, heads, page_rows, rows) = (128, 2, 32, 35);
    let kv_width = width * heads;
    let mut kv = rotated_pages(&device, KvFormat::Q4, width, heads, rows, page_rows, 1)?;
    kv.add_pages(&device, 2)?;
    let mut keys = samples(70, kv_width * rows);
    let mut values = samples(71, kv_width * rows);
    let start = kv_width * page_rows;
    keys[start..start + kv_width].fill(0.0);
    keys[start + width + 1] = 1.0;
    values[start..start + width].fill(0.0);
    values[start + 1] = -1.0;
    let kg = stream.clone_htod(&keys)?;
    let vg = stream.clone_htod(&values)?;
    device.append_kv(&kg, &vg, &kv, (0, rows as u32))?;

    let page = &mut kv.pages[1];
    let mut ckpt = page.keys.checkpoint(&device)?;
    page.keys.save(&mut ckpt, &device)?;
    let KvBuffer::Q4 { codes, scales } = &mut page.keys else {
        bail!("expected Q4 page")
    };
    stream.memset_zeros(codes)?;
    stream.memset_zeros(scales)?;
    page.keys.restore(&ckpt, &device)?;
    let check = |data: &KvBuffer, input: &[f32]| -> Result<Vec<f32>> {
        let KvBuffer::Q4 { codes, scales } = data else {
            bail!("expected Q4 page")
        };
        let (packed, half, decoded) = q4_reference(input, width);
        assert_eq!(stream.clone_dtoh(codes)?, packed);
        assert_eq!(stream.clone_dtoh(scales)?, half);
        Ok(decoded)
    };
    let keys = check(&page.keys, &keys[start..])?;
    let values = check(&page.values, &values[start..])?;
    let entry = stream.clone_htod(&[KvPageEntry {
        keys: page.keys.addresses(&device),
        values: page.values.addresses(&device),
    }])?;
    let len = keys.len() as u32;
    let mut loaded_k = device.buffer::<f32>(keys.len())?;
    let mut loaded_v = device.buffer::<f32>(values.len())?;
    let dispatch = kv.rotated_dispatch(&device)?;
    launch!(
        dispatch,
        read_rotated,
        grid((len / 4).div_ceil(THREADS), 1, 0),
        &entry,
        &mut loaded_k,
        &mut loaded_v,
        &len
    );
    for (actual, expected) in [(loaded_k, keys), (loaded_v, values)] {
        assert_eq!(
            stream
                .clone_dtoh(&actual)?
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn q6_append_and_load_match_cpu_bits() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let (width, heads, page_rows, rows) = (KvFormat::Q6_HEAD_WIDTH, 2, 32, 35);
    let kv_width = width * heads;
    let mut kv = rotated_pages(&device, KvFormat::Q6, width, heads, rows, page_rows, 1)?;
    kv.add_pages(&device, 2)?;
    let mut keys = samples(70, kv_width * rows);
    let mut values = samples(71, kv_width * rows);
    let start = kv_width * page_rows;
    keys[start..start + kv_width].fill(0.0);
    keys[start + width + 1] = 1.0;
    values[start..start + width].fill(0.0);
    values[start + 1] = -1.0;
    let kg = stream.clone_htod(&keys)?;
    let vg = stream.clone_htod(&values)?;
    device.append_kv(&kg, &vg, &kv, (0, rows as u32))?;

    let page = &mut kv.pages[1];
    let mut ckpt = page.keys.checkpoint(&device)?;
    page.keys.save(&mut ckpt, &device)?;
    let KvBuffer::Q6 { codes, scales } = &mut page.keys else {
        bail!("expected Q6 page")
    };
    stream.memset_zeros(codes)?;
    stream.memset_zeros(scales)?;
    page.keys.restore(&ckpt, &device)?;
    let assert_close = |actual: f32, expected: f32| {
        assert!(
            (actual - expected).abs() <= 1e-6 * expected.abs(),
            "got {actual}, expected {expected}"
        );
    };
    let check = |data: &KvBuffer, input: &[f32]| -> Result<Vec<f32>> {
        let KvBuffer::Q6 { codes, scales } = data else {
            bail!("expected Q6 page")
        };
        let (packed, gains, decoded) = q6_reference(input);
        assert_eq!(stream.clone_dtoh(codes)?, packed);
        let actual = stream.clone_dtoh(scales)?;
        assert_eq!(actual.len(), gains.len());
        for (actual, expected) in actual.into_iter().zip(gains) {
            assert_close(actual, expected);
        }
        Ok(decoded)
    };
    let keys = check(&page.keys, &keys[start..])?;
    let values = check(&page.values, &values[start..])?;
    let entry = stream.clone_htod(&[KvPageEntry {
        keys: page.keys.addresses(&device),
        values: page.values.addresses(&device),
    }])?;
    let len = keys.len() as u32;
    let mut loaded_k = device.buffer::<f32>(keys.len())?;
    let mut loaded_v = device.buffer::<f32>(values.len())?;
    let dispatch = kv.rotated_dispatch(&device)?;
    launch!(
        dispatch,
        read_rotated,
        grid((len / 4).div_ceil(THREADS), 1, 0),
        &entry,
        &mut loaded_k,
        &mut loaded_v,
        &len
    );
    for (actual, expected) in [(loaded_k, keys), (loaded_v, values)] {
        for (actual, expected) in stream.clone_dtoh(&actual)?.into_iter().zip(expected) {
            assert_close(actual, expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn q4_rotation_is_its_own_inverse() -> Result<()> {
    check_kv_rotation(KvFormat::Q4, &[32, 64, 128])
}

#[test]
#[ignore = "requires a CUDA device"]
fn q6_rotation_is_its_own_inverse() -> Result<()> {
    check_kv_rotation(KvFormat::Q6, &[KvFormat::Q6_HEAD_WIDTH])
}

fn check_kv_rotation(format: KvFormat, widths: &[usize]) -> Result<()> {
    let device = Device::new(0)?;
    for &width in widths {
        let kv = rotated_pages(&device, format, width, 2, 1, 32, 1)?;
        let input = samples(72, width * 3 * 5);
        let gpu = device.stream.clone_htod(&input)?;
        let rotated = device.rotate_q4(&gpu, &kv, 3, 5)?;
        let restored = device.rotate_q4(&rotated, &kv, 3, 5)?;
        for (actual, expected) in device.stream.clone_dtoh(&restored)?.into_iter().zip(input) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn q4_attention_matches_f32_within_quantization_error() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    for (width, batch) in [(64, 5), (128, 5), (128, 13)] {
        let (heads, kv_heads, position, page_rows, rel_width, extent) = (6, 2, 30, 32, 16, 17);
        let rows = position + batch;
        let shape = [width, heads, kv_heads, rel_width, extent, rows].map(|x| x as u32);
        let range = (position as u32, batch as u32, false);
        let q = stream.clone_htod(&samples(73, width * heads * batch))?;
        let k = stream.clone_htod(&samples(74, width * kv_heads * rows))?;
        let v = stream.clone_htod(&samples(75, width * kv_heads * rows))?;
        let rel = stream.clone_htod(&samples(76, rel_width * heads * batch))?;
        let sinks = stream.clone_htod(&samples(77, heads * batch))?;
        let table = stream.clone_htod(&samples(78, rel_width * extent))?;
        let fp32 = KvPages::new(&device, KvFormat::F32, width * kv_heads, rows, page_rows, 2)?;
        let q4 = rotated_pages(&device, KvFormat::Q4, width, kv_heads, rows, page_rows, 2)?;
        for pages in [&fp32, &q4] {
            device.append_kv(&k, &v, pages, (0, rows as u32))?;
        }
        let q_rotated = device.rotate_q4(&q, &q4, heads as u32, batch as u32)?;
        let expected = device.attend([&q, &rel, &sinks, &table], &fp32, shape, range)?;
        let rotated = device.attend([&q_rotated, &rel, &sinks, &table], &q4, shape, range)?;
        let actual = device.rotate_q4(&rotated, &q4, heads as u32, batch as u32)?;
        let expected = stream.clone_dtoh(&expected)?;
        let actual = stream.clone_dtoh(&actual)?;
        let mut squared = 0.0;
        for (&a, &b) in actual.iter().zip(&expected) {
            let error = (a - b).abs();
            assert!(error <= 0.12, "{a} vs {b}");
            squared += error * error;
        }
        let rms = (squared / actual.len() as f32).sqrt();
        assert!(rms <= 0.04, "Q4 attention RMS error {rms}");
    }
    Ok(())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn rms(values: &[f32]) -> Vec<f32> {
    let scale = (dot(values, values) / values.len() as f32 + MIX_EPSILON)
        .sqrt()
        .recip();
    values.iter().map(|x| x * scale).collect()
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

#[test]
fn repacked_q8_matches_cpu_and_decode_matches_prefill() -> Result<()> {
    let width = 384;
    let rows = 37;
    let batch = 9;
    let bytes: Vec<_> = samples(23, rows * width)
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| {
            let scale = f16::from_f32(block[0] * 0.01);
            scale
                .to_le_bytes()
                .into_iter()
                .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
        })
        .collect();
    let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
    let mut packed = vec![0; bytes.len()];
    repack_q8(&bytes, width, rows, &mut packed)?;
    assert_eq!(packed[..32], bytes[2..34]);
    assert_eq!(packed[rows * width..rows * width + 2], bytes[..2]);

    let input = samples(29, batch * width);
    let expected = input
        .chunks_exact(width)
        .map(|token| tensor.matvec(&bytes, token))
        .collect::<Result<Vec<_>>>()?;
    let Some(device) = device()? else {
        return Ok(());
    };
    let matrix = device.matrix(&bytes, tensor)?;
    assert_eq!(matrix.kind, KIND_Q8_REPACKED);
    let all = device.stream.clone_htod(&input)?;
    let batched = device
        .stream
        .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
    near(&batched, &expected.concat());
    for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
        let single = device.stream.clone_htod(token)?;
        let decoded = device
            .stream
            .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
        assert_eq!(
            decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "decode and prefill rows must match bit for bit"
        );
    }
    let first = device.stream.clone_htod(&input[..width])?;
    let partial = device.project(&matrix, &first, (1, false), rows as u32 - 5, 0.0)?;
    near(
        &device.stream.clone_dtoh(&partial)?,
        &expected[0][..rows - 5],
    );
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn batched_q8_rows_match_single_token_bits() -> Result<()> {
    let width = 2304;
    let Some(device) = device()? else {
        return Ok(());
    };
    let matrix = |seed: u32, rows: usize| -> Result<Matrix> {
        let bytes: Vec<u8> = samples(seed, rows * width)
            .as_chunks::<32>()
            .0
            .iter()
            .flat_map(|block| {
                let scale = f16::from_f32(block[0] * 0.01);
                scale
                    .to_le_bytes()
                    .into_iter()
                    .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect();
        let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
        let matrix = device.matrix(&bytes, tensor)?;
        assert_eq!(matrix.kind, KIND_Q8_REPACKED);
        Ok(matrix)
    };
    let first = matrix(23, 1000)?;
    let second = matrix(29, 1003)?;
    let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for batch in [2u32, 3, 4, 5, 8] {
        let input = samples(31 + batch, batch as usize * width);
        let all = device.stream.clone_htod(&input)?;
        let batched = device
            .stream
            .clone_dtoh(&device.mat(&first, &all, (batch, false))?)?;
        for (token, row) in input
            .chunks_exact(width)
            .zip(batched.chunks_exact(first.rows as usize))
        {
            let single = device.stream.clone_htod(token)?;
            let expected = device
                .stream
                .clone_dtoh(&device.mat(&first, &single, (1, false))?)?;
            assert_eq!(
                bits(row),
                bits(&expected),
                "batch {batch}: single and batched Q8_0 rows differ"
            );
        }
        let batched = device.mats(&[&first, &second], &all, (batch, false))?;
        for (token, values) in input.chunks_exact(width).enumerate() {
            let single = device.stream.clone_htod(values)?;
            let expected = device.mats(&[&first, &second], &single, (1, false))?;
            for (index, (output, expected)) in batched.iter().zip(&expected).enumerate() {
                let rows = [first.rows, second.rows][index] as usize;
                let output = device.stream.clone_dtoh(output)?;
                let expected = device.stream.clone_dtoh(expected)?;
                assert_eq!(
                    bits(&output[token * rows..(token + 1) * rows]),
                    bits(&expected),
                    "batch {batch}: single and batched multi-projection rows differ \
                         for matrix {index}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn q5_matvec_and_matbatch_match_cpu_and_each_other() -> Result<()> {
    let (width, rows, batch) = (1184, 37, 9);
    let bytes: Vec<u8> = samples(61, width * rows)
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| {
            f16::from_f32(block[0] * 0.01)
                .to_le_bytes()
                .into_iter()
                .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
        })
        .collect();
    let weights = ggml_q5_values(&bytes);
    let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
    let Some(device) = device()? else {
        return Ok(());
    };
    let matrix = device.attention_matrix(&bytes, tensor, AttentionFormat::Q5)?;
    assert_eq!(matrix.kind, KIND_Q5_REPACKED);
    let input = samples(67, width * batch);
    let all = device.stream.clone_htod(&input)?;
    let batched = device
        .stream
        .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
    let grouped = device.mats(&[&matrix, &matrix], &all, (batch as u32, false))?;
    let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for output in &grouped {
        assert_eq!(bits(&device.stream.clone_dtoh(output)?), bits(&batched));
    }
    for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
        let single = device.stream.clone_htod(token)?;
        let decoded = device
            .stream
            .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
        for (w, &actual) in weights.chunks_exact(width).zip(&decoded) {
            let magnitude: f32 = w.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
            let expected = dot(w, token);
            assert!(
                (actual - expected).abs() < 1e-6 * (1.0 + magnitude),
                "{actual} vs {expected}, magnitude {magnitude}"
            );
        }
        assert_eq!(bits(&decoded), bits(row));
        for output in device.mats(&[&matrix, &matrix], &single, (1, false))? {
            assert_eq!(bits(&device.stream.clone_dtoh(&output)?), bits(row));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn prefill_quantizer_matches_cpu_bits() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let mut input = samples(67, 11 * 32);
    input[..32].fill(-0.0);
    input[32..37].copy_from_slice(&[127.0, -0.5, 0.5, -2.5, 2.5]);
    input[64..96].iter_mut().for_each(|x| *x *= 1e-8);
    let gpu = device.stream.clone_htod(&input)?;
    let Q8Activations { codes, scales } = device.quantize_prefill(&gpu.as_view())?;
    let codes = device.stream.clone_dtoh(&codes)?;
    let scales = device.stream.clone_dtoh(&scales)?;
    for ((input, codes), scale) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(codes.as_chunks::<32>().0)
        .zip(scales)
    {
        let (expected_scale, expected_codes) = quantize_block(input);
        assert_eq!(scale.to_bits(), expected_scale.to_bits());
        assert_eq!(*codes, expected_codes);
    }
    Ok(())
}

fn prefill_dot(kind: Kind, row: &[u8], activations: &[(f32, [i8; 32])]) -> f64 {
    let (factor, groups, columns, bytes) = if matches!(kind, Kind::Nv4) {
        let (factor, groups) = row.split_first_chunk::<4>().unwrap();
        (f64::from(f32::from_le_bytes(*factor)), groups, 16, 9)
    } else {
        (1.0, row, 32, 34)
    };
    let mut result = 0.0;
    for (group, weights) in groups.chunks_exact(bytes).enumerate() {
        let (x_scale, x_codes) = &activations[group * columns / 32];
        let x_codes = &x_codes[group * columns % 32..][..columns];
        let scale = if matches!(kind, Kind::Nv4) {
            f64::from(crate::tensor::e4m3(weights[0])) * 0.5
        } else {
            f64::from(f16::from_le_bytes([weights[0], weights[1]]).to_f32())
        };
        let dot: i32 = x_codes
            .iter()
            .enumerate()
            .map(|(k, &x)| {
                let w = if matches!(kind, Kind::Nv4) {
                    E2M1_INT8[usize::from((weights[1 + k / 2] >> (4 * (k % 2))) & 15)]
                } else {
                    weights[2 + k] as i8
                };
                i32::from(w) * i32::from(x)
            })
            .sum();
        result += f64::from(dot) * (scale * f64::from(*x_scale));
    }
    result * factor
}

fn assert_prefill_dot(actual: &[f32], expected: &[f64], rows: usize, kind: Kind, kernel: &str) {
    assert_eq!(actual.len(), expected.len(), "{kind:?} {kernel}");
    for (actual, expected) in actual.chunks_exact(rows).zip(expected.chunks_exact(rows)) {
        let squared_error: f64 = actual
            .iter()
            .zip(expected)
            .map(|(&a, e)| (f64::from(a) - e).powi(2))
            .sum();
        let squared_norm: f64 = expected.iter().map(|e| e * e).sum();
        assert!(
            squared_error.sqrt() <= 1e-5 * squared_norm.sqrt(),
            "{kind:?} {kernel}: relative L2 error {}",
            (squared_error / squared_norm).sqrt()
        );
    }
}

fn dequantized_prefill_dot(weights: &[f32], activations: &[(f32, [i8; 32])]) -> f64 {
    weights
        .as_chunks::<32>()
        .0
        .iter()
        .zip(activations)
        .map(|(weights, (scale, codes))| {
            let dot: f64 = weights
                .iter()
                .zip(codes)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            dot * f64::from(*scale)
        })
        .sum()
}

#[test]
#[ignore = "requires a CUDA device"]
fn tiled_dp4a_projections_match_fp64_quantized_dots() -> Result<()> {
    let Some(mut device) = device()? else {
        return Ok(());
    };
    device.prefill_activations = PrefillActivations::Q8;
    let (first, second, rows) = (69u32, 17u32, 67usize);
    let batch = first + second;
    for (kind, width) in [(Kind::Q8, 1152), (Kind::Nv4, 96), (Kind::Q5K, 512)]
        .into_iter()
        .chain(SMALL_IQ.map(|kind| (kind, 512)))
    {
        let values = samples(71, width * rows);
        let k_quant = matches!(kind, Kind::Q5K).then(|| k_dense_bytes(width, rows, 176, &[0, 2]));
        let raw = k_quant
            .or_else(|| small_iq_bytes(kind, &values))
            .unwrap_or_else(|| {
                let mut raw = Vec::new();
                for (r, values) in values.chunks_exact(width).enumerate() {
                    if matches!(kind, Kind::Q8) {
                        for block in values.as_chunks::<32>().0 {
                            raw.extend(f16::from_f32(block[0] * 0.01).to_le_bytes());
                            raw.extend(block.iter().map(|x| (x * 128.0) as i8 as u8));
                        }
                    } else {
                        raw.extend((0.5_f32 + r as f32 * 0.03).to_le_bytes());
                        for block in values.as_chunks::<16>().0 {
                            raw.push(((block[0].abs() * 128.0) as u8).min(126));
                            let nibble = |x: f32| ((x + 1.0) * 8.0) as u8 & 15;
                            raw.extend(
                                block
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|&[a, b]| nibble(a) | (nibble(b) << 4)),
                            );
                        }
                    }
                }
                raw
            });
        let raw_len = raw.len();
        let (tensor, raw, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
        let iq_weights = (is_small_iq(kind) || matches!(kind, Kind::Q5K))
            .then(|| tensor.values(&raw))
            .transpose()?;
        let raw = &raw[..raw_len];
        let input = samples(73, batch as usize * width);
        let expected: Vec<f64> = input
            .chunks_exact(width)
            .flat_map(|input| {
                let activations: Vec<_> = input
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(quantize_block)
                    .collect();
                let iq_weights = iq_weights.as_deref();
                raw.chunks_exact(raw.len() / rows)
                    .enumerate()
                    .map(move |(row, bytes)| match iq_weights {
                        Some(weights) => {
                            dequantized_prefill_dot(&weights[row * width..][..width], &activations)
                        }
                        None => prefill_dot(kind, bytes, &activations),
                    })
            })
            .collect();
        let input = device.stream.clone_htod(&input)?;
        if matches!(kind, Kind::Q8) {
            let single = device.mat(&matrix, &input, (batch, true))?;
            let single = device.stream.clone_dtoh(&single)?;
            assert_prefill_dot(&single, &expected, rows, kind, "tiled_q8r_dp4a");
            for output in device.mats(&[&matrix, &matrix], &input, (batch, true))? {
                let actual = device.stream.clone_dtoh(&output)?;
                assert!(
                    actual
                        .iter()
                        .zip(&single)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kind:?} tiled_multi_q8r_dp4a differs from tiled_q8r_dp4a"
                );
            }
        }
        let ptr = matrix.data.device_ptr(&device.stream).0;
        let tasks = device.stream.clone_htod(&[
            ptr,
            u64::from(first) << 32,
            0,
            0,
            ptr,
            (u64::from(second) << 32) | u64::from(first),
        ])?;
        let mut out = device.buffer(expected.len())?;
        device.experts(
            matrix.kind,
            &tasks.as_view(),
            &input.as_view(),
            &mut out,
            (matrix.width, matrix.rows),
            (first, 3),
            (true, false),
        )?;
        let kernel = match kind {
            Kind::Q8 => "experts_tiled_q8r_dp4a",
            Kind::Nv4 => "experts_tiled_nv4r_dp4a",
            Kind::Iq2Xxs => "experts_tiled_iq2xxs_dp4a",
            Kind::Iq2Xs => "experts_tiled_iq2xs_dp4a",
            Kind::Iq2S => "experts_tiled_iq2s_dp4a",
            Kind::Iq3Xxs => "experts_tiled_iq3xxs_dp4a",
            Kind::Q5K => "experts_tiled_q5k_dp4a",
            _ => unreachable!(),
        };
        assert_prefill_dot(
            &device.stream.clone_dtoh(&out)?,
            &expected,
            rows,
            kind,
            kernel,
        );
    }
    let width = 768;
    let input = samples(73, batch as usize * width);
    let gpu = device.stream.clone_htod(&input)?;
    for (kind, kernel, block_bytes, scale_offsets) in [
        (Kind::Q4K, "tiled_q4k_dp4a", 144, &[0, 2][..]),
        (Kind::Q5K, "tiled_q5k_dp4a", 176, &[0, 2][..]),
        (Kind::Q6K, "tiled_q6k_dp4a", 210, &[208][..]),
    ] {
        let raw = k_dense_bytes(width, rows, block_bytes, scale_offsets);
        let tensor = Tensor::new(kind, &[width, rows], 0)?;
        let matrix = device.matrix(&raw, tensor)?;
        let weights = tensor.values(&raw)?;
        let expected: Vec<_> = input
            .chunks_exact(width)
            .flat_map(|token| {
                let activations: Vec<_> = token
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .map(quantize_block)
                    .collect();
                weights
                    .chunks_exact(width)
                    .map(move |row| dequantized_prefill_dot(row, &activations))
            })
            .collect();
        let actual = device.mat(&matrix, &gpu, (batch, true))?;
        assert_prefill_dot(
            &device.stream.clone_dtoh(&actual)?,
            &expected,
            rows,
            kind,
            kernel,
        );
    }
    Ok(())
}

fn iq4_nl_bytes(values: &[f32]) -> Vec<u8> {
    values
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| {
            let code = |x: f32| ((x + 1.0) * 8.0) as u8 & 15;
            f16::from_f32(block[0] * 0.01)
                .to_le_bytes()
                .into_iter()
                .chain((0..16).map(move |j| code(block[j]) | (code(block[j + 16]) << 4)))
        })
        .collect()
}

const SMALL_IQ: [Kind; 4] = [Kind::Iq2Xxs, Kind::Iq2Xs, Kind::Iq2S, Kind::Iq3Xxs];
const EXPERT_FACTOR: f32 = 0.8123;

fn is_small_iq(kind: Kind) -> bool {
    matches!(kind, Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs)
}

fn small_iq_bytes(kind: Kind, values: &[f32]) -> Option<Vec<u8>> {
    let bytes = match kind {
        Kind::Iq2Xxs => 66,
        Kind::Iq2Xs => 74,
        Kind::Iq2S => 82,
        Kind::Iq3Xxs => 98,
        _ => return None,
    };
    Some(
        values
            .as_chunks::<256>()
            .0
            .iter()
            .flat_map(|block| {
                f16::from_f32(block[0] * 0.01)
                    .to_le_bytes()
                    .into_iter()
                    .chain(block[1..bytes - 1].iter().map(|x| (x * 127.0) as i8 as u8))
            })
            .collect(),
    )
}

fn q8_expert_bytes(values: &[f32]) -> Vec<u8> {
    values
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| {
            f16::from_f32(block[0] * 0.01)
                .to_le_bytes()
                .into_iter()
                .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
        })
        .collect()
}

fn expert_fixture(
    device: &Device,
    kind: Kind,
    (width, rows): (usize, usize),
    mut map: Vec<u8>,
) -> Result<(Tensor, Vec<u8>, Matrix)> {
    let mut tensor = Tensor::new(kind, &[width, rows, 1], 0)?;
    let raw_len = map.len();
    if is_small_iq(kind) {
        tensor = tensor.with_factors(Tensor::new(Kind::F32, &[1], raw_len)?, 1)?;
        map.extend(EXPERT_FACTOR.to_le_bytes());
    }
    let mut packed = vec![0; repacked_len(kind, raw_len, rows)];
    let matrix = Matrix {
        kind: repack_expert_part(tensor, &map, 0, (width, rows), &mut packed)?,
        data: device.stream.clone_htod(&packed)?,
        width: width as u32,
        rows: rows as u32,
    };
    Ok((tensor, map, matrix))
}

fn check_grouped_expert(
    device: &Device,
    kind: Kind,
    matrix: &Matrix,
    (batch, tiled, shared_input): (u32, bool, bool),
    input: &[f32],
    expected: &[f32],
) -> Result<()> {
    let (pointer, _) = matrix.data.device_ptr(&device.stream);
    let run = u64::from(batch) << 32;
    let tasks = device
        .stream
        .clone_htod(&[pointer, run, 0, 0, pointer, run | u64::from(batch)])?;
    let input = if shared_input {
        input.to_vec()
    } else {
        input.repeat(2)
    };
    let input = device.stream.clone_htod(&input)?;
    let mut out = device.buffer(2 * expected.len())?;
    device.experts(
        matrix.kind,
        &tasks.as_view(),
        &input.as_view(),
        &mut out,
        (matrix.width, matrix.rows),
        (batch, 3),
        (tiled, shared_input),
    )?;
    let actual = device.stream.clone_dtoh(&out)?;
    for output in actual.chunks_exact(expected.len()) {
        assert!(
            output
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "grouped {kind:?} expert (tiled={tiled}, shared_input={shared_input}, activations={:?}) differs from its single-matrix reference",
            device.prefill_activations
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn native_expert_kernels_match_cpu_and_decode_matches_prefill() -> Result<()> {
    let rows = 7;
    let batch = 6;
    let bytes_of = |kind: Kind, width: usize, values: &[f32]| -> Vec<u8> {
        values
            .chunks_exact(width)
            .enumerate()
            .flat_map(|(row, row_values)| {
                let mut out = Vec::new();
                if matches!(kind, Kind::Nv4) {
                    out.extend((0.5f32 + row as f32 * 0.1).to_le_bytes());
                    for block in row_values.as_chunks::<16>().0 {
                        out.push(0x30 + (block[0].abs() * 15.0) as u8 % 16);
                        out.extend(block.as_chunks::<2>().0.iter().map(|pair| {
                            let code =
                                |x: f32| ((x.abs() * 7.0) as u8 & 7) | if x < 0.0 { 8 } else { 0 };
                            code(pair[0]) | (code(pair[1]) << 4)
                        }));
                    }
                } else {
                    for block in row_values.as_chunks::<32>().0 {
                        out.push(124 + (block[0].abs() * 6.0) as u8);
                        out.extend(block.iter().map(|x| {
                            ((x.abs() * 120.0) as u8 & 0x7E) | if *x < 0.0 { 0x80 } else { 0 }
                        }));
                    }
                }
                out
            })
            .collect()
    };
    let Some(device) = device()? else {
        return Ok(());
    };
    for kind in [Kind::Q8, Kind::Nv4, Kind::Mx8, Kind::Iq4Nl, Kind::Q5K]
        .into_iter()
        .chain(SMALL_IQ)
    {
        let width = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
            1280
        } else {
            1152
        };
        let values = samples(31, rows * width);
        let input = samples(37, batch * width);
        let raw = match kind {
            Kind::Q8 => q8_expert_bytes(&values),
            Kind::Iq4Nl => iq4_nl_bytes(&values),
            Kind::Q5K => k_dense_bytes(width, rows, 176, &[0, 2]),
            _ => small_iq_bytes(kind, &values).unwrap_or_else(|| bytes_of(kind, width, &values)),
        };
        let (tensor, bytes, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
        let expected = input
            .chunks_exact(width)
            .map(|token| tensor.matvec(&bytes, token))
            .collect::<Result<Vec<_>>>()?;
        let all = device.stream.clone_htod(&input)?;
        let batched =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, false))?)?;
        let weights = tensor.values(&bytes)?;
        for (token, (row, expected)) in input
            .chunks_exact(width)
            .zip(batched.chunks_exact(rows).zip(&expected))
        {
            for ((&actual, &expected), weights) in
                row.iter().zip(expected).zip(weights.chunks_exact(width))
            {
                let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                assert!(
                    (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                    "{kind:?}: {actual} vs {expected} (sum of |terms| {scale})"
                );
            }
        }
        for (token, row) in input.chunks_exact(width).zip(batched.chunks_exact(rows)) {
            let single = device.stream.clone_htod(token)?;
            let decoded = device
                .stream
                .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?;
            assert_eq!(
                decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{kind:?}: decode and prefill rows must match bit for bit"
            );
        }
        for shared_input in [false, true] {
            check_grouped_expert(
                &device,
                kind,
                &matrix,
                (1, false, shared_input),
                &input[..width],
                &batched[..rows],
            )?;
        }
        check_grouped_expert(
            &device,
            kind,
            &matrix,
            (batch as u32, false, false),
            &input,
            &batched,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn tiled_projections_match_cpu() -> Result<()> {
    let width = 1152;
    let rows = 70;
    let batch = 70;
    let values = samples(41, rows * width);
    let q8 = q8_expert_bytes(&values);
    let native = |kind: Kind, width: usize, values: &[f32]| -> Vec<u8> {
        values
            .chunks_exact(width)
            .enumerate()
            .flat_map(|(row, row_values)| {
                let mut out = Vec::new();
                if matches!(kind, Kind::Nv4) {
                    out.extend((0.5f32 + row as f32 * 0.1).to_le_bytes());
                    for block in row_values.as_chunks::<16>().0 {
                        out.push(0x30 + (block[0].abs() * 15.0) as u8 % 16);
                        out.extend(block.as_chunks::<2>().0.iter().map(|pair| {
                            let code =
                                |x: f32| ((x.abs() * 7.0) as u8 & 7) | if x < 0.0 { 8 } else { 0 };
                            code(pair[0]) | (code(pair[1]) << 4)
                        }));
                    }
                } else {
                    for block in row_values.as_chunks::<32>().0 {
                        out.push(124 + (block[0].abs() * 6.0) as u8);
                        out.extend(block.iter().map(|x| {
                            ((x.abs() * 120.0) as u8 & 0x7E) | if *x < 0.0 { 0x80 } else { 0 }
                        }));
                    }
                }
                out
            })
            .collect()
    };
    let input = samples(43, batch * width);
    let Some(mut device) = device()? else {
        return Ok(());
    };
    device.prefill_activations = PrefillActivations::F32;
    let all = device.stream.clone_htod(&input)?;
    for kind in [Kind::Q8, Kind::Nv4, Kind::Mx8, Kind::Iq4Nl, Kind::Q5K]
        .into_iter()
        .chain(SMALL_IQ)
    {
        let (width, values, input) = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
            let width = 1280;
            (width, samples(41, rows * width), samples(43, batch * width))
        } else {
            (width, values.clone(), input.clone())
        };
        let raw = match kind {
            Kind::Q8 => q8.clone(),
            Kind::Iq4Nl => iq4_nl_bytes(&values),
            Kind::Q5K => k_dense_bytes(width, rows, 176, &[0, 2]),
            _ => small_iq_bytes(kind, &values).unwrap_or_else(|| native(kind, width, &values)),
        };
        let (tensor, bytes, matrix) = expert_fixture(&device, kind, (width, rows), raw)?;
        let all = device.stream.clone_htod(&input)?;
        let tiled =
            device
                .stream
                .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, true))?)?;
        if matches!(kind, Kind::Q8) {
            let grouped = device.mats(&[&matrix, &matrix], &all, (batch as u32, true))?;
            for output in &grouped {
                let output = device.stream.clone_dtoh(output)?;
                assert!(
                    output
                        .iter()
                        .zip(&tiled)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kind:?}: grouped and single tiled launches must match"
                );
            }
        }
        let weights = tensor.values(&bytes)?;
        for (token, row) in input.chunks_exact(width).zip(tiled.chunks_exact(rows)) {
            let expected = tensor.matvec(&bytes, token)?;
            for ((&actual, &expected), weights) in
                row.iter().zip(&expected).zip(weights.chunks_exact(width))
            {
                let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
                assert!(
                    (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                    "{kind:?}: {actual} vs {expected} (sum of |terms| {scale})"
                );
            }
        }
        check_grouped_expert(
            &device,
            kind,
            &matrix,
            (batch as u32, true, false),
            &input,
            &tiled,
        )?;
        if is_small_iq(kind) || matches!(kind, Kind::Iq4Nl | Kind::Q5K) {
            device.prefill_activations = PrefillActivations::Q8;
            let reference = if is_small_iq(kind) || matches!(kind, Kind::Q5K) {
                let (pointer, _) = matrix.data.device_ptr(&device.stream);
                let tasks = device.stream.clone_htod(&[pointer, (batch as u64) << 32])?;
                let mut out = device.buffer(tiled.len())?;
                device.experts(
                    matrix.kind,
                    &tasks.as_view(),
                    &all.as_view(),
                    &mut out,
                    (matrix.width, matrix.rows),
                    (batch as u32, 1),
                    (true, false),
                )?;
                device.stream.clone_dtoh(&out)?
            } else {
                tiled
            };
            check_grouped_expert(
                &device,
                kind,
                &matrix,
                (batch as u32, true, false),
                &input,
                &reference,
            )?;
            device.prefill_activations = PrefillActivations::F32;
        }
    }
    let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
    let matrix = device.attention_matrix(&q8, tensor, AttentionFormat::Q5)?;
    assert_eq!(matrix.kind, KIND_Q5_REPACKED);
    let tiled = device
        .stream
        .clone_dtoh(&device.mat(&matrix, &all, (batch as u32, true))?)?;
    let weights = ggml_q5_values(&q8);
    for (token, row) in input.chunks_exact(width).zip(tiled.chunks_exact(rows)) {
        for (&actual, weights) in row.iter().zip(weights.chunks_exact(width)) {
            let expected = dot(weights, token);
            let scale: f32 = weights.iter().zip(token).map(|(w, x)| (w * x).abs()).sum();
            assert!(
                (actual - expected).abs() <= 1e-6 * scale.max(1.0),
                "Q5_0: {actual} vs {expected} (sum of |terms| {scale})"
            );
        }
    }
    for output in device.mats(&[&matrix, &matrix], &all, (batch as u32, true))? {
        let output = device.stream.clone_dtoh(&output)?;
        assert!(
            output
                .iter()
                .map(|x| x.to_bits())
                .eq(tiled.iter().map(|x| x.to_bits()))
        );
    }
    Ok(())
}

#[test]
fn ggml_nvfp4_repacks_like_checkpoint_nvfp4() -> Result<()> {
    let (width, rows, factor) = (128, 5, 0.61f32);
    let mut nv4 = Vec::new();
    for row in 0..rows {
        nv4.extend(factor.to_le_bytes());
        for block in 0..width / 16 {
            nv4.push(0x30 + ((row + block) % 16) as u8);
            nv4.extend((0..8).map(|byte| ((row * 37 + block * 11 + byte * 5) % 256) as u8));
        }
    }
    let ggml = crate::tensor::nv4_rows_to_ggml(&nv4, width);
    let mut expected = vec![0; nv4.len()];
    repack_expert(Kind::Nv4, &nv4, (width, rows), &mut expected, 1.0)?;
    let mut actual = vec![0; repacked_len(Kind::GgmlNv4, ggml.len(), rows)];
    repack_expert(Kind::GgmlNv4, &ggml, (width, rows), &mut actual, factor)?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn nv4_factor_plane_is_word_aligned() -> Result<()> {
    let (width, rows) = (96, 67);
    let row_bytes = 4 + width / 16 * 9;
    let raw: Vec<u8> = (0..rows)
        .flat_map(|row| {
            let factor = (0.5f32 + row as f32).to_le_bytes();
            factor
                .into_iter()
                .chain((0..row_bytes - 4).map(move |byte| (row * 31 + byte) as u8))
        })
        .collect();
    let planes = rows * (width / 2 + width / 16);
    assert_eq!(planes % 4, 2);
    let mut packed = vec![0; repacked_len(Kind::Nv4, raw.len(), rows)];
    assert_eq!(packed.len(), planes.next_multiple_of(4) + rows * 4);
    repack_expert(Kind::Nv4, &raw, (width, rows), &mut packed, 1.0)?;
    let factors = planes.next_multiple_of(4);
    assert_eq!(packed.len() - factors, rows * 4);
    for row in 0..rows {
        let expected = f32::from_le_bytes(raw[row * row_bytes..][..4].try_into()?);
        let actual = f32::from_le_bytes(packed[factors + row * 4..][..4].try_into()?);
        assert_eq!(actual.to_bits(), expected.to_bits(), "row {row}");
    }
    Ok(())
}

fn k_dense_bytes(
    width: usize,
    rows: usize,
    block_bytes: usize,
    scale_offsets: &[usize],
) -> Vec<u8> {
    let mut bytes: Vec<_> = samples(49, rows * (width / 256) * block_bytes)
        .into_iter()
        .map(|x| ((x + 1.0) * 128.0) as u8)
        .collect();
    for block in bytes.chunks_exact_mut(block_bytes) {
        for &offset in scale_offsets {
            let sample = i16::from_le_bytes([block[offset], block[offset + 1]]);
            let scale = f16::from_f32(f32::from(sample) * 2.0f32.powi(-28));
            block[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    bytes
}

fn check_k_dense(kind: Kind, block_bytes: usize, scale_offsets: &[usize]) -> Result<()> {
    let Some(mut device) = device()? else {
        return Ok(());
    };
    let (width, rows, batch) = (512, 69, 67);
    let bytes = k_dense_bytes(width, rows, block_bytes, scale_offsets);
    let tensor = Tensor::new(kind, &[width, rows], 0)?;
    let matrix = device.matrix(&bytes, tensor)?;
    assert_eq!(matrix.data.len(), bytes.len());
    let input = samples(51, batch * width);
    let gpu = device.stream.clone_htod(&input)?;
    let expected = input
        .chunks_exact(width)
        .map(|token| tensor.matvec(&bytes, token))
        .collect::<Result<Vec<_>>>()?
        .concat();

    let single = device.stream.clone_htod(&input[..width])?;
    let projected = device.mat(&matrix, &single, (1, false))?;
    near(&device.stream.clone_dtoh(&projected)?, &expected[..rows]);
    let projected = device.mat(&matrix, &gpu, (batch as u32, false))?;
    near(&device.stream.clone_dtoh(&projected)?, &expected);

    let cap = 0.75;
    let prefix = rows - 5;
    let projected = device.project(&matrix, &gpu, (batch as u32, false), prefix as u32, cap)?;
    let capped: Vec<_> = expected
        .chunks_exact(rows)
        .flat_map(|row| row[..prefix].iter().map(|x| cap * (x / cap).tanh()))
        .collect();
    near(&device.stream.clone_dtoh(&projected)?, &capped);

    let split = 31;
    let first = Tensor::new(kind, &[width, split], 0)?;
    let second = Tensor::new(kind, &[width, rows - split], split * bytes.len() / rows)?;
    let stacked = device.stacked(&bytes, first, second)?;
    device.prefill_activations = PrefillActivations::F32;
    let projected = device.mat(&stacked, &gpu, (batch as u32, true))?;
    near(&device.stream.clone_dtoh(&projected)?, &expected);

    let embedding = device.matrix_raw(&bytes, tensor)?;
    let ids: Vec<_> = (0..rows).rev().collect();
    let gathered = device.gather(&embedding, &ids)?;
    let gathered = device.stream.clone_dtoh(&gathered)?;
    for (&id, actual) in ids.iter().zip(gathered.chunks_exact(width)) {
        let expected = tensor.row(&bytes, id)?;
        assert!(
            actual
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())),
            "{kind:?} embedding row {id} differs from CPU decoding"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn q4_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
    check_k_dense(Kind::Q4K, 144, &[0, 2])
}

#[test]
#[ignore = "requires a CUDA device"]
fn q5_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
    check_k_dense(Kind::Q5K, 176, &[0, 2])
}

#[test]
#[ignore = "requires a CUDA device"]
fn q6_k_dense_projections_and_embedding_match_cpu() -> Result<()> {
    check_k_dense(Kind::Q6K, 210, &[208])
}

#[test]
fn q8_embedding_matvec_matbatch_and_avx2() -> Result<()> {
    let width = 96;
    let rows = 11;
    let bytes: Vec<_> = samples(17, rows * width)
        .as_chunks::<32>()
        .0
        .iter()
        .flat_map(|block| {
            let scale = f16::from_f32(block[0] * 0.01);
            scale
                .to_le_bytes()
                .into_iter()
                .chain(block.iter().map(|x| (x * 127.0) as i8 as u8))
        })
        .collect();
    let tensor = Tensor::new(Kind::Q8, &[width, rows], 0)?;
    let input = samples(19, 5 * width);
    let expected = input
        .chunks_exact(width)
        .map(|token| tensor.matvec(&bytes, token))
        .collect::<Result<Vec<_>>>()?;
    for (token, expected) in input.chunks_exact(width).zip(&expected) {
        let projector = tensor.expert_rows(&bytes)?;
        let actual = projector
            .rows(0..rows)?
            .map(|row| {
                let mut value = [0.0];
                projector.dot(row, &[token], &mut value, 1.0);
                value[0]
            })
            .collect::<Vec<_>>();
        near(&actual, expected);
    }
    let Some(device) = device()? else {
        return Ok(());
    };
    let matrix = device.matrix(&bytes, tensor)?;
    let embedding = device.gather(&matrix, &[4, 0, 10])?;
    let gathered = [4, 0, 10]
        .into_iter()
        .map(|id| tensor.row(&bytes, id))
        .collect::<Result<Vec<_>>>()?
        .concat();
    near(&device.stream.clone_dtoh(&embedding)?, &gathered);
    let single = device.stream.clone_htod(&input[..width])?;
    near(
        &device
            .stream
            .clone_dtoh(&device.mat(&matrix, &single, (1, false))?)?,
        &expected[0],
    );
    let batch = device.stream.clone_htod(&input)?;
    let cap = 3.0;
    let actual = device.project(&matrix, &batch, (5, false), rows as u32, cap)?;
    let capped: Vec<_> = expected
        .into_iter()
        .flatten()
        .map(|x| cap * (x / cap).tanh())
        .collect();
    near(&device.stream.clone_dtoh(&actual)?, &capped);
    for (kind, bytes) in [
        (
            Kind::F16,
            samples(20, 37 * rows)
                .into_iter()
                .flat_map(|x| f16::from_f32(x).to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            Kind::BF16,
            samples(20, 37 * rows)
                .into_iter()
                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                .collect(),
        ),
    ] {
        let tensor = Tensor::new(kind, &[37, rows], 0)?;
        let matrix = device.matrix(&bytes, tensor)?;
        let token = &input[..37];
        let gpu = device.stream.clone_htod(token)?;
        near(
            &device
                .stream
                .clone_dtoh(&device.mat(&matrix, &gpu, (1, false))?)?,
            &tensor.matvec(&bytes, token)?,
        );
    }
    Ok(())
}

#[test]
fn normalization_attnres_controller_and_pointwise() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let width = 37;
    let batch = 3;
    let dest = samples(21, width * batch);
    let message = samples(22, width * batch);
    let weight = samples(23, width);
    let dest_gpu = Arc::new(device.stream.clone_htod(&dest)?);
    let message_gpu = Arc::new(device.stream.clone_htod(&message)?);
    let weight_gpu = device.stream.clone_htod(&weight)?;
    let shape = (width as u32, batch as u32);
    let normalize = device.norm(&dest_gpu, Some(&weight_gpu), shape, MIX_EPSILON)?;
    let expected: Vec<_> = dest
        .chunks_exact(width)
        .flat_map(|token| rms(token).into_iter().zip(&weight).map(|(x, w)| x * w))
        .collect();
    near(&device.stream.clone_dtoh(&normalize)?, &expected);
    let limit = 1.2;
    let clipped = device.normalize(
        &dest_gpu,
        Some(&weight_gpu),
        shape,
        (MIX_EPSILON, limit),
        (2.0, 0.5, 2),
    )?;
    let expected: Vec<_> = dest
        .chunks_exact(width)
        .enumerate()
        .flat_map(|(index, token)| {
            let scaled: Vec<_> = token.iter().zip(&weight).map(|(x, w)| x * w).collect();
            let factor = (limit / (dot(&scaled, &scaled).sqrt() + MIX_EPSILON)).min(1.0);
            let tau = 1.0 + 0.5 * ((3 + index) as f32 / 2.0).ln();
            scaled.into_iter().map(move |x| x * factor * tau)
        })
        .collect();
    near(&device.stream.clone_dtoh(&clipped)?, &expected);
    let packed = device.pack(std::slice::from_ref(&message_gpu), dest.len())?;
    let sources = Sources {
        stack: &packed,
        blocks: 1,
        partial: Some(&dest_gpu),
    };
    let mix = device.mix(sources, (&weight_gpu, 0), shape.0, shape.1)?;
    let expected: Vec<_> = dest
        .chunks_exact(width)
        .zip(message.chunks_exact(width))
        .flat_map(|(d, m)| {
            let d = rms(d);
            let m = rms(m);
            let left = dot(&weight, &m) / (width as f32).sqrt();
            let right = dot(&weight, &d) / (width as f32).sqrt();
            let w = sigmoid(left - right);
            m.into_iter()
                .zip(d)
                .map(move |(m, d)| w * m + (1.0 - w) * d)
        })
        .collect();
    near(&device.stream.clone_dtoh(&mix)?, &expected);
    let matrices = [
        samples(24, width * 2 * 5),
        samples(25, 5 * width),
        samples(26, 5 * width),
    ];
    let matrix = |values: &[f32], dimensions: [usize; 2]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        device.matrix(&bytes, Tensor::new(Kind::F32, &dimensions, 0)?)
    };
    let [down, gain, forget] = &matrices;
    let bytes: Vec<_> = [gain.as_slice(), forget.as_slice()]
        .concat()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let tensor = |offset| Tensor::new(Kind::F32, &[5, width], offset);
    let controller = Controller {
        down: matrix(down, [2 * width, 5])?,
        gain_forget: device.stacked(&bytes, tensor(0)?, tensor(5 * width * 4)?)?,
    };
    let blended = device.control(&dest_gpu, &message_gpu, &controller, shape.1)?;
    let mut expected = Vec::new();
    for (d, m) in dest.chunks_exact(width).zip(message.chunks_exact(width)) {
        let pair = [rms(d), rms(m)].concat();
        let hidden: Vec<_> = down
            .chunks_exact(width * 2)
            .map(|row| dot(row, &pair))
            .collect();
        for (((d, m), g), f) in d
            .iter()
            .zip(m)
            .zip(gain.as_chunks::<5>().0)
            .zip(forget.as_chunks::<5>().0)
        {
            expected.push(d - dot(f, &hidden).tanh() * d + dot(g, &hidden).tanh() * m);
        }
    }
    near(&device.stream.clone_dtoh(&blended)?, &expected);
    for gate in [false, true] {
        let result = device.pointwise(&dest_gpu, &message_gpu, gate)?;
        let expected: Vec<_> = dest
            .iter()
            .zip(&message)
            .map(|(d, m)| if gate { d * sigmoid(*m) } else { d + m })
            .collect();
        near(&device.stream.clone_dtoh(&result)?, &expected);
    }
    Ok(())
}

#[test]
fn convolution_state_wraps_across_chunks() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let channels = 12;
    let kernel = 4;
    let head = 6;
    let count = 11;
    let input = samples(30, channels * count);
    let taps = samples(31, channels * kernel);
    let dynamic = samples(32, channels / head * kernel * count);
    let taps_gpu = device.stream.clone_htod(&taps)?;
    for dynamic_enabled in [true, false] {
        let mut history = device.stream.alloc_zeros::<f32>((kernel - 1) * channels)?;
        let scale = (((if dynamic_enabled { 2 } else { 1 }) * kernel + 1) as f32)
            .sqrt()
            .recip();
        let mut position = 0;
        for batch in [2, 8, 1] {
            let rows = position..position + batch;
            let input_gpu = device
                .stream
                .clone_htod(&input[rows.start * channels..rows.end * channels])?;
            let stride = channels / head * kernel;
            let dynamic_gpu = device
                .stream
                .clone_htod(&dynamic[rows.start * stride..rows.end * stride])?;
            let result = device.conv(
                &input_gpu,
                &taps_gpu,
                &mut history,
                dynamic_enabled.then_some((&dynamic_gpu, head as u32)),
                Chunk {
                    position: position as u32,
                    batch: batch as u32,
                    keep_history: true,
                },
                kernel as u32,
            )?;
            let mut expected = Vec::new();
            for token in rows {
                for channel in 0..channels {
                    let at = |lag| {
                        token
                            .checked_sub(lag)
                            .map(|pos| input[pos * channels + channel])
                            .unwrap_or(0.0)
                    };
                    let mut sum = 0.0;
                    for tap in 0..kernel {
                        sum += at(kernel - 1 - tap) * taps[channel * kernel + tap];
                    }
                    if dynamic_enabled {
                        for lag in 0..kernel {
                            sum +=
                                at(lag) * dynamic[token * stride + (channel / head) * kernel + lag];
                        }
                    }
                    expected.push((at(0) + sum) * scale);
                }
            }
            near(&device.stream.clone_dtoh(&result)?, &expected);
            position += batch;
        }
    }
    Ok(())
}

#[test]
fn attention_has_gqa_sinks_bias_extent_and_causal_ring() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    check_attention(&device, (12, 6, 2, 9, 13, 39, 37), 3, 42, KV_PAGE, false)?;
    check_attention(&device, (128, 6, 2, 9, 13, 43, 37), 7, 42, KV_PAGE, false)?;
    check_attention(&device, (128, 6, 2, 9, 13, 64, 64), 5, 3, KV_PAGE, false)?;
    check_attention(&device, (128, 6, 2, 16, 13, 43, 31), 13, 42, KV_PAGE, false)?;
    check_attention(&device, (128, 6, 2, 16, 13, 64, 64), 11, 3, KV_PAGE, false)?;
    check_attention(
        &device,
        (128, 24, 8, 16, 40, 140, 120),
        21,
        150,
        KV_PAGE,
        false,
    )
}

#[test]
fn paged_attention_matches_fp64_across_page_boundary() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    for (page_rows, boundary) in [(KV_PAGE, KV_PAGE), (32, 3 * 32)] {
        let capacity = boundary + 16;
        let shape = (128, 3, 1, 16, 40, capacity, capacity);
        check_attention(&device, shape, 1, boundary + 2, page_rows, false)?;
        check_attention(&device, shape, 7, boundary - 3, page_rows, false)?;
        check_attention(&device, shape, 13, boundary - 9, page_rows, false)?;
        check_attention(
            &device,
            (32, 3, 1, 9, 40, capacity, capacity),
            9,
            boundary - 3,
            page_rows,
            false,
        )?;
    }
    Ok(())
}

#[test]
fn paged_attention_repeats_bit_for_bit() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let boundary = KV_PAGE;
    let capacity = boundary + 4;
    check_attention(
        &device,
        (128, 3, 1, 16, 40, capacity, capacity),
        1,
        boundary + 2,
        KV_PAGE,
        true,
    )
}

#[test]
#[ignore = "requires a CUDA device"]
fn q6_attention_matches_fp64() -> Result<()> {
    let device = Device::new(0)?;
    let width = KvFormat::Q6_HEAD_WIDTH;
    for (rel_width, batch, position) in [(40, 3, 31), (16, 5, 34), (16, 13, 29)] {
        check_attention_formats(
            &device,
            (width, 6, 2, rel_width, 19, 64, 64),
            batch,
            position,
            32,
            false,
            &[KvFormat::Q6],
        )?;
    }
    Ok(())
}

fn check_attention(
    device: &Device,
    shape: (usize, usize, usize, usize, usize, usize, usize),
    batch: usize,
    position: usize,
    page_rows: usize,
    repeat: bool,
) -> Result<()> {
    let (width, _, kv_heads, ..) = shape;
    let formats = [KvFormat::F32, KvFormat::F16, KvFormat::Q8];
    let count = if (width * kv_heads).is_multiple_of(KvFormat::Q8_BLOCK) {
        3
    } else {
        2
    };
    check_attention_formats(
        device,
        shape,
        batch,
        position,
        page_rows,
        repeat,
        &formats[..count],
    )
}

fn check_attention_formats(
    device: &Device,
    (width, heads, kv_heads, rel_width, extent, capacity, window): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    batch: usize,
    position: usize,
    page_rows: usize,
    repeat: bool,
    formats: &[KvFormat],
) -> Result<()> {
    let width_kv = width * kv_heads;
    let query = samples(40, width * heads * batch);
    let relative = samples(41, rel_width * heads * batch);
    let sinks = samples(42, heads * batch);
    let table = samples(43, rel_width * extent);
    let keys = samples(44, width_kv * (position + batch));
    let values = samples(45, width_kv * (position + batch));
    let stream = &device.stream;
    let total = position + batch;
    let chunks = [
        (0, total.min(capacity)),
        (capacity, total.saturating_sub(capacity)),
    ];
    let q = stream.clone_htod(&query)?;
    let relative_gpu = stream.clone_htod(&relative)?;
    let sinks_gpu = stream.clone_htod(&sinks)?;
    let table_gpu = stream.clone_htod(&table)?;
    let [
        channel_count,
        head_count,
        kv_count,
        bias_width,
        bias_extent,
        win,
        pos,
    ] = [width, heads, kv_heads, rel_width, extent, window, position].map(|x| x as u32);
    let mut outputs = Vec::new();
    let sliding = capacity != window;
    let page_rows = if sliding { capacity } else { page_rows };
    for &format in formats {
        let pages = page_count(total.min(capacity), page_rows);
        let kv = if format == KvFormat::Q6 {
            rotated_pages(device, format, width, kv_heads, capacity, page_rows, pages)?
        } else {
            KvPages::new(device, format, width_kv, capacity, page_rows, pages)?
        };
        for &(offset, batch) in chunks.iter().filter(|&&(_, batch)| batch > 0) {
            let range = offset * width_kv..(offset + batch) * width_kv;
            let k = stream.clone_htod(&keys[range.clone()])?;
            let v = stream.clone_htod(&values[range])?;
            device.append_kv(&k, &v, &kv, (offset as u32, batch as u32))?;
        }
        let rotated = (format == KvFormat::Q6)
            .then(|| device.rotate_q4(&q, &kv, head_count, batch as u32))
            .transpose()?;
        let q = rotated.as_ref().unwrap_or(&q);
        let run = || -> Result<Vec<f32>> {
            let out = device.attend(
                [q, &relative_gpu, &sinks_gpu, &table_gpu],
                &kv,
                [
                    channel_count,
                    head_count,
                    kv_count,
                    bias_width,
                    bias_extent,
                    win,
                ],
                (pos, batch as u32, sliding),
            )?;
            Ok(stream.clone_dtoh(&out)?)
        };
        let out = run()?;
        if repeat {
            let again = run()?;
            assert!(
                out.iter()
                    .zip(&again)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        outputs.push(out);
    }
    let dot64 = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    let reference = |query: &[f32], keys: &[f32], values: &[f32]| {
        let mut expected = Vec::new();
        for token in 0..batch {
            for head in 0..heads {
                let row = token * heads + head;
                let q = &query[row * width..(row + 1) * width];
                let rel = &relative[row * rel_width..(row + 1) * rel_width];
                let kv_at = |distance| {
                    (position + token - distance) * width_kv + (head / (heads / kv_heads)) * width
                };
                let scores: Vec<_> = (0..window.min(position + token + 1))
                    .map(|distance| {
                        let kv = kv_at(distance);
                        let bias = if distance < extent {
                            dot64(
                                rel,
                                &table[distance * rel_width..(distance + 1) * rel_width],
                            )
                        } else {
                            0.0
                        };
                        dot64(q, &keys[kv..kv + width]) / (width as f64).sqrt() + bias
                            - f64::from(sinks[row])
                    })
                    .collect();
                let max = scores.iter().copied().fold(0.0, f64::max);
                let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                let total = (-max).exp() + weights.iter().sum::<f64>();
                for channel in 0..width {
                    expected.push(
                        weights
                            .iter()
                            .enumerate()
                            .map(|(distance, weight)| {
                                weight / total * f64::from(values[kv_at(distance) + channel])
                            })
                            .sum(),
                    );
                }
            }
        }
        expected
    };
    let assert_relative = |format: KvFormat, actual: &[f32], expected: &[f64]| {
        assert_eq!(actual.len(), expected.len());
        for (row, (actual, expected)) in actual
            .chunks_exact(width)
            .zip(expected.chunks_exact(width))
            .enumerate()
        {
            let error = actual
                .iter()
                .zip(expected)
                .map(|(&actual, &expected)| (f64::from(actual) - expected).powi(2))
                .sum::<f64>();
            let norm = expected.iter().map(|value| value.powi(2)).sum::<f64>();
            let relative_l2 = (error / norm).sqrt();
            assert!(
                relative_l2 < 1e-5,
                "{format:?}, batch {batch} at {position}, window {window}, row {row}: relative L2 error {relative_l2}"
            );
        }
    };
    for (&format, actual) in formats.iter().zip(&outputs) {
        match format {
            KvFormat::F32 => assert_relative(format, actual, &reference(&query, &keys, &values)),
            KvFormat::F16 => near_half(actual, &outputs[0]),
            KvFormat::Q8 => assert_relative(
                format,
                actual,
                &reference(&query, &q8_round_trip(&keys), &q8_round_trip(&values)),
            ),
            KvFormat::Q6 => assert_relative(
                format,
                actual,
                &reference(
                    &rotated_reference(&query, width),
                    &q6_reference(&keys).2,
                    &q6_reference(&values).2,
                ),
            ),
            KvFormat::Q4 => bail!("no Q4 attention reference in this test"),
        }
    }
    Ok(())
}

#[test]
fn split_attention_matches_attend_across_gqa_group() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    check_split_attention(&device, (128, 6, 2, 16, 13, 40, 31), 1, 42, 3)?;
    check_split_attention(&device, (128, 12, 4, 16, 20, 64, 64), 4, 60, 3)?;
    check_split_attention(&device, (128, 24, 8, 16, 40, 140, 120), 4, 137, 7)?;
    Ok(())
}

fn check_split_attention(
    device: &Device,
    (width, heads, kv_heads, rel_width, extent, capacity, window): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    batch: usize,
    position: usize,
    split: usize,
) -> Result<()> {
    assert_eq!(heads % kv_heads, 0);
    let width_kv = width * kv_heads;
    let query = samples(50, width * heads * batch);
    let relative = samples(51, rel_width * heads * batch);
    let sinks = samples(52, heads * batch);
    let table = samples(53, rel_width * extent);
    let keys = samples(54, width_kv * (position + batch));
    let values = samples(55, width_kv * (position + batch));
    let stream = &device.stream;
    let total = position + batch;
    let chunks = [
        (0, total.min(capacity)),
        (capacity, total.saturating_sub(capacity)),
    ];
    let q_gpu = stream.clone_htod(&query)?;
    let relative_gpu = stream.clone_htod(&relative)?;
    let sinks_gpu = stream.clone_htod(&sinks)?;
    let table_gpu = stream.clone_htod(&table)?;
    let [
        channel_width,
        head_count,
        kv_count,
        bias_width,
        bias_extent,
        win,
        pos,
    ] = [width, heads, kv_heads, rel_width, extent, window, position].map(|x| x as u32);
    let first_block = (position + 1).saturating_sub(window) / split;
    let splits = total.div_ceil(split) - first_block;
    let state_len = batch * heads * splits * (width + 2);
    let split = split as u32;
    let splits = splits as u32;
    let first_block = first_block as u32;
    let pages = 1u32;
    let block = LaunchConfig {
        grid_dim: (head_count, batch as u32, splits),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let split_block = LaunchConfig {
        grid_dim: (kv_count, batch as u32, splits),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut plain = Vec::new();
    let mut split_out = Vec::new();
    for format in [KvFormat::F32, KvFormat::F16, KvFormat::Q8] {
        let kv = KvPages::new(device, format, width_kv, capacity, capacity, 1)?;
        for &(offset, batch) in chunks.iter().filter(|&&(_, batch)| batch > 0) {
            let range = offset * width_kv..(offset + batch) * width_kv;
            let k = stream.clone_htod(&keys[range.clone()])?;
            let v = stream.clone_htod(&values[range])?;
            device.append_kv(&k, &v, &kv, (offset as u32, batch as u32))?;
        }
        let mut reference = device.buffer::<f32>(state_len)?;
        let mut candidate = device.buffer::<f32>(state_len)?;
        let mut reference_page = device.buffer::<f32>(batch * heads * (width + 2))?;
        let mut candidate_page = device.buffer::<f32>(batch * heads * (width + 2))?;
        let mut reference_out = device.buffer::<f32>(width * heads * batch)?;
        let mut candidate_out = device.buffer::<f32>(width * heads * batch)?;
        launch_kv!(
            device,
            [attend, attend_f16, attend_q8],
            block,
            [&q_gpu, &relative_gpu, &sinks_gpu, &table_gpu],
            &kv,
            [
                &mut reference,
                &channel_width,
                &head_count,
                &kv_count,
                &bias_width,
                &bias_extent,
                &win,
                &pos,
                &split,
                &first_block,
            ]
        );
        launch_kv!(
            device,
            [attend_split, attend_split_f16, attend_split_q8],
            split_block,
            [&q_gpu, &relative_gpu, &sinks_gpu, &table_gpu],
            &kv,
            [
                &mut candidate,
                &channel_width,
                &head_count,
                &kv_count,
                &bias_width,
                &bias_extent,
                &win,
                &pos,
                &split,
                &first_block,
            ]
        );
        let page_grid = grid(head_count, batch as u32, splits * 4);
        launch!(
            device,
            attend_page,
            page_grid,
            &reference,
            &mut reference_page,
            &channel_width,
            &head_count,
            &splits,
            &splits,
            &kv.index_address
        );
        launch!(
            device,
            attend_page,
            page_grid,
            &candidate,
            &mut candidate_page,
            &channel_width,
            &head_count,
            &splits,
            &splits,
            &kv.index_address
        );
        launch!(
            device,
            attend_merge,
            grid(head_count, batch as u32, 0),
            &reference_page,
            &mut reference_out,
            &channel_width,
            &head_count,
            &pages
        );
        launch!(
            device,
            attend_merge,
            grid(head_count, batch as u32, 0),
            &candidate_page,
            &mut candidate_out,
            &channel_width,
            &head_count,
            &pages
        );
        plain.push(stream.clone_dtoh(&reference_out)?);
        split_out.push(stream.clone_dtoh(&candidate_out)?);
    }
    near(&split_out[0], &plain[0]);
    near_half(&plain[1], &plain[0]);
    near_half(&split_out[1], &plain[0]);
    near(&split_out[2], &plain[2]);
    Ok(())
}

#[test]
fn router_uses_forced_rank_order_and_unbiased_weights() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (experts, top, batch) = (19, 8, 3);
    let mut logits = samples(47, experts * batch);
    let mut bias = samples(48, experts);
    logits[0] = 0.0;
    logits[1] = 0.0;
    bias[0] = 2.0;
    bias[1] = 2.0;
    let forced: Vec<_> = (0..batch * top)
        .map(|i| (experts - 1 - i % top) as u32)
        .collect();
    let stream = &device.stream;
    let logits_gpu = stream.clone_htod(&logits)?;
    let bias_gpu = stream.clone_htod(&bias)?;
    let forced_gpu = stream.clone_htod(&forced)?;
    for pin in [true, false] {
        let (ids, weights) = device.routes(
            &logits_gpu,
            Some(&bias_gpu),
            pin.then_some(&forced_gpu),
            (experts as u32, top as u32, batch as u32),
            8.0,
        )?;
        let probabilities = stream.clone_dtoh(&weights)?;
        let ids = stream.clone_dtoh(&ids)?;
        let mut expected_ids = Vec::new();
        let mut expected_weights = Vec::new();
        for (token, logits) in logits.chunks_exact(experts).enumerate() {
            let probs: Vec<_> = logits.iter().copied().map(sigmoid).collect();
            let scores: Vec<_> = probs.iter().zip(&bias).map(|(p, bias)| p + bias).collect();
            let mut rank: Vec<_> = (0..experts).collect();
            rank.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            if pin {
                rank = forced[token * top..(token + 1) * top]
                    .iter()
                    .map(|&id| id as usize)
                    .collect();
            }
            rank.truncate(top);
            let sum = rank.iter().map(|&id| probs[id]).sum::<f32>() + 1e-20;
            expected_weights.extend(rank.iter().map(|&id| probs[id] / sum * 8.0));
            expected_ids.extend(rank.into_iter().map(|id| id as u32));
        }
        assert_eq!(ids, expected_ids);
        near(&probabilities, &expected_weights);
    }
    Ok(())
}

#[test]
fn router_picks_distinct_valid_experts_with_nan_scores() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (experts, top, batch) = (19, 8, 2);
    let mut logits = samples(49, experts * batch);
    for index in [2, 5, 11, experts + 3, experts + 4] {
        logits[index] = f32::NAN;
    }
    for logit in logits.iter_mut().take(experts) {
        *logit = f32::NAN;
    }
    let stream = &device.stream;
    let logits_gpu = stream.clone_htod(&logits)?;
    let (ids, _) = device.routes(
        &logits_gpu,
        None,
        None,
        (experts as u32, top as u32, batch as u32),
        1.0,
    )?;
    let ids = stream.clone_dtoh(&ids)?;
    for token in ids.chunks_exact(top) {
        let mut sorted = token.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), top, "{token:?}");
        assert!(token.iter().all(|&id| (id as usize) < experts), "{token:?}");
    }
    Ok(())
}

#[test]
fn router_total_order_matches_cpu_on_nonfinite_scores() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (experts, top, batch) = (19, 19, 3);
    let nan = f32::from_bits(0xffc00000);
    let mut logits = samples(50, experts * batch);
    for (token, row) in logits.chunks_exact_mut(experts).enumerate() {
        row[0] = nan;
        row[1] = f32::INFINITY;
        row[2] = f32::NEG_INFINITY;
        row[3] = -0.0;
        row[4] = 0.0;
        match token {
            0 => row[5] = nan,
            1 => row[6] = nan,
            _ => row.fill(nan),
        }
    }
    let stream = &device.stream;
    let logits_gpu = stream.clone_htod(&logits)?;
    let (ids, _) = device.routes(
        &logits_gpu,
        None,
        None,
        (experts as u32, top as u32, batch as u32),
        1.0,
    )?;
    let ids = stream.clone_dtoh(&ids)?;
    let mut expected = Vec::new();
    for logits in logits.chunks_exact(experts) {
        let probabilities: Vec<_> = logits.iter().copied().map(sigmoid).collect();
        let mut rank: Vec<_> = (0..experts).collect();
        rank.sort_unstable_by(|&a, &b| {
            probabilities[b]
                .total_cmp(&probabilities[a])
                .then(a.cmp(&b))
        });
        rank.truncate(top);
        expected.extend(rank.into_iter().map(|id| id as u32));
    }
    assert_eq!(ids, expected);
    Ok(())
}

#[test]
fn vision_gemm_odd_tiles() -> Result<()> {
    use super::vision::Matrix;
    use crate::vision::encoder::gelu;

    let Some(device) = device()? else {
        return Ok(());
    };
    let stream = &device.stream;
    let (inner, rows) = (37, 67);
    let weights: Vec<_> = samples(19, inner * rows)
        .into_iter()
        .map(|value| f16::from_f32(value * 0.19))
        .collect();
    let mut packed = vec![0; inner * 96];
    for (row, weights) in weights.chunks_exact(inner).enumerate() {
        for (k, weight) in weights.iter().enumerate() {
            packed[(row / 32 * inner + k) * 32 + row % 32] = weight.to_bits();
        }
    }
    let bias = samples(31, rows);
    for (tokens, with_bias, activation) in [(1, false, false), (7, true, false), (35, true, true)] {
        let matrix = Matrix::from_packed(
            &device,
            &packed,
            (inner, rows),
            with_bias.then_some(bias.as_slice()),
        )?;
        let input = samples(47, tokens * inner);
        let gpu_input = stream.clone_htod(&input)?;
        let mut output = device.buffer(tokens * rows)?;
        matrix.gemm(
            &device,
            &gpu_input.as_view(),
            &mut output.as_view_mut(),
            tokens as u32,
            activation,
        )?;
        let mut expected = Vec::new();
        for input in input.chunks_exact(inner) {
            for (row, weight) in weights.chunks_exact(inner).enumerate() {
                let dot: f32 = input.iter().zip(weight).map(|(&x, w)| x * w.to_f32()).sum();
                expected.push(dot + if with_bias { bias[row] } else { 0.0 });
            }
        }
        if activation {
            gelu(&mut expected);
        }
        near(&stream.clone_dtoh(&output)?, &expected);
    }
    Ok(())
}

#[test]
fn vision_layer_norm_matches_host() -> Result<()> {
    use super::vision::LayerNorm;
    use crate::vision::{NORM_EPSILON, weights::Norm};

    let Some(device) = device()? else {
        return Ok(());
    };
    let (tokens, width) = (5, 259);
    let host_input: Vec<_> = samples(13, tokens * width)
        .into_iter()
        .map(|value| value + 1.0)
        .collect();
    let norm = Norm {
        weight: samples(17, width),
        bias: samples(19, width),
    };
    let stream = &device.stream;
    let input = stream.clone_htod(&host_input)?;
    let mut output = device.buffer(host_input.len())?;
    LayerNorm::upload(&device, &norm)?.apply(
        &device,
        &input,
        &mut output,
        tokens as u32,
        width as u32,
    )?;
    let mut expected = Vec::new();
    for row in host_input.chunks_exact(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / width as f32;
        expected.extend(
            row.iter()
                .zip(&norm.weight)
                .zip(&norm.bias)
                .map(|((&x, &w), &b)| (x - mean) / (variance + NORM_EPSILON).sqrt() * w + b),
        );
    }
    near(&stream.clone_dtoh(&output)?, &expected);
    Ok(())
}

#[test]
fn vision_rope_matches_axial_rotations() -> Result<()> {
    use crate::vision::{HEAD_WIDTH, WIDTH, encoder::rope_cache};

    let Some(device) = device()? else {
        return Ok(());
    };
    let (columns, rows) = (3, 2);
    let elements = (columns * rows + 1) * WIDTH;
    let original = samples(23, elements * 3);
    let rotation: Vec<_> = rope_cache(columns, rows, HEAD_WIDTH)
        .into_iter()
        .flat_map(|(cos, sin)| [cos, sin])
        .collect();
    let stream = &device.stream;
    let mut qkv = stream.clone_htod(&original)?;
    let rotation = stream.clone_htod(&rotation)?;
    device.rotate_vision(&mut qkv, &rotation, elements)?;
    let mut expected = original;
    for plane in expected[..2 * elements].chunks_exact_mut(elements) {
        for (token, channels) in plane.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            let (x, y) = if token == 0 {
                (0, 0)
            } else {
                ((token - 1) % columns + 1, (token - 1) / columns + 1)
            };
            for head in channels.as_chunks_mut::<HEAD_WIDTH>().0 {
                for (axis, position) in head
                    .as_chunks_mut::<{ HEAD_WIDTH / 2 }>()
                    .0
                    .iter_mut()
                    .zip([x, y])
                {
                    for (k, pair) in axis.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let frequency = 10000.0f32.powf(-(k as f32) / (HEAD_WIDTH / 4) as f32);
                        let angle = position as f32 * frequency;
                        let (sin, cos) = angle.sin_cos();
                        let [a, b] = *pair;
                        *pair = [a * cos - b * sin, a * sin + b * cos];
                    }
                }
            }
        }
    }
    near(&stream.clone_dtoh(&qkv)?, &expected);
    Ok(())
}

#[test]
fn vision_attention_matches_full_softmax() -> Result<()> {
    use crate::vision::HEAD_WIDTH;

    let Some(device) = device()? else {
        return Ok(());
    };
    let (tokens, heads) = (37, 2);
    let width = heads * HEAD_WIDTH;
    let elements = tokens * width;
    let input: Vec<_> = samples(43, elements * 3)
        .into_iter()
        .enumerate()
        .map(|(i, value)| if i < 2 * elements { value * 5.0 } else { value })
        .collect();
    let stream = &device.stream;
    let qkv = stream.clone_htod(&input)?;
    let mut output = device.buffer(elements)?;
    device.attend_vision(&qkv, &mut output, tokens as u32, heads as u32)?;
    let (query, rest) = input.split_at(elements);
    let (key, value) = rest.split_at(elements);
    let mut expected = vec![0.0f64; elements];
    for (query, output) in query
        .chunks_exact(width)
        .zip(expected.chunks_exact_mut(width))
    {
        for (head, (query, output)) in query
            .as_chunks::<HEAD_WIDTH>()
            .0
            .iter()
            .zip(output.as_chunks_mut::<HEAD_WIDTH>().0)
            .enumerate()
        {
            let offset = head * HEAD_WIDTH;
            let scores: Vec<_> = key
                .chunks_exact(width)
                .map(|key| {
                    query
                        .iter()
                        .zip(&key[offset..offset + HEAD_WIDTH])
                        .map(|(&q, &k)| f64::from(q) * f64::from(k))
                        .sum::<f64>()
                        / 8.0
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<_> = scores.iter().map(|score| (score - max).exp()).collect();
            let sum = weights.iter().sum::<f64>();
            for (weight, value) in weights.iter().zip(value.chunks_exact(width)) {
                for (output, &value) in output.iter_mut().zip(&value[offset..offset + HEAD_WIDTH]) {
                    *output += weight / sum * f64::from(value);
                }
            }
        }
    }
    near(
        &stream.clone_dtoh(&output)?,
        &expected.into_iter().map(|v| v as f32).collect::<Vec<_>>(),
    );
    Ok(())
}

#[test]
fn vision_init_interpolates_and_inserts_cls() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (columns, rows, source, width) = (4u32, 2u32, 2u32, 19u32);
    let cls = samples(73, width as usize);
    let cls_pos = samples(79, width as usize);
    let positions = samples(83, (source * source * width) as usize);
    let input = samples(89, ((columns * rows + 1) * width) as usize);
    let stream = &device.stream;
    let gpu_cls = stream.clone_htod(&cls)?;
    let gpu_cls_pos = stream.clone_htod(&cls_pos)?;
    let gpu_positions = stream.clone_htod(&positions)?;
    let mut output = stream.clone_htod(&input)?;
    let blocks = (output.len() as u32).div_ceil(THREADS);
    launch!(
        device,
        vision_init,
        grid(blocks, 1, 0),
        &mut output,
        &gpu_cls,
        &gpu_cls_pos,
        &gpu_positions,
        &columns,
        &rows,
        &source,
        &width
    );
    let width = width as usize;
    let mut expected: Vec<_> = cls.iter().zip(cls_pos).map(|(a, b)| a + b).collect();
    for y in 0..rows as usize {
        for (x, mix) in [0.0, 0.25, 0.75, 1.0].into_iter().enumerate() {
            for i in 0..width {
                let left = positions[y * 2 * width + i];
                let right = positions[(y * 2 + 1) * width + i];
                expected
                    .push(input[(1 + y * 4 + x) * width + i] + left * (1.0 - mix) + right * mix);
            }
        }
    }
    near(&stream.clone_dtoh(&output)?, &expected);
    Ok(())
}

#[test]
fn vision_residual_matches_host() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (tokens, width) = (5, 43);
    let hidden = samples(53, tokens * width);
    let update = samples(59, tokens * width);
    let scale = samples(61, width);
    let stream = &device.stream;
    let mut output = stream.clone_htod(&hidden)?;
    device.residual_vision(
        &mut output,
        &stream.clone_htod(&update)?,
        &stream.clone_htod(&scale)?,
    )?;
    let expected: Vec<_> = hidden
        .iter()
        .zip(update)
        .zip(scale.iter().cycle())
        .map(|((&x, update), scale)| x + update * scale)
        .collect();
    near(&stream.clone_dtoh(&output)?, &expected);
    Ok(())
}

#[test]
fn vision_merge_gathers_patches_without_cls() -> Result<()> {
    let Some(device) = device()? else {
        return Ok(());
    };
    let (columns, rows, width) = (6, 4, 17);
    let input = samples(67, (columns * rows + 1) * width);
    let stream = &device.stream;
    let hidden = stream.clone_htod(&input)?;
    let mut output = device.buffer(columns * rows * width)?;
    let elements = output.len();
    device.merge_vision(&hidden, &mut output, elements, columns, width)?;
    let mut expected = Vec::new();
    for top in (0..rows).step_by(2) {
        for left in (0..columns).step_by(2) {
            for y in top..top + 2 {
                let start = (1 + y * columns + left) * width;
                expected.extend_from_slice(&input[start..start + 2 * width]);
            }
        }
    }
    assert_eq!(stream.clone_dtoh(&output)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires compare-output/mmproj"]
fn vision_encode_matches_f16_cpu_oracle() -> Result<()> {
    use super::vision::VisionEncoder;
    use crate::vision::{Projector, RgbImage, preprocess, tokens};
    use std::path::Path;

    let Some(device) = device()? else {
        return Ok(());
    };
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../compare-output/mmproj/mmproj-F16.gguf");
    let projector = Projector::load(path)?;
    let encoder = VisionEncoder::from_device(&projector, device)?;
    let embedding = projector.output_width();
    for (width, height) in [(40, 40), (41, 37), (123, 77), (640, 480)] {
        let pixels = preprocess(&RgbImage {
            width,
            height,
            data: (0..width * height * 3)
                .map(|index| (index.wrapping_mul(37) ^ (index >> 3)) as u8)
                .collect(),
        })?;
        let start = Instant::now();
        let gpu = encoder.encode(&pixels)?;
        let elapsed = start.elapsed();
        let cpu = projector.encode(&pixels);
        let count = tokens(width, height)?;
        assert_eq!(gpu.len(), count * embedding);
        assert_eq!(gpu.len(), cpu.len());
        let worst = gpu
            .chunks_exact(embedding)
            .zip(cpu.chunks_exact(embedding))
            .map(|(gpu, cpu)| {
                let (squared_error, squared_norm) =
                    gpu.iter()
                        .zip(cpu)
                        .fold((0.0, 0.0), |(error, norm), (&a, &b)| {
                            assert!(a.is_finite() && b.is_finite());
                            let (a, b) = (f64::from(a), f64::from(b));
                            (error + (a - b).powi(2), norm + b.powi(2))
                        });
                squared_error.sqrt() / squared_norm.sqrt().max(1e-12)
            })
            .fold(0.0, f64::max);
        eprintln!(
            "{width}x{height}: {count} tokens, {worst:.3e} max relative L2, {elapsed:?} GPU encode, {} resident bytes, {} peak buffer bytes",
            encoder.vram_bytes(),
            encoder.peak_vram_bytes(&pixels)?
        );
        assert!(worst < 1e-4, "{width}x{height}: relative L2 error {worst}");
    }
    let resident = encoder.vram_bytes();
    let planned = super::vision::planned_weight_bytes();
    assert!(resident <= planned && planned - resident <= crate::vision::WIDTH * 4);
    let edge = crate::vision::MAX_TOKENS.isqrt() * 40;
    let cap = preprocess(&RgbImage {
        width: edge,
        height: edge,
        data: vec![0; edge * edge * 3],
    })?;
    assert_eq!(tokens(edge, edge)?, crate::vision::MAX_TOKENS);
    assert_eq!(
        encoder.peak_vram_bytes(&cap)? + planned - resident,
        super::vision::planned_vram_bytes()
    );
    let pixels = preprocess(&RgbImage {
        width: 1,
        height: 1,
        data: vec![1, 2, 3],
    })?;
    let host = encoder.encode(&pixels)?;
    let output = encoder.encode_device(&pixels)?;
    drop(encoder);
    assert_eq!(output.stream().clone_dtoh(&output)?, host);
    Ok(())
}
