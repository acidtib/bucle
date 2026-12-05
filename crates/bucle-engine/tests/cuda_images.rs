#![cfg(feature = "cuda")]

use anyhow::{Context, Result, ensure};
use bucle_engine::{Model, cuda::CudaState, vision::ImageRows};

const PLACEHOLDER: usize = 200054;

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

fn image(width: usize, tokens: usize, phase: f32) -> Vec<f32> {
    (0..width * tokens)
        .map(|index| (index as f32 * 0.37 + phase).sin() * 1.4)
        .collect()
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn image_rows_replace_embeddings_across_chunks_and_calls() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let width = model.width();
    let text = [13225, 11, 2375, 0, 198, 47, 787, 4328];
    let (start, tokens) = (230, 40);
    let mut ids: Vec<usize> = text.iter().copied().cycle().take(300).collect();
    for id in ids.iter_mut().skip(start).take(tokens) {
        *id = PLACEHOLDER;
    }
    let first = image(width, tokens, 0.0);
    let second = image(width, tokens, 1.0);
    let mut state = CudaState::new(&model, 512, false)?;
    let span = |rows| ImageRows {
        position: start,
        rows,
    };

    let whole = state.prefill_last_with_images(&ids, &[span(&first)])?;
    state.reset()?;
    let again = state.prefill_last_with_images(&ids, &[span(&first)])?;
    ensure!(
        whole
            .iter()
            .map(|value| value.to_bits())
            .eq(again.iter().map(|value| value.to_bits())),
        "the same image prompt after a reset did not repeat bit for bit"
    );

    state.reset()?;
    let split = 250;
    let head = split - start;
    state.prefill_last_with_images(&ids[..split], &[span(&first[..head * width])])?;
    let resumed = state.prefill_last_with_images(
        &ids[split..],
        &[ImageRows {
            position: 0,
            rows: &first[head * width..],
        }],
    )?;
    let error = relative_l2(&whole, &resumed);
    eprintln!("split image span: relative L2 {error:.3e}");
    ensure!(error < 1e-4, "split image span differs: {error}");
    ensure!(
        argmax(&whole) == argmax(&resumed),
        "split image span top-1 differs"
    );

    state.reset()?;
    let other = state.prefill_last_with_images(&ids, &[span(&second)])?;
    let changed = relative_l2(&whole, &other);
    eprintln!("different image: relative L2 {changed:.3e}");
    ensure!(
        changed > 1e-3,
        "a different image left the logits unchanged"
    );

    state.reset()?;
    let placeholders = state.prefill_last(&ids)?;
    ensure!(
        relative_l2(&whole, &placeholders) > 1e-3,
        "image rows had no effect over the placeholder embeddings"
    );
    Ok(())
}

#[test]
#[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
fn invalid_image_rows_are_rejected_and_leave_the_state_usable() -> Result<()> {
    let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL to the GGUF")?;
    let model = Model::load(path)?;
    let width = model.width();
    let ids = [13225, 11, PLACEHOLDER, PLACEHOLDER, 198, 47];
    let rows = image(width, 2, 0.5);
    let mut nan = rows.clone();
    nan[3] = f32::NAN;
    let mut state = CudaState::new(&model, 64, false)?;
    let expected = state.prefill_last_with_images(
        &ids,
        &[ImageRows {
            position: 2,
            rows: &rows,
        }],
    )?;
    state.reset()?;
    let invalid: [&[ImageRows]; 5] = [
        &[ImageRows {
            position: 5,
            rows: &rows,
        }],
        &[ImageRows {
            position: 2,
            rows: &rows[1..],
        }],
        &[ImageRows {
            position: 2,
            rows: &nan,
        }],
        &[
            ImageRows {
                position: 2,
                rows: &rows,
            },
            ImageRows {
                position: 3,
                rows: &rows[..width],
            },
        ],
        &[ImageRows {
            position: 2,
            rows: &[],
        }],
    ];
    for images in invalid {
        ensure!(
            state.prefill_last_with_images(&ids, images).is_err(),
            "invalid image rows were accepted"
        );
    }
    let actual = state.prefill_last_with_images(
        &ids,
        &[ImageRows {
            position: 2,
            rows: &rows,
        }],
    )?;
    ensure!(
        expected
            .iter()
            .map(|value| value.to_bits())
            .eq(actual.iter().map(|value| value.to_bits())),
        "a rejected call changed the state"
    );
    Ok(())
}
