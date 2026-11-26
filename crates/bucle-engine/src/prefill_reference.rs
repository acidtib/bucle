//! Host reference for the tiled int8 prefill tests.

pub(crate) fn quantize_block(input: &[f32; 32]) -> (f32, [i8; 32]) {
    let scale = input.iter().map(|x| x.abs()).fold(0.0, f32::max) / 127.0;
    let codes = if scale == 0.0 {
        [0; 32]
    } else {
        input.map(|x| (x / scale).round() as i8)
    };
    (scale, codes)
}

pub(crate) const E2M1_INT8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[test]
fn quantize_zero_ties_and_fp32_scale() {
    let (scale, codes) = quantize_block(&[-0.0; 32]);
    assert_eq!(scale.to_bits(), 0);
    assert_eq!(codes, [0; 32]);

    let mut input = [0.0; 32];
    input[..8].copy_from_slice(&[127.0, -127.0, 0.5, -0.5, 2.5, -2.5, 0.49, -0.49]);
    let (scale, codes) = quantize_block(&input);
    assert_eq!(scale.to_bits(), 1.0_f32.to_bits());
    assert_eq!(codes[..8], [127, -127, 1, -1, 3, -3, 0, 0]);
    assert_eq!(codes[8..], [0; 24]);

    let (scale, codes) = quantize_block(&[1e-8; 32]);
    assert_eq!(scale.to_bits(), (1e-8_f32 / 127.0).to_bits());
    assert_eq!(half::f16::from_f32(scale), half::f16::ZERO);
    assert_eq!(codes, [127; 32]);
}

#[test]
fn e2m1_table_matches_checkpoint_decode() -> anyhow::Result<()> {
    use crate::tensor::{Kind, Tensor};

    let tensor = Tensor::new(Kind::Nv4, &[16, 1], 0)?;
    let mut bytes = 1.0_f32.to_le_bytes().to_vec();
    bytes.push(0x38); // E4M3 scale 1.0
    bytes.extend((0..16u8).step_by(2).map(|lo| lo | ((lo + 1) << 4)));
    let values = tensor.values(&bytes)?;
    assert_eq!(values.len(), E2M1_INT8.len());
    for (value, code) in values.into_iter().zip(E2M1_INT8) {
        assert_eq!(value * 2.0, f32::from(code));
    }
    Ok(())
}
