use std::panic::catch_unwind;

use bucle_gguf::parse_header;

fn text(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}

fn key(bytes: &mut Vec<u8>, name: &str, kind: u32) {
    text(bytes, name);
    bytes.extend(kind.to_le_bytes());
}

fn tensor(bytes: &mut Vec<u8>, name: &str, dims: &[u64], kind: u32, offset: u64) {
    text(bytes, name);
    bytes.extend((dims.len() as u32).to_le_bytes());
    for dim in dims {
        bytes.extend(dim.to_le_bytes());
    }
    bytes.extend(kind.to_le_bytes());
    bytes.extend(offset.to_le_bytes());
}

fn base_header() -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(10u64.to_le_bytes());
    key(&mut bytes, "general.architecture", 8);
    text(&mut bytes, "inkling2_loop");
    key(&mut bytes, "count", 4);
    bytes.extend(24u32.to_le_bytes());
    key(&mut bytes, "scale", 6);
    bytes.extend(0.5f32.to_bits().to_le_bytes());
    key(&mut bytes, "flag", 7);
    bytes.push(1);
    key(&mut bytes, "name", 8);
    text(&mut bytes, "model");
    key(&mut bytes, "big", 10);
    bytes.extend(u64::MAX.to_le_bytes());
    key(&mut bytes, "layers", 9);
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(3u64.to_le_bytes());
    for value in [1u32, 2, 3] {
        bytes.extend(value.to_le_bytes());
    }
    key(&mut bytes, "tokens", 9);
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    text(&mut bytes, "alpha");
    text(&mut bytes, "beta");
    key(&mut bytes, "weights", 9);
    bytes.extend(6u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    for value in [1.0f32, 2.0] {
        bytes.extend(value.to_le_bytes());
    }
    key(&mut bytes, "raw", 12);
    bytes.extend(1.5f64.to_le_bytes());
    tensor(&mut bytes, "blk.0.weight", &[4, 4], 0, 0);
    tensor(&mut bytes, "blk.1.weight", &[8], 1, 64);
    bytes
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn check(bytes: &[u8], label: impl std::fmt::Display) {
    let result = catch_unwind(|| parse_header(bytes));
    assert!(result.is_ok(), "GGUF parser panicked at {label}");
}

#[test]
fn malformed_headers_never_panic() {
    let base = base_header();
    for end in 0..=base.len() {
        check(&base[..end], format_args!("truncation {end}"));
    }

    let extremes = [0, 1, u32::MAX as u64, u64::MAX, 1 << 40];
    for at in (0..=base.len().saturating_sub(8)).step_by(8) {
        for value in extremes {
            let mut bytes = base.clone();
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
            check(&bytes, format_args!("u64 {value} at {at}"));
        }
    }

    let mut state = 0x2545_f491_4f6c_dd1du64;
    for iteration in 0..4096 {
        let mut bytes = base.clone();
        let mut next = || next_random(&mut state);
        match next() % 4 {
            0 => {
                let at = (next() % (bytes.len() as u64 + 1)) as usize;
                bytes.truncate(at);
            }
            1 if !bytes.is_empty() => {
                let at = (next() % bytes.len() as u64) as usize;
                bytes[at] ^= 1 << (next() % 8);
            }
            2 if bytes.len() >= 8 => {
                let at = (next() % (bytes.len() / 8) as u64) as usize * 8;
                let value = extremes[(next() % extremes.len() as u64) as usize];
                bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
            }
            _ if !bytes.is_empty() => {
                let at = (next() % bytes.len() as u64) as usize;
                let span = 1 + (next() % (bytes.len() - at).min(16) as u64) as usize;
                for byte in &mut bytes[at..at + span] {
                    *byte = next() as u8;
                }
            }
            _ => {}
        }
        check(&bytes, format_args!("mutation {iteration}"));
    }
}
