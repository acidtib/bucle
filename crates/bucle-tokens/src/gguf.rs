use std::collections::HashMap;

use anyhow::{Context, Result};
use bucle_gguf::{Reader, Value as Metadata, parse_header};

#[derive(Debug)]
pub(crate) enum Value<'a> {
    U32(u32),
    String(&'a str),
    Strings(Vec<&'a str>),
    Integers(&'a [u8]),
}

pub(crate) fn tokenizer_metadata(bytes: &[u8]) -> Result<HashMap<&str, Value<'_>>> {
    let header = parse_header(bytes)?;
    let mut metadata = HashMap::new();
    for (key, value) in header.metadata {
        if !key.starts_with("tokenizer.") {
            continue;
        }
        let value = match value {
            Metadata::U32(value) => Value::U32(value),
            Metadata::Text(value) => Value::String(value),
            Metadata::List(8, count, bytes) => {
                let mut reader = Reader(bytes);
                let strings = (0..count)
                    .map(|_| reader.text())
                    .collect::<Result<Vec<_>>>()
                    .with_context(|| format!("read GGUF metadata {key}"))?;
                Value::Strings(strings)
            }
            Metadata::List(5, _, bytes) => Value::Integers(bytes),
            _ => continue,
        };
        metadata.insert(key, value);
    }
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn key(bytes: &mut Vec<u8>, key: &str, kind: u32) {
        text(bytes, key);
        bytes.extend(kind.to_le_bytes());
    }

    #[test]
    fn reads_tokenizer_metadata_without_tensor_infos() {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        key(&mut bytes, "general.architecture", 8);
        text(&mut bytes, "inkling2_loop");
        key(&mut bytes, "tokenizer.ggml.model", 8);
        text(&mut bytes, "gpt2");
        key(&mut bytes, "tokenizer.ggml.tokens", 9);
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        text(&mut bytes, "a");
        text(&mut bytes, "b");
        key(&mut bytes, "tokenizer.ggml.token_type", 9);
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend([1i32, 3].map(i32::to_le_bytes).concat());

        let metadata = tokenizer_metadata(&bytes).unwrap();
        assert_eq!(metadata.len(), 3);
        assert!(matches!(
            metadata.get("tokenizer.ggml.model"),
            Some(Value::String("gpt2"))
        ));
        assert!(matches!(
            metadata.get("tokenizer.ggml.tokens"),
            Some(Value::Strings(values)) if *values == ["a", "b"]
        ));
        assert!(matches!(
            metadata.get("tokenizer.ggml.token_type"),
            Some(Value::Integers(values)) if *values == [1i32, 3].map(i32::to_le_bytes).concat()
        ));
    }
}
