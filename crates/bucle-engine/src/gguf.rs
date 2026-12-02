use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use bucle_gguf::Header;

pub(crate) use bucle_gguf::{Reader, Value, map};

use crate::tensor::{Kind, Tensor};

pub(crate) struct Gguf<'a> {
    pub metadata: HashMap<&'a str, Value<'a>>,
    pub tensors: HashMap<&'a str, (Vec<usize>, Tensor)>,
}

impl<'a> Gguf<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        Self::parse_as(bytes, "inkling2_loop")
    }

    /// Parses a GGUF of `architecture` (the DSpark drafter is `dflash`).
    pub fn parse_as(bytes: &'a [u8], architecture: &str) -> Result<Self> {
        Self::parse_header(bytes, bytes.len(), architecture)
    }

    pub fn parse_header(bytes: &'a [u8], file_len: usize, architecture: &str) -> Result<Self> {
        let Header {
            tensor_count,
            metadata,
            mut reader,
        } = bucle_gguf::parse_header(bytes)?;
        match metadata.get("general.architecture") {
            Some(Value::Text(found)) if *found == architecture => {}
            Some(Value::Text("inkling2")) => {
                bail!("unsupported legacy visit-indexed inkling2 layout; use inkling2_loop GGUF")
            }
            other => bail!("expected {architecture} architecture, got {other:?}"),
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Value::U32(value)) if value.is_power_of_two() => *value as usize,
            _ => bail!("invalid general.alignment"),
        };
        let mut tensors = HashMap::new();
        for _ in 0..tensor_count {
            let name = reader.text()?;
            let rank = reader.u32()?;
            ensure!((1..=4).contains(&rank), "{name}: invalid tensor rank");
            let dims: Vec<_> = (0..rank).map(|_| reader.size()).collect::<Result<_>>()?;
            let kind = Kind::from_ggml(reader.u32()?).with_context(|| name.to_owned())?;
            let offset = reader.size()?;
            ensure!(offset.is_multiple_of(alignment), "{name}: unaligned tensor");
            let tensor = Tensor::new(kind, &dims, offset).with_context(|| name.to_owned())?;
            ensure!(
                tensors.insert(name, (dims, tensor)).is_none(),
                "duplicate tensor {name}"
            );
        }
        let data_start = (bytes.len() - reader.0.len())
            .checked_next_multiple_of(alignment)
            .context("GGUF alignment overflow")?;
        let mut ranges = Vec::with_capacity(tensors.len());
        for (&name, (_, tensor)) in &mut tensors {
            tensor
                .locate(data_start, file_len)
                .with_context(|| name.to_owned())?;
            ranges.push(tensor.range());
        }
        ranges.sort_unstable_by_key(|range| range.start);
        ensure!(
            ranges
                .windows(2)
                .all(|pair| matches!(pair, [left, right] if left.end <= right.start)),
            "overlapping GGUF tensors"
        );
        Ok(Self { metadata, tensors })
    }

    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let (dims, tensor) = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        // GGML represents omitted trailing dimensions as one.
        ensure!(
            dims.iter()
                .chain(std::iter::repeat(&1))
                .zip(shape.iter().chain(std::iter::repeat(&1)))
                .take(dims.len().max(shape.len()))
                .all(|(left, right)| left == right),
            "{name}: expected shape {shape:?}, got {dims:?}"
        );
        Ok(*tensor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn header(architecture: &str, offset: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        text(&mut bytes, architecture);
        text(&mut bytes, "output_norm.weight");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(1f32.to_le_bytes());
        bytes.extend(2f32.to_le_bytes());
        bytes
    }

    #[test]
    fn rejects_legacy_and_out_of_bounds_tensors() {
        let error = Gguf::parse(&header("inkling2", 0)).err().unwrap();
        assert!(error.to_string().contains("legacy visit-indexed"));
        assert!(Gguf::parse(&header("inkling2_loop", 32)).is_err());
        assert!(Gguf::parse(&header("inkling2_loop", 4)).is_err());
        let bytes = header("inkling2_loop", 0);
        let gguf = Gguf::parse(&bytes).unwrap();
        let tensor = gguf.tensor("output_norm.weight", &[2]).unwrap();
        assert_eq!(tensor.values(&bytes).unwrap(), [1., 2.]);
        assert!(gguf.tensor("output_norm.weight", &[2, 1]).is_ok());
        assert!(gguf.tensor("output_norm.weight", &[1, 2]).is_err());
        assert!(Gguf::parse(&bytes[..bytes.len() - 1]).is_err());
    }
}
