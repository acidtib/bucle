use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};

use crate::tensor::{Kind, Tensor};

#[derive(Debug)]
pub(crate) enum Value<'a> {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(&'a str),
    List(u32, usize, &'a [u8]),
    Ignored,
}

pub(crate) struct Gguf<'a> {
    pub metadata: HashMap<&'a str, Value<'a>>,
    pub tensors: HashMap<&'a str, (Vec<usize>, Tensor)>,
}

pub(crate) fn map(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // As with other mmap-based loaders, the backing file must not be modified
    // or truncated while a model is loaded.
    Ok(unsafe { MmapOptions::new().map(&file)? })
}

pub fn gguf_architecture(path: impl AsRef<Path>) -> Result<String> {
    let map = map(path.as_ref())?;
    let mut reader = Reader(&map);
    ensure!(
        reader.take(4)? == b"GGUF" && reader.u32()? == 3,
        "expected little-endian GGUF v3"
    );
    reader.size()?;
    let metadata_count = reader.size()?;
    for _ in 0..metadata_count {
        let key = reader.text()?;
        let kind = reader.u32()?;
        if key == "general.architecture" {
            ensure!(kind == 8, "expected string metadata: general.architecture");
            return Ok(reader.text()?.to_owned());
        }
        reader.value(kind).with_context(|| key.to_owned())?;
    }
    bail!("missing metadata: general.architecture")
}

pub(crate) struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(size).context("truncated GGUF")?;
        self.0 = rest;
        Ok(bytes)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?).try_into()?)
    }

    pub fn boolean(&mut self) -> Result<bool> {
        match self.take(1)? {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => bail!("invalid GGUF boolean"),
        }
    }

    pub fn text(&mut self) -> Result<&'a str> {
        let size = self.size()?;
        Ok(std::str::from_utf8(self.take(size)?)?)
    }

    fn value(&mut self, kind: u32) -> Result<Value<'a>> {
        Ok(match kind {
            4 => Value::U32(self.u32()?),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.boolean()?),
            8 => Value::Text(self.text()?),
            9 => {
                let element = self.u32()?;
                let count = self.size()?;
                let start = self.0;
                match element {
                    8 => {
                        ensure!(count <= start.len() / 8, "truncated GGUF string array");
                        for _ in 0..count {
                            self.text()?;
                        }
                    }
                    9 => bail!("nested GGUF arrays are unsupported"),
                    _ => {
                        let bytes = scalar_size(element)?
                            .checked_mul(count)
                            .context("GGUF array too large")?;
                        self.take(bytes)?;
                    }
                }
                Value::List(
                    element,
                    count,
                    start
                        .get(..start.len() - self.0.len())
                        .context("GGUF array range")?,
                )
            }
            _ => {
                self.take(scalar_size(kind)?)?;
                Value::Ignored
            }
        })
    }
}

fn scalar_size(kind: u32) -> Result<usize> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => bail!("unsupported GGUF metadata type {kind}"),
    }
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
        let mut reader = Reader(bytes);
        ensure!(
            reader.take(4)? == b"GGUF" && reader.u32()? == 3,
            "expected little-endian GGUF v3"
        );
        let tensor_count = reader.size()?;
        let metadata_count = reader.size()?;
        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = reader.text()?;
            let kind = reader.u32()?;
            let value = reader.value(kind).with_context(|| key.to_owned())?;
            ensure!(
                metadata.insert(key, value).is_none(),
                "duplicate metadata key {key}"
            );
        }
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
