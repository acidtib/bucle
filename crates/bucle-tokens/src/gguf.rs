use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};

pub(crate) fn map(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // The model file must remain unchanged while its metadata is mapped.
    Ok(unsafe { MmapOptions::new().map(&file)? })
}

#[derive(Debug)]
pub(crate) enum Value<'a> {
    U32(u32),
    String(&'a str),
    Strings(Vec<&'a str>),
    Integers(&'a [u8]),
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(count).context("truncated GGUF")?;
        self.0 = rest;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn count(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?).try_into()?)
    }

    fn text(&mut self) -> Result<&'a str> {
        let count = self.count()?;
        Ok(std::str::from_utf8(self.take(count)?)?)
    }

    fn value(&mut self, kind: u32, keep: bool) -> Result<Option<Value<'a>>> {
        match kind {
            4 => Ok(keep.then_some(Value::U32(self.u32()?))),
            8 => Ok(keep.then_some(Value::String(self.text()?))),
            9 => {
                let element = self.u32()?;
                let count = self.count()?;
                if element == 8 {
                    ensure!(count <= self.0.len() / 8, "truncated GGUF string array");
                    if keep {
                        let strings = (0..count).map(|_| self.text()).collect::<Result<_>>()?;
                        return Ok(Some(Value::Strings(strings)));
                    }
                    for _ in 0..count {
                        self.text()?;
                    }
                    return Ok(None);
                }
                let length = count
                    .checked_mul(scalar_size(element)?)
                    .context("GGUF array size overflow")?;
                let bytes = self.take(length)?;
                Ok((keep && element == 5).then_some(Value::Integers(bytes)))
            }
            _ => {
                self.take(scalar_size(kind)?)?;
                Ok(None)
            }
        }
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

pub(crate) fn tokenizer_metadata(bytes: &[u8]) -> Result<HashMap<&str, Value<'_>>> {
    let mut reader = Reader(bytes);
    ensure!(
        reader.take(4)? == b"GGUF" && reader.u32()? == 3,
        "expected little-endian GGUF v3"
    );
    reader.count()?;
    let count = reader.count()?;
    let mut metadata = HashMap::new();
    for _ in 0..count {
        let key = reader.text()?;
        let kind = reader.u32()?;
        if let Some(value) = reader
            .value(kind, key.starts_with("tokenizer."))
            .with_context(|| format!("read GGUF metadata {key}"))?
        {
            ensure!(
                metadata.insert(key, value).is_none(),
                "duplicate GGUF metadata key {key}"
            );
        }
    }
    Ok(metadata)
}
