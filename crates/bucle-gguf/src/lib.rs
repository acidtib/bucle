use std::{collections::HashMap, fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};

#[derive(Debug)]
pub enum Value<'a> {
    U32(u32),
    F32(f32),
    Bool(bool),
    Text(&'a str),
    List(u32, usize, &'a [u8]),
    Ignored,
}

#[derive(Debug)]
pub struct Header<'a> {
    pub tensor_count: usize,
    pub metadata: HashMap<&'a str, Value<'a>>,
    pub reader: Reader<'a>,
}

pub fn map(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(unsafe { MmapOptions::new().map(&file)? })
}

#[derive(Debug)]
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(size).context("truncated GGUF")?;
        self.0 = rest;
        Ok(bytes)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    pub fn size(&mut self) -> Result<usize> {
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
                            .context("GGUF array size overflow")?;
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

pub fn parse_header<'a>(bytes: &'a [u8]) -> Result<Header<'a>> {
    let mut reader = Reader(bytes);
    ensure!(
        reader.take(4)? == b"GGUF" && reader.u32()? == 3,
        "expected little-endian GGUF v3"
    );
    let tensor_count = reader.size()?;
    let metadata_count = reader.size()?;
    ensure!(
        metadata_count <= reader.0.len() / 13,
        "truncated GGUF metadata count"
    );
    let mut metadata = HashMap::new();
    for _ in 0..metadata_count {
        let key = reader.text()?;
        let kind = reader.u32()?;
        let value = reader
            .value(kind)
            .with_context(|| format!("read GGUF metadata {key}"))?;
        ensure!(
            metadata.insert(key, value).is_none(),
            "duplicate GGUF metadata key {key}"
        );
    }
    Ok(Header {
        tensor_count,
        metadata,
        reader,
    })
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

    fn empty(tensor_count: u64, metadata_count: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(tensor_count.to_le_bytes());
        bytes.extend(metadata_count.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_a_minimal_header() {
        let mut bytes = empty(4, 6);
        key(&mut bytes, "general.architecture", 8);
        text(&mut bytes, "inkling2_loop");
        key(&mut bytes, "count", 4);
        bytes.extend(24u32.to_le_bytes());
        key(&mut bytes, "scale", 6);
        bytes.extend(0.5f32.to_bits().to_le_bytes());
        key(&mut bytes, "flag", 7);
        bytes.push(1);
        key(&mut bytes, "ignored", 11);
        bytes.extend(7u64.to_le_bytes());
        key(&mut bytes, "layers", 9);
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend([1i32, 2].map(i32::to_le_bytes).concat());
        let tail = [9u8, 8, 7, 6];
        bytes.extend(tail);

        let header = parse_header(&bytes).unwrap();
        assert_eq!(header.tensor_count, 4);
        assert!(matches!(
            header.metadata.get("general.architecture"),
            Some(Value::Text("inkling2_loop"))
        ));
        assert!(matches!(header.metadata.get("count"), Some(Value::U32(24))));
        assert!(matches!(
            header.metadata.get("scale"),
            Some(Value::F32(value)) if *value == 0.5
        ));
        assert!(matches!(
            header.metadata.get("flag"),
            Some(Value::Bool(true))
        ));
        assert!(matches!(
            header.metadata.get("ignored"),
            Some(Value::Ignored)
        ));
        assert!(matches!(
            header.metadata.get("layers"),
            Some(Value::List(5, 2, values)) if *values == [1i32, 2].map(i32::to_le_bytes).concat()
        ));
        assert_eq!(header.reader.0, tail);
    }

    #[test]
    fn rejects_truncated_metadata() {
        let mut bytes = empty(0, 1);
        key(&mut bytes, "name", 8);
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(b"ab");
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("truncated GGUF"), "{message}");
        assert!(message.contains("read GGUF metadata name"), "{message}");
    }

    #[test]
    fn rejects_metadata_count_larger_than_the_bytes_left() {
        let mut bytes = empty(0, 2);
        key(&mut bytes, "only", 4);
        bytes.extend(1u32.to_le_bytes());
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("truncated GGUF metadata count"),
            "{message}"
        );
    }

    #[test]
    fn rejects_wrong_magic_or_version() {
        let mut magic = empty(0, 0);
        magic[0] = b'X';
        let error = parse_header(&magic).unwrap_err();
        assert!(
            error.to_string().contains("expected little-endian GGUF v3"),
            "{error}"
        );

        let mut version = empty(0, 0);
        version[4..8].copy_from_slice(&2u32.to_le_bytes());
        let error = parse_header(&version).unwrap_err();
        assert!(
            error.to_string().contains("expected little-endian GGUF v3"),
            "{error}"
        );
    }

    #[test]
    fn rejects_unsupported_metadata_types() {
        let mut bytes = empty(0, 1);
        key(&mut bytes, "bad", 13);
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("unsupported GGUF metadata type 13"),
            "{message}"
        );
        assert!(message.contains("read GGUF metadata bad"), "{message}");
    }

    #[test]
    fn rejects_duplicate_metadata_keys() {
        let mut bytes = empty(0, 2);
        for value in [1u32, 2] {
            key(&mut bytes, "same", 4);
            bytes.extend(value.to_le_bytes());
        }
        let error = parse_header(&bytes).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate GGUF metadata key same"),
            "{error}"
        );
    }

    #[test]
    fn rejects_string_arrays_larger_than_the_bytes_left() {
        let mut bytes = empty(0, 1);
        key(&mut bytes, "tokens", 9);
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("truncated GGUF string array"), "{message}");
    }

    #[test]
    fn rejects_array_size_overflow() {
        let mut bytes = empty(0, 1);
        key(&mut bytes, "overflow", 9);
        bytes.extend(4u32.to_le_bytes());
        bytes.extend((usize::MAX as u64 / 4 + 1).to_le_bytes());
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("GGUF array size overflow"), "{message}");
    }

    #[test]
    fn rejects_invalid_booleans() {
        let mut bytes = empty(0, 1);
        key(&mut bytes, "flag", 7);
        bytes.push(2);
        let error = parse_header(&bytes).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("invalid GGUF boolean"), "{message}");
    }

    #[test]
    fn reads_from_a_header_prefix() {
        let mut bytes = empty(1, 1);
        key(&mut bytes, "general.architecture", 8);
        text(&mut bytes, "inkling2_loop");
        let prefix = bytes.len();
        bytes.extend([0xff; 64]);

        let header = parse_header(&bytes[..prefix]).unwrap();
        assert_eq!(header.tensor_count, 1);
        assert!(header.reader.0.is_empty());
        assert!(matches!(
            header.metadata.get("general.architecture"),
            Some(Value::Text("inkling2_loop"))
        ));
    }
}
