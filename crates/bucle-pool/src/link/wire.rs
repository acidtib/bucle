use quinn::{RecvStream, SendStream};

use super::{LinkError, Result};

pub const PROTOCOL_VERSION: u16 = 1;
pub const MAX_MESSAGE_BYTES: usize = 8 * 1024 * 1024;
pub(super) const HEADER_BYTES: usize = size_of::<u16>() + size_of::<u8>();
const EXPERT_IDS_BYTES: usize = 2 * size_of::<u32>();
const COLUMNS_BYTES: usize = size_of::<u32>();

const HELLO: u8 = 1;
const PING: u8 = 2;
const PONG: u8 = 3;
const EXPERT_REQUEST: u8 = 4;
const EXPERT_RESULT: u8 = 5;
const ERROR: u8 = 6;

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Hello { build: String, model_hash: [u8; 32] },
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    ExpertRequest { layer: u32, expert: u32, rows: Rows },
    ExpertResult(Rows),
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    columns: u32,
    values: Vec<f32>,
}

impl Rows {
    pub fn new(columns: u32, values: Vec<f32>) -> Result<Self> {
        validate_shape(columns, values.len()).map_err(LinkError::Frame)?;
        Ok(Self { columns, values })
    }

    pub fn columns(&self) -> u32 {
        self.columns
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn into_values(self) -> Vec<f32> {
        self.values
    }

    fn wire_len(&self) -> usize {
        COLUMNS_BYTES + self.values.len() * size_of::<f32>()
    }

    fn encode(&self, buffer: &mut Vec<u8>) {
        buffer.extend(self.columns.to_le_bytes());
        buffer.extend(self.values.iter().flat_map(|value| value.to_le_bytes()));
    }

    fn decode(bytes: &[u8]) -> FrameResult<Self> {
        let (columns, bytes) = take(bytes, "row width")?;
        let columns = u32::from_le_bytes(columns);
        let (values, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("expert rows have a partial F32 value".into());
        }
        validate_shape(columns, values.len())?;
        let values = values.iter().copied().map(f32::from_le_bytes).collect();
        Ok(Self { columns, values })
    }
}

type FrameResult<T> = std::result::Result<T, String>;

fn validate_shape(columns: u32, count: usize) -> FrameResult<()> {
    if columns == 0 || count == 0 || !count.is_multiple_of(columns as usize) {
        return Err(format!(
            "invalid expert rows: {count} F32 values for {columns} columns"
        ));
    }
    Ok(())
}

fn take<'a, const N: usize>(input: &'a [u8], field: &str) -> FrameResult<([u8; N], &'a [u8])> {
    input
        .split_first_chunk()
        .map(|(bytes, tail)| (*bytes, tail))
        .ok_or_else(|| format!("truncated {field}"))
}

fn text(bytes: Vec<u8>, field: &str) -> FrameResult<String> {
    String::from_utf8(bytes).map_err(|_| format!("{field} is not valid UTF-8"))
}

fn encode(message: &Message) -> FrameResult<Vec<u8>> {
    let (tag, payload_len) = match message {
        Message::Hello { build, model_hash } => {
            (HELLO, model_hash.len().saturating_add(build.len()))
        }
        Message::Ping(data) => (PING, data.len()),
        Message::Pong(data) => (PONG, data.len()),
        Message::ExpertRequest { rows, .. } => (EXPERT_REQUEST, EXPERT_IDS_BYTES + rows.wire_len()),
        Message::ExpertResult(rows) => (EXPERT_RESULT, rows.wire_len()),
        Message::Error(message) => (ERROR, message.len()),
    };
    let length = payload_len.saturating_add(HEADER_BYTES);
    validate_length(length)?;
    let mut buffer = Vec::with_capacity(size_of::<u32>() + length);
    buffer.extend((length as u32).to_le_bytes());
    buffer.extend(PROTOCOL_VERSION.to_le_bytes());
    buffer.push(tag);
    match message {
        Message::Hello { build, model_hash } => {
            buffer.extend(model_hash);
            buffer.extend(build.as_bytes());
        }
        Message::Ping(data) | Message::Pong(data) => buffer.extend(data),
        Message::ExpertRequest {
            layer,
            expert,
            rows,
        } => {
            buffer.extend(layer.to_le_bytes());
            buffer.extend(expert.to_le_bytes());
            rows.encode(&mut buffer);
        }
        Message::ExpertResult(rows) => rows.encode(&mut buffer),
        Message::Error(message) => buffer.extend(message.as_bytes()),
    }
    Ok(buffer)
}

fn decode(mut body: Vec<u8>) -> FrameResult<Message> {
    let (version, body_without_version) = take(&body, "protocol version")?;
    let version = u16::from_le_bytes(version);
    if version != PROTOCOL_VERSION {
        return Err(format!(
            "unsupported link protocol version {version}; expected {PROTOCOL_VERSION}"
        ));
    }
    let ([tag], payload) = take(body_without_version, "message type")?;
    match tag {
        HELLO => {
            let (model_hash, build) = take(payload, "hello model hash")?;
            Ok(Message::Hello {
                build: text(build.to_vec(), "hello build")?,
                model_hash,
            })
        }
        PING | PONG | ERROR => {
            body.drain(..HEADER_BYTES);
            match tag {
                PING => Ok(Message::Ping(body)),
                PONG => Ok(Message::Pong(body)),
                _ => Ok(Message::Error(text(body, "error message")?)),
            }
        }
        EXPERT_REQUEST => {
            let (layer, payload) = take(payload, "physical layer")?;
            let (expert, payload) = take(payload, "expert index")?;
            Ok(Message::ExpertRequest {
                layer: u32::from_le_bytes(layer),
                expert: u32::from_le_bytes(expert),
                rows: Rows::decode(payload)?,
            })
        }
        EXPERT_RESULT => Ok(Message::ExpertResult(Rows::decode(payload)?)),
        _ => Err(format!("unknown link message type {tag}")),
    }
}

fn validate_length(length: usize) -> FrameResult<()> {
    if !(HEADER_BYTES..=MAX_MESSAGE_BYTES).contains(&length) {
        return Err(format!(
            "link message length {length} is outside {HEADER_BYTES}..={MAX_MESSAGE_BYTES} bytes"
        ));
    }
    Ok(())
}

pub(super) async fn receive(mut stream: RecvStream) -> FrameResult<Message> {
    let mut prefix = [0; 4];
    stream
        .read_exact(&mut prefix)
        .await
        .map_err(|error| format!("reading link message length: {error}"))?;
    let length = u32::from_le_bytes(prefix) as usize;
    validate_length(length)?;
    let body = stream
        .read_to_end(length)
        .await
        .map_err(|error| format!("reading {length}-byte link message: {error}"))?;
    if body.len() != length {
        return Err(format!(
            "link message declared {length} bytes but sent {}",
            body.len()
        ));
    }
    decode(body)
}

pub(super) async fn send(stream: &mut SendStream, message: &Message) -> FrameResult<()> {
    let bytes = encode(message)?;
    stream
        .write_all(&bytes)
        .await
        .map_err(|error| format!("writing link message: {error}"))?;
    stream.finish().map_err(|error| error.to_string())
}
