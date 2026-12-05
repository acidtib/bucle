use std::{
    hash::{BuildHasher, RandomState},
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use base64::{
    Engine, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use bucle_tokens::Sampling;
use serde_json::{Map, Value, json};
use tiny_http::{HTTPVersion, Method, StatusCode};

const MAX_LINE: usize = 8 * 1024;
const MAX_HEADERS: usize = 64 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

use crate::session::{Channel, Completion, GenerationEvent, Options, Prepared, Session, ToolCall};

const MODEL: &str = "inkling-2-mini";
const IMAGE_OMITTED: &str = "[image omitted: this server has no vision encoder loaded]";

const REMOTE_IMAGE: &str =
    "remote image URLs are not fetched; send the image as a base64 data: URL";
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

fn image_note() -> Value {
    json!({"type": "text", "text": IMAGE_OMITTED})
}

#[derive(Clone, Copy)]
enum Images {
    Note,
    Accept { max: usize },
}

fn image_bytes(part: &Value) -> Result<Vec<u8>> {
    if let Some(source) = part.get("source") {
        return match source.get("type").and_then(Value::as_str) {
            Some("base64") => decode_base64(
                source
                    .get("data")
                    .and_then(Value::as_str)
                    .context("image source has no base64 data")?,
            ),
            Some("url") => bail!(REMOTE_IMAGE),
            Some(kind) => bail!("unsupported image source type {kind}"),
            None => bail!("image source has no type"),
        };
    }
    let url = match part.get("image_url").or_else(|| part.get("image")) {
        Some(Value::String(url)) => url.as_str(),
        Some(Value::Object(fields)) => fields
            .get("url")
            .and_then(Value::as_str)
            .context("image_url has no url")?,
        _ => bail!("image part has no image_url or source"),
    };
    data_url(url)
}

fn data_url(url: &str) -> Result<Vec<u8>> {
    let scheme = url
        .split_once(':')
        .map(|(scheme, _)| scheme.to_ascii_lowercase());
    if matches!(scheme.as_deref(), Some("http" | "https")) {
        bail!(REMOTE_IMAGE);
    }
    let rest = url
        .strip_prefix("data:")
        .context("image URL must be a base64 data: URL")?;
    let (header, data) = rest
        .split_once(',')
        .context("image data: URL has no comma")?;
    ensure!(
        header
            .split(';')
            .any(|parameter| parameter.eq_ignore_ascii_case("base64")),
        "image data: URL must be base64"
    );
    decode_base64(data)
}

fn decode_base64(data: &str) -> Result<Vec<u8>> {
    let compact: Vec<u8> = data
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace())
        .collect();
    let bytes = BASE64
        .decode(compact)
        .context("invalid base64 image data")?;
    ensure!(!bytes.is_empty(), "image data is empty");
    Ok(bytes)
}

#[derive(Clone, Copy)]
enum Api {
    OpenAi,
    Anthropic,
}

struct ChatRequest {
    messages: Value,
    tools: Option<Value>,
    effort: Option<Value>,
    options: Options,
    stream: bool,
    /// OpenAI `stream_options.include_usage`: send token counts in a final chunk.
    include_usage: bool,
    images: Vec<Vec<u8>>,
}

impl ChatRequest {
    fn parse(mut body: Value, api: Api, accept: Images) -> Result<Self> {
        let mut images = Vec::new();
        let body = body.as_object_mut().context("expected a JSON object")?;
        let messages = body.remove("messages").context("missing messages")?;
        let mut messages = messages
            .as_array()
            .context("messages must be an array")?
            .clone();
        if let Api::Anthropic = api {
            messages = from_anthropic(messages)?;
            ensure!(!messages.is_empty(), "messages must not be empty");
            if let Some(content) = body.remove("system").filter(|value| !value.is_null()) {
                messages.insert(0, json!({"role": "system", "content": content}));
            }
        } else {
            ensure!(!messages.is_empty(), "messages must not be empty");
        }
        for message in &mut messages {
            // Newer OpenAI clients send system prompts as "developer".
            if let Some(role) = message.get_mut("role")
                && role == "developer"
            {
                *role = json!("system");
            }
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .context("missing message role")?;
            ensure!(
                matches!(role, "system" | "user" | "assistant" | "tool"),
                "unsupported message role {role}"
            );
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts {
                    if part.is_string() {
                        continue;
                    }
                    match part.get("type").and_then(Value::as_str) {
                        Some("text" | "input_text") => {}
                        Some("image_url" | "input_image" | "image") => match accept {
                            Images::Note => *part = image_note(),
                            Images::Accept { max } => {
                                ensure!(
                                    images.len() < max,
                                    "a request may carry at most {max} images"
                                );
                                let number = images.len() + 1;
                                images.push(
                                    image_bytes(part).with_context(|| format!("image {number}"))?,
                                );
                                *part = json!({"type": "image"});
                            }
                        },
                        Some(kind) => bail!("unsupported content part {kind}"),
                        None => bail!("unsupported content part without a type"),
                    }
                }
            }
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(arguments) = call
                        .get_mut("function")
                        .and_then(|function| function.get_mut("arguments"))
                        && let Some(text) = arguments.as_str()
                    {
                        *arguments = if text.trim().is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(text).context("invalid tool call arguments")?
                        };
                    }
                }
            }
        }
        unsupported_controls(body, api)?;
        let mut effort = body
            .remove("reasoning_effort")
            .filter(|value| !value.is_null());
        if let Api::Anthropic = api
            && effort.is_none()
            && let Some(thinking) = body.remove("thinking").filter(|value| !value.is_null())
        {
            effort = thinking_effort(&thinking)?;
        }
        let stops = match body.remove(match api {
            Api::OpenAi => "stop",
            Api::Anthropic => "stop_sequences",
        }) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(stop)) => vec![stop],
            Some(stops) => serde_json::from_value(stops).context("stops must be strings")?,
        };
        let float = |name, default| -> Result<f64> {
            match body.get(name) {
                Some(value) if !value.is_null() => value
                    .as_f64()
                    .with_context(|| format!("{name} must be a number")),
                _ => Ok(default),
            }
        };
        let number = |name| -> Result<Option<u64>> {
            body.get(name)
                .filter(|value| !value.is_null())
                .map(|value| {
                    value
                        .as_u64()
                        .with_context(|| format!("{name} must be a nonnegative integer"))
                })
                .transpose()
        };
        let top_k = number("top_k")?.unwrap_or(0).try_into()?;
        // Absent limits mean the reply may use the rest of the context; Session::prepare
        // caps the value at capacity minus the prompt.
        let limit = number("max_tokens")?.unwrap_or(usize::MAX as u64);
        let limit = number("max_completion_tokens")?
            .unwrap_or(limit)
            .try_into()?;
        let sampling = Sampling {
            temperature: float("temperature", 0.0)?,
            top_k,
            top_p: float("top_p", 1.0)?,
            min_p: float("min_p", 0.0)?,
            seed: number("seed")?.unwrap_or_else(|| RandomState::new().hash_one(())),
        };
        let stream = match body.get("stream") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().context("stream must be boolean")?,
        };
        let include_usage = match body
            .get("stream_options")
            .and_then(|options| options.get("include_usage"))
        {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().context("include_usage must be boolean")?,
        };
        let mut tools = body.remove("tools");
        if let Api::Anthropic = api
            && let Some(tools) = tools.as_mut().and_then(Value::as_array_mut)
        {
            for tool in tools {
                if let Some(tool) = tool.as_object_mut()
                    && let Some(schema) = tool.remove("input_schema")
                {
                    tool.insert("parameters".to_owned(), schema);
                }
            }
        }
        Ok(Self {
            messages: Value::Array(messages),
            tools,
            effort,
            options: Options {
                max_tokens: limit,
                sampling,
                stops,
            },
            stream,
            include_usage,
            images,
        })
    }
}

fn parse_request(api: Api, body: &[u8], accept: Images) -> Result<ChatRequest> {
    serde_json::from_slice(body)
        .context("invalid request JSON")
        .and_then(|body| ChatRequest::parse(body, api, accept))
}

/// Rewrites Anthropic content blocks into the OpenAI-style messages the template reads:
/// `tool_use` blocks become `tool_calls`, `tool_result` blocks become `tool` messages and
/// `thinking` blocks become `reasoning_content`.
fn from_anthropic(messages: Vec<Value>) -> Result<Vec<Value>> {
    let mut converted = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(blocks) = message.get("content").and_then(Value::as_array) else {
            converted.push(message);
            continue;
        };
        let role = message
            .get("role")
            .cloned()
            .context("missing message role")?;
        let mut text = Vec::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => text.push(json!({"type": "text", "text": block.get("text")})),
                Some("image") => text.push(block.clone()),
                Some("thinking") => {
                    reasoning.push_str(block.get("thinking").and_then(Value::as_str).unwrap_or_default());
                }
                Some("redacted_thinking") => {}
                Some("tool_use") => calls.push(json!({
                    "id": block.get("id"), "type": "function",
                    "function": {"name": block.get("name"), "arguments": block.get("input").cloned().unwrap_or_else(|| json!({}))}
                })),
                Some("tool_result") => converted.push(json!({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id"),
                    "content": tool_result_content(block)?,
                })),
                other => bail!("unsupported Anthropic content block {}", other.unwrap_or("without a type")),
            }
        }
        // A user turn that only returns tool results has nothing left to render.
        if text.is_empty() && reasoning.is_empty() && calls.is_empty() {
            continue;
        }
        let mut fields = Map::new();
        fields.insert("role".to_owned(), role);
        fields.insert("content".to_owned(), Value::Array(text));
        if !reasoning.is_empty() {
            fields.insert("reasoning_content".to_owned(), Value::String(reasoning));
        }
        if !calls.is_empty() {
            fields.insert("tool_calls".to_owned(), Value::Array(calls));
        }
        converted.push(Value::Object(fields));
    }
    Ok(converted)
}

fn tool_result_content(block: &Value) -> Result<Value> {
    let error = match block.get("is_error") {
        None => false,
        Some(Value::Bool(error)) => *error,
        Some(_) => bail!("is_error must be boolean"),
    };
    let starts_with_text = block
        .get("content")
        .and_then(Value::as_array)
        .and_then(|parts| parts.first())
        .and_then(|part| part.get("type"))
        .and_then(Value::as_str)
        == Some("text");
    let content = tool_result_text(block)?;
    if !error {
        return Ok(content);
    }
    match content {
        Value::String(text) => Ok(json!(format!("Error: {text}"))),
        Value::Array(mut parts) => {
            if parts.is_empty() {
                parts.push(json!({"type": "text", "text": "Error: "}));
            } else if starts_with_text {
                let part = parts.first_mut().context("invalid tool result content")?;
                let text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .context("invalid tool result text")?;
                let text = json!(format!("Error: {text}"));
                part.as_object_mut()
                    .context("invalid tool result content")?
                    .insert("text".to_owned(), text);
            } else {
                parts.insert(0, json!({"type": "text", "text": "Error:"}));
            }
            Ok(Value::Array(parts))
        }
        _ => bail!("invalid tool result content"),
    }
}

fn tool_result_text(block: &Value) -> Result<Value> {
    match block.get("content") {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(text)) => Ok(json!(text)),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text") => Ok(json!({"type": "text", "text": part.get("text")})),
                Some("image") => Ok(part.clone()),
                Some(kind) => bail!("unsupported content part {kind}"),
                None => bail!("unsupported content part without a type"),
            })
            .collect::<Result<_>>()
            .map(Value::Array),
        Some(_) => bail!("invalid tool result content"),
    }
}

pub(crate) fn serve(
    session: &mut Session<'_>,
    port: u16,
    max_body: u64,
    max_images: usize,
) -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .with_context(|| format!("listen on 127.0.0.1:{port}"))?;
    eprintln!(
        "Bucle listening on http://{}",
        listener.local_addr().context("local address")?
    );
    let mut index = 0usize;
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                if let Err(error) =
                    serve_connection(session, stream, &mut index, max_body, max_images)
                {
                    eprintln!("request failed: {error:#}");
                }
            }
            Err(error) => eprintln!("connection failed: {error:#}"),
        }
    }
    Ok(())
}

struct Head {
    method: Method,
    url: String,
    version: HTTPVersion,
    headers: Vec<(String, String)>,
}

impl Head {
    fn header_values<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.headers
            .iter()
            .filter(move |(field, _)| field == name)
            .map(|(_, value)| value.as_str())
    }

    fn content_length(&self) -> Result<Option<u64>> {
        let mut length = None;
        for value in self.header_values("content-length") {
            ensure!(
                !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
                "Content-Length is not a nonnegative integer"
            );
            let parsed = value
                .parse()
                .context("Content-Length is not a nonnegative integer")?;
            ensure!(
                length.is_none_or(|previous| previous == parsed),
                "conflicting Content-Length headers"
            );
            length = Some(parsed);
        }
        Ok(length)
    }

    fn validate(&self) -> Result<()> {
        self.chunked()?;
        self.expects_continue()?;
        Ok(())
    }

    fn chunked(&self) -> Result<bool> {
        let mut chunked = false;
        for value in self.header_values("transfer-encoding") {
            for token in value.split(',').map(str::trim) {
                ensure!(
                    token.eq_ignore_ascii_case("chunked"),
                    "unsupported Transfer-Encoding {token}"
                );
                ensure!(!chunked, "repeated chunked Transfer-Encoding");
                chunked = true;
            }
        }
        ensure!(
            !(chunked && self.content_length()?.is_some()),
            "both Transfer-Encoding and Content-Length"
        );
        Ok(chunked)
    }

    fn expects_continue(&self) -> Result<bool> {
        let mut expects = false;
        for value in self.header_values("expect") {
            ensure!(
                value.eq_ignore_ascii_case("100-continue"),
                "unsupported Expect header {value}"
            );
            expects = true;
        }
        Ok(expects)
    }

    fn api(&self) -> Api {
        if self.method == Method::Post && endpoint(&self.url) == "/v1/messages" {
            Api::Anthropic
        } else {
            Api::OpenAi
        }
    }
}

fn parse_version(text: &str) -> Result<HTTPVersion> {
    match text {
        "HTTP/1.0" => Ok(HTTPVersion(1, 0)),
        "HTTP/1.1" => Ok(HTTPVersion(1, 1)),
        _ => bail!("unsupported HTTP version {text}"),
    }
}

fn endpoint(url: &str) -> &str {
    url.split('?').next().unwrap_or_default()
}

fn reads_body(head: &Head) -> bool {
    matches!(
        (&head.method, endpoint(&head.url)),
        (&Method::Post, "/v1/chat/completions" | "/v1/messages")
    )
}

fn is_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

fn is_header_value(byte: u8) -> bool {
    byte == b'\t' || (0x20..=0x7e).contains(&byte)
}

fn read_limited_line<R: BufRead>(reader: &mut R, limit: usize, line: &mut String) -> Result<usize> {
    line.clear();
    let read = reader.by_ref().take(limit as u64).read_line(line)?;
    ensure!(
        read < limit || line.ends_with('\n'),
        "request line is too long"
    );
    Ok(read)
}

fn read_head<R: BufRead>(reader: &mut R) -> Result<Option<Head>> {
    let mut line = String::new();
    let read = read_limited_line(reader, MAX_LINE, &mut line)?;
    if read == 0 {
        return Ok(None);
    }
    let line = line
        .strip_suffix("\r\n")
        .or_else(|| line.strip_suffix('\n'))
        .context("request line is not terminated")?;
    let mut parts = line.split(' ');
    let method = parts
        .next()
        .context("missing request method")?
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid request method"))?;
    let url = parts.next().context("missing request target")?.to_owned();
    let version = parse_version(parts.next().context("missing HTTP version")?)?;
    ensure!(parts.next().is_none(), "invalid request line");
    let mut headers = Vec::new();
    let mut total = read;
    let mut header = String::new();
    loop {
        let read = read_limited_line(reader, MAX_LINE, &mut header)?;
        ensure!(
            read > 0,
            "connection closed before the request headers ended"
        );
        total = total.saturating_add(read);
        ensure!(total <= MAX_HEADERS, "request headers are too large");
        if header == "\r\n" || header == "\n" {
            break;
        }
        let header = header
            .strip_suffix("\r\n")
            .or_else(|| header.strip_suffix('\n'))
            .context("request header is not terminated")?;
        let (name, value) = header
            .split_once(':')
            .context("request header has no colon")?;
        ensure!(
            !name.is_empty() && name.bytes().all(is_token),
            "invalid request header name"
        );
        let value = value.trim_matches([' ', '\t']);
        ensure!(
            value.bytes().all(is_header_value),
            "invalid request header value"
        );
        headers.push((name.to_ascii_lowercase(), value.to_owned()));
    }
    Ok(Some(Head {
        method,
        url,
        version,
        headers,
    }))
}

fn too_large(max_body: u64) -> String {
    format!(
        "request body exceeds {} MiB; raise --max-request-mib",
        max_body / (1024 * 1024)
    )
}

fn read_chunked<R: BufRead>(reader: &mut R, max_body: u64) -> Result<Option<Vec<u8>>> {
    let mut body = Vec::new();
    let mut line = String::new();
    loop {
        read_limited_line(reader, MAX_LINE, &mut line)?;
        let line = line
            .strip_suffix("\r\n")
            .or_else(|| line.strip_suffix('\n'))
            .context("chunk size line is not terminated")?;
        let size = line.split(';').next().context("missing chunk size")?.trim();
        ensure!(
            !size.is_empty() && size.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid chunk size"
        );
        let size = u64::from_str_radix(size, 16).context("invalid chunk size")?;
        if size == 0 {
            let mut trailer_bytes = 0usize;
            let mut trailer = String::new();
            loop {
                let read = read_limited_line(reader, MAX_LINE, &mut trailer)?;
                ensure!(read > 0, "connection closed inside the chunked trailers");
                trailer_bytes = trailer_bytes.saturating_add(read);
                ensure!(
                    trailer_bytes <= MAX_HEADERS,
                    "chunked trailers are too large"
                );
                if trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            return Ok(Some(body));
        }
        let total = (body.len() as u64)
            .checked_add(size)
            .context("chunked body length overflow")?;
        if total > max_body {
            return Ok(None);
        }
        let start = body.len();
        let end = usize::try_from(total).context("chunked body is too large")?;
        body.resize(end, 0);
        reader
            .read_exact(
                body.get_mut(start..end)
                    .context("chunked body range is invalid")?,
            )
            .context("could not read a chunk")?;
        let mut terminator = [0u8; 2];
        reader
            .read_exact(&mut terminator)
            .context("could not read the chunk terminator")?;
        ensure!(terminator == *b"\r\n", "invalid chunk terminator");
    }
}

fn read_body<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    head: &Head,
    max_body: u64,
) -> Result<Option<Vec<u8>>> {
    if head.chunked()? {
        if head.expects_continue()? && head.version >= HTTPVersion(1, 1) {
            writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            writer.flush()?;
        }
        return read_chunked(reader, max_body);
    }
    let Some(length) = head.content_length()? else {
        return Ok(Some(Vec::new()));
    };
    if length > max_body {
        return Ok(None);
    }
    if length > 0 && head.expects_continue()? && head.version >= HTTPVersion(1, 1) {
        writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        writer.flush()?;
    }
    let capacity = usize::try_from(length).context("request body is too large")?;
    let mut body = Vec::with_capacity(capacity);
    reader
        .by_ref()
        .take(length)
        .read_to_end(&mut body)
        .context("could not read the request body")?;
    ensure!(body.len() as u64 == length, "request body ended early");
    Ok(Some(body))
}

struct DeadlineStream {
    stream: TcpStream,
    deadline: Instant,
}

impl Read for DeadlineStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "request timed out"));
        }
        self.stream.set_read_timeout(Some(remaining))?;
        match self.stream.read(buffer) {
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Err(io::Error::new(io::ErrorKind::TimedOut, "request timed out"))
            }
            result => result,
        }
    }
}

fn open_request(
    stream: TcpStream,
    request_timeout: Duration,
    write_timeout: Duration,
) -> Result<(BufReader<DeadlineStream>, TcpStream)> {
    let writer = stream
        .try_clone()
        .context("could not clone the connection")?;
    writer
        .set_write_timeout(Some(write_timeout))
        .context("could not set the response write timeout")?;
    let deadline = Instant::now()
        .checked_add(request_timeout)
        .context("request timeout is too large")?;
    let reader = BufReader::new(DeadlineStream { stream, deadline });
    Ok((reader, writer))
}

fn timed_out(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|error| error.kind() == io::ErrorKind::TimedOut)
    })
}

fn serve_connection(
    session: &mut Session<'_>,
    stream: TcpStream,
    index: &mut usize,
    max_body: u64,
    max_images: usize,
) -> Result<()> {
    let (mut reader, mut writer) = open_request(stream, REQUEST_TIMEOUT, WRITE_TIMEOUT)?;
    let head = match read_head(&mut reader) {
        Ok(Some(head)) => head,
        Ok(None) => return Ok(()),
        Err(error) => {
            let code = if timed_out(&error) { 408 } else { 400 };
            return failure(&mut writer, Api::OpenAi, code, &format!("{error:#}"));
        }
    };
    if let Err(error) = head.validate() {
        return failure(&mut writer, head.api(), 400, &format!("{error:#}"));
    }
    let body = if reads_body(&head) {
        match read_body(&mut reader, &mut writer, &head, max_body) {
            Ok(Some(body)) => body,
            Ok(None) => {
                return failure(&mut writer, head.api(), 413, &too_large(max_body));
            }
            Err(error) => {
                let code = if timed_out(&error) { 408 } else { 400 };
                return failure(&mut writer, head.api(), code, &format!("{error:#}"));
            }
        }
    } else {
        Vec::new()
    };
    let request_index = *index;
    *index = index.saturating_add(1);
    handle(session, head, &body, &mut writer, request_index, max_images)
}

fn handle(
    session: &mut Session<'_>,
    head: Head,
    body: &[u8],
    writer: &mut TcpStream,
    index: usize,
    max_images: usize,
) -> Result<()> {
    let endpoint = endpoint(&head.url);
    let api = match (&head.method, endpoint) {
        (&Method::Get, "/v1/models") => {
            respond_json(
                writer,
                200,
                json!({
                    "object": "list", "data": [{
                        "id": MODEL, "object": "model", "created": 0, "owned_by": "bucle",
                        // vLLM's name for the context limit, which some clients read.
                        "max_model_len": session.capacity()
                    }]
                }),
            )?;
            return Ok(());
        }
        (&Method::Post, "/v1/chat/completions") => Api::OpenAi,
        (&Method::Post, "/v1/messages") => Api::Anthropic,
        _ => {
            failure(writer, Api::OpenAi, 404, "unknown endpoint")?;
            return Ok(());
        }
    };
    let accept = if session.has_vision() {
        Images::Accept { max: max_images }
    } else {
        Images::Note
    };
    let parsed = parse_request(api, body, accept);
    let mut parsed = match parsed {
        Ok(parsed) => parsed,
        Err(error) => {
            failure(writer, api, 400, &format!("{error:#}"))?;
            return Ok(());
        }
    };
    if parsed.stream && head.version < HTTPVersion(1, 1) {
        failure(writer, api, 400, "streaming requires HTTP/1.1")?;
        return Ok(());
    }
    let images = std::mem::take(&mut parsed.images)
        .iter()
        .enumerate()
        .map(|(index, bytes)| {
            session
                .image(bytes)
                .with_context(|| format!("image {}", index + 1))
        })
        .collect::<Result<Vec<_>>>();
    let images = match images {
        Ok(images) => images,
        Err(error) => {
            failure(writer, api, 400, &format!("{error:#}"))?;
            return Ok(());
        }
    };
    let prepared = match session.prepare_with_images(
        &parsed.messages,
        parsed.tools.as_ref(),
        parsed.effort.as_ref(),
        &parsed.options,
        &images,
    ) {
        Ok(prepared) => prepared,
        Err(error) => {
            failure(writer, api, 400, &format!("{error:#}"))?;
            return Ok(());
        }
    };
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let prefix = match api {
        Api::OpenAi => "chatcmpl",
        Api::Anthropic => "msg",
    };
    let reply = Reply {
        api,
        stamp,
        id: format!("{prefix}_{stamp}_{index}"),
        serial: format!("{stamp}_{index}"),
        prompt: prepared.prompt_tokens(),
        include_usage: parsed.include_usage,
    };
    if parsed.stream {
        stream_request(
            session,
            Box::new(
                writer
                    .try_clone()
                    .context("could not clone the connection")?,
            ),
            prepared,
            &reply,
        )?;
        return Ok(());
    }
    match session.generate(prepared, |_, _| Ok(())) {
        Ok(result) => {
            log_rejected(&reply, &result);
            respond_json(writer, 200, reply.response(&result))
        }
        Err(error) => {
            eprintln!("generation failed: {error:#}");
            failure(writer, api, 500, "generation failed")
        }
    }
}

/// Malformed calls reach the client as text; count them before deciding whether
/// decoding needs a tool-call guard.
fn log_rejected(reply: &Reply, result: &Completion) {
    for block in &result.rejected_tool_blocks {
        eprintln!(
            "{}: tool block did not parse, returned as text: {block:?}",
            reply.id
        );
    }
}

fn respond_json(writer: &mut TcpStream, code: u16, body: Value) -> Result<()> {
    let body = body.to_string();
    write!(
        writer,
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        code,
        StatusCode(code).default_reason_phrase(),
        body.len()
    )?;
    writer.write_all(body.as_bytes())?;
    writer.flush()?;
    Ok(())
}

fn unsupported_controls(body: &Map<String, Value>, api: Api) -> Result<()> {
    let present = |name: &str| body.get(name).filter(|value| !value.is_null());
    if let Some(choice) = present("tool_choice") {
        let auto = match api {
            Api::OpenAi => choice == "auto",
            Api::Anthropic => {
                choice.get("type").and_then(Value::as_str) == Some("auto")
                    && choice
                        .get("disable_parallel_tool_use")
                        .is_none_or(|value| value == false)
            }
        };
        ensure!(auto, "tool_choice is not supported; only auto is: {choice}");
    }
    if let Some(parallel) = present("parallel_tool_calls") {
        ensure!(
            parallel == true,
            "parallel_tool_calls false is not supported"
        );
    }
    if let Some(format) = present("response_format") {
        ensure!(
            format.get("type").and_then(Value::as_str) == Some("text"),
            "response_format is not supported; only text is: {format}"
        );
    }
    if let Some(bias) = present("logit_bias") {
        ensure!(
            bias.as_object().is_some_and(Map::is_empty),
            "logit_bias is not supported"
        );
    }
    if let Some(count) = present("n") {
        ensure!(count == 1, "n must be 1");
    }
    for penalty in ["presence_penalty", "frequency_penalty"] {
        if let Some(value) = present(penalty) {
            ensure!(value.as_f64() == Some(0.0), "{penalty} is not supported");
        }
    }
    Ok(())
}

fn thinking_effort(thinking: &Value) -> Result<Option<Value>> {
    let kind = thinking
        .get("type")
        .and_then(Value::as_str)
        .with_context(|| format!("thinking must have a string type: {thinking}"))?;
    match kind {
        "disabled" => Ok(Some(json!("none"))),
        "enabled" => {
            ensure!(
                thinking.get("budget_tokens").is_some_and(Value::is_u64),
                "thinking.budget_tokens must be a nonnegative integer"
            );
            Ok(None)
        }
        "adaptive" => Ok(None),
        other => bail!("unsupported thinking type {other}; use disabled, enabled or adaptive"),
    }
}

fn error_body(api: Api, code: u16, message: &str) -> Value {
    let kind = match (api, code) {
        (Api::Anthropic, 413) => "request_too_large",
        (_, code) if code < 500 => "invalid_request_error",
        _ => "api_error",
    };
    let error = json!({"type": kind, "message": message});
    match api {
        Api::OpenAi => json!({"error": error}),
        Api::Anthropic => json!({"type": "error", "error": error}),
    }
}

fn failure(writer: &mut TcpStream, api: Api, code: u16, message: &str) -> Result<()> {
    respond_json(writer, code, error_body(api, code, message))
}

struct Reply {
    api: Api,
    stamp: u64,
    id: String,
    serial: String,
    prompt: usize,
    include_usage: bool,
}

impl Reply {
    fn reason(&self, result: &Completion) -> &'static str {
        let calls = !result.tool_calls.is_empty();
        match (
            self.api,
            result.length_limited,
            result.stop.is_some(),
            calls,
        ) {
            (Api::OpenAi, true, _, _) => "length",
            (Api::OpenAi, false, false, true) => "tool_calls",
            (Api::OpenAi, false, _, _) => "stop",
            (Api::Anthropic, true, _, _) => "max_tokens",
            (Api::Anthropic, false, true, _) => "stop_sequence",
            (Api::Anthropic, false, false, true) => "tool_use",
            (Api::Anthropic, false, false, false) => "end_turn",
        }
    }

    fn tool_id(&self, index: usize) -> String {
        let prefix = match self.api {
            Api::OpenAi => "call",
            Api::Anthropic => "toolu",
        };
        format!("{prefix}_{}_{index}", self.serial)
    }

    /// OpenAI sends arguments as a JSON string, Anthropic as an object.
    fn tool_call(&self, index: usize, call: &ToolCall) -> Value {
        match self.api {
            Api::OpenAi => json!({
                "id": self.tool_id(index), "type": "function",
                "function": {"name": call.name, "arguments": call.arguments.to_string()}
            }),
            Api::Anthropic => json!({
                "type": "tool_use", "id": self.tool_id(index), "name": call.name, "input": call.arguments
            }),
        }
    }

    fn response(&self, result: &Completion) -> Value {
        let reason = self.reason(result);
        let calls: Vec<_> = (result.tool_calls.iter().enumerate())
            .map(|(index, call)| self.tool_call(index, call))
            .collect();
        match self.api {
            Api::OpenAi => {
                let mut message = Map::new();
                message.insert("role".to_owned(), json!("assistant"));
                let content = if result.answer.is_empty() && !calls.is_empty() {
                    Value::Null
                } else {
                    json!(result.answer)
                };
                message.insert("content".to_owned(), content);
                if !result.reasoning.is_empty() {
                    message.insert("reasoning_content".to_owned(), json!(result.reasoning));
                }
                if !calls.is_empty() {
                    message.insert("tool_calls".to_owned(), Value::Array(calls));
                }
                self.openai_response(Value::Object(message), reason, result)
            }
            Api::Anthropic => {
                let mut content = Vec::new();
                if !result.reasoning.is_empty() {
                    content.push(json!({
                        "type": "thinking", "thinking": result.reasoning, "signature": ""
                    }));
                }
                if !result.answer.is_empty() || calls.is_empty() {
                    content.push(json!({"type": "text", "text": result.answer}));
                }
                content.extend(calls);
                json!({
                    "id": self.id, "type": "message", "role": "assistant", "model": MODEL,
                    "content": content,
                    "stop_reason": reason, "stop_sequence": result.stop,
                    "usage": {"input_tokens": self.prompt, "output_tokens": result.generated}
                })
            }
        }
    }

    fn openai_response(&self, message: Value, reason: &str, result: &Completion) -> Value {
        json!({
            "id": self.id, "object": "chat.completion", "created": self.stamp, "model": MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            "usage": self.openai_usage(result)
        })
    }

    fn openai_usage(&self, result: &Completion) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": result.generated,
               "total_tokens": self.prompt + result.generated,
               "prompt_tokens_details": {"cached_tokens": result.cached_prompt}})
    }

    fn chunk(&self, delta: Value, reason: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.stamp, "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})
    }

    fn start(&self, sender: &mut Events) -> Result<()> {
        match self.api {
            Api::OpenAi => event(sender, None, self.chunk(json!({"role": "assistant"}), None)),
            Api::Anthropic => event(
                sender,
                Some("message_start"),
                json!({
                    "type": "message_start", "message": {
                        "id": self.id, "type": "message", "role": "assistant", "model": MODEL, "content": [],
                        "stop_reason": null, "stop_sequence": null,
                        "usage": {"input_tokens": self.prompt, "output_tokens": 0}
                    }
                }),
            ),
        }
    }

    fn text(&self, sender: &mut Events, channel: Channel, text: &str) -> Result<()> {
        match self.api {
            Api::OpenAi => {
                let delta = if channel == Channel::Answer {
                    json!({"content": text})
                } else {
                    json!({"reasoning_content": text})
                };
                event(sender, None, self.chunk(delta, None))
            }
            Api::Anthropic if channel == Channel::Answer => {
                sender.close_thinking()?;
                let index = sender.open_text()?;
                event(
                    sender,
                    Some("content_block_delta"),
                    json!({
                        "type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}
                    }),
                )
            }
            Api::Anthropic => {
                sender.close_text()?;
                let index = sender.open_thinking()?;
                event(
                    sender,
                    Some("content_block_delta"),
                    json!({
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "thinking_delta", "thinking": text}
                    }),
                )
            }
        }
    }

    fn tool(&self, sender: &mut Events, index: usize, call: &ToolCall) -> Result<()> {
        match self.api {
            Api::OpenAi => {
                let mut delta = self.tool_call(index, call);
                if let Some(fields) = delta.as_object_mut() {
                    fields.insert("index".to_owned(), json!(index));
                }
                event(
                    sender,
                    None,
                    self.chunk(json!({"tool_calls": [delta]}), None),
                )
            }
            Api::Anthropic => {
                sender.close_thinking()?;
                sender.close_text()?;
                let block = sender.blocks;
                sender.blocks += 1;
                let start = json!({
                    "type": "tool_use", "id": self.tool_id(index), "name": call.name, "input": {}
                });
                event(
                    sender,
                    Some("content_block_start"),
                    json!({"type": "content_block_start", "index": block, "content_block": start}),
                )?;
                event(
                    sender,
                    Some("content_block_delta"),
                    json!({
                        "type": "content_block_delta", "index": block,
                        "delta": {"type": "input_json_delta", "partial_json": call.arguments.to_string()}
                    }),
                )?;
                event(
                    sender,
                    Some("content_block_stop"),
                    json!({"type": "content_block_stop", "index": block}),
                )
            }
        }
    }

    fn finish(&self, sender: &mut Events, result: &Completion) -> Result<()> {
        let reason = self.reason(result);
        match self.api {
            Api::OpenAi => {
                event(sender, None, self.chunk(json!({}), Some(reason)))?;
                if self.include_usage {
                    let usage = json!({
                        "id": self.id, "object": "chat.completion.chunk", "created": self.stamp,
                        "model": MODEL, "choices": [], "usage": self.openai_usage(result)
                    });
                    event(sender, None, usage)?;
                }
                sender.send("data: [DONE]\n\n")
            }
            Api::Anthropic => {
                sender.close_thinking()?;
                // Clients expect at least one content block.
                if sender.blocks == 0 {
                    sender.open_text()?;
                }
                sender.close_text()?;
                event(
                    sender,
                    Some("message_delta"),
                    json!({
                        "type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": result.stop},
                        "usage": {"output_tokens": result.generated}
                    }),
                )?;
                event(
                    sender,
                    Some("message_stop"),
                    json!({"type": "message_stop"}),
                )
            }
        }
    }
}

fn event(sender: &mut Events, name: Option<&str>, value: Value) -> Result<()> {
    let prefix = name.map_or_else(String::new, |name| format!("event: {name}\n"));
    sender.send(&format!("{prefix}data: {value}\n\n"))
}

fn stream_request(
    session: &mut Session<'_>,
    writer: Box<dyn Write>,
    prepared: Prepared<'_>,
    reply: &Reply,
) -> Result<()> {
    let mut sender = Events {
        writer,
        blocks: 0,
        text: None,
        thinking: None,
    };
    // tiny_http's response reader buffers output. Flush each chunk explicitly
    // so a client sees short deltas before the end of generation.
    sender.writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n")?;
    reply.start(&mut sender)?;
    match session.generate_observed(prepared, |update| match update {
        GenerationEvent::Text(channel, text) => reply.text(&mut sender, channel, text),
        GenerationEvent::ToolCall(index, call) => reply.tool(&mut sender, index, call),
    }) {
        Ok(completion) => {
            log_rejected(reply, &completion);
            reply.finish(&mut sender, &completion)?;
        }
        Err(error) => {
            eprintln!("stream generation failed: {error:#}");
            let name = matches!(reply.api, Api::Anthropic).then_some("error");
            event(
                &mut sender,
                name,
                error_body(reply.api, 500, "generation failed"),
            )?;
        }
    }
    sender.writer.write_all(b"0\r\n\r\n")?;
    sender.writer.flush()?;
    Ok(())
}

struct Events {
    writer: Box<dyn Write>,
    /// Anthropic content blocks started so far; blocks open and close in order.
    blocks: usize,
    /// The index of the open Anthropic text block.
    text: Option<usize>,
    thinking: Option<usize>,
}

impl Events {
    fn send(&mut self, event: &str) -> Result<()> {
        write!(self.writer, "{:x}\r\n{event}\r\n", event.len())?;
        self.writer.flush()?;
        Ok(())
    }

    fn open_text(&mut self) -> Result<usize> {
        if let Some(index) = self.text {
            return Ok(index);
        }
        let index = self.blocks;
        self.blocks += 1;
        self.text = Some(index);
        let start = json!({
            "type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}
        });
        event(self, Some("content_block_start"), start)?;
        Ok(index)
    }

    fn close_text(&mut self) -> Result<()> {
        if let Some(index) = self.text.take() {
            event(
                self,
                Some("content_block_stop"),
                json!({"type": "content_block_stop", "index": index}),
            )?;
        }
        Ok(())
    }

    fn open_thinking(&mut self) -> Result<usize> {
        if let Some(index) = self.thinking {
            return Ok(index);
        }
        let index = self.blocks;
        self.blocks += 1;
        self.thinking = Some(index);
        let start = json!({
            "type": "content_block_start", "index": index,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}
        });
        event(self, Some("content_block_start"), start)?;
        Ok(index)
    }

    fn close_thinking(&mut self) -> Result<()> {
        if let Some(index) = self.thinking.take() {
            event(
                self,
                Some("content_block_delta"),
                json!({
                    "type": "content_block_delta", "index": index,
                    "delta": {"type": "signature_delta", "signature": ""}
                }),
            )?;
            event(
                self,
                Some("content_block_stop"),
                json!({"type": "content_block_stop", "index": index}),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Cursor,
        sync::{Arc, Mutex},
    };

    use super::*;

    fn request(api: Api, fields: Value) -> Result<ChatRequest> {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        if let (Some(body), Value::Object(fields)) = (body.as_object_mut(), fields) {
            body.extend(fields);
        }
        ChatRequest::parse(body, api, Images::Note)
    }

    #[derive(Clone)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0
                .lock()
                .map_err(|_| io::Error::other("capture is poisoned"))?
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn sse_events(bytes: &[u8]) -> Result<Vec<(String, Value)>> {
        let text = std::str::from_utf8(bytes).context("stream is not UTF-8")?;
        let mut name = String::new();
        let mut events = Vec::new();
        for line in text.lines() {
            if let Some(event) = line.strip_prefix("event: ") {
                name = event.to_owned();
            } else if let Some(data) = line.strip_prefix("data: ") {
                events.push((std::mem::take(&mut name), serde_json::from_str(data)?));
            }
        }
        Ok(events)
    }

    #[test]
    fn stream_null_and_anthropic_system_null_are_accepted() -> Result<()> {
        let parsed = request(Api::OpenAi, json!({"stream": null}))?;
        assert!(!parsed.stream);
        let anthropic = request(Api::Anthropic, json!({"system": null}))?;
        let messages = anthropic.messages.as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        Ok(())
    }

    #[test]
    fn anthropic_reply_includes_reasoning() {
        let reply = Reply {
            api: Api::Anthropic,
            stamp: 0,
            id: "msg_1".into(),
            serial: "1".into(),
            prompt: 4,
            include_usage: false,
        };
        let completion = Completion {
            reasoning: "step by step".into(),
            answer: "42".into(),
            tool_calls: Vec::new(),
            stop: None,
            length_limited: false,
            generated: 5,
            cached_prompt: 0,
            rejected_tool_blocks: Vec::new(),
        };
        let response = reply.response(&completion);
        let content = response["content"].as_array().unwrap();
        assert!(
            content
                .iter()
                .any(|block| block["type"] == "thinking" && block["thinking"] == "step by step"),
            "{content:?}"
        );
    }

    #[test]
    fn anthropic_stream_sends_thinking_before_text_and_tools() -> Result<()> {
        let reply = Reply {
            api: Api::Anthropic,
            stamp: 0,
            id: "msg_1".into(),
            serial: "1".into(),
            prompt: 4,
            include_usage: false,
        };
        let completion = Completion {
            reasoning: "step by step".into(),
            answer: "42".into(),
            tool_calls: vec![ToolCall {
                name: "forecast".into(),
                arguments: json!({}),
            }],
            stop: None,
            length_limited: false,
            generated: 7,
            cached_prompt: 0,
            rejected_tool_blocks: Vec::new(),
        };
        let output = Arc::new(Mutex::new(Vec::new()));
        let mut sender = Events {
            writer: Box::new(Capture(output.clone())),
            blocks: 0,
            text: None,
            thinking: None,
        };
        reply.start(&mut sender)?;
        reply.text(&mut sender, Channel::Reasoning, "step ")?;
        reply.text(&mut sender, Channel::Reasoning, "by step")?;
        reply.text(&mut sender, Channel::Answer, "42")?;
        reply.tool(&mut sender, 0, &completion.tool_calls[0])?;
        reply.finish(&mut sender, &completion)?;
        sender.writer.flush()?;
        let bytes = output.lock().expect("capture").clone();
        let events = sse_events(&bytes)?;
        let sequence: Vec<_> = events
            .iter()
            .map(|(name, value)| {
                value["delta"]["type"]
                    .as_str()
                    .map_or_else(|| name.clone(), |delta| format!("{name}:{delta}"))
            })
            .collect();
        assert_eq!(
            sequence,
            [
                "message_start",
                "content_block_start",
                "content_block_delta:thinking_delta",
                "content_block_delta:thinking_delta",
                "content_block_delta:signature_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta:text_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta:input_json_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        let values: Vec<_> = events.iter().map(|(_, value)| value).collect();
        assert_eq!(values[1]["index"], 0);
        assert_eq!(
            values[1]["content_block"],
            json!({"type": "thinking", "thinking": "", "signature": ""})
        );
        assert_eq!(values[2]["index"], 0);
        assert_eq!(values[2]["delta"]["thinking"], "step ");
        assert_eq!(values[3]["index"], 0);
        assert_eq!(values[3]["delta"]["thinking"], "by step");
        assert_eq!(values[4]["index"], 0);
        assert_eq!(values[4]["delta"]["signature"], "");
        assert_eq!(values[5]["index"], 0);
        assert_eq!(values[6]["index"], 1);
        assert_eq!(values[6]["content_block"]["type"], "text");
        assert_eq!(values[7]["index"], 1);
        assert_eq!(values[7]["delta"]["text"], "42");
        assert_eq!(values[8]["index"], 1);
        assert_eq!(values[9]["index"], 2);
        assert_eq!(values[9]["content_block"]["type"], "tool_use");
        assert_eq!(values[10]["index"], 2);
        assert_eq!(values[11]["index"], 2);
        assert_eq!(values[12]["delta"]["stop_reason"], "tool_use");
        assert_eq!(values[12]["usage"]["output_tokens"], 7);
        Ok(())
    }

    #[test]
    fn anthropic_thinking_controls_map_to_effort() -> Result<()> {
        assert_eq!(
            request(Api::Anthropic, json!({"thinking": {"type": "disabled"}}))?.effort,
            Some(json!("none"))
        );
        assert_eq!(
            request(
                Api::Anthropic,
                json!({"thinking": {"type": "enabled", "budget_tokens": 1024}})
            )?
            .effort,
            None
        );
        assert_eq!(
            request(Api::Anthropic, json!({"thinking": {"type": "adaptive"}}))?.effort,
            None
        );
        assert_eq!(
            request(
                Api::Anthropic,
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"})
            )?
            .effort,
            Some(json!("high"))
        );
        let error = request(Api::Anthropic, json!({"thinking": {"type": "sometimes"}}))
            .err()
            .map(|error| error.to_string());
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("thinking")),
            "{error:?}"
        );
        Ok(())
    }

    #[test]
    fn anthropic_tool_result_errors_are_prefixed_and_validated() -> Result<()> {
        let tool_result = |is_error: Value| {
            let mut block = json!({
                "type": "tool_result", "tool_use_id": "toolu_1", "content": "boom"
            });
            block
                .as_object_mut()
                .expect("tool result")
                .insert("is_error".to_owned(), is_error);
            request(
                Api::Anthropic,
                json!({"messages": [{"role": "user", "content": [block]}]}),
            )
        };
        let parsed = tool_result(json!(true))?;
        assert_eq!(parsed.messages[0]["role"], "tool");
        assert_eq!(parsed.messages[0]["content"], "Error: boom");
        assert_eq!(tool_result(json!(false))?.messages[0]["content"], "boom");
        let parsed = request(
            Api::Anthropic,
            json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "boom"}
            ]}]}),
        )?;
        assert_eq!(parsed.messages[0]["content"], "boom");
        let error = tool_result(json!("yes"))
            .err()
            .map(|error| error.to_string());
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("is_error")),
            "{error:?}"
        );
        Ok(())
    }

    #[test]
    fn anthropic_error_tool_result_with_leading_image_gets_an_error_part() -> Result<()> {
        let parsed = request(
            Api::Anthropic,
            json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call", "is_error": true, "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "BBBB"
                    }},
                    {"type": "text", "text": "x"},
                ]},
            ]}]}),
        )?;
        assert_eq!(
            parsed.messages,
            json!([{"role": "tool", "tool_call_id": "call", "content": [
                {"type": "text", "text": "Error:"},
                {"type": "text", "text": IMAGE_OMITTED},
                {"type": "text", "text": "x"},
            ]}])
        );
        Ok(())
    }

    #[test]
    fn default_controls_are_accepted() -> Result<()> {
        request(
            Api::OpenAi,
            json!({"tool_choice": "auto", "parallel_tool_calls": true,
                   "response_format": {"type": "text"}, "logit_bias": {}, "n": 1,
                   "presence_penalty": 0, "frequency_penalty": 0.0}),
        )?;
        request(Api::Anthropic, json!({"tool_choice": {"type": "auto"}}))?;
        request(
            Api::OpenAi,
            json!({"tool_choice": null, "logit_bias": null}),
        )?;
        Ok(())
    }

    #[test]
    fn controls_that_change_generation_are_rejected() {
        for (api, fields, name) in [
            (
                Api::OpenAi,
                json!({"tool_choice": "required"}),
                "tool_choice",
            ),
            (Api::OpenAi, json!({"tool_choice": "none"}), "tool_choice"),
            (
                Api::Anthropic,
                json!({"tool_choice": {"type": "any"}}),
                "tool_choice",
            ),
            (
                Api::Anthropic,
                json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}),
                "tool_choice",
            ),
            (
                Api::OpenAi,
                json!({"parallel_tool_calls": false}),
                "parallel_tool_calls",
            ),
            (
                Api::OpenAi,
                json!({"response_format": {"type": "json_object"}}),
                "response_format",
            ),
            (Api::OpenAi, json!({"logit_bias": {"42": 5}}), "logit_bias"),
            (Api::OpenAi, json!({"n": 2}), "n must be 1"),
            (
                Api::OpenAi,
                json!({"presence_penalty": 0.5}),
                "presence_penalty",
            ),
            (
                Api::OpenAi,
                json!({"frequency_penalty": 1}),
                "frequency_penalty",
            ),
        ] {
            let error = request(api, fields).err().map(|error| error.to_string());
            assert!(
                error.as_deref().is_some_and(|error| error.contains(name)),
                "{name}: {error:?}"
            );
        }
    }

    #[test]
    fn absent_token_limit_uses_the_remaining_context() -> Result<()> {
        assert_eq!(
            request(Api::OpenAi, json!({}))?.options.max_tokens,
            usize::MAX
        );
        assert_eq!(
            request(Api::Anthropic, json!({}))?.options.max_tokens,
            usize::MAX
        );
        Ok(())
    }

    #[test]
    fn explicit_token_limit_wins() -> Result<()> {
        assert_eq!(
            request(Api::OpenAi, json!({"max_tokens": 64}))?
                .options
                .max_tokens,
            64
        );
        assert_eq!(
            request(
                Api::OpenAi,
                json!({"max_tokens": 64, "max_completion_tokens": 32})
            )?
            .options
            .max_tokens,
            32
        );
        Ok(())
    }

    #[test]
    fn negative_token_limits_are_rejected() {
        assert!(request(Api::OpenAi, json!({"max_tokens": -1})).is_err());
        assert!(request(Api::OpenAi, json!({"max_completion_tokens": -1})).is_err());
    }

    #[test]
    fn requests_without_a_seed_sample_different_tokens() -> Result<()> {
        let sample = |api, fields| -> Result<Vec<_>> {
            let mut sampler = bucle_tokens::Sampler::new(request(api, fields)?.options.sampling)?;
            (0..16).map(|_| sampler.sample(&[0.0; 256])).collect()
        };
        for api in [Api::OpenAi, Api::Anthropic] {
            let fields = json!({"temperature": 1.0});
            let first = sample(api, fields.clone())?;
            assert_ne!(first, sample(api, fields)?);
            assert_ne!(
                first,
                sample(api, json!({"temperature": 1.0, "seed": null}))?
            );
        }
        Ok(())
    }

    #[test]
    fn explicit_sampling_seeds_are_preserved_and_validated() -> Result<()> {
        for seed in [0, 42, u64::MAX] {
            let fields = json!({"temperature": 1.0, "seed": seed});
            let sampling = request(Api::OpenAi, fields.clone())?.options.sampling;
            let repeated = request(Api::OpenAi, fields)?.options.sampling;
            assert_eq!(sampling.seed, seed);
            assert_eq!(repeated.seed, seed);
        }
        for seed in [json!(-1), json!(0.5), json!("42")] {
            assert!(request(Api::OpenAi, json!({"seed": seed})).is_err());
        }
        Ok(())
    }

    #[test]
    fn tool_call_arguments_parse_and_empty_means_none() -> Result<()> {
        let call = |arguments: &str| {
            json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c", "type": "function", "function": {"name": "list", "arguments": arguments}}
                ]},
            ]})
        };
        let parsed_arguments = |arguments: &str| -> Result<Value> {
            let parsed = ChatRequest::parse(call(arguments), Api::OpenAi, Images::Note)?;
            parsed
                .messages
                .pointer("/1/tool_calls/0/function/arguments")
                .cloned()
                .context("arguments")
        };
        assert_eq!(parsed_arguments("")?, json!({}));
        assert_eq!(parsed_arguments(" \n")?, json!({}));
        assert_eq!(parsed_arguments(r#"{"path":"."}"#)?, json!({"path": "."}));
        assert!(parsed_arguments("{").is_err());
        Ok(())
    }

    #[test]
    fn anthropic_conversation_empty_after_conversion_is_rejected() {
        let error = request(
            Api::Anthropic,
            json!({"messages": [{"role": "user", "content": []}]}),
        )
        .err()
        .map(|error| error.to_string());
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("messages must not be empty")),
            "{error:?}"
        );
    }

    #[test]
    fn openai_image_parts_become_a_text_note() -> Result<()> {
        let parsed = request(
            Api::OpenAi,
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "before"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "middle"},
                {"type": "input_image", "image_url": "data:image/png;base64,BBBB"},
                {"type": "text", "text": "after"},
            ]}]}),
        )?;
        assert_eq!(
            parsed.messages.pointer("/0/content"),
            Some(&json!([
                {"type": "text", "text": "before"},
                {"type": "text", "text": IMAGE_OMITTED},
                {"type": "text", "text": "middle"},
                {"type": "text", "text": IMAGE_OMITTED},
                {"type": "text", "text": "after"},
            ]))
        );
        Ok(())
    }

    fn accept(api: Api, max: usize, messages: Value) -> Result<ChatRequest> {
        ChatRequest::parse(json!({"messages": messages}), api, Images::Accept { max })
    }

    #[test]
    fn openai_images_in_user_and_tool_messages_are_decoded_in_order() -> Result<()> {
        let parsed = accept(
            Api::OpenAi,
            4,
            json!([
                {"role": "user", "content": [
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAEC", "detail": "high"}},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,AwQF"},
                ]},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call", "type": "function",
                     "function": {"name": "screenshot", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,\nBgcI\n"}},
                    {"type": "image", "image": "data:image/webp;BASE64,CQo"},
                ]},
            ]),
        )?;
        assert_eq!(
            parsed.images,
            [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8], vec![9, 10]]
        );
        assert_eq!(
            parsed.messages.pointer("/0/content"),
            Some(&json!([
                {"type": "text", "text": "compare"},
                {"type": "image"},
                {"type": "image"},
            ]))
        );
        assert_eq!(
            parsed.messages.pointer("/2/content"),
            Some(&json!([{"type": "image"}, {"type": "image"}]))
        );
        Ok(())
    }

    #[test]
    fn anthropic_images_in_user_messages_and_tool_results_are_decoded_in_order() -> Result<()> {
        let image = |data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
        let parsed = accept(
            Api::Anthropic,
            3,
            json!([
                {"role": "user", "content": [{"type": "text", "text": "look"}, image("AAE=")]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": [image("AgM=")]},
                    {"type": "text", "text": "and this"},
                    image("BAU="),
                ]},
            ]),
        )?;
        assert_eq!(parsed.images, [vec![0, 1], vec![2, 3], vec![4, 5]]);
        assert_eq!(
            parsed.messages.pointer("/0/content/1"),
            Some(&json!({"type": "image"}))
        );
        assert_eq!(
            parsed.messages.pointer("/2"),
            Some(
                &json!({"role": "tool", "tool_call_id": "toolu_1", "content": [
                    {"type": "text", "text": "Error:"}, {"type": "image"}
                ]})
            )
        );
        assert_eq!(
            parsed.messages.pointer("/3/content"),
            Some(&json!([{"type": "text", "text": "and this"}, {"type": "image"}]))
        );
        Ok(())
    }

    #[test]
    fn bad_images_are_rejected_with_a_reason() {
        let user = |part: Value| json!([{"role": "user", "content": [part]}]);
        let error = |api, part| {
            accept(api, 4, user(part))
                .err()
                .map(|error| format!("{error:#}"))
                .unwrap_or_default()
        };
        let openai = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        let anthropic = |source: Value| json!({"type": "image", "source": source});
        assert!(error(Api::OpenAi, openai("data:image/png;base64,@@@")).contains("invalid base64"));
        assert!(error(Api::OpenAi, openai("data:image/png;base64,")).contains("empty"));
        assert!(error(Api::OpenAi, openai("data:image/png,AAEC")).contains("must be base64"));
        assert!(error(Api::OpenAi, openai("data:image/png;base64")).contains("no comma"));
        assert!(error(Api::OpenAi, openai("https://example.com/a.png")).contains("not fetched"));
        assert!(error(Api::OpenAi, openai("HTTP://example.com/a.png")).contains("not fetched"));
        assert!(error(Api::OpenAi, openai("file:///etc/passwd")).contains("data: URL"));
        assert!(error(Api::OpenAi, json!({"type": "image_url"})).contains("no image_url"));
        assert!(
            error(Api::OpenAi, json!({"type": "image_url", "image_url": {}})).contains("no url")
        );
        assert!(
            error(
                Api::Anthropic,
                anthropic(json!({"type": "url", "url": "https://example.com/a.png"}))
            )
            .contains("not fetched")
        );
        assert!(
            error(
                Api::Anthropic,
                anthropic(json!({"type": "file", "file_id": "f"}))
            )
            .contains("file")
        );
        assert!(
            error(Api::Anthropic, anthropic(json!({"type": "base64"}))).contains("no base64 data")
        );
        assert!(error(Api::Anthropic, anthropic(json!({"data": "AAEC"}))).contains("no type"));
        assert!(
            error(
                Api::Anthropic,
                anthropic(json!({"type": "base64", "data": "AA!C"}))
            )
            .contains("image 1")
        );
    }

    #[test]
    fn image_count_is_limited_per_request() -> Result<()> {
        let part = json!({"type": "image_url", "image_url": "data:image/png;base64,AAEC"});
        let messages = json!([
            {"role": "user", "content": [part.clone(), part.clone()]},
            {"role": "user", "content": [part]},
        ]);
        assert_eq!(accept(Api::OpenAi, 3, messages.clone())?.images.len(), 3);
        let error = accept(Api::OpenAi, 2, messages)
            .err()
            .context("expected a limit error")?;
        assert!(format!("{error:#}").contains("at most 2 images"));
        Ok(())
    }

    #[test]
    fn openai_tool_image_parts_become_a_text_note() -> Result<()> {
        let parsed = request(
            Api::OpenAi,
            json!({"messages": [
                {"role": "user", "content": "capture the screen"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call", "type": "function",
                     "function": {"name": "screenshot", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call", "content": [
                    {"type": "image", "image": "data:image/png;base64,CCCC"},
                ]},
            ]}),
        )?;
        assert_eq!(
            parsed.messages.pointer("/2/content"),
            Some(&json!([{"type": "text", "text": IMAGE_OMITTED}]))
        );
        Ok(())
    }

    #[test]
    fn anthropic_user_images_become_a_text_note() -> Result<()> {
        let parsed = request(
            Api::Anthropic,
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "before"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "AAAA"
                }},
                {"type": "text", "text": "after"},
            ]}]}),
        )?;
        assert_eq!(
            parsed.messages.pointer("/0/content"),
            Some(&json!([
                {"type": "text", "text": "before"},
                {"type": "text", "text": IMAGE_OMITTED},
                {"type": "text", "text": "after"},
            ]))
        );
        Ok(())
    }

    #[test]
    fn anthropic_tool_result_images_become_a_text_note() -> Result<()> {
        let parsed = request(
            Api::Anthropic,
            json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call", "content": [
                    {"type": "text", "text": "before"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "BBBB"
                    }},
                    {"type": "text", "text": "after"},
                ]},
            ]}]}),
        )?;
        assert_eq!(
            parsed.messages,
            json!([{"role": "tool", "tool_call_id": "call", "content": [
                {"type": "text", "text": "before"},
                {"type": "text", "text": IMAGE_OMITTED},
                {"type": "text", "text": "after"},
            ]}])
        );
        Ok(())
    }

    #[test]
    fn unsupported_content_parts_are_rejected_by_type() {
        for kind in ["input_audio", "audio", "file", "document", "video"] {
            let error = request(
                Api::OpenAi,
                json!({"messages": [{"role": "user", "content": [{"type": kind}]}]}),
            )
            .err()
            .map(|error| error.to_string());
            assert!(
                error.as_deref().is_some_and(
                    |error| error.contains(&format!("unsupported content part {kind}"))
                ),
                "{kind}: {error:?}"
            );
        }
    }

    #[test]
    fn only_known_post_endpoints_read_the_body() {
        let head = |method, url: &str| Head {
            method,
            url: url.to_owned(),
            version: HTTPVersion(1, 1),
            headers: Vec::new(),
        };
        assert!(reads_body(&head(
            Method::Post,
            "/v1/chat/completions?trace=1"
        )));
        assert!(reads_body(&head(Method::Post, "/v1/messages")));
        assert!(!reads_body(&head(Method::Get, "/v1/models")));
        assert!(!reads_body(&head(Method::Post, "/v1/unknown")));
    }

    #[test]
    fn oversized_declared_body_is_refused_without_reading_it() -> Result<()> {
        use std::time::Duration;

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        let server = std::thread::spawn(move || -> Result<()> {
            let (stream, _) = listener.accept()?;
            let mut writer = stream.try_clone()?;
            let mut reader = BufReader::new(stream);
            let head = read_head(&mut reader)?.context("request head")?;
            assert_eq!(head.content_length()?, Some(1_099_511_627_776));
            failure(&mut writer, head.api(), 413, &too_large(1024))
        });
        let mut client = TcpStream::connect(address)?;
        client.set_read_timeout(Some(Duration::from_secs(2)))?;
        client.write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1099511627776\r\n\r\n",
        )?;
        client.flush()?;
        let mut response = String::new();
        client.read_to_string(&mut response)?;
        assert!(response.starts_with("HTTP/1.1 413 "), "{response}");
        assert!(response.contains("\r\nConnection: close\r\n"), "{response}");
        server
            .join()
            .map_err(|_| anyhow::anyhow!("server thread panicked"))??;
        Ok(())
    }

    fn read_test_head(request: &str) -> Result<Option<Head>> {
        let mut reader = BufReader::new(Cursor::new(request.as_bytes().to_vec()));
        read_head(&mut reader)
    }

    fn head_with_headers(method: Method, url: &str, headers: &[(&str, &str)]) -> Head {
        Head {
            method,
            url: url.to_owned(),
            version: HTTPVersion(1, 1),
            headers: headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
        }
    }

    #[test]
    fn content_length_headers_are_strict() -> Result<()> {
        let length = |headers: &str| -> Result<Option<u64>> {
            read_test_head(&format!(
                "POST /v1/chat/completions HTTP/1.1\r\n{headers}\r\n"
            ))?
            .context("request head")?
            .content_length()
        };
        assert_eq!(length("Content-Length: 3\r\n")?, Some(3));
        assert_eq!(
            length("Content-Length: 3\r\nContent-Length: 3\r\n")?,
            Some(3)
        );
        assert!(length("Content-Length: 3\r\nContent-Length: 4\r\n").is_err());
        for value in ["+3", "-1", "3x", ""] {
            assert!(
                length(&format!("Content-Length: {value}\r\n")).is_err(),
                "{value}"
            );
        }
        Ok(())
    }

    #[test]
    fn chunked_bodies_are_read_capped_and_validated() -> Result<()> {
        let read = |body: &[u8], max: u64| -> Result<Option<Vec<u8>>> {
            let head = head_with_headers(
                Method::Post,
                "/v1/chat/completions",
                &[("transfer-encoding", "chunked")],
            );
            let mut reader = BufReader::new(Cursor::new(body.to_vec()));
            let mut writer = Vec::new();
            read_body(&mut reader, &mut writer, &head, max)
        };
        assert_eq!(read(b"3\r\nabc\r\n0\r\n\r\n", 3)?, Some(b"abc".to_vec()));
        assert_eq!(
            read(b"3\r\nabc\r\n0\r\nX: y\r\n\r\n", 3)?,
            Some(b"abc".to_vec())
        );
        assert_eq!(read(b"6\r\nabcdef\r\n0\r\n\r\n", 5)?, None);
        for body in [
            b"z\r\n".as_slice(),
            b"+3\r\nabc\r\n0\r\n\r\n".as_slice(),
            b"5x\r\n".as_slice(),
            b"FFFFFFFFFFFFFFFFF\r\n".as_slice(),
            b"1\r\na\r\nFFFFFFFFFFFFFFFF\r\n".as_slice(),
        ] {
            assert!(
                read(body, 1024).is_err(),
                "{:?}",
                String::from_utf8_lossy(body)
            );
        }
        Ok(())
    }

    #[test]
    fn declared_bodies_are_capped_and_must_arrive_whole() -> Result<()> {
        let read = |length: &str, body: &[u8], max: u64| -> Result<Option<Vec<u8>>> {
            let head = head_with_headers(
                Method::Post,
                "/v1/chat/completions",
                &[("content-length", length)],
            );
            let mut reader = BufReader::new(Cursor::new(body.to_vec()));
            let mut writer = Vec::new();
            read_body(&mut reader, &mut writer, &head, max)
        };
        assert_eq!(read("3", b"abc", 3)?, Some(b"abc".to_vec()));
        assert_eq!(read("1024", b"", 16)?, None);
        assert!(read("4", b"abc", 16).is_err());
        Ok(())
    }

    #[test]
    fn header_limits_are_enforced() {
        let long_line = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_LINE));
        assert!(read_test_head(&long_line).is_err());

        let mut many_headers = String::from("GET / HTTP/1.1\r\n");
        for _ in 0..=MAX_HEADERS / 6 {
            many_headers.push_str("X: a\r\n");
        }
        many_headers.push_str("\r\n");
        assert!(read_test_head(&many_headers).is_err());
    }

    #[test]
    fn deeply_nested_json_is_rejected() {
        let depth = 512;
        let body = format!(
            "{{\"messages\":{}{}}}",
            "[".repeat(depth),
            "]".repeat(depth)
        );
        let error = parse_request(Api::OpenAi, body.as_bytes(), Images::Note)
            .err()
            .map(|error| format!("{error:#}"));
        assert!(
            error
                .as_deref()
                .is_some_and(|error| error.contains("recursion limit")),
            "{error:?}"
        );
    }

    #[test]
    fn malformed_bodies_and_wrong_types_are_rejected() {
        for body in [
            r#"{"messages": "hi"}"#,
            r#"{"messages": [{"role": 7, "content": "hi"}]}"#,
            r#"{"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}"#,
            r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": "10"}"#,
            r#"{"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"}"#,
            r#"{"messages": [{"role": "user", "content": "hi"}], "stream": 1}"#,
            r#"{"messages": [{"role": "user", "content": "hi"}], "top_k": -1}"#,
            r#"{"messages": [{"role": "user", "content": "hi"}], "stop": [1]}"#,
            r#"{"messages": []}"#,
        ] {
            assert!(
                parse_request(Api::OpenAi, body.as_bytes(), Images::Note).is_err(),
                "{body}"
            );
        }
        assert!(parse_request(Api::Anthropic, br#"{"messages": []}"#, Images::Note).is_err());
    }

    #[test]
    fn token_limit_may_exceed_the_context_and_is_capped_later() -> Result<()> {
        let parsed = request(Api::OpenAi, json!({"max_tokens": usize::MAX as u64}))?;
        assert_eq!(parsed.options.max_tokens, usize::MAX);
        Ok(())
    }

    #[test]
    fn idle_connection_times_out() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        let server = std::thread::spawn(move || -> Result<(Duration, bool)> {
            let (stream, _) = listener.accept()?;
            let (mut reader, _) =
                open_request(stream, Duration::from_millis(150), Duration::from_secs(1))?;
            let started = Instant::now();
            let error = read_head(&mut reader)
                .err()
                .context("request head should time out")?;
            Ok((started.elapsed(), timed_out(&error)))
        });
        let client = std::thread::spawn(move || -> Result<()> {
            let stream = TcpStream::connect(address)?;
            std::thread::sleep(Duration::from_secs(2));
            drop(stream);
            Ok(())
        });
        let (elapsed, is_timeout) = server
            .join()
            .map_err(|_| anyhow::anyhow!("server thread panicked"))??;
        client
            .join()
            .map_err(|_| anyhow::anyhow!("client thread panicked"))??;
        assert!(is_timeout, "idle read did not report a timeout");
        assert!(
            elapsed < Duration::from_secs(1),
            "idle read took {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    fn trickled_header_times_out() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        let server = std::thread::spawn(move || -> Result<(Duration, bool)> {
            let (stream, _) = listener.accept()?;
            let (mut reader, _) =
                open_request(stream, Duration::from_millis(200), Duration::from_secs(1))?;
            let started = Instant::now();
            let error = read_head(&mut reader)
                .err()
                .context("trickled request head should time out")?;
            Ok((started.elapsed(), timed_out(&error)))
        });
        let client = std::thread::spawn(move || -> Result<()> {
            let mut stream = TcpStream::connect(address)?;
            stream.write_all(b"GET / HTTP/1.1\r\nX: ")?;
            for _ in 0..40 {
                std::thread::sleep(Duration::from_millis(50));
                if stream.write_all(b"a").is_err() {
                    break;
                }
            }
            Ok(())
        });
        let (elapsed, is_timeout) = server
            .join()
            .map_err(|_| anyhow::anyhow!("server thread panicked"))??;
        client
            .join()
            .map_err(|_| anyhow::anyhow!("client thread panicked"))??;
        assert!(is_timeout, "trickled read did not report a timeout");
        assert!(
            elapsed < Duration::from_secs(1),
            "trickled read took {elapsed:?}"
        );
        Ok(())
    }

    #[test]
    fn accepted_connection_gets_a_write_timeout() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let address = listener.local_addr()?;
        let server = std::thread::spawn(move || -> Result<Option<Duration>> {
            let (stream, _) = listener.accept()?;
            let (_, writer) =
                open_request(stream, Duration::from_secs(1), Duration::from_millis(250))?;
            Ok(writer.write_timeout()?)
        });
        let _client = TcpStream::connect(address)?;
        let timeout = server
            .join()
            .map_err(|_| anyhow::anyhow!("server thread panicked"))??;
        assert_eq!(timeout, Some(Duration::from_millis(250)));
        Ok(())
    }

    fn png(width: u32, height: u32, seed: u8) -> Result<Vec<u8>> {
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([
                (x * 7) as u8 ^ seed,
                (y * 5) as u8,
                ((x + y) * 3) as u8 ^ seed.rotate_left(3),
            ])
        });
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, image::ImageFormat::Png)?;
        Ok(bytes.into_inner())
    }

    fn exchange(session: &mut Session<'_>, path: &str, body: &Value) -> Result<(u16, Value)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.to_string().len()
        );
        let client = std::thread::spawn(move || -> Result<Vec<u8>> {
            let mut stream = TcpStream::connect(address)?;
            stream.write_all(request.as_bytes())?;
            let mut response = Vec::new();
            stream.read_to_end(&mut response)?;
            Ok(response)
        });
        let (stream, _) = listener.accept()?;
        let mut index = 0;
        serve_connection(session, stream, &mut index, 32 << 20, 4)?;
        let response = client
            .join()
            .map_err(|_| anyhow::anyhow!("client thread panicked"))??;
        let text = String::from_utf8(response)?;
        let (head, body) = text.split_once("\r\n\r\n").context("no response body")?;
        let code = head.split(' ').nth(1).context("no status code")?.parse()?;
        Ok((code, serde_json::from_str(body)?))
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF, its mmproj GGUF and a CUDA device"]
    fn screenshots_in_tool_results_reach_the_model_over_both_apis() -> Result<()> {
        use base64::engine::general_purpose::STANDARD;
        use bucle_engine::{
            Model,
            cuda::vision::VisionEncoder,
            vision::{Projector, tokens},
        };
        use bucle_tokens::{ChatTemplate, Tokenizer};

        use crate::session::{Vision, tests::cuda_state};

        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let mmproj = std::env::var_os("BUCLE_TEST_MMPROJ").context("set BUCLE_TEST_MMPROJ")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let capacity = 1024;
        let state = cuda_state(&model, capacity, 2048)?;
        let mut session = Session::new(state, tokenizer, template, capacity, false);
        let projector = Projector::load(std::path::Path::new(&mmproj))?;
        let encoder = VisionEncoder::new(&projector, 0)?;
        drop(projector);
        session.set_vision(Vision::new(encoder, model.width()));

        let data = |bytes: &[u8]| STANDARD.encode(bytes);
        let (small, large) = (png(150, 100, 1)?, png(300, 200, 2)?);
        let extra = tokens(300, 200)? - tokens(150, 100)?;
        assert!(extra > 0);
        let openai = |image: &[u8]| {
            json!({"max_tokens": 3, "temperature": 0, "reasoning_effort": "none", "messages": [
                {"role": "user", "content": "Take a screenshot and describe it."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "screenshot", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", data(image))}}
                ]},
            ]})
        };
        let anthropic = |image: &[u8]| {
            json!({"max_tokens": 3, "temperature": 0, "messages": [
                {"role": "user", "content": "Take a screenshot and describe it."},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data(image)}}
                    ]}
                ]},
            ]})
        };

        let (code, first) = exchange(&mut session, "/v1/chat/completions", &openai(&small))?;
        assert_eq!(code, 200, "{first}");
        let (code, again) = exchange(&mut session, "/v1/chat/completions", &openai(&small))?;
        assert_eq!(code, 200, "{again}");
        assert_eq!(
            first.pointer("/choices/0/message"),
            again.pointer("/choices/0/message")
        );
        let (code, bigger) = exchange(&mut session, "/v1/chat/completions", &openai(&large))?;
        assert_eq!(code, 200, "{bigger}");
        let prompt = |reply: &Value, field: &str| reply.pointer(field).and_then(Value::as_u64);
        let small_tokens = prompt(&first, "/usage/prompt_tokens").context("usage")?;
        assert_eq!(
            prompt(&bigger, "/usage/prompt_tokens"),
            Some(small_tokens + extra as u64)
        );

        let (code, first) = exchange(&mut session, "/v1/messages", &anthropic(&small))?;
        assert_eq!(code, 200, "{first}");
        let (code, bigger) = exchange(&mut session, "/v1/messages", &anthropic(&large))?;
        assert_eq!(code, 200, "{bigger}");
        let small_tokens = prompt(&first, "/usage/input_tokens").context("usage")?;
        assert_eq!(
            prompt(&bigger, "/usage/input_tokens"),
            Some(small_tokens + extra as u64)
        );

        let rejected = |reply: &Value| reply.to_string();
        let mut bad = openai(&small);
        if let Some(url) = bad.pointer_mut("/messages/2/content/0/image_url/url") {
            *url = json!("data:image/png;base64,not base64!");
        }
        let (code, reply) = exchange(&mut session, "/v1/chat/completions", &bad)?;
        assert_eq!(code, 400, "{reply}");
        assert!(rejected(&reply).contains("invalid base64"), "{reply}");
        let (code, reply) = exchange(&mut session, "/v1/messages", &anthropic(b"not an image"))?;
        assert_eq!(code, 400, "{reply}");
        assert!(rejected(&reply).contains("PNG, JPEG or WebP"), "{reply}");
        let mut truncated = small.clone();
        truncated.truncate(small.len() / 2);
        let (code, reply) = exchange(&mut session, "/v1/messages", &anthropic(&truncated))?;
        assert_eq!(code, 400, "{reply}");
        let (code, reply) = exchange(
            &mut session,
            "/v1/messages",
            &anthropic(&png(1400, 1400, 3)?),
        )?;
        assert_eq!(code, 400, "{reply}");
        assert!(rejected(&reply).contains("context capacity"), "{reply}");
        let mut remote = anthropic(&small);
        if let Some(source) = remote.pointer_mut("/messages/2/content/0/content/0/source") {
            *source = json!({"type": "url", "url": "https://example.com/a.png"});
        }
        let (code, reply) = exchange(&mut session, "/v1/messages", &remote)?;
        assert_eq!(code, 400, "{reply}");
        assert!(rejected(&reply).contains("not fetched"), "{reply}");
        let mut many = openai(&small);
        if let Some(parts) = many
            .pointer_mut("/messages/2/content")
            .and_then(Value::as_array_mut)
        {
            let part = parts.first().cloned().context("image part")?;
            parts.extend(std::iter::repeat_n(part, 4));
        }
        let (code, reply) = exchange(&mut session, "/v1/chat/completions", &many)?;
        assert_eq!(code, 400, "{reply}");
        assert!(rejected(&reply).contains("at most 4 images"), "{reply}");

        let (code, after) = exchange(&mut session, "/v1/chat/completions", &openai(&small))?;
        assert_eq!(code, 200, "{after}");
        assert_eq!(
            after.pointer("/choices/0/message"),
            again.pointer("/choices/0/message")
        );
        Ok(())
    }
}
