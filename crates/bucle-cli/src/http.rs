use std::{
    io::{Read, Write},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, ensure};
use bucle_tokens::Sampling;
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::session::{Channel, Completion, Options, Prepared, Session};

const MODEL: &str = "inkling-2-mini";
const MAX_BODY: u64 = 2 * 1024 * 1024;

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
}

impl ChatRequest {
    fn parse(mut body: Value, api: Api) -> Result<Self> {
        let body = body.as_object_mut().context("expected a JSON object")?;
        let messages = body.remove("messages").context("missing messages")?;
        let mut messages = messages
            .as_array()
            .context("messages must be an array")?
            .clone();
        ensure!(!messages.is_empty(), "messages must not be empty");
        if let Api::Anthropic = api
            && let Some(content) = body.remove("system")
        {
            messages.insert(0, json!({"role": "system", "content": content}));
        }
        for message in &mut messages {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .context("missing message role")?;
            ensure!(
                matches!(role, "system" | "user" | "assistant" | "tool"),
                "unsupported message role {role}"
            );
            if let Some(parts) = message.get("content").and_then(Value::as_array) {
                ensure!(
                    parts.iter().all(|part| part.is_string()
                        || matches!(
                            part.get("type").and_then(Value::as_str),
                            Some("text" | "input_text")
                        )),
                    "only text content is supported"
                );
            }
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(arguments) = call
                        .get_mut("function")
                        .and_then(|function| function.get_mut("arguments"))
                        && let Some(text) = arguments.as_str()
                    {
                        *arguments =
                            serde_json::from_str(text).context("invalid tool call arguments")?;
                    }
                }
            }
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
        let number = |name, default| -> Result<u64> {
            match body.get(name) {
                Some(value) if !value.is_null() => value
                    .as_u64()
                    .with_context(|| format!("{name} must be a nonnegative integer")),
                _ => Ok(default),
            }
        };
        let top_k = number("top_k", 0)?.try_into()?;
        let limit = number("max_tokens", 512)?;
        let limit = number("max_completion_tokens", limit)?.try_into()?;
        let sampling = Sampling {
            temperature: float("temperature", 0.0)?,
            top_k,
            top_p: float("top_p", 1.0)?,
            min_p: float("min_p", 0.0)?,
            seed: number("seed", 0)?,
        };
        let stream = body.get("stream").map_or(Ok(false), |value| {
            value.as_bool().context("stream must be boolean")
        })?;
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
            effort: body.remove("reasoning_effort"),
            options: Options {
                max_tokens: limit,
                sampling,
                stops,
            },
            stream,
        })
    }
}

pub(crate) fn serve(session: &mut Session<'_>, port: u16) -> Result<()> {
    let server = Server::http(("127.0.0.1", port))
        .map_err(|error| anyhow!("{error}"))
        .with_context(|| format!("listen on 127.0.0.1:{port}"))?;
    eprintln!("Bucle listening on http://{}", server.server_addr());
    for (index, request) in server.incoming_requests().enumerate() {
        if let Err(error) = handle(session, request, index) {
            eprintln!("request failed: {error:#}");
        }
    }
    Ok(())
}

fn handle(session: &mut Session<'_>, mut request: Request, index: usize) -> Result<()> {
    let endpoint = request.url().split('?').next().unwrap_or_default();
    let api = match (request.method(), endpoint) {
        (&Method::Get, "/v1/models") => {
            return respond_json(
                request,
                200,
                json!({
                    "object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "bucle"}]
                }),
            );
        }
        (&Method::Post, "/v1/chat/completions") => Api::OpenAi,
        (&Method::Post, "/v1/messages") => Api::Anthropic,
        _ => return failure(request, Api::OpenAi, 404, "unknown endpoint"),
    };
    let parsed = (|| -> Result<ChatRequest> {
        let mut bytes = Vec::new();
        request
            .as_reader()
            .take(MAX_BODY + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= MAX_BODY,
            "request body exceeds {MAX_BODY} bytes"
        );
        ChatRequest::parse(
            serde_json::from_slice(&bytes).context("invalid request JSON")?,
            api,
        )
    })();
    let parsed = match parsed {
        Ok(parsed) => parsed,
        Err(error) => return failure(request, api, 400, &format!("{error:#}")),
    };
    let prepared = match session.prepare(
        &parsed.messages,
        parsed.tools.as_ref(),
        parsed.effort.as_ref(),
        &parsed.options,
    ) {
        Ok(prepared) => prepared,
        Err(error) => return failure(request, api, 400, &format!("{error:#}")),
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
        prompt: prepared.prompt_tokens(),
    };
    if parsed.stream {
        return stream_request(session, request, prepared, &reply);
    }
    match session.generate(prepared, |_, _| Ok(())) {
        Ok(result) => respond_json(request, 200, reply.response(&result)),
        Err(error) => {
            eprintln!("generation failed: {error:#}");
            failure(request, api, 500, "generation failed")
        }
    }
}

fn header(name: &'static str, value: &'static str) -> Result<Header> {
    Header::from_bytes(name, value).map_err(|_| anyhow!("invalid response header {name}"))
}

fn respond_json(request: Request, code: u16, body: Value) -> Result<()> {
    let response = Response::from_string(body.to_string())
        .with_status_code(StatusCode(code))
        .with_header(header("Content-Type", "application/json")?);
    request.respond(response)?;
    Ok(())
}

fn error_body(api: Api, code: u16, message: &str) -> Value {
    let kind = if code < 500 {
        "invalid_request_error"
    } else {
        "api_error"
    };
    let error = json!({"type": kind, "message": message});
    match api {
        Api::OpenAi => json!({"error": error}),
        Api::Anthropic => json!({"type": "error", "error": error}),
    }
}

fn failure(request: Request, api: Api, code: u16, message: &str) -> Result<()> {
    respond_json(request, code, error_body(api, code, message))
}

struct Reply {
    api: Api,
    stamp: u64,
    id: String,
    prompt: usize,
}

impl Reply {
    fn reason(&self, result: &Completion) -> &'static str {
        match (self.api, result.length_limited, result.stop.is_some()) {
            (Api::OpenAi, true, _) => "length",
            (Api::OpenAi, false, _) => "stop",
            (Api::Anthropic, true, _) => "max_tokens",
            (Api::Anthropic, false, true) => "stop_sequence",
            (Api::Anthropic, false, false) => "end_turn",
        }
    }

    fn response(&self, result: &Completion) -> Value {
        let reason = self.reason(result);
        match self.api {
            Api::OpenAi => json!({
                "id": self.id, "object": "chat.completion", "created": self.stamp, "model": MODEL,
                "choices": [{"index": 0, "message": result.message(), "finish_reason": reason}],
                "usage": {"prompt_tokens": self.prompt, "completion_tokens": result.generated,
                          "total_tokens": self.prompt + result.generated}
            }),
            Api::Anthropic => json!({
                "id": self.id, "type": "message", "role": "assistant", "model": MODEL,
                "content": [{"type": "text", "text": result.answer}],
                "stop_reason": reason, "stop_sequence": result.stop,
                "usage": {"input_tokens": self.prompt, "output_tokens": result.generated}
            }),
        }
    }

    fn chunk(&self, delta: Value, reason: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.stamp, "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})
    }

    fn start(&self, sender: &mut Events) -> Result<()> {
        match self.api {
            Api::OpenAi => event(sender, None, self.chunk(json!({"role": "assistant"}), None)),
            Api::Anthropic => {
                event(
                    sender,
                    Some("message_start"),
                    json!({
                        "type": "message_start", "message": {
                            "id": self.id, "type": "message", "role": "assistant", "model": MODEL, "content": [],
                            "stop_reason": null, "stop_sequence": null,
                            "usage": {"input_tokens": self.prompt, "output_tokens": 0}
                        }
                    }),
                )?;
                event(
                    sender,
                    Some("content_block_start"),
                    json!({
                        "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}
                    }),
                )
            }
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
            Api::Anthropic if channel == Channel::Answer => event(
                sender,
                Some("content_block_delta"),
                json!({
                    "type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}
                }),
            ),
            Api::Anthropic => Ok(()),
        }
    }

    fn finish(&self, sender: &mut Events, result: &Completion) -> Result<()> {
        let reason = self.reason(result);
        match self.api {
            Api::OpenAi => {
                event(sender, None, self.chunk(json!({}), Some(reason)))?;
                sender.send("data: [DONE]\n\n")
            }
            Api::Anthropic => {
                event(
                    sender,
                    Some("content_block_stop"),
                    json!({"type": "content_block_stop", "index": 0}),
                )?;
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
    request: Request,
    prepared: Prepared<'_>,
    reply: &Reply,
) -> Result<()> {
    if request.http_version() < &tiny_http::HTTPVersion(1, 1) {
        return failure(request, reply.api, 400, "streaming requires HTTP/1.1");
    }
    let mut sender = Events(request.into_writer());
    // tiny_http's response reader buffers output. Flush each chunk explicitly
    // so a client sees short deltas before the end of generation.
    sender.0.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
    reply.start(&mut sender)?;
    match session.generate(prepared, |channel, text| {
        reply.text(&mut sender, channel, text)
    }) {
        Ok(completion) => reply.finish(&mut sender, &completion)?,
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
    sender.0.write_all(b"0\r\n\r\n")?;
    sender.0.flush()?;
    Ok(())
}

struct Events(Box<dyn Write>);

impl Events {
    fn send(&mut self, event: &str) -> Result<()> {
        write!(self.0, "{:x}\r\n{event}\r\n", event.len())?;
        self.0.flush()?;
        Ok(())
    }
}
