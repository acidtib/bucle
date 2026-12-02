use std::{
    io::{Read, Write},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use bucle_tokens::Sampling;
use serde_json::{Map, Value, json};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::session::{Channel, Completion, GenerationEvent, Options, Prepared, Session, ToolCall};

const MODEL: &str = "inkling-2-mini";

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
        if let Api::Anthropic = api {
            messages = from_anthropic(messages)?;
            if let Some(content) = body.remove("system") {
                messages.insert(0, json!({"role": "system", "content": content}));
            }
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
        // Absent limits mean the reply may use the rest of the context; Session::prepare
        // caps the value at capacity minus the prompt.
        let limit = number("max_tokens", usize::MAX as u64)?;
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
            effort: body.remove("reasoning_effort"),
            options: Options {
                max_tokens: limit,
                sampling,
                stops,
            },
            stream,
            include_usage,
        })
    }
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
                    "content": tool_result_text(block)?,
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

fn tool_result_text(block: &Value) -> Result<Value> {
    match block.get("content") {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(text)) => Ok(json!(text)),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text") => Ok(json!({"type": "text", "text": part.get("text")})),
                _ => bail!("only text tool results are supported"),
            })
            .collect::<Result<_>>()
            .map(Value::Array),
        Some(_) => bail!("invalid tool result content"),
    }
}

pub(crate) fn serve(session: &mut Session<'_>, port: u16, max_body: u64) -> Result<()> {
    let server = Server::http(("127.0.0.1", port))
        .map_err(|error| anyhow!("{error}"))
        .with_context(|| format!("listen on 127.0.0.1:{port}"))?;
    eprintln!("Bucle listening on http://{}", server.server_addr());
    for (index, request) in server.incoming_requests().enumerate() {
        if let Err(error) = handle(session, request, index, max_body) {
            eprintln!("request failed: {error:#}");
        }
    }
    Ok(())
}

fn handle(
    session: &mut Session<'_>,
    mut request: Request,
    index: usize,
    max_body: u64,
) -> Result<()> {
    let endpoint = request.url().split('?').next().unwrap_or_default();
    let api = match (request.method(), endpoint) {
        (&Method::Get, "/v1/models") => {
            return respond_json(
                request,
                200,
                json!({
                    "object": "list", "data": [{
                        "id": MODEL, "object": "model", "created": 0, "owned_by": "bucle",
                        // vLLM's name for the context limit, which some clients read.
                        "max_model_len": session.capacity()
                    }]
                }),
            );
        }
        (&Method::Post, "/v1/chat/completions") => Api::OpenAi,
        (&Method::Post, "/v1/messages") => Api::Anthropic,
        _ => return failure(request, Api::OpenAi, 404, "unknown endpoint"),
    };
    let too_large = format!(
        "request body exceeds {} MiB; raise --max-request-mib",
        max_body / (1024 * 1024)
    );
    if request
        .body_length()
        .is_some_and(|length| length as u64 > max_body)
    {
        return failure(request, api, 413, &too_large);
    }
    let mut bytes = Vec::new();
    if let Err(error) = request
        .as_reader()
        .take(max_body + 1)
        .read_to_end(&mut bytes)
    {
        return failure(
            request,
            api,
            400,
            &format!("could not read the request: {error}"),
        );
    }
    if bytes.len() as u64 > max_body {
        return failure(request, api, 413, &too_large);
    }
    let parsed = serde_json::from_slice(&bytes)
        .context("invalid request JSON")
        .and_then(|body| ChatRequest::parse(body, api));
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
        serial: format!("{stamp}_{index}"),
        prompt: prepared.prompt_tokens(),
        include_usage: parsed.include_usage,
    };
    if parsed.stream {
        return stream_request(session, request, prepared, &reply);
    }
    match session.generate(prepared, |_, _| Ok(())) {
        Ok(result) => {
            log_rejected(&reply, &result);
            respond_json(request, 200, reply.response(&result))
        }
        Err(error) => {
            eprintln!("generation failed: {error:#}");
            failure(request, api, 500, "generation failed")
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

fn failure(request: Request, api: Api, code: u16, message: &str) -> Result<()> {
    respond_json(request, code, error_body(api, code, message))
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
                let index = sender.open_text()?;
                event(
                    sender,
                    Some("content_block_delta"),
                    json!({
                        "type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}
                    }),
                )
            }
            Api::Anthropic => Ok(()),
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
    request: Request,
    prepared: Prepared<'_>,
    reply: &Reply,
) -> Result<()> {
    if request.http_version() < &tiny_http::HTTPVersion(1, 1) {
        return failure(request, reply.api, 400, "streaming requires HTTP/1.1");
    }
    let mut sender = Events {
        writer: request.into_writer(),
        blocks: 0,
        text: None,
    };
    // tiny_http's response reader buffers output. Flush each chunk explicitly
    // so a client sees short deltas before the end of generation.
    sender.writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(api: Api, fields: Value) -> Result<ChatRequest> {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        if let (Some(body), Value::Object(fields)) = (body.as_object_mut(), fields) {
            body.extend(fields);
        }
        ChatRequest::parse(body, api)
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
            let parsed = ChatRequest::parse(call(arguments), Api::OpenAi)?;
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
}
