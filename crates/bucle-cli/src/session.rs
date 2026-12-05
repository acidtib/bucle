use std::cell::Cell;

use anyhow::{Context, Result, ensure};
use bucle_engine::{
    cuda::{CudaState, InvalidPrefix, vision::VisionEncoder},
    vision,
};
use bucle_tokens::{ChatTemplate, Sampler, Sampling, TextStream, Tokenizer};
use serde_json::Value;

use crate::{
    DraftDepth,
    prefix_cache::{self, PrefixCache},
    prompt_images::{Expanded, PLACEHOLDER, PromptImage},
};

pub(crate) struct Options {
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub stops: Vec<String>,
}

pub(crate) struct Prepared<'a> {
    prompt: Expanded,
    sampler: Sampler,
    max_tokens: usize,
    stream: TextStream<'a>,
    /// Declared tool names; a tool block naming anything else stays text.
    tools: Vec<String>,
    /// Tokens of the leading system messages and tools, when they form a prefix of
    /// `ids` that the disk prefix cache keeps.
    shared_prefix: Option<usize>,
}

impl Prepared<'_> {
    pub fn prompt_tokens(&self) -> usize {
        self.prompt.ids.len()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PrefixStart {
    position: usize,
    cached: usize,
}

impl PrefixStart {
    fn loaded(position: usize) -> Self {
        Self {
            position,
            cached: position,
        }
    }

    fn prefilled(position: usize) -> Self {
        Self {
            position,
            cached: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Channel {
    Answer,
    Reasoning,
}

pub(crate) enum GenerationEvent<'a> {
    Text(Channel, &'a str),
    /// The index of a completed call among this reply's calls, and the call.
    ToolCall(usize, &'a ToolCall),
}

pub(crate) struct ToolCall {
    pub name: String,
    /// Always a JSON object.
    pub arguments: Value,
}

pub(crate) struct Completion {
    pub answer: String,
    pub reasoning: String,
    /// Prompt tokens reused from the previous request's cache instead of prefilled.
    pub cached_prompt: usize,
    pub generated: usize,
    pub length_limited: bool,
    pub stop: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    /// Tool blocks that did not parse and were returned as text, while tools were declared.
    pub rejected_tool_blocks: Vec<String>,
}

#[cfg(test)]
impl Completion {
    pub fn message(&self) -> Value {
        if self.reasoning.is_empty() {
            serde_json::json!({"role": "assistant", "content": self.answer})
        } else {
            serde_json::json!({"role": "assistant", "content": self.answer, "reasoning_content": self.reasoning})
        }
    }
}

pub(crate) struct Session<'model> {
    state: CudaState<'model>,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    capacity: usize,
    use_draft: bool,
    // If logits is None, an earlier generation failed and the cache cannot be reused.
    cached: Vec<u64>,
    logits: Option<Vec<f32>>,
    // The last prompt's final logits, at the engine checkpoint taken after its prefill.
    // Clients that drop earlier reasoning diverge inside the previous reply, so the
    // next prompt rewinds here instead of re-prefilling the whole conversation.
    prompt_logits: Option<Vec<f32>>,
    prefix_cache: Option<PrefixCache>,
    vision: Option<Vision>,
}

pub(crate) struct Vision {
    encoder: VisionEncoder,
    width: usize,
}

impl Vision {
    pub fn new(encoder: VisionEncoder, width: usize) -> Self {
        Self { encoder, width }
    }
}

impl<'model> Session<'model> {
    pub fn new(
        state: CudaState<'model>,
        tokenizer: Tokenizer,
        template: ChatTemplate,
        capacity: usize,
        use_draft: bool,
    ) -> Self {
        Self {
            state,
            tokenizer,
            template,
            capacity,
            use_draft,
            cached: Vec::new(),
            logits: None,
            prompt_logits: None,
            prefix_cache: None,
            vision: None,
        }
    }

    pub fn set_prefix_cache(&mut self, cache: PrefixCache) {
        self.prefix_cache = Some(cache);
    }

    pub fn set_vision(&mut self, vision: Vision) {
        self.vision = Some(vision);
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn image(&self, bytes: &[u8]) -> Result<PromptImage> {
        let vision = self
            .vision
            .as_ref()
            .context("this server has no vision encoder loaded")?;
        let pixels = vision::preprocess(&vision::decode(bytes)?)?;
        PromptImage::pending(pixels, vision.width)
    }

    /// Context capacity in tokens, prompt and generation together.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub fn prepare<'a>(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        effort: Option<&Value>,
        options: &'a Options,
    ) -> Result<Prepared<'a>> {
        self.prepare_with_images(messages, tools, effort, options, &[])
    }

    pub fn prepare_with_images<'a>(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        effort: Option<&Value>,
        options: &'a Options,
        images: &[PromptImage],
    ) -> Result<Prepared<'a>> {
        let rendered = self.template.render_chat(messages, tools, effort)?;
        let ids = self.tokenizer.encode_chat(&rendered)?;
        let placeholder = self
            .tokenizer
            .special_tokens()
            .find_map(|(token, id)| (token == PLACEHOLDER).then_some(id));
        let prompt = match placeholder {
            Some(placeholder) => Expanded::expand(&ids, placeholder, images)?,
            None => {
                ensure!(
                    images.is_empty(),
                    "this model has no image placeholder token"
                );
                Expanded::text(ids)
            }
        };
        let shared_prefix = if self.prefix_cache.is_some() {
            self.shared_prefix(messages, tools, effort, &prompt.ids)
                .filter(|&prefix| prompt.first_image().is_none_or(|image| prefix <= image))
        } else {
            None
        };
        let mut prepared = self.prepare_prompt(prompt, options)?;
        prepared.shared_prefix = shared_prefix;
        // The template accepts OpenAI tools ({"function": {...}}) and bare declarations.
        prepared.tools = tools
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|tool| {
                let declaration = tool.get("function").unwrap_or(tool);
                declaration.get("name")?.as_str().map(str::to_owned)
            })
            .collect();
        Ok(prepared)
    }

    /// The token length of the leading system messages and the tools, rendered alone,
    /// when that is a prefix of the whole prompt's tokens. Agent clients send the same
    /// one with every session. Templates that render it differently on its own (or
    /// refuse to), or a short one, give None.
    fn shared_prefix(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        effort: Option<&Value>,
        ids: &[usize],
    ) -> Option<usize> {
        let messages = messages.as_array()?;
        let leading = messages
            .iter()
            .take_while(|message| {
                matches!(
                    message.get("role").and_then(Value::as_str),
                    Some("system" | "developer")
                )
            })
            .count();
        let has_tools = tools
            .and_then(Value::as_array)
            .is_some_and(|tools| !tools.is_empty());
        if leading == 0 && !has_tools {
            return None;
        }
        let head = Value::Array(messages.get(..leading)?.to_vec());
        let rendered = self.template.render_chat(&head, tools, effort).ok()?;
        let prefix = self.tokenizer.encode_chat(&rendered).ok()?;
        (prefix.len() >= prefix_cache::MIN_TOKENS
            && prefix.len() < ids.len()
            && ids.starts_with(&prefix))
        .then_some(prefix.len())
    }

    fn prepare_prompt<'a>(&self, prompt: Expanded, options: &'a Options) -> Result<Prepared<'a>> {
        ensure!(options.max_tokens > 0, "max_tokens must be positive");
        let len = prompt.ids.len();
        ensure!(
            len > 0 && len < self.capacity,
            "prompt has {len} tokens; context capacity is {}",
            self.capacity
        );
        Ok(Prepared {
            max_tokens: options.max_tokens.min(self.capacity - len),
            prompt,
            sampler: Sampler::new(options.sampling)?,
            stream: TextStream::new(&options.stops)?,
            tools: Vec::new(),
            shared_prefix: None,
        })
    }

    /// For a fresh sequence: loads the saved state of the shared prefix, or prefills
    /// the prefix and saves it. Returns the tokens now in the cache. Cold and warm
    /// requests both prefill the rest from the prefix end, so their logits match bit
    /// for bit.
    fn start_from_shared_prefix(
        &mut self,
        ids: &[usize],
        prefix: Option<usize>,
    ) -> Result<PrefixStart> {
        let (Some(cache), Some(prefix)) = (self.prefix_cache.as_mut(), prefix) else {
            return Ok(PrefixStart::default());
        };
        let tokens = ids.get(..prefix).context("invalid shared prefix")?;
        let shape = self.state.prefix_shape(prefix);
        if let Some(saved) = cache.load(tokens, &shape) {
            match self.state.load_prefix(&saved) {
                Ok(()) => return Ok(PrefixStart::loaded(prefix)),
                Err(error) => {
                    eprintln!("prefix cache: could not load: {error:#}; prefilling");
                    if error.chain().any(|cause| cause.is::<InvalidPrefix>()) {
                        cache.discard(tokens, &shape);
                    }
                }
            }
        }
        self.state.prefill_last(tokens)?;
        if cache.admits(tokens, &shape, self.state.prefix_size()) {
            match self.state.save_prefix() {
                Ok(state) => cache.store(tokens.to_vec(), state),
                Err(error) => eprintln!("prefix cache: could not copy the prefix: {error:#}"),
            }
        }
        Ok(PrefixStart::prefilled(prefix))
    }

    pub fn generate(
        &mut self,
        prepared: Prepared<'_>,
        mut emit: impl FnMut(Channel, &str) -> Result<()>,
    ) -> Result<Completion> {
        self.generate_observed(prepared, |event| {
            if let GenerationEvent::Text(channel, text) = event {
                emit(channel, text)?;
            }
            Ok(())
        })
    }

    pub fn generate_observed(
        &mut self,
        prepared: Prepared<'_>,
        mut event: impl FnMut(GenerationEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        let Prepared {
            mut prompt,
            mut sampler,
            max_tokens,
            stream,
            tools,
            shared_prefix,
        } = prepared;
        let prior = self.logits.take();
        let saved = self.prompt_logits.take();
        let length = prompt.ids.len();
        let common = prompt
            .keys
            .iter()
            .zip(&self.cached)
            .take_while(|(left, right)| left == right)
            .count();
        // Extend the cached sequence when the prompt continues it, else return to the
        // last prompt's checkpoint when the prompt diverges only after it.
        let (prefix, cached, known) = match (prior, saved, self.state.checkpoint_position()) {
            (Some(prior), _, _) if common == self.cached.len() => {
                (common, common, (length == common).then_some(prior))
            }
            (_, Some(saved), Some(position)) if common >= position => {
                self.state.rewind()?;
                (position, position, (length == position).then_some(saved))
            }
            _ => {
                self.state.reset()?;
                let start = self.start_from_shared_prefix(&prompt.ids, shared_prefix)?;
                (start.position, start.cached, None)
            }
        };
        let logits = if let Some(logits) = known {
            logits
        } else {
            if prompt.pending_from(prefix) > 0 {
                let vision = self
                    .vision
                    .as_ref()
                    .context("this server has no vision encoder loaded")?;
                prompt.encode_from(prefix, |pixels| vision.encoder.encode(pixels))?;
            }
            self.state.prefill_last_with_images(
                prompt.ids.get(prefix..).context("invalid prompt prefix")?,
                &prompt.rows_from(prefix)?,
            )?
        };
        // API clients re-render the conversation and may drop earlier reasoning, so
        // checkpoint each prompt to rewind to.
        if self.state.checkpoint_position() != Some(length) {
            self.state.checkpoint()?;
        }
        // Only logits that match the engine checkpoint may stand in for a rewound prefill.
        let prompt_logits =
            (self.state.checkpoint_position() == Some(length)).then(|| logits.clone());
        self.cached = prompt.keys;

        let mut output = Output {
            reasoning: TextStream::new(&[])?,
            answer: stream,
            block: Block::Content(Channel::Answer),
            answer_text: String::new(),
            reasoning_text: String::new(),
            tools,
            calls: Vec::new(),
            rejected: Vec::new(),
        };
        let client_failed = Cell::new(false);
        let mut observe = |item: GenerationEvent<'_>| {
            let result = event(item);
            if result.is_err() {
                client_failed.set(true);
            }
            result
        };
        let (logits, generated, stopped) =
            match self.reply(logits, &mut sampler, max_tokens, &mut output, &mut observe) {
                Ok(reply) => reply,
                Err(error) => {
                    if client_failed.get() {
                        self.prompt_logits = prompt_logits;
                    }
                    return Err(error);
                }
            };
        self.logits = Some(logits);
        self.prompt_logits = prompt_logits;
        Ok(Completion {
            answer: output.answer_text,
            reasoning: output.reasoning_text,
            cached_prompt: cached,
            generated,
            length_limited: !stopped,
            stop: output.answer.matched().map(str::to_owned),
            tool_calls: output.calls,
            rejected_tool_blocks: output.rejected,
        })
    }

    fn reply(
        &mut self,
        mut logits: Vec<f32>,
        sampler: &mut Sampler,
        max_tokens: usize,
        output: &mut Output<'_>,
        event: &mut Emit<'_>,
    ) -> Result<(Vec<f32>, usize, bool)> {
        let end = self.tokenizer.end_of_turn();
        let mut stopped = false;
        let mut generated = 0;
        let mut depth = DraftDepth::new(if self.use_draft && sampler.greedy() {
            3
        } else {
            0
        });
        let mut greedy = None;
        while generated < max_tokens && !stopped {
            let anchor = match greedy.take() {
                Some(id) => id,
                None => sampler.sample(&logits)?,
            };
            let want = depth.want(max_tokens - generated - 1);
            let drafts = if want > 0 && anchor != end {
                self.state.draft(anchor, want)?
            } else {
                Vec::new()
            };
            if !drafts.is_empty() {
                let drafted = drafts.len();
                let mut proposed = vec![anchor];
                proposed.extend(drafts);
                let verified = self.state.verify(&proposed)?;
                let mut accepted = 0;
                for (id, row) in proposed.into_iter().zip(verified) {
                    if accepted != 0 && id != Sampler::argmax(&logits)? {
                        break;
                    }
                    accepted += 1;
                    generated += 1;
                    self.cached.push(id as u64);
                    logits = row;
                    stopped = id == end || output.token(self.tokenizer.piece(id)?, event)?;
                    if stopped {
                        break;
                    }
                }
                self.state.commit(accepted)?;
                depth.record(drafted, accepted - 1);
            } else {
                generated += 1;
                self.cached.push(anchor as u64);
                stopped = anchor == end || output.token(self.tokenizer.piece(anchor)?, event)?;
                if sampler.greedy() {
                    greedy = Some(self.state.decode_greedy(anchor)?);
                } else {
                    logits = self.state.decode(anchor)?;
                }
                depth.record(0, 0);
            }
        }
        if greedy.is_some() {
            logits = self.state.greedy_logits()?;
        }
        output.abandon(event)?;
        output.flush(Channel::Reasoning, event)?;
        output.flush(Channel::Answer, event)?;
        Ok((logits, generated, stopped))
    }
}

const TOOL_JSON: &[u8] = b"<|content_invoke_tool_json|>";

/// The assistant turn is a list of blocks, each closed by `<|end_message|>`: a header
/// `<|message_model|>`, then `<|content_thinking|>` or `<|content_text|>`, or a tool
/// name then `<|content_invoke_tool_json|>{"name":NAME,"args":{...}}`. This follows
/// llama.cpp's Inkling parser (`common/parsers/inkling.cpp`).
enum Block {
    Content(Channel),
    /// After a header, before its content token.
    Header,
    ToolName(Vec<u8>),
    ToolJson {
        name: Vec<u8>,
        json: Vec<u8>,
    },
}

struct Output<'a> {
    reasoning: TextStream<'a>,
    answer: TextStream<'a>,
    block: Block,
    answer_text: String,
    reasoning_text: String,
    tools: Vec<String>,
    calls: Vec<ToolCall>,
    rejected: Vec<String>,
}

type Emit<'e> = dyn FnMut(GenerationEvent<'_>) -> Result<()> + 'e;

impl Output<'_> {
    fn token(&mut self, piece: &[u8], emit: &mut Emit<'_>) -> Result<bool> {
        match (piece, &mut self.block) {
            (b"<|message_model|>", _) => {
                self.abandon(emit)?;
                self.block = Block::Header;
            }
            (b"<|content_thinking|>", Block::Header | Block::Content(_)) => {
                self.block = Block::Content(Channel::Reasoning);
            }
            (b"<|content_text|>", Block::Header | Block::Content(_)) => {
                self.block = Block::Content(Channel::Answer);
            }
            (TOOL_JSON, Block::ToolName(name)) => {
                let name = std::mem::take(name);
                self.block = Block::ToolJson {
                    name,
                    json: Vec::new(),
                };
            }
            (b"<|end_message|>", Block::ToolJson { .. }) => {
                if let Block::ToolJson { name, json } =
                    std::mem::replace(&mut self.block, Block::Content(Channel::Answer))
                {
                    self.finish_call(&name, &json, emit)?;
                }
            }
            (b"<|end_message|>", Block::Content(Channel::Reasoning)) => {
                self.flush(Channel::Reasoning, emit)?;
                self.block = Block::Content(Channel::Answer);
            }
            (b"<|end_message|>", _) => {
                self.abandon(emit)?;
                self.block = Block::Content(Channel::Answer);
            }
            (_, Block::Header) => self.block = Block::ToolName(piece.to_vec()),
            (_, Block::ToolName(bytes) | Block::ToolJson { json: bytes, .. }) => {
                bytes.extend_from_slice(piece);
            }
            (_, Block::Content(channel)) => {
                let channel = *channel;
                let text = match channel {
                    Channel::Answer => self.answer.push(piece),
                    Channel::Reasoning => self.reasoning.push(piece),
                };
                self.emit(channel, &text, emit)?;
            }
        }
        Ok(self.answer.matched().is_some())
    }

    /// Keeps a call only if it names a declared tool and its payload is the template's
    /// shape; otherwise the block is returned as answer text.
    fn finish_call(&mut self, name: &[u8], json: &[u8], emit: &mut Emit<'_>) -> Result<()> {
        let call = std::str::from_utf8(name)
            .ok()
            .filter(|name| self.tools.iter().any(|tool| tool == name))
            .and_then(|name| {
                let mut payload: Value = serde_json::from_slice(json).ok()?;
                (payload.get("name")?.as_str()? == name).then_some(())?;
                let arguments = payload.get_mut("args")?.take();
                arguments.is_object().then(|| ToolCall {
                    name: name.to_owned(),
                    arguments,
                })
            });
        let Some(call) = call else {
            return self.reject(&[name, TOOL_JSON, json].concat(), emit);
        };
        // Text before the call must reach the client first.
        self.flush(Channel::Reasoning, emit)?;
        self.flush(Channel::Answer, emit)?;
        self.calls.push(call);
        let call = self.calls.last().context("tool call")?;
        emit(GenerationEvent::ToolCall(self.calls.len() - 1, call))
    }

    /// Returns an unfinished tool block as answer text.
    fn abandon(&mut self, emit: &mut Emit<'_>) -> Result<()> {
        match std::mem::replace(&mut self.block, Block::Content(Channel::Answer)) {
            Block::ToolName(name) => self.reject(&name, emit),
            Block::ToolJson { name, json } => {
                self.reject(&[name.as_slice(), TOOL_JSON, &json].concat(), emit)
            }
            block => {
                self.block = block;
                Ok(())
            }
        }
    }

    /// Returns a tool block that did not parse as answer text, and records it so the
    /// server can report how often the model writes malformed calls.
    fn reject(&mut self, bytes: &[u8], emit: &mut Emit<'_>) -> Result<()> {
        if !self.tools.is_empty() {
            self.rejected
                .push(String::from_utf8_lossy(bytes).into_owned());
        }
        let text = self.answer.push(bytes);
        self.emit(Channel::Answer, &text, emit)
    }

    fn emit(&mut self, channel: Channel, text: &str, emit: &mut Emit<'_>) -> Result<()> {
        if !text.is_empty() {
            match channel {
                Channel::Answer => self.answer_text.push_str(text),
                Channel::Reasoning => self.reasoning_text.push_str(text),
            }
            emit(GenerationEvent::Text(channel, text))?;
        }
        Ok(())
    }

    fn flush(&mut self, channel: Channel, emit: &mut Emit<'_>) -> Result<()> {
        let text = match channel {
            Channel::Answer => self.answer.finish(),
            Channel::Reasoning => self.reasoning.finish(),
        };
        self.emit(channel, &text, emit)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Instant;

    use bucle_engine::{
        Model,
        cuda::{AttentionFormat, KV_PAGE, KvFormat, KvPlan, PrefillActivations},
    };

    use serde_json::json;

    use super::*;

    /// (answer, reasoning, calls as (name, arguments)).
    type Parsed = (String, String, Vec<(String, Value)>);

    #[test]
    fn a_prefilled_shared_prefix_is_not_cached() {
        assert_eq!(
            PrefixStart::default(),
            PrefixStart {
                position: 0,
                cached: 0
            }
        );
        let prefilled = PrefixStart::prefilled(512);
        assert_eq!(prefilled.position, 512);
        assert_eq!(prefilled.cached, 0);
        let loaded = PrefixStart::loaded(512);
        assert_eq!(loaded.position, 512);
        assert_eq!(loaded.cached, 512);
    }

    /// Feeds model pieces through the block parser.
    fn parse(pieces: &[&str], tools: &[&str]) -> Result<Parsed> {
        let mut output = Output {
            reasoning: TextStream::new(&[])?,
            answer: TextStream::new(&[])?,
            block: Block::Content(Channel::Answer),
            answer_text: String::new(),
            reasoning_text: String::new(),
            tools: tools.iter().map(|&tool| tool.to_owned()).collect(),
            calls: Vec::new(),
            rejected: Vec::new(),
        };
        let mut streamed = Vec::new();
        let mut emit = |event: GenerationEvent<'_>| {
            if let GenerationEvent::ToolCall(index, call) = event {
                streamed.push((index, call.name.clone()));
            }
            Ok(())
        };
        for piece in pieces {
            output.token(piece.as_bytes(), &mut emit)?;
        }
        output.abandon(&mut emit)?;
        output.flush(Channel::Reasoning, &mut emit)?;
        output.flush(Channel::Answer, &mut emit)?;
        let calls: Vec<_> = output
            .calls
            .into_iter()
            .map(|call| (call.name, call.arguments))
            .collect();
        assert_eq!(
            streamed,
            calls
                .iter()
                .enumerate()
                .map(|(index, (name, _))| (index, name.clone()))
                .collect::<Vec<_>>()
        );
        Ok((output.answer_text, output.reasoning_text, calls))
    }

    const CALL: [&str; 6] = [
        "<|message_model|>",
        "fore",
        "cast",
        "<|content_invoke_tool_json|>",
        r#"{"name":"forecast","args":{"place":"Par"#,
        r#"is"}}"#,
    ];

    #[test]
    fn parses_tool_calls_after_reasoning_and_text() -> Result<()> {
        let mut pieces = vec![
            "<|message_model|>",
            "<|content_thinking|>",
            "Need the weather.",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "Checking.",
            "<|end_message|>",
        ];
        pieces.extend(CALL);
        pieces.push("<|end_message|>");
        pieces.extend(CALL);
        pieces.push("<|end_message|>");
        let (answer, reasoning, calls) = parse(&pieces, &["forecast"])?;
        assert_eq!(answer, "Checking.");
        assert_eq!(reasoning, "Need the weather.");
        assert_eq!(calls.len(), 2);
        assert!(
            calls
                .iter()
                .all(|(name, args)| name == "forecast" && *args == json!({"place": "Paris"}))
        );
        Ok(())
    }

    #[test]
    fn keeps_invalid_or_unfinished_tool_blocks_as_text() -> Result<()> {
        let raw =
            r#"forecast<|content_invoke_tool_json|>{"name":"forecast","args":{"place":"Paris"}}"#;
        let mut complete = CALL.to_vec();
        complete.push("<|end_message|>");
        // Undeclared tool.
        assert_eq!(
            parse(&complete, &["search"])?,
            (raw.to_owned(), String::new(), vec![])
        );
        // Cut off by the length limit.
        assert_eq!(
            parse(&CALL, &["forecast"])?,
            (raw.to_owned(), String::new(), vec![])
        );
        // Name and payload disagree.
        let mismatch = [
            "<|message_model|>",
            "forecast",
            "<|content_invoke_tool_json|>",
            r#"{"name":"other","args":{}}"#,
            "<|end_message|>",
        ];
        let (answer, _, calls) = parse(&mismatch, &["forecast"])?;
        assert!(calls.is_empty() && answer.starts_with("forecast<|content_invoke_tool_json|>"));
        Ok(())
    }

    pub(crate) fn cuda_state(
        model: &Model,
        capacity: usize,
        expert_cache_mib: usize,
    ) -> Result<CudaState<'_>> {
        let pages = capacity.div_ceil(KV_PAGE);
        CudaState::with_page_plan(
            model,
            KvPlan::new(capacity, vec![0; pages]),
            pages,
            false,
            (&[expert_cache_mib * 1024 * 1024], &[0]),
            KvFormat::F32,
            (AttentionFormat::Q8, PrefillActivations::F32),
        )
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn greedy_matches_decode_and_reuses_three_turns() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let mut state = cuda_state(&model, 768, 2048)?;
        let draft = std::env::var_os("BUCLE_TEST_DRAFT");
        if let Some(path) = &draft {
            state.attach_drafter(path.as_ref())?;
        }
        let mut session = Session::new(state, tokenizer, template, 768, draft.is_some());
        let options = Options {
            max_tokens: 192,
            sampling: Sampling::default(),
            stops: Vec::new(),
        };
        let effort = json!("none");
        let mut messages = Vec::new();
        for question in [
            "Reply with exactly the word hello.",
            "Now reply with exactly the word blue.",
            "What word did you just say?",
        ] {
            messages.push(json!({"role": "user", "content": question}));
            let prepared = session.prepare(&json!(messages), None, Some(&effort), &options)?;
            assert!(
                prepared.prompt.keys.starts_with(&session.cached),
                "previous turn is not a prefix"
            );
            let ids = prepared.prompt.ids.clone();
            let start = Instant::now();
            let completion = session.generate(prepared, |_, _| Ok(()))?;
            eprintln!(
                "{} generated IDs in {:.2}s: {:?}",
                completion.generated,
                start.elapsed().as_secs_f64(),
                completion.answer
            );
            assert!(!completion.length_limited);
            let actual = session
                .cached
                .get(ids.len()..)
                .context("generation IDs")?
                .iter()
                .map(|&key| key as usize)
                .collect::<Vec<_>>();
            let resumed_logits = session.logits.take().context("cached logits")?;
            session.state.reset()?;
            let mut logits = session
                .state
                .prefill(&ids)?
                .pop()
                .context("prefill logits")?;
            for &id in &actual {
                assert_eq!(Sampler::argmax(&logits)?, id);
                logits = session.state.decode(id)?;
            }
            let diff: f64 = logits
                .iter()
                .zip(&resumed_logits)
                .map(|(&left, &right)| (f64::from(left) - f64::from(right)).powi(2))
                .sum();
            let norm: f64 = logits.iter().map(|&value| f64::from(value).powi(2)).sum();
            let relative_l2 = (diff / norm).sqrt();
            eprintln!("cached vs fresh last logit row: relative L2 {relative_l2:.3e}");
            assert!(relative_l2 < 1e-4, "cached and fresh logits differ");
            session.logits = Some(logits);
            messages.push(completion.message());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn dropped_reasoning_rewinds_to_the_prompt() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        // Longer than the sliding ring, so checkpoints include the rings. The engine's
        // rewind test covers rows overwritten after the checkpoint.
        let capacity = 2048;
        let mut state = cuda_state(&model, capacity, 2048)?;
        let draft = std::env::var_os("BUCLE_TEST_DRAFT");
        if let Some(path) = &draft {
            state.attach_drafter(path.as_ref())?;
        }
        let mut session = Session::new(state, tokenizer, template, capacity, draft.is_some());
        let options = Options {
            max_tokens: 160,
            sampling: Sampling::default(),
            stops: Vec::new(),
        };
        let effort = json!("high");
        let mut messages = vec![json!({"role": "user", "content": "Name three primary colors."})];
        for turn in 0..3 {
            let prepared = session.prepare(&json!(messages), None, Some(&effort), &options)?;
            let ids = prepared.prompt.ids.clone();
            let completion = session.generate(prepared, |_, _| Ok(()))?;
            let input = ids.len() - completion.cached_prompt;
            eprintln!(
                "turn {turn}: prefilled {input} of {} prompt tokens, generated {}",
                ids.len(),
                completion.generated
            );
            assert!(!completion.reasoning.is_empty(), "expected reasoning");
            if turn > 0 {
                assert!(input < ids.len() / 2, "the prompt was not reused");
            }
            let actual = session
                .cached
                .get(ids.len()..)
                .context("generation IDs")?
                .iter()
                .map(|&key| key as usize)
                .collect::<Vec<_>>();
            let resumed = session.logits.take().context("cached logits")?;
            // Replay from scratch and leave the session as generation would have:
            // checkpoint at the prompt, positioned after the reply.
            session.state.reset()?;
            let mut logits = Vec::new();
            for chunk in ids.chunks(64) {
                logits = session
                    .state
                    .prefill(chunk)?
                    .pop()
                    .context("prefill logits")?;
            }
            session.state.checkpoint()?;
            session.prompt_logits = Some(logits.clone());
            for &id in &actual {
                assert_eq!(Sampler::argmax(&logits)?, id);
                logits = session.state.decode(id)?;
            }
            let diff: f64 = logits
                .iter()
                .zip(&resumed)
                .map(|(&left, &right)| (f64::from(left) - f64::from(right)).powi(2))
                .sum();
            let norm: f64 = logits.iter().map(|&value| f64::from(value).powi(2)).sum();
            let relative_l2 = (diff / norm).sqrt();
            eprintln!("cached vs fresh last logit row: relative L2 {relative_l2:.3e}");
            assert!(relative_l2 < 1e-4, "cached and fresh logits differ");
            session.logits = Some(logits);
            // Like most clients, send the reply back without its reasoning.
            messages.push(json!({"role": "assistant", "content": completion.answer}));
            messages.push(json!({"role": "user", "content": "Now name one more."}));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn client_failure_keeps_the_prompt_checkpoint() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let capacity = 1024;
        let mut state = cuda_state(&model, capacity, 2048)?;
        let draft = std::env::var_os("BUCLE_TEST_DRAFT");
        if let Some(path) = &draft {
            state.attach_drafter(path.as_ref())?;
        }
        let mut session = Session::new(state, tokenizer, template, capacity, draft.is_some());
        let options = Options {
            max_tokens: 96,
            sampling: Sampling::default(),
            stops: Vec::new(),
        };
        let effort = json!("none");
        let messages = json!([{"role": "user", "content": "Count from one to twenty in words."}]);
        let reference = session.generate(
            session.prepare(&messages, None, Some(&effort), &options)?,
            |_, _| Ok(()),
        )?;
        let prepared = session.prepare(&messages, None, Some(&effort), &options)?;
        let prompt = prepared.prompt_tokens();
        let mut sent = 0;
        let failed = session.generate(prepared, |_, _| {
            sent += 1;
            anyhow::ensure!(sent < 4, "client went away");
            Ok(())
        });
        assert!(failed.is_err());
        assert!(session.logits.is_none());
        let retry = session.generate(
            session.prepare(&messages, None, Some(&effort), &options)?,
            |_, _| Ok(()),
        )?;
        assert_eq!(
            retry.cached_prompt, prompt,
            "the retry prefilled the prompt"
        );
        assert_eq!(retry.answer, reference.answer);
        assert_eq!(retry.generated, reference.generated);
        Ok(())
    }

    fn synthetic_image(seed: u8, width: usize, tokens: usize) -> Result<PromptImage> {
        let pixels = bucle_engine::vision::preprocess(&bucle_engine::vision::RgbImage {
            width: 40,
            height: 40,
            data: vec![seed; 40 * 40 * 3],
        })?;
        let rows = (0..width * tokens)
            .map(|index| (index as f32 * 0.37 + f32::from(seed)).sin() * 1.4)
            .collect();
        PromptImage::new(&pixels, rows, width)
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn image_prompts_reuse_only_the_same_image() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let model = Model::load(&path)?;
        let width = model.width();
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let capacity = 512;
        let state = cuda_state(&model, capacity, 2048)?;
        let mut session = Session::new(state, tokenizer, template, capacity, false);
        let options = Options {
            max_tokens: 6,
            sampling: Sampling::default(),
            stops: Vec::new(),
        };
        let effort = json!("none");
        let messages = json!([{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "What is in this picture?"},
        ]}]);
        let (first, second) = (synthetic_image(1, width, 6)?, synthetic_image(2, width, 6)?);
        let run = |session: &mut Session<'_>,
                   image: &PromptImage|
         -> Result<(Completion, usize, usize)> {
            let prepared = session.prepare_with_images(
                &messages,
                None,
                Some(&effort),
                &options,
                std::slice::from_ref(image),
            )?;
            let tokens = prepared.prompt_tokens();
            let start = prepared.prompt.first_image().context("image span")?;
            Ok((session.generate(prepared, |_, _| Ok(()))?, tokens, start))
        };

        let (cold, tokens, start) = run(&mut session, &first)?;
        assert_eq!(cold.cached_prompt, 0);
        let (warm, _, _) = run(&mut session, &first)?;
        assert_eq!(warm.cached_prompt, tokens, "the same image was not reused");
        assert_eq!(warm.answer, cold.answer);

        let (switched, _, _) = run(&mut session, &second)?;
        assert!(
            switched.cached_prompt <= start,
            "a different image reused {} of {tokens} tokens past the image at {start}",
            switched.cached_prompt
        );
        session.state.reset()?;
        session.cached.clear();
        session.logits = None;
        session.prompt_logits = None;
        let (fresh, _, _) = run(&mut session, &second)?;
        assert_eq!(fresh.cached_prompt, 0);
        assert_eq!(switched.answer, fresh.answer);
        assert_eq!(switched.generated, fresh.generated);

        let text_only = json!([{"role": "user", "content": "What is in this picture?"}]);
        assert!(
            session
                .prepare_with_images(
                    &text_only,
                    None,
                    Some(&effort),
                    &options,
                    std::slice::from_ref(&first)
                )
                .is_err(),
            "an image without a placeholder was accepted"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF, its mmproj GGUF and a CUDA device"]
    fn reused_images_are_not_encoded_again() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let mmproj = std::env::var_os("BUCLE_TEST_MMPROJ").context("set BUCLE_TEST_MMPROJ")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let capacity = 1024;
        let state = cuda_state(&model, capacity, 2048)?;
        let mut session = Session::new(state, tokenizer, template, capacity, false);
        let projector = bucle_engine::vision::Projector::load(std::path::Path::new(&mmproj))?;
        session.set_vision(Vision::new(
            VisionEncoder::new(&projector, 0)?,
            model.width(),
        ));
        drop(projector);
        let options = Options {
            max_tokens: 4,
            sampling: Sampling::default(),
            stops: Vec::new(),
        };
        let effort = json!("none");
        let image = |seed: u8| {
            let data = (0..90 * 60 * 3)
                .map(|index: usize| (index % 251) as u8 ^ seed)
                .collect();
            let pixels = vision::preprocess(&vision::RgbImage {
                width: 90,
                height: 60,
                data,
            })?;
            PromptImage::pending(pixels, model.width())
        };
        let first = json!([{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this."},
        ]}]);
        let prepared =
            session.prepare_with_images(&first, None, Some(&effort), &options, &[image(1)?])?;
        let reply = session.generate(prepared, |_, _| Ok(()))?;

        let vision = session.vision.take();
        let mut followup = first.as_array().cloned().context("messages")?;
        followup.push(json!({"role": "assistant", "content": reply.answer}));
        followup.push(json!({"role": "user", "content": "Say more."}));
        let followup = Value::Array(followup);
        let prepared =
            session.prepare_with_images(&followup, None, Some(&effort), &options, &[image(1)?])?;
        let tokens = prepared.prompt_tokens();
        let reused = session.generate(prepared, |_, _| Ok(()))?;
        assert!(reused.cached_prompt > 0 && reused.cached_prompt < tokens);

        let prepared =
            session.prepare_with_images(&followup, None, Some(&effort), &options, &[image(2)?])?;
        let error = session
            .generate(prepared, |_, _| Ok(()))
            .err()
            .context("a new image was prefilled without an encoder")?;
        assert!(format!("{error:#}").contains("no vision encoder"));

        session.vision = vision;
        let prepared =
            session.prepare_with_images(&followup, None, Some(&effort), &options, &[image(2)?])?;
        assert_eq!(session.generate(prepared, |_, _| Ok(()))?.cached_prompt, 0);
        Ok(())
    }
}
