use anyhow::{Context, Result, ensure};
use bucle_engine::cuda::CudaState;
use bucle_tokens::{ChatTemplate, Sampler, Sampling, TextStream, Tokenizer};
use serde_json::{Value, json};

pub(crate) struct Options {
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub stops: Vec<String>,
}

pub(crate) struct Prepared<'a> {
    ids: Vec<usize>,
    sampler: Sampler,
    max_tokens: usize,
    stream: TextStream<'a>,
}

impl Prepared<'_> {
    pub fn prompt_tokens(&self) -> usize {
        self.ids.len()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Channel {
    Answer,
    Reasoning,
}

pub(crate) enum GenerationEvent<'a> {
    Decoding { context: usize, input: usize },
    Text(Channel, &'a str),
    Progress { generated: usize, context: usize },
}

pub(crate) struct Completion {
    pub answer: String,
    pub reasoning: String,
    pub generated: usize,
    pub length_limited: bool,
    pub interrupted: bool,
    pub stop: Option<String>,
}

impl Completion {
    pub fn message(&self) -> Value {
        if self.reasoning.is_empty() {
            json!({"role": "assistant", "content": self.answer})
        } else {
            json!({"role": "assistant", "content": self.answer, "reasoning_content": self.reasoning})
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
    cached: Vec<usize>,
    logits: Option<Vec<f32>>,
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
        }
    }

    pub fn prepare<'a>(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        effort: Option<&Value>,
        options: &'a Options,
    ) -> Result<Prepared<'a>> {
        let rendered = self.template.render(messages, tools, effort)?;
        let ids = self.tokenizer.encode(&rendered, true)?;
        self.prepare_ids(ids, options)
    }

    pub fn prepare_terminal_turn<'a>(
        &self,
        text: &str,
        effort: &Value,
        close_previous: bool,
        options: &'a Options,
    ) -> Result<Prepared<'a>> {
        let user = json!([{"role": "user", "content": text}]);
        if self.cached.is_empty() {
            return self.prepare(&user, None, Some(effort), options);
        }
        let effort_message = self.template.render(&json!([]), None, Some(effort))?;
        let rendered = self.template.render(&user, None, Some(effort))?;
        let suffix = rendered
            .strip_prefix(&effort_message)
            .context("missing thinking-effort prefix")?;
        let mut ids = self.cached.clone();
        if close_previous {
            // A length limit can leave a content block open. Close the turn
            // before adding the next user without discarding its cached state.
            let end_message = self.tokenizer.encode("<|end_message|>", true)?;
            if !ids.ends_with(&end_message) {
                ids.extend(end_message);
            }
            ids.push(self.tokenizer.end_of_turn());
        }
        ids.extend(self.tokenizer.encode(suffix, true)?);
        self.prepare_ids(ids, options)
    }

    fn prepare_ids<'a>(&self, ids: Vec<usize>, options: &'a Options) -> Result<Prepared<'a>> {
        ensure!(options.max_tokens > 0, "max_tokens must be positive");
        ensure!(
            !ids.is_empty() && ids.len() < self.capacity,
            "prompt has {} tokens; context capacity is {}",
            ids.len(),
            self.capacity
        );
        Ok(Prepared {
            max_tokens: options.max_tokens.min(self.capacity - ids.len()),
            ids,
            sampler: Sampler::new(options.sampling)?,
            stream: TextStream::new(&options.stops)?,
        })
    }

    pub fn generate(
        &mut self,
        prepared: Prepared<'_>,
        mut emit: impl FnMut(Channel, &str) -> Result<()>,
    ) -> Result<Completion> {
        self.generate_observed(
            prepared,
            || false,
            |event| {
                if let GenerationEvent::Text(channel, text) = event {
                    emit(channel, text)?;
                }
                Ok(())
            },
        )
    }

    pub fn generate_observed(
        &mut self,
        prepared: Prepared<'_>,
        interrupted: impl Fn() -> bool,
        mut event: impl FnMut(GenerationEvent<'_>) -> Result<()>,
    ) -> Result<Completion> {
        let Prepared {
            ids,
            mut sampler,
            max_tokens,
            stream,
        } = prepared;
        let prior = self.logits.take();
        let reuse = prior.is_some() && ids.starts_with(&self.cached);
        let prefix = if reuse {
            self.cached.len()
        } else {
            self.state.reset()?;
            0
        };
        let mut logits = if reuse && ids.len() == prefix {
            prior.context("missing prefix logits")?
        } else {
            // Bound host memory: the engine returns an entire logit row for every
            // prefill token, while generation only needs the final row.
            let mut last = None;
            for chunk in ids
                .get(prefix..)
                .context("invalid prompt prefix")?
                .chunks(64)
            {
                last = self.state.prefill(chunk)?.pop();
            }
            last.context("missing prefill logits")?
        };
        self.cached = ids;

        let end = self.tokenizer.end_of_turn();
        let mut output = Output {
            reasoning: TextStream::new(&[])?,
            answer: stream,
            channel: Channel::Answer,
            answer_text: String::new(),
            reasoning_text: String::new(),
        };
        let mut stopped = false;
        let mut generated = 0;
        let mut cancelled = false;
        event(GenerationEvent::Decoding {
            context: self.cached.len(),
            input: self.cached.len() - prefix,
        })?;
        while generated < max_tokens && !stopped {
            if interrupted() {
                cancelled = true;
                break;
            }
            let mut emit = |channel, text: &str| event(GenerationEvent::Text(channel, text));
            let anchor = sampler.sample(&logits)?;
            let draft_count = (max_tokens - generated - 1).min(3);
            if self.use_draft && sampler.greedy() && draft_count > 0 && anchor != end {
                let mut proposed = vec![anchor];
                proposed.extend(self.state.draft(anchor, draft_count)?);
                let verified = self.state.verify(&proposed)?;
                let mut accepted = 0;
                for (id, row) in proposed.into_iter().zip(verified) {
                    if accepted != 0 && id != Sampler::argmax(&logits)? {
                        break;
                    }
                    accepted += 1;
                    generated += 1;
                    self.cached.push(id);
                    logits = row;
                    stopped = id == end || output.token(self.tokenizer.piece(id)?, &mut emit)?;
                    if stopped {
                        break;
                    }
                }
                self.state.commit(accepted)?;
            } else {
                generated += 1;
                self.cached.push(anchor);
                stopped =
                    anchor == end || output.token(self.tokenizer.piece(anchor)?, &mut emit)?;
                logits = self.state.decode(anchor)?;
            }
            event(GenerationEvent::Progress {
                generated,
                context: self.cached.len(),
            })?;
        }
        let mut emit = |channel, text: &str| event(GenerationEvent::Text(channel, text));
        output.flush(Channel::Reasoning, &mut emit)?;
        output.flush(Channel::Answer, &mut emit)?;
        self.logits = Some(logits);
        Ok(Completion {
            answer: output.answer_text,
            reasoning: output.reasoning_text,
            generated,
            length_limited: !stopped,
            interrupted: cancelled,
            stop: output.answer.matched().map(str::to_owned),
        })
    }
}

struct Output<'a> {
    reasoning: TextStream<'a>,
    answer: TextStream<'a>,
    channel: Channel,
    answer_text: String,
    reasoning_text: String,
}

impl Output<'_> {
    fn token(
        &mut self,
        piece: &[u8],
        emit: &mut impl FnMut(Channel, &str) -> Result<()>,
    ) -> Result<bool> {
        match piece {
            b"<|message_model|>" => {}
            b"<|content_thinking|>" => self.channel = Channel::Reasoning,
            b"<|content_text|>" => self.channel = Channel::Answer,
            b"<|end_message|>" if self.channel == Channel::Reasoning => {
                self.flush(Channel::Reasoning, emit)?;
                self.channel = Channel::Answer;
            }
            b"<|end_message|>" => {}
            _ => {
                let text = match self.channel {
                    Channel::Answer => self.answer.push(piece),
                    Channel::Reasoning => self.reasoning.push(piece),
                };
                self.emit(self.channel, &text, emit)?;
            }
        }
        Ok(self.answer.matched().is_some())
    }

    fn emit(
        &mut self,
        channel: Channel,
        text: &str,
        emit: &mut impl FnMut(Channel, &str) -> Result<()>,
    ) -> Result<()> {
        if !text.is_empty() {
            match channel {
                Channel::Answer => self.answer_text.push_str(text),
                Channel::Reasoning => self.reasoning_text.push_str(text),
            }
            emit(channel, text)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        channel: Channel,
        emit: &mut impl FnMut(Channel, &str) -> Result<()>,
    ) -> Result<()> {
        let text = match channel {
            Channel::Answer => self.answer.finish(),
            Channel::Reasoning => self.reasoning.finish(),
        };
        self.emit(channel, &text, emit)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use bucle_engine::Model;

    use super::*;

    #[test]
    #[ignore = "requires the Inkling 2 Mini GGUF and a CUDA device"]
    fn greedy_matches_decode_and_reuses_three_turns() -> Result<()> {
        let path = std::env::var_os("BUCLE_TEST_MODEL").context("set BUCLE_TEST_MODEL")?;
        let model = Model::load(&path)?;
        let tokenizer = Tokenizer::load(&path)?;
        let template = ChatTemplate::new(tokenizer.chat_template())?;
        let mut state = CudaState::with_expert_cache(&model, 768, false, (2048, 0))?;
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
                prepared.ids.starts_with(&session.cached),
                "previous turn is not a prefix"
            );
            let ids = prepared.ids.clone();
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
                .to_vec();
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
}
