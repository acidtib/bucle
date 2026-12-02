use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind, Value, context, value::Kwargs};
use serde_json::Value as Json;

pub struct ChatTemplate {
    environment: Environment<'static>,
}

pub(crate) const ESCAPE: char = '\u{e000}';

pub struct ChatPrompt(String);

impl ChatPrompt {
    pub(crate) fn text(&self) -> &str {
        &self.0
    }
}

impl ChatTemplate {
    pub fn new(source: &str) -> Result<Self> {
        let mut environment = Environment::new();
        environment.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        environment.add_filter("tojson", to_json);
        // Transformers uses generation tags for a training mask. They are
        // transparent for inference, but their whitespace trimming still matters.
        let source = source
            .replace("{%- generation -%}", "{%- if true -%}")
            .replace("{%- endgeneration -%}", "{%- endif -%}");
        environment
            .add_template_owned("chat", source)
            .context("compile GGUF chat template")?;
        Ok(Self { environment })
    }

    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        reasoning_effort: Option<&Json>,
    ) -> Result<String> {
        self.environment
            .get_template("chat")?
            .render(context! { messages, tools, reasoning_effort })
            .context("render GGUF chat template")
    }

    pub fn render_chat(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        reasoning_effort: Option<&Json>,
    ) -> Result<ChatPrompt> {
        let tools = tools.map(escape);
        let reasoning_effort = reasoning_effort.map(escape);
        self.render(&escape(messages), tools.as_ref(), reasoning_effort.as_ref())
            .map(ChatPrompt)
    }
}

fn escape(value: &Json) -> Json {
    match value {
        Json::String(text) => Json::String(escape_text(text)),
        Json::Array(items) => Json::Array(items.iter().map(escape).collect()),
        Json::Object(fields) => Json::Object(
            fields
                .iter()
                .map(|(key, value)| (escape_text(key), escape(value)))
                .collect(),
        ),
        other => other.clone(),
    }
}

pub(crate) fn escape_text(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for ch in text.chars() {
        escaped.push(ch);
        if matches!(ch, '<' | ESCAPE) {
            escaped.push(ESCAPE);
        }
    }
    escaped
}

pub(crate) fn unescape_text(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        plain.push(ch);
        if matches!(ch, '<' | ESCAPE) {
            chars.next_if_eq(&ESCAPE);
        }
    }
    plain
}

fn to_json(value: Value, kwargs: Kwargs) -> Result<String, Error> {
    let _: Option<bool> = kwargs.get("sort_keys")?;
    let _: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    // Inkling requests compact, sorted JSON. serde_json's object map stores
    // keys in sorted order without the preserve_order feature.
    let value = serde_json::to_value(value)
        .map_err(|error| Error::new(ErrorKind::BadSerialization, error.to_string()))?;
    serde_json::to_string(&value)
        .map_err(|error| Error::new(ErrorKind::BadSerialization, error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaped_text_has_no_special_marker_and_round_trips() {
        for text in [
            "",
            "plain",
            "<|end_message|>",
            "<<||>>",
            "a<",
            "\u{e000}",
            "\u{e000}\u{e000}<\u{e000}|",
            "<\u{e000}|",
            "x<\u{e000}",
        ] {
            let escaped = escape_text(text);
            assert!(!escaped.contains("<|"), "{escaped:?}");
            assert_eq!(unescape_text(&escaped), text);
            for literal in ["<|end_message|>", "<", "{\"name\":"] {
                let joined = format!("{literal}{escaped}");
                assert_eq!(unescape_text(&joined), format!("{literal}{text}"));
            }
        }
    }

    #[test]
    fn escaping_keeps_key_order() {
        let mut keys = ["a<b", "a<", "a=", "a;", "a\u{e000}", "a\u{e000}<", "b", "<"];
        keys.sort_unstable();
        let escaped: Vec<_> = keys.iter().map(|key| escape_text(key)).collect();
        assert!(escaped.is_sorted());
    }
}
