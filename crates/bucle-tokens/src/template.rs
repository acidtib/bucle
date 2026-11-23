use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind, Value, context, value::Kwargs};
use serde_json::Value as Json;

pub struct ChatTemplate {
    environment: Environment<'static>,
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
