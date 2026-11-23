use std::io;

use anyhow::{Context, Result};
use bucle_tokens::{ChatTemplate, Tokenizer};
use serde_json::Value;

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("usage: render_chat MODEL")?;
    let tokenizer = Tokenizer::load(path)?;
    let template = ChatTemplate::new(tokenizer.chat_template())?;
    for line in io::stdin().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let prompt = template.render(
            request.get("messages").context("missing messages")?,
            request.get("tools"),
            request.get("reasoning_effort"),
        )?;
        println!("{}", serde_json::to_string(&prompt)?);
    }
    Ok(())
}
