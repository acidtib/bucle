use std::io;

use anyhow::{Context, Result, ensure};
use bucle_tokens::Tokenizer;

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("usage: tokenize MODEL")?;
    let tokenizer = Tokenizer::load(path)?;
    let specials: Vec<_> = tokenizer.special_tokens().collect();
    for (text, id) in &specials {
        ensure!(
            tokenizer.encode(text, true)? == [*id],
            "special token {text}"
        );
    }
    println!("{}", serde_json::to_string(&specials)?);
    for line in io::stdin().lines() {
        let (text, parse_special): (String, bool) = serde_json::from_str(&line?)?;
        let ids = tokenizer.encode(&text, parse_special)?;
        ensure!(tokenizer.decode(&ids)? == text, "decode did not round-trip");
        println!("{}", serde_json::to_string(&ids)?);
    }
    Ok(())
}
