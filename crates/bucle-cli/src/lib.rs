#![cfg(feature = "cuda")]

mod chat;
mod http;
mod session;
mod startup;
mod tui;

use anyhow::Result;
use clap::Args;

pub use chat::{ChatArgs, chat};
use startup::{ModelArgs, with_session};
pub use startup::{plan_memory, print_expert_pool};

#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value_t = 8080)]
    port: u16,
}

pub fn serve(args: &ServeArgs) -> Result<()> {
    with_session(&args.model, |session, _| http::serve(session, args.port))
}
