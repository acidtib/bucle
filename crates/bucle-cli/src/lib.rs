mod draft_depth;
#[cfg(feature = "cuda")]
mod http;
pub mod hub;
pub mod pool;
#[cfg(feature = "cuda")]
mod prefix_cache;
#[cfg(feature = "cuda")]
mod session;
#[cfg(feature = "cuda")]
mod startup;

#[cfg(feature = "cuda")]
use anyhow::Result;
#[cfg(feature = "cuda")]
use clap::Args;

pub use draft_depth::DraftDepth;
#[cfg(feature = "cuda")]
pub use startup::{KvFormatArg, plan_memory, print_expert_pool};
#[cfg(feature = "cuda")]
use startup::{ModelArgs, with_session};

#[cfg(feature = "cuda")]
#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[command(flatten)]
    prefix_cache: startup::PrefixCacheArgs,
}

#[cfg(feature = "cuda")]
pub fn serve(args: &ServeArgs) -> Result<()> {
    with_session(&args.model, &args.prefix_cache, |session, _| {
        http::serve(session, args.port)
    })
}
