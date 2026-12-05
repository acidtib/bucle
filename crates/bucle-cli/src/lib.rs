#[cfg(any(feature = "cuda", test))]
mod device_costs;
#[cfg(any(feature = "cuda", test))]
pub mod doctor;
mod draft_depth;
#[cfg(any(feature = "cuda", test))]
mod gpus;
#[cfg(feature = "cuda")]
mod http;
pub mod hub;
#[cfg(feature = "cuda")]
pub mod plan;
pub mod pool;
#[cfg(feature = "cuda")]
mod prefix_cache;
pub mod prompt_images;
#[cfg(feature = "cuda")]
mod session;
#[cfg(feature = "cuda")]
mod startup;

#[cfg(feature = "cuda")]
use anyhow::Result;
#[cfg(feature = "cuda")]
use clap::Args;

#[cfg(feature = "cuda")]
pub use device_costs::{DeviceCostsArgs, resolve as resolve_device_costs};
pub use draft_depth::DraftDepth;
#[cfg(feature = "cuda")]
pub use gpus::report_startup;
#[cfg(feature = "cuda")]
pub use startup::{KvFormatArg, Reserve, model_dense_bytes, plan_memory, print_expert_pool};
#[cfg(feature = "cuda")]
use startup::{ModelArgs, with_session};

#[cfg(feature = "cuda")]
#[derive(Args)]
pub struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(
        long,
        default_value_t = 32,
        value_parser = clap::value_parser!(u64).range(1..=1024),
        help = "Largest request body to accept, in MiB; larger ones get HTTP 413"
    )]
    max_request_mib: u64,
    #[arg(
        long,
        default_value_t = 100,
        value_parser = clap::value_parser!(u64).range(1..=10_000),
        help = "Most images one request may carry; more get HTTP 400"
    )]
    max_images: u64,
    #[command(flatten)]
    prefix_cache: startup::PrefixCacheArgs,
    #[command(flatten)]
    vision: startup::VisionArgs,
    #[command(flatten)]
    pool: pool::PoolArgs,
}

#[cfg(feature = "cuda")]
pub fn serve(args: &ServeArgs) -> Result<()> {
    pool::start_services(&args.pool)?;
    with_session(
        &args.model,
        &args.prefix_cache,
        Some(&args.vision),
        |session, _| {
            http::serve(
                session,
                args.port,
                args.max_request_mib * 1024 * 1024,
                usize::try_from(args.max_images)
                    .map_err(|_| anyhow::anyhow!("--max-images is too large"))?,
            )
        },
    )
}
