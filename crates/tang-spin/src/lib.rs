//! The spin language model as tensor IR, ready to serve.
//!
//! - [`graph`]: the pieces its graphs are built from (shared with the
//!   training graph in `tang-bench`'s `spin4_v2` example).
//! - [`config`]: a checkpoint's settings file and [`SpinConfig`].
//! - [`weights`]: [`SpinWeights`], a checkpoint's tensors.
//! - [`step`] (`cuda`): [`Lanes`], a step program of `b` streams and `t`
//!   tokens per run whose cost per token does not grow with the text.
//! - [`server`] (`cuda`): [`SpinServer`] and [`SpinStream`], the model behind
//!   a thread: open a stream on a prompt, step it, drop it.
//!
//! The library reads no `LM_*` or `GEN_*` environment variables; the compiler
//! and runtime underneath keep their own (`TANG_CUBLAS`, …).
pub mod config;
pub mod graph;
#[cfg(feature = "cuda")]
pub mod server;
#[cfg(feature = "cuda")]
pub mod step;
pub mod weights;

pub use config::SpinConfig;
#[cfg(feature = "cuda")]
pub use server::{uniform, Next, ServeOpts, ServeStats, SpinServer, SpinStream, Want};
#[cfg(feature = "cuda")]
pub use step::{host_cdf, host_pick, prefill, Draw, LaneState, Lanes, Phases, StepOpts, Weights};
pub use weights::SpinWeights;
