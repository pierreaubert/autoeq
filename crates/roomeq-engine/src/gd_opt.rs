//! Group Delay Optimisation v2 — IIR path (Phase GD-3a).
//!
//! Finds per-channel `(delay_ms, allpass_filters, polarity)` that minimise
//! the RMS group-delay deviation of the **summed complex response** at the
//! listening position, weighted by per-bin coherence².
//!
//! Features:
//! - Core DE-based optimiser (`optimize_group_delay`)
//! - Adaptive AP bootstrap (`optimize_group_delay_adaptive`, §3.3)
//! - Multi-mode dispatch (`optimize_group_delay_for_mode`, §3.7)
//!
//! References: `docs/gd_opt_v2_plan.md` §3.

mod build;
mod channel_measurement_input;
mod compute;
mod decode;
mod gd_opt_config;
mod group_delay_opt_summary;
mod helpers;
mod optimize;
#[cfg(test)]
mod tests;
mod types;

pub use build::*;
pub use gd_opt_config::*;
pub use group_delay_opt_summary::*;
pub use helpers::*;
pub use optimize::*;
pub use types::*;
