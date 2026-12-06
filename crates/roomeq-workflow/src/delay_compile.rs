//! Graph-domain compilation passes over replay-mirrored branches.
//!
//! Optimizers express alignment as relative advances that may be negative,
//! but a real-time delay block cannot produce future samples. The causal
//! pass compiles every delay element in the serialized graph (route delays,
//! channel delay plugins, driver delay plugins) to nonnegative values while
//! preserving all inter-branch timing relationships: every branch total
//! rises by the same common offset, which the report serializes. A second
//! pass bounds electrical filter boost per branch for audit.
//!
//! The algorithm is additive-only and idempotent. Per branch, negative
//! elements are zeroed once each (shared elements affect every sharing
//! branch identically) and the branch deficit is recorded. The common
//! offset is the maximum deficit; each branch receives its remainder on
//! its route delay, or on a channel delay plugin for non-routed branches.
//! A graph without negatives compiles to a zero offset with no changes.
//!
//! Branch membership mirrors final-seat replay exactly: routed branches
//! cover the input chain `pre_route` delays, the route delay, the post
//! chain `post_route` delays, and the matched driver delays; non-routed
//! branches cover whole channel and driver chains. Delays outside the
//! replayed stages are still zeroed for playback causality, with an
//! advisory recording the replay divergence.


#[path = "delay_compile/branch.rs"]
mod branch;
#[path = "delay_compile/branch_endpoints.rs"]
mod branch_endpoints;
#[path = "delay_compile/delay_location.rs"]
mod delay_location;
#[path = "delay_compile/helpers.rs"]
mod helpers;
#[path = "delay_compile/routed.rs"]
mod routed;
#[path = "delay_compile/standalone.rs"]
mod standalone;
#[cfg(test)]
#[path = "delay_compile/tests.rs"]
mod tests;
#[path = "delay_compile/types.rs"]
mod types;

pub use helpers::*;
pub(crate) use standalone::*;
pub use types::*;
