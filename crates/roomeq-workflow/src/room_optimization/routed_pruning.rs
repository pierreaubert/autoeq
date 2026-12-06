//! Cumulative pruning against frozen, delivered multi-output playback.


#[path = "routed_pruning/evidence.rs"]
mod evidence;
#[path = "routed_pruning/location.rs"]
mod location;
#[path = "routed_pruning/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "routed_pruning/tests.rs"]
mod tests;
#[path = "routed_pruning/types.rs"]
mod types;

pub(super) use location::*;
pub(super) use helpers::*;
