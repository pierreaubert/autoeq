//! Replay explicitly expanded electrical paths before acoustic summation.
//!
//! The topology owner must expand routes and physical drivers into paths, with
//! gain/crossover/delay owned exactly once. This module never derives electrical
//! gain from a microphone response or guesses an unexpanded driver mapping.


#[path = "electrical_headroom/assess.rs"]
mod assess;
#[path = "electrical_headroom/expand.rs"]
mod expand;
#[path = "electrical_headroom/helpers.rs"]
mod helpers;
#[path = "electrical_headroom/replay.rs"]
mod replay;
#[cfg(test)]
#[path = "electrical_headroom/tests.rs"]
mod tests;
#[path = "electrical_headroom/types.rs"]
mod types;

pub use assess::*;
pub use expand::*;
pub use helpers::*;
pub use replay::*;
pub use types::*;
