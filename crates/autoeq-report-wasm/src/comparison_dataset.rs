//! Composes ordered comparison payloads from prepared report modes.
//!
//! This module coordinates existing evidence, channel, target, table, and
//! figure owners. It does not load files or reproduce DSP calculations.


mod playback_scores;

#[path = "comparison_dataset/append.rs"]
mod append;
#[path = "comparison_dataset/consts.rs"]
mod consts;
#[path = "comparison_dataset/helpers.rs"]
mod helpers;
#[path = "comparison_dataset/mode.rs"]
mod mode;
#[path = "comparison_dataset/mode_input.rs"]
mod mode_input;
#[path = "comparison_dataset/select.rs"]
mod select;
#[cfg(test)]
#[path = "comparison_dataset/tests.rs"]
mod tests;
#[path = "comparison_dataset/types.rs"]
mod types;

pub use mode_input::*;
