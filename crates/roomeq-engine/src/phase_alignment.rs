//! Phase alignment optimization for subwoofer integration
//!
//! Maximizes energy sum in the crossover region between subwoofer and main speakers
//! by optimizing delay and polarity settings.
//!
//! # Algorithm
//! Uses golden section search for efficient 1D optimization of delay, combined with
//! optional A-weighting for perceptually-relevant energy computation.

mod compute;
mod helpers;
mod optimize;
mod phase_alignment_opt_config;
#[cfg(test)]
mod tests;
mod types;

pub use helpers::interpolate_curve_complex;
pub use optimize::*;
pub use phase_alignment_opt_config::*;
pub use types::*;
