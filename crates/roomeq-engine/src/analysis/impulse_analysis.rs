//! Decomposed correction strategy for room EQ.
//!
//! Separately identify and treat different
//! acoustic phenomena with appropriate correction strategies:
//!
//! 1. **Room modes** (below Schroeder frequency): narrow resonances that are
//!    spatially consistent → aggressive, narrow-Q correction
//! 2. **Early reflections** (2-20 ms after direct sound): position-dependent
//!    coloration → reduced or no correction
//! 3. **Steady-state response** (above Schroeder frequency): smooth broadband
//!    character → gentle, broad corrections only
//!
//! The output is a per-frequency correction weight vector that can be used
//! to modulate the EQ optimizer's behavior.
//!
//! Reference: Laborie, Bruno & Montoya, AES 114th Convention (2003)

mod build;
mod compute;
mod decomposed_correction_config;
mod detect;
mod estimate;
mod inventory;
mod helpers;
mod mode_decay;
mod null_detection_config;
#[cfg(test)]
mod tests;
mod types;

pub use build::*;
pub use decomposed_correction_config::*;
pub use detect::*;
pub use inventory::*;
pub use mode_decay::*;
pub use null_detection_config::*;
pub use types::*;

/// Compute octave-band RT60 estimates for an in-memory impulse response.
pub use math_audio_dsp::analysis::compute_rt60_spectrum;
