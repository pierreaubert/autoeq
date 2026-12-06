//! Seeded listening-stimulus synthesis for Stage 2 validation staging.
//!
//! Renders actual comparison audio (tones, bursts, sweeps, transients,
//! shaped and band-limited noise, harmonic complexes, masking probes)
//! plus level-calibrated programme material, with a content
//! manifest recording every parameter, seed, SPL mapping, and file hash.
//! JSON descriptors alone are not stimuli: only rendered WAV bytes plus
//! the manifest count as evidence inputs.
//!
//! Determinism: all randomness comes from [`SeededRng`]; rendering the
//! same spec twice yields identical bytes and an identical manifest (no
//! timestamps, relative file names only). Float synthesis may differ in
//! the last ulp across libm implementations; the manifest records the
//! platform so cross-machine comparisons stay honest.


#[path = "stimuli/consts_mod.rs"]
mod consts_mod;
#[path = "stimuli/helpers.rs"]
mod helpers;
#[path = "stimuli/render.rs"]
mod render;
#[path = "stimuli/spl_calibration.rs"]
mod spl_calibration;
#[path = "stimuli/stimulus_kind.rs"]
mod stimulus_kind;
#[cfg(test)]
#[path = "stimuli/tests.rs"]
mod tests;
#[path = "stimuli/types.rs"]
mod types;

pub use consts_mod::*;
pub use helpers::*;
pub use render::*;
pub use spl_calibration::*;
pub use stimulus_kind::*;
pub use types::*;
