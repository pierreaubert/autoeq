//! Experimental EPA (Evaluation, Potency, Activity) transfer-response diagnostics.
//!
//! Maps transfer-response shape metrics onto semantic-differential dimensions
//! for reporting. These descriptors are not programme-audio perceptual
//! predictions and do not steer the active EPA spectral-flatness optimizer.

mod compute;
mod db;
mod epa;
mod helpers;
mod level_matching;
mod temporal;
#[cfg(test)]
mod tests;
mod types;

pub use autoeq_core::optim_types::{
    EpaConfig, EpaScore, TemporalIrMaskingMetrics, TemporalMaskingConfig, TemporalMaskingProfile,
};
pub use compute::*;
pub use epa::*;
#[doc(inline)]
pub use level_matching::reference_band_energy_db;
pub use temporal::*;
pub use types::*;
