//! Spatial robustness analysis for multi-position room measurements.
//!
//! Implements spatial robustness optimization:
//! 1. RMS power spectrum averaging across measurement positions
//! 2. Spatial variance computation per frequency bin
//! 3. Correction depth mask: full correction where variance is low (room modes),
//!    reduced correction where variance is high (position-dependent effects)
//! 4. Bootstrap confidence band on the RMS-averaged target — supports
//!    measurement-uncertainty-aware robust optimization downstream.
//!
//! Reference: Brännmark & Sternad, AES 124th Convention (2008)
//! Reference: Patent EP2104374B1 — spatial zero clustering
//! Reference: Efron, "Bootstrap Methods: Another Look at the Jackknife" (1979)

mod analyze;
mod bootstrap;
mod bootstrap_config;
mod helpers;
mod rms;
mod spatial;
mod spatial_robustness_config;
#[cfg(test)]
mod tests;
mod types;

pub use analyze::*;
pub use bootstrap::*;
pub use bootstrap_config::*;
pub use rms::*;
pub use spatial::*;
pub use spatial_robustness_config::*;
pub use types::*;
