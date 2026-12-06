//! Room EQ Output Types
//!
//! Types for returning optimization results and DSP chain outputs.


pub use crate::Curve;
pub use crate::IrWaveform;
pub use crate::contracts::CurveData;
pub use crate::report_contracts::LevelMatchedEpaMetrics;
pub use crate::report_contracts::{StageCheck, StageCheckKind, StageStatus};
/// Portable serialized plugin descriptor shared with canonical DSP realization.
#[doc(inline)]
pub use autoeq_core::serialized_plugins::PluginConfigWrapper;

#[path = "output/channel_dsp_chain.rs"]
mod channel_dsp_chain;
#[path = "output/continuous_area_metrics.rs"]
mod continuous_area_metrics;
#[path = "output/dsp_graph.rs"]
mod dsp_graph;
#[path = "output/helpers.rs"]
mod helpers;
#[path = "output/physical_correction_target.rs"]
mod physical_correction_target;
#[cfg(test)]
#[path = "output/tests.rs"]
mod tests;
#[path = "output/types.rs"]
mod types;

pub use channel_dsp_chain::*;
pub use continuous_area_metrics::*;
pub use dsp_graph::*;
pub use physical_correction_target::*;
pub use types::*;
