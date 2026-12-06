
use super::metrics::weighted_rms;
use autoeq_core::Curve;
pub use frozen_output_loss::{FrozenOutputLoss, OutputLossRms, evaluate_frozen_output_loss};
#[doc(inline)]
pub use frozen_residual_samples::{FrozenResidualSamples, frozen_grid_residual_samples};
#[doc(inline)]
pub use roomeq_model::{
    AcousticQualityScorecard, CoherentTimingEvidence, QualityPartitionMetrics,
    TemporalQualityEvidence,
};

mod frozen_output_loss;
mod frozen_residual_samples;

#[path = "quality/evaluate.rs"]
mod evaluate;
#[path = "quality/helpers.rs"]
mod helpers;
#[path = "quality/quality_evaluation_config.rs"]
mod quality_evaluation_config;
#[path = "quality/quality_gate_policy.rs"]
mod quality_gate_policy;
#[path = "quality/quality_regression_policy.rs"]
mod quality_regression_policy;
#[cfg(test)]
#[path = "quality/tests.rs"]
mod tests;
#[path = "quality/types.rs"]
mod types;

pub use evaluate::*;
pub use helpers::*;
pub use quality_evaluation_config::*;
pub use quality_gate_policy::*;
pub use quality_regression_policy::*;
pub use types::*;

use helpers::curve_max_freq;
use helpers::frozen_samples_sha256;
use helpers::sample_log;
use helpers::validate_pairs;
use quality_evaluation_config::aligned_samples;
use types::Sample;
