
use super::helpers::default_output_budget_db;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QualityGatePolicy {
    /// Engineering budget for loss beyond the explicitly permitted gain.
    #[serde(default = "default_output_budget_db")]
    pub max_unexplained_output_loss_db: f64,
    /// Advisory only: exceeding this marks target attainment as best effort.
    #[serde(default = "default_output_budget_db")]
    pub max_target_shortfall_db: f64,
    pub min_held_out_improvement_db: f64,
    pub max_p95_regression_db: f64,
    pub max_boost_db: f64,
    /// Largest tolerated increase of the residual above Schroeder frequency.
    ///
    /// Modal correction must not buy bass flatness with worse timbre.
    pub max_upper_band_regression_db: f64,
}

impl Default for QualityGatePolicy {
    /// Engineering-policy defaults, NOT listening-calibrated limits. They pin
    /// currently useful QA behavior; changing them changes what QA accepts.
    fn default() -> Self {
        Self {
            max_unexplained_output_loss_db: default_output_budget_db(),
            max_target_shortfall_db: default_output_budget_db(),
            min_held_out_improvement_db: 0.1,
            max_p95_regression_db: 0.25,
            max_boost_db: 12.0,
            max_upper_band_regression_db: 0.5,
        }
    }
}
