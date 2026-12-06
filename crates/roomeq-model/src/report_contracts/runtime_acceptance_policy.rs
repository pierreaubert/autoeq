
use super::helpers::RUNTIME_ACCEPTANCE_POLICY_VERSION;
use super::types::RuntimeOutputClass;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Versioned limits applied to production RoomEQ output.
///
/// The output class changes only temporal limits. Spectral, spatial, boost,
/// headroom, and realization limits are invariant across filter classes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RuntimeAcceptancePolicy {
    pub version: String,
    pub output_class: RuntimeOutputClass,
    pub max_post_p95_abs_residual_db: f64,
    pub max_post_worst_abs_residual_db: f64,
    pub max_worst_position_regression_db: f64,
    /// Ceiling for the gain backstop in dB.
    ///
    /// Both the realized acoustic response ratio (`max_boost_db`) and the
    /// electrical filter-gain bound (`max_electrical_boost_db`) must satisfy
    /// this ceiling. Improved interference near a baseline null does not
    /// exempt an acoustic excess. Unevaluable electrical evidence fails closed.
    pub max_boost_db: f64,
    pub min_available_headroom_db: f64,
    pub max_latency_ms: f64,
    /// Runtime ceiling for the aggregate masking-derived audible
    /// pre-ringing (`TemporalQualityEvidence.pre_ringing_audible_db`).
    /// Distinct from the −30 dB per-channel FIR design threshold, which
    /// applies at design time, not to this aggregate.
    #[serde(alias = "max_pre_ringing_energy_db")]
    pub max_pre_ringing_audible_db: f64,
    pub max_induced_group_delay_rms_ms: f64,
    pub max_realization_error_db: f64,
}

impl RuntimeAcceptancePolicy {
    pub fn for_output_class(output_class: RuntimeOutputClass) -> Self {
        let (max_latency_ms, max_induced_group_delay_rms_ms) = match output_class {
            RuntimeOutputClass::LowLatencyIir => (10.0, 5.0),
            RuntimeOutputClass::Fir => (250.0, 25.0),
            RuntimeOutputClass::Hybrid => (100.0, 10.0),
        };
        Self {
            version: RUNTIME_ACCEPTANCE_POLICY_VERSION.to_string(),
            output_class,
            max_post_p95_abs_residual_db: 6.0,
            max_post_worst_abs_residual_db: 12.0,
            max_worst_position_regression_db: 0.25,
            max_boost_db: 12.0,
            min_available_headroom_db: -12.0,
            max_latency_ms,
            max_pre_ringing_audible_db: -20.0,
            max_induced_group_delay_rms_ms,
            max_realization_error_db: 0.25,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != RUNTIME_ACCEPTANCE_POLICY_VERSION {
            return Err(format!(
                "unsupported runtime acceptance policy version '{}'; expected '{}'",
                self.version, RUNTIME_ACCEPTANCE_POLICY_VERSION
            ));
        }
        let finite = [
            self.max_post_p95_abs_residual_db,
            self.max_post_worst_abs_residual_db,
            self.max_worst_position_regression_db,
            self.max_boost_db,
            self.min_available_headroom_db,
            self.max_latency_ms,
            self.max_pre_ringing_audible_db,
            self.max_induced_group_delay_rms_ms,
            self.max_realization_error_db,
        ]
        .into_iter()
        .all(f64::is_finite);
        if !finite
            || self.max_post_p95_abs_residual_db < 0.0
            || self.max_post_worst_abs_residual_db < 0.0
            || self.max_worst_position_regression_db < 0.0
            || self.max_boost_db < 0.0
            || self.max_latency_ms < 0.0
            || self.max_induced_group_delay_rms_ms < 0.0
            || self.max_realization_error_db < 0.0
        {
            return Err("runtime acceptance policy contains invalid limits".to_string());
        }
        Ok(())
    }
}
