//! Canonical shared optimizer settings, EPA types, and run-evidence primitives.
//!
//! Defined once in `autoeq-core` and re-exported by `autoeq-optim` and
//! `roomeq-model` so neither crate duplicates or adapts identical structs.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Configuration for asymmetric loss weighting.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(default)]
pub struct AsymmetricLossConfig {
    /// Weight for positive errors (peaks above `transition_freq`). Default: 2.0
    pub peak_weight: f64,
    /// Weight for negative errors (dips above `transition_freq`). Default: 1.0
    pub dip_weight: f64,
    /// Weight for bass peaks (below `transition_freq`). Default: 5.0
    pub bass_peak_weight: f64,
    /// Weight for bass dips (below `transition_freq`). Default: 1.0
    pub bass_dip_weight: f64,
    /// Transition frequency between bass and mid/treble weighting. Default: 300.0 Hz
    pub transition_freq: f64,
}

impl AsymmetricLossConfig {
    /// Symmetric unity weights (`1.0` for all peak and dip branches).
    pub const fn symmetric() -> Self {
        Self {
            peak_weight: 1.0,
            dip_weight: 1.0,
            bass_peak_weight: 1.0,
            bass_dip_weight: 1.0,
            transition_freq: 300.0,
        }
    }

    /// Whether all peak and dip weights equal `1.0` within floating-point tolerance.
    pub fn is_symmetric(&self) -> bool {
        (self.peak_weight - 1.0).abs() <= 1e-12
            && (self.dip_weight - 1.0).abs() <= 1e-12
            && (self.bass_peak_weight - 1.0).abs() <= 1e-12
            && (self.bass_dip_weight - 1.0).abs() <= 1e-12
    }
}

impl Default for AsymmetricLossConfig {
    fn default() -> Self {
        Self {
            peak_weight: 2.0,
            dip_weight: 1.0,
            bass_peak_weight: 5.0,
            bass_dip_weight: 1.0,
            transition_freq: 300.0,
        }
    }
}

/// Frequency band configuration for weighted loss.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct FrequencyBandWeights {
    /// Bass band minimum frequency (Hz)
    pub bass_min: f64,
    /// Bass band maximum frequency (Hz)
    pub bass_max: f64,
    /// Midrange band minimum frequency (Hz)
    pub mid_min: f64,
    /// Midrange band maximum frequency (Hz)
    pub mid_max: f64,
    /// Treble band minimum frequency (Hz)
    pub treble_min: f64,
    /// Treble band maximum frequency (Hz)
    pub treble_max: f64,
    /// Weight for bass band (default: 2.0)
    pub bass_weight: f64,
    /// Weight for midrange band (default: 1.0)
    pub mid_weight: f64,
    /// Weight for treble band (default: 0.8)
    pub treble_weight: f64,
}

impl Default for FrequencyBandWeights {
    fn default() -> Self {
        Self {
            bass_min: 20.0,
            bass_max: 200.0,
            mid_min: 200.0,
            mid_max: 4_000.0,
            treble_min: 4_000.0,
            treble_max: 20_000.0,
            bass_weight: 2.0,
            mid_weight: 1.0,
            treble_weight: 0.8,
        }
    }
}

/// Program-material bias for temporal masking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TemporalMaskingProfile {
    /// Percussive material: modal ringing is least masked.
    Transient,
    /// General music / film content.
    #[default]
    Mixed,
    /// Sustained material: late modal decay is partly masked by ongoing tone.
    Sustained,
}

fn default_true() -> bool {
    true
}
fn default_temporal_masking_weight() -> f64 {
    0.15
}
fn default_ir_temporal_masking_weight() -> f64 {
    0.05
}
fn default_pre_mask_ms() -> f64 {
    3.0
}
fn default_post_mask_ms() -> f64 {
    120.0
}
fn default_pre_ringing_weight() -> f64 {
    2.0
}
fn default_post_ringing_weight() -> f64 {
    1.0
}
fn default_ir_audibility_threshold_db() -> f64 {
    -45.0
}
fn default_flatness_erb_weight() -> f64 {
    1.0
}

/// Experimental EPA temporal-diagnostic configuration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TemporalMaskingConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_temporal_masking_weight")]
    pub weight: f64,
    #[serde(default)]
    pub profile: TemporalMaskingProfile,
    #[serde(default = "default_true")]
    pub ir_enabled: bool,
    #[serde(default = "default_ir_temporal_masking_weight")]
    pub ir_weight: f64,
    #[serde(default = "default_pre_mask_ms")]
    pub pre_mask_ms: f64,
    #[serde(default = "default_post_mask_ms")]
    pub post_mask_ms: f64,
    #[serde(default = "default_pre_ringing_weight")]
    pub pre_ringing_weight: f64,
    #[serde(default = "default_post_ringing_weight")]
    pub post_ringing_weight: f64,
    #[serde(default = "default_ir_audibility_threshold_db")]
    pub ir_audibility_threshold_db: f64,
}

impl Default for TemporalMaskingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            weight: default_temporal_masking_weight(),
            profile: TemporalMaskingProfile::Mixed,
            ir_enabled: true,
            ir_weight: default_ir_temporal_masking_weight(),
            pre_mask_ms: default_pre_mask_ms(),
            post_mask_ms: default_post_mask_ms(),
            pre_ringing_weight: default_pre_ringing_weight(),
            post_ringing_weight: default_post_ringing_weight(),
            ir_audibility_threshold_db: default_ir_audibility_threshold_db(),
        }
    }
}

/// True impulse-response temporal masking metrics for FIR / phase correction.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TemporalIrMaskingMetrics {
    pub main_index: usize,
    pub main_time_ms: f64,
    pub pre_ringing_peak_db: f64,
    pub post_ringing_peak_db: f64,
    pub pre_ringing_audible_db: f64,
    pub post_ringing_audible_db: f64,
    pub pre_energy_ratio_db: f64,
    pub penalty: f64,
    pub taps: usize,
    pub sample_rate_hz: f64,
    pub masking_profile: String,
    pub pre_mask_ms: f64,
    pub post_mask_ms: f64,
    pub audibility_threshold_db: f64,
}

/// Experimental EPA diagnostics and optimizer flatness configuration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct EpaConfig {
    pub listening_level_phon: f64,
    pub target_sharpness: f64,
    pub max_roughness: f64,
    pub evaluation_weight: f64,
    pub potency_weight: f64,
    pub activity_weight: f64,
    #[serde(default)]
    pub flatness_band_weights: FrequencyBandWeights,
    #[serde(default = "default_flatness_erb_weight")]
    pub flatness_erb_weight: f64,
    #[serde(default)]
    pub flatness_band_weight: f64,
    #[serde(default)]
    pub temporal_masking: TemporalMaskingConfig,
}

impl Default for EpaConfig {
    fn default() -> Self {
        Self {
            listening_level_phon: 75.0,
            target_sharpness: 1.2,
            max_roughness: 0.5,
            evaluation_weight: 0.6,
            potency_weight: 0.2,
            activity_weight: 0.2,
            flatness_band_weights: FrequencyBandWeights::default(),
            flatness_erb_weight: 1.0,
            flatness_band_weight: 0.0,
            temporal_masking: TemporalMaskingConfig::default(),
        }
    }
}

/// EPA dimensions computed from a frequency response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EpaScore {
    pub evaluation: f64,
    pub potency: f64,
    pub activity: f64,
    pub preference: f64,
    pub sharpness_acum: f64,
    pub roughness: f64,
    pub total_loudness_sone: f64,
    pub loudness_balance: f64,
}

fn default_deadband_bass_db() -> f64 {
    0.25
}
fn default_deadband_mid_db() -> f64 {
    0.75
}
fn default_deadband_treble_db() -> f64 {
    1.0
}
fn default_deadband_bass_mid_hz() -> f64 {
    250.0
}
fn default_deadband_mid_treble_hz() -> f64 {
    2_000.0
}
fn default_deadband_schroeder_hz() -> f64 {
    300.0
}

/// Heuristic residual deadband applied after perceptual or octave smoothing.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct AudibilityDeadbandConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_deadband_bass_db")]
    pub bass_db: f64,
    #[serde(default = "default_deadband_mid_db")]
    pub mid_db: f64,
    #[serde(default = "default_deadband_treble_db")]
    pub treble_db: f64,
    #[serde(default = "default_deadband_bass_mid_hz")]
    pub bass_mid_hz: f64,
    #[serde(default = "default_deadband_mid_treble_hz")]
    pub mid_treble_hz: f64,
    #[serde(default = "default_true")]
    pub disable_below_schroeder: bool,
    #[serde(default = "default_deadband_schroeder_hz")]
    pub schroeder_hz: f64,
}

impl Default for AudibilityDeadbandConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bass_db: default_deadband_bass_db(),
            mid_db: default_deadband_mid_db(),
            treble_db: default_deadband_treble_db(),
            bass_mid_hz: default_deadband_bass_mid_hz(),
            mid_treble_hz: default_deadband_mid_treble_hz(),
            disable_below_schroeder: true,
            schroeder_hz: default_deadband_schroeder_hz(),
        }
    }
}

/// Explicit evidence for a measured modal resonance.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct ModeProximityEvidence {
    pub frequency_hz: f64,
    pub q: f64,
    pub prominence_db: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_severity_db: Option<f64>,
}

/// Multi-measurement scalarization strategy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MultiMeasurementStrategy {
    #[default]
    Average,
    WeightedSum,
    Minimax,
    VariancePenalized,
    SpatialRobustness,
    MinimaxUncertainty,
}

/// Structured termination cause of an optimizer invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerTermination {
    Converged,
    EvaluationLimit,
    NonConverged,
    UserStopped,
    TimedOut,
    BackendFailure,
    InvalidResult,
}

/// Confidence verdict for an optimizer run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerConfidence {
    High,
    Low,
    Unusable,
}

/// Evidence for one restart attempt inside an optimizer run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizerRestartEvidence {
    pub attempt: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub termination: OptimizerTermination,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
}
