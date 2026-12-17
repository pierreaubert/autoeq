use super::audibility_deadband_config::AudibilityDeadbandConfig;
use super::auto_optimizer_config::AutoOptimizerConfig;
use super::cea2034_correction_config::Cea2034CorrectionConfig;
use super::channel_matching_config::ChannelMatchingConfig;
use super::decomposed_correction_serde_config::DecomposedCorrectionSerdeConfig;
use super::decomposed_correction_serde_config::decomposed_correction_is_default;
use super::default::default_algorithm;
use super::default::default_asymmetric_loss;
use super::default::default_atolerance;
use super::default::default_elimination_threshold;
use super::default::default_local_algo;
use super::default::default_loss_type;
use super::default::default_max_db;
use super::default::default_max_freq;
use super::default::default_max_iter;
use super::default::default_max_q;
use super::default::default_min_db;
use super::default::default_min_filter_improvement;
use super::default::default_min_freq;
use super::default::default_min_q;
use super::default::default_num_filters;
use super::default::default_peq_model;
use super::default::default_population;
use super::default::default_psychoacoustic;
use super::default::default_refine;
use super::default::default_smooth_n;
use super::default::default_strategy;
use super::default::default_temperature_margin_c;
use super::default::default_tolerance;
use super::early_late_correction_config::EarlyLateCorrectionConfig;
use super::excursion_protection_config::ExcursionProtectionConfig;
use super::filter_audibility_config::FilterAudibilityConfig;
use super::group_delay_optimization_config::GroupDelayOptimizationConfig;
use super::high_frequency_correction_config::HighFrequencyCorrectionConfig;
use super::mimo_active_damping_config::MimoActiveDampingConfig;
use super::mixed_mode_config::MixedModeConfig;
use super::multi_measurement_config::MultiMeasurementConfig;
use super::multi_seat_config::MultiSeatConfig;
use super::perceptual_policy_config::PerceptualPolicyConfig;
use super::phase_alignment_config::PhaseAlignmentConfig;
use super::policy::policy_asymmetric_loss;
use super::policy::policy_audibility_deadband;
use super::policy::policy_decomposed_correction;
use super::policy::policy_early_late_correction;
use super::policy::policy_high_frequency_guard;
use super::policy::policy_multi_measurement;
use super::policy::policy_psychoacoustic_smoothing;
use super::policy::policy_smoothness_penalty;
use super::policy::policy_target_response;
use super::report_outcome::PruningBudget;
use super::schroeder_split_config::SchroederSplitConfig;
use super::sub_optimizer_config::SubOptimizerConfig;
use super::target_response_config::TargetResponseConfig;
use super::tilt_stage_config::TiltStageConfig;
use super::types::FirConfig;
use super::types::MixedPhaseSerdeConfig;
use super::types::PerceptualPolicyPreset;
use super::types::ProcessingMode;
use super::types::SmoothnessPenaltyConfigSerde;
use super::types::{HeightChannelAlignmentConfig, InterChannelTimbreMatchingConfig};
use super::validation_bundle_config::ValidationBundleConfig;
use crate::{AsymmetricLossConfig, EpaConfig, PsychoacousticSmoothingConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, de};

fn reject_removed_vog_alias<'de, D>(_: D) -> Result<Option<()>, D::Error>
where
    D: Deserializer<'de>,
{
    Err(de::Error::custom(
        "optimizer.vog was removed; use optimizer.inter_channel_timbre_matching",
    ))
}

fn default_max_crossover_cancellation_db() -> f64 {
    crate::DEFAULT_MAX_CROSSOVER_CANCELLATION_DB
}

/// Optimizer configuration
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct OptimizerConfig {
    /// Maximum coherent crossover cancellation without baseline improvement, in dB.
    #[serde(default = "default_max_crossover_cancellation_db")]
    pub max_crossover_cancellation_db: f64,
    /// Immutable run evidence, captured before automatic routing and EQ.
    #[serde(skip)]
    pub crossover_cancellation_baseline: Option<crate::CrossoverCancellationContext>,
    /// Final graph electrical limits and cumulative correction selection.
    #[serde(default)]
    pub finalization: super::FinalizationConfig,
    /// Explicit authorized broadband output change by logical input, in dB.
    /// Used only for useful-output assessment; does not install a gain plugin.
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub permitted_output_gain_db: std::collections::HashMap<String, f64>,
    /// Explicit calibrated upper-band acoustic bounds for final-seat replay,
    /// keyed by physical output. Never inferred from candidate response tails.
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub upper_band_acoustic_bounds:
        std::collections::HashMap<String, Vec<super::UpperBandAcousticBound>>,
    /// Optional explicit frequency support for active correction. The
    /// observation/evaluation band remains `min_freq..=max_freq`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction_band: Option<super::CorrectionBandPolicy>,
    /// Processing mode — selects the filter class used for correction.
    #[serde(default, alias = "mode")]
    pub processing_mode: ProcessingMode,
    /// FIR configuration (used when `processing_mode` requires FIR filters)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fir: Option<FirConfig>,
    /// Mixed mode configuration (frequency-based crossover)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed_config: Option<MixedModeConfig>,
    /// Mixed-phase correction configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixed_phase: Option<MixedPhaseSerdeConfig>,
    /// Standalone phase correction (rePhase-style)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_correction: Option<MixedPhaseSerdeConfig>,
    /// Loss function type. Supported values:
    /// - `"flat"` — minimize deviation from target (default)
    /// - `"headphone_flat"` — minimize headphone response deviation from target
    /// - `"score"` — maximize Harman/Olive preference score
    /// - `"epa"` — EPA (Evaluation/Potency/Activity) psychoacoustic
    ///   loss combining spectral flatness with sharpness, roughness,
    ///   and loudness-balance penalties derived from Zwicker metrics.
    ///   When selected, the EPA penalty weights can be customized via
    ///   the [`epa_config`](Self::epa_config) field; otherwise the
    ///   defaults from [`EpaConfig::default`](crate::loss::epa::score::EpaConfig::default)
    ///   are used.
    #[serde(default = "default_loss_type")]
    pub loss_type: String,
    /// EPA diagnostic settings and spectral-flatness blend; optimizer use is
    /// limited to the active flatness term when `loss_type == "epa"`.
    /// When `None`, the optimizer falls back to
    /// [`EpaConfig::default`](crate::loss::epa::score::EpaConfig::default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epa_config: Option<EpaConfig>,
    /// Optimization algorithm
    #[serde(default = "default_algorithm")]
    pub algorithm: String,
    /// DE mutation strategy (e.g. "currenttobest1bin", "lshade", "best1bin")
    #[serde(default = "default_strategy")]
    pub strategy: String,
    /// Maximum number of PEQ filters per channel
    #[serde(default = "default_num_filters")]
    pub num_filters: usize,
    /// Minimum loss improvement to justify adding another filter, in
    /// units of the resolved `loss_type` scalar loss (flat/score/epa
    /// scales differ) — not dB, and distinct from the per-bin dB
    /// deadband in `audibility_deadband` and from any plateau-over-work
    /// stopping threshold. `0.0` disables the growth stop.
    #[serde(default = "default_min_filter_improvement")]
    pub min_filter_improvement: f64,
    /// Backward elimination threshold, in the same resolved scalar-loss
    /// units as [`Self::min_filter_improvement`]. `0.0` disables
    /// elimination.
    #[serde(default = "default_elimination_threshold")]
    pub elimination_threshold: f64,
    /// Minimum Q factor
    #[serde(default = "default_min_q")]
    pub min_q: f64,
    /// Maximum Q factor
    #[serde(default = "default_max_q")]
    pub max_q: f64,
    /// Minimum gain in dB
    #[serde(default = "default_min_db")]
    pub min_db: f64,
    /// Maximum gain in dB
    #[serde(default = "default_max_db")]
    pub max_db: f64,
    /// Minimum frequency in Hz
    #[serde(default = "default_min_freq")]
    pub min_freq: f64,
    /// Maximum frequency in Hz
    #[serde(default = "default_max_freq")]
    pub max_freq: f64,
    /// Maximum number of iterations
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    /// Optional wall-clock budget for one channel's optimization, in
    /// seconds. When set, the search stops at the next progress
    /// callback after the budget elapses and keeps the best-so-far
    /// result. `None` (default) means only iteration budgets apply.
    /// This is what bounds optimization time on low-power machines
    /// where a fixed iteration count takes unbounded wall time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_budget_seconds: Option<f64>,
    /// Optional hard objective-call cap for each joint sub-array search.
    /// Independent of the backend's generation/iteration limit in `max_iter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_sub_evaluation_limit: Option<std::num::NonZeroUsize>,
    /// Hard search-score cap per bass-management search stage, divided among
    /// that stage's groups/sources. Omitted uses `max_iter` objective calls.
    /// Baseline and selected-candidate validation scores are counted separately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bass_management_evaluation_limit: Option<std::num::NonZeroUsize>,
    /// Optional explicit versioned search budget. When set, it takes
    /// precedence over the legacy `max_iter`/tolerance/seed fields for
    /// budget reporting and enforcement (conflicts are rejected); when
    /// absent, the legacy fields resolve to the same effective budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_budget: Option<autoeq_core::optim_types::SearchBudgetPolicy>,
    /// Population size for population-based optimizers
    #[serde(default = "default_population")]
    pub population: usize,
    /// PEQ model (e.g. "pk", "ls-pk-hs", "free")
    #[serde(default = "default_peq_model")]
    pub peq_model: String,
    /// Random seed for reproducible results (None for random)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Number of threads for parallel objective evaluation. `None` uses all
    /// available cores. Note that a fixed seed only gives bit-reproducible
    /// results when this is pinned (1 = fully deterministic): parallel
    /// evaluation order otherwise depends on machine load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_threads: Option<usize>,
    /// Whether to run local refinement after global optimization
    #[serde(default = "default_refine")]
    pub refine: bool,
    /// Local optimizer algorithm for refinement stage
    #[serde(default = "default_local_algo")]
    pub local_algo: String,
    /// Bayesian optimization Sobol hot-start samples. `None` uses an automatic default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo_initial_samples: Option<usize>,
    /// Bayesian optimization batch size. `None` uses the backend default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo_batch_size: Option<usize>,
    /// Posterior standard-deviation threshold for BO local-refiner handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo_posterior_std_threshold: Option<f64>,
    /// Bayesian optimization acquisition: `"ei"`, `"qei"`, or `"thompson"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo_acquisition: Option<String>,
    /// Use Monte-Carlo qEHVI Bayesian optimization for multi-objective data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo_ehvi: Option<bool>,
    /// Enable psychoacoustic preprocessing
    #[serde(default = "default_psychoacoustic")]
    pub psychoacoustic: bool,
    /// Psychoacoustic variable-smoothing settings. `None` preserves the built-in default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psychoacoustic_smoothing: Option<PsychoacousticSmoothingConfig>,
    /// Loss function smoothing resolution as 1/N octave
    #[serde(default = "default_smooth_n")]
    pub smooth_n: usize,
    /// Enable asymmetric loss (peaks penalized 2x more than dips)
    #[serde(default = "default_asymmetric_loss")]
    pub asymmetric_loss: bool,
    /// Asymmetric loss weights. `None` preserves the built-in default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asymmetric_loss_config: Option<AsymmetricLossConfig>,
    /// Product-level perceptual policy preset. When omitted, legacy optimizer
    /// defaults are preserved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perceptual_policy: Option<PerceptualPolicyConfig>,
    /// Heuristic deadband for spectral residual objectives. Thresholds are
    /// optimizer tuning values rather than literal psychoacoustic JNDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audibility_deadband: Option<AudibilityDeadbandConfig>,
    /// Per-filter audibility veto (Phase A). `None` (default) disables the
    /// veto entirely: no evaluation, no preset-output change. `Some` with
    /// `report_only: true` (default) records reason-coded verdicts without
    /// removing filters; enforcement is opt-in via `report_only: false` plus
    /// `allow_enforcement_with_experimental_proxy` (the proxy is unvalidated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_audibility: Option<FilterAudibilityConfig>,
    /// Experimental cumulative pruning budget over declared conditions.
    ///
    /// With veto enabled, the optional cap bounds drift from frozen F0 and
    /// unresolved condition declarations retain filters. `None` preserves the
    /// veto's default one-quantum cap on the flat-background comparison.
    /// Enforcement still requires the separate experimental-proxy opt-in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruning_budget: Option<PruningBudget>,
    /// Safeguards for high-frequency correction above the conservative range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_frequency_correction: Option<HighFrequencyCorrectionConfig>,
    /// Trailing LS plus HS tilt pair appended after the main filters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tilt_stage: Option<TiltStageConfig>,
    /// Direct/early/late correction-energy report settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_late_correction: Option<EarlyLateCorrectionConfig>,
    /// Validation/listening-test descriptor generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_bundle: Option<ValidationBundleConfig>,
    /// Optimization convergence tolerance (relative)
    #[serde(default = "default_tolerance")]
    pub tolerance: f64,
    /// Optimization convergence tolerance (absolute)
    #[serde(default = "default_atolerance")]
    pub atolerance: f64,
    /// Allow inter-speaker delay optimization
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_delay: Option<bool>,
    /// Unified target response configuration (shape + preference shelves + broadband pre-correction)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_response: Option<TargetResponseConfig>,
    /// Excursion protection configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excursion_protection: Option<ExcursionProtectionConfig>,
    /// Schroeder frequency split configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schroeder_split: Option<SchroederSplitConfig>,
    /// Automatic selection of filter count and optimizer bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_optimizer: Option<AutoOptimizerConfig>,
    /// Smoothness regularizer on the correction curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smoothness_penalty: Option<SmoothnessPenaltyConfigSerde>,
    /// Phase alignment configuration for subwoofer integration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_alignment: Option<PhaseAlignmentConfig>,
    /// Group-delay optimization configuration. Disabled by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_delay: Option<GroupDelayOptimizationConfig>,
    /// Multi-seat optimization configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_seat: Option<MultiSeatConfig>,
    /// Inter-channel timbre matching configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_channel_timbre_matching: Option<InterChannelTimbreMatchingConfig>,
    /// Role-aware overhead/height-channel alignment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height_channel_alignment: Option<HeightChannelAlignmentConfig>,
    /// Deserialization tombstone for the removed `optimizer.vog` alias.
    #[doc(hidden)]
    #[serde(
        default,
        rename = "vog",
        skip_serializing,
        deserialize_with = "reject_removed_vog_alias"
    )]
    #[schemars(skip)]
    pub removed_vog_alias: Option<()>,
    /// Multi-measurement optimization configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_measurement: Option<MultiMeasurementConfig>,
    /// Decomposed correction configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decomposed_correction: Option<DecomposedCorrectionSerdeConfig>,
    /// CEA2034 speaker pre-correction configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cea2034_correction: Option<Cea2034CorrectionConfig>,
    /// Subwoofer-specific optimizer overrides
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub_config: Option<SubOptimizerConfig>,
    /// Inter-channel consistency correction configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_matching: Option<ChannelMatchingConfig>,
    /// Runtime-only: path to a measured room impulse response WAV file
    #[serde(skip)]
    pub ssir_wav_path: Option<std::path::PathBuf>,
    /// Frequency-dependent maximum boost envelope.
    /// Each entry is (frequency_hz, max_boost_db).
    /// Between points, linear interpolation in log-frequency.
    /// Default: None (use the existing flat `max_db` limit).
    /// When set, overrides `max_db` on a per-frequency basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_boost_envelope: Option<Vec<(f64, f64)>>,

    /// Optional frequency-dependent minimum-cut safety envelope.
    /// Each entry is (frequency_hz, max_cut_db), where max_cut_db is negative.
    /// Default: None (use the existing flat `min_db` limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_cut_envelope: Option<Vec<(f64, f64)>>,

    /// Expected room temperature swing `±ΔT` in °C used to bound static modal
    /// notch Q below Schroeder (`Q_robust(ΔT) = c / (2 Δc)`). Defaults to
    /// `Some(3.0)` (`Q_robust ≈ 9.4`); set to `None` or `Some(0.0)` to disable.
    #[serde(default = "default_temperature_margin_c")]
    pub temperature_margin_c: Option<f64>,

    /// Evaluate low-frequency (`< 250 Hz`) modal loss expectation over 3-point
    /// Gauss-Legendre sound-speed frequency-warped perturbations `f * (1 + δ_j)`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub temperature_quadrature: bool,

    /// Coherent 20–150 Hz MIMO active room damping configuration (§5.1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mimo_active_damping: Option<MimoActiveDampingConfig>,

    /// Optional external hardware EQ target (e.g. RME ADI-2 DAC) that constrains
    /// filter topology, per-band limits, and discrete wire quantization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_target: Option<super::HardwareTargetConfig>,

    /// Runtime-only: system-wide slope (dB/octave) resolved once for
    /// `TargetShape::FromMeasurement`. When `Some`, every channel reuses
    /// this slope instead of re-running the regression on its own curve.
    /// Lifted to room level so that band-limited channels (LFE, sub) do
    /// not derive a junk slope from their own rolled-off skirts.
    #[serde(skip)]
    pub from_measurement_slope_override: Option<f64>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            max_crossover_cancellation_db: default_max_crossover_cancellation_db(),
            crossover_cancellation_baseline: None,
            finalization: super::FinalizationConfig::default(),
            upper_band_acoustic_bounds: std::collections::HashMap::new(),
            correction_band: None,
            permitted_output_gain_db: std::collections::HashMap::new(),
            loss_type: default_loss_type(),
            algorithm: default_algorithm(),
            strategy: default_strategy(),
            num_filters: default_num_filters(),
            min_filter_improvement: default_min_filter_improvement(),
            elimination_threshold: default_elimination_threshold(),
            min_q: default_min_q(),
            max_q: default_max_q(),
            min_db: default_min_db(),
            max_db: default_max_db(),
            min_freq: default_min_freq(),
            max_freq: default_max_freq(),
            max_iter: default_max_iter(),
            time_budget_seconds: None,
            joint_sub_evaluation_limit: None,
            bass_management_evaluation_limit: None,
            search_budget: None,
            population: default_population(),
            peq_model: default_peq_model(),
            processing_mode: ProcessingMode::LowLatency,
            fir: None,
            mixed_config: None,
            mixed_phase: None,
            phase_correction: None,
            seed: None,
            parallel_threads: None,
            refine: default_refine(),
            local_algo: default_local_algo(),
            bo_initial_samples: None,
            bo_batch_size: None,
            bo_posterior_std_threshold: None,
            bo_acquisition: None,
            bo_ehvi: None,
            psychoacoustic: default_psychoacoustic(),
            psychoacoustic_smoothing: None,
            smooth_n: default_smooth_n(),
            asymmetric_loss: default_asymmetric_loss(),
            asymmetric_loss_config: None,
            perceptual_policy: None,
            audibility_deadband: None,
            filter_audibility: None,
            pruning_budget: None,
            high_frequency_correction: None,
            tilt_stage: None,
            early_late_correction: None,
            validation_bundle: None,
            tolerance: default_tolerance(),
            atolerance: default_atolerance(),
            allow_delay: None,
            target_response: None,
            excursion_protection: None,
            schroeder_split: None,
            auto_optimizer: None,
            smoothness_penalty: None,
            phase_alignment: None,
            group_delay: None,
            multi_seat: None,
            inter_channel_timbre_matching: None,
            height_channel_alignment: None,
            removed_vog_alias: None,
            multi_measurement: None,
            decomposed_correction: None,
            cea2034_correction: None,
            sub_config: None,
            channel_matching: None,
            ssir_wav_path: None,
            max_boost_envelope: None,
            min_cut_envelope: None,
            temperature_margin_c: default_temperature_margin_c(),
            temperature_quadrature: false,
            mimo_active_damping: None,
            hardware_target: None,
            epa_config: None,
            from_measurement_slope_override: None,
        }
    }
}

impl OptimizerConfig {
    /// Resolve the explicit per-channel search budget in effect.
    ///
    /// An explicit `search_budget` policy wins; otherwise the legacy
    /// fields resolve verbatim (`max_iter`, tolerances, seed, and
    /// `time_budget_seconds` as the latency budget). Returns `None`
    /// only when the effective search allowance is zero.
    pub fn resolved_search_budget(&self) -> Option<autoeq_core::optim_types::ResolvedSearchBudget> {
        let policy = match &self.search_budget {
            Some(policy) => policy.clone(),
            None => {
                let mut policy = autoeq_core::optim_types::SearchBudgetPolicy::from_legacy(
                    autoeq_core::optim_types::SearchBudgetScope::Channel,
                    self.max_iter,
                    self.tolerance,
                    self.atolerance,
                    self.seed,
                )?;
                policy.latency_budget_ms = self
                    .time_budget_seconds
                    .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                    .map(|seconds| (seconds * 1000.0).round() as u64);
                policy
            }
        };
        Some(autoeq_core::optim_types::ResolvedSearchBudget {
            resolved_seed: policy.seed.or(self.seed),
            policy,
            stop_units: None,
        })
    }

    /// Return the configured active-correction band, or the legacy optimizer
    /// band when no explicit policy is selected.
    pub fn active_correction_band(&self) -> [f64; 2] {
        self.correction_band
            .map(|policy| {
                [
                    policy.min_hz.max(self.min_freq),
                    policy.max_hz.min(self.max_freq),
                ]
            })
            .unwrap_or([self.min_freq, self.max_freq])
    }

    /// Clamp the active-correction band to a curve's native support without
    /// changing the observation band used by reporting and acceptance.
    pub fn active_correction_band_for_data(&self, data_min_hz: f64, data_max_hz: f64) -> [f64; 2] {
        let [configured_min, configured_max] = self.active_correction_band();
        [
            configured_min.max(data_min_hz),
            configured_max.min(data_max_hz),
        ]
    }

    /// Resolve psychoacoustic smoothing settings, falling back to the historical
    /// 1/48 octave below 100 Hz through 1/6 octave above 1 kHz curve.
    pub fn psychoacoustic_smoothing_config(&self) -> PsychoacousticSmoothingConfig {
        self.psychoacoustic_smoothing.unwrap_or_default()
    }

    /// Resolve asymmetric loss weights, falling back to the historical peak/dip
    /// weighting.
    pub fn asymmetric_loss_config(&self) -> AsymmetricLossConfig {
        self.asymmetric_loss_config.unwrap_or_default()
    }

    /// Resolve the active audibility deadband, including the extra treble
    /// threshold requested by the high-frequency guard when correction extends
    /// above its start frequency.
    pub fn audibility_deadband_config(&self) -> Option<AudibilityDeadbandConfig> {
        let mut cfg = self.audibility_deadband?;
        if let Some(hf) = self.high_frequency_correction
            && hf.enabled
            && self.max_freq > hf.start_hz
        {
            cfg.treble_db = cfg.treble_db.max(cfg.mid_db + hf.extra_deadband_db);
        }
        cfg.enabled.then_some(cfg)
    }

    /// Resolve direct/early/late correction-report settings. Policies enable
    /// this by default; absent config keeps legacy output compact.
    pub fn early_late_correction_config(&self) -> Option<EarlyLateCorrectionConfig> {
        self.early_late_correction.filter(|cfg| cfg.enabled)
    }

    /// Resolve validation bundle generation settings.
    pub fn validation_bundle_config(&self) -> Option<ValidationBundleConfig> {
        self.validation_bundle.filter(|cfg| cfg.enabled)
    }

    /// Apply product-level perceptual policy defaults to this optimizer config.
    ///
    /// The overlay fills optional lower-level knobs and primitive values that
    /// are still at historical defaults. Explicit user overrides are preserved
    /// unless `perceptual_policy.override_existing` is true.
    pub fn apply_perceptual_policy_defaults(&mut self) {
        let Some(policy) = self.perceptual_policy else {
            return;
        };
        if !policy.apply_defaults {
            return;
        }

        let preset = policy.preset;
        let override_existing = policy.override_existing;
        let smoothing_was_missing = self.psychoacoustic_smoothing.is_none();

        if override_existing || self.loss_type == default_loss_type() {
            self.loss_type = match preset {
                PerceptualPolicyPreset::Reference => "flat",
                PerceptualPolicyPreset::Music
                | PerceptualPolicyPreset::Cinema
                | PerceptualPolicyPreset::Night
                | PerceptualPolicyPreset::Speech => "epa",
            }
            .to_string();
        }

        if override_existing || self.target_response.is_none() {
            self.target_response = Some(policy_target_response(preset));
        }
        if override_existing || self.multi_measurement.is_none() {
            self.multi_measurement = Some(policy_multi_measurement(preset));
        }
        if override_existing
            || self
                .decomposed_correction
                .as_ref()
                .map(decomposed_correction_is_default)
                .unwrap_or(true)
        {
            self.decomposed_correction = Some(policy_decomposed_correction(preset));
        }
        if override_existing || self.psychoacoustic_smoothing.is_none() {
            self.psychoacoustic_smoothing = Some(policy_psychoacoustic_smoothing(preset));
        }
        if override_existing || self.asymmetric_loss_config.is_none() {
            self.asymmetric_loss_config = Some(policy_asymmetric_loss(preset));
        }
        if override_existing || self.smoothness_penalty.is_none() {
            self.smoothness_penalty = Some(policy_smoothness_penalty(preset));
        }
        if override_existing || self.audibility_deadband.is_none() {
            self.audibility_deadband = Some(policy_audibility_deadband(preset));
        }
        if override_existing || self.high_frequency_correction.is_none() {
            self.high_frequency_correction = Some(policy_high_frequency_guard(preset));
        }
        if override_existing || self.early_late_correction.is_none() {
            self.early_late_correction = Some(policy_early_late_correction(preset));
        }
        if override_existing || self.validation_bundle.is_none() {
            self.validation_bundle = Some(ValidationBundleConfig::default());
        }

        if smoothing_was_missing {
            self.apply_high_frequency_smoothing_guard();
        }
        self.apply_high_frequency_correction_defaults(override_existing);
    }

    /// Apply high-frequency smoothing defaults without restricting bass Q.
    ///
    /// The optimizer adapter carries the guard's frequency-local Q cap into
    /// candidate constraints. Lowering the global cap here would also restrict
    /// bass filters and defeat that local contract. `override_existing` controls
    /// smoothing defaults, never replaces the separately configured global Q.
    pub fn apply_high_frequency_correction_defaults(&mut self, override_existing: bool) {
        let Some(hf) = self.high_frequency_correction else {
            return;
        };
        if !hf.enabled || self.max_freq <= hf.start_hz {
            return;
        }

        if override_existing || self.psychoacoustic_smoothing.is_none() {
            self.apply_high_frequency_smoothing_guard();
        }
    }

    pub(super) fn apply_high_frequency_smoothing_guard(&mut self) {
        let Some(hf) = self.high_frequency_correction else {
            return;
        };
        if !hf.enabled || self.max_freq <= hf.start_hz {
            return;
        }

        let mut smoothing = self.psychoacoustic_smoothing_config();
        smoothing.high_freq_n = smoothing.high_freq_n.min(hf.smoothing_n.max(1));
        smoothing.high_freq = smoothing.high_freq.min(hf.start_hz);
        if smoothing.high_freq <= smoothing.low_freq {
            smoothing.low_freq = smoothing.high_freq * 0.5;
        }
        self.psychoacoustic_smoothing = Some(smoothing);
    }

    /// Resolve the effective `allow_delay` value.
    ///
    /// Defaults to `true` whenever `processing_mode` introduces any non-zero
    /// base latency (everything except `LowLatency`). Callers can override
    /// explicitly via the `allow_delay` field.
    pub fn allow_delay(&self) -> bool {
        self.allow_delay.unwrap_or_else(|| {
            self.processing_mode != ProcessingMode::LowLatency
                || self
                    .phase_alignment
                    .as_ref()
                    .is_some_and(|config| config.enabled)
        })
    }

    /// Get the maximum allowed boost at a given frequency.
    /// If `max_boost_envelope` is set, interpolate it in log-frequency space.
    /// Otherwise fall back to `self.max_db`.
    pub fn max_boost_at_freq(&self, freq_hz: f64) -> f64 {
        let envelope = match &self.max_boost_envelope {
            Some(env) if !env.is_empty() => env,
            _ => return self.max_db,
        };

        if freq_hz <= envelope[0].0 {
            return envelope[0].1;
        }
        let last = envelope.len() - 1;
        if freq_hz >= envelope[last].0 {
            return envelope[last].1;
        }

        for i in 0..last {
            let (f0, db0) = envelope[i];
            let (f1, db1) = envelope[i + 1];
            if freq_hz >= f0 && freq_hz <= f1 {
                let t = (freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
                return db0 + t * (db1 - db0);
            }
        }

        self.max_db
    }

    /// Return structural errors for the frequency-dependent gain envelopes.
    ///
    /// Interpolation requires finite positive frequencies in strict ascending
    /// order; validating this in the model keeps every engine caller from
    /// reaching a zero/invalid log-frequency denominator.
    pub fn gain_envelope_errors(&self) -> Vec<String> {
        [
            ("max_boost_envelope", self.max_boost_envelope.as_deref()),
            ("min_cut_envelope", self.min_cut_envelope.as_deref()),
        ]
        .into_iter()
        .filter_map(|(name, envelope)| gain_envelope_error(name, envelope))
        .collect()
    }
}

fn gain_envelope_error(name: &str, envelope: Option<&[(f64, f64)]>) -> Option<String> {
    let envelope = envelope?;
    for &(frequency, gain) in envelope {
        if !frequency.is_finite() || frequency <= 0.0 {
            return Some(format!(
                "{name} frequencies must be finite and positive, got {frequency}"
            ));
        }
        if !gain.is_finite() {
            return Some(format!("{name} gains must be finite, got {gain}"));
        }
    }
    if envelope.windows(2).any(|points| points[0].0 >= points[1].0) {
        return Some(format!(
            "{name} frequencies must be strictly increasing without duplicates"
        ));
    }
    None
}

#[cfg(test)]
mod legacy_alias_tests {
    use super::OptimizerConfig;

    #[test]
    fn removed_vog_alias_is_rejected() {
        let error = serde_json::from_value::<OptimizerConfig>(serde_json::json!({
            "vog": {
                "enabled": true,
                "reference_channel": "left",
                "min_improvement_db": 0.05
            }
        }))
        .unwrap_err();

        assert!(error.to_string().contains("optimizer.vog was removed"));
    }

    #[test]
    fn unrelated_legacy_fields_remain_tolerated() {
        let config = serde_json::from_value::<OptimizerConfig>(serde_json::json!({
            "mode": "iir"
        }))
        .unwrap();

        assert_eq!(
            config.processing_mode,
            OptimizerConfig::default().processing_mode
        );
    }
}
