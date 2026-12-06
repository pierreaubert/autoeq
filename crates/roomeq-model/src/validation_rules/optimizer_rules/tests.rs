use super::*;

use crate::config::OptimizerConfig;
use crate::validation_rules::validation_result::{ValidationContext, ValidationResult};

fn run_rule(f: fn(&mut ValidationContext<'_>), config: &OptimizerConfig) -> ValidationResult {
    let mut result = ValidationResult::valid();
    let mut ctx = ValidationContext::new(config, &mut result);
    f(&mut ctx);
    result
}

fn default_config() -> OptimizerConfig {
    OptimizerConfig::default()
}

#[test]
fn rule_num_filters_default_is_silent() {
    let result = run_rule(rule_num_filters, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_tilt_stage_default_is_silent() {
    let result = run_rule(rule_tilt_stage, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_tilt_stage_enabled_with_auto_bands_is_silent() {
    let mut config = default_config();
    config.tilt_stage = Some(crate::TiltStageConfig::default());
    let result = run_rule(rule_tilt_stage, &config);
    assert!(result.errors.is_empty());
}

#[test]
fn rule_tilt_stage_disabled_ignores_bands() {
    let mut config = default_config();
    config.tilt_stage = Some(crate::TiltStageConfig {
        enabled: false,
        ls_band_hz: Some([500.0, 100.0]),
        hs_band_hz: Some([f64::NAN, 0.0]),
    });
    let result = run_rule(rule_tilt_stage, &config);
    assert!(result.errors.is_empty());
}

#[test]
fn rule_tilt_stage_rejects_non_pk_base() {
    let mut config = default_config();
    config.peq_model = "free".to_string();
    config.tilt_stage = Some(crate::TiltStageConfig::default());
    let result = run_rule(rule_tilt_stage, &config);
    assert!(
        result.errors.iter().any(|e| e.contains("peq_model 'pk'")),
        "errors: {:?}",
        result.errors
    );
}

#[test]
fn rule_tilt_stage_rejects_malformed_bands() {
    for band in [
        [500.0, 100.0],
        [0.0, 100.0],
        [-20.0, 100.0],
        [f64::NAN, 100.0],
        [100.0, f64::INFINITY],
    ] {
        let mut config = default_config();
        config.tilt_stage = Some(crate::TiltStageConfig {
            ls_band_hz: Some(band),
            ..Default::default()
        });
        let result = run_rule(rule_tilt_stage, &config);
        assert!(
            result.errors.iter().any(|e| e.contains("ls_band_hz")),
            "band {band:?} should error: {:?}",
            result.errors
        );
    }
}

#[test]
fn rule_tilt_stage_rejects_bands_outside_correction_band() {
    // Default correction band is [20, 1600].
    let mut config = default_config();
    config.tilt_stage = Some(crate::TiltStageConfig {
        hs_band_hz: Some([5000.0, 20000.0]),
        ..Default::default()
    });
    let result = run_rule(rule_tilt_stage, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("outside the correction band")),
        "errors: {:?}",
        result.errors
    );

    // Partial overlap is clamped, not rejected.
    config.tilt_stage = Some(crate::TiltStageConfig {
        hs_band_hz: Some([1000.0, 5000.0]),
        ..Default::default()
    });
    let result = run_rule(rule_tilt_stage, &config);
    assert!(result.errors.is_empty());
}

#[test]
fn rule_num_filters_zero_warns() {
    let mut config = default_config();
    config.num_filters = 0;
    let result = run_rule(rule_num_filters, &config);
    assert!(result.is_valid);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("num_filters is 0"))
    );
}

#[test]
fn rule_freq_range_default_is_valid() {
    let result = run_rule(rule_freq_range, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_freq_range_reversed_errors() {
    let mut config = default_config();
    config.min_freq = 200.0;
    config.max_freq = 100.0;
    let result = run_rule(rule_freq_range, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_freq_range_non_positive_min_errors() {
    let mut config = default_config();
    config.min_freq = 0.0;
    let result = run_rule(rule_freq_range, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_freq_range_above_nyquist_warns() {
    let mut config = default_config();
    config.max_freq = 30000.0;
    let result = run_rule(rule_freq_range, &config);
    assert!(result.is_valid);
    assert!(result.warnings.iter().any(|w| w.contains("Nyquist")));
}

#[test]
fn rule_q_range_default_is_valid() {
    let result = run_rule(rule_q_range, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_q_range_reversed_errors() {
    let mut config = default_config();
    config.min_q = 5.0;
    config.max_q = 2.0;
    let result = run_rule(rule_q_range, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_q_range_non_positive_errors() {
    let mut config = default_config();
    config.min_q = 0.0;
    let result = run_rule(rule_q_range, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_smooth_n_default_is_valid() {
    let result = run_rule(rule_smooth_n, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_smooth_n_out_of_range_errors() {
    let mut config = default_config();
    config.smooth_n = 0;
    let result = run_rule(rule_smooth_n, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_algorithm_known_is_silent() {
    let result = run_rule(rule_algorithm, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_algorithm_unknown_warns() {
    let mut config = default_config();
    config.algorithm = "unknown:algo".to_string();
    let result = run_rule(rule_algorithm, &config);
    assert!(result.is_valid);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("Unknown algorithm"))
    );
}

#[test]
fn rule_loss_type_known_is_valid() {
    let result = run_rule(rule_loss_type, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_loss_type_headphone_flat_is_valid() {
    let mut config = default_config();
    config.loss_type = "headphone_flat".to_string();
    let result = run_rule(rule_loss_type, &config);
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_loss_type_unknown_errors() {
    let mut config = default_config();
    config.loss_type = "invalid".to_string();
    let result = run_rule(rule_loss_type, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_peq_model_known_is_silent() {
    let result = run_rule(rule_peq_model, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_peq_model_unknown_warns() {
    let mut config = default_config();
    config.peq_model = "unknown-model".to_string();
    let result = run_rule(rule_peq_model, &config);
    assert!(result.is_valid);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("Unknown peq_model"))
    );
}

#[test]
fn rule_max_iter_default_is_silent() {
    let result = run_rule(rule_max_iter, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_max_iter_zero_warns() {
    let mut config = default_config();
    config.max_iter = 0;
    let result = run_rule(rule_max_iter, &config);
    assert!(result.is_valid);
    assert!(result.warnings.iter().any(|w| w.contains("max_iter is 0")));
}

#[test]
fn rule_gain_bounds_default_is_valid() {
    let result = run_rule(rule_gain_bounds, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_gain_bounds_reversed_errors() {
    let mut config = default_config();
    config.min_db = 10.0;
    config.max_db = 5.0;
    let result = run_rule(rule_gain_bounds, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_phase_linear_max_freq_default_is_silent() {
    let result = run_rule(rule_phase_linear_max_freq, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_phase_linear_max_freq_exceeds_recommended_warns() {
    let mut config = default_config();
    config.processing_mode = crate::roomeq::types::ProcessingMode::PhaseLinear;
    config.max_freq = 5000.0;
    let result = run_rule(rule_phase_linear_max_freq, &config);
    assert!(result.is_valid);
    assert!(result.warnings.iter().any(|w| w.contains("phase_linear")));
}

#[test]
fn rule_schroeder_split_no_slope_is_silent() {
    let result = run_rule(rule_schroeder_split, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_fir_config_default_is_valid() {
    let result = run_rule(rule_fir_config, &default_config());
    assert!(result.is_valid);
}

#[test]
fn rule_fir_config_zero_taps_errors() {
    let mut config = default_config();
    config.fir = Some(crate::roomeq::types::FirConfig {
        taps: 0,
        phase: "linear".to_string(),
        ..Default::default()
    });
    let result = run_rule(rule_fir_config, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_fir_config_invalid_phase_errors() {
    let mut config = default_config();
    config.fir = Some(crate::roomeq::types::FirConfig {
        taps: 256,
        phase: "invalid".to_string(),
        ..Default::default()
    });
    let result = run_rule(rule_fir_config, &config);
    assert!(!result.is_valid);
}

#[test]
fn rule_mixed_config_default_is_silent() {
    let result = run_rule(rule_mixed_config, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn rule_cea2034_correction_disabled_is_silent() {
    let result = run_rule(rule_cea2034_correction, &default_config());
    assert!(result.is_valid);
    assert!(result.warnings.is_empty());
}

#[test]
fn decomposed_correction_rejects_out_of_range_and_nonfinite_weights() {
    for (field, value) in [
        ("mode_correction_weight", -0.1),
        ("mode_correction_weight", 1.1),
        ("early_reflection_weight", f64::NAN),
        ("early_reflection_weight", f64::INFINITY),
        ("steady_state_weight", -1.0),
        ("steady_state_weight", 2.0),
    ] {
        let mut decomposed = crate::DecomposedCorrectionSerdeConfig::default();
        match field {
            "mode_correction_weight" => decomposed.mode_correction_weight = value,
            "early_reflection_weight" => decomposed.early_reflection_weight = value,
            "steady_state_weight" => decomposed.steady_state_weight = value,
            _ => unreachable!(),
        }
        let mut config = default_config();
        config.decomposed_correction = Some(decomposed);

        let result = run_rule(rule_decomposed_correction, &config);
        assert!(!result.is_valid, "{field}={value} should be rejected");
        assert!(result.errors.iter().any(|error| error.contains(field)));
    }
}

#[test]
fn schroeder_split_rejects_multi_measurement_and_undersized_shelving_layout() {
    let mut split = crate::SchroederSplitConfig {
        enabled: true,
        ..crate::SchroederSplitConfig::default()
    };
    split.high_freq_config.shelving_only = true;

    let mut config = default_config();
    config.num_filters = 2;
    config.schroeder_split = Some(split.clone());
    let undersized = run_rule(rule_schroeder_split, &config);
    assert!(!undersized.is_valid);
    assert!(
        undersized
            .errors
            .iter()
            .any(|error| error.contains("requires at least 3 filters"))
    );

    config.num_filters = 4;
    config.multi_measurement = Some(crate::MultiMeasurementConfig::default());
    let multi = run_rule(rule_schroeder_split, &config);
    assert!(!multi.is_valid);
    assert!(
        multi
            .errors
            .iter()
            .any(|error| error.contains("cannot be combined with multi_measurement"))
    );
}

#[test]
fn run_optimizer_validation_rules_default_is_valid() {
    let config = default_config();
    let mut result = ValidationResult::valid();
    let mut ctx = ValidationContext::new(&config, &mut result);
    run_optimizer_validation_rules(&mut ctx);
    assert!(result.is_valid);
}

#[test]
fn finite_policy_fields_reject_nan_and_negative_thresholds() {
    for (label, mutate) in [
        ("min_filter_improvement", 0usize),
        ("elimination_threshold", 1),
        ("tolerance", 2),
        ("max_crossover_cancellation_db", 3),
        ("time_budget_seconds", 4),
    ] {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut config = default_config();
            match mutate {
                0 => config.min_filter_improvement = bad,
                1 => config.elimination_threshold = bad,
                2 => config.tolerance = bad,
                3 => config.max_crossover_cancellation_db = bad,
                _ => config.time_budget_seconds = Some(bad),
            }
            let result = run_rule(rule_finite_policy_fields, &config);
            assert!(
                result.errors.iter().any(|e| e.contains(label)),
                "{label}={bad} must error naming the field, got {:?}",
                result.errors
            );
        }
    }
    let mut config = default_config();
    config.min_filter_improvement = -1e-9;
    let result = run_rule(rule_finite_policy_fields, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("min_filter_improvement")),
        "negative threshold must error, got {:?}",
        result.errors
    );
    // Zero disables and defaults stay valid under the full orchestrator.
    let mut config = default_config();
    config.min_filter_improvement = 0.0;
    config.elimination_threshold = 0.0;
    let mut result = ValidationResult::valid();
    let mut ctx = ValidationContext::new(&config, &mut result);
    run_optimizer_validation_rules(&mut ctx);
    assert!(result.is_valid, "{:?}", result.errors);
}

#[test]
fn populated_presets_pass_full_validation() {
    // Regression guard: finiteness/range rules must not reject any
    // shipped preset's populated defaults.
    for preset in [
        crate::config::PerceptualPolicyPreset::Reference,
        crate::config::PerceptualPolicyPreset::Music,
        crate::config::PerceptualPolicyPreset::Cinema,
        crate::config::PerceptualPolicyPreset::Night,
        crate::config::PerceptualPolicyPreset::Speech,
    ] {
        let mut config = default_config();
        config.perceptual_policy = Some(crate::config::PerceptualPolicyConfig {
            preset,
            ..Default::default()
        });
        config.apply_perceptual_policy_defaults();
        let mut result = ValidationResult::valid();
        let mut ctx = ValidationContext::new(&config, &mut result);
        run_optimizer_validation_rules(&mut ctx);
        assert!(result.is_valid, "preset {preset:?}: {:?}", result.errors);
    }
}

#[test]
fn finite_policy_fields_reject_nan_in_nested_blocks() {
    let mut config = default_config();
    config.audibility_deadband = Some(crate::config::AudibilityDeadbandConfig {
        bass_db: f64::NAN,
        ..Default::default()
    });
    let result = run_rule(rule_finite_policy_fields, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("audibility_deadband.bass_db")),
        "got {:?}",
        result.errors
    );

    let mut config = default_config();
    config.epa_config = Some(crate::EpaConfig {
        evaluation_weight: f64::NAN,
        ..Default::default()
    });
    let result = run_rule(rule_finite_policy_fields, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("epa_config.evaluation_weight")),
        "got {:?}",
        result.errors
    );

    let mut config = default_config();
    config
        .permitted_output_gain_db
        .insert("L".to_string(), f64::INFINITY);
    let result = run_rule(rule_finite_policy_fields, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("permitted_output_gain_db")),
        "got {:?}",
        result.errors
    );
}

#[test]
fn rule_psychoacoustic_smoothing_errors() {
    let mut config = default_config();
    config.psychoacoustic_smoothing = Some(crate::PsychoacousticSmoothingConfig {
        low_freq_n: 0,
        high_freq_n: 1,
        low_freq: 100.0,
        high_freq: 1000.0,
    });
    let result = run_rule(rule_psychoacoustic_smoothing, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("low_freq_n/high_freq_n must be at least 1"))
    );

    let mut config = default_config();
    config.psychoacoustic_smoothing = Some(crate::PsychoacousticSmoothingConfig {
        low_freq_n: 1,
        high_freq_n: 1,
        low_freq: 200.0,
        high_freq: 100.0,
    });
    let result = run_rule(rule_psychoacoustic_smoothing, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("0 < low_freq < high_freq"))
    );
}

#[test]
fn rule_asymmetric_loss_errors() {
    let mut config = default_config();
    config.asymmetric_loss_config = Some(crate::AsymmetricLossConfig {
        transition_freq: 0.0,
        peak_weight: -1.0,
        dip_weight: 1.0,
        bass_peak_weight: 1.0,
        bass_dip_weight: 1.0,
    });
    let result = run_rule(rule_asymmetric_loss, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("transition_freq") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("weights must be non-negative"))
    );
}

#[test]
fn rule_audibility_deadband_errors() {
    let mut config = default_config();
    config.audibility_deadband = Some(crate::roomeq::types::AudibilityDeadbandConfig {
        bass_db: -1.0,
        mid_db: 1.0,
        treble_db: 1.0,
        bass_mid_hz: 200.0,
        mid_treble_hz: 100.0,
        schroeder_hz: 0.0,
        ..Default::default()
    });
    let result = run_rule(rule_audibility_deadband, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("thresholds must be non-negative"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("0 < bass_mid_hz < mid_treble_hz"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("schroeder_hz") && e.contains("must be positive"))
    );
}

#[test]
fn rule_filter_audibility_errors_and_enforcement_warning() {
    let mut config = default_config();
    config.filter_audibility = Some(crate::FilterAudibilityConfig {
        jnd_db: 0.0,
        min_audible_erb_width: -0.5,
        hf_guard_max_q: 0.0,
        elimination_loudness_delta_sones: -0.1,
        ..Default::default()
    });
    let result = run_rule(rule_filter_audibility, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("jnd_db") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("min_audible_erb_width") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("hf_guard_max_q") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("elimination_loudness_delta_sones")
                && e.contains("must be non-negative"))
    );

    // Defaults are report-only: no enforcement warning.
    let mut config = default_config();
    config.filter_audibility = Some(crate::FilterAudibilityConfig::default());
    let result = run_rule(rule_filter_audibility, &config);
    assert!(result.errors.is_empty());
    assert!(result.warnings.is_empty());

    // Opt-in enforcement warns.
    let mut config = default_config();
    config.filter_audibility = Some(crate::FilterAudibilityConfig {
        report_only: false,
        ..Default::default()
    });
    let result = run_rule(rule_filter_audibility, &config);
    assert!(result.errors.is_empty());
    assert!(
        result.warnings.iter().any(|w| w.contains("stays advisory")),
        "unacknowledged enforcement must warn it stays advisory, got {:?}",
        result.warnings
    );
    // Acknowledged experimental enforcement warns about removal.
    let mut config = default_config();
    config.filter_audibility = Some(crate::FilterAudibilityConfig {
        report_only: false,
        allow_enforcement_with_experimental_proxy: true,
        ..Default::default()
    });
    let result = run_rule(rule_filter_audibility, &config);
    assert!(result.errors.is_empty());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("will be removed"))
    );
}

#[test]
fn rule_pruning_budget_rejects_nonsense_shapes_only() {
    // Absent budget: no errors, no warnings.
    let result = run_rule(rule_pruning_budget, &default_config());
    assert!(result.errors.is_empty());
    assert!(result.warnings.is_empty());

    // Negative and non-finite caps are structural nonsense.
    for cap in [-0.5, f64::NAN, f64::INFINITY] {
        let mut config = default_config();
        config.pruning_budget = Some(crate::PruningBudget {
            max_cumulative_delta: Some(cap),
            ..Default::default()
        });
        let result = run_rule(rule_pruning_budget, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_cumulative_delta")),
            "cap {cap} should error"
        );
    }

    // A well-formed budget validates clean — and warns nothing,
    // because a set budget still changes no optimizer output.
    let mut config = default_config();
    config.pruning_budget = Some(crate::PruningBudget {
        max_cumulative_delta: Some(0.5),
        conditions: vec![String::from("seat-1")],
        ..Default::default()
    });
    let result = run_rule(rule_pruning_budget, &config);
    assert!(result.errors.is_empty());
    assert!(result.warnings.is_empty());
}

#[test]
fn qa_roomeq_pruning_conditions_validation_rejects_an_omitted_seat() {
    let mut config = default_config();
    let evaluation: crate::PruningEvaluation = serde_json::from_value(serde_json::json!({
        "version": "spectral-v1",
        "measurement_ids": ["seat-a", "seat-b"],
        "programmes": [{"id": "music", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]}],
        "listening_levels_phon": [75]
    }))
    .unwrap();
    config.pruning_budget = Some(crate::PruningBudget {
        conditions: vec![String::from("seat-a/music/75phon")],
        evaluation: Some(evaluation),
        ..Default::default()
    });
    assert!(!run_rule(rule_pruning_budget, &config).errors.is_empty());
    config.pruning_budget.as_mut().unwrap().conditions.clear();
    assert!(run_rule(rule_pruning_budget, &config).errors.is_empty());
}

#[test]
fn rule_high_frequency_correction_errors() {
    let mut config = default_config();
    config.high_frequency_correction =
        Some(crate::roomeq::types::HighFrequencyCorrectionConfig {
            enabled: true,
            start_hz: 0.0,
            extra_deadband_db: -1.0,
            smoothing_n: 0,
            max_q: 0.0,
        });
    let result = run_rule(rule_high_frequency_correction, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("start_hz") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("extra_deadband_db") && e.contains("must be non-negative"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("smoothing_n must be at least 1"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("max_q") && e.contains("must be positive"))
    );
}

#[test]
fn rule_early_late_correction_errors() {
    let mut config = default_config();
    config.early_late_correction = Some(crate::roomeq::types::EarlyLateCorrectionConfig {
        direct_window_ms: 2.0,
        early_window_ms: 1.0,
        late_window_ms: 0.5,
        early_cue_risk_db: f64::NAN,
        ..Default::default()
    });
    let result = run_rule(rule_early_late_correction, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("0 < direct < early < late"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("early_cue_risk_db must be finite"))
    );
}

#[test]
fn rule_validation_bundle_errors() {
    let mut config = default_config();
    config.validation_bundle = Some(crate::roomeq::types::ValidationBundleConfig {
        target_lufs: f64::NAN,
        ..Default::default()
    });
    let result = run_rule(rule_validation_bundle, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("target_lufs must be finite"))
    );
}

#[test]
fn rule_excursion_protection_errors() {
    let mut config = default_config();
    config.excursion_protection = Some(crate::roomeq::types::ExcursionProtectionConfig {
        f3_reference_min_hz: 200.0,
        f3_reference_max_hz: 100.0,
        ..Default::default()
    });
    let result = run_rule(rule_excursion_protection, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("F3 reference band") && e.contains("0 < min < max"))
    );
}

#[test]
fn rule_auto_optimizer_errors_and_warnings() {
    let mut config = default_config();
    config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
        enabled: true,
        min_filters: 0,
        max_filters: 0,
        filter_count: false,
        q_bounds: false,
        gain_bounds: false,
    });
    let result = run_rule(rule_auto_optimizer, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("min_filters must be at least 1"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("max_filters must be at least 1"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("all automatic selection flags are disabled"))
    );

    // max_filters < 2 with schroeder_split enabled
    let mut config = default_config();
    config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
        enabled: true,
        min_filters: 1,
        max_filters: 1,
        filter_count: true,
        q_bounds: true,
        gain_bounds: true,
    });
    config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
        enabled: true,
        ..Default::default()
    });
    let result = run_rule(rule_auto_optimizer, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e
                .contains("max_filters must be at least 2 when schroeder_split is enabled"))
    );

    // min_filters > max_filters
    let mut config = default_config();
    config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
        enabled: true,
        min_filters: 5,
        max_filters: 2,
        filter_count: true,
        q_bounds: true,
        gain_bounds: true,
    });
    let result = run_rule(rule_auto_optimizer, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("min_filters (5) must be <= max_filters (2)"))
    );
}

#[test]
fn rule_multi_seat_errors() {
    let mut config = default_config();
    config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
        enabled: true,
        max_deviation_db: -1.0,
        primary_seat_weight: 0.0,
        seat_weights: Some(vec![0.5, f64::NAN]),
        ..Default::default()
    });
    let result = run_rule(rule_multi_seat, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("max_deviation_db") && e.contains("must be non-negative"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("primary_seat_weight") && e.contains("must be positive"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("seat_weights[1]") && e.contains("must be finite"))
    );

    // empty seat_weights
    let mut config = default_config();
    config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
        enabled: true,
        seat_weights: Some(vec![]),
        ..Default::default()
    });
    let result = run_rule(rule_multi_seat, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("seat_weights must not be empty"))
    );
}

#[test]
fn rule_cea2034_correction_enabled_errors() {
    let mut config = default_config();
    config.cea2034_correction = Some(crate::roomeq::types::Cea2034CorrectionConfig {
        enabled: true,
        num_filters: 0,
        max_q: 0.0,
        min_db: 1.0,
        max_db: -1.0,
        correction_mode: crate::roomeq::types::Cea2034CorrectionMode::Score,
        nearfield_threshold_m: 0.0,
        ..Default::default()
    });
    let result = run_rule(rule_cea2034_correction, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("num_filters") && e.contains("range [1..20]"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("max_q") && e.contains("must be positive"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("min_db") && w.contains("non-negative"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("max_db") && e.contains("must be >= min_db"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("score is not supported"))
    );
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("nearfield_threshold_m") && e.contains("must be positive"))
    );
}

#[test]
fn rule_fir_config_warnings_and_errors() {
    let mut config = default_config();
    config.processing_mode = crate::roomeq::types::ProcessingMode::PhaseLinear;
    config.fir = None;
    let result = run_rule(rule_fir_config, &config);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("requires FIR configuration"))
    );

    let mut config = default_config();
    config.fir = Some(crate::roomeq::types::FirConfig {
        taps: 128,
        phase: "linear".to_string(),
        ..Default::default()
    });
    let result = run_rule(rule_fir_config, &config);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("FIR taps (128) is low"))
    );
}

#[test]
fn rule_schroeder_split_slope_warning() {
    let mut config = default_config();
    config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
        enabled: true,
        ..Default::default()
    });
    config.target_response = Some(crate::roomeq::types::TargetResponseConfig {
        // Custom is the only shape that reads `slope_db_per_octave`;
        // the Flat default ignores it.
        shape: crate::roomeq::types::TargetShape::Custom,
        slope_db_per_octave: 1.0,
        ..Default::default()
    });
    let result = run_rule(rule_schroeder_split, &config);
    assert!(result.warnings.iter().any(|w| {
        w.contains("schroeder_split is enabled together with a non-zero target slope")
    }));
}

#[test]
fn rule_schroeder_split_harman_shape_warns() {
    // Harman always carries a -0.8 dB/oct tilt even though the slope
    // field is not read for that shape.
    let mut config = default_config();
    config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
        enabled: true,
        ..Default::default()
    });
    config.target_response = Some(crate::roomeq::types::TargetResponseConfig {
        shape: crate::roomeq::types::TargetShape::Harman,
        ..Default::default()
    });
    let result = run_rule(rule_schroeder_split, &config);
    assert!(result.warnings.iter().any(|w| {
        w.contains("schroeder_split is enabled together with a non-zero target slope")
    }));
}

#[test]
fn rule_schroeder_split_flat_default_is_silent() {
    // The Flat shape ignores `slope_db_per_octave`; its inert -0.8
    // default must not trigger the warning.
    let mut config = default_config();
    config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
        enabled: true,
        ..Default::default()
    });
    config.target_response = Some(crate::roomeq::types::TargetResponseConfig::default());
    let result = run_rule(rule_schroeder_split, &config);
    assert!(result.warnings.iter().all(|w| {
        !w.contains("schroeder_split is enabled together with a non-zero target slope")
    }));
}

#[test]
fn rule_mixed_config_fir_band_high_crossover_bounds() {
    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 5.0,
        crossover_type: "LR24".to_string(),
        fir_band: "high".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(result.errors.iter().any(|e| {
        e.contains("fir_band='high', crossover_freq (5) must be greater than min_freq")
    }));

    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 25000.0,
        crossover_type: "LR24".to_string(),
        fir_band: "high".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(result.errors.iter().any(|e| {
        e.contains("fir_band='high', crossover_freq (25000) must be less than max_freq")
    }));
}

#[test]
fn rule_asymmetric_loss_config_negative_weights_errors() {
    let mut config = default_config();
    config.asymmetric_loss_config = Some(crate::AsymmetricLossConfig {
        peak_weight: -1.0,
        ..Default::default()
    });
    let result = run_rule(rule_asymmetric_loss, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("asymmetric_loss_config weights must be non-negative"))
    );
}

#[test]
fn rule_early_late_correction_window_order_errors() {
    let mut config = default_config();
    config.early_late_correction = Some(crate::config::EarlyLateCorrectionConfig {
        enabled: true,
        direct_window_ms: 10.0,
        early_window_ms: 5.0,
        ..Default::default()
    });
    let result = run_rule(rule_early_late_correction, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("windows must satisfy 0 < direct < early < late"))
    );
}

#[test]
fn rule_auto_optimizer_min_filters_zero_errors() {
    let mut config = default_config();
    config.auto_optimizer = Some(crate::config::AutoOptimizerConfig {
        enabled: true,
        min_filters: 0,
        ..Default::default()
    });
    let result = run_rule(rule_auto_optimizer, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("auto_optimizer.min_filters must be at least 1"))
    );
}

#[test]
fn rule_multi_seat_max_deviation_negative_errors() {
    let mut config = default_config();
    config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
        enabled: true,
        max_deviation_db: -1.0,
        ..Default::default()
    });
    let result = run_rule(rule_multi_seat, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("multi_seat.max_deviation_db (-1) must be non-negative"))
    );
}

#[test]
fn rule_mixed_config_validation() {
    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 0.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("crossover_freq (0) must be positive"))
    );

    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 100.0,
        crossover_type: "unknown".to_string(),
        fir_band: "low".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("Unknown mixed_config.crossover_type"))
    );

    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 100.0,
        crossover_type: "LR24".to_string(),
        fir_band: "unknown".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.contains("Unknown mixed_config.fir_band"))
    );

    // warnings for crossover outside frequency range
    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 10.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("crossover_freq (10) is below min_freq"))
    );

    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
        crossover_freq: 25000.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    });
    config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
    config.min_freq = 20.0;
    config.max_freq = 20000.0;
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("crossover_freq (25000) is above max_freq"))
    );

    // non-hybrid warning
    let mut config = default_config();
    config.mixed_config = Some(crate::roomeq::types::MixedModeConfig::default());
    let result = run_rule(rule_mixed_config, &config);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.contains("mixed_config specified but processing_mode is not Hybrid"))
    );
}

#[test]
fn rule_group_delay_rejects_every_invalid_numeric_contract() {
    let group_delay = crate::GroupDelayOptimizationConfig {
        ap_min_q: 4.0,
        ap_max_q: 2.0,
        max_delay_ms: 0.0,
        coherence_threshold: 1.1,
        min_improvement_db: -0.1,
        tol: 0.0,
        max_iter: 0,
        popsize: 0,
        ..Default::default()
    };
    let mut config = default_config();
    config.group_delay = Some(group_delay);

    let result = run_rule(rule_group_delay, &config);
    for field in [
        "ap_min_q",
        "max_delay_ms",
        "coherence_threshold",
        "min_improvement_db",
        "tol",
        "max_iter",
        "popsize",
    ] {
        assert!(
            result.errors.iter().any(|error| error.contains(field)),
            "missing validation error for {field}: {:?}",
            result.errors
        );
    }
}

#[test]
fn phase_excursion_smoothness_and_schroeder_contracts_are_validated() {
    let mut config = default_config();
    config.phase_alignment = Some(crate::PhaseAlignmentConfig {
        min_freq: 100.0,
        max_freq: 80.0,
        ..Default::default()
    });
    assert!(!run_rule(rule_phase_alignment, &config).is_valid);

    config.excursion_protection = Some(crate::ExcursionProtectionConfig {
        filter_order: 3,
        ..Default::default()
    });
    let excursion = run_rule(rule_excursion_protection, &config);
    assert!(
        excursion
            .errors
            .iter()
            .any(|error| error.contains("filter_order"))
    );

    config.smoothness_penalty = Some(crate::SmoothnessPenaltyConfigSerde {
        tv2_weight: -1.0,
        modal_weight_scale: -0.5,
        exponent: 0.0,
        schroeder_hz: Some(0.0),
    });
    let smoothness = run_rule(rule_smoothness_penalty, &config);
    assert_eq!(smoothness.errors.len(), 4);

    config.min_q = 2.0;
    config.schroeder_split = Some(crate::SchroederSplitConfig {
        enabled: true,
        ..Default::default()
    });
    let schroeder = run_rule(rule_schroeder_split, &config);
    assert!(
        schroeder
            .errors
            .iter()
            .any(|error| error.contains("high-frequency max_q"))
    );
}
