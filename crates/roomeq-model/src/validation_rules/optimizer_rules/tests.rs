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

