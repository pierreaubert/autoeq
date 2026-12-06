
use super::helpers::collect_sources;
use super::helpers::is_valid_speaker_name;
use super::helpers::source_is_cea2034_shaped;
use super::optimizer_rules::run_optimizer_validation_rules;
use super::validation_result::{ValidationContext, ValidationResult};
use crate::MeasurementSource;
use crate::config::{
    AreaPriorKind, AreaQuadratureKind, AreaScalarisationKind, BootstrapScalarisation,
    MultiMeasurementStrategy, MultiSeatStrategy, OptimizerConfig, RoomConfig, SpeakerConfig,
    TargetShape,
};
use std::collections::HashMap;
use std::path::Path;

#[path = "validate/measurement.rs"]
mod measurement;
#[path = "validate/helpers.rs"]
mod helpers;
#[path = "validate/room_validation_context.rs"]
mod room_validation_context;
#[cfg(test)]
#[path = "validate/tests.rs"]
mod tests;

pub use room_validation_context::*;

use measurement::acoustic_inputs_require_loading;
use measurement::measurement_paths;
use helpers::subwoofer_count;

/// Compatibility adapter for callers that only need configuration semantics.
/// Use [`validate_room_config_staged`] whenever production readiness matters.
pub fn validate_room_config(config: &RoomConfig) -> ValidationResult {
    let report = validate_room_config_staged(config, RoomValidationContext::structural());
    let errors = report.errors().cloned().collect::<Vec<_>>();
    let warnings = report.warnings().cloned().collect::<Vec<_>>();
    ValidationResult {
        is_valid: errors.is_empty(),
        errors,
        warnings,
        staged_report: Some(report),
    }
}

/// Canonical named-stage validation pipeline.
pub fn validate_room_config_staged(
    config: &RoomConfig,
    context: RoomValidationContext,
) -> crate::config::ConfigValidationReport {
    use crate::config::ValidationStage;

    let mut report = config.validation_report();
    let structural = validate_room_config_rules(config);
    let mut structural_errors = report.stage(ValidationStage::Structural).errors.clone();
    structural_errors.extend(structural.errors);
    structural_errors.sort();
    structural_errors.dedup();
    report.record(
        ValidationStage::Structural,
        structural_errors,
        structural.warnings,
    );

    if !context.production {
        return report;
    }

    report.record(
        ValidationStage::ResolvedResource,
        validate_resolved_resources(config),
        Vec::new(),
    );
    let acoustic_errors = validate_acoustic_inputs(config);
    if !acoustic_errors.is_empty() || !acoustic_inputs_require_loading(config) {
        report.record(ValidationStage::Acoustic, acoustic_errors, Vec::new());
    }
    if let Some(target) = context.export_target.as_deref() {
        report.record(
            ValidationStage::ExportTarget,
            validate_export_target(target),
            Vec::new(),
        );
    } else {
        report.mark_not_applicable(ValidationStage::ExportTarget);
    }
    report
}

fn validate_room_config_rules(config: &RoomConfig) -> ValidationResult {
    let mut result = ValidationResult::valid();

    // Validate optimizer config
    validate_optimizer_config(&config.optimizer, &mut result);

    // I1 — warn when both target_curve and a non-trivial target_response
    // are set. `target_response` is baked into the measurement during
    // optimization; when both are present, `target_curve` is silently
    // ignored to prevent double-application. Users often don't realise
    // that setting both means only one takes effect.
    if config.target_curve.is_some()
        && let Some(ref tr) = config.optimizer.target_response
    {
        let has_shape = tr.shape != TargetShape::Flat
            || tr.preference.bass_shelf_db.abs() > 1e-6
            || tr.preference.treble_shelf_db.abs() > 1e-6
            || tr.broadband_precorrection;
        if has_shape {
            result.add_warning(
                "Both target_curve and target_response are configured. \
                 target_response takes precedence — it is baked into the \
                 measurement before EQ optimization, and target_curve is \
                 ignored to avoid double-application. Set only one."
                    .to_string(),
            );
        }
    }

    // Validate speaker configurations
    validate_speakers(&config.speakers, &mut result);

    // Validate measured-IR declarations (file existence is verified at
    // ingestion, where the configuration directory is known).
    if let Err(reason) = crate::config::validate_measured_ir_map(&config.measured_impulse_responses)
    {
        result.add_error(reason);
    }

    // Validate crossover references
    validate_crossovers(&config.speakers, config.crossovers.as_ref(), &mut result);

    // Cross-validate option interactions that depend on the speaker map
    // (multi-measurement weights, CEA2034 source detection).
    validate_cross_option_interactions(config, &mut result);
    if let Some(ctc) = config.ctc.as_ref()
        && !matches!(ctc.robustness.as_str(), "average" | "minimax")
    {
        result.add_error(format!(
            "ctc.robustness must be one of 'average' or 'minimax', got '{}'",
            ctc.robustness
        ));
    }
    if let Some(target) = config.optimizer.target_response.as_ref()
        && target.shape == TargetShape::File
        && target.curve_path.is_none()
    {
        result.add_error(
            "optimizer.target_response.curve_path is required when shape is 'file'".to_string(),
        );
    }
    if let Some(system) = config.system.as_ref() {
        if let Some(naming) = system.supporting_source_outputs.as_ref()
            && naming.suffix.trim().is_empty()
        {
            result
                .add_error("system.supporting_source_outputs.suffix must not be empty".to_string());
        }
        let support_suffix = system
            .supporting_source_outputs
            .as_ref()
            .map(|naming| naming.suffix.as_str())
            .unwrap_or("_support");
        for (role, speaker_key) in &system.speakers {
            if matches!(
                config.speakers.get(speaker_key),
                Some(SpeakerConfig::SupportingSource(_))
            ) {
                let support_name = format!("{role}{support_suffix}");
                let collides_with_subwoofer = system
                    .subwoofers
                    .as_ref()
                    .is_some_and(|subwoofers| subwoofers.output(&support_name).is_some());
                if system.speakers.contains_key(&support_name) || collides_with_subwoofer {
                    result.add_error(format!(
                        "supporting-source output '{support_name}' collides with an existing logical channel"
                    ));
                }
            }
        }
        if let Some(subwoofers) = system.subwoofers.as_ref() {
            validate_subwoofer_crossovers(subwoofers, config, &mut result);
        }
    }

    result
}

fn validate_resolved_resources(config: &RoomConfig) -> Vec<String> {
    let mut errors = Vec::new();
    for (speaker_name, speaker) in &config.speakers {
        for source in collect_sources(speaker) {
            for path in measurement_paths(source) {
                if path.is_relative() {
                    errors.push(format!(
                        "speaker '{speaker_name}' measurement path was not resolved: {}",
                        path.display()
                    ));
                } else if !path.is_file() {
                    errors.push(format!(
                        "speaker '{speaker_name}' measurement resource does not exist: {}",
                        path.display()
                    ));
                }
            }
        }
    }
    if let Some(crate::config::TargetCurveConfig::Path(path)) = &config.target_curve {
        if path.is_relative() {
            errors.push(format!(
                "target curve path was not resolved: {}",
                path.display()
            ));
        } else if !path.is_file() {
            errors.push(format!(
                "target curve resource does not exist: {}",
                path.display()
            ));
        }
    }
    errors
}

fn validate_acoustic_inputs(config: &RoomConfig) -> Vec<String> {
    let mut errors = Vec::new();
    for (speaker_name, speaker) in &config.speakers {
        for (source_index, source) in collect_sources(speaker).into_iter().enumerate() {
            let curves: Vec<&crate::Curve> = match source {
                MeasurementSource::InMemory(curve) => vec![curve],
                MeasurementSource::InMemoryMultiple(curves) => curves.iter().collect(),
                MeasurementSource::Single(single) => match &single.measurement {
                    crate::MeasurementRef::Loaded {
                        loaded_response, ..
                    } => vec![loaded_response.as_ref()],
                    crate::MeasurementRef::Inline(inline) => {
                        validate_inline_measurement(
                            inline,
                            speaker_name,
                            source_index,
                            &mut errors,
                        );
                        Vec::new()
                    }
                    _ => Vec::new(),
                },
                MeasurementSource::Multiple(multiple) => {
                    let mut retained = Vec::new();
                    for measurement in &multiple.measurements {
                        if let crate::MeasurementRef::Loaded {
                            loaded_response, ..
                        } = measurement
                        {
                            retained.push(loaded_response.as_ref());
                        }
                        if let crate::MeasurementRef::Inline(inline) = measurement {
                            validate_inline_measurement(
                                inline,
                                speaker_name,
                                source_index,
                                &mut errors,
                            );
                        }
                    }
                    retained
                }
            };
            if matches!(source, MeasurementSource::InMemoryMultiple(curves) if curves.is_empty()) {
                errors.push(format!(
                    "speaker '{speaker_name}' source {source_index} produced no measurement curves"
                ));
            }
            for curve in curves {
                if curve.freq.is_empty() || curve.freq.len() != curve.spl.len() {
                    errors.push(format!(
                        "speaker '{speaker_name}' source {source_index} has invalid in-memory frequency/SPL data"
                    ));
                }
            }
        }
    }
    errors
}

fn validate_inline_measurement(
    inline: &crate::InlineMeasurement,
    speaker_name: &str,
    source_index: usize,
    errors: &mut Vec<String>,
) {
    let uses_csv_fallback = (inline.frequencies.is_empty() || inline.magnitude_db.is_empty())
        && inline
            .csv_path
            .as_deref()
            .is_some_and(|path| !path.trim().is_empty());
    if !uses_csv_fallback
        && (inline.frequencies.is_empty() || inline.frequencies.len() != inline.magnitude_db.len())
    {
        errors.push(format!(
            "speaker '{speaker_name}' source {source_index} has invalid inline frequency/SPL data"
        ));
    }
    if !uses_csv_fallback
        && inline
            .phase_deg
            .as_ref()
            .is_some_and(|phase| phase.len() != inline.frequencies.len())
    {
        errors.push(format!(
            "speaker '{speaker_name}' source {source_index} has inline phase data with the wrong length"
        ));
    }
}

fn validate_export_target(target: &Path) -> Vec<String> {
    let mut errors = Vec::new();
    if target.as_os_str().is_empty() {
        errors.push("export target must not be empty".to_string());
        return errors;
    }
    if target.is_dir() {
        errors.push(format!(
            "export target must be a file, not a directory: {}",
            target.display()
        ));
    }
    let parent = target
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        errors.push(format!(
            "export target parent directory does not exist: {}",
            parent.display()
        ));
    }
    errors
}

/// Validate optimizer configuration parameters
fn validate_optimizer_config(opt: &OptimizerConfig, result: &mut ValidationResult) {
    let mut ctx = ValidationContext::new(opt, result);
    run_optimizer_validation_rules(&mut ctx);
    validate_channel_alignment_config(opt, result);
}

fn validate_channel_alignment_config(opt: &OptimizerConfig, result: &mut ValidationResult) {
    if let Some(config) = &opt.inter_channel_timbre_matching {
        let path = "optimizer.inter_channel_timbre_matching";
        if config.enabled && config.reference_channel.trim().is_empty() {
            result.add_error(format!(
                "{path}.reference_channel must not be empty when enabled"
            ));
        }
        if config.enabled
            && !config.reference_channel.trim().is_empty()
            && !crate::home_cinema::role_for_channel(&config.reference_channel).is_bed_channel()
        {
            result.add_error(format!(
                "{path}.reference_channel must be a bed channel, got '{}'",
                config.reference_channel
            ));
        }
        if !config.min_improvement_db.is_finite() || config.min_improvement_db < 0.0 {
            result.add_error(format!(
                "{path}.min_improvement_db must be non-negative and finite"
            ));
        }
    }

    if let Some(config) = &opt.height_channel_alignment {
        if !config.min_timbre_improvement_db.is_finite() || config.min_timbre_improvement_db < 0.0 {
            result.add_error(
                "optimizer.height_channel_alignment.min_timbre_improvement_db must be non-negative and finite"
                    .to_string(),
            );
        }
        if !config.max_delay_ms.is_finite() || config.max_delay_ms <= 0.0 {
            result.add_error(
                "optimizer.height_channel_alignment.max_delay_ms must be finite and positive"
                    .to_string(),
            );
        }
        if config.enabled
            && !(config.match_timbre || config.match_level || config.match_arrival_time)
        {
            result.add_error(
                "optimizer.height_channel_alignment requires at least one actionable timbre, level, or arrival-time objective"
                    .to_string(),
            );
        }
        for (role, reference) in &config.reference_channels {
            if role.trim().is_empty() || reference.trim().is_empty() {
                result.add_error(
                    "optimizer.height_channel_alignment.reference_channels keys and values must not be empty"
                        .to_string(),
                );
                break;
            }
            if !crate::home_cinema::role_for_channel(reference).is_bed_channel() {
                result.add_error(format!(
                    "optimizer.height_channel_alignment.reference_channels['{role}'] must target a bed channel, got '{reference}'"
                ));
            }
        }
    }
}

/// Validate speaker configurations
fn validate_speakers(speakers: &HashMap<String, SpeakerConfig>, result: &mut ValidationResult) {
    if speakers.is_empty() {
        result.add_error("No speakers configured".to_string());
        return;
    }

    for (name, config) in speakers {
        // Validate speaker model name if provided
        if let Some(speaker_name) = config.speaker_name()
            && !is_valid_speaker_name(speaker_name)
        {
            result.add_error(format!(
                "Speaker '{}' has invalid speaker_name '{}'. Only alphanumeric, spaces, and hyphens allowed.",
                name, speaker_name
            ));
        }

        match config {
            SpeakerConfig::Topology(topology) => {
                if let Err(message) = topology.validate() {
                    result.add_error(format!("Speaker topology '{}': {message}", name));
                }
                let band_count = topology
                    .acoustic_bands()
                    .map(|bands| bands.len())
                    .unwrap_or_default();
                if topology.crossover.is_none() && band_count > 1 {
                    result.add_error(format!(
                        "Speaker topology '{}' has multiple acoustic bands but no crossover specified",
                        name
                    ));
                }
            }
            SpeakerConfig::Group(group) => {
                result.add_warning(format!(
                    "Speaker group '{}' uses deprecated measurements input; migrate to explicit drivers topology",
                    name
                ));
                if group.measurements.is_empty() {
                    result.add_error(format!("Speaker group '{}' has no measurements", name));
                }
                if group.measurements.len() == 1 {
                    result.add_warning(format!(
                        "Speaker group '{}' has only 1 measurement, consider using Single config",
                        name
                    ));
                }
                if group.crossover.is_none() && group.measurements.len() > 1 {
                    result.add_error(format!(
                        "Speaker group '{}' has multiple drivers but no crossover specified",
                        name
                    ));
                }
            }
            SpeakerConfig::MultiSub(ms) => {
                if ms.subwoofers.is_empty() {
                    result.add_error(format!("Multi-sub '{}' has no subwoofers", name));
                }
                if ms.subwoofers.len() == 1 {
                    result.add_error(format!(
                        "Multi-sub '{}' has only 1 subwoofer; MSO requires at least 2 subwoofers, use Single config for a single sub",
                        name
                    ));
                }
            }
            SpeakerConfig::Dba(dba) => {
                if dba.front.is_empty() {
                    result.add_error(format!("DBA '{}' has no front speakers", name));
                }
                if dba.rear.is_empty() {
                    result.add_error(format!("DBA '{}' has no rear speakers", name));
                }
            }
            SpeakerConfig::Cardioid(cardioid) => {
                if cardioid.separation_meters <= 0.0 {
                    result.add_error(format!(
                        "Cardioid '{}' has invalid separation {:.2}m (must be > 0)",
                        name, cardioid.separation_meters
                    ));
                }
            }
            SpeakerConfig::SupportingSource(s) => {
                // Supporting source requires both primary and support measurements.
                if s.primary.speaker_name().is_some()
                    && s.support.speaker_name().is_some()
                    && s.primary.speaker_name() == s.support.speaker_name()
                {
                    result.add_warning(format!(
                        "Supporting source '{}' uses the same speaker_name for primary and support",
                        name
                    ));
                }

                let cfg = &s.supporting_source;
                if cfg
                    .acoustic_arrival_offset_ms
                    .is_some_and(|offset| !offset.is_finite())
                {
                    result.add_error(format!(
                        "Supporting source '{name}' acoustic_arrival_offset_ms must be finite"
                    ));
                }
                if !cfg.max_coherent_cancellation_db.is_finite()
                    || cfg.max_coherent_cancellation_db < 0.0
                {
                    result.add_error(format!("Supporting source '{name}' max_coherent_cancellation_db must be non-negative and finite"));
                }
                if !cfg.allow_unverified_acoustics
                    && (cfg.acoustic_arrival_offset_ms.is_none() || !cfg.shared_phase_reference)
                {
                    result.add_error(format!("Supporting source '{name}' requires acoustic_arrival_offset_ms and shared_phase_reference, or explicit allow_unverified_acoustics"));
                }
                if let Some(offset) = cfg.acoustic_arrival_offset_ms
                    && cfg.delay_ms < offset
                {
                    result.add_error(format!("Supporting source '{name}' arrival request would require a noncausal advance"));
                }
                if !(1.0..=50.0).contains(&cfg.delay_ms) {
                    result.add_error(format!(
                        "Supporting source '{}' delay_ms must be in [1.0, 50.0], got {:.2}",
                        name, cfg.delay_ms
                    ));
                }
                if cfg.fir_taps == 0 || cfg.fir_taps > 65536 || cfg.fir_taps % 2 != 0 {
                    result.add_error(format!(
                        "Supporting source '{}' fir_taps must be even and in [2, 65536], got {}",
                        name, cfg.fir_taps
                    ));
                }
                if cfg.velvet_noise_taps >= cfg.fir_taps {
                    result.add_warning(format!(
                        "Supporting source '{}' velvet_noise_taps ({}) should be < fir_taps ({})",
                        name, cfg.velvet_noise_taps, cfg.fir_taps
                    ));
                }
                if cfg.freq_range_hz.0 >= cfg.freq_range_hz.1 {
                    result.add_error(format!(
                        "Supporting source '{}' freq_range_hz must satisfy low < high, got {:?}",
                        name, cfg.freq_range_hz
                    ));
                }
                for (i, band) in cfg.precedence_limits.iter().enumerate() {
                    if band.low_hz >= band.high_hz {
                        result.add_error(format!(
                            "Supporting source '{}' precedence_limits[{}]: low_hz must be < high_hz",
                            name, i
                        ));
                    }
                    if band.limit_db <= 0.0 {
                        result.add_warning(format!(
                            "Supporting source '{}' precedence_limits[{}]: limit_db <= 0 dB will prevent compensation",
                            name, i
                        ));
                    }
                }
            }
            SpeakerConfig::Single(_) => {
                // Single speaker - minimal validation, path existence checked at load time
            }
        }
    }
}

fn validate_crossovers(
    speakers: &HashMap<String, SpeakerConfig>,
    crossovers: Option<&HashMap<String, crate::config::CrossoverConfig>>,
    result: &mut ValidationResult,
) {
    for (name, config) in speakers {
        let (crossover_ref, num_drivers) = match config {
            SpeakerConfig::Group(group) => {
                let Some(crossover_ref) = group.crossover.as_ref() else {
                    continue;
                };
                (crossover_ref, group.measurements.len())
            }
            SpeakerConfig::Topology(topology) => {
                let Some(crossover_ref) = topology.crossover.as_ref() else {
                    continue;
                };
                let band_count = topology
                    .acoustic_bands()
                    .map(|bands| bands.len())
                    .unwrap_or_default();
                (crossover_ref, band_count)
            }
            _ => continue,
        };

        let Some(crossovers) = crossovers else {
            result.add_error(format!(
                "Speaker '{}' references crossover '{}' but no crossovers defined",
                name, crossover_ref
            ));
            continue;
        };

        if !crossovers.contains_key(crossover_ref) {
            result.add_error(format!(
                "Speaker '{}' references non-existent crossover '{}'",
                name, crossover_ref
            ));
            continue;
        }

        // Validate crossover config
        let crossover = &crossovers[crossover_ref];
        let expected_freqs = num_drivers.saturating_sub(1);

        // Check frequency specification
        let has_single = crossover.frequency.is_some();
        let has_multiple = crossover.frequencies.is_some();
        let has_range = crossover.frequency_range.is_some();
        if let Some((minimum, maximum)) = crossover.frequency_range
            && (!minimum.is_finite()
                || !maximum.is_finite()
                || minimum <= 0.0
                || minimum >= maximum)
        {
            result.add_error(format!(
                "Crossover '{}' frequency_range must be finite, positive, and increasing; got [{minimum}, {maximum}] Hz",
                crossover_ref
            ));
        }

        if has_single && num_drivers != 2 {
            result.add_warning(format!(
                "Crossover '{}' has single frequency but speaker '{}' has {} drivers",
                crossover_ref, name, num_drivers
            ));
        }

        if has_multiple
            && let Some(ref freqs) = crossover.frequencies
            && freqs.len() != expected_freqs
        {
            result.add_error(format!(
                "Crossover '{}' has {} frequencies but speaker '{}' needs {} for {} drivers",
                crossover_ref,
                freqs.len(),
                name,
                expected_freqs,
                num_drivers
            ));
        }

        if !has_single && !has_multiple && !has_range {
            // Will be auto-optimized
            result.add_warning(format!(
                "Crossover '{}' has no frequency specified, will be auto-optimized",
                crossover_ref
            ));
        }
    }
}

/// Validate `system.subwoofers.crossover` references.
///
/// Every referenced key must exist in the `crossovers` map, and a per-sub
/// list must hold either a single shared entry or exactly one entry per
/// subwoofer (positional, aligned with `speakers.<key>.subwoofers` order).
fn validate_subwoofer_crossovers(
    subwoofers: &crate::config::SubwooferSystemConfig,
    config: &RoomConfig,
    result: &mut ValidationResult,
) {
    let Some(crossover) = subwoofers.crossover.as_ref() else {
        return;
    };
    if matches!(crossover, crate::config::SubwooferCrossoverRef::Shared(_)) {
        result.add_error(
            "system.subwoofers.crossover must be an array in config version 3.0.x".to_string(),
        );
    }
    let keys = crossover.as_list();
    let Some(crossovers) = config.crossovers.as_ref() else {
        result.add_error(format!(
            "subwoofers reference crossover key(s) [{}] but no crossovers defined",
            keys.join(", ")
        ));
        return;
    };
    for key in &keys {
        if !crossovers.contains_key(*key) {
            result.add_error(format!(
                "subwoofers reference non-existent crossover '{key}'"
            ));
        }
    }
    let sub_count = subwoofer_count(subwoofers, &config.speakers);
    if keys.len() != sub_count {
        result.add_error(format!(
            "subwoofers crossover list has {} entries but {} physical sub output(s) configured; expected {}",
            keys.len(),
            sub_count,
            sub_count
        ));
    }
}

/// Validate interactions between optimizer options and the resolved speaker map.
///
/// Covers:
/// - B10: `multi_measurement.weights.len()` must match the number of
///   measurements on every `MeasurementSource::Multiple` in the speaker map.
/// - I4: `cea2034_correction.enabled` requires that at least one speaker
///   carries a CEA2034/spinorama-shaped source (speaker_name set, or a path
///   that contains "cea2034"/"spinorama"). Applying the 3-pass pipeline to
///   plain in-room responses silently produces garbage.
fn validate_cross_option_interactions(config: &RoomConfig, result: &mut ValidationResult) {
    validate_multi_measurement_weights(config, result);
    validate_bootstrap_uncertainty(config, result);
    validate_continuous_listening_area(config, result);
    validate_cea2034_source_plausibility(config, result);
    validate_bass_management(config, result);
    validate_role_targets(config, result);
}

/// Validate the bootstrap uncertainty block when
/// `multi_measurement.strategy == MinimaxUncertainty`.
fn validate_bootstrap_uncertainty(config: &RoomConfig, result: &mut ValidationResult) {
    let Some(mm) = config.optimizer.multi_measurement.as_ref() else {
        return;
    };
    if !matches!(
        mm.strategy,
        MultiMeasurementStrategy::MinimaxUncertainty | MultiMeasurementStrategy::SpatialRobustness
    ) {
        // The block may still be set; we don't reject that — it just won't be
        // consulted unless the strategy switches. Keep validation focused on
        // the active path.
        return;
    }
    // The block is optional (it has a Default); when absent, we use defaults.
    if let Some(b) = mm.bootstrap_uncertainty.as_ref() {
        if let Some(value) = b.effective_spatial_sample_size
            && (!value.is_finite() || value <= 0.0)
        {
            result.add_error(format!(
                "multi_measurement.bootstrap_uncertainty.effective_spatial_sample_size must be finite and positive, got {value}"
            ));
        }
        for (name, value) in [
            ("repeat_sweep_noise_std_db", b.repeat_sweep_noise_std_db),
            (
                "calibration_uncertainty_std_db",
                b.calibration_uncertainty_std_db,
            ),
        ] {
            if let Some(value) = value
                && (!value.is_finite() || value < 0.0)
            {
                result.add_error(format!(
                    "multi_measurement.bootstrap_uncertainty.{name} must be finite and nonnegative, got {value}"
                ));
            }
        }
        if b.num_resamples == 0 {
            result.add_error(
                "multi_measurement.bootstrap_uncertainty.num_resamples must be > 0".to_string(),
            );
        }
        if !(0.0..1.0).contains(&b.alpha) || b.alpha <= 0.0 {
            result.add_error(format!(
                "multi_measurement.bootstrap_uncertainty.alpha must be in (0, 1), got {}",
                b.alpha
            ));
        }
        if matches!(b.scalarisation, BootstrapScalarisation::Cvar)
            && (!(0.0..=1.0).contains(&b.cvar_alpha) || b.cvar_alpha <= 0.0)
        {
            result.add_error(format!(
                "multi_measurement.bootstrap_uncertainty.cvar_alpha must be in (0, 1] when \
                 scalarisation = cvar, got {}",
                b.cvar_alpha
            ));
        }
    }
}

/// Validate `multiseat.continuous_area` when the strategy is `ContinuousArea`.
fn validate_continuous_listening_area(config: &RoomConfig, result: &mut ValidationResult) {
    let Some(ms) = config.optimizer.multi_seat.as_ref() else {
        return;
    };
    if ms.strategy != MultiSeatStrategy::ContinuousArea {
        return;
    }
    let Some(area) = ms.continuous_area.as_ref() else {
        result.add_error(
            "multi_seat.strategy = continuous_area requires multi_seat.continuous_area to be set"
                .to_string(),
        );
        return;
    };
    if !(1..=3).contains(&area.dimensions) {
        result.add_error(format!(
            "multi_seat.continuous_area.dimensions must be 1, 2, or 3 (got {})",
            area.dimensions
        ));
    }
    if area.bounds.len() != area.dimensions {
        result.add_error(format!(
            "multi_seat.continuous_area.bounds length {} must equal dimensions {}",
            area.bounds.len(),
            area.dimensions
        ));
    }
    for (i, (lo, hi)) in area.bounds.iter().enumerate() {
        if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
            result.add_error(format!(
                "multi_seat.continuous_area.bounds[{}] = ({}, {}) is degenerate",
                i, lo, hi
            ));
        }
    }
    if area.seat_positions.is_empty() {
        result.add_error(
            "multi_seat.continuous_area.seat_positions must contain at least one position"
                .to_string(),
        );
    } else {
        for (i, row) in area.seat_positions.iter().enumerate() {
            if row.len() != area.dimensions {
                result.add_error(format!(
                    "multi_seat.continuous_area.seat_positions[{}] has length {} (expected {})",
                    i,
                    row.len(),
                    area.dimensions
                ));
            }
            if row.iter().any(|value| !value.is_finite()) {
                result.add_error(format!(
                    "multi_seat.continuous_area.seat_positions[{i}] must be finite"
                ));
            }
        }
    }
    if let Some(identity) = ms.seat_identity.as_ref() {
        for error in identity.validate(area.seat_positions.len()) {
            result.add_error(error);
        }
    }
    if !area.idw_power.is_finite() || area.idw_power <= 0.0 {
        result.add_error(format!(
            "multi_seat.continuous_area.idw_power must be > 0, got {}",
            area.idw_power
        ));
    }

    match &area.prior {
        AreaPriorKind::Uniform => {}
        AreaPriorKind::Gaussian {
            mean,
            cov_diag,
            truncation_sigmas,
        } => {
            if mean.len() != area.dimensions {
                result.add_error(format!(
                    "multi_seat.continuous_area.prior.gaussian.mean length {} must equal dimensions {}",
                    mean.len(),
                    area.dimensions
                ));
            }
            if cov_diag.len() != area.dimensions {
                result.add_error(format!(
                    "multi_seat.continuous_area.prior.gaussian.cov_diag length {} must equal dimensions {}",
                    cov_diag.len(),
                    area.dimensions
                ));
            }
            for (i, &v) in cov_diag.iter().enumerate() {
                if !v.is_finite() || v <= 0.0 {
                    result.add_error(format!(
                        "multi_seat.continuous_area.prior.gaussian.cov_diag[{}] must be > 0, got {}",
                        i, v
                    ));
                }
            }
            if !truncation_sigmas.is_finite() || *truncation_sigmas <= 0.0 {
                result.add_error(format!(
                    "multi_seat.continuous_area.prior.gaussian.truncation_sigmas must be > 0, got {}",
                    truncation_sigmas
                ));
            }
        }
    }

    match &area.quadrature {
        AreaQuadratureKind::Sobol { num_points, .. }
        | AreaQuadratureKind::LatinHypercube { num_points, .. } => {
            if *num_points == 0 {
                result.add_error(
                    "multi_seat.continuous_area.quadrature.num_points must be > 0".to_string(),
                );
            }
        }
        AreaQuadratureKind::GaussLegendre { points_per_axis } => {
            if *points_per_axis == 0 {
                result.add_error(
                    "multi_seat.continuous_area.quadrature.points_per_axis must be > 0".to_string(),
                );
            }
        }
    }

    let search = ms.effective_search();
    for error in search.validate() {
        result.add_error(error);
    }
    match &area.quadrature {
        AreaQuadratureKind::Sobol { num_points, .. }
        | AreaQuadratureKind::LatinHypercube { num_points, .. } => {
            if *num_points > search.max_quadrature_points {
                result.add_error(format!(
                    "multi_seat.continuous_area.quadrature.num_points {} exceeds \
                     multi_seat.search.max_quadrature_points {}",
                    num_points, search.max_quadrature_points
                ));
            }
        }
        AreaQuadratureKind::GaussLegendre { points_per_axis } => {
            if *points_per_axis > search.max_points_per_axis {
                result.add_error(format!(
                    "multi_seat.continuous_area.quadrature.points_per_axis {} exceeds \
                     multi_seat.search.max_points_per_axis {}",
                    points_per_axis, search.max_points_per_axis
                ));
            }
            let total = (*points_per_axis).checked_pow(area.dimensions as u32);
            match total {
                Some(total) if total > search.max_quadrature_points => {
                    result.add_error(format!(
                        "multi_seat.continuous_area.quadrature total points {} \
                         (points_per_axis {} ^ dimensions {}) exceeds \
                         multi_seat.search.max_quadrature_points {}",
                        total, points_per_axis, area.dimensions, search.max_quadrature_points
                    ));
                }
                None => {
                    result.add_error(format!(
                        "multi_seat.continuous_area.quadrature total points \
                         (points_per_axis {} ^ dimensions {}) overflows",
                        points_per_axis, area.dimensions
                    ));
                }
                _ => {}
            }
        }
    }

    if matches!(area.prior, AreaPriorKind::Gaussian { .. })
        && matches!(area.quadrature, AreaQuadratureKind::GaussLegendre { .. })
    {
        result.add_error(
            "multi_seat.continuous_area.quadrature.gauss_legendre is incompatible with a Gaussian prior; use Sobol or LatinHypercube"
                .to_string(),
        );
    }

    if let AreaPriorKind::Gaussian {
        mean,
        cov_diag,
        truncation_sigmas,
    } = &area.prior
        && mean.len() == area.dimensions
        && cov_diag.len() == area.dimensions
        && area.bounds.len() == area.dimensions
        && cov_diag
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
        && truncation_sigmas.is_finite()
        && *truncation_sigmas > 0.0
    {
        for (axis, ((lo, hi), (mean, variance))) in area
            .bounds
            .iter()
            .zip(mean.iter().zip(cov_diag.iter()))
            .enumerate()
        {
            let sigma = variance.sqrt();
            let expected = (
                *mean - *truncation_sigmas * sigma,
                *mean + *truncation_sigmas * sigma,
            );
            let tolerance = 1.0e-6 * expected.0.abs().max(expected.1.abs()).max(1.0);
            if (lo - expected.0).abs() > tolerance || (hi - expected.1).abs() > tolerance {
                result.add_error(format!(
                    "multi_seat.continuous_area.bounds[{}] must match Gaussian truncation box ({}, {}), got ({}, {})",
                    axis, expected.0, expected.1, lo, hi
                ));
            }
        }
    }

    match &area.scalarisation {
        AreaScalarisationKind::ExpectedValue => {}
        AreaScalarisationKind::WorstCase { inner_maxiter, .. } => {
            if *inner_maxiter == 0 {
                result.add_error(
                    "multi_seat.continuous_area.scalarisation.worst_case.inner_maxiter must be > 0"
                        .to_string(),
                );
            }
        }
        AreaScalarisationKind::Cvar { alpha } => {
            if !(0.0..=1.0).contains(alpha) || *alpha <= 0.0 {
                result.add_error(format!(
                    "multi_seat.continuous_area.scalarisation.cvar.alpha must be in (0, 1], got {}",
                    alpha
                ));
            }
        }
    }
}

fn validate_multi_measurement_weights(config: &RoomConfig, result: &mut ValidationResult) {
    let Some(mm) = config.optimizer.multi_measurement.as_ref() else {
        return;
    };
    if !mm.variance_lambda.is_finite() || mm.variance_lambda < 0.0 {
        result.add_error(format!(
            "multi_measurement.variance_lambda must be finite and nonnegative, got {}",
            mm.variance_lambda
        ));
    }
    let Some(weights) = mm.weights.as_ref() else {
        return;
    };

    for (index, weight) in weights.iter().enumerate() {
        if !weight.is_finite() || *weight < 0.0 {
            result.add_error(format!(
                "multi_measurement.weights[{index}] must be finite and nonnegative, got {weight}"
            ));
        }
    }
    let weight_sum: f64 = weights.iter().sum();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        result.add_error(format!(
            "multi_measurement.weights must have a finite, strictly positive total, got {weight_sum}"
        ));
    }

    for (channel, speaker) in &config.speakers {
        for source in collect_sources(speaker) {
            let count = match source {
                MeasurementSource::Multiple(m) => m.measurements.len(),
                MeasurementSource::InMemoryMultiple(curves) => curves.len(),
                _ => continue,
            };
            if count != weights.len() {
                result.add_error(format!(
                    "Channel '{}': multi_measurement.weights has {} entries but the channel \
                     has {} measurements. The lengths must match; `optimize_channel_eq_multi` \
                     would otherwise index out of bounds.",
                    channel,
                    weights.len(),
                    count,
                ));
            }
        }
    }
}

fn validate_cea2034_source_plausibility(config: &RoomConfig, result: &mut ValidationResult) {
    let enabled = config
        .optimizer
        .cea2034_correction
        .as_ref()
        .is_some_and(|c| c.enabled);
    if !enabled {
        return;
    }

    let any_plausible = config
        .speakers
        .values()
        .flat_map(collect_sources)
        .any(source_is_cea2034_shaped);

    if !any_plausible {
        result.add_warning(
            "cea2034_correction is enabled but no speaker looks like a CEA2034/spinorama \
             source (no speaker_name set, no path/name hint of 'cea2034' or 'spinorama'). \
             The 3-pass correction pipeline assumes spinorama-shaped data; applying it to \
             plain in-room responses will produce incorrect results. \
             Either disable cea2034_correction or provide a speaker_name so the pipeline \
             can fetch the matching spinorama data."
                .to_string(),
        );
    }
}

fn validate_bass_management(config: &RoomConfig, result: &mut ValidationResult) {
    let Some(system) = config.system.as_ref() else {
        return;
    };
    let Some(bm) = system.bass_management.as_ref() else {
        return;
    };
    if !bm.enabled {
        return;
    }

    if system.subwoofers.is_none() {
        result.add_warning(
            "bass_management is enabled but system.subwoofers is missing; bass management \
             will be reported as unavailable."
                .to_string(),
        );
    }
    if !bm.lfe_playback_gain_db.is_finite() || bm.lfe_playback_gain_db.abs() > 24.0 {
        result.add_error(format!(
            "bass_management.lfe_playback_gain_db ({}) is outside the safe +/-24 dB range",
            bm.lfe_playback_gain_db
        ));
    }
    if !bm.sub_trim_db.is_finite() {
        result.add_error(format!(
            "bass_management.sub_trim_db ({}) must be finite",
            bm.sub_trim_db
        ));
    }
    for (name, value) in [
        ("lr_correlation", bm.headroom_model.lr_correlation),
        ("lcr_correlation", bm.headroom_model.lcr_correlation),
        (
            "surround_height_correlation",
            bm.headroom_model.surround_height_correlation,
        ),
    ] {
        if !value.is_finite() {
            result.add_error(format!(
                "bass_management.headroom_model.{name} ({value}) must be finite"
            ));
        }
    }
    if !bm.lfe_low_pass_hz.is_finite() || !(20.0..=250.0).contains(&bm.lfe_low_pass_hz) {
        result.add_error(format!(
            "bass_management.lfe_low_pass_hz ({}) must be finite and within 20..=250 Hz",
            bm.lfe_low_pass_hz
        ));
    }
    if !bm.max_sub_boost_db.is_finite() || bm.max_sub_boost_db < 0.0 {
        result.add_error(format!(
            "bass_management.max_sub_boost_db ({}) must be non-negative and finite",
            bm.max_sub_boost_db
        ));
    }
    if !bm.headroom_margin_db.is_finite() || bm.headroom_margin_db < 0.0 {
        result.add_error(format!(
            "bass_management.headroom_margin_db ({}) must be non-negative and finite",
            bm.headroom_margin_db
        ));
    }
    if bm.apply_lfe_gain_to_chain && bm.redirect_bass {
        result.add_warning(
            "bass_management.apply_lfe_gain_to_chain=true while redirect_bass=true. \
             The exported RoomEQ chain is per physical sub output, so this also boosts \
             redirected bass; leave it false unless downstream routing separates LFE."
                .to_string(),
        );
    }
}

fn validate_role_targets(config: &RoomConfig, result: &mut ValidationResult) {
    let Some(role_targets) = config
        .optimizer
        .target_response
        .as_ref()
        .and_then(|target| target.role_targets.as_ref())
    else {
        return;
    };
    if !role_targets.enabled {
        return;
    }

    // Slope/shelf offsets carry meaningful signs; only finiteness is a
    // contract. Ordered comparisons below let NaN pass, so check first.
    for (name, value) in [
        (
            "front_slope_offset_db_per_octave",
            role_targets.front_slope_offset_db_per_octave,
        ),
        (
            "center_slope_offset_db_per_octave",
            role_targets.center_slope_offset_db_per_octave,
        ),
        (
            "surround_slope_offset_db_per_octave",
            role_targets.surround_slope_offset_db_per_octave,
        ),
        (
            "height_slope_offset_db_per_octave",
            role_targets.height_slope_offset_db_per_octave,
        ),
        (
            "subwoofer_slope_offset_db_per_octave",
            role_targets.subwoofer_slope_offset_db_per_octave,
        ),
        (
            "lfe_slope_offset_db_per_octave",
            role_targets.lfe_slope_offset_db_per_octave,
        ),
        (
            "center_treble_shelf_db",
            role_targets.center_treble_shelf_db,
        ),
        (
            "surround_treble_shelf_db",
            role_targets.surround_treble_shelf_db,
        ),
        (
            "height_treble_shelf_db",
            role_targets.height_treble_shelf_db,
        ),
        (
            "subwoofer_bass_shelf_db",
            role_targets.subwoofer_bass_shelf_db,
        ),
        ("lfe_bass_shelf_db", role_targets.lfe_bass_shelf_db),
        (
            "center_dialog_boost_db",
            role_targets.center_dialog_boost_db,
        ),
        ("center_dialog_low_hz", role_targets.center_dialog_low_hz),
        ("center_dialog_high_hz", role_targets.center_dialog_high_hz),
        (
            "cinema_x_curve_db_per_octave",
            role_targets.cinema_x_curve_db_per_octave,
        ),
        (
            "cinema_x_curve_start_hz",
            role_targets.cinema_x_curve_start_hz,
        ),
        (
            "cinema_reference_distance_m",
            role_targets.cinema_reference_distance_m,
        ),
        (
            "distance_treble_rolloff_db_per_doubling",
            role_targets.distance_treble_rolloff_db_per_doubling,
        ),
    ] {
        if !value.is_finite() {
            result.add_error(format!(
                "target_response.role_targets.{name} must be finite, got {value}"
            ));
        }
    }
    if let Some(distance_m) = role_targets.listening_distance_m
        && !distance_m.is_finite()
    {
        result.add_error(format!(
            "target_response.role_targets.listening_distance_m ({distance_m}) must be finite"
        ));
    }

    if role_targets.center_dialog_low_hz <= 0.0
        || role_targets.center_dialog_high_hz <= role_targets.center_dialog_low_hz
    {
        result.add_error(format!(
            "target_response.role_targets center dialog band must be positive and ordered; got {}..{} Hz",
            role_targets.center_dialog_low_hz, role_targets.center_dialog_high_hz
        ));
    }
    if role_targets.cinema_x_curve_start_hz <= 0.0 {
        result.add_error(format!(
            "target_response.role_targets.cinema_x_curve_start_hz ({}) must be positive",
            role_targets.cinema_x_curve_start_hz
        ));
    }
    if let Some(distance_m) = role_targets.listening_distance_m
        && distance_m <= 0.0
    {
        result.add_error(format!(
            "target_response.role_targets.listening_distance_m ({distance_m}) must be positive"
        ));
    }
    if role_targets.cinema_reference_distance_m <= 0.0 {
        result.add_error(format!(
            "target_response.role_targets.cinema_reference_distance_m ({}) must be positive",
            role_targets.cinema_reference_distance_m
        ));
    }
}

#[cfg(test)]
mod validate_optimizer_tests {
    use super::*;
    use crate::roomeq::types::OptimizerConfig;

    fn default_config() -> OptimizerConfig {
        OptimizerConfig::default()
    }

    #[test]
    fn validate_normal_config_is_valid() {
        let mut result = ValidationResult::valid();
        let config = default_config();
        validate_optimizer_config(&config, &mut result);
        assert!(
            result.is_valid,
            "default config should be valid: {:?}",
            result.errors
        );
    }

    #[test]
    fn validate_enabled_timbre_matching_requires_reference_and_finite_threshold() {
        let mut config = default_config();
        config.inter_channel_timbre_matching =
            Some(crate::roomeq::types::InterChannelTimbreMatchingConfig {
                enabled: true,
                reference_channel: " ".to_string(),
                min_improvement_db: f64::NAN,
            });
        let mut result = ValidationResult::valid();

        validate_optimizer_config(&config, &mut result);

        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.contains("reference_channel"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.contains("min_improvement_db"))
        );
    }

    #[test]
    fn validate_height_alignment_requires_valid_bounds_and_an_objective() {
        let mut config = default_config();
        config.height_channel_alignment =
            Some(crate::roomeq::types::HeightChannelAlignmentConfig {
                enabled: true,
                match_timbre: false,
                match_level: false,
                match_arrival_time: false,
                match_phase: false,
                min_timbre_improvement_db: -1.0,
                max_delay_ms: f64::INFINITY,
                ..Default::default()
            });
        let mut result = ValidationResult::valid();

        validate_optimizer_config(&config, &mut result);

        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.contains("min_timbre_improvement_db"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.contains("max_delay_ms"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|error| error.contains("at least one actionable"))
        );
    }

    #[test]
    fn validate_num_filters_zero_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.num_filters = 0;
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid, "zero filters is a warning, not an error");
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("num_filters is 0"))
        );
    }

    #[test]
    fn validate_min_freq_gte_max_freq_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.min_freq = 200.0;
        config.max_freq = 100.0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_freq") && e.contains("max_freq"))
        );
    }

    #[test]
    fn validate_min_freq_non_positive_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.min_freq = 0.0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_freq") && e.contains("positive"))
        );
    }

    #[test]
    fn validate_max_freq_above_nyquist_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.max_freq = 30000.0;
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid);
        assert!(result.warnings.iter().any(|w| w.contains("Nyquist")));
    }

    #[test]
    fn validate_min_q_gte_max_q_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.min_q = 5.0;
        config.max_q = 2.0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_q") && e.contains("max_q"))
        );
    }

    #[test]
    fn validate_min_q_non_positive_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.min_q = 0.0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_q") && e.contains("positive"))
        );
    }

    #[test]
    fn validate_smooth_n_out_of_range_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.smooth_n = 0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(result.errors.iter().any(|e| e.contains("smooth_n")));

        let mut result2 = ValidationResult::valid();
        config.smooth_n = 50;
        validate_optimizer_config(&config, &mut result2);
        assert!(!result2.is_valid);
    }

    #[test]
    fn validate_unknown_algorithm_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.algorithm = "unknown:algo".to_string();
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("Unknown algorithm"))
        );
    }

    #[test]
    fn validate_unknown_loss_type_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.loss_type = "invalid".to_string();
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("Unknown loss_type"))
        );
    }

    #[test]
    fn validate_unknown_peq_model_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.peq_model = "unknown-model".to_string();
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("Unknown peq_model"))
        );
    }

    #[test]
    fn validate_max_iter_zero_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.max_iter = 0;
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid);
        assert!(result.warnings.iter().any(|w| w.contains("max_iter is 0")));
    }

    #[test]
    fn validate_auto_optimizer_min_filters_gt_max_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
            enabled: true,
            min_filters: 5,
            max_filters: 3,
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_filters") && e.contains("max_filters"))
        );
    }

    #[test]
    fn validate_auto_optimizer_enabled_but_no_flags_warns() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
            enabled: true,
            filter_count: false,
            q_bounds: false,
            gain_bounds: false,
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("all automatic selection flags are disabled"))
        );
    }

    #[test]
    fn validate_min_db_gte_max_db_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.min_db = 10.0;
        config.max_db = 5.0;
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_db") && e.contains("max_db"))
        );
    }

    #[test]
    fn validate_psychoacoustic_smoothing_zero_n_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.psychoacoustic_smoothing = Some(crate::PsychoacousticSmoothingConfig {
            low_freq_n: 0,
            high_freq_n: 1,
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("psychoacoustic_smoothing"))
        );
    }

    #[test]
    fn validate_asymmetric_loss_config_negative_weight_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.asymmetric_loss_config = Some(crate::AsymmetricLossConfig {
            peak_weight: -1.0,
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("asymmetric_loss_config") && e.contains("weights"))
        );
    }

    #[test]
    fn validate_fir_taps_zero_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.fir = Some(crate::roomeq::types::FirConfig {
            taps: 0,
            phase: "linear".to_string(),
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(result.errors.iter().any(|e| e.contains("FIR taps")));
    }

    #[test]
    fn validate_fir_phase_invalid_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.fir = Some(crate::roomeq::types::FirConfig {
            taps: 256,
            phase: "invalid".to_string(),
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("Unknown FIR phase"))
        );
    }

    #[test]
    fn validate_cea2034_correction_score_mode_errors() {
        let mut result = ValidationResult::valid();
        let mut config = default_config();
        config.cea2034_correction = Some(crate::roomeq::types::Cea2034CorrectionConfig {
            enabled: true,
            correction_mode: crate::roomeq::types::Cea2034CorrectionMode::Score,
            ..Default::default()
        });
        validate_optimizer_config(&config, &mut result);
        assert!(!result.is_valid);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("score is not supported in roomeq"))
        );
    }
}
