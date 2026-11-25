//! Transactional selection of a complete delivered correction.
//!
//! Every trial starts from the same serialized graph. Electrical attenuation
//! participates in acoustic replay; it is never normalized into the baseline.
use super::*;
use roomeq_model::PluginConfigWrapper;
mod attenuation_budget;
#[cfg(test)]
mod delivered_peq_study;
mod epa;
mod joint_drive;
mod kautz;
mod physical_drive;
mod protected_scoring;
#[cfg(test)]
mod routed_timing_study;
mod sub_output_limiter;

pub(super) fn assess_delivered_epa(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) -> Vec<StageCheck> {
    epa::assess(result, config)
}

/// A marginal identity is not unchanged playback when configured-reference
/// replay still shows a finite response change. This only flags the safe
/// fallback; it does not waive any playback safety or acceptance checks.
fn configured_reference_changed(comparison: &roomeq_model::ConfiguredBaselineComparison) -> bool {
    comparison.residuals.iter().any(|residual| {
        residual.score.post_covers_baseline_grid
            && (residual
                .score
                .improvement_db
                .is_some_and(|difference| difference.is_finite() && difference.abs() > 1e-6)
                // Relative-target scoring level-matches the candidate, so a
                // pure broadband shift leaves no shape improvement; the
                // recorded post-reference gain still proves playback changed.
                || (residual.score.post_reference_gain_db.is_finite()
                    && residual.score.post_reference_gain_db.abs() > 1e-6))
    })
}

/// Whether the delivered baseline already sits below every improvement
/// floor, so no candidate could demonstrate meaningful improvement and
/// unchanged playback is an approval rather than a failed correction.
/// Mirrors the selection gates on both judging planes: the mean training
/// improvement cannot exceed the mean configured baseline error, each
/// seat's improvement cannot exceed that seat's baseline error, and the
/// candidate-plane target error bounds any whole-playback improvement.
fn configured_baseline_below_improvement_floors(
    report: &roomeq_model::CorrectionAcceptanceReport,
    policy: &roomeq_model::FinalizationConfig,
) -> bool {
    let primary_floor = policy.min_primary_improvement_db.max(1e-6);
    if !report.metrics.pre_target_weighted_rms_db.is_finite()
        || report.metrics.pre_target_weighted_rms_db > primary_floor
    {
        return false;
    }
    let Some(comparison) = report
        .acoustic_quality
        .as_ref()
        .and_then(|quality| quality.training.configured_baseline.as_ref())
    else {
        return false;
    };
    if comparison.residuals.is_empty()
        || comparison
            .residuals
            .iter()
            .any(|residual| !residual.score.pre_weighted_rms_db.is_finite())
    {
        return false;
    }
    let mean_pre = comparison
        .residuals
        .iter()
        .map(|residual| residual.score.pre_weighted_rms_db)
        .sum::<f64>()
        / comparison.residuals.len() as f64;
    mean_pre <= primary_floor
        || comparison.residuals.iter().all(|residual| {
            residual.score.pre_weighted_rms_db <= policy.min_improvement_lower_bound_db
        })
}

struct PreparedCandidate {
    result: RoomOptimizationResult,
    electrical: Vec<roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak>,
    physical: std::collections::BTreeMap<String, physical_drive::Requirement>,
}

fn failed_stage_checks(result: &RoomOptimizationResult) -> impl Iterator<Item = &StageCheck> {
    result.metadata.stage_outcomes.iter().flat_map(|stage| {
        stage.checks.iter().filter(move |check| {
            !check.passed
                && (stage.status == StageStatus::Failed
                    || matches!(
                        check.kind,
                        StageCheckKind::Safety | StageCheckKind::Structural
                    ))
        })
    })
}

/// Preserve the current trial's gate evidence, including a failed seat comparison.
fn retain_failed_candidate_checks(
    checks: &mut Vec<StageCheck>,
    candidate: &RoomOptimizationResult,
    initial_stage_checks: &[StageCheck],
) {
    let runtime = candidate
        .metadata
        .correction_acceptance
        .as_ref()
        // A reverted report contains current playback metrics, not the refused
        // candidate's observations. Its original checks live in the stage below.
        .filter(|report| {
            !report
                .violations
                .iter()
                .any(|violation| violation == "runtime_policy_violation_reverted")
        })
        .map(roomeq_engine::quality::runtime_acceptance_failure_checks)
        .unwrap_or_default();
    let stages = failed_stage_checks(candidate)
        .filter(|check| !initial_stage_checks.contains(check))
        .cloned();
    for check in runtime.into_iter().chain(stages) {
        // Retain distinct observations with the same identifier, but avoid
        // duplicating the exact report already collected during seat replay.
        if !checks.contains(&check) {
            checks.push(check);
        }
    }
}

struct FinalizationDiagnosticCapture<'a> {
    sink: &'a dyn crate::pipeline::FinalizationDiagnosticSink,
    failure: Option<String>,
    optimized_result: bool,
    prepared_candidate: bool,
    required_attenuation: bool,
    post_safety_candidate: bool,
    post_alignment_candidate: bool,
    useful_output_replay: bool,
    target_trial_descriptor: Option<serde_json::Value>,
    target_trial_post_alignment_hashes: Option<DiagnosticGraphHashes>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiagnosticGraphHashes {
    serialized_projection_sha256: String,
    playback_projection_sha256: String,
}

struct CorrectionSafetyGateContext<'a> {
    config: &'a RoomConfig,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &'a Path,
    processing_mode: ProcessingMode,
    group_delay_budget_ms: Option<f64>,
}

fn diagnostic_result_value(result: &RoomOptimizationResult) -> Result<serde_json::Value> {
    let channel_results: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .map(|(name, channel)| {
            (
                name.clone(),
                serde_json::json!({
                    "pre_score": channel.pre_score,
                    "post_score": channel.post_score,
                    "initial_curve": &channel.initial_curve,
                    "final_curve": &channel.final_curve,
                    "fir_coeff_count": channel.fir_coeffs.as_ref().map(Vec::len),
                }),
            )
        })
        .collect();
    let mut dsp_output = result.to_dsp_chain_output();
    let effective_config = dsp_output
        .metadata
        .as_mut()
        .and_then(|metadata| metadata.effective_config.take())
        .map(|config| diagnostic_config_value(&config));
    serde_json::to_value(dsp_output)
        .map(|dsp_graph| {
            serde_json::json!({
                "dsp_graph": dsp_graph,
                "effective_config": effective_config,
                "channel_results": channel_results,
                "combined_pre_score": result.combined_pre_score,
                "combined_post_score": result.combined_post_score,
                "has_finalized_decisions": result.finalized_decisions.is_some(),
            })
        })
        .map_err(|error| failed(format!("serialize diagnostic graph: {error}")))
}

fn diagnostic_graph_hashes(result: &RoomOptimizationResult) -> Result<DiagnosticGraphHashes> {
    let projection = diagnostic_result_value(result)?;
    let serialized_graph = projection
        .get("dsp_graph")
        .ok_or_else(|| failed("diagnostic result omitted the DSP graph projection"))?;
    let serialized_bytes = serde_json::to_vec(serialized_graph)
        .map_err(|error| failed(format!("serialize diagnostic DSP graph: {error}")))?;

    let graph = result.to_dsp_chain_output();
    let channels: std::collections::BTreeMap<_, _> = graph
        .channels
        .iter()
        .map(|(name, chain)| {
            let drivers = chain.drivers.as_ref().map(|drivers| {
                drivers
                    .iter()
                    .map(|driver| {
                        serde_json::json!({
                            "name": driver.name,
                            "index": driver.index,
                            "plugins": &driver.plugins,
                        })
                    })
                    .collect::<Vec<_>>()
            });
            (
                name.clone(),
                serde_json::json!({
                    "channel": &chain.channel,
                    "plugins": &chain.plugins,
                    "drivers": drivers,
                }),
            )
        })
        .collect();
    // This executable-graph projection includes version, bundle schema marker,
    // global ordered plugins, and channel/driver plugin payloads. Curves,
    // acceptance metadata, and decision ledgers are evidence, not executable
    // DSP identity.
    let playback_projection = serde_json::json!({
        "version": &graph.version,
        "artifact_bundle_schema_version": graph.artifact_bundle_schema_version,
        "global_plugins": &graph.global_plugins,
        "channels": channels,
    });
    let playback_bytes = serde_json::to_vec(&playback_projection)
        .map_err(|error| failed(format!("serialize playback graph projection: {error}")))?;
    Ok(DiagnosticGraphHashes {
        serialized_projection_sha256: autoeq_artifacts::sha256_hex(&serialized_bytes),
        playback_projection_sha256: autoeq_artifacts::sha256_hex(&playback_bytes),
    })
}

fn diagnostic_config_value(config: &RoomConfig) -> serde_json::Value {
    match serde_json::to_value(config) {
        Ok(value) => serde_json::json!({"serialized": true, "value": value}),
        Err(error) => serde_json::json!({
            "serialized": false,
            "reason": format!("configuration contains non-serializable inputs: {error}"),
        }),
    }
}

fn physical_requirements_value(
    requirements: &std::collections::BTreeMap<String, physical_drive::Requirement>,
) -> serde_json::Value {
    let requirements: std::collections::BTreeMap<_, _> = requirements
        .iter()
        .map(|(output, requirement)| {
            (
                output.clone(),
                serde_json::json!({
                    "attenuation_db": requirement.attenuation_db,
                    "frequency_hz": requirement.frequency_hz,
                }),
            )
        })
        .collect();
    serde_json::json!(requirements)
}

impl<'a> FinalizationDiagnosticCapture<'a> {
    fn new(sink: &'a dyn crate::pipeline::FinalizationDiagnosticSink) -> Self {
        Self {
            sink,
            failure: None,
            optimized_result: false,
            prepared_candidate: false,
            required_attenuation: false,
            post_safety_candidate: false,
            post_alignment_candidate: false,
            useful_output_replay: false,
            target_trial_descriptor: None,
            target_trial_post_alignment_hashes: None,
        }
    }

    fn write(&mut self, name: &str, value: serde_json::Value) {
        if self.failure.is_some() {
            return;
        }
        let bytes = match serde_json::to_vec(&value) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.failure = Some(format!("serialize diagnostic event '{name}': {error}"));
                return;
            }
        };
        if let Err(error) = self.sink.write_event(name, &bytes) {
            self.failure = Some(format!("write diagnostic event '{name}': {error}"));
        }
    }

    fn complete(&mut self, result: &RoomOptimizationResult) -> Result<()> {
        if let Some(error) = &self.failure {
            return Err(failed(format!(
                "finalization diagnostic capture failed: {error}"
            )));
        }
        let missing: Vec<_> = [
            (self.optimized_result, "optimized result"),
            (self.prepared_candidate, "prepared candidate"),
            (self.required_attenuation, "required attenuation"),
            (self.post_safety_candidate, "post-safety candidate"),
            (self.post_alignment_candidate, "post-alignment candidate"),
            (self.useful_output_replay, "useful-output replay"),
            (
                self.target_trial_descriptor.is_some(),
                "target trial descriptor",
            ),
            (
                self.target_trial_post_alignment_hashes.is_some(),
                "target trial graph hashes",
            ),
        ]
        .into_iter()
        .filter_map(|(captured, name)| (!captured).then_some(name))
        .collect();
        if !missing.is_empty() {
            return Err(failed(format!(
                "finalization diagnostic target was not fully captured: {}",
                missing.join(", ")
            )));
        }
        match diagnostic_result_value(result) {
            Ok(result_projection) => match diagnostic_graph_hashes(result) {
                Ok(graph_hashes) => self.write(
                    "finalization-result",
                    serde_json::json!({
                        "schema_version": 1,
                        "event": "finalization-result",
                        "serialized_dsp_graph_projection_sha256":
                            &graph_hashes.serialized_projection_sha256,
                        "playback_graph_sha256": &graph_hashes.playback_projection_sha256,
                        "attempted_target_trial_descriptor": &self.target_trial_descriptor,
                        "attempted_target_post_alignment_serialized_dsp_graph_projection_sha256":
                            self.target_trial_post_alignment_hashes
                                .as_ref()
                                .map(|hashes| &hashes.serialized_projection_sha256),
                        "attempted_target_post_alignment_playback_graph_sha256": self
                            .target_trial_post_alignment_hashes.as_ref().map(|hashes| {
                                &hashes.playback_projection_sha256
                            }),
                        "attempted_target_graph_equals_final_playback_graph": self
                            .target_trial_post_alignment_hashes
                            .as_ref()
                            .is_some_and(|hashes| {
                                hashes.playback_projection_sha256
                                    == graph_hashes.playback_projection_sha256
                            }),
                        "result": result_projection,
                    }),
                ),
                Err(error) => {
                    self.failure = Some(error.to_string());
                }
            },
            Err(error) => {
                self.failure = Some(error.to_string());
            }
        }
        if let Some(error) = &self.failure {
            return Err(failed(format!(
                "finalization diagnostic capture failed: {error}"
            )));
        }
        Ok(())
    }
}

fn failed(message: impl Into<String>) -> AutoeqError {
    AutoeqError::OptimizationFailed {
        message: message.into(),
    }
}

fn finalizer_signal_path_projection(result: &RoomOptimizationResult) -> serde_json::Value {
    let global_plugins = result.to_dsp_chain_output().global_plugins;
    let channels: std::collections::BTreeMap<_, _> = result
        .channels
        .iter()
        .map(|(name, chain)| {
            let drivers = chain.drivers.as_ref().map(|drivers| {
                drivers
                    .iter()
                    .map(|driver| {
                        serde_json::json!({
                            "name": driver.name,
                            "index": driver.index,
                            "plugins": &driver.plugins,
                        })
                    })
                    .collect::<Vec<_>>()
            });
            (
                name.clone(),
                serde_json::json!({
                    "plugins": &chain.plugins,
                    "drivers": drivers,
                }),
            )
        })
        .collect();
    let bass_routing = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|report| report.routing_graph.as_ref())
        .map(|graph| {
            serde_json::json!({
                "input_trim_db": &graph.input_trim_db,
                "matrix": &graph.matrix,
            })
        });
    serde_json::json!({
        "global_plugins": global_plugins,
        "channels": channels,
        "bass_routing_calibration": bass_routing,
    })
}

/// Apply the correction safety gate and refresh derived Home Cinema gains if
/// that gate changed the candidate's signal path.
fn apply_safety_gate_with_level_recalibration(
    result: &mut RoomOptimizationResult,
    context: &CorrectionSafetyGateContext<'_>,
) -> Result<()> {
    let before_gate = finalizer_signal_path_projection(result);
    room_optimization_result::apply_final_correction_safety_gate(
        result,
        context.sample_rate,
        context.smoothing_n,
        context.evaluation_band,
        context.sidecar_dir,
        context.processing_mode.clone(),
        context.group_delay_budget_ms,
    );
    if before_gate == finalizer_signal_path_projection(result) {
        return Ok(());
    }

    if !crate::topology::recalibrate_post_dsp_levels(
        result,
        context.config,
        context.sample_rate,
        context.sidecar_dir,
    )? {
        return Ok(());
    }
    refresh_responses(result, context.sample_rate, context.sidecar_dir)?;
    refresh_final_reports(
        result,
        context.config,
        context.sample_rate,
        context.sidecar_dir,
    );

    let before_final_gate = finalizer_signal_path_projection(result);
    room_optimization_result::apply_final_correction_safety_gate(
        result,
        context.sample_rate,
        context.smoothing_n,
        context.evaluation_band,
        context.sidecar_dir,
        context.processing_mode.clone(),
        context.group_delay_budget_ms,
    );
    if before_final_gate != finalizer_signal_path_projection(result) {
        return Err(failed(
            "correction safety gate changed the signal path after post-rollback level recalibration; refusing the candidate",
        ));
    }
    Ok(())
}

fn apply_trial_output_attenuation_and_safety_gate(
    candidate: &mut RoomOptimizationResult,
    required: &std::collections::BTreeMap<String, f64>,
    physical_requires_attenuation: bool,
    attenuation_mode: &str,
    attenuation_db: f64,
    context: &CorrectionSafetyGateContext<'_>,
) -> Result<()> {
    attenuation_budget::check(
        candidate,
        context.config,
        required,
        (attenuation_mode == "common").then_some(attenuation_db),
        "final graph",
    )?;
    if !(attenuation_db > 1e-6 || physical_requires_attenuation) {
        return Ok(());
    }

    // A small numerical reserve avoids accepting a positive residue caused by
    // serializing gain parameters and replaying the chain.
    if attenuation_mode == "spectral" {
        // Large sub-only cuts must not consume the common spectral budget.
        // Preserve existing spectral trials within budget.
        let sub_cuts = attenuation_budget::sub_requirements(candidate, context.config, required);
        install_output_attenuation_requirements(candidate, &sub_cuts)?;
        install_spectral_attenuation(
            candidate,
            context.config,
            context.sample_rate,
            context.sidecar_dir,
        )?;
    } else if attenuation_mode == "common" {
        install_attenuation(candidate, attenuation_db + 1e-6)?;
    } else {
        install_output_attenuation_requirements(candidate, required)?;
    }
    refresh_responses(candidate, context.sample_rate, context.sidecar_dir)?;
    refresh_final_reports(
        candidate,
        context.config,
        context.sample_rate,
        context.sidecar_dir,
    );
    apply_safety_gate_with_level_recalibration(candidate, context)?;
    refresh_responses(candidate, context.sample_rate, context.sidecar_dir)?;
    Ok(())
}

#[cfg(test)]
pub(super) fn run_full_strength_output_attenuation_trial_for_test(
    original: &RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<(
    RoomOptimizationResult,
    std::collections::BTreeMap<String, f64>,
)> {
    let store = autoeq_artifacts::MemoryArtifactStore::new();
    let sub_roles = original
        .channels
        .keys()
        .filter(|name| is_subwoofer_channel(config, name))
        .cloned()
        .collect();
    let prepared = prepare_candidate(
        original,
        (1.0, 1.0),
        &sub_roles,
        config,
        &HashMap::new(),
        sample_rate,
        sidecar_dir,
        &store,
    )?;
    let protected =
        sub_output_limiter::protected_outputs(&prepared.result, &config.optimizer.finalization)?;
    let electrical: Vec<_> = prepared
        .electrical
        .iter()
        .filter(|output| !protected.contains(&output.output))
        .cloned()
        .collect();
    let required = physical_drive::combined_attenuations(
        &electrical,
        &prepared.physical,
        config.optimizer.finalization.output_ceiling_dbfs,
    );
    let attenuation_db = required.values().copied().fold(0.0_f64, f64::max);
    let physical_requires_attenuation = prepared
        .physical
        .values()
        .any(|requirement| requirement.attenuation_db > 0.0);
    let mut candidate = prepared.result;
    let context = CorrectionSafetyGateContext {
        config,
        sample_rate,
        smoothing_n: config.optimizer.smooth_n,
        evaluation_band: (config.optimizer.min_freq, config.optimizer.max_freq),
        sidecar_dir,
        processing_mode: config.optimizer.processing_mode.clone(),
        group_delay_budget_ms: group_delay_budget_ms(config),
    };
    apply_trial_output_attenuation_and_safety_gate(
        &mut candidate,
        &required,
        physical_requires_attenuation,
        "output",
        attenuation_db,
        &context,
    )?;
    Ok((candidate, required))
}

fn output_safety_attenuation_budget_checks(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
) -> Result<Vec<StageCheck>> {
    let limits = &config
        .optimizer
        .finalization
        .max_output_safety_attenuation_db;
    if limits.is_empty() {
        return Ok(Vec::new());
    }
    let attenuation = crate::electrical_headroom::room_eq_safety_attenuation_by_output(
        &result.to_dsp_chain_output(),
    )?;
    let unknown: Vec<_> = limits
        .keys()
        .filter(|output| !attenuation.contains_key(*output))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "finalization.max_output_safety_attenuation_db names unknown physical output(s): {}",
                unknown.join(", ")
            ),
        });
    }
    Ok(limits
        .iter()
        .map(|(output, limit_db)| {
            let observed_db = attenuation[output];
            StageCheck {
                id: format!("max_output_safety_attenuation_db:{output}"),
                kind: StageCheckKind::Safety,
                passed: observed_db <= *limit_db,
                observed: Some(observed_db),
                limit: Some(*limit_db),
                diagnostic: Some(format!(
                    "cumulative tagged static safety attenuation; output={output}; baseline calibration and untagged trims excluded; dynamic limiter not credited"
                )),
            }
        })
        .collect())
}

fn output_safety_attenuation_failure(checks: &[StageCheck]) -> Option<String> {
    let exceeded: Vec<_> = checks
        .iter()
        .filter(|check| !check.passed)
        .map(|check| {
            format!(
                "{} observed {:.6} dB exceeds {:.6} dB",
                check.id,
                check.observed.unwrap_or(f64::NAN),
                check.limit.unwrap_or(f64::NAN)
            )
        })
        .collect();
    (!exceeded.is_empty()).then(|| exceeded.join("; "))
}

fn record_output_safety_attenuation_budget(
    result: &mut RoomOptimizationResult,
    checks: Vec<StageCheck>,
) -> bool {
    if checks.is_empty() {
        return false;
    }
    let exceeded = checks.iter().any(|check| !check.passed);
    result
        .metadata
        .stage_outcomes
        .retain(|stage| stage.stage != "final_output_safety_attenuation_budget");
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_output_safety_attenuation_budget".into(),
        status: if exceeded {
            StageStatus::Degraded
        } else {
            StageStatus::Applied
        },
        advisories: vec![
            "counts_cumulative_tagged_static_safety_gains_per_physical_output_path".into(),
            "baseline_calibration_and_untagged_level_trims_are_not_included".into(),
            "runtime_limiter_is_not_credited_toward_physical_drive_limits".into(),
        ],
        checks,
    });
    exceeded
}

fn finish_ctc_without_room_seat_evidence(
    result: &mut RoomOptimizationResult,
    safety_budget_checks: Vec<StageCheck>,
    safety_budget_failure: Option<&str>,
) -> Result<()> {
    let safety_budget_exceeded =
        record_output_safety_attenuation_budget(result, safety_budget_checks);
    if safety_budget_exceeded && result.metadata.correction_acceptance.is_none() {
        return Err(failed(format!(
            "max_output_safety_attenuation_exceeded: {}; CTC has no correction report to retain the refusal",
            safety_budget_failure.unwrap_or("budget exceeded")
        )));
    }
    if let Some(report) = result.metadata.correction_acceptance.as_mut() {
        report.accepted = false;
        report.decision = roomeq_model::CorrectionDecision::Rejected;
        report
            .violations
            .push("ctc_final_seat_evidence_insufficient".to_string());
        if safety_budget_exceeded {
            report.violations.push(format!(
                "max_output_safety_attenuation_exceeded: {}",
                safety_budget_failure.unwrap_or("budget exceeded")
            ));
        }
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
    }
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Degraded,
        advisories: vec![
            "ctc_artifact_retained_without_room_seat_acceptance".into(),
            "final_seat_evidence=insufficient_evidence".into(),
        ],
        checks: Vec::new(),
    });
    Ok(())
}

/// Select against the final graph, after all late processing and artifact binding.
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
) -> Result<()> {
    select_with_diagnostic_sink(result, captures, held_out, config, fs, dir, store, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "The diagnostic sink is an opt-in extension of the established selection inputs"
)]
pub(super) fn select_with_diagnostic_sink(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
    diagnostic: Option<(
        crate::pipeline::FinalizationDiagnosticTrial,
        &dyn crate::pipeline::FinalizationDiagnosticSink,
    )>,
) -> Result<()> {
    let snapshot = result.clone();
    let mut diagnostics = diagnostic.map(|(_, sink)| FinalizationDiagnosticCapture::new(sink));
    let selection = select_inner(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic.map(|(trial, _)| trial),
        diagnostics.as_mut().map(|capture| &mut *capture),
    )
    .and_then(|()| {
        if let Err(error) =
            seat_replay::validate_final_correlated_bass(result, captures, held_out, config, fs, dir)
        {
            publish_baseline(
                result,
                captures,
                held_out,
                config,
                fs,
                dir,
                store,
                "final_correlated_bass_refused",
                vec![StageCheck::fail(
                    "final_correlated_bass",
                    StageCheckKind::Quality,
                    error.to_string(),
                )],
            )?;
            seat_replay::validate_final_correlated_bass(
                result, captures, held_out, config, fs, dir,
            )?;
        }
        verify_delivered_channel_alignment(result, config, fs, dir)
    });
    match selection {
        Ok(()) => {
            // WP4a advisory: correlated (identical-drive) bass through the
            // final serialized matrix. Pruning may still trim inaudible EQ
            // afterwards; the advisory transfers within its JND bound.
            let mono_bass = seat_replay::correlated_bass_stage(result, captures, config, fs, dir);
            result.metadata.stage_outcomes.push(mono_bass);
            if let Some(report) = result.metadata.correction_acceptance.as_mut() {
                super::validation_scorecard::align_report_metrics_to_scorecard(report);
                report.refresh_outcome();
            }
            if let Some(capture) = diagnostics.as_mut()
                && let Err(error) = capture.complete(result)
            {
                *result = snapshot;
                Err(error)
            } else {
                Ok(())
            }
        }
        Err(error) => {
            *result = snapshot;
            Err(error)
        }
    }
}

pub(super) fn verify_declared_physical_drive(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<Option<f64>> {
    result
        .metadata
        .stage_outcomes
        .retain(|stage| stage.stage != "final_graph_declared_physical_drive");
    let assessments = crate::electrical_headroom::assess_final_graph_physical_drive(
        &result.to_dsp_chain_output(),
        fs,
        dir,
        &config.optimizer.finalization,
    )?;
    if assessments.is_empty() {
        return Ok(None);
    }
    if assessments
        .iter()
        .any(|assessment| !assessment.passes_declared_samples)
    {
        return Err(failed(format!(
            "declared physical-drive check failed: {}",
            serde_json::to_string(&assessments).map_err(|e| failed(e.to_string()))?
        )));
    }
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_graph_declared_physical_drive".into(),
        status: StageStatus::Applied,
        advisories: vec![
            "operator_declared_calibration_and_limits_not_authenticated_hardware_evidence".into(),
            "sampled_steady_sine_only_not_continuous_band_transient_thermal_or_program_capacity"
                .into(),
            "all_declared_quantities_checked; undeclared_physical_constraints_remain_unknown"
                .into(),
            "independently_phased_input_peak_bounds; nonlinear_protection_not_credited".into(),
        ],
        checks: assessments
            .iter()
            .map(|assessment| {
                Ok(StageCheck {
                    id: format!(
                        "declared_physical_drive:{}:{:?}",
                        assessment.output, assessment.declaration.quantity
                    ),
                    kind: StageCheckKind::Safety,
                    passed: assessment.passes_declared_samples,
                    observed: Some(assessment.max_utilization),
                    limit: Some(1.0),
                    diagnostic: Some(
                        serde_json::to_string(assessment).map_err(|e| failed(e.to_string()))?,
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()?,
    });
    Ok(Some(
        assessments
            .iter()
            .map(|assessment| assessment.max_utilization)
            .fold(0.0_f64, f64::max),
    ))
}

/// Verify realized playback, not the last successful alignment stage's cache.
///
/// Runs for routed and plain channel results alike: per-output headroom
/// gains can rebalance plain channels after the last alignment replay, so
/// non-routed graphs need the same delivered-spread gate.
fn verify_delivered_channel_alignment(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    refresh_responses(result, fs, dir)?;
    let reference_curves = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (_, spread, band) =
        final_role_level_alignment_gains(config, &result.deployed_source_curves, &reference_curves);
    if !spread.is_finite() {
        return Err(failed(format!(
            "delivered channel-level spread {spread:.3} dB exceeds {:.3} dB over {:.1}-{:.1} Hz",
            FINAL_CHANNEL_LEVEL_TOLERANCE_DB, band.0, band.1,
        )));
    }
    let structural_fallback = result.metadata.stage_outcomes.iter().any(|stage| {
        stage.stage == "final_correction_selection"
            && stage
                .advisories
                .iter()
                .any(|advisory| advisory == "structural_baseline_published")
    }) && result
        .metadata
        .correction_acceptance
        .as_ref()
        .is_some_and(|report| !report.accepted);
    // A correction-free fallback may retain the room's original imbalance.
    // Require its frozen reference, the same evaluation band, and independently
    // replayed safety/seat evidence; never give a corrected graph this allowance.
    let baseline_reference = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "structural_baseline_channel_alignment_reference")
        .and_then(|stage| {
            stage
                .checks
                .iter()
                .find(|check| check.id == "structural_baseline_channel_level_spread_db")
        })
        .and_then(|check| {
            let reference = check.observed.filter(|value| value.is_finite())?;
            let reference_band: [f64; 2] =
                serde_json::from_str(check.diagnostic.as_deref()?).ok()?;
            (reference_band == [band.0, band.1]).then_some(reference)
        });
    let preserves_baseline = structural_fallback
        && baseline_reference.is_some_and(|reference| spread <= reference + 1e-6)
        && result
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                baseline_has_safety_evidence(report)
                    && report.runtime_policy.as_ref().is_some_and(|policy| {
                        report.acoustic_quality.as_ref().is_some_and(|score| {
                            !score.final_seats.is_empty()
                                && score.final_seats.iter().all(|seat| {
                                    seat.improvement_lower_bound_db.is_finite()
                                        && seat.improvement_lower_bound_db
                                            >= -policy.max_worst_position_regression_db
                                })
                        })
                    })
                    && !report.violations.iter().any(|violation| {
                        violation == "worst_position_regressed"
                            || violation.contains("output_loss")
                            || violation.contains("safety_attenuation_budget")
                    })
            });
    if spread > FINAL_CHANNEL_LEVEL_TOLERANCE_DB && !structural_fallback {
        return Err(failed(format!(
            "delivered channel-level spread {spread:.3} dB exceeds {:.3} dB over {:.1}-{:.1} Hz",
            FINAL_CHANNEL_LEVEL_TOLERANCE_DB, band.0, band.1,
        )));
    }
    let mut check = StageCheck::pass("delivered_channel_level_spread_db", StageCheckKind::Safety);
    check.observed = Some(spread);
    check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
    check.passed = spread <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
    result
        .metadata
        .stage_outcomes
        .retain(|stage| stage.stage != "final_delivered_channel_alignment");
    let mut checks = vec![check];
    if structural_fallback
        && spread > FINAL_CHANNEL_LEVEL_TOLERANCE_DB
        && let Some(reference) = baseline_reference
    {
        checks.push(StageCheck {
            id: "delivered_channel_imbalance_does_not_exceed_baseline".into(),
            kind: StageCheckKind::Safety,
            passed: preserves_baseline,
            observed: Some(spread),
            limit: Some(reference + 1e-6),
            diagnostic: Some("Same-band correction-free reference; safety and all-seat non-regression evidence required".into()),
        });
    }
    let alignment_passed = checks[0].passed;
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_delivered_channel_alignment".into(),
        status: if alignment_passed {
            StageStatus::Applied
        } else {
            StageStatus::Degraded
        },
        checks,
        advisories: vec![format!(
            "replayed_band_hz={:.1}-{:.1}; spread_db={spread:.6}; limit_db={FINAL_CHANNEL_LEVEL_TOLERANCE_DB:.6}",
            band.0, band.1
        )],
    });
    if spread > FINAL_CHANNEL_LEVEL_TOLERANCE_DB
        && !preserves_baseline
        && let Some(report) = result.metadata.correction_acceptance.as_mut()
    {
        report.accepted = false;
        report.decision = roomeq_model::CorrectionDecision::Rejected;
        report
            .violations
            .push("baseline_delivered_channel_level_spread".into());
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
    }
    Ok(())
}

/// True when the candidate applies no meaningful correction.
///
/// Single definition of realized identity shared by the primary-metric
/// check and the benefit floor: a candidate below both thresholds has
/// nothing worth rejecting, so the floor skips it and selection treats
/// it as the protected baseline.
fn is_identity_correction(metrics: &roomeq_model::CorrectionMetricSummary) -> bool {
    metrics.correction_rms_db.abs() <= 1e-6 && metrics.max_abs_correction_db.abs() <= 1e-6
}

/// Require demonstrated benefit on every training seat.
///
/// Held-out seats validate non-regression elsewhere; the seats the optimizer
/// trained on must improve beyond the uncertainty-adjusted floor. A nonfinite
/// bound fails closed: it cannot demonstrate benefit. Callers skip
/// identity candidates: the floor rejects useless corrections, not the
/// absence of correction.
fn training_seats_show_benefit(
    final_seats: &[roomeq_model::FinalSeatEvaluation],
    floor_db: f64,
) -> std::result::Result<(), String> {
    for seat in final_seats
        .iter()
        .filter(|seat| seat.partition == "training")
    {
        // NaN lower bounds fail closed: only a strict improvement counts.
        if seat.improvement_lower_bound_db.partial_cmp(&floor_db)
            != Some(std::cmp::Ordering::Greater)
        {
            return Err(format!(
                "training '{}' seat {} shows no benefit beyond uncertainty (lower bound {:.3} dB <= floor {:.3} dB)",
                seat.logical_input, seat.seat_index, seat.improvement_lower_bound_db, floor_db
            ));
        }
    }
    Ok(())
}

/// Stable exact-duplicate removal for enumerated trial parameters:
/// first occurrence wins (trial tie-breaking uses the lowest index).
fn dedup_trial_parameters<P: PartialEq>(parameters: Vec<P>) -> Vec<P> {
    let mut kept: Vec<P> = Vec::with_capacity(parameters.len());
    for candidate in parameters {
        if !kept.contains(&candidate) {
            kept.push(candidate);
        }
    }
    kept
}

#[allow(clippy::too_many_arguments)]
fn select_inner(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
    diagnostic_trial: Option<crate::pipeline::FinalizationDiagnosticTrial>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<()> {
    config.optimizer.finalization.validate().map_err(failed)?;
    // Resolve configured output IDs against the actual routed graph before
    // candidate search. A stale or misspelled key must never be ignored.
    let initial_safety_budget_checks = output_safety_attenuation_budget_checks(result, config)?;
    let initial_safety_budget_failure =
        output_safety_attenuation_failure(&initial_safety_budget_checks);

    // CTC measurements describe ear transfer functions, not room-seat
    // captures.  They cannot be replayed by the physical-seat validator that
    // proves a RoomEQ correction survived the final graph.  Keep generating
    // the CTC artifact, but do not turn the missing room-seat evidence into an
    // accepted acoustic claim (or fail the entire CTC artifact-producing run).
    // When the same run also captured room seats, that evidence is replayable:
    // fall through to the ordinary selection so the delivered RoomEQ graph is
    // validated (and electrically attenuated) like any other, with the CTC
    // artifact retained alongside it.
    if result.metadata.ctc.is_some() && captures.is_empty() && held_out.is_empty() {
        finish_ctc_without_room_seat_evidence(
            result,
            initial_safety_budget_checks,
            initial_safety_budget_failure.as_deref(),
        )?;
        return Ok(());
    }

    // A direct caller with no captures has no evidence that can be replayed;
    // preserve that explicit deferred outcome. Production routes attach the
    // scorecard immediately before this call, while callers with captures are
    // given the same evaluator here so the finalizer cannot bypass evidence.
    if result.metadata.correction_acceptance.is_none() && captures.is_empty() && held_out.is_empty()
    {
        if let Some(failure) = initial_safety_budget_failure {
            return Err(failed(format!(
                "max_output_safety_attenuation_exceeded: {failure}; selection has no acceptance evidence"
            )));
        }
        record_output_safety_attenuation_budget(result, initial_safety_budget_checks);
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_selection".into(),
            status: StageStatus::Skipped,
            advisories: vec!["selection_without_acceptance_evidence_deferred".into()],
            checks: Vec::new(),
        });
        return Ok(());
    }
    if result.metadata.correction_acceptance.is_none() {
        if super::validation_scorecard::needs_native_routed_acceptance(result) {
            initialize_pending_native_acceptance(result, config, fs, dir)?;
        } else {
            super::validation_scorecard::attach_validation_scorecard(
                result,
                held_out,
                fs,
                roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
                config.optimizer.processing_mode.clone(),
            )?;
        }
    }
    if result.metadata.correction_acceptance.is_none() {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_selection".into(),
            status: StageStatus::Degraded,
            advisories: vec!["final_acceptance_evidence=insufficient_evidence".into()],
            checks: Vec::new(),
        });
        return Err(failed("final correction acceptance evidence unavailable"));
    }

    // A multi-branch physical replay needs a measured phase for every
    // branch. Magnitude-only driver CSVs still support the magnitude EQ and
    // export path, but they cannot prove coherent crossover summation or
    // source timing. Publish the structural baseline and report that limitation
    // explicitly instead of turning an evidence gap into a failed run (or
    // inventing zero phase).
    if seat_replay::has_unmeasured_multi_branch_phase(captures) {
        return publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "final_seat_phase_evidence_insufficient",
            Vec::new(),
        );
    }
    let original = result.clone();
    if let Some(capture) = diagnostics.as_deref_mut() {
        capture.write(
            "optimized-pre-finalization",
            serde_json::json!({
                "schema_version": 1,
                "event": "optimized-pre-finalization",
                "sample_rate_hz": fs,
                "config": diagnostic_config_value(config),
                "result": diagnostic_result_value(&original)?,
            }),
        );
        capture.optimized_result = capture.failure.is_none();
    }
    // Strength changes cannot supply missing physical measurements, coherent
    // phase, or artifact identities. Fail those evidence errors before doing
    // expensive FIR trials; an ordinary acoustic rejection still gets refined.
    let mut preflight = original.clone();
    if original.metadata.correction_acceptance.is_some()
        && let Err(
            error @ (AutoeqError::InvalidMeasurement { .. }
            | AutoeqError::InvalidConfiguration { .. }),
        ) = seat_replay::validate_candidate_final_seats(
            &mut preflight,
            &original,
            captures,
            held_out,
            config,
            fs,
            dir,
        )
    {
        if error
            .to_string()
            .contains("insufficient summation evidence")
            // Routed main/sub branches are not represented as grouped drivers
            // in captures, so the earlier grouped-driver phase check cannot
            // detect this case. Publish the same unverified baseline without
            // inventing phase or treating malformed configuration as evidence.
            || matches!(&error, AutoeqError::InvalidMeasurement { message }
                if message == "final-seat coherent replay needs phase for every physical branch")
        {
            return publish_baseline(
                result,
                captures,
                held_out,
                config,
                fs,
                dir,
                store,
                &error.to_string(),
                Vec::new(),
            );
        }
        return Err(error);
    }
    let mut best: Option<(f64, RoomOptimizationResult)> = None;
    // Accepted candidates retained for the opt-in protected preset scorer,
    // best configured-reference score first. Empty while the flag is off.
    let mut shortlist: Vec<(f64, RoomOptimizationResult)> = Vec::new();
    let mut trials = Vec::new();
    // The original and identity endpoints remain explicit. Intermediate trials
    // preserve structural routing, crossover, polarity and alignment controls.
    let strengths = [
        1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0625, 0.03125, 0.0,
    ];
    // Preserve the sampled strengths, and add the exact branchwise point at
    // the existing electrical backstop when the full correction exceeds it.
    // Acceptance still rechecks the emitted graph after topology recalibration.
    let electrical_boundary_strength = original
        .metadata
        .correction_acceptance
        .as_ref()
        .and_then(|report| report.runtime_policy.as_ref())
        .and_then(|policy| {
            let routes = original
                .metadata
                .bass_management
                .as_ref()
                .and_then(|bass| bass.routing_graph.as_ref())
                .map(|graph| graph.routes.as_slice());
            crate::delay_compile::correction_strength_for_electrical_ceiling(
                &original.channels,
                routes,
                policy.max_boost_db + 0.5,
                crate::delay_compile::applied_lfe_playback_gain_db(
                    original.metadata.bass_management.as_ref(),
                ),
            )
        })
        .filter(|strength| *strength > 0.0 && *strength < 1.0);
    let sub_roles: std::collections::BTreeSet<_> = original
        .channels
        .keys()
        .filter(|name| is_subwoofer_channel(config, name))
        .cloned()
        .collect();
    // Role-specific refinement is useful when a chain contains repeated
    // correction sections (the cumulative-overcorrection case). Expanding it
    // across every ordinary stereo/cinema run multiplies expensive final graph
    // replays without changing the already-valid full-strength result.
    let allow_role_refinement = !sub_roles.is_empty()
        && sub_roles.len() < original.channels.len()
        && original.channels.len() <= 3
        && has_repeated_eq_sections(&original)
        && !config
            .optimizer
            .excursion_protection
            .as_ref()
            .is_some_and(|protection| protection.enabled);
    let mut parameters: Vec<_> = strengths
        .into_iter()
        .flat_map(|strength| {
            [
                (strength, strength, "output", 0.0),
                (strength, strength, "common", 0.0),
                (strength, strength, "spectral", 0.0),
            ]
        })
        .collect();
    if let Some(boundary) = electrical_boundary_strength {
        parameters.extend([
            (boundary, boundary, "output", 0.0),
            (boundary, boundary, "common", 0.0),
            (boundary, boundary, "spectral", 0.0),
        ]);
    }
    // A main's correction and a shared sub array's correction affect different
    // acoustic branches. Reducing both together can destroy a useful bass
    // correction just to repair a main's target error or crossover rotation.
    if allow_role_refinement {
        for main_strength in strengths {
            for sub_strength in strengths {
                if main_strength != sub_strength {
                    for mode in ["output", "common", "spectral"] {
                        parameters.push((main_strength, sub_strength, mode, 0.0));
                    }
                }
            }
        }
    }
    let policy = &config.optimizer.finalization;
    if policy.physical_drive_weight > 0.0 && !policy.subwoofer_limiter {
        // Bounded search samples of the user's existing attenuation budget,
        // not new permission to lose acoustic output or audibility thresholds.
        // Include lower-drive alternatives even when every original is safe.
        for strength in strengths {
            for fraction in [1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0] {
                parameters.push((
                    strength,
                    strength,
                    "common",
                    policy.max_attenuation_db * fraction,
                ));
            }
        }
    }
    // Array-stage diagnostics can outlive a safety reversion. Joint control
    // trials must start from the realized, safety-rebuilt graph rather than
    // proposing coordinates against historical controls that will be removed.
    let joint_base = if config.optimizer.finalization.physical_drive_weight > 0.0 {
        let mut baseline = original.clone();
        rebuild(&mut baseline, config, held_out, fs, dir)
            .ok()
            .map(|()| baseline)
    } else {
        None
    };
    let joint_trials = joint_base
        .as_ref()
        .map(|baseline| joint_drive::proposals(baseline, config))
        .transpose()?
        .unwrap_or_default();
    let without_post_eq = without_common_post_eq(&original);
    let parameters: Vec<_> = parameters
        .into_iter()
        .map(|(main, sub, mode, cut)| (main, sub, mode, cut, None))
        .chain(
            joint_trials
                .iter()
                .enumerate()
                .map(|(index, _)| (1.0, 1.0, "output", 0.0, Some(index))),
        )
        .collect();
    let parameters: Vec<_> = parameters
        .iter()
        .copied()
        .map(|parameters| (parameters, false))
        .chain(without_post_eq.iter().flat_map(|_| {
            parameters
                .iter()
                .copied()
                .filter(|parameters| parameters.4.is_none())
                .map(|parameters| (parameters, true))
        }))
        .collect();
    // Exact duplicate trial parameters (e.g. an electrical-boundary
    // strength equal to a sampled strength, or zero drive-cut entries)
    // deterministically realize the same chain; evaluate each once,
    // keeping the first index for tie-breaking.
    let enumerated_parameters = parameters.len();
    let parameters = dedup_trial_parameters(parameters);
    let duplicate_parameters_removed = enumerated_parameters - parameters.len();
    if duplicate_parameters_removed > 0 {
        log::info!(
            "  Finalization: {enumerated_parameters} trial parameters enumerated, {duplicate_parameters_removed} exact duplicates removed"
        );
    }
    let configured_comparison =
        seat_replay::ConfiguredComparison::new(&original, captures, held_out, config, fs, dir);
    if let Some(capture) = diagnostics.as_deref_mut() {
        let reference = configured_comparison
            .fallback_graph()
            .and_then(|graph| diagnostic_result_value(&graph));
        let mut event = serde_json::json!({"schema_version": 1, "event": "configured-reference"});
        match reference {
            Ok(value) => event["result"] = value,
            Err(error) => event["unavailable"] = serde_json::json!(error.to_string()),
        }
        capture.write("configured-reference", event);
    }
    let evaluation_context = TrialEvaluationContext {
        configured_comparison: &configured_comparison,
        original: &original,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic_trial,
        joint_trials: &joint_trials,
        allow_role_refinement,
        has_post_eq_alternative: without_post_eq.is_some(),
    };
    let mut realized_chain_hashes: std::collections::HashSet<u64> = Default::default();
    let mut realized_chain_duplicates = 0usize;
    let started = std::time::Instant::now();
    let mut last_progress = started;
    log::info!(
        "Finalization: evaluating up to {} candidates, including with/without Post-EQ={}",
        parameters.len(),
        without_post_eq.is_some()
    );
    let mut precomputed = evaluate_trial_schedule(
        &evaluation_context,
        &parameters,
        &sub_roles,
        joint_base.as_ref(),
        without_post_eq.as_ref(),
        diagnostics,
    )?;
    for (index, &((strength, sub_strength, attenuation_mode, _, _), omit_post_eq)) in
        parameters.iter().enumerate()
    {
        if config.optimizer.finalization.subwoofer_limiter && attenuation_mode != "output" {
            continue;
        }
        // Keep warning-only measured runs visibly alive during lengthy searches.
        // At info level, report more frequently without flooding each trial.
        let info_enabled = log::log_enabled!(log::Level::Info);
        let interval = if info_enabled { 5 } else { 30 };
        if last_progress.elapsed().as_secs() >= interval {
            log::log!(
                if info_enabled {
                    log::Level::Info
                } else {
                    log::Level::Warn
                },
                "Finalization running: candidate {}/{}, elapsed {:.1}s, main strength={strength:.5}, sub strength={sub_strength:.5}, attenuation={attenuation_mode}, without Post-EQ={omit_post_eq}",
                index + 1,
                parameters.len(),
                started.elapsed().as_secs_f64()
            );
            last_progress = std::time::Instant::now();
        }
        let evaluation = precomputed.remove(&index);
        let Some(EvaluatedTrial {
            candidate,
            attempt,
            check,
            stop_after_trial: _,
        }) = evaluation
        else {
            continue;
        };
        trials.push(check);
        // Gate evidence for realized-chain caching: count accepted
        // trials whose realized channel plugins are exact duplicates
        // of an earlier accepted trial. Measurement only — every
        // trial is still evaluated until duplicates are proven common.
        if attempt.is_ok()
            && let Some(candidate) = &candidate
        {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut hasher = DefaultHasher::new();
            for (channel, chain) in &candidate.channels {
                channel.hash(&mut hasher);
                format!("{:?}", chain.plugins).hash(&mut hasher);
            }
            if !realized_chain_hashes.insert(hasher.finish()) {
                realized_chain_duplicates += 1;
            }
        }
        if policy.protected_preset_scoring
            && let Some(score) = attempt.as_ref().ok().copied()
            && let Some(candidate_ref) = &candidate
        {
            protected_scoring::push_shortlist(&mut shortlist, score, candidate_ref.clone());
        }
        if let Ok(score) = attempt
            && let Some(mut candidate) = candidate
            && best
                .as_ref()
                .is_none_or(|(previous, _)| score < *previous - 1e-9)
        {
            candidate.metadata.stage_outcomes.push(StageOutcome {
                stage: "final_correction_strength".into(),
                status: StageStatus::Applied,
                advisories: vec![
                    format!("selected_strength={strength}"),
                    format!("selected_sub_strength={sub_strength}"),
                    format!("selected_without_post_eq={omit_post_eq}"),
                    "attenuation_included_in_final_acoustic_acceptance".into(),
                ],
                checks: Vec::new(),
            });
            best = Some((score, candidate));
        }
    }
    log::info!(
        "Finalization: evaluated {} candidates in {:.1}s; passing candidate={}",
        trials.len(),
        started.elapsed().as_secs_f64(),
        best.is_some()
    );
    // Joint route-delay search inside the authoritative replay. EQ rotates
    // branch phase after topology selected its route delays, so when no
    // strength candidate passes, re-search the main route delay on the
    // full-strength graph and let the same configured replay, safety, and
    // EPA gates judge every offset. No gate is relaxed; offsets that fail
    // remain visible as rejected trials.
    if best.is_none() {
        for (strength, sub_strength) in
            [(1.0, 1.0), (1.0, 0.5), (1.0, 0.45), (1.0, 0.4), (0.5, 1.0)]
        {
            for offset_ms in [-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0] {
                if let Ok(mut shifted) = prepare_candidate(
                    &original,
                    (strength, sub_strength),
                    &sub_roles,
                    config,
                    held_out,
                    fs,
                    dir,
                    store,
                ) {
                    if shift_main_route_delays(&mut shifted.result, offset_ms).is_empty() {
                        continue;
                    }
                    let evaluation = evaluate_prepared_trial(
                        &evaluation_context,
                        &Ok(shifted),
                        ((strength, sub_strength, "output", 0.0, None), false),
                        None,
                    )?;
                    if let Some(mut evaluation) = evaluation {
                        evaluation.check.id =
                            format!("{}_route_delay_{:+.2}ms", evaluation.check.id, offset_ms);
                        let attempt = evaluation.attempt;
                        trials.push(evaluation.check);
                        if policy.protected_preset_scoring
                            && let Some(score) = attempt.as_ref().ok().copied()
                            && let Some(candidate_ref) = &evaluation.candidate
                        {
                            protected_scoring::push_shortlist(
                                &mut shortlist,
                                score,
                                candidate_ref.clone(),
                            );
                        }
                        if let Ok(score) = attempt
                            && let Some(mut candidate) = evaluation.candidate
                            && best
                                .as_ref()
                                .is_none_or(|(previous, _)| score < *previous - 1e-9)
                        {
                            candidate.metadata.stage_outcomes.push(StageOutcome {
                                stage: "final_correction_strength".into(),
                                status: StageStatus::Applied,
                                advisories: vec![
                                    format!("selected_strength={strength}"),
                                    format!("selected_sub_strength={sub_strength}"),
                                    format!("selected_route_delay_offset_ms={offset_ms:+.2}"),
                                    "attenuation_included_in_final_acoustic_acceptance".into(),
                                ],
                                checks: Vec::new(),
                            });
                            best = Some((score, candidate));
                        }
                    }
                }
            }
        }
    }
    if policy.protected_preset_scoring && !shortlist.is_empty() {
        protected_scoring::apply(
            &evaluation_context,
            &original,
            &mut best,
            std::mem::take(&mut shortlist),
            &mut trials,
        );
    }
    let Some((_, mut selected)) = best else {
        // A structural fallback can itself exceed the electrical limit. Keep
        // the original candidate failures visible even if no artifact is saved.
        for trial in trials.iter().filter(|trial| !trial.passed).take(3) {
            log::warn!(
                "Final correction candidate {} rejected: {}",
                trial.id,
                trial.diagnostic.as_deref().unwrap_or("no diagnostic")
            );
        }
        return publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "no_candidate_within_electrical_acoustic_limits",
            trials,
        );
    };
    // A joint-sub chain already carries an independently accepted array
    // optimization. Metric identity in finalization only means no further
    // correction was selected; it must not erase that array as if the
    // delivered graph were the correction-free structural baseline.
    let keeps_accepted_joint_array = selected
        .channels
        .values()
        .any(|chain| chain.joint_sub.is_some());
    if !keeps_accepted_joint_array
        && selected
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                report.decision == roomeq_model::CorrectionDecision::IdentityFallback
                    && is_identity_correction(&report.metrics)
                    && report.acoustic_quality.as_ref().is_some_and(|quality| {
                        !quality
                            .training
                            .configured_baseline
                            .as_ref()
                            .is_some_and(configured_reference_changed)
                            && !quality
                                .held_out
                                .as_ref()
                                .and_then(|partition| partition.configured_baseline.as_ref())
                                .is_some_and(configured_reference_changed)
                    })
            })
    {
        // A zero-strength trial can retain unity EQ/FIR kernels. Publish the
        // actual correction-free baseline, with freshly replayed safety,
        // instead of shipping those needless kernels as an identity result.
        // When the configured baseline already sits below every improvement
        // floor, no candidate could demonstrate meaningful improvement:
        // unchanged playback is then an approval, not a failed correction,
        // so the reason is kept as an advisory without the violation.
        // Approval also requires that the incoming graph proposed no
        // correction: discarding a proposed correction (for example one
        // reverted over electrical limits) must stay visible as a
        // violation instead of reading as an approved unchanged result.
        let discards_proposed_correction = result
            .channels
            .values()
            .any(|chain| !super::room_optimization_result::correction_stages(chain).is_empty());
        let approved_unchanged = !discards_proposed_correction
            && selected
                .metadata
                .correction_acceptance
                .as_ref()
                .is_some_and(|report| configured_baseline_below_improvement_floors(report, policy));
        let published = publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "no_candidate_with_meaningful_improvement",
            trials,
        );
        if approved_unchanged
            && published.is_ok()
            && let Some(report) = result.metadata.correction_acceptance.as_mut()
        {
            report
                .violations
                .retain(|violation| violation != "no_candidate_with_meaningful_improvement");
            report.refresh_outcome();
        }
        return published;
    }
    let mut selection_advisories = vec![
        format!(
            "finalization_candidates_enumerated={enumerated_parameters} duplicates_removed={duplicate_parameters_removed} realized_chain_duplicates={realized_chain_duplicates} evaluated={}",
            trials.len()
        ),
        "all_candidates_compared_against_fixed_structural_baseline".to_string(),
        "selection_score_basis=configured_routing_unprocessed_captures_v1".into(),
        format!(
            "benefit_floor_db={:.3}",
            policy.min_improvement_lower_bound_db
        ),
        format!(
            "primary_improvement_floor_db={:.3}",
            policy.min_primary_improvement_db
        ),
    ];
    if policy.protected_preset_scoring {
        selection_advisories.push("selection_score_basis=protected_preset_switch_v1".into());
    }
    if crate::topology::crossover_timing_refused(
        selected
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.optimization.as_ref()),
    ) {
        selection_advisories
            .push(crate::topology::CROSSOVER_CANCELLATION_UNASSESSED_ADVISORY.to_string());
    }
    selected.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Applied,
        advisories: selection_advisories,
        checks: trials,
    });
    canonicalize_common_driver_delays(&mut selected);
    *result = selected;
    Ok(())
}

/// Move delay common to every driver of a channel onto the channel chain.
///
/// An advance trial realizes relative timing by delaying the other
/// drivers, which leaves a delay component shared by the whole channel.
/// That common part is channel latency, not per-driver steering: moving
/// it to a plain chain delay keeps every driver's absolute timing (and
/// therefore every rendered response) unchanged while keeping per-driver
/// plugins in relative form.
fn canonicalize_common_driver_delays(result: &mut RoomOptimizationResult) {
    for chain in result.channels.values_mut() {
        let Some(drivers) = &mut chain.drivers else {
            continue;
        };
        if drivers.len() < 2 {
            continue;
        }
        let totals: Vec<f64> = drivers
            .iter()
            .map(|driver| {
                driver
                    .plugins
                    .iter()
                    .filter(|plugin| plugin.plugin_type == "delay")
                    .filter_map(|plugin| {
                        plugin
                            .parameters
                            .get("delay_ms")
                            .and_then(serde_json::Value::as_f64)
                            .filter(|value| value.is_finite() && *value >= 0.0)
                    })
                    .sum()
            })
            .collect();
        let common = totals.iter().copied().fold(f64::INFINITY, f64::min);
        if !common.is_finite() || common <= 1e-9 {
            continue;
        }
        for driver in drivers.iter_mut() {
            let mut remaining = common;
            driver.plugins.retain_mut(|plugin| {
                if plugin.plugin_type != "delay" || remaining <= 1e-9 {
                    return true;
                }
                let Some(delay) = plugin
                    .parameters
                    .get("delay_ms")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|value| value.is_finite() && *value >= 0.0)
                else {
                    return true;
                };
                let reduced = delay - remaining.min(delay);
                remaining -= remaining.min(delay);
                if reduced <= 1e-9 {
                    return false;
                }
                plugin.parameters["delay_ms"] = serde_json::json!(reduced);
                true
            });
        }
        chain
            .plugins
            .insert(0, roomeq_engine::output::create_delay_plugin(common));
        if chain.joint_sub.is_some() {
            roomeq_model::joint_sub_report::refresh_joint_sub_binding(chain);
        }
    }
}

struct TrialEvaluationContext<'a> {
    configured_comparison: &'a seat_replay::ConfiguredComparison<'a>,
    original: &'a RoomOptimizationResult,
    captures: &'a [seat_replay::Capture],
    held_out: &'a HashMap<String, Vec<Curve>>,
    config: &'a RoomConfig,
    fs: f64,
    dir: &'a Path,
    store: &'a dyn autoeq_artifacts::ArtifactStore,
    diagnostic_trial: Option<crate::pipeline::FinalizationDiagnosticTrial>,
    joint_trials: &'a [joint_drive::JointTrial],
    allow_role_refinement: bool,
    has_post_eq_alternative: bool,
}

type TrialParameters = ((f64, f64, &'static str, f64, Option<usize>), bool);

struct EvaluatedTrial {
    candidate: Option<RoomOptimizationResult>,
    attempt: Result<f64>,
    check: StageCheck,
    stop_after_trial: bool,
}

/// Visit coarse strengths before fine strengths, preserving every sampled point.
fn strength_search_level(strength: f64) -> usize {
    if strength == 1.0 {
        0
    } else if strength == 0.5 || strength == 0.0 {
        1
    } else if strength == 0.75 || strength == 0.25 {
        2
    } else if [0.875, 0.625, 0.375, 0.125].contains(&strength) {
        3
    } else {
        4
    }
}

fn trial_search_level(parameters: TrialParameters) -> (usize, usize) {
    let ((main, sub, _, _, joint), omit) = parameters;
    (
        usize::from(joint.is_some() || omit),
        strength_search_level(main).max(strength_search_level(sub)),
    )
}

/// Prepare one strength graph once and validate its attenuation alternatives.
fn evaluate_trial_group(
    context: &TrialEvaluationContext<'_>,
    group: &[(usize, TrialParameters)],
    sub_roles: &std::collections::BTreeSet<String>,
    joint_base: Option<&RoomOptimizationResult>,
    without_post_eq: Option<&RoomOptimizationResult>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<Vec<(usize, EvaluatedTrial)>> {
    let ((strength, sub_strength, _, _, joint_trial), omit_post_eq) = group[0].1;
    let joint_source = joint_trial
        .map(|index| context.joint_trials[index].apply(joint_base.expect("joint trial baseline")))
        .transpose()?;
    let source = joint_source.as_ref().unwrap_or_else(|| {
        if omit_post_eq {
            without_post_eq.expect("Post-EQ alternative")
        } else {
            context.original
        }
    });
    let prepared = prepare_candidate(
        source,
        (strength, sub_strength),
        sub_roles,
        context.config,
        context.held_out,
        context.fs,
        context.dir,
        context.store,
    )
    .map_err(|error| error.to_string());
    let mut evaluations = Vec::new();
    for &(index, parameters) in group {
        if let Some(evaluation) =
            evaluate_prepared_trial(context, &prepared, parameters, diagnostics.as_deref_mut())?
        {
            let stop = evaluation.attempt.is_ok() && evaluation.stop_after_trial;
            evaluations.push((index, evaluation));
            if stop {
                break;
            }
        }
    }
    Ok(evaluations)
}

/// Evaluate bounded parallel batches and reduce winners in original trial order.
fn evaluate_trial_schedule(
    context: &TrialEvaluationContext<'_>,
    parameters: &[TrialParameters],
    sub_roles: &std::collections::BTreeSet<String>,
    joint_base: Option<&RoomOptimizationResult>,
    without_post_eq: Option<&RoomOptimizationResult>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<std::collections::BTreeMap<usize, EvaluatedTrial>> {
    use rayon::prelude::*;
    let mut groups: Vec<Vec<(usize, TrialParameters)>> = Vec::new();
    for (index, &parameters) in parameters.iter().enumerate() {
        let ((main, sub, mode, _, joint), omit) = parameters;
        if context.config.optimizer.finalization.subwoofer_limiter && mode != "output" {
            continue;
        }
        let key = (main, sub, joint, omit);
        if let Some(group) = groups.last_mut()
            && let ((old_main, old_sub, _, _, old_joint), old_omit) = group[0].1
            && key == (old_main, old_sub, old_joint, old_omit)
        {
            group.push((index, parameters));
        } else {
            groups.push(vec![(index, parameters)]);
        }
    }
    groups.sort_by_key(|group| (trial_search_level(group[0].1), group[0].0));
    // Four strength groups bound active FIR/metadata memory; one group preserves the
    // inexpensive full-strength early exit before launching any extra work.
    const MAX_PARALLEL_GRAPHS: usize = 4;
    let width = std::thread::available_parallelism()
        .map_or(1, |width| width.get())
        .min(MAX_PARALLEL_GRAPHS);
    let mut evaluations: std::collections::BTreeMap<usize, EvaluatedTrial> =
        std::collections::BTreeMap::new();
    let mut winner: Option<(f64, usize)> = None;
    let mut next = 0;
    let mut last_progress = std::time::Instant::now();
    while next < groups.len() {
        let mut end = (next + if next == 0 { 1 } else { width }).min(groups.len());
        // Finish the current coarse level before starting a finer level.
        // This preserves the validated negligible-residual early exit.
        while end > next + 1
            && trial_search_level(groups[end - 1][0].1) != trial_search_level(groups[next][0].1)
        {
            end -= 1;
        }
        let batch: Vec<_> = if diagnostics.is_some() {
            groups[next..end]
                .iter()
                .map(|group| {
                    evaluate_trial_group(
                        context,
                        group,
                        sub_roles,
                        joint_base,
                        without_post_eq,
                        diagnostics.as_deref_mut(),
                    )
                })
                .collect()
        } else {
            groups[next..end]
                .par_iter()
                .map(|group| {
                    evaluate_trial_group(
                        context,
                        group,
                        sub_roles,
                        joint_base,
                        without_post_eq,
                        None,
                    )
                })
                .collect()
        };
        let mut stop = false;
        for group in batch {
            for (index, mut evaluation) in group? {
                stop |= evaluation.attempt.is_ok() && evaluation.stop_after_trial;
                let better = evaluation.attempt.as_ref().is_ok_and(|score| {
                    winner.is_none_or(|(previous, previous_index)| {
                        *score < previous - 1e-9
                            || ((*score - previous).abs() <= 1e-9 && index < previous_index)
                    })
                });
                if better {
                    if let Some((_, previous_index)) = winner {
                        evaluations
                            .get_mut(&previous_index)
                            .expect("previous winner")
                            .candidate = None;
                    }
                    winner = Some((
                        *evaluation.attempt.as_ref().expect("finite winning score"),
                        index,
                    ));
                } else {
                    // Keep every gate diagnostic, but only one complete winning
                    // graph between batches; retained IR metadata can be large.
                    evaluation.candidate = None;
                }
                evaluations.insert(index, evaluation);
            }
        }
        next = end;
        if last_progress.elapsed().as_secs() >= 30 {
            log::warn!(
                "Finalization running: completed {next}/{} strength groups",
                groups.len()
            );
            last_progress = std::time::Instant::now();
        }
        if stop {
            break;
        }
    }
    Ok(evaluations)
}

fn record_rejected_crossover_checks(
    failure_checks: &mut Vec<StageCheck>,
    cancellation: &[roomeq_model::CrossoverCancellationEvidence],
) {
    for splice in cancellation.iter().filter(|splice| !splice.accepted) {
        let tolerance = roomeq_model::CROSSOVER_CANCELLATION_TOLERANCE_DB;
        let absolute_limit = splice.limit_db + tolerance;
        failure_checks.push(StageCheck {
            id: format!("routed_crossover:{}", splice.source_channel),
            kind: StageCheckKind::Quality,
            passed: false,
            observed: Some(splice.final_db),
            limit: Some(absolute_limit),
            diagnostic: Some(serde_json::json!({
                "comparison": "at_most",
                "unit": "dB",
                "numeric_evidence_available": true,
                "signed_violation_margin": splice.final_db - absolute_limit,
                "cancellation": splice,
                "baseline_improvement_alternative": splice.improvement_db.map(|improvement| serde_json::json!({
                    "observed": improvement,
                    "limit": tolerance,
                    "comparison": "greater_than",
                    "signed_violation_margin": tolerance - improvement,
                })),
            }).to_string()),
        });
    }
}

/// Validate one delivered candidate without changing selection state.
fn evaluate_prepared_trial(
    context: &TrialEvaluationContext<'_>,
    prepared: &std::result::Result<PreparedCandidate, String>,
    parameters: TrialParameters,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<Option<EvaluatedTrial>> {
    let TrialEvaluationContext {
        configured_comparison,
        original,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic_trial,
        joint_trials,
        allow_role_refinement,
        has_post_eq_alternative,
    } = *context;
    let ((strength, sub_strength, attenuation_mode, drive_cut_db, joint_trial), omit_post_eq) =
        parameters;
    // With no required attenuation the three modes produce the same DSP.
    // Evaluate that candidate once, including its final level alignment.
    if attenuation_mode != "output"
        && drive_cut_db == 0.0
        && prepared.as_ref().is_ok_and(|value| {
            value
                .physical
                .values()
                .all(|value| value.attenuation_db == 0.0)
                && value.electrical.iter().all(|output| {
                    output.peak_dbfs.is_none_or(|peak| {
                        peak <= config.optimizer.finalization.output_ceiling_dbfs + 1e-6
                    })
                })
        })
    {
        return Ok(None);
    }
    let mut candidate = prepared
        .as_ref()
        .map(|value| value.result.clone())
        .unwrap_or_else(|_| original.clone());
    let diagnostic_strength = match diagnostic_trial {
        Some(crate::pipeline::FinalizationDiagnosticTrial::ZeroStrengthOutput) => Some(0.0),
        Some(crate::pipeline::FinalizationDiagnosticTrial::FullStrengthOutput) => Some(1.0),
        None => None,
    };
    let diagnostic_prefix = if diagnostic_strength == Some(1.0) {
        "full-strength-output"
    } else {
        "zero-strength-output"
    };
    let capture_target = diagnostics.is_some()
        && diagnostic_strength == Some(strength)
        && diagnostic_strength == Some(sub_strength)
        && attenuation_mode == "output"
        && drive_cut_db == 0.0
        && joint_trial.is_none()
        && !omit_post_eq;
    let trial_descriptor = capture_target.then(|| {
        serde_json::json!({
            "schema_version": 1,
            "trial": if diagnostic_strength == Some(1.0) { "full_strength_output" } else { "zero_strength_output" },
            "correction_strength": strength,
            "sub_correction_strength": sub_strength,
            "attenuation_mode": attenuation_mode,
            "drive_cut_db": drive_cut_db,
            "joint_trial_index": joint_trial,
            "omit_post_eq": omit_post_eq,
        })
    });
    if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
        capture.target_trial_descriptor = trial_descriptor.clone();
    }
    if capture_target
        && let Some(capture) = diagnostics.as_deref_mut()
        && let Ok(prepared) = &prepared
    {
        let graph_hashes = diagnostic_graph_hashes(&prepared.result)?;
        capture.write(
            &format!("{diagnostic_prefix}-prepared"),
            serde_json::json!({
                "schema_version": 1,
                "event": &format!("{diagnostic_prefix}-prepared"),
                "trial_descriptor": trial_descriptor.as_ref(),
                "serialized_dsp_graph_projection_sha256":
                    graph_hashes.serialized_projection_sha256,
                "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                "strength": strength,
                "sub_strength": sub_strength,
                "result": diagnostic_result_value(&prepared.result)?,
                "electrical": &prepared.electrical,
                    "physical_requirements": physical_requirements_value(&prepared.physical),
            }),
        );
        capture.prepared_candidate = capture.failure.is_none();
    }
    let mut stop_after_trial = false;
    let mut failure_checks = Vec::new();
    // Gate refresh may replace or remove stage entries, so a positional
    // boundary would skip new checks after the vector shrinks.
    let initial_stage_checks: Vec<_> = failed_stage_checks(&candidate).cloned().collect();
    let attempt = (|| -> Result<f64> {
        let policy = &config.optimizer.finalization;
        let before = &prepared
            .as_ref()
            .map_err(|error| failed(error.clone()))?
            .electrical;
        let protected = sub_output_limiter::protected_outputs(&candidate, policy)?;
        let before: Vec<_> = before
            .iter()
            .filter(|output| !protected.contains(&output.output))
            .cloned()
            .collect();
        let physical = &prepared
            .as_ref()
            .map_err(|error| failed(error.clone()))?
            .physical;
        let required =
            physical_drive::combined_attenuations(&before, physical, policy.output_ceiling_dbfs);
        log::debug!(
            "trial strength={strength:.5} sub={sub_strength:.5} mode={attenuation_mode} required_attenuation={required:?}"
        );
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            let graph_hashes = diagnostic_graph_hashes(&candidate)?;
            capture.write(
                &format!("{diagnostic_prefix}-required-attenuation"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-required-attenuation"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256":
                        graph_hashes.serialized_projection_sha256,
                    "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                    "electrical_before_protection": &before,
                    "physical_requirements": physical_requirements_value(physical),
                    "protected_outputs": &protected,
                    "required_attenuation_db_by_output": &required,
                    "output_ceiling_dbfs": policy.output_ceiling_dbfs,
                }),
            );
            capture.required_attenuation = capture.failure.is_none();
        }
        let attenuation = required.values().copied().fold(0.0_f64, f64::max) + drive_cut_db;
        let safety_gate = CorrectionSafetyGateContext {
            config,
            sample_rate: fs,
            smoothing_n: config.optimizer.smooth_n,
            evaluation_band: (config.optimizer.min_freq, config.optimizer.max_freq),
            sidecar_dir: dir,
            processing_mode: config.optimizer.processing_mode.clone(),
            group_delay_budget_ms: group_delay_budget_ms(config),
        };
        apply_trial_output_attenuation_and_safety_gate(
            &mut candidate,
            &required,
            physical.values().any(|value| value.attenuation_db > 0.0),
            attenuation_mode,
            attenuation,
            &safety_gate,
        )?;
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            let graph_hashes = diagnostic_graph_hashes(&candidate)?;
            capture.write(
                &format!("{diagnostic_prefix}-post-safety-pre-alignment"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-post-safety-pre-alignment"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256":
                        graph_hashes.serialized_projection_sha256,
                    "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                    "result": diagnostic_result_value(&candidate)?,
                    "required_attenuation_db_by_output": &required,
                }),
            );
            capture.post_safety_candidate = capture.failure.is_none();
        }
        // Strength and output attenuation can change role-pair levels.
        // Reapply the configured alignment to this complete candidate,
        // then verify electrical limits again with those gains included.
        let mut alignment_splices = Vec::new();
        let alignment = apply_final_channel_level_alignment_with_evidence(
            &mut candidate,
            config,
            fs,
            dir,
            &mut alignment_splices,
        );
        record_rejected_crossover_checks(&mut failure_checks, &alignment_splices);
        let alignment = alignment?;
        if alignment.checks.iter().any(|check| !check.passed) {
            return Err(failed("final candidate channel-level alignment failed"));
        }
        let alignment_diagnostic = capture_target.then(|| alignment.clone());
        candidate.metadata.stage_outcomes.retain(|stage| {
            stage.stage != "final_channel_level_alignment"
                && stage.stage != "channel_level_candidate_requires_final_refinement"
        });
        candidate.metadata.stage_outcomes.push(alignment);
        let safety_budget_checks = output_safety_attenuation_budget_checks(&candidate, config)?;
        if let Some(failure) = output_safety_attenuation_failure(&safety_budget_checks) {
            return Err(failed(format!(
                "max_output_safety_attenuation_exceeded: {failure}"
            )));
        }
        record_output_safety_attenuation_budget(&mut candidate, safety_budget_checks);
        if let Some(bass) = &candidate.metadata.bass_management
            && let Some(graph) = &bass.routing_graph
        {
            // Without calibrated main/sub timing the coherent splice
            // verdict is arbitrary: reconstruct without enforcement and
            // record the skipped assessment on selection instead of
            // rejecting corrections on luck.
            let timing_refused =
                crate::topology::crossover_timing_refused(bass.optimization.as_ref());
            let (curves, cancellation) = if timing_refused {
                (
                    crate::topology::reconstruct_deployed_source_curves_unenforced(
                        &candidate.channels,
                        &retained_fir_coeffs_by_channel(&candidate),
                        graph,
                        bass.optimization.as_ref(),
                        fs,
                        dir,
                    ),
                    Vec::new(),
                )
            } else {
                crate::topology::reconstruct_deployed_source_curves_with_evidence(
                    &candidate.channels,
                    &retained_fir_coeffs_by_channel(&candidate),
                    graph,
                    bass.optimization.as_ref(),
                    fs,
                    dir,
                )
            };
            record_rejected_crossover_checks(&mut failure_checks, &cancellation);
            candidate.deployed_source_curves = curves?;
            candidate
                .metadata
                .bass_management
                .as_mut()
                .unwrap()
                .crossover_cancellation = cancellation;
        }
        let outputs = crate::electrical_headroom::assess_final_graph(
            &candidate.to_dsp_chain_output(),
            fs,
            dir,
            policy,
        )?;
        let protected = sub_output_limiter::protected_outputs(&candidate, policy)?;
        let electrical_failures =
            rejected_electrical_outputs(&outputs, &protected, policy.output_ceiling_dbfs);
        if !electrical_failures.is_empty() {
            failure_checks.extend(electrical_failures);
            return Err(failed(
                "final electrical replay exceeds configured output ceiling",
            ));
        }
        let drive_utilization = verify_declared_physical_drive(&mut candidate, config, fs, dir)?;
        let post_alignment_hashes = capture_target
            .then(|| diagnostic_graph_hashes(&candidate))
            .transpose()?;
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            capture.target_trial_post_alignment_hashes = post_alignment_hashes.clone();
            let alignment_gains = candidate
                .channels
                .iter()
                .filter_map(|(name, chain)| {
                    let gains: Vec<_> = chain
                        .plugins
                        .iter()
                        .filter(|plugin| {
                            plugin
                                .parameters
                                .get("label")
                                .and_then(serde_json::Value::as_str)
                                == Some("final_channel_level_alignment")
                        })
                        .cloned()
                        .collect();
                    (!gains.is_empty()).then_some((name.clone(), gains))
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            capture.write(
                &format!("{diagnostic_prefix}-post-alignment"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-post-alignment"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256": post_alignment_hashes
                        .as_ref()
                        .map(|hashes| &hashes.serialized_projection_sha256),
                    "playback_graph_sha256": post_alignment_hashes
                        .as_ref()
                        .map(|hashes| &hashes.playback_projection_sha256),
                    "result": diagnostic_result_value(&candidate)?,
                    "alignment_outcome": alignment_diagnostic,
                    "tagged_alignment_plugins_by_channel": alignment_gains,
                    "electrical_outputs": &outputs,
                    "physical_drive_utilization": &drive_utilization,
                }),
            );
            capture.post_alignment_candidate = capture.failure.is_none();
        }
        // Do not reuse a pre-attenuation or representative-seat verdict.
        let seat_validation = if capture_target {
            let mut replay_trace = Vec::new();
            let validation = seat_replay::validate_candidate_final_seats_with_diagnostic_trace(
                &mut candidate,
                original,
                captures,
                held_out,
                config,
                fs,
                dir,
                &mut replay_trace,
            );
            if let Some(graph_hashes) = &post_alignment_hashes {
                for record in &mut replay_trace {
                    record.replayed_serialized_dsp_graph_projection_sha256 =
                        Some(graph_hashes.serialized_projection_sha256.clone());
                    record.replayed_playback_graph_sha256 =
                        Some(graph_hashes.playback_projection_sha256.clone());
                }
            }
            if let Some(capture) = diagnostics.as_deref_mut() {
                capture.write(
                    &format!("{diagnostic_prefix}-useful-output-replay"),
                    serde_json::json!({
                        "schema_version": 1,
                        "event": &format!("{diagnostic_prefix}-useful-output-replay"),
                        "trial_descriptor": trial_descriptor.as_ref(),
                        "replayed_serialized_dsp_graph_projection_sha256": post_alignment_hashes
                            .as_ref()
                            .map(|hashes| &hashes.serialized_projection_sha256),
                        "replayed_playback_graph_sha256": post_alignment_hashes
                            .as_ref()
                            .map(|hashes| &hashes.playback_projection_sha256),
                        "replay_records": replay_trace,
                        "validation_error": validation.as_ref().err().map(ToString::to_string),
                    }),
                );
                capture.useful_output_replay =
                    capture.failure.is_none() && !replay_trace.is_empty();
            }
            validation
        } else {
            seat_replay::validate_candidate_final_seats(
                &mut candidate,
                original,
                captures,
                held_out,
                config,
                fs,
                dir,
            )
        };
        if let Some(report) = candidate.metadata.correction_acceptance.as_ref() {
            failure_checks = roomeq_engine::quality::runtime_acceptance_failure_checks(report);
            if report
                .violations
                .iter()
                .any(|violation| violation == "unexplained_useful_output_loss")
                && let Some(quality) = report.acoustic_quality.as_ref()
            {
                for output in &quality.useful_output {
                    let subwoofer = output.logical_input.as_deref().is_some_and(|input| {
                        let key = config
                            .system
                            .as_ref()
                            .and_then(|system| system.speakers.get(input))
                            .map(String::as_str)
                            .unwrap_or(input);
                        is_subwoofer_channel(config, input)
                            || matches!(
                                config.speakers.get(key),
                                Some(
                                    SpeakerConfig::MultiSub(_)
                                        | SpeakerConfig::Dba(_)
                                        | SpeakerConfig::Cardioid(_)
                                )
                            )
                    });
                    let loss = output
                        .unexplained_loss_rms_db
                        .max(output.bass_unexplained_loss_rms_db.unwrap_or(0.0));
                    if !subwoofer && loss > policy.max_useful_output_loss_db {
                        failure_checks.push(failed_numeric_margin(
                            &format!(
                                "useful_output_{}_{}_seat_{}",
                                output.partition,
                                output.logical_input.as_deref().unwrap_or("unknown"),
                                output.seat_index
                            ),
                            loss,
                            policy.max_useful_output_loss_db,
                            MarginBoundary::Maximum,
                        ));
                    }
                }
            }
        }
        seat_validation?;
        configured_comparison.attach(&mut candidate);
        let configured_metrics = seat_replay::configured_selection_metrics(
            candidate
                .metadata
                .correction_acceptance
                .as_ref()
                .ok_or_else(|| failed("configured selection acceptance unavailable"))?,
        )
        .map_err(|error| failed(error.to_string()))?;
        let report = candidate
            .metadata
            .correction_acceptance
            .as_mut()
            .ok_or_else(|| failed("final correction acceptance unavailable"))?;
        super::validation_scorecard::align_report_metrics_to_scorecard(report);
        let accepted_via_safe_reversion = matches!(
            report.decision,
            roomeq_model::CorrectionDecision::RevertedStage
                | roomeq_model::CorrectionDecision::IdentityFallback
        );
        let only_reversion_history = report
            .violations
            .iter()
            .all(|violation| violation == "audibility_regression_reverted");
        if (!report.accepted && !accepted_via_safe_reversion)
            || (accepted_via_safe_reversion && !only_reversion_history)
        {
            return Err(failed(format!(
                "final correction policy rejected: {:?}",
                report.violations
            )));
        }
        // Passing vetoes is necessary but does not establish improvement.
        // A realized identity is unchanged; a nonidentity candidate must
        // improve the declared primary metric beyond the engineering
        // selection floor. This does not claim a listening threshold.
        // Joint array refinements are the exception: their purpose is the
        // physical-drive trade the candidate score already prices, and
        // their marginal acoustic effect can legitimately be small. They
        // are judged by the per-seat benefit floor below (every training
        // seat must still improve beyond uncertainty), never by the
        // identity loophole, and all regression budgets still apply.
        // A pure broadband level change (a drive-cut trial, safety
        // attenuation) reads as zero centered correction, but it is a
        // real playback change, not an identity: the configured
        // comparison's recorded post-reference gain proves it.
        let configured_unchanged = report.acoustic_quality.as_ref().is_some_and(|quality| {
            !quality
                .training
                .configured_baseline
                .as_ref()
                .is_some_and(configured_reference_changed)
                && !quality
                    .held_out
                    .as_ref()
                    .and_then(|partition| partition.configured_baseline.as_ref())
                    .is_some_and(configured_reference_changed)
        });
        let identity_candidate = joint_trial.is_none()
            && is_identity_correction(&report.metrics)
            && configured_unchanged;
        if !configured_metrics.training_improvement_db.is_finite()
            || configured_metrics.training_improvement_db
                <= policy.min_primary_improvement_db.max(1e-6)
        {
            if identity_candidate {
                report.accepted = false;
                report.decision = roomeq_model::CorrectionDecision::IdentityFallback;
                report.refresh_outcome();
            } else if joint_trial.is_some()
                && configured_metrics.training_improvement_db.is_finite()
            {
                // Defer to the per-seat benefit floor below.
            } else {
                failure_checks.push(failed_numeric_margin(
                    "primary_improvement_below_floor",
                    configured_metrics.training_improvement_db,
                    policy.min_primary_improvement_db.max(1e-6),
                    MarginBoundary::ExclusiveMinimum,
                ));
                return Err(failed(format!(
                    "configured whole-playback metric did not reach meaningful improvement: improvement_db={:.9}, minimum_improvement_db={:.9}, correction_rms_db={:.9}, max_abs_correction_db={:.9}",
                    configured_metrics.training_improvement_db,
                    policy.min_primary_improvement_db,
                    report.metrics.correction_rms_db,
                    report.metrics.max_abs_correction_db,
                )));
            }
        } else if accepted_via_safe_reversion {
            // The stage reversion is historical: this exact remaining DSP
            // has now passed electrical, crossover, alignment, every-seat,
            // output-preservation and primary-improvement checks. Keep the
            // reverted stages for diagnostics, not as a stale veto.
            report.accepted = true;
            report.decision = roomeq_model::CorrectionDecision::Accepted;
            report.violations.clear();
            report.refresh_outcome();
        }
        let quality = report
            .acoustic_quality
            .as_mut()
            .ok_or_else(|| failed("final acoustic evidence unavailable"))?;
        if quality.final_seats.is_empty() {
            return Err(failed("final physical-seat evidence unavailable"));
        }
        // WP5a benefit floor: every training seat of a non-identity
        // candidate must improve beyond measurement uncertainty, or the
        // candidate shows no demonstrated benefit and selection prefers
        // a simpler protected result. Identity candidates skip the
        // floor: with no correction applied there is nothing to
        // reject, and they flow through as the protected baseline.
        // Joint refinements never skip it: a centered metric can read a
        // level-changing array trim as zero correction, but the trim is
        // a real graph change that must demonstrate seat benefit.
        if joint_trial.is_some() || !is_identity_correction(&report.metrics) {
            let benefit = training_seats_show_benefit(
                &quality.final_seats,
                policy.min_improvement_lower_bound_db,
            );
            if benefit.is_err() {
                for seat in quality.final_seats.iter().filter(|seat| {
                    seat.partition == "training"
                        && seat
                            .improvement_lower_bound_db
                            .partial_cmp(&policy.min_improvement_lower_bound_db)
                            != Some(std::cmp::Ordering::Greater)
                }) {
                    failure_checks.push(failed_numeric_margin(
                        &format!(
                            "training_benefit_{}_seat_{}",
                            seat.logical_input, seat.seat_index
                        ),
                        seat.improvement_lower_bound_db,
                        policy.min_improvement_lower_bound_db,
                        MarginBoundary::ExclusiveMinimum,
                    ));
                }
            }
            benefit.map_err(failed)?;
        }
        let peak = outputs
            .iter()
            .filter_map(|output| output.peak_dbfs)
            .fold(f64::NEG_INFINITY, f64::max);
        quality.temporal.available_headroom_db = peak.is_finite().then_some(-peak);
        // Equal seat weighting, with actual delivered target errors; gain
        // preservation remains a hard constraint above, not a score offset.
        let score = configured_metrics.mean_post_db;
        if !score.is_finite() {
            return Err(failed("nonfinite final candidate score"));
        }
        let acoustic_score = score;
        let score = physical_drive::candidate_score(
            acoustic_score,
            drive_utilization,
            policy.physical_drive_weight,
        )
        .map_err(failed)?;
        candidate
            .metadata
            .stage_outcomes
            .retain(|stage| stage.stage != "final_candidate_objective");
        candidate.metadata.stage_outcomes.push(StageOutcome {
                stage: "final_candidate_objective".into(),
                status: StageStatus::Applied,
                checks: vec![StageCheck {
                    id: "delivered_candidate_score".into(),
                    kind: StageCheckKind::Quality,
                    passed: true,
                    observed: Some(score),
                    limit: None,
                    diagnostic: Some(serde_json::json!({
                        "mean_seat_target_error_db": acoustic_score,
                        "score_basis": "configured_routing_unprocessed_captures_v1",
                        "configured_training_improvement_db": configured_metrics.training_improvement_db,
                        "worst_declared_drive_utilization": drive_utilization,
                        "physical_drive_weight": policy.physical_drive_weight,
                        "scope": "historical selection-stage ranking; later pruning may change the graph; declared sampled steady-sine demand, not authenticated hardware capacity or perceptual benefit"
                    }).to_string()),
                }],
                advisories: vec!["all_electrical_physical_and_seat_constraints_remain_hard_gates".into()],
            });
        record_final_electrical_stage(
            &mut candidate,
            &outputs,
            policy,
            format!(
                "required_output_attenuation_db={attenuation:.9}; required_physical_attenuation_db={:.9}; mode={attenuation_mode}",
                physical
                    .values()
                    .map(|value| value.attenuation_db)
                    .fold(0.0_f64, f64::max)
            ),
        )?;
        crate::export::bind_final_convolution_artifacts(&mut candidate, dir, store, fs)?;
        refresh_final_reports(&mut candidate, config, fs, dir);
        let epa_checks = epa::assess(&mut candidate, config);
        if epa_checks.iter().any(|check| !check.passed) {
            failure_checks.extend(epa_checks.into_iter().filter(|check| !check.passed));
            return Err(failed(
                "delivered frozen EPA spectral error regressed or is unavailable",
            ));
        }
        sanity_check_result(&candidate)?;
        let intact_full_correction =
            strength == 1.0 && sub_strength == 1.0 && same_correction_kernels(original, &candidate);
        let all_seats_improved = candidate
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .is_some_and(|quality| {
                quality
                    .final_seats
                    .iter()
                    .all(|seat| seat.improvement_lower_bound_db > 1e-6)
            });
        let residual_is_negligible = candidate
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .is_some_and(|quality| {
                quality
                    .final_seats
                    .iter()
                    .map(|seat| seat.post_weighted_rms_db)
                    .sum::<f64>()
                    / quality.final_seats.len().max(1) as f64
                    <= 0.05
            });
        // An optional splice EQ must compete with its absence under the
        // same final electrical and native-seat checks, even if the first
        // complete candidate passes. Keep the existing shortcut otherwise.
        stop_after_trial = !has_post_eq_alternative
            && policy.physical_drive_weight == 0.0
            && ((intact_full_correction && (all_seats_improved || !allow_role_refinement))
                || residual_is_negligible);
        Ok(score)
    })();
    if attempt.is_err() {
        retain_failed_candidate_checks(&mut failure_checks, &candidate, &initial_stage_checks);
    }
    let trial_id = if let Some(index) = joint_trial {
        joint_trials[index].id()
    } else if drive_cut_db == 0.0 {
        format!("correction_strength_{strength:.5}_sub_{sub_strength:.5}_{attenuation_mode}")
    } else {
        format!(
            "correction_strength_{strength:.5}_sub_{sub_strength:.5}_{attenuation_mode}_drive_cut_{drive_cut_db:.5}"
        )
    };
    let check = StageCheck {
        id: if omit_post_eq {
            format!("{trial_id}_without_post_eq")
        } else {
            trial_id
        },
        // Rejected alternatives are diagnostic search outcomes. The
        // selected graph has separate enforced final safety evidence.
        kind: StageCheckKind::Quality,
        passed: attempt.is_ok(),
        observed: attempt.as_ref().ok().copied(),
        limit: None,
        diagnostic: attempt.as_ref().err().map(|error| {
            serde_json::json!({
                "reason": error.to_string(),
                "gate_checks": failure_checks,
            })
            .to_string()
        }),
    };
    Ok(Some(EvaluatedTrial {
        candidate: Some(candidate),
        attempt,
        check,
        stop_after_trial,
    }))
}

enum MarginBoundary {
    Maximum,
    ExclusiveMinimum,
}

fn failed_numeric_margin(
    id: &str,
    observed: f64,
    limit: f64,
    boundary: MarginBoundary,
) -> StageCheck {
    let observed = observed.is_finite().then_some(observed);
    let limit = limit.is_finite().then_some(limit);
    StageCheck {
        id: id.into(),
        kind: StageCheckKind::Quality,
        passed: false,
        observed,
        limit,
        diagnostic: Some(
            serde_json::json!({
            "comparison": match boundary {
                MarginBoundary::Maximum => "at_most",
                MarginBoundary::ExclusiveMinimum => "greater_than",
            },
                "unit": "dB",
            "signed_violation_margin": observed.zip(limit).map(|(value, limit)| match boundary {
                MarginBoundary::Maximum => value - limit,
                MarginBoundary::ExclusiveMinimum => limit - value,
            }),
                "numeric_evidence_available": observed.is_some() && limit.is_some(),
            })
            .to_string(),
        ),
    }
}

/// Keep prior correction as an alternative to the optional routed splice EQ.
fn without_common_post_eq(original: &RoomOptimizationResult) -> Option<RoomOptimizationResult> {
    original
        .metadata
        .bass_management
        .as_ref()?
        .routing_graph
        .as_ref()?;
    let mut candidate = original.clone();
    let mut changed = false;
    for (name, chain) in &mut candidate.channels {
        let before = chain.plugins.len();
        chain.plugins.retain(|plugin| {
            !(plugin.plugin_type == "eq"
                && plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("post_eq")
                && plugin
                    .parameters
                    .get("room_eq_stage")
                    .and_then(serde_json::Value::as_str)
                    == Some("pre_route"))
        });
        if chain.plugins.len() != before {
            changed = true;
            if let Some(channel) = candidate.channel_results.get_mut(name) {
                // Routed mains retain this pass in their biquad summary. The
                // preceding correction remains in its serialized plugins.
                channel.biquads.clear();
                // Evidence has no stage identity; retain it as history rather
                // than claim its complete parameter set is still emitted.
                for run in &mut channel.optimizer_evidence {
                    run.selected_for_output = false;
                }
            }
        }
    }
    changed.then_some(candidate)
}

/// Crossover residual plus responsible branches on a published baseline.
///
/// Collects per-role splice outcomes without aborting on the first
/// rejection: a bad raw splice explains why no correction strength could
/// succeed, while a clean one points at the seat/output violations instead.
/// Unrouted graphs yield no entries; refused coherent timing and structural
/// collection failures stay explicitly unassessed, never zero-filled.
fn baseline_crossover_residuals(
    baseline: &RoomOptimizationResult,
    fs: f64,
    dir: &Path,
) -> Vec<String> {
    let Some(bass) = baseline.metadata.bass_management.as_ref() else {
        return Vec::new();
    };
    let Some(graph) = bass.routing_graph.as_ref() else {
        return Vec::new();
    };
    if crate::topology::crossover_timing_refused(bass.optimization.as_ref()) {
        return vec!["crossover_residual_unassessed:coherent_timing_refused".to_string()];
    }
    match crate::topology::collect_routed_splice_outcomes(
        &baseline.channels,
        &retained_fir_coeffs_by_channel(baseline),
        graph,
        bass.optimization.as_ref(),
        fs,
        dir,
    ) {
        Ok((_, outcomes)) => outcomes
            .iter()
            .map(|outcome: &crate::topology::RoleSpliceOutcome| {
                let mut branches: Vec<String> = graph
                    .routes
                    .iter()
                    .filter(|route| route.source_channel == outcome.role)
                    .map(|route| format!("{}->{}", route.source_channel, route.destination))
                    .collect();
                branches.sort();
                branches.dedup();
                match &outcome.assessed {
                    Ok(evidence) => {
                        let baseline = evidence
                            .baseline_db
                            .map(|db| format!(":baseline_db={db:.3}"))
                            .unwrap_or_default();
                        let improvement = evidence
                            .improvement_db
                            .map(|db| format!(":improvement_db={db:.3}"))
                            .unwrap_or_default();
                        format!(
                            "crossover_residual:{}:underfill_db={:.3}:limit_db={:.3}:worst_hz={:.1}:reason={}{baseline}{improvement}:branches={}",
                            outcome.role,
                            evidence.final_db,
                            evidence.limit_db,
                            evidence.final_worst_frequency_hz,
                            evidence.reason,
                            branches.join("|"),
                        )
                    }
                    Err(error) => format!(
                        "crossover_residual:{}:unassessed:{error}:branches={}",
                        outcome.role,
                        branches.join("|"),
                    ),
                }
            })
            .collect(),
        Err(error) => vec![format!("crossover_residual_unassessed:{error}")],
    }
}

/// Require independent safety evidence before approving an attenuated baseline.
fn baseline_has_safety_evidence(report: &roomeq_model::CorrectionAcceptanceReport) -> bool {
    let (Some(policy), Some(score)) = (&report.runtime_policy, &report.acoustic_quality) else {
        return false;
    };
    // Match the runtime acceptance implementation tolerance. This does not
    // relax the independent sampled electrical output ceiling checked below.
    const IMPLEMENTATION_TOLERANCE_DB: f64 = 0.5;
    let temporal = &score.temporal;
    score.finite
        && score.max_boost_db.is_finite()
        && score.max_boost_db <= policy.max_boost_db + IMPLEMENTATION_TOLERANCE_DB
        && score.max_electrical_boost_db.is_some_and(|value| {
            value.is_finite() && value <= policy.max_boost_db + IMPLEMENTATION_TOLERANCE_DB
        })
        && temporal.available_headroom_db.is_some_and(|value| {
            value.is_finite()
                && value >= policy.min_available_headroom_db - IMPLEMENTATION_TOLERANCE_DB
        })
        && temporal
            .pre_ringing_audible_db
            .is_some_and(|value| value.is_finite() && value <= policy.max_pre_ringing_audible_db)
        && temporal.temporal_evidence_available
        && temporal
            .latency_ms
            .is_some_and(|value| value.is_finite() && value <= policy.max_latency_ms)
        && score
            .induced_group_delay_rms_ms
            .is_none_or(|value| value.is_finite() && value <= policy.max_induced_group_delay_rms_ms)
        && !report.violations.iter().any(|violation| {
            violation.contains("evidence_missing")
                || violation.contains("insufficient")
                || matches!(
                    violation.as_str(),
                    "acoustic_quality_non_finite"
                        | "max_boost_limit_exceeded"
                        | "headroom_limit_exceeded"
                        | "pre_ringing_limit_exceeded"
                        | "latency_limit_exceeded"
                        | "induced_group_delay_limit_exceeded"
                )
        })
}

fn reconcile_configured_fallback_outcome(
    result: &mut RoomOptimizationResult,
    configured_processing: Option<&serde_json::Value>,
    replay_passed: bool,
) -> Result<()> {
    let processing_changed = if let Some(reference) = configured_processing {
        crate::final_ledger::processing_snapshot(result).map_err(failed)? != *reference
    } else {
        false
    };
    let Some(report) = result.metadata.correction_acceptance.as_mut() else {
        return Ok(());
    };
    let residual_changed = report.acoustic_quality.as_ref().is_some_and(|quality| {
        std::iter::once(&quality.training)
            .chain(quality.held_out.as_ref())
            .any(|partition| {
                partition
                    .configured_baseline
                    .as_ref()
                    .is_some_and(configured_reference_changed)
            })
    });
    if (report.outcome == roomeq_model::RoomEqOutcome::Unchanged
        && (processing_changed || residual_changed))
        || (report.outcome == roomeq_model::RoomEqOutcome::SafeFallback && !replay_passed)
    {
        report.accepted = false;
        report.decision = if replay_passed && baseline_has_safety_evidence(report) {
            roomeq_model::CorrectionDecision::SafeFallback
        } else {
            roomeq_model::CorrectionDecision::Rejected
        };
        report
            .violations
            .push("configured_fallback_processing_changed".into());
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
    }
    Ok(())
}

/// Publish the exact correction-free graph used as the replay baseline.
/// Missing measurements remain an evidence limitation, with no accepted claim.
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_baseline(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
    reason: &str,
    trials: Vec<StageCheck>,
) -> Result<()> {
    let comparison =
        seat_replay::ConfiguredComparison::new(result, captures, held_out, config, fs, dir);
    let mut structural = result.clone();
    let structural_attempt = publish_baseline_with_alignment(
        &mut structural,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        reason,
        trials.clone(),
        true,
    );
    let mut configured = comparison.fallback_graph();
    let configured_processing = configured
        .as_ref()
        .ok()
        .map(crate::final_ledger::processing_snapshot)
        .transpose()
        .map_err(failed)?;
    let configured_attempt = configured
        .as_mut()
        .map_err(|error| error.to_string())
        .and_then(|candidate| {
            publish_baseline_with_alignment(
                candidate, captures, held_out, config, fs, dir, store, reason, trials, true,
            )
            .and_then(|replay_passed| {
                validate_configured_fallback_splices(candidate, config, fs, dir)
                    .map(|()| replay_passed)
            })
            .map_err(|error| error.to_string())
        });
    comparison.attach(&mut structural);
    reconcile_configured_fallback_outcome(
        &mut structural,
        configured_processing.as_ref(),
        matches!(&structural_attempt, Ok(true)),
    )?;
    if let Ok(candidate) = &mut configured {
        comparison.attach(candidate);
        reconcile_configured_fallback_outcome(
            candidate,
            configured_processing.as_ref(),
            matches!(&configured_attempt, Ok(true)),
        )?;
    }
    let structural_score = structural_attempt
        .as_ref()
        .ok()
        .and_then(|_| fallback_selection_score(&structural));
    let configured_score = configured_attempt
        .as_ref()
        .ok()
        .and_then(|_| configured.as_ref().ok().and_then(fallback_selection_score));
    // Missing comparison or safety evidence cannot promote a configured graph.
    // A qualified configured fallback can still rescue an unusable structural
    // graph; otherwise both candidates compete on the same frozen reference.
    let choose_configured = configured_attempt.is_ok()
        && configured_score.is_some_and(|score| {
            structural_attempt.is_err() || structural_score.is_none_or(|other| score + 1e-9 < other)
        });
    let check = StageCheck {
        id: "configured_fallback_competition".into(),
        kind: StageCheckKind::Quality,
        observed: configured_score,
        limit: structural_score,
        passed: choose_configured,
        diagnostic: Some(serde_json::json!({
            "score_basis": "configured_routing_unprocessed_captures_v1",
            "selected": if choose_configured { "configured_controls" } else { "optimized_structural_controls" },
            "structural_error": structural_attempt.as_ref().err().map(ToString::to_string),
            "configured_error": configured_attempt.err(),
            "structural_gate_checks": structural.metadata.correction_acceptance.as_ref()
                .map(roomeq_engine::quality::runtime_acceptance_failure_checks),
            "configured_gate_checks": configured.as_ref().ok().and_then(|candidate| candidate.metadata.correction_acceptance.as_ref())
                .map(roomeq_engine::quality::runtime_acceptance_failure_checks),
            "configured_splice_checks": configured.as_ref().ok().and_then(|candidate| candidate.metadata.stage_outcomes.iter().rev()
                .find(|stage| stage.stage == "configured_fallback_crossover_validation")).map(|stage| &stage.checks),
        }).to_string()),
    };
    let source_refusals: Vec<_> = if choose_configured {
        structural
            .metadata
            .stage_outcomes
            .iter()
            .filter(|stage| stage.stage == "final_correction_selection")
            .flat_map(|stage| &stage.advisories)
            .filter(|reason| reason.starts_with("baseline_quality_limit"))
            .map(|reason| format!("source_candidate=optimized_structural_controls; {reason}"))
            .collect()
    } else {
        Vec::new()
    };
    if choose_configured {
        *result = configured?;
    } else {
        structural_attempt?;
        *result = structural;
    }
    if let Some(stage) = result
        .metadata
        .stage_outcomes
        .iter_mut()
        .rev()
        .find(|stage| stage.stage == "final_correction_selection")
    {
        // The selected configured fallback must not erase the native refusal
        // of the structural candidate. Keep its explicit scope and budget.
        for refusal in source_refusals {
            if !stage.advisories.contains(&refusal) {
                stage.advisories.push(refusal);
            }
        }
        stage.checks.push(check);
        stage.advisories.push(format!(
            "fallback_controls={}",
            if choose_configured {
                "configured"
            } else {
                "optimized_structural"
            }
        ));
    }
    Ok(())
}

/// Check newly restored routing against the configured cancellation budget.
fn validate_configured_fallback_splices(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    let Some(bass) = result.metadata.bass_management.as_ref() else {
        return Ok(());
    };
    let Some(graph) = bass.routing_graph.as_ref() else {
        return Ok(());
    };
    let (_, outcomes) = crate::topology::collect_routed_splice_outcomes(
        &result.channels,
        &retained_fir_coeffs_by_channel(result),
        graph,
        bass.optimization.as_ref(),
        fs,
        dir,
    )?;
    let checks: Vec<_> = outcomes
        .into_iter()
        .map(|outcome| {
            let limit = config.optimizer.max_crossover_cancellation_db
                + roomeq_model::CROSSOVER_CANCELLATION_TOLERANCE_DB;
            let observed = outcome
                .assessed
                .as_ref()
                .ok()
                .map(|evidence| evidence.final_db);
            StageCheck {
                id: format!("configured_fallback_crossover:{}", outcome.role),
                kind: StageCheckKind::Quality,
                observed,
                limit: Some(limit),
                passed: observed.is_some_and(|value| value.is_finite() && value <= limit),
                diagnostic: Some(
                    serde_json::json!({
                        "comparison": "at_most", "unit": "dB",
                        "signed_violation_margin": observed.map(|value| value - limit),
                        "evidence": outcome.assessed,
                    })
                    .to_string(),
                ),
            }
        })
        .collect();
    let passed = !checks.is_empty() && checks.iter().all(|check| check.passed);
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "configured_fallback_crossover_validation".into(),
        status: if passed {
            StageStatus::Applied
        } else {
            StageStatus::Degraded
        },
        checks,
        advisories: Vec::new(),
    });
    if !passed {
        return Err(failed(
            "configured fallback crossover cancellation or evidence exceeds the declared budget",
        ));
    }
    Ok(())
}

/// Rank only complete, independently safe fallback evidence.
fn fallback_selection_score(result: &RoomOptimizationResult) -> Option<f64> {
    let report = result.metadata.correction_acceptance.as_ref()?;
    if report.decision == roomeq_model::CorrectionDecision::Rejected
        || !baseline_has_safety_evidence(report)
    {
        return None;
    }
    seat_replay::configured_selection_metrics(report)
        .ok()
        .map(|metrics| metrics.mean_post_db)
}

#[expect(
    clippy::too_many_arguments,
    reason = "One bounded retry preserves the established baseline publication inputs"
)]
fn publish_baseline_with_alignment(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
    reason: &str,
    mut trials: Vec<StageCheck>,
    allow_alignment: bool,
) -> Result<bool> {
    // Record exactly which correction stages the structural restore is
    // about to discard so the published fallback carries an explicit
    // reversion record instead of silently dropping them.
    let discarded_stages: Vec<String> = result
        .channels
        .iter()
        .flat_map(|(name, chain)| {
            let mut discarded = super::room_optimization_result::correction_stages(chain);
            let mut after = chain.clone();
            after
                .plugins
                .retain(|plugin| !super::room_optimization_result::is_baseline_correction(plugin));
            for stage in super::room_optimization_result::correction_stages(&after) {
                discarded.remove(&stage);
            }
            discarded
                .into_iter()
                .map(move |stage| format!("{name}:{}", stage.as_str()))
        })
        .collect();
    let mut baseline = result.clone();
    seat_replay::restore_structural_baseline(&mut baseline);
    if trials.iter().any(|trial| {
        trial
            .diagnostic
            .as_deref()
            .is_some_and(|reason| reason.contains("correlated-bass efficiency regressed"))
    }) {
        // EQ strength cannot repair mutually cancelling route controls. Restore
        // the fixed configured routes before judging/publishing the fallback.
        seat_replay::restore_configured_bass_routes(&mut baseline, config)?;
    }
    // The discarded correction and its derived trims no longer describe this
    // graph. Recompute the topology-owned trims from the structural candidate
    // before rebuilding playback or measuring levels. Never retain a
    // successful alignment report from a different candidate.
    crate::topology::recalibrate_post_dsp_levels(&mut baseline, config, fs, dir)?;
    refresh_responses(&mut baseline, fs, dir)?;
    let references = baseline
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (_, baseline_spread, baseline_band) =
        final_role_level_alignment_gains(config, &baseline.deployed_source_curves, &references);
    baseline
        .metadata
        .stage_outcomes
        .retain(|stage| stage.stage != "structural_baseline_channel_alignment_reference");
    baseline.metadata.stage_outcomes.push(StageOutcome {
        stage: "structural_baseline_channel_alignment_reference".into(),
        status: if baseline_spread.is_finite()
            && baseline_spread <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB
        {
            StageStatus::Applied
        } else {
            StageStatus::Degraded
        },
        checks: vec![StageCheck {
            id: "structural_baseline_channel_level_spread_db".into(),
            kind: StageCheckKind::Quality,
            observed: baseline_spread.is_finite().then_some(baseline_spread),
            limit: Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB),
            passed: baseline_spread.is_finite()
                && baseline_spread <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB,
            diagnostic: Some(
                serde_json::to_string(&[baseline_band.0, baseline_band.1])
                    .map_err(|error| failed(error.to_string()))?,
            ),
        }],
        advisories: vec!["existing_room_channel_imbalance_is_not_correction_improvement".into()],
    });
    // Alignment is a candidate operation. A rejected correction must not make
    // the structural fallback disappear merely because its own optional level
    // alignment cannot pass the acoustic checks. Try it on a copy so a failed
    // attempt cannot leave a partially modified fallback graph behind.
    // The seat verification below compares the delivered graph against the
    // pre-alignment structural graph, so freeze that reference first.
    let frozen_baseline = baseline.clone();
    let mut aligned = baseline.clone();
    let mut alignment_applied = false;
    let alignment = if !allow_alignment {
        StageOutcome {
            stage: "final_channel_level_alignment".into(),
            status: StageStatus::Skipped,
            checks: Vec::new(),
            advisories: vec!["optional_alignment_removed_after_acoustic_rejection".into()],
        }
    } else {
        match apply_final_channel_level_alignment(&mut aligned, config, fs, dir) {
            Ok(outcome) if outcome.checks.iter().all(|check| check.passed) => {
                alignment_applied = outcome.status == StageStatus::Applied;
                baseline = aligned;
                outcome
            }
            Ok(mut outcome) => {
                outcome.status = StageStatus::Degraded;
                outcome
                    .advisories
                    .push("structural_fallback_level_alignment_rejected".into());
                outcome
            }
            Err(error @ AutoeqError::OptimizationFailed { .. }) => StageOutcome {
                stage: "final_channel_level_alignment".into(),
                status: StageStatus::Degraded,
                advisories: vec![format!(
                    "structural_fallback_level_alignment_rejected: {error}"
                )],
                checks: Vec::new(),
            },
            Err(error) => return Err(error),
        }
    };
    baseline.metadata.stage_outcomes.retain(|stage| {
        stage.stage != "final_channel_level_alignment"
            && stage.stage != "channel_level_candidate_requires_final_refinement"
            && stage.stage != "final_candidate_objective"
    });
    baseline.metadata.stage_outcomes.push(alignment);
    let policy = &config.optimizer.finalization;
    sub_output_limiter::install(&mut baseline, config, fs)?;
    let outputs = crate::electrical_headroom::assess_final_graph(
        &baseline.to_dsp_chain_output(),
        fs,
        dir,
        policy,
    )?;
    let protected = sub_output_limiter::protected_outputs(&baseline, policy)?;
    let unprotected: Vec<_> = outputs
        .iter()
        .filter(|output| !protected.contains(&output.output))
        .cloned()
        .collect();
    let physical = physical_drive::requirements(&baseline, config, fs, dir)?;
    let required =
        physical_drive::combined_attenuations(&unprotected, &physical, policy.output_ceiling_dbfs);
    let attenuation = required.values().copied().fold(0.0_f64, f64::max);
    attenuation_budget::check(&baseline, config, &required, None, "structural baseline")?;
    if attenuation > 1e-6 || physical.values().any(|value| value.attenuation_db > 0.0) {
        // A bass-bus overload must not attenuate unrelated physical mains.
        // Recheck acoustic integration below rather than preserving it by
        // silently lowering every programme input to the worst output's level.
        install_output_attenuation_requirements(&mut baseline, &required)?;
    }
    verify_declared_physical_drive(&mut baseline, config, fs, dir)?;
    refresh_responses(&mut baseline, fs, dir)?;
    refresh_final_reports(&mut baseline, config, fs, dir);
    let safety_budget_checks = output_safety_attenuation_budget_checks(&baseline, config)?;
    let safety_budget_failure = output_safety_attenuation_failure(&safety_budget_checks);
    let safety_budget_exceeded =
        record_output_safety_attenuation_budget(&mut baseline, safety_budget_checks);
    let delivered_policy = baseline
        .metadata
        .correction_acceptance
        .as_ref()
        .and_then(|report| report.runtime_policy.clone())
        .map(|policy| room_optimization_result::policy_for_delivered_graph(&baseline, policy));
    if let Some(report) = baseline.metadata.correction_acceptance.as_mut() {
        report
            .reverted_stages
            .extend(discarded_stages.iter().cloned());
        report.reverted_stages.sort();
        report.reverted_stages.dedup();
        // Candidate evidence must never be attached to the delivered fallback.
        report.acoustic_quality = None;
        report.realization_quality = None;
        report.runtime_policy = delivered_policy;
        report.violations.clear();
        report.metrics.post_target_weighted_rms_db = report.metrics.pre_target_weighted_rms_db;
        report.metrics.improvement_db = 0.0;
        report.metrics.improvement_ratio = 0.0;
        report.metrics.correction_rms_db = 0.0;
        report.metrics.max_abs_correction_db = 0.0;
    }
    let replay = seat_replay::validate_candidate_final_seats(
        &mut baseline,
        &frozen_baseline,
        captures,
        held_out,
        config,
        fs,
        dir,
    );
    let baseline_replay_passed = replay.is_ok();
    if alignment_applied && matches!(&replay, Err(AutoeqError::OptimizationFailed { .. })) {
        let report = baseline.metadata.correction_acceptance.as_ref();
        let gate_checks = report
            .map(roomeq_engine::quality::runtime_acceptance_failure_checks)
            .unwrap_or_default();
        trials.push(StageCheck {
            id: "structural_baseline_optional_alignment_rejected".into(),
            kind: StageCheckKind::Quality,
            passed: false,
            observed: None,
            limit: None,
            diagnostic: Some(serde_json::json!({
                "reason": format!("optional alignment discarded; native replay rejected: {}", replay.as_ref().unwrap_err()),
                "gate_checks": gate_checks,
            }).to_string()),
        });
        return publish_baseline_with_alignment(
            result, captures, held_out, config, fs, dir, store, reason, trials, false,
        );
    }
    let mut advisories = vec![reason.to_string(), "structural_baseline_published".into()];
    if attenuation > 1e-6 {
        advisories.push(format!("baseline_safety_attenuation_db={attenuation:.6}"));
    }
    if safety_budget_exceeded {
        advisories.push("baseline_exceeds_output_safety_attenuation_budget".into());
    }
    if let Err(error) = replay {
        match error {
            AutoeqError::InvalidMeasurement { .. }
                if error.to_string().contains("insufficient")
                    || error.to_string().contains("phase")
                    || error.to_string().contains("no final-seat") =>
            {
                let evidence = format!("baseline_evidence_insufficient: {error}");
                if let Some(report) = baseline.metadata.correction_acceptance.as_mut() {
                    report.violations.push(evidence.clone());
                }
                advisories.push(evidence);
            }
            AutoeqError::OptimizationFailed { .. } => {
                // A pre-existing room defect is not a correction regression.
                advisories.push(format!("baseline_quality_limit: {error}"));
            }
            _ => return Err(error),
        }
    }
    advisories.extend(baseline_crossover_residuals(&baseline, fs, dir));
    if let Some(report) = baseline.metadata.correction_acceptance.as_mut() {
        report.accepted = false;
        let safe_fallback = !safety_budget_exceeded && baseline_has_safety_evidence(report);
        if let Some(failure) = safety_budget_failure {
            report
                .violations
                .push(format!("max_output_safety_attenuation_exceeded: {failure}"));
        }
        report.decision = if attenuation > 1e-6 || safety_budget_exceeded {
            if attenuation > 1e-6 {
                report
                    .violations
                    .push("baseline_requires_safety_attenuation".into());
            }
            if safety_budget_exceeded {
                report
                    .violations
                    .push("baseline_exceeds_output_safety_attenuation_budget".into());
            }
            if safe_fallback {
                roomeq_model::CorrectionDecision::SafeFallback
            } else {
                roomeq_model::CorrectionDecision::Rejected
            }
        } else if baseline_replay_passed
            && safe_fallback
            && report.acoustic_quality.as_ref().is_some_and(|score| {
                score.correction_rms_db.abs() > 1e-6
                    || score
                        .final_seats
                        .iter()
                        .any(|seat| seat.improvement_db.abs() > 1e-6)
                    || score
                        .training
                        .configured_baseline
                        .as_ref()
                        .is_some_and(configured_reference_changed)
                    || score
                        .held_out
                        .as_ref()
                        .and_then(|partition| partition.configured_baseline.as_ref())
                        .is_some_and(configured_reference_changed)
            })
        {
            // Optional structural alignment can change the delivered response
            // even without electrical safety attenuation. Every replay gate
            // passed, but this graph is not an unchanged identity result.
            report
                .violations
                .push("baseline_structural_alignment_changes_response".into());
            roomeq_model::CorrectionDecision::SafeFallback
        } else {
            roomeq_model::CorrectionDecision::IdentityFallback
        };
        report.violations.push(reason.to_string());
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
    }
    crate::export::bind_final_convolution_artifacts(&mut baseline, dir, store, fs)?;
    let outputs = crate::electrical_headroom::assess_final_graph(
        &baseline.to_dsp_chain_output(),
        fs,
        dir,
        policy,
    )?;
    let protected = sub_output_limiter::protected_outputs(&baseline, policy)?;
    if outputs
        .iter()
        .filter(|output| !protected.contains(&output.output))
        .any(|output| {
            output
                .peak_dbfs
                .is_some_and(|peak| peak > policy.output_ceiling_dbfs + 1e-6)
        })
    {
        return Err(failed(
            "structural fallback exceeds the electrical output ceiling",
        ));
    }
    record_final_electrical_stage(
        &mut baseline,
        &outputs,
        policy,
        format!(
            "required_output_attenuation_db={attenuation:.9}; required_physical_attenuation_db={:.9}; mode=structural_fallback",
            physical
                .values()
                .map(|value| value.attenuation_db)
                .fold(0.0_f64, f64::max)
        ),
    )?;
    sanity_check_result(&baseline)?;
    baseline.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Degraded,
        advisories,
        checks: trials,
    });
    // WP4a advisory on the published baseline too: the raw room's
    // correlated-bass behavior explains what correction had to work with.
    let mono_bass = seat_replay::correlated_bass_stage(&baseline, captures, config, fs, dir);
    baseline.metadata.stage_outcomes.push(mono_bass);
    *result = baseline;
    Ok(baseline_replay_passed)
}

fn sampled_physical_output_check(
    output: &roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak,
    ceiling_dbfs: f64,
) -> StageCheck {
    StageCheck {
        id: format!("sampled_physical_output:{}", output.output),
        kind: StageCheckKind::Safety,
        passed: output
            .peak_dbfs
            .is_none_or(|peak| peak <= ceiling_dbfs + 1e-6),
        observed: Some(output.peak_amplitude),
        limit: Some(10.0_f64.powf(ceiling_dbfs / 20.0)),
        diagnostic: Some(serde_json::to_string(output).expect("finite electrical evidence")),
    }
}

fn rejected_electrical_outputs(
    outputs: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak],
    protected: &std::collections::BTreeSet<String>,
    ceiling_dbfs: f64,
) -> Vec<StageCheck> {
    outputs
        .iter()
        .filter(|output| !protected.contains(&output.output))
        .filter(|output| {
            output
                .peak_dbfs
                .is_some_and(|peak| peak > ceiling_dbfs + 1e-6)
        })
        .map(|output| sampled_physical_output_check(output, ceiling_dbfs))
        .collect()
}

fn record_final_electrical_stage(
    result: &mut RoomOptimizationResult,
    outputs: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak],
    policy: &roomeq_model::FinalizationConfig,
    detail: String,
) -> Result<()> {
    let protected = sub_output_limiter::protected_outputs(result, policy)?;
    result
        .metadata
        .stage_outcomes
        .retain(|stage| stage.stage != "final_graph_sampled_electrical_headroom");
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_graph_sampled_electrical_headroom".into(),
        status: StageStatus::Applied,
        advisories: vec![
            "enforced_independently_phased_sinusoidal_input_peaks".into(),
            "sampled_sinusoidal_only_not_full_band_transient_or_native_certificate".into(),
            if protected.is_empty() { "protection=static_linear".into() } else {
                "protection=native_sub_output_limiter; acoustic_curves=small_signal; sample_peak_only; limiter_must_not_be_bypassed".into()
            },
            detail,
        ],
        checks: outputs
            .iter()
            .map(|output| if protected.contains(&output.output) {
                StageCheck {
                    id: format!("runtime_limiter_physical_output:{}", output.output),
                    kind: StageCheckKind::Safety,
                    passed: true,
                    observed: Some(10.0_f64.powf(policy.output_ceiling_dbfs.min(-1.0) / 20.0)),
                    limit: Some(10.0_f64.powf(policy.output_ceiling_dbfs / 20.0)),
                    diagnostic: Some(serde_json::json!({
                        "protection": "native_runtime_sample_peak_limiter",
                        "linearized_pre_limiter": output,
                        "threshold_dbfs": policy.output_ceiling_dbfs.min(-1.0),
                        "lookahead_ms": roomeq_engine::runtime_limiter::LOOKAHEAD_MS,
                        "acoustic_response": "small_signal_only"
                    }).to_string()),
                }
            } else { sampled_physical_output_check(output, policy.output_ceiling_dbfs) })
            .collect(),
    });
    Ok(())
}

/// Shift every main route delay by `offset_ms`, keeping the routing graph,
/// the serialized delay plugins, and the reported per-source delays in
/// agreement. Delays clamp at zero; the effective per-source shift is what
/// lands in each representation. Returns the sources actually shifted.
fn shift_main_route_delays(result: &mut RoomOptimizationResult, offset_ms: f64) -> Vec<String> {
    if !offset_ms.is_finite() || offset_ms == 0.0 {
        return Vec::new();
    }
    let mut effective: Vec<(String, f64)> = Vec::new();
    if let Some(bass) = result.metadata.bass_management.as_mut() {
        if let Some(graph) = bass.routing_graph.as_mut() {
            for route in &mut graph.routes {
                if route.route_kind != "main_highpass_to_self" {
                    continue;
                }
                let shifted = (route.delay_ms + offset_ms).max(0.0);
                let delta = shifted - route.delay_ms;
                if delta != 0.0 {
                    route.delay_ms = shifted;
                    effective.push((route.source_channel.clone(), delta));
                }
            }
        }
        if let Some(optimization) = bass.optimization.as_mut() {
            for source in &mut optimization.source_results {
                if let Some((_, delta)) = effective
                    .iter()
                    .find(|(channel, _)| channel == &source.source_channel)
                {
                    source.main_delay_ms = (source.main_delay_ms + delta).max(0.0);
                }
            }
            let shifted_groups: Vec<String> = effective
                .iter()
                .filter_map(|(channel, _)| {
                    optimization
                        .source_results
                        .iter()
                        .find(|source| &source.source_channel == channel)
                        .map(|source| source.group_id.clone())
                })
                .collect();
            for group in &mut optimization.group_results {
                if shifted_groups.contains(&group.group_id) {
                    group.main_delay_ms = (group.main_delay_ms + offset_ms).max(0.0);
                }
            }
        }
    }
    for (channel, delta) in &effective {
        if let Some(chain) = result.channels.get_mut(channel) {
            let mut found = false;
            for plugin in &mut chain.plugins {
                if plugin.plugin_type == "delay"
                    && plugin.parameters["room_eq_stage"] == "route_owned"
                    && let Some(value) = plugin.parameters.get_mut("delay_ms")
                {
                    *value = serde_json::json!((value.as_f64().unwrap_or(0.0) + delta).max(0.0));
                    found = true;
                }
            }
            if !found && *delta > 0.0 {
                let mut plugin = roomeq_engine::output::create_delay_plugin(*delta);
                plugin.parameters["room_eq_stage"] = serde_json::json!("route_owned");
                chain.plugins.push(plugin);
            }
        }
    }
    effective.into_iter().map(|(channel, _)| channel).collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "Candidate rebuild keeps policy, validation curves and artifact IO explicit"
)]
fn prepare_candidate(
    original: &RoomOptimizationResult,
    strengths: (f64, f64),
    sub_roles: &std::collections::BTreeSet<String>,
    config: &RoomConfig,
    validation: &HashMap<String, Vec<Curve>>,
    fs: f64,
    dir: &Path,
    store: &dyn autoeq_artifacts::ArtifactStore,
) -> Result<PreparedCandidate> {
    let mut result = original.clone();
    if strengths.0 < 1.0 || strengths.1 < 1.0 {
        scale_correction(
            &mut result,
            strengths,
            sub_roles,
            fs,
            dir,
            &config.optimizer.processing_mode,
            store,
        )?;
    }
    crate::topology::recalibrate_post_dsp_levels(&mut result, config, fs, dir)?;
    rebuild(&mut result, config, validation, fs, dir)?;
    sub_output_limiter::install(&mut result, config, fs)?;
    refresh_responses(&mut result, fs, dir)?;
    let electrical = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        fs,
        dir,
        &config.optimizer.finalization,
    )?;
    let physical = physical_drive::requirements(&result, config, fs, dir)?;
    Ok(PreparedCandidate {
        result,
        electrical,
        physical,
    })
}

pub(super) fn same_correction_kernels(
    before: &RoomOptimizationResult,
    after: &RoomOptimizationResult,
) -> bool {
    let fingerprint = |result: &RoomOptimizationResult| {
        let mut kernels = std::collections::BTreeMap::new();
        for (name, chain) in &result.channels {
            let keep = |plugin: &&PluginConfigWrapper| {
                plugin.plugin_type != "limiter"
                    && plugin.parameters["label"].as_str() != Some("room_eq_limiter_latency")
                    && plugin
                        .parameters
                        .get("room_eq_correction_gain")
                        .and_then(|value| value.as_bool())
                        != Some(true)
                    && plugin
                        .parameters
                        .get("label")
                        .and_then(|value| value.as_str())
                        != Some("final_channel_level_alignment")
            };
            kernels.insert(
                (name.clone(), None),
                serde_json::to_value(chain.plugins.iter().filter(keep).collect::<Vec<_>>())
                    .unwrap(),
            );
            if let Some(drivers) = &chain.drivers {
                for driver in drivers {
                    kernels.insert(
                        (name.clone(), Some((driver.name.clone(), driver.index))),
                        serde_json::to_value(
                            driver.plugins.iter().filter(keep).collect::<Vec<_>>(),
                        )
                        .unwrap(),
                    );
                }
            }
        }
        kernels
    };
    fingerprint(before) == fingerprint(after)
}

fn has_repeated_eq_sections(result: &RoomOptimizationResult) -> bool {
    fn inspect(
        plugins: &[PluginConfigWrapper],
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        plugins
            .iter()
            .filter(|plugin| plugin.plugin_type == "eq")
            .flat_map(|plugin| {
                plugin
                    .parameters
                    .get("filters")
                    .and_then(|filters| filters.as_array())
                    .into_iter()
                    .flatten()
            })
            .any(|filter| !seen.insert(serde_json::to_string(filter).unwrap()))
    }
    for chain in result.channels.values() {
        // Identical EQ on parallel outputs is not repeated processing on a
        // signal path. Only serial channel/driver sections can accumulate it.
        let mut seen = std::collections::HashSet::new();
        if inspect(&chain.plugins, &mut seen) {
            return true;
        }
        if let Some(drivers) = &chain.drivers
            && drivers
                .iter()
                .any(|driver| inspect(&driver.plugins, &mut seen.clone()))
        {
            return true;
        }
    }
    false
}

fn refresh_responses(result: &mut RoomOptimizationResult, fs: f64, dir: &Path) -> Result<()> {
    let configured_carriers = result
        .metadata
        .stage_outcomes
        .iter()
        .any(|stage| stage.stage == "configured_fallback_carriers");
    for (name, channel) in &mut result.channel_results {
        let chain = result
            .channels
            .get_mut(name)
            .ok_or_else(|| failed("missing final channel"))?;
        // A configured fallback owns fresh aggregate playback carriers. Its
        // original conditioned measurement and preparation receipt stay intact.
        let input = if configured_carriers {
            chain
                .initial_curve
                .clone()
                .map(Curve::from)
                .ok_or_else(|| failed("configured fallback playback carrier unavailable"))?
        } else {
            channel.initial_curve.clone()
        };
        let realized =
            room_optimization_result::apply_logical_channel_chain(chain, &input, fs, dir)?;
        channel.final_curve = realized.clone();
        // Publish the exact input used by this realization. The old display
        // curve can be extrapolated to a wider grid and carry normalization
        // metadata that no longer describes the rebuilt, unnormalized output.
        chain.initial_curve = Some((&input).into());
        chain.final_curve = Some((&realized).into());
        chain.eq_response = Some(roomeq_engine::output::compute_eq_response(
            &(&input).into(),
            &(&realized).into(),
        ));
        // Keep the optimizer's filter metadata synchronized with the
        // serialized chain; safety reversion already clears it explicitly.
    }
    if let Some(bass) = &result.metadata.bass_management
        && let Some(graph) = &bass.routing_graph
    {
        result.deployed_source_curves =
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &retained_fir_coeffs_by_channel(result),
                graph,
                bass.optimization.as_ref(),
                fs,
                dir,
            )?;
    } else if result.deployed_source_curves.is_empty()
        && result
            .channels
            .values()
            .any(|chain| chain.drivers.is_some())
    {
        // Generic driver groups use an empty deployed map to signal that their
        // reported aggregate owns final level validation (see
        // refresh_non_routed_deployed_source_curves); keep the sentinel.
    } else {
        // Non-routed sources are their channel curves. Publish the
        // just-replayed finals so later alignment and verification read
        // realized playback, not a pre-attenuation cache: per-output
        // headroom gains installed after an earlier alignment would
        // otherwise stay invisible to the final level check.
        result.deployed_source_curves = result
            .channel_results
            .iter()
            .map(|(name, channel)| (name.clone(), channel.final_curve.clone()))
            .collect();
    }
    Ok(())
}

pub(super) fn rebuild(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    validation: &HashMap<String, Vec<Curve>>,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    if super::validation_scorecard::needs_native_routed_acceptance(result)
        && let Some(report) = result.metadata.correction_acceptance.as_ref()
        && !report.violations.is_empty()
    {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "previous_graph_acceptance_history".into(),
            status: StageStatus::Skipped,
            advisories: report.violations.clone(),
            checks: Vec::new(),
        });
    }
    refresh_responses(result, fs, dir)?;
    // This also refreshes temporal IR evidence for the safety gate below.
    // Repeating it before any graph mutation replays the same chain twice.
    refresh_final_reports(result, config, fs, dir);
    let temporal_before_gate = temporal_replay_inputs(result);
    let safety_gate = CorrectionSafetyGateContext {
        config,
        sample_rate: fs,
        smoothing_n: config.optimizer.smooth_n,
        evaluation_band: (config.optimizer.min_freq, config.optimizer.max_freq),
        sidecar_dir: dir,
        processing_mode: config.optimizer.processing_mode.clone(),
        group_delay_budget_ms: group_delay_budget_ms(config),
    };
    apply_safety_gate_with_level_recalibration(result, &safety_gate)?;
    refresh_responses(result, fs, dir)?;
    // The safety gate does not rewrite sidecars. Reuse the just-built evidence
    // only when the full channels, source curves, and retained FIRs agree.
    if temporal_before_gate != temporal_replay_inputs(result) {
        refresh_temporal_ir_evidence(result, config, fs, dir);
    }
    // Runtime safety evaluates the deployed graph and may revert unsafe
    // stages. Rebuild the canonical before/after scorecard afterwards so
    // serialized scalar metrics and the detailed scorecard describe the
    // same realized graph. Runtime evidence remains available on the report
    // for diagnostics, but it must not replace the shared evaluator.
    if !validation.is_empty() {
        super::validation_scorecard::attach_validation_scorecard(
            result,
            validation,
            fs,
            roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
            config.optimizer.processing_mode.clone(),
        )?;
    }
    if super::validation_scorecard::needs_native_routed_acceptance(result) {
        super::validation_scorecard::defer_native_routed_acceptance(result);
    } else {
        preserve_safety_reversion_decision(result);
    }
    Ok(())
}

fn configured_acceptance_graph(value: &RoomOptimizationResult) -> serde_json::Value {
    serde_json::to_value((
        &value.channels,
        value.to_dsp_chain_output().global_plugins,
        &value.metadata.bass_management,
        &value.metadata.ctc,
        &value.deployed_source_curves,
        retained_fir_coeffs_by_channel(value),
    ))
    .expect("serializable deployed graph")
}

/// Initialize refinement evidence without changing or accepting the candidate graph.
pub(super) fn initialize_pending_native_acceptance(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    let (quality, realization, policy) = room_optimization_result::runtime_acceptance_evidence(
        result,
        fs,
        config.optimizer.smooth_n,
        (config.optimizer.min_freq, config.optimizer.max_freq),
        dir,
        config.optimizer.processing_mode.clone(),
        group_delay_budget_ms(config),
    )
    .ok_or_else(|| failed("initial native acceptance evidence unavailable"))?;
    let training = &quality.training;
    let metrics = roomeq_model::CorrectionMetricSummary {
        auditory_frequency_measure: autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION.into(),
        pre_target_weighted_rms_db: training.pre_weighted_rms_median_db,
        post_target_weighted_rms_db: training.post_weighted_rms_median_db,
        improvement_db: training.improvement_median_db,
        improvement_ratio: if training.pre_weighted_rms_median_db.abs() > 1e-9 {
            training.improvement_median_db / training.pre_weighted_rms_median_db.abs()
        } else {
            0.0
        },
        post_p95_abs_residual_db: training.post_p95_abs_residual_db,
        post_worst_abs_residual_db: training.post_worst_abs_residual_db,
        correction_rms_db: quality.correction_rms_db,
        max_abs_correction_db: quality.max_boost_db.abs().max(quality.max_cut_db.abs()),
    };
    // The raw candidate may still need rollback or strength refinement. Only
    // final native seat replay may certify it; its immutable-graph guard must
    // not prevent refinement from starting.
    result.metadata.correction_acceptance = Some(roomeq_model::CorrectionAcceptanceReport {
        policy: roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
        runtime_policy: Some(policy),
        decision: roomeq_model::CorrectionDecision::Rejected,
        accepted: false,
        outcome: roomeq_model::RoomEqOutcome::InsufficientEvidence,
        metrics,
        violations: Vec::new(),
        realized_processing: None,
        processing_fallback: None,
        observations: Vec::new(),
        reverted_stages: Vec::new(),
        acoustic_quality: None,
        realization_quality: Some(realization),
    });
    super::validation_scorecard::defer_native_routed_acceptance(result);
    Ok(())
}

pub(super) fn refresh_configured_native_acceptance(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    let previous = result.metadata.correction_acceptance.clone();
    let before = configured_acceptance_graph(result);
    let mut replay = result.clone();
    replay.metadata.correction_acceptance = None;
    room_optimization_result::apply_final_correction_safety_gate(
        &mut replay,
        fs,
        config.optimizer.smooth_n,
        (config.optimizer.min_freq, config.optimizer.max_freq),
        dir,
        config.optimizer.processing_mode.clone(),
        group_delay_budget_ms(config),
    );
    let after = configured_acceptance_graph(&replay);
    if after != before {
        let changed_channels: Vec<_> = before[0]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, chain)| {
                let fields: Vec<_> = chain
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(field, value)| after[0][name][field] != **value)
                    .map(|(field, _)| field.as_str())
                    .collect();
                (!fields.is_empty()).then_some((name, fields))
            })
            .collect();
        return Err(failed(format!(
            "fresh configured acceptance would change the candidate graph: channels={changed_channels:?}; routing_changed={}; sources_changed={}; coefficients_changed={}",
            before[2] != after[2],
            before[4] != after[4],
            before[5] != after[5]
        )));
    }
    let mut report = replay
        .metadata
        .correction_acceptance
        .ok_or_else(|| failed("fresh configured native acceptance evidence unavailable"))?;
    if let Some(previous) = previous {
        if let Some(policy) = previous.runtime_policy {
            let policy = room_optimization_result::policy_for_delivered_graph(result, policy);
            let quality = report
                .acoustic_quality
                .clone()
                .ok_or_else(|| failed("fresh preserved-policy acoustic evidence unavailable"))?;
            let realization = report
                .realization_quality
                .clone()
                .ok_or_else(|| failed("fresh preserved-policy realization evidence unavailable"))?;
            roomeq_quality::enforce_runtime_acceptance_evidence(
                &mut report,
                quality,
                realization,
                policy,
            )
            .map_err(failed)?;
        }
        if !previous.violations.is_empty() {
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "previous_graph_acceptance_history".into(),
                status: StageStatus::Skipped,
                advisories: previous.violations,
                checks: Vec::new(),
            });
        }
    }
    result.metadata.correction_acceptance = Some(report);
    Ok(())
}

fn temporal_replay_inputs(result: &RoomOptimizationResult) -> serde_json::Value {
    let sources: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name, (&channel.initial_curve, &channel.fir_coeffs)))
        .collect();
    serde_json::to_value((&result.channels, sources)).expect("serializable temporal replay inputs")
}

fn preserve_safety_reversion_decision(result: &mut RoomOptimizationResult) {
    let reverted: Vec<_> = result
        .metadata
        .stage_outcomes
        .iter()
        .filter(|stage| {
            stage.stage.starts_with("final_correction_safety_")
                && matches!(stage.status, StageStatus::Degraded)
        })
        .map(|stage| stage.stage.clone())
        .collect();
    if reverted.is_empty() {
        return;
    }
    if let Some(report) = result.metadata.correction_acceptance.as_mut() {
        report.accepted = false;
        if matches!(report.decision, roomeq_model::CorrectionDecision::Accepted) {
            report.decision = roomeq_model::CorrectionDecision::RevertedStage;
        }
        report
            .violations
            .push("audibility_regression_reverted".to_string());
        report.reverted_stages.extend(reverted);
        report.violations.sort();
        report.violations.dedup();
        report.reverted_stages.sort();
        report.reverted_stages.dedup();
        report.refresh_outcome();
    }
}

/// Fit a conservative cut-only common electrical correction. Applying the same
/// transfer before all branches of each logical input preserves its splice.
/// The section-gain sum is an upper bound on the added attenuation, not a claim
/// about total output headroom: the full graph is replayed after every section.
fn install_spectral_attenuation(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    use math_audio_iir_fir::BiquadFilterType;
    if !matches!(
        config.optimizer.processing_mode,
        ProcessingMode::LowLatency | ProcessingMode::MixedPhase | ProcessingMode::Hybrid
    ) {
        return Err(failed(
            "PEQ headroom refinement requires an IIR or Hybrid processing mode",
        ));
    }
    // This is a shared cut-only safety transfer, installed before every
    // branch of a logical input. Hybrid permits it outside its bass EQ band
    // because all branches receive identical magnitude and phase; full seat,
    // pre-ringing, group-delay and headroom validation still gate the trial.
    let policy = &config.optimizer.finalization;
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref());
    let inputs: Vec<_> = routed
        .map(|graph| graph.input_channels.clone())
        .unwrap_or_else(|| result.channels.keys().cloned().collect());
    let is_routed = routed.is_some();
    let mut total_cut = 0.0;
    for _ in 0..12 {
        let outputs = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            fs,
            dir,
            policy,
        )?;
        let electrical = outputs
            .iter()
            .filter(|output| output.peak_dbfs.is_some())
            .max_by(|a, b| a.peak_dbfs.unwrap().total_cmp(&b.peak_dbfs.unwrap()))
            .map(|worst| {
                (
                    worst.peak_dbfs.unwrap() - policy.output_ceiling_dbfs,
                    worst.peak_frequency_hz,
                )
            });
        let physical = physical_drive::requirements(result, config, fs, dir)?;
        let worst = electrical
            .into_iter()
            .chain(
                physical
                    .values()
                    .map(|value| (value.attenuation_db, value.frequency_hz)),
            )
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((needed, peak_frequency_hz)) = worst else {
            return Ok(());
        };
        if needed <= 1e-6 && physical.values().all(|value| value.attenuation_db == 0.0) {
            return Ok(());
        }
        let cut = needed + 0.05;
        total_cut += cut;
        if total_cut > policy.max_attenuation_db {
            let margin = total_cut - policy.max_attenuation_db;
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "spectral_headroom_attenuation_budget".into(),
                status: StageStatus::Degraded,
                advisories: Vec::new(),
                checks: vec![StageCheck {
                    id: "spectral_headroom_attenuation_budget".into(),
                    kind: StageCheckKind::Safety,
                    passed: false,
                    observed: Some(total_cut),
                    limit: Some(policy.max_attenuation_db),
                    diagnostic: Some(
                        serde_json::json!({
                            "comparison": "at_most", "unit": "dB",
                            "signed_violation_margin": margin,
                            "peak_frequency_hz": peak_frequency_hz,
                            "scope": "cumulative added section cuts for sampled headroom protection"
                        })
                        .to_string(),
                    ),
                }],
            });
            return Err(failed(format!(
                "frequency-selective headroom correction exceeds attenuation budget: observed_cut_db={total_cut:.9}; limit_db={:.9}; signed_violation_margin_db={margin:.9}; peak_frequency_hz={peak_frequency_hz:.9}",
                policy.max_attenuation_db,
            )));
        }
        let lo = config.optimizer.min_freq.max(1.0);
        let hi = config.optimizer.max_freq.min(fs * 0.45);
        if lo >= hi {
            return Err(failed("no supported band for electrical shelf correction"));
        }
        // Out-of-band electrical overload still needs a bound. Shelves are
        // anchored at the measured band edge; no unmeasured acoustic response
        // is invented, and the delivered in-band effect is checked at all seats.
        let (kind, frequency) = if peak_frequency_hz < lo {
            (BiquadFilterType::Lowshelf, lo)
        } else if peak_frequency_hz >= hi {
            (BiquadFilterType::Highshelf, hi)
        } else {
            (BiquadFilterType::Peak, peak_frequency_hz)
        };
        let filter = Biquad::new(kind, frequency, fs, 0.7, -cut);
        let mut plugin = roomeq_engine::output::create_eq_plugin(&[filter]);
        plugin.parameters["label"] = serde_json::json!("final_electrical_headroom_spectral");
        if is_routed {
            plugin.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        }
        for input in &inputs {
            headroom_input_chain(result, input, is_routed)?
                .plugins
                .insert(0, plugin.clone());
        }
    }
    Err(failed(
        "frequency-selective headroom correction did not converge within 12 sections",
    ))
}

fn headroom_input_chain<'a>(
    result: &'a mut RoomOptimizationResult,
    input: &str,
    is_routed: bool,
) -> Result<&'a mut roomeq_model::ChannelDspChain> {
    // V3 LFE is a logical programme input, not a measured physical output.
    // Routing treats its absent chain as identity; materialize that owner when
    // safety processing needs to be installed before all of its routes.
    if is_routed
        && roomeq_model::home_cinema::role_for_channel(input) == roomeq_model::HomeCinemaRole::Lfe
    {
        result
            .channels
            .entry(input.to_string())
            .or_insert_with(|| roomeq_model::ChannelDspChain {
                physical_correction_target: None,
                channel: input.to_string(),
                plugins: Vec::new(),
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
                pre_ir: None,
                post_ir: None,
                fir_temporal_masking: None,
                direct_early_late_correction: None,
                joint_sub: None,
                early_reflections: None,
                t60_octaves: None,
                speech_transmission: None,
                waterfall: None,
                resonance_decays: None,
                wavelet: None,
                early_late_curves: None,
            });
    }
    result
        .channels
        .get_mut(input)
        .ok_or_else(|| failed(format!("missing headroom input owner '{input}'")))
}

fn install_attenuation(result: &mut RoomOptimizationResult, attenuation: f64) -> Result<()> {
    let routed_inputs = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .map(|graph| graph.input_channels.clone());
    let inputs = routed_inputs
        .clone()
        .unwrap_or_else(|| result.channels.keys().cloned().collect());
    for input in inputs {
        let chain = headroom_input_chain(result, &input, routed_inputs.is_some())?;
        let mut gain = roomeq_engine::output::create_gain_plugin(-attenuation);
        gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        gain.parameters["label"] = serde_json::json!("final_electrical_headroom");
        if routed_inputs.is_some() {
            gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        }
        chain.plugins.insert(0, gain);
    }
    Ok(())
}

#[cfg(test)]
fn install_output_attenuation(
    result: &mut RoomOptimizationResult,
    outputs: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak],
    ceiling: f64,
) -> Result<()> {
    let required = physical_drive::combined_attenuations(outputs, &Default::default(), ceiling);
    install_output_attenuation_requirements(result, &required)
}

fn install_output_attenuation_requirements(
    result: &mut RoomOptimizationResult,
    required: &std::collections::BTreeMap<String, f64>,
) -> Result<()> {
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_some();
    let independent = crate::electrical_headroom::independent_graph_output_ports(&result.channels);
    for (output, attenuation) in required {
        if *attenuation <= 0.0 {
            continue;
        }
        let mut gain = roomeq_engine::output::create_gain_plugin(-attenuation - 1e-6);
        gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        gain.parameters["label"] = serde_json::json!("final_electrical_headroom");
        if routed {
            gain.parameters["room_eq_stage"] = serde_json::json!("post_route");
        }
        let mut installed = false;
        for (name, chain) in &mut result.channels {
            if let Some(drivers) = &mut chain.drivers {
                for driver in drivers {
                    let matches = if routed {
                        driver.name == *output
                    } else {
                        independent.get(&(name.clone(), Some(driver.name.clone()))) == Some(output)
                    };
                    if matches {
                        insert_gain_before_limiter(&mut driver.plugins, gain.clone());
                        installed = true;
                    }
                }
            } else {
                let matches = if routed {
                    *name == *output
                } else {
                    independent.get(&(name.clone(), None)) == Some(output)
                };
                if matches {
                    insert_gain_before_limiter(&mut chain.plugins, gain.clone());
                    installed = true;
                }
            }
        }
        if !installed {
            return Err(failed(format!(
                "missing electrical output owner '{}'",
                output
            )));
        }
    }
    Ok(())
}

fn insert_gain_before_limiter(plugins: &mut Vec<PluginConfigWrapper>, gain: PluginConfigWrapper) {
    // Preserve terminal protection; its nonlinear gain reduction is still
    // never credited by physical-drive replay.
    let index =
        plugins.len() - usize::from(plugins.last().is_some_and(|p| p.plugin_type == "limiter"));
    plugins.insert(index, gain);
}

fn scale_correction(
    result: &mut RoomOptimizationResult,
    strengths: (f64, f64),
    sub_roles: &std::collections::BTreeSet<String>,
    fs: f64,
    dir: &Path,
    mode: &ProcessingMode,
    store: &dyn autoeq_artifacts::ArtifactStore,
) -> Result<()> {
    for (name, chain) in &mut result.channels {
        let strength = if sub_roles.contains(name) {
            strengths.1
        } else {
            strengths.0
        };
        for plugin in &mut chain.plugins {
            if *mode == ProcessingMode::MixedPhase && plugin.plugin_type == "convolution" {
                continue;
            }
            scale_plugin(plugin, strength, fs, dir, name, store)?;
        }
        if let Some(drivers) = &mut chain.drivers {
            for driver in drivers {
                for plugin in &mut driver.plugins {
                    if *mode == ProcessingMode::MixedPhase && plugin.plugin_type == "convolution" {
                        continue;
                    }
                    scale_plugin(
                        plugin,
                        strength,
                        fs,
                        dir,
                        &format!("{name}_{}", driver.index),
                        store,
                    )?;
                }
            }
        }
        if let Some(channel) = result.channel_results.get_mut(name) {
            // Keep the retained common serial filters consistent with the
            // scaled plugins. Rebuild coefficients, not only their gain labels.
            // Parallel driver filters do not belong in this common list.
            for filter in &mut channel.biquads {
                *filter = math_audio_iir_fir::Biquad::new(
                    filter.filter_type,
                    filter.freq,
                    fs,
                    filter.q,
                    filter.db_gain * strength,
                );
            }
            channel.biquads.retain(|filter| {
                !negligible_correction_gain(filter.filter_type.long_name(), filter.db_gain)
            });
            // Selected artifacts own their coefficients; old retained taps must
            // never shadow the newly written trial sidecar.
            let firs: Vec<_> = chain
                .plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "convolution")
                .collect();
            channel.fir_coeffs = if firs.len() == 1 {
                let path = firs[0]
                    .parameters
                    .get("ir_file")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| failed("missing selected FIR path"))?;
                let mut data = crate::ctc::read_wav_channels_f64(
                    &dir.join(path),
                    crate::ctc::checked_sample_rate(fs)?,
                    "selected correction FIR",
                )?;
                if data.len() != 1 {
                    return Err(failed("selected correction FIR must be mono"));
                }
                Some(data.remove(0))
            } else {
                None
            };
            for run in &mut channel.optimizer_evidence {
                run.selected_for_output = false;
            }
        }
    }
    Ok(())
}

// Match the single-channel optimizer's pruning floor after strength scaling.
// Pruning happens before candidate replay, so all quality and safety gates
// assess the exact reduced graph that can be selected for publication.
fn negligible_correction_gain(filter_type: &str, gain: f64) -> bool {
    const MIN_CORRECTION_GAIN_DB: f64 = 0.05;
    gain.is_finite()
        && gain.abs() < MIN_CORRECTION_GAIN_DB
        && [
            "peak",
            "lowshelf",
            "highshelf",
            "peakmatched",
            "lowshelforf",
            "highshelforf",
        ]
        .iter()
        .any(|kind| filter_type.eq_ignore_ascii_case(kind))
}

fn scale_plugin(
    plugin: &mut PluginConfigWrapper,
    strength: f64,
    fs: f64,
    dir: &Path,
    owner: &str,
    store: &dyn autoeq_artifacts::ArtifactStore,
) -> Result<()> {
    if plugin.plugin_type == "eq" {
        let filters = plugin
            .parameters
            .get_mut("filters")
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| failed("malformed correction EQ filters"))?;
        for filter in filters.iter_mut() {
            if filter.get("topology").and_then(serde_json::Value::as_str) == Some("kautz_filter") {
                kautz::scale_weights(filter, strength)?;
                continue;
            }
            if let Some(gain) = filter.get("db_gain").and_then(|v| v.as_f64()) {
                if !gain.is_finite() {
                    return Err(failed("nonfinite correction EQ gain"));
                }
                filter["db_gain"] = serde_json::json!(gain * strength);
            }
        }
        filters.retain(|filter| {
            filter.get("topology").and_then(serde_json::Value::as_str) == Some("kautz_filter")
                || !filter
                    .get("filter_type")
                    .and_then(serde_json::Value::as_str)
                    .zip(filter.get("db_gain").and_then(serde_json::Value::as_f64))
                    .is_some_and(|(kind, gain)| negligible_correction_gain(kind, gain))
        });
    } else if plugin.plugin_type == "gain"
        && plugin.parameters["label"] == "automatic_input_level_alignment"
        && plugin.parameters["room_eq_correction_gain"] == true
    {
        let gain = plugin.parameters["gain_db"]
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| failed("nonfinite automatic alignment gain"))?;
        // Only the derived alignment belongs to correction strength. Manual
        // calibration and independently enforced safety gains remain intact.
        plugin.parameters["gain_db"] = serde_json::json!(gain * strength);
    } else if plugin.plugin_type == "convolution" {
        let path = plugin
            .parameters
            .get("ir_file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| failed("missing correction FIR path"))?;
        let mut channels = crate::ctc::read_wav_channels_f64(
            &dir.join(path),
            crate::ctc::checked_sample_rate(fs)?,
            "correction selection",
        )?;
        if channels.len() != 1 || channels[0].is_empty() {
            return Err(failed("correction selection requires a nonempty mono FIR"));
        }
        let mut taps = channels.remove(0);
        let delay = plugin
            .parameters
            .get("latency_samples")
            .and_then(|v| v.as_u64())
            .map(|n| n as f64)
            .or_else(|| {
                plugin
                    .parameters
                    .get("correction_design_delay_ms")
                    .and_then(|v| v.as_f64())
                    .map(|ms| ms * fs / 1000.0)
            })
            .ok_or_else(|| failed("FIR refinement requires explicit causal design delay"))?;
        let reference = refinement_delay_reference(delay, taps.len(), fs)?;
        for tap in &mut taps {
            *tap *= strength;
        }
        for (tap, reference) in taps.iter_mut().zip(reference) {
            *tap += (1.0 - strength) * reference;
        }
        let mut reservation = autoeq_artifacts::roomeq::reserve_convolution_artifact(
            dir,
            &format!("{owner}_strength_{strength}"),
            autoeq_artifacts::roomeq::ConvolutionArtifactKind::Fir,
            fs,
        )
        .map_err(|error| failed(error.to_string()))?;
        math_audio_iir_fir::save_fir_to_wav(&taps, fs as u32, reservation.path())
            .map_err(|error| failed(error.to_string()))?;
        // Replay reads the WAV on disk; final binding reads the artifact
        // store. Register precisely those bytes for either store backend.
        let bytes = std::fs::read(reservation.path()).map_err(|error| failed(error.to_string()))?;
        store.write(reservation.path(), &bytes)?;
        reservation.mark_persisted();
        plugin.parameters["ir_file"] = serde_json::json!(reservation.filename());
    }
    Ok(())
}

fn refinement_delay_reference(delay_samples: f64, support: usize, fs: f64) -> Result<Vec<f64>> {
    if !delay_samples.is_finite() || delay_samples < 0.0 || delay_samples >= support as f64 {
        return Err(failed("FIR design delay exceeds coefficient support"));
    }
    // Preserve the declared delay without adding latency or cropping a kernel.
    // A fractional reference that cannot fit the existing causal support is
    // unsupported for refinement; the intact candidate remains available.
    let realized =
        roomeq_engine::fir::realize_gd_fir_delay(&[1.0], delay_samples * 1000.0 / fs, fs, 0)
            .map_err(failed)?;
    if realized.coefficients.len() > support {
        return Err(failed(
            "fractional FIR reference exceeds existing coefficient support",
        ));
    }
    let mut reference = realized.coefficients;
    reference.resize(support, 0.0);
    Ok(reference)
}

#[cfg(test)]
mod tests {
    #[test]
    fn dedup_trial_parameters_keeps_first_occurrence() {
        let deduped = super::dedup_trial_parameters(vec![
            (0.75, 0.75, "output", 0.0),
            (0.5, 0.5, "output", 0.0),
            (0.75, 0.75, "output", 0.0),
            (0.75, 0.75, "common", 0.0),
        ]);
        assert_eq!(
            deduped,
            vec![
                (0.75, 0.75, "output", 0.0),
                (0.5, 0.5, "output", 0.0),
                (0.75, 0.75, "common", 0.0),
            ]
        );
    }

    #[test]
    fn deployed_acceptance_comparison_detects_physical_target_mutation() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let curve = crate::test_fixtures::flat_curve();
        result
            .channels
            .get_mut("L")
            .unwrap()
            .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
            curve: (&curve).into(),
            measurement_alignment_gain_db: 3.0,
        });
        let snapshot = configured_acceptance_graph(&result);
        let mut gain_changed = result.clone();
        gain_changed
            .channels
            .get_mut("L")
            .unwrap()
            .physical_correction_target
            .as_mut()
            .unwrap()
            .measurement_alignment_gain_db = -3.0;
        assert_ne!(configured_acceptance_graph(&gain_changed), snapshot);
        let mut target_changed = result.clone();
        target_changed
            .channels
            .get_mut("L")
            .unwrap()
            .physical_correction_target
            .as_mut()
            .unwrap()
            .curve
            .spl[1] += 1.0;
        assert_ne!(configured_acceptance_graph(&target_changed), snapshot);
        let mut removed = result.clone();
        removed
            .channels
            .get_mut("L")
            .unwrap()
            .physical_correction_target = None;
        assert_ne!(configured_acceptance_graph(&removed), snapshot);
        assert_eq!(configured_acceptance_graph(&result), snapshot);
    }

    use super::*;
    use roomeq_model::StageStatus;

    #[test]
    fn temporal_reuse_requires_unchanged_chain_measurement_and_fir() {
        let (result, _) = fixture();
        let original = temporal_replay_inputs(&result);
        let mut changed = result.clone();
        changed
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .push(roomeq_engine::output::create_gain_plugin(-1.0));
        assert_ne!(original, temporal_replay_inputs(&changed));
        let mut changed = result.clone();
        changed
            .channel_results
            .get_mut("L")
            .unwrap()
            .initial_curve
            .spl[0] += 1.0;
        assert_ne!(original, temporal_replay_inputs(&changed));
        let mut changed = result.clone();
        changed.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![0.5, 0.5]);
        assert_ne!(original, temporal_replay_inputs(&changed));
        let mut report_only = result.clone();
        report_only.metadata.stage_outcomes.clear();
        assert_eq!(original, temporal_replay_inputs(&report_only));
    }

    #[test]
    fn without_post_eq_retains_prior_eq_routing_and_sub_correction() {
        let (mut result, mut config) = fixture();
        config.system = Some(
            serde_json::from_value(serde_json::json!({
                "model": "stereo", "speakers": {"L": "L", "R": "R"},
                "subwoofers": {"strategy": "mso", "crossover": "xo",
                    "outputs": [{"id": "Sub1", "speaker": "sub"}]}
            }))
            .unwrap(),
        );
        config.crossovers = Some(
            serde_json::from_value(serde_json::json!({
                "xo": {"type": "LR24", "frequency": 80.0}
            }))
            .unwrap(),
        );
        result.metadata.bass_management =
            roomeq_engine::home_cinema::bass_management_report(&config, None, false);
        assert!(
            result
                .metadata
                .bass_management
                .as_ref()
                .unwrap()
                .routing_graph
                .is_some()
        );
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            6.0,
        );
        let prior = roomeq_engine::topology::mark_plugin_stage(
            roomeq_engine::output::create_labeled_eq_plugin(
                std::slice::from_ref(&filter),
                "room_eq_correction",
            ),
            "pre_route",
        );
        let crossover = roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
        );
        let optional = roomeq_engine::topology::mark_plugin_stage(
            roomeq_engine::output::create_labeled_eq_plugin(
                std::slice::from_ref(&filter),
                "post_eq",
            ),
            "pre_route",
        );
        let physical = roomeq_engine::topology::mark_plugin_stage(
            roomeq_engine::output::create_labeled_eq_plugin(
                std::slice::from_ref(&filter),
                "post_eq",
            ),
            "post_route",
        );
        result.channels.get_mut("L").unwrap().plugins =
            vec![prior.clone(), crossover.clone(), optional, physical.clone()];
        result.channel_results.get_mut("L").unwrap().biquads = vec![filter];
        let before = serde_json::to_value(&result.channels).unwrap();
        let candidate =
            without_common_post_eq(&result).expect("common Post-EQ gets an explicit alternative");
        assert_eq!(
            serde_json::to_value(&candidate.channels["L"].plugins).unwrap(),
            serde_json::to_value(vec![prior, crossover, physical]).unwrap()
        );
        assert!(candidate.channel_results["L"].biquads.is_empty());
        assert_eq!(serde_json::to_value(&result.channels).unwrap(), before);
        assert!(without_common_post_eq(&candidate).is_none());
        result.metadata.bass_management = None;
        assert!(without_common_post_eq(&result).is_none());
    }

    fn benefit_seat(
        partition: &str,
        input: &str,
        lower_bound_db: f64,
    ) -> roomeq_model::FinalSeatEvaluation {
        roomeq_model::FinalSeatEvaluation {
            partition: partition.into(),
            logical_input: input.into(),
            seat_index: 0,
            seat_label: None,
            physical_outputs: vec![input.into()],
            pre_summation_support: Vec::new(),
            post_summation_support: Vec::new(),
            unassessed_bands_hz: Vec::new(),
            evaluated_band_hz: [20.0, 20_000.0],
            pre_weighted_rms_db: 5.0,
            post_weighted_rms_db: 5.0 - lower_bound_db,
            improvement_db: lower_bound_db,
            improvement_lower_bound_db: lower_bound_db,
            band_improvement_db: None,
        }
    }

    #[test]
    fn identity_definition_matches_primary_check_thresholds() {
        let mut metrics = roomeq_model::CorrectionMetricSummary {
            auditory_frequency_measure: "erb_rate".to_string(),
            pre_target_weighted_rms_db: 1.0,
            post_target_weighted_rms_db: 1.0,
            improvement_db: 0.0,
            improvement_ratio: 0.0,
            post_p95_abs_residual_db: 1.0,
            post_worst_abs_residual_db: 1.0,
            correction_rms_db: 0.0,
            max_abs_correction_db: 0.0,
        };
        assert!(super::is_identity_correction(&metrics));
        metrics.correction_rms_db = 1e-5;
        assert!(!super::is_identity_correction(&metrics));
        metrics.correction_rms_db = 0.0;
        metrics.max_abs_correction_db = 1e-5;
        assert!(!super::is_identity_correction(&metrics));
    }

    #[test]
    fn benefit_floor_rejects_uncertainty_bound_training_seats() {
        // Held-out seats never gate benefit; training seats must clear it.
        let seats = vec![
            benefit_seat("training", "L", 0.5),
            benefit_seat("held_out", "L", -1.0),
        ];
        assert!(super::training_seats_show_benefit(&seats, 0.0).is_ok());
        // Within uncertainty, nonfinite, or exactly at the floor: no
        // demonstrated benefit, with the seat named in the diagnostic.
        for bound in [0.0, -0.2, f64::NAN] {
            let seats = vec![
                benefit_seat("training", "L", 0.5),
                benefit_seat("training", "R", bound),
            ];
            let error = super::training_seats_show_benefit(&seats, 0.0)
                .expect_err("uncertainty-bound seat must fail benefit");
            assert!(
                error.contains("'R'") && error.contains("no benefit beyond uncertainty"),
                "unexpected diagnostic: {error}"
            );
        }
    }

    #[test]
    fn selection_defers_without_acceptance_evidence() {
        // Interim compatibility: routes whose pipeline attaches no
        // correction-acceptance report must keep delivering the pipeline
        // result (with a visible skip) instead of failing closed.
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        assert!(result.metadata.correction_acceptance.is_none());
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        select(
            &mut result,
            &[],
            &std::collections::HashMap::new(),
            &roomeq_model::RoomConfig::default(),
            48_000.0,
            dir.path(),
            &store,
        )
        .expect("missing acceptance evidence must defer, not fail");
        let outcome = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_correction_selection")
            .expect("skip must be recorded");
        assert_eq!(outcome.status, StageStatus::Skipped);
        assert!(
            outcome
                .advisories
                .contains(&"selection_without_acceptance_evidence_deferred".to_string())
        );
    }

    #[test]
    fn unknown_output_safety_budget_id_fails_before_selection_search() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut config = roomeq_model::RoomConfig::default();
        config
            .optimizer
            .finalization
            .max_output_safety_attenuation_db
            .insert("stale-output".into(), 3.0);
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        let error = select(
            &mut result,
            &[],
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
        )
        .expect_err("stale configured output must not be ignored");
        assert!(error.to_string().contains("unknown physical output"));
        assert!(result.metadata.stage_outcomes.is_empty());
    }

    #[test]
    fn output_safety_budget_records_over_limit_stage_diagnostic() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut gain = roomeq_engine::output::create_gain_plugin(-7.0);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        result.channels.get_mut("L").unwrap().plugins = vec![gain];
        let output_id = serde_json::json!(["channel", "L"]).to_string();
        let mut config = roomeq_model::RoomConfig::default();
        config
            .optimizer
            .finalization
            .max_output_safety_attenuation_db
            .insert(output_id.clone(), 6.0);
        let checks = output_safety_attenuation_budget_checks(&result, &config).unwrap();
        assert_eq!(checks.len(), 1);
        assert!(!checks[0].passed);
        assert_eq!(
            checks[0].id,
            format!("max_output_safety_attenuation_db:{output_id}")
        );
        assert_eq!(checks[0].observed, Some(7.0));
        assert_eq!(checks[0].limit, Some(6.0));
        assert!(output_safety_attenuation_failure(&checks).is_some());
        assert!(record_output_safety_attenuation_budget(&mut result, checks));
        let stage = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_output_safety_attenuation_budget")
            .unwrap();
        assert_eq!(stage.status, StageStatus::Degraded);
        assert!(!stage.checks[0].passed);
    }

    #[test]
    fn explicit_over_budget_without_acceptance_evidence_fails_closed() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut gain = roomeq_engine::output::create_gain_plugin(-7.0);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        result.channels.get_mut("L").unwrap().plugins = vec![gain];
        let mut config = roomeq_model::RoomConfig::default();
        let output_id = serde_json::json!(["channel", "L"]).to_string();
        config
            .optimizer
            .finalization
            .max_output_safety_attenuation_db
            .insert(output_id, 6.0);
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        let error = select(
            &mut result,
            &[],
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
        )
        .expect_err("an explicit over-budget graph cannot use the no-evidence skip");
        assert!(
            format!("{error:#}").contains("max_output_safety_attenuation_exceeded"),
            "unexpected CTC refusal: {error:#}"
        );
    }

    #[test]
    fn ctc_over_budget_without_acceptance_evidence_fails_closed() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        result.metadata.ctc = Some(roomeq_model::CtcReport {
            enabled: true,
            source: "synthetic-test".into(),
            artifact: "ctc-test.json".into(),
            speakers: vec!["L".into()],
            ears: vec!["left".into(), "right".into()],
            head_positions: 1,
            fir_taps: 64,
            latency_samples: 32,
            latency_ms: 32.0 / 48.0,
            max_filter_gain_db: 0.0,
            max_condition_number: 1.0,
            mean_reconstruction_error: 0.0,
            worst_position_error: 0.0,
            mean_crosstalk_residual_db: 0.0,
            max_electrical_sum_gain_db: 0.0,
            driver_headroom_limited: false,
            room_eq_correction_applied: false,
            room_eq_correction_channels: Vec::new(),
            delivered_response: None,
            binaural_diagnostics: None,
        });
        assert!(result.metadata.correction_acceptance.is_none());

        let error = finish_ctc_without_room_seat_evidence(
            &mut result,
            vec![StageCheck {
                id: format!(
                    "max_output_safety_attenuation_db:{}",
                    serde_json::json!(["channel", "L"])
                ),
                kind: roomeq_model::StageCheckKind::Safety,
                passed: false,
                observed: Some(7.0),
                limit: Some(6.0),
                diagnostic: None,
            }],
            Some("configured output budget exceeded"),
        )
        .expect_err("CTC cannot silently bypass an explicit output safety budget");
        assert!(
            format!("{error:#}").contains("max_output_safety_attenuation_exceeded"),
            "unexpected CTC refusal: {error:#}"
        );
        assert!(result.metadata.stage_outcomes.iter().any(|stage| {
            stage.stage == "final_output_safety_attenuation_budget"
                && stage.status == StageStatus::Degraded
                && !stage.checks[0].passed
        }));
    }

    #[test]
    fn parallel_fir_refinements_reserve_distinct_paths_and_exact_store_bytes() {
        use rayon::prelude::*;
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("original.wav");
        let mut taps = vec![0.0; 512];
        taps[128] = 2.0;
        math_audio_iir_fir::save_fir_to_wav(&taps, 48000, &original).unwrap();
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let paths: Vec<_> = (0..16)
            .into_par_iter()
            .map(|_| {
                let mut plugin = roomeq_engine::output::create_convolution_plugin("original.wav");
                plugin.parameters["latency_samples"] = serde_json::json!(128);
                scale_plugin(&mut plugin, 0.5, 48000.0, dir.path(), "L", &store).unwrap();
                let path = dir
                    .path()
                    .join(plugin.parameters["ir_file"].as_str().unwrap());
                assert_eq!(store.get(&path).unwrap(), std::fs::read(&path).unwrap());
                let channels =
                    crate::ctc::read_wav_channels_f64(&path, 48000, "parallel refinement").unwrap();
                assert_eq!(channels[0].len(), 512);
                assert!((channels[0][128] - 1.5).abs() < 1e-6);
                path
            })
            .collect();
        assert_eq!(
            paths
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            paths.len()
        );
    }

    #[test]
    fn refined_fir_registers_exact_replayed_bytes_in_memory_store() {
        let dir = tempfile::tempdir().unwrap();
        let original = dir.path().join("original.wav");
        let mut taps = vec![0.0; 512];
        taps[128] = 2.0;
        math_audio_iir_fir::save_fir_to_wav(&taps, 48000, &original).unwrap();
        let mut plugin = roomeq_engine::output::create_convolution_plugin("original.wav");
        plugin.parameters["latency_samples"] = serde_json::json!(128);
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        scale_plugin(&mut plugin, 0.5, 48000.0, dir.path(), "L", &store).unwrap();
        let path = dir
            .path()
            .join(plugin.parameters["ir_file"].as_str().unwrap());
        assert_ne!(path, original);
        assert_eq!(store.get(&path).unwrap(), std::fs::read(&path).unwrap());
        let channels = crate::ctc::read_wav_channels_f64(&path, 48000, "refinement test").unwrap();
        assert_eq!(channels[0].len(), 512);
        assert!((channels[0][128] - 1.5).abs() < 1e-6);
        assert!(
            channels[0]
                .iter()
                .enumerate()
                .all(|(i, tap)| i == 128 || *tap == 0.0)
        );
    }

    #[test]
    fn refinement_reference_preserves_fractional_delay_without_extra_latency() {
        let reference = refinement_delay_reference(128.5, 512, 48000.0).unwrap();
        assert_eq!(reference.len(), 512);
        for hz in [100.0, 1000.0, 10000.0, 20000.0] {
            let omega = 2.0 * std::f64::consts::PI * hz / 48000.0;
            let (re, im) = reference
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(re, im), (i, tap)| {
                    (
                        re + tap * (omega * i as f64).cos(),
                        im - tap * (omega * i as f64).sin(),
                    )
                });
            assert!((re - (omega * 128.5).cos()).hypot(im + (omega * 128.5).sin()) < 0.001);
        }
        assert!(refinement_delay_reference(0.5, 512, 48000.0).is_err());
        assert!(refinement_delay_reference(128.5, 150, 48000.0).is_err());
    }

    #[test]
    #[ignore = "measured canonical optimization and complete final selection"]
    fn canonical_mso_cumulative_finalization() {
        run_canonical_seeds(&[42, 59, 83, 115, 151]);
    }

    #[test]
    #[ignore = "focused canonical seed 59 finalization diagnostic"]
    fn canonical_mso_seed59_cumulative_finalization() {
        run_canonical_seeds(&[59]);
    }

    #[test]
    #[ignore = "explicit single-seed final acceptance; set ROOMEQ_TEST_SEED"]
    fn canonical_mso_selected_seed_cumulative_finalization() {
        let seed = std::env::var("ROOMEQ_TEST_SEED")
            .expect("set ROOMEQ_TEST_SEED")
            .parse()
            .expect("ROOMEQ_TEST_SEED must be an unsigned integer");
        run_canonical_seeds(&[seed]);
    }

    #[test]
    fn rebuild_keeps_canonical_scorecard_and_scalar_metrics_in_sync() {
        let (mut result, config) = fixture();
        let dir = tempfile::tempdir().unwrap();
        let validation = HashMap::from([(
            "L".to_string(),
            vec![result.channel_results["L"].initial_curve.clone()],
        )]);

        rebuild(&mut result, &config, &validation, 48_000.0, dir.path())
            .expect("final rebuild should produce acceptance evidence");

        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("rebuild should retain correction acceptance");
        let scorecard = report
            .acoustic_quality
            .as_ref()
            .expect("rebuild should attach the canonical scorecard");

        assert_eq!(
            report.metrics.pre_target_weighted_rms_db,
            scorecard.training.pre_weighted_rms_median_db
        );
        assert_eq!(
            report.metrics.post_target_weighted_rms_db,
            scorecard.training.post_weighted_rms_median_db
        );
        assert_eq!(
            report.metrics.improvement_db,
            scorecard.training.improvement_median_db
        );
    }

    #[test]
    fn selection_reconciles_metrics_after_final_seat_replay() {
        let (mut result, config) = fixture();
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::MemoryArtifactStore::new();

        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
        )
        .expect("final seat replay should complete");

        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("selection should retain correction acceptance");
        let scorecard = report
            .acoustic_quality
            .as_ref()
            .expect("selection should retain the quality scorecard");
        assert!(
            !scorecard.final_seats.is_empty(),
            "final seat replay evidence must be retained"
        );
        assert_eq!(
            report.metrics.pre_target_weighted_rms_db,
            scorecard.training.pre_weighted_rms_median_db
        );
        assert_eq!(
            report.metrics.post_target_weighted_rms_db,
            scorecard.training.post_weighted_rms_median_db
        );
        assert_eq!(
            report.metrics.improvement_db,
            scorecard.training.improvement_median_db
        );
    }

    #[test]
    fn ctc_with_room_seat_captures_goes_through_final_seat_selection() {
        // A run that generated a CTC artifact and also captured room seats
        // has replayable seat evidence: selection must validate the delivered
        // RoomEQ graph instead of forcing insufficient evidence.
        let (mut result, config) = fixture();
        result.metadata.ctc = Some(roomeq_model::CtcReport {
            enabled: true,
            source: "synthetic-test".into(),
            artifact: "ctc-test.json".into(),
            speakers: vec!["L".into()],
            ears: vec!["left".into(), "right".into()],
            head_positions: 1,
            fir_taps: 64,
            latency_samples: 32,
            latency_ms: 32.0 / 48.0,
            max_filter_gain_db: 0.0,
            max_condition_number: 1.0,
            mean_reconstruction_error: 0.0,
            worst_position_error: 0.0,
            mean_crosstalk_residual_db: 0.0,
            max_electrical_sum_gain_db: 0.0,
            driver_headroom_limited: false,
            room_eq_correction_applied: true,
            room_eq_correction_channels: vec!["L".into()],
            delivered_response: None,
            binaural_diagnostics: None,
        });
        let captures = seat_replay::capture_training(&config).unwrap();
        assert!(!captures.is_empty());
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::MemoryArtifactStore::new();

        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
        )
        .expect("CTC with seat captures should complete final seat selection");

        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("selection should retain correction acceptance");
        assert!(
            !report
                .violations
                .iter()
                .any(|violation| violation == "ctc_final_seat_evidence_insufficient"),
            "seat captures must not be discarded as CTC-only evidence: {:?}",
            report.violations
        );
        assert!(
            report
                .acoustic_quality
                .as_ref()
                .is_some_and(|scorecard| !scorecard.final_seats.is_empty()),
            "final seat replay evidence must be retained"
        );
    }

    #[test]
    fn opt_in_zero_strength_capture_replays_exact_useful_output_inputs_without_changing_result() {
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        #[derive(Default)]
        struct MemorySink(Mutex<BTreeMap<String, Vec<u8>>>);

        impl crate::FinalizationDiagnosticSink for MemorySink {
            fn write_event(&self, name: &str, json: &[u8]) -> std::io::Result<()> {
                let mut events = self.0.lock().expect("diagnostic event mutex");
                if events.contains_key(name) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("duplicate event {name}"),
                    ));
                }
                events.insert(name.to_string(), json.to_vec());
                Ok(())
            }
        }

        // A useful-output trial is only reached when the intact candidate
        // fails the benefit check and selection continues through its
        // strength ladder. This deliberately harmful +6 dB peak makes the
        // zero-strength identity endpoint the first candidate that can pass.
        let (mut uninstrumented, config) = fixture();
        let correction = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            100.0,
            48_000.0,
            1.0,
            6.0,
        );
        uninstrumented.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(
                std::slice::from_ref(&correction),
            )];
        uninstrumented.channel_results.get_mut("L").unwrap().biquads = vec![correction];
        let mut instrumented = uninstrumented.clone();
        let mut full_instrumented = uninstrumented.clone();
        let captures = seat_replay::capture_training(&config).unwrap();
        let held_out = HashMap::new();
        let plain_store = autoeq_artifacts::MemoryArtifactStore::new();
        let traced_store = autoeq_artifacts::MemoryArtifactStore::new();
        let plain_dir = tempfile::tempdir().unwrap();
        let traced_dir = tempfile::tempdir().unwrap();

        select(
            &mut uninstrumented,
            &captures,
            &held_out,
            &config,
            48_000.0,
            plain_dir.path(),
            &plain_store,
        )
        .unwrap();

        let sink = MemorySink::default();
        select_with_diagnostic_sink(
            &mut instrumented,
            &captures,
            &held_out,
            &config,
            48_000.0,
            traced_dir.path(),
            &traced_store,
            Some((
                crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
                &sink,
            )),
        )
        .unwrap();

        assert_eq!(
            diagnostic_result_value(&instrumented).unwrap(),
            diagnostic_result_value(&uninstrumented).unwrap(),
            "enabling capture must not alter the serialized graph/result projection"
        );

        let full_sink = MemorySink::default();
        let full_store = autoeq_artifacts::MemoryArtifactStore::new();
        let full_dir = tempfile::tempdir().unwrap();
        select_with_diagnostic_sink(
            &mut full_instrumented,
            &captures,
            &held_out,
            &config,
            48_000.0,
            full_dir.path(),
            &full_store,
            Some((
                crate::FinalizationDiagnosticTrial::FullStrengthOutput,
                &full_sink,
            )),
        )
        .unwrap();
        assert_eq!(
            diagnostic_result_value(&full_instrumented).unwrap(),
            diagnostic_result_value(&uninstrumented).unwrap()
        );
        let full_events = full_sink.0.lock().unwrap();
        let full_prepared: serde_json::Value =
            serde_json::from_slice(full_events.get("full-strength-output-prepared").unwrap())
                .unwrap();
        assert_eq!(
            full_prepared["trial_descriptor"]["correction_strength"],
            1.0
        );
        assert!(
            !full_events
                .keys()
                .any(|name| name.starts_with("zero-strength-output"))
        );

        let events = sink.0.lock().unwrap();
        for name in [
            "optimized-pre-finalization",
            "zero-strength-output-prepared",
            "zero-strength-output-required-attenuation",
            "zero-strength-output-post-safety-pre-alignment",
            "zero-strength-output-post-alignment",
            "zero-strength-output-useful-output-replay",
            "finalization-result",
        ] {
            assert!(events.contains_key(name), "missing diagnostic event {name}");
        }
        let replay: serde_json::Value = serde_json::from_slice(
            events
                .get("zero-strength-output-useful-output-replay")
                .unwrap(),
        )
        .unwrap();
        let post_alignment: serde_json::Value =
            serde_json::from_slice(events.get("zero-strength-output-post-alignment").unwrap())
                .unwrap();
        assert_eq!(
            replay["trial_descriptor"],
            post_alignment["trial_descriptor"]
        );
        assert_eq!(
            replay["replayed_serialized_dsp_graph_projection_sha256"],
            post_alignment["serialized_dsp_graph_projection_sha256"]
        );
        assert_eq!(
            replay["replayed_playback_graph_sha256"],
            post_alignment["playback_graph_sha256"]
        );
        let final_result: serde_json::Value =
            serde_json::from_slice(events.get("finalization-result").unwrap()).unwrap();
        assert_eq!(
            final_result["attempted_target_trial_descriptor"],
            post_alignment["trial_descriptor"]
        );
        assert_eq!(
            final_result["attempted_target_post_alignment_serialized_dsp_graph_projection_sha256"],
            post_alignment["serialized_dsp_graph_projection_sha256"]
        );
        assert_eq!(
            final_result["attempted_target_post_alignment_playback_graph_sha256"],
            post_alignment["playback_graph_sha256"]
        );
        assert_eq!(
            final_result["attempted_target_graph_equals_final_playback_graph"],
            final_result["playback_graph_sha256"] == post_alignment["playback_graph_sha256"]
        );
        #[derive(serde::Deserialize)]
        struct MeasurementContributor {
            physical_output: String,
            measured_curve: Curve,
        }
        #[derive(serde::Deserialize)]
        struct ReplayInputs {
            baseline_kind: String,
            replayed_serialized_dsp_graph_projection_sha256: Option<String>,
            replayed_playback_graph_sha256: Option<String>,
            baseline_measurement_contributors: Vec<MeasurementContributor>,
            delivered_measurement_contributors: Vec<MeasurementContributor>,
            baseline_curve: Curve,
            delivered_curve: Curve,
            target_curve: Option<Curve>,
            min_freq_hz: f64,
            max_freq_hz: f64,
            schroeder_hz: Option<f64>,
            normalize_level: bool,
            permitted_gain_db: f64,
            scorecard: serde_json::Value,
        }
        let records: Vec<ReplayInputs> =
            serde_json::from_value(replay["replay_records"].clone()).unwrap();
        let record = records
            .first()
            .expect("captured useful-output replay must identify its scored curves");
        assert!(!record.baseline_measurement_contributors.is_empty());
        assert!(!record.delivered_measurement_contributors.is_empty());
        for contributor in record
            .baseline_measurement_contributors
            .iter()
            .chain(&record.delivered_measurement_contributors)
        {
            assert!(!contributor.physical_output.is_empty());
            contributor
                .measured_curve
                .validate("captured physical measurement contributor")
                .unwrap();
        }
        assert_eq!(
            record.baseline_kind,
            "pre_finalization_optimized_graph_without_eq_correction"
        );
        assert_eq!(
            record
                .replayed_serialized_dsp_graph_projection_sha256
                .as_deref(),
            replay["replayed_serialized_dsp_graph_projection_sha256"].as_str()
        );
        assert_eq!(
            record.replayed_playback_graph_sha256.as_deref(),
            replay["replayed_playback_graph_sha256"].as_str()
        );
        assert!(record.normalize_level);

        // The temporal evidence is a scoring input (the bulk-delay unwrap
        // prior); exact reproduction requires the captured input, not a
        // default.
        let temporal: roomeq_model::TemporalQualityEvidence =
            serde_json::from_value(record.scorecard["temporal"].clone()).unwrap();
        let recomputed = roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
            std::slice::from_ref(&record.baseline_curve),
            std::slice::from_ref(&record.delivered_curve),
            &[],
            &[],
            record.target_curve.as_ref(),
            roomeq_engine::quality::QualityEvaluationConfig {
                min_freq_hz: record.min_freq_hz,
                max_freq_hz: record.max_freq_hz,
                schroeder_hz: record.schroeder_hz,
                normalize_level: record.normalize_level,
            },
            temporal,
            record.permitted_gain_db,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(recomputed).unwrap(),
            record.scorecard.clone(),
            "the captured baseline/delivered curves and settings must reproduce the score"
        );
    }

    #[test]
    fn diagnostic_capture_refuses_when_selection_stops_before_target_trial() {
        use std::sync::Mutex;

        #[derive(Default)]
        struct Names(Mutex<Vec<String>>);

        impl crate::FinalizationDiagnosticSink for Names {
            fn write_event(&self, name: &str, _json: &[u8]) -> std::io::Result<()> {
                self.0.lock().unwrap().push(name.to_string());
                Ok(())
            }
        }

        // The plain identity fixture accepts its intact first candidate and
        // exits before zero strength. Keep this as a fail-closed guard rather
        // than making diagnostic mode extend production selection.
        let (mut result, config) = fixture();
        let before = diagnostic_result_value(&result).unwrap();
        let captures = seat_replay::capture_training(&config).unwrap();
        let sink = Names::default();
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        let error = select_with_diagnostic_sink(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            Some((
                crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
                &sink,
            )),
        )
        .expect_err("capture must reject an unvisited diagnostic target");

        assert!(
            error
                .to_string()
                .contains("diagnostic target was not fully captured")
        );
        assert!(error.to_string().contains("prepared candidate"));
        assert_eq!(
            *sink.0.lock().unwrap(),
            vec!["optimized-pre-finalization", "configured-reference"],
            "the guard should retain only the real events that ran"
        );
        assert_eq!(diagnostic_result_value(&result).unwrap(), before);
    }

    #[test]
    fn playback_hash_ignores_evidence_metadata_but_tracks_executable_graph() {
        let (result, _) = fixture();
        let original = diagnostic_graph_hashes(&result).unwrap();

        let mut evidence_only_change = result.clone();
        evidence_only_change
            .metadata
            .stage_outcomes
            .push(StageOutcome {
                stage: "diagnostic_hash_scope_test".into(),
                status: StageStatus::Applied,
                checks: Vec::new(),
                advisories: vec!["evidence-only metadata change".into()],
            });
        let evidence_hashes = diagnostic_graph_hashes(&evidence_only_change).unwrap();
        assert_ne!(
            original.serialized_projection_sha256,
            evidence_hashes.serialized_projection_sha256
        );
        assert_eq!(
            original.playback_projection_sha256,
            evidence_hashes.playback_projection_sha256
        );

        let mut executable_change = result;
        let channel = executable_change.channels.get_mut("L").unwrap();
        channel.plugins.push(PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: serde_json::json!({"gain_db": 0.0}),
        });
        let executable_hashes = diagnostic_graph_hashes(&executable_change).unwrap();
        assert_ne!(
            original.playback_projection_sha256,
            executable_hashes.playback_projection_sha256
        );
    }

    #[test]
    fn diagnostic_sink_failure_rolls_back_finalization_result() {
        struct FailedSink;

        impl crate::FinalizationDiagnosticSink for FailedSink {
            fn write_event(&self, _name: &str, _json: &[u8]) -> std::io::Result<()> {
                Err(std::io::Error::other("injected diagnostic failure"))
            }
        }

        let (mut result, config) = fixture();
        let before = diagnostic_result_value(&result).unwrap();
        let captures = seat_replay::capture_training(&config).unwrap();
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        let error = select_with_diagnostic_sink(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            Some((
                crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
                &FailedSink,
            )),
        )
        .expect_err("an enabled diagnostic write failure must fail closed");

        assert!(error.to_string().contains("diagnostic capture failed"));
        assert_eq!(diagnostic_result_value(&result).unwrap(), before);
    }

    #[test]
    fn correction_strength_keeps_retained_biquads_equal_to_emitted_filters() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};
        for fs in [44_100.0, 48_000.0, 96_000.0] {
            for is_sub in [false, true] {
                for strength in [0.0, 0.25, 0.5, 1.0] {
                    let (mut result, _) = fixture();
                    let filter = Biquad::new(BiquadFilterType::Peak, 60.0, fs, 3.0, -0.1);
                    result.channels.get_mut("L").unwrap().plugins =
                        vec![roomeq_engine::output::create_eq_plugin(
                            std::slice::from_ref(&filter),
                        )];
                    result.channel_results.get_mut("L").unwrap().biquads = vec![filter];
                    let subs = if is_sub {
                        [String::from("L")].into()
                    } else {
                        Default::default()
                    };
                    let strengths = if is_sub {
                        (1.0, strength)
                    } else {
                        (strength, 1.0)
                    };
                    let dir = tempfile::tempdir().unwrap();
                    let store = autoeq_artifacts::MemoryArtifactStore::new();
                    scale_correction(
                        &mut result,
                        strengths,
                        &subs,
                        fs,
                        dir.path(),
                        &ProcessingMode::LowLatency,
                        &store,
                    )
                    .unwrap();
                    if strength < 0.5 {
                        assert!(result.channel_results["L"].biquads.is_empty());
                        assert!(
                            result.channels["L"].plugins[0].parameters["filters"]
                                .as_array()
                                .unwrap()
                                .is_empty()
                        );
                        continue;
                    }
                    let retained = &result.channel_results["L"].biquads[0];
                    assert_eq!(
                        roomeq_engine::output::biquad_to_json(retained),
                        result.channels["L"].plugins[0].parameters["filters"][0],
                    );
                    let expected =
                        Biquad::new(BiquadFilterType::Peak, 60.0, fs, 3.0, -0.1 * strength);
                    for frequency in [30.0, 60.0, 120.0] {
                        assert_eq!(
                            retained.complex_response(frequency),
                            expected.complex_response(frequency)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn correction_strength_prunes_gain_filters_but_preserves_structural_filters() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};
        let filters: Vec<_> = [
            BiquadFilterType::Peak,
            BiquadFilterType::Lowshelf,
            BiquadFilterType::Highshelf,
            BiquadFilterType::PeakMatched,
            BiquadFilterType::LowshelfOrf,
            BiquadFilterType::HighshelfOrf,
            BiquadFilterType::Lowpass,
            BiquadFilterType::Highpass,
            BiquadFilterType::AllPass,
            BiquadFilterType::Notch,
        ]
        .into_iter()
        .map(|kind| Biquad::new(kind, 100.0, 48_000.0, 1.0, -0.1))
        .collect();
        let (mut result, _) = fixture();
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&filters)];
        result.channel_results.get_mut("L").unwrap().biquads = filters;
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        scale_correction(
            &mut result,
            (0.25, 0.25),
            &Default::default(),
            48_000.0,
            dir.path(),
            &ProcessingMode::LowLatency,
            &store,
        )
        .unwrap();
        let retained = &result.channel_results["L"].biquads;
        assert_eq!(retained.len(), 4);
        let serialized: Vec<_> = retained
            .iter()
            .map(roomeq_engine::output::biquad_to_json)
            .collect();
        assert_eq!(
            serde_json::json!(serialized),
            result.channels["L"].plugins[0].parameters["filters"]
        );
        assert_eq!(retained[0].filter_type, BiquadFilterType::Lowpass);
        assert_eq!(retained[1].filter_type, BiquadFilterType::Highpass);
        assert_eq!(retained[2].filter_type, BiquadFilterType::AllPass);
        assert_eq!(retained[3].filter_type, BiquadFilterType::Notch);
    }

    #[test]
    fn correction_strength_scales_kautz_playback_weights_not_db_placeholder() {
        use num_complex::Complex64;
        use roomeq_engine::dsp_realization::{NoConvolutionIr, RealizedDsp};
        for fs in [44_100.0, 48_000.0, 96_000.0] {
            for sub in [false, true] {
                for strength in [0.0, 0.5, 1.0] {
                    let (mut result, _) = fixture();
                    let filter = serde_json::json!({
                        "topology": "kautz_filter", "filter_type": "peak",
                        "freq": 75.0, "q": 8.0, "db_gain": 0.0,
                        "kautz_sections": [
                            {"pole_freq": 75.0, "q": 8.0, "gain": -0.025},
                            {"pole_freq": 135.0, "q": 10.0, "gain": 0.018}
                        ]
                    });
                    result.channels.get_mut("L").unwrap().plugins = vec![
                        roomeq_engine::output::create_labeled_eq_plugin_from_filter_configs(
                            vec![filter],
                            "kautz_modal",
                        ),
                    ];
                    let original = result.channels["L"].clone();
                    let mut original_ir = NoConvolutionIr;
                    let mut before = RealizedDsp::new(&original, fs, &mut original_ir).unwrap();
                    let dir = tempfile::tempdir().unwrap();
                    let store = autoeq_artifacts::MemoryArtifactStore::new();
                    scale_correction(
                        &mut result,
                        if sub {
                            (1.0, strength)
                        } else {
                            (strength, 1.0)
                        },
                        &if sub {
                            [String::from("L")].into()
                        } else {
                            Default::default()
                        },
                        fs,
                        dir.path(),
                        &ProcessingMode::KautzModal,
                        &store,
                    )
                    .unwrap();
                    let mut selected_ir = NoConvolutionIr;
                    let mut selected =
                        RealizedDsp::new(&result.channels["L"], fs, &mut selected_ir).unwrap();
                    for frequency in [0.0, 25.0, 75.0, 100.0, 135.0, 200.0, 1000.0, fs / 2.0] {
                        let unity = Complex64::new(1.0, 0.0);
                        let expected =
                            unity + strength * (before.response_at(frequency).unwrap() - unity);
                        let actual = selected.response_at(frequency).unwrap();
                        assert!(
                            (actual - expected).norm() < 1e-10,
                            "{fs} Hz, sub={sub}, strength={strength}, f={frequency}: {actual:?} != {expected:?}"
                        );
                    }
                    let sections =
                        &result.channels["L"].plugins[0].parameters["filters"][0]["kautz_sections"];
                    assert_eq!(sections[0]["pole_freq"], 75.0);
                    assert_eq!(sections[0]["q"], 8.0);
                    assert_eq!(sections[1]["pole_freq"], 135.0);
                    assert_eq!(sections[1]["q"], 10.0);
                }
            }
        }
    }

    fn run_canonical_seeds(seeds: &[u64]) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (mut config, _) = crate::load_merged_config_strict(
            &root.join("data_tests/roomeq/generate/fem/small_stereo_2_2_mso/config.json"),
            Some(&root.join("data_tests/roomeq/generate/optimiser-config/small_stereo_2_2_mso/optimiser-iir.json")),
        ).unwrap();
        config.optimizer.algorithm = "autoeq:cmaes".into();
        config.optimizer.population = 20;
        config.optimizer.asymmetric_loss = false;
        config.optimizer.refine = true;
        config.optimizer.num_filters = 9;
        config.optimizer.max_db = config.optimizer.max_db.min(12.0);
        config.optimizer.max_iter = 600_000;
        config.optimizer.parallel_threads = Some(1);
        let mut failures = Vec::new();
        for &seed in seeds {
            config.optimizer.seed = Some(seed);
            let dir = tempfile::tempdir().unwrap();
            let result = match optimize_room(&config, 48000.0, None, Some(dir.path())) {
                Ok(result) => result,
                Err(error) => {
                    let evidence = root.join(format!(
                        "target/qa/canonical-mso-finalization-seed-{seed}-rejected.json"
                    ));
                    std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
                    std::fs::write(
                        &evidence,
                        serde_json::to_vec_pretty(&serde_json::json!({
                            "status": "optimization_failed", "seed": seed,
                            "error": error.to_string(),
                            "sample_rate_hz": 48000.0,
                            "config": config,
                        }))
                        .unwrap(),
                    )
                    .unwrap();
                    eprintln!("canonical seed {seed}: rejected: {error}");
                    failures.push(format!("seed {seed}: {error}"));
                    continue;
                }
            };
            // Preserve the delivered graph even if a later assertion fails.
            // This status is deliberately not a test-pass claim.
            let evidence = root.join(format!(
                "target/qa/canonical-mso-finalization-seed-{seed}.json"
            ));
            std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
            std::fs::write(
                &evidence,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "status": "workflow_returned_output", "seed": seed,
                    "after_final_seat_validation": result.to_dsp_chain_output(),
                    "sample_rate_hz": 48000.0,
                    "config": config,
                }))
                .unwrap(),
            )
            .unwrap();
            let acceptance = result.metadata.correction_acceptance.as_ref().unwrap();
            if !acceptance.accepted {
                let evidence = root.join(format!(
                    "target/qa/canonical-mso-finalization-seed-{seed}-rejected.json"
                ));
                std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
                std::fs::write(
                    &evidence,
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "status": "final_acceptance_rejected", "seed": seed,
                        "after_final_seat_validation": result.to_dsp_chain_output(),
                    }))
                    .unwrap(),
                )
                .unwrap();
                let failure = format!(
                    "seed {seed}: final acceptance rejected: {:?}; evidence={}",
                    acceptance.violations,
                    evidence.display()
                );
                eprintln!("{failure}");
                failures.push(failure);
                continue;
            }
            assert!(
                acceptance
                    .acoustic_quality
                    .as_ref()
                    .unwrap()
                    .training
                    .improvement_median_db
                    > 0.0
            );
            // This fixture declares stereo programme inputs, not native LFE.
            // Its two physical subs are destinations of L/R redirected bass.
            // Check identities (including duplicates), not just a row count.
            let graph = result
                .metadata
                .bass_management
                .as_ref()
                .and_then(|bass| bass.routing_graph.as_ref())
                .unwrap();
            let mut inputs = graph.input_channels.clone();
            inputs.sort();
            assert_eq!(inputs, ["L", "R"]);
            let seats = &acceptance.acoustic_quality.as_ref().unwrap().final_seats;
            let mut coverage: Vec<_> = seats
                .iter()
                .map(|seat| {
                    (
                        seat.partition.as_str(),
                        seat.logical_input.as_str(),
                        seat.seat_index,
                    )
                })
                .collect();
            coverage.sort();
            let expected: Vec<_> = ["L", "R"]
                .into_iter()
                .flat_map(|input| (0..5).map(move |seat| ("training", input, seat)))
                .collect();
            assert_eq!(coverage, expected);
            let electrical = crate::electrical_headroom::assess_final_graph(
                &result.to_dsp_chain_output(),
                48000.0,
                dir.path(),
                &config.optimizer.finalization,
            )
            .unwrap();
            assert!(
                electrical
                    .iter()
                    .all(|output| output.peak_amplitude <= 1.0 + 1e-7)
            );
            let evidence = root.join(format!(
                "target/qa/canonical-mso-finalization-seed-{seed}.json"
            ));
            std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
            std::fs::write(
                &evidence,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "status": "final_seat_checks_passed", "seed": seed,
                    "after_final_seat_validation": result.to_dsp_chain_output(),
                    "electrical_outputs": electrical,
                }))
                .unwrap(),
            )
            .unwrap();
            eprintln!(
                "canonical seed {seed}: accepted; evidence={}",
                evidence.display()
            );
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    fn fixture() -> (RoomOptimizationResult, RoomConfig) {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut curve = result.channel_results["L"].initial_curve.clone();
        curve.freq = ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 256);
        curve.spl = ndarray::Array1::from_elem(256, 80.0);
        curve.phase = Some(ndarray::Array1::zeros(256));
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = curve.clone();
        channel.final_curve = curve.clone();
        let chain = result.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&curve).into());
        chain.final_curve = Some((&curve).into());
        chain.target_curve = Some((&curve).into());
        let mut config = RoomConfig::default();
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 20000.0;
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
        );
        (result, config)
    }

    fn protected_scoring_checks(result: &RoomOptimizationResult) -> Vec<&StageCheck> {
        result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|outcome| &outcome.checks)
            .filter(|check| check.id.starts_with("protected_preset_scoring"))
            .collect()
    }

    fn run_selection(result: &mut RoomOptimizationResult, config: &RoomConfig) {
        let captures = seat_replay::capture_training(config).unwrap();
        let held_out = HashMap::new();
        let store = autoeq_artifacts::MemoryArtifactStore::new();
        let dir = tempfile::tempdir().unwrap();
        select(
            result,
            &captures,
            &held_out,
            config,
            48_000.0,
            dir.path(),
            &store,
        )
        .unwrap();
    }

    #[test]
    fn protected_scoring_rejects_a_harmful_switch_from_the_incumbent() {
        let (mut result, mut config) = fixture();
        config.optimizer.finalization.protected_preset_scoring = true;
        let correction = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            100.0,
            48_000.0,
            1.0,
            6.0,
        );
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(
                std::slice::from_ref(&correction),
            )];
        result.channel_results.get_mut("L").unwrap().biquads = vec![correction];
        run_selection(&mut result, &config);
        let checks = protected_scoring_checks(&result);
        assert!(
            checks
                .iter()
                .any(|check| check.id.starts_with("protected_preset_scoring_candidate_")),
            "scorer must record per-candidate checks, got {checks:?}"
        );
        assert!(
            checks.iter().all(|check| !check.passed
                || check
                    .diagnostic
                    .as_deref()
                    .is_some_and(|d| d.contains("\"worst_seat_improvement_db\":0.0")
                        || d.contains("\"selected\":false"))),
            "no harmful switch may be selected: {checks:?}"
        );
        let delivered_peak = result.channel_results["L"]
            .biquads
            .iter()
            .map(|filter| filter.db_gain.abs())
            .fold(0.0, f64::max);
        assert!(
            delivered_peak < 5.0,
            "harmful +6 dB peak must not be delivered, got {delivered_peak}"
        );
    }

    #[test]
    fn protected_scoring_delivers_a_useful_switch_from_the_incumbent() {
        let (mut result, mut config) = fixture();
        config.optimizer.finalization.protected_preset_scoring = true;
        // Measurement carries a +6 dB bump at 1 kHz (above the bass band, so
        // removing it is not useful-output loss); the proposed correction is
        // the matching cut, so the switch improves every fitting seat.
        let bump = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1000.0,
            48_000.0,
            1.0,
            6.0,
        );
        let mut measured = result.channel_results["L"].initial_curve.clone();
        for (freq, spl) in measured.freq.iter().zip(measured.spl.iter_mut()) {
            *spl += 20.0 * bump.complex_response(*freq).norm().log10();
        }
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = measured.clone();
        channel.final_curve = measured.clone();
        let chain = result.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&measured).into());
        chain.final_curve = Some((&measured).into());
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
        );
        let correction = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1000.0,
            48_000.0,
            1.0,
            -6.0,
        );
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(
                std::slice::from_ref(&correction),
            )];
        result.channel_results.get_mut("L").unwrap().biquads = vec![correction];
        run_selection(&mut result, &config);
        let checks = protected_scoring_checks(&result);
        assert!(
            checks.iter().any(|check| check.passed
                && check
                    .diagnostic
                    .as_deref()
                    .is_some_and(|d| d.contains("\"selected\":true"))),
            "useful switch must be scored feasible and selected: {checks:?}"
        );
        assert!(
            result.channel_results["L"]
                .biquads
                .iter()
                .any(|filter| filter.db_gain < -1.0),
            "the useful cut must be delivered"
        );
    }

    #[test]
    fn pending_native_acceptance_requires_measured_channels() {
        let (mut result, config) = fixture();
        result.channel_results.clear();
        result.metadata.correction_acceptance = None;
        let before = configured_acceptance_graph(&result);
        let dir = tempfile::tempdir().unwrap();
        let error =
            initialize_pending_native_acceptance(&mut result, &config, 48_000.0, dir.path())
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("initial native acceptance evidence unavailable")
        );
        assert!(result.metadata.correction_acceptance.is_none());
        assert_eq!(configured_acceptance_graph(&result), before);
    }

    #[test]
    fn physical_drive_spectral_candidate_replays_samples_and_respects_cut_budget() {
        let (mut result, mut config) = fixture();
        result.channels.get_mut("L").unwrap().plugins.clear();
        config.optimizer.processing_mode = ProcessingMode::LowLatency;
        config.optimizer.finalization.default_input_peak = 0.1;
        config.optimizer.finalization.physical_drive = Some(serde_json::from_value(serde_json::json!({
            "outputs": {"[\"channel\",\"L\"]": [{
                "quantity":"current_rms", "calibration_id":"synthetic", "reference_conditions_id":"load",
                "limit_conditions_id":"load", "sine_duration_seconds":1.0,
                "reference_output_peak":0.1, "linear_valid_output_peak":1.0,
                "frequencies_hz":[80.0,100.0], "demand_at_reference":[1.0,1.0], "limits":[0.9,0.9]
            }]}
        })).unwrap());
        let original = result.clone();
        let dir = tempfile::tempdir().unwrap();
        assert!(
            verify_declared_physical_drive(&mut result, &config, 48_000.0, dir.path()).is_err()
        );
        for mode in [
            ProcessingMode::LowLatency,
            ProcessingMode::Hybrid,
            ProcessingMode::MixedPhase,
        ] {
            config.optimizer.processing_mode = mode;
            result = original.clone();
            install_spectral_attenuation(&mut result, &config, 48_000.0, dir.path()).unwrap();
            verify_declared_physical_drive(&mut result, &config, 48_000.0, dir.path()).unwrap();
        }
        assert!(
            result.channels["L"].plugins.iter().any(|plugin| {
                plugin.parameters["label"] == "final_electrical_headroom_spectral"
            })
        );
        config.optimizer.finalization.max_attenuation_db = 0.1;
        let mut refused = original.clone();
        let initial_checks: Vec<_> = refused
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.checks)
            .cloned()
            .collect();
        let error =
            install_spectral_attenuation(&mut refused, &config, 48_000.0, dir.path()).unwrap_err();
        assert!(
            error.to_string().contains("exceeds attenuation budget"),
            "{error}"
        );
        let check = &refused.metadata.stage_outcomes.last().unwrap().checks[0];
        assert_eq!(check.id, "spectral_headroom_attenuation_budget");
        assert!(!check.passed);
        assert_eq!(check.limit, Some(0.1));
        let observed = check.observed.unwrap();
        assert!(observed > 0.1);
        let diagnostic: serde_json::Value =
            serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
        assert!(
            (diagnostic["signed_violation_margin"].as_f64().unwrap() - (observed - 0.1)).abs()
                < 1e-12
        );
        assert!(
            diagnostic["peak_frequency_hz"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
        assert!(error.to_string().contains("observed_cut_db="));
        assert!(error.to_string().contains("signed_violation_margin_db="));
        let mut captured = Vec::new();
        retain_failed_candidate_checks(&mut captured, &refused, &initial_checks);
        assert!(
            captured.contains(check),
            "early refusal lost the physical cut margin"
        );
        let once = captured.clone();
        retain_failed_candidate_checks(&mut captured, &refused, &initial_checks);
        assert_eq!(
            captured, once,
            "the same gate receipt must not be duplicated"
        );
    }

    #[test]
    fn rejected_trial_keeps_new_failed_seats_separate_from_earlier_trials() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let loss = |seat: usize, observed: f64| StageCheck {
            id: format!("correlated_bass:training:seat_{seat}:L+R"),
            kind: StageCheckKind::Quality,
            passed: observed <= 3.0,
            observed: Some(observed),
            limit: Some(3.0),
            diagnostic: Some("worst_hz=20.000000".into()),
        };
        let earlier = loss(0, 4.5);
        let new_failure = loss(1, 3.75);
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correlated_bass_acceptance".into(),
            status: StageStatus::Failed,
            checks: vec![earlier.clone()],
            advisories: Vec::new(),
        });
        let initial: Vec<_> = failed_stage_checks(&result).cloned().collect();
        result.metadata.stage_outcomes.last_mut().unwrap().checks =
            vec![earlier, new_failure.clone(), loss(2, 2.0)];

        let mut captured = Vec::new();
        retain_failed_candidate_checks(&mut captured, &result, &initial);
        assert_eq!(
            captured
                .iter()
                .filter(|c| c.id.starts_with("correlated_bass:"))
                .collect::<Vec<_>>(),
            [&new_failure]
        );
    }

    #[test]
    fn tiny_realized_improvement_returns_unchanged_baseline() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};
        let (mut source, mut config) = fixture();
        let target = source.channel_results["L"].initial_curve.clone();
        let peak = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, 0.08);
        let cut = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, -0.08);
        let response =
            autoeq_core::response::compute_peq_complex_response(&[peak], &target.freq, 48_000.0);
        let measured = autoeq_core::response::apply_complex_response(&target, &response);
        let channel = source.channel_results.get_mut("L").unwrap();
        channel.initial_curve = measured.clone();
        channel.final_curve = target.clone();
        channel.biquads = vec![cut];
        let chain = source.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&measured).into());
        chain.final_curve = Some((&target).into());
        chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&channel.biquads)];
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
        );
        let captures = seat_replay::capture_training(&config).unwrap();
        for floor in [0.25, 0.0] {
            let mut result = source.clone();
            config.optimizer.finalization.min_primary_improvement_db = floor;
            let dir = tempfile::tempdir().unwrap();
            select(
                &mut result,
                &captures,
                &HashMap::new(),
                &config,
                48_000.0,
                dir.path(),
                &autoeq_artifacts::MemoryArtifactStore::new(),
            )
            .unwrap();
            let report = result.metadata.correction_acceptance.as_ref().unwrap();
            if floor == 0.0 {
                assert_eq!(
                    report.outcome,
                    roomeq_model::RoomEqOutcome::Accepted,
                    "{report:?}"
                );
                assert!(
                    report.metrics.improvement_db > 0.0 && report.metrics.improvement_db < 0.04
                );
            } else {
                assert_eq!(
                    report.outcome,
                    roomeq_model::RoomEqOutcome::Unchanged,
                    "{report:?}"
                );
                assert!(
                    result.channels["L"].plugins.iter().all(|plugin| {
                        !matches!(plugin.plugin_type.as_str(), "eq" | "convolution")
                    }),
                    "{:?}",
                    result.channels["L"].plugins
                );
                assert!(result.channel_results["L"].biquads.is_empty());
                assert_eq!(report.metrics.improvement_db, 0.0);
                let margins: Vec<_> = result
                    .metadata
                    .stage_outcomes
                    .iter()
                    .flat_map(|stage| &stage.checks)
                    .filter(|check| !check.passed)
                    .filter_map(|check| check.diagnostic.as_ref())
                    .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                    .flat_map(|details| {
                        details["gate_checks"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default()
                    })
                    .filter(|gate| gate["id"] == "primary_improvement_below_floor")
                    .collect();
                assert!(
                    !margins.is_empty(),
                    "rejected corrections must retain numeric margins"
                );
                for margin in margins {
                    let observed = margin["observed"].as_f64().unwrap();
                    let limit = margin["limit"].as_f64().unwrap();
                    assert_eq!(limit, floor);
                    assert!(observed < limit);
                    let details: serde_json::Value =
                        serde_json::from_str(margin["diagnostic"].as_str().unwrap()).unwrap();
                    assert!(
                        (details["signed_violation_margin"].as_f64().unwrap() - (limit - observed))
                            .abs()
                            < 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn successful_final_replay_supersedes_historical_stage_reversion() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};
        let (mut result, mut config) = fixture();
        let target = result.channel_results["L"].initial_curve.clone();
        let peak = Biquad::new(BiquadFilterType::Peak, 3000.0, 48_000.0, 1.0, 6.0);
        let cut = Biquad::new(BiquadFilterType::Peak, 3000.0, 48_000.0, 1.0, -6.0);
        let response =
            autoeq_core::response::compute_peq_complex_response(&[peak], &target.freq, 48_000.0);
        let measured = autoeq_core::response::apply_complex_response(&target, &response);
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = measured.clone();
        channel.final_curve = target.clone();
        channel.pre_score = roomeq_engine::topology::compute_flat_loss(&measured, 20.0, 20000.0);
        channel.post_score = 0.0;
        channel.biquads = vec![cut];
        let chain = result.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&measured).into());
        chain.final_curve = Some((&target).into());
        chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&channel.biquads)];
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
        );
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_safety_previous_candidate".into(),
            status: StageStatus::Degraded,
            advisories: vec!["earlier correction was reverted".into()],
            checks: Vec::new(),
        });
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &autoeq_artifacts::MemoryArtifactStore::new(),
        )
        .unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(report.accepted, "{report:?}");
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Accepted);
        assert!(report.metrics.improvement_db > 0.0);
        assert!(report.violations.is_empty());
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .any(
                    |stage| stage.stage == "final_correction_safety_previous_candidate"
                        && stage.status == StageStatus::Degraded
                )
        );
    }

    pub(super) fn implicit_lfe_fixture() -> (RoomOptimizationResult, RoomConfig) {
        let (mut result, mut config) = fixture();
        result.channels.get_mut("L").unwrap().plugins.clear();
        let mut sub = result.channels["L"].clone();
        sub.channel = "Sub1".into();
        result.channels.insert("Sub1".into(), sub);
        config
            .speakers
            .insert("sub".into(), config.speakers["L"].clone());
        config.system = Some(roomeq_model::SystemConfig {
            model: roomeq_model::SystemModel::HomeCinema,
            speakers: HashMap::from([("L".into(), "L".into())]),
            subwoofers: Some(roomeq_model::SubwooferSystemConfig {
                config: roomeq_model::SubwooferStrategy::Single,
                routing: Default::default(),
                outputs: vec![roomeq_model::SubwooferOutput {
                    id: "Sub1".into(),
                    speaker: "sub".into(),
                }],
                crossover: Some("bass".to_string().into()),
            }),
            bass_management: Some(roomeq_model::BassManagementConfig::default()),
            ..Default::default()
        });
        config.crossovers = Some(HashMap::from([(
            "bass".into(),
            roomeq_model::CrossoverConfig {
                crossover_type: "LR24".into(),
                frequency: Some(80.0),
                frequencies: None,
                frequency_range: None,
            },
        )]));
        result.metadata.bass_management =
            roomeq_engine::home_cinema::bass_management_report(&config, None, false);
        assert!(result.metadata.bass_management.is_some());
        assert!(!result.channels.contains_key("LFE"));
        (result, config)
    }

    #[test]
    fn refused_alignment_restores_graph_and_retains_measured_crossover() {
        let (mut result, mut config) = implicit_lfe_fixture();
        config
            .system
            .as_mut()
            .unwrap()
            .speakers
            .insert("R".into(), "R".into());
        config
            .speakers
            .insert("R".into(), config.speakers["L"].clone());
        let mut right = result.channels["L"].clone();
        right.channel = "R".into();
        result.channels.insert("R".into(), right);
        let mut right_result = result.channel_results["L"].clone();
        right_result.name = "R".into();
        right_result.initial_curve.spl -= 2.0;
        right_result.final_curve = right_result.initial_curve.clone();
        result.channel_results.insert("R".into(), right_result);
        result.metadata.bass_management =
            roomeq_engine::home_cinema::bass_management_report(&config, None, false);
        for role in ["L", "R"] {
            result.deployed_source_curves.insert(
                role.into(),
                result.channel_results[role].initial_curve.clone(),
            );
        }
        // The louder left input requires alignment. At the crossover its sub
        // contribution is nearly opposite in phase to its main output.
        let sub = result
            .channels
            .get_mut("Sub1")
            .unwrap()
            .initial_curve
            .as_mut()
            .unwrap();
        sub.spl.fill(86.0);
        sub.phase.as_mut().unwrap().fill(170.0);
        let before = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut splices = Vec::new();
        let error = apply_final_channel_level_alignment_with_evidence(
            &mut result,
            &config,
            48_000.0,
            dir.path(),
            &mut splices,
        )
        .unwrap_err();
        assert!(error.to_string().contains("crossover underfill"), "{error}");
        assert_eq!(
            serde_json::to_value(result.to_dsp_chain_output()).unwrap(),
            before
        );
        let mut checks = Vec::new();
        record_rejected_crossover_checks(&mut checks, &splices);
        let [check] = checks.as_slice() else {
            panic!("expected one rejected splice: {checks:?}")
        };
        assert_eq!(check.id, "routed_crossover:L");
        assert!(!check.passed);
        assert_eq!(check.limit, Some(3.05));
        let observed = check.observed.unwrap();
        assert!(observed.is_finite() && observed > 3.05);
        let diagnostic: serde_json::Value =
            serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
        assert_eq!(diagnostic["cancellation"]["final_db"], observed);
        assert!(
            (40.0..=160.0).contains(
                &diagnostic["cancellation"]["final_worst_frequency_hz"]
                    .as_f64()
                    .unwrap()
            )
        );
        assert!(
            (diagnostic["signed_violation_margin"].as_f64().unwrap() - (observed - 3.05)).abs()
                < 1e-10
        );
    }

    #[test]
    fn terminal_alignment_replays_serialized_graph_instead_of_trusting_cached_success() {
        let (mut result, mut config) = implicit_lfe_fixture();
        config.optimizer.max_freq = 200.0;
        config
            .system
            .as_mut()
            .unwrap()
            .speakers
            .insert("R".into(), "R".into());
        config
            .speakers
            .insert("R".into(), config.speakers["L"].clone());
        let mut right = result.channels["L"].clone();
        right.channel = "R".into();
        result.channels.insert("R".into(), right);
        let mut right_result = result.channel_results["L"].clone();
        right_result.name = "R".into();
        result.channel_results.insert("R".into(), right_result);
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        let right_input = graph.input_channels.len();
        let right_output = graph.output_channels.len();
        let routes: Vec<_> = graph
            .routes
            .iter()
            .filter(|route| route.source_channel == "L")
            .cloned()
            .collect();
        graph.input_channels.push("R".into());
        graph.output_channels.push("R".into());
        for mut route in routes {
            route.source_channel = "R".into();
            route.source_index = right_input;
            route.pre_chain_channel = Some("R".into());
            if route.destination == "L" {
                route.destination = "R".into();
                route.destination_index = right_output;
                route.post_chain_channel = Some("R".into());
            }
            graph.routes.push(route);
        }
        let dir = tempfile::tempdir().unwrap();
        verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();

        let mut exported = result.to_dsp_chain_output();
        let mut gain = roomeq_engine::output::create_gain_plugin(-10.0);
        gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        exported.channels.get_mut("R").unwrap().plugins.push(gain);
        let exported: roomeq_model::DspGraph =
            serde_json::from_value(serde_json::to_value(exported).unwrap()).unwrap();
        result.channels = exported.channels;
        // Cached responses and the successful stage still describe matched
        // speakers. Only replay of the serialized controls exposes the fault.
        let error = verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path())
            .expect_err("a stale success must not authorize a changed graph");
        assert!(error.to_string().contains("10.000 dB"), "{error}");

        // An already rejected structural fallback remains inspectable with a
        // failed delivered check, rather than acquiring a false accepted stage.
        result.metadata.correction_acceptance = Some(roomeq_model::CorrectionAcceptanceReport {
            policy: roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
            runtime_policy: None,
            decision: roomeq_model::CorrectionDecision::IdentityFallback,
            accepted: false,
            outcome: roomeq_model::RoomEqOutcome::Unchanged,
            metrics: roomeq_model::CorrectionMetricSummary {
                auditory_frequency_measure: "erb_rate".into(),
                pre_target_weighted_rms_db: 1.0,
                post_target_weighted_rms_db: 1.0,
                improvement_db: 0.0,
                improvement_ratio: 0.0,
                post_p95_abs_residual_db: 1.0,
                post_worst_abs_residual_db: 1.0,
                correction_rms_db: 0.0,
                max_abs_correction_db: 0.0,
            },
            violations: Vec::new(),
            realized_processing: None,
            processing_fallback: None,
            observations: Vec::new(),
            reverted_stages: Vec::new(),
            acoustic_quality: None,
            realization_quality: None,
        });
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_selection".into(),
            status: StageStatus::Degraded,
            advisories: vec!["structural_baseline_published".into()],
            checks: Vec::new(),
        });
        verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
        let delivered = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_delivered_channel_alignment")
            .unwrap();
        assert_eq!(delivered.status, StageStatus::Degraded);
        assert!(delivered.checks.iter().any(|check| !check.passed));
        let acceptance = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!acceptance.accepted);
        assert_eq!(
            acceptance.decision,
            roomeq_model::CorrectionDecision::Rejected
        );
        assert!(
            acceptance
                .violations
                .contains(&"baseline_delivered_channel_level_spread".to_string())
        );
    }

    #[test]
    fn non_routed_refresh_replaces_stale_deployed_cache_before_level_alignment() {
        let (mut result, config) = fixture();
        let mut right_chain = result.channels["L"].clone();
        right_chain.channel = "R".into();
        result.channels.insert("R".into(), right_chain);
        let mut right_result = result.channel_results["L"].clone();
        right_result.name = "R".into();
        result.channel_results.insert("R".into(), right_result);
        // A stale success claims matched speakers while the serialized graph
        // carries a differential per-output headroom gain installed later.
        let matched = result.channel_results["L"].final_curve.clone();
        result.deployed_source_curves =
            HashMap::from([("L".into(), matched.clone()), ("R".into(), matched)]);
        let mut headroom = roomeq_engine::output::create_gain_plugin(-2.0);
        headroom.parameters["label"] = serde_json::json!("final_electrical_headroom");
        result.channels.get_mut("R").unwrap().plugins.push(headroom);

        let dir = tempfile::tempdir().unwrap();
        refresh_responses(&mut result, 48_000.0, dir.path()).unwrap();
        let spread = (result.deployed_source_curves["L"].spl[0]
            - result.deployed_source_curves["R"].spl[0])
            .abs();
        assert!(
            (spread - 2.0).abs() < 1e-9,
            "stale deployed cache survived refresh: {spread}"
        );

        let error = verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path())
            .expect_err("a stale matched cache must not authorize an imbalanced graph");
        assert!(error.to_string().contains("2.000 dB"), "{error}");

        let outcome =
            apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path())
                .unwrap();
        assert_eq!(outcome.status, StageStatus::Applied);
        assert!(
            outcome.advisories[0].contains("spread_before_db=2.000"),
            "{:?}",
            outcome.advisories
        );
        assert!(
            outcome.advisories[0].contains("spread_after_db=0.000"),
            "{:?}",
            outcome.advisories
        );
        // The delivered gate passes on the same realized playback.
        verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
    }

    #[test]
    fn non_routed_refresh_preserves_generic_driver_sentinel() {
        let (mut result, _) = fixture();
        result.channels.get_mut("L").unwrap().drivers = Some(Vec::new());
        assert!(result.deployed_source_curves.is_empty());
        let dir = tempfile::tempdir().unwrap();
        refresh_responses(&mut result, 48_000.0, dir.path()).unwrap();
        assert!(result.deployed_source_curves.is_empty());
    }

    #[test]
    fn headroom_attenuation_reaches_implicit_lfe_routes() {
        let (mut result, config) = implicit_lfe_fixture();
        let dir = tempfile::tempdir().unwrap();
        let assess = |result: &RoomOptimizationResult| {
            crate::electrical_headroom::assess_final_graph(
                &result.to_dsp_chain_output(),
                48000.0,
                dir.path(),
                &config.optimizer.finalization,
            )
            .unwrap()
        };
        let before = assess(&result);
        install_attenuation(&mut result, 20.0).unwrap();
        let after = assess(&result);
        assert!(result.channels["LFE"].initial_curve.is_none());
        assert!(result.channels["Sub1"].plugins.is_empty());
        for (before, after) in before.iter().zip(&after) {
            assert_eq!(before.output, after.output);
            assert!((before.peak_dbfs.unwrap() - after.peak_dbfs.unwrap() - 20.0).abs() < 1e-6);
        }
        assert!(after.iter().all(|output| output.peak_amplitude <= 1.0));
    }

    #[test]
    fn subwoofer_output_headroom_does_not_attenuate_main_input() {
        let (mut result, config) = implicit_lfe_fixture();
        let dir = tempfile::tempdir().unwrap();
        let assess = |result: &RoomOptimizationResult| {
            crate::electrical_headroom::assess_final_graph(
                &result.to_dsp_chain_output(),
                48_000.0,
                dir.path(),
                &config.optimizer.finalization,
            )
            .unwrap()
        };
        let before = assess(&result);
        let refusals = rejected_electrical_outputs(&before, &Default::default(), 0.0);
        let [refusal] = refusals.as_slice() else {
            panic!("expected only the subwoofer to exceed its ceiling: {refusals:?}");
        };
        assert_eq!(refusal.id, "sampled_physical_output:Sub1");
        assert!(!refusal.passed);
        assert_eq!(refusal.limit, Some(1.0));
        let peak = before
            .iter()
            .find(|output| output.output == "Sub1")
            .unwrap();
        assert!(peak.peak_amplitude > 1.0);
        assert_eq!(refusal.observed, Some(peak.peak_amplitude));
        let evidence: serde_json::Value =
            serde_json::from_str(refusal.diagnostic.as_ref().unwrap()).unwrap();
        assert_eq!(evidence["output"], "Sub1");
        assert!(
            (evidence["peak_frequency_hz"].as_f64().unwrap() - peak.peak_frequency_hz).abs() < 1e-9
        );
        assert!(
            (evidence["peak_dbfs"].as_f64().unwrap() - 20.0 * peak.peak_amplitude.log10()).abs()
                < 1e-9
        );
        assert_eq!(evidence["inputs"], serde_json::json!(peak.inputs));
        let protected_sub = std::collections::BTreeSet::from([String::from("Sub1")]);
        assert!(rejected_electrical_outputs(&before, &protected_sub, 0.0).is_empty());
        let main_plugins = result.channels["L"].plugins.clone();
        install_output_attenuation(&mut result, &before, 0.0).unwrap();
        assert_eq!(
            serde_json::to_value(&result.channels["L"].plugins).unwrap(),
            serde_json::to_value(main_plugins).unwrap()
        );
        let after = assess(&result);
        // A unity main route can exceed 1 by a few floating-point ulps.
        assert!(rejected_electrical_outputs(&after, &Default::default(), 0.0).is_empty());
        assert!(
            after
                .iter()
                .all(|output| output.peak_amplitude <= 1.0 + 1e-12),
            "{after:?}"
        );
        assert!(
            after
                .iter()
                .find(|output| output.output == "Sub1")
                .unwrap()
                .peak_amplitude
                <= 1.0
        );
        let main_peak = |rows: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak]| {
            rows.iter().find(|output| output.output == "L").unwrap().peak_amplitude
        };
        assert!((main_peak(&before) - main_peak(&after)).abs() < 1e-9);
    }

    #[test]
    fn spectral_headroom_attenuation_handles_implicit_lfe() {
        let (mut result, mut config) = implicit_lfe_fixture();
        config.optimizer.processing_mode = ProcessingMode::LowLatency;
        // A modest programme gain needs spectral correction without exhausting
        // the attenuation budget on the fixture's uncorrected redirected bass.
        config.system.as_mut().unwrap().bass_management =
            Some(roomeq_model::BassManagementConfig {
                lfe_playback_gain_db: 1.0,
                redirect_bass: false,
                ..Default::default()
            });
        result.metadata.bass_management =
            roomeq_engine::home_cinema::bass_management_report(&config, None, false);
        // Matrix construction already bounds its own LFE playback gain. Add
        // a downstream physical-output gain so this fixture really requires
        // spectral attenuation while LFE remains an implicit logical input.
        result
            .channels
            .get_mut("Sub1")
            .unwrap()
            .plugins
            .push(PluginConfigWrapper {
                plugin_type: "gain".into(),
                parameters: serde_json::json!({"gain_db": 1.0, "room_eq_stage": "post_route"}),
            });
        let dir = tempfile::tempdir().unwrap();
        let before = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            before.iter().any(|output| output.peak_dbfs.is_some_and(
                |peak| peak > config.optimizer.finalization.output_ceiling_dbfs + 1e-6
            )),
            "fixture must require headroom correction"
        );
        install_spectral_attenuation(&mut result, &config, 48000.0, dir.path()).unwrap();
        assert!(!result.channels["LFE"].plugins.is_empty());
        let outputs = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(outputs.iter().all(|output| {
            output.peak_dbfs.unwrap() <= config.optimizer.finalization.output_ceiling_dbfs + 1e-6
        }));
    }

    #[test]
    fn headroom_attenuation_still_rejects_missing_main_input() {
        let (mut result, _) = implicit_lfe_fixture();
        result.channels.remove("L");
        assert!(install_attenuation(&mut result, 6.0).is_err());
        assert!(!result.channels.contains_key("L"));
    }

    #[test]
    fn magnitude_only_identity_fallback_preserves_requested_safety_budgets() {
        for mode in [
            ProcessingMode::PhaseLinear,
            ProcessingMode::Hybrid,
            ProcessingMode::MixedPhase,
        ] {
            let (mut result, mut config) = fixture();
            config.optimizer.processing_mode = mode.clone();
            let mut curve = result.channel_results["L"].initial_curve.clone();
            curve.phase = None;
            let channel = result.channel_results.get_mut("L").unwrap();
            channel.initial_curve = curve.clone();
            channel.final_curve = curve.clone();
            result.channels.get_mut("L").unwrap().initial_curve = Some((&curve).into());
            config.speakers.insert(
                "L".into(),
                SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
            );
            let requested = roomeq_model::RuntimeAcceptancePolicy::for_output_class(
                mode.clone().runtime_output_class(),
            );
            let delivered =
                room_optimization_result::policy_for_delivered_graph(&result, requested.clone());
            let mut expected = requested;
            expected.output_class = roomeq_model::RuntimeOutputClass::LowLatencyIir;
            assert_eq!(
                serde_json::to_value(&delivered).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
            let captures = seat_replay::capture_training(&config).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let store = autoeq_artifacts::FsArtifactStore::new();
            // Begin with a processed candidate: restoration must replace its
            // stale phase-sensitive policy before fresh baseline seat replay.
            let peak = math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                120.0,
                48_000.0,
                2.0,
                -6.0,
            );
            result.channels.get_mut("L").unwrap().plugins =
                vec![roomeq_engine::output::create_eq_plugin(&[peak])];
            rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
            publish_baseline(
                &mut result,
                &captures,
                &HashMap::new(),
                &config,
                48_000.0,
                dir.path(),
                &store,
                "no_candidate_within_electrical_acoustic_limits",
                Vec::new(),
            )
            .unwrap();
            let report = result.metadata.correction_acceptance.as_ref().unwrap();
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Unchanged,
                "{mode:?}: {:?}",
                report.violations
            );
            assert!(baseline_has_safety_evidence(report));
            let temporal = &report.acoustic_quality.as_ref().unwrap().temporal;
            assert!(!temporal.phase_evidence_available);
            assert!(temporal.temporal_evidence_available);
            assert!(
                !report
                    .violations
                    .iter()
                    .any(|violation| violation == "phase_evidence_missing")
            );
        }
    }

    #[test]
    fn identity_phase_exemption_rejects_processing_and_structural_graphs() {
        let (result, _) = fixture();
        let requested = roomeq_model::RuntimeAcceptancePolicy::for_output_class(
            roomeq_model::RuntimeOutputClass::Hybrid,
        );
        for plugin_type in [
            "convolution",
            "allpass",
            "unknown_plugin",
            "gain",
            "crossover",
        ] {
            let mut processed = result.clone();
            processed.channels.get_mut("L").unwrap().plugins.push(
                roomeq_model::PluginConfigWrapper {
                    plugin_type: plugin_type.into(),
                    parameters: serde_json::json!({}),
                },
            );
            assert!(!room_optimization_result::is_plugin_free_identity(
                &processed
            ));
            assert_eq!(
                room_optimization_result::policy_for_delivered_graph(&processed, requested.clone())
                    .output_class,
                roomeq_model::RuntimeOutputClass::Hybrid
            );
        }
        let (structural, _) = implicit_lfe_fixture();
        assert!(!room_optimization_result::is_plugin_free_identity(
            &structural
        ));
        let mut drivers = result.clone();
        drivers.channels.get_mut("L").unwrap().drivers = Some(Vec::new());
        assert!(!room_optimization_result::is_plugin_free_identity(&drivers));
        let mut retained = result;
        retained.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![1.0]);
        assert!(!room_optimization_result::is_plugin_free_identity(
            &retained
        ));
    }

    #[test]
    fn configured_fallback_replaces_worse_optimized_structural_controls() {
        let (mut result, config) = fixture();
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        // This retained structural filter is not configured for the full-range
        // speaker. Removing EQ alone would preserve its large target regression.
        result.channels.get_mut("L").unwrap().plugins.push(
            roomeq_engine::output::create_crossover_plugin("LR24", 1000.0, "low"),
        );
        publish_baseline(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &autoeq_artifacts::MemoryArtifactStore::new(),
            "no_viable_correction",
            Vec::new(),
        )
        .unwrap();
        assert!(result.channels["L"].plugins.is_empty());
        let selection = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_correction_selection")
            .unwrap();
        assert!(
            selection
                .advisories
                .contains(&"fallback_controls=configured".into())
        );
        let competition = selection
            .checks
            .iter()
            .find(|check| check.id == "configured_fallback_competition")
            .unwrap();
        assert!(competition.passed, "{competition:?}");
        assert!(competition.observed.unwrap() < 1e-9);
        if let Some(structural_score) = competition.limit {
            assert!(structural_score > 1.0, "{competition:?}");
        }
        assert!(fallback_selection_score(&result).is_some());
        let mut unsafe_result = result.clone();
        unsafe_result
            .metadata
            .correction_acceptance
            .as_mut()
            .unwrap()
            .acoustic_quality
            .as_mut()
            .unwrap()
            .max_boost_db = 20.0;
        assert!(fallback_selection_score(&unsafe_result).is_none());
        let mut incomplete = result;
        incomplete
            .metadata
            .correction_acceptance
            .as_mut()
            .unwrap()
            .acoustic_quality
            .as_mut()
            .unwrap()
            .training
            .configured_baseline = None;
        assert!(fallback_selection_score(&incomplete).is_none());
    }

    #[test]
    fn alignment_strength_preserves_manual_calibration_and_safety_gains() {
        let (mut result, config) = fixture();
        let mut alignment = output::create_gain_plugin(-4.0);
        alignment.parameters["label"] = serde_json::json!("automatic_input_level_alignment");
        alignment.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        let manual = output::create_gain_plugin(-3.0);
        let mut safety = output::create_gain_plugin(-6.0);
        safety.parameters["label"] = serde_json::json!("final_electrical_headroom");
        safety.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        result.channels.get_mut("L").unwrap().plugins =
            vec![alignment, manual.clone(), safety.clone()];
        let dir = tempfile::tempdir().unwrap();
        scale_correction(
            &mut result,
            (0.5, 0.5),
            &Default::default(),
            48_000.0,
            dir.path(),
            &config.optimizer.processing_mode,
            &autoeq_artifacts::FsArtifactStore::new(),
        )
        .unwrap();
        let plugins = &result.channels["L"].plugins;
        assert_eq!(plugins[0].parameters["gain_db"], -2.0);
        assert_eq!(
            serde_json::to_value(&plugins[1]).unwrap(),
            serde_json::to_value(&manual).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&plugins[2]).unwrap(),
            serde_json::to_value(&safety).unwrap()
        );
        seat_replay::restore_structural_baseline(&mut result);
        assert_eq!(
            serde_json::to_value(&result.channels["L"].plugins).unwrap(),
            serde_json::to_value(vec![manual, safety]).unwrap()
        );
    }

    #[test]
    fn changed_configured_fallback_requires_actual_replay_qualification() {
        let (mut result, config) = fixture();
        let captures = seat_replay::capture_training(&config).unwrap();
        let held = HashMap::new();
        let dir = tempfile::tempdir().unwrap();
        let comparison = seat_replay::ConfiguredComparison::new(
            &result,
            &captures,
            &held,
            &config,
            48_000.0,
            dir.path(),
        );
        let configured = comparison.fallback_graph().unwrap();
        let reference = crate::final_ledger::processing_snapshot(&configured).unwrap();
        // A retained structural trim is an identity against itself, but changes
        // playback relative to the original configured graph.
        result.channels.get_mut("L").unwrap().plugins = vec![output::create_gain_plugin(-6.0)];
        rebuild(&mut result, &config, &held, 48_000.0, dir.path()).unwrap();
        let passed = publish_baseline_with_alignment(
            &mut result,
            &captures,
            &held,
            &config,
            48_000.0,
            dir.path(),
            &autoeq_artifacts::FsArtifactStore::new(),
            "fixture_fallback",
            Vec::new(),
            false,
        )
        .unwrap();
        assert!(passed);
        assert_eq!(
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .unwrap()
                .outcome,
            roomeq_model::RoomEqOutcome::Unchanged
        );
        comparison.attach(&mut result);
        let mut unqualified = result.clone();
        reconcile_configured_fallback_outcome(&mut result, Some(&reference), passed).unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::SafeFallback);
        assert!(!report.accepted);
        assert!(configured_reference_changed(
            report
                .acoustic_quality
                .as_ref()
                .unwrap()
                .training
                .configured_baseline
                .as_ref()
                .unwrap()
        ));

        reconcile_configured_fallback_outcome(&mut unqualified, Some(&reference), false).unwrap();
        let report = unqualified.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
        assert!(!report.accepted);
    }

    #[test]
    fn published_baseline_replays_identity_and_clears_candidate_evidence() {
        let (mut result, config) = fixture();
        let mut run: roomeq_engine::OptimizerRunEvidence =
            serde_json::from_value(serde_json::json!({
                "algorithm": "autoeq:cmaes",
                "termination": "converged",
                "converged": true,
                "best_effort": false,
                "status": "fixture convergence",
                "objective": 0.25,
                "evaluation_count": 123,
                "evaluation_limit": 500,
                "seed": 42,
                "max_constraint_violation": 0.0,
                "confidence": "high",
                "selected_for_output": true
            }))
            .unwrap();
        result
            .channel_results
            .get_mut("L")
            .unwrap()
            .optimizer_evidence = vec![run.clone()];
        room_optimization_result::refresh_optimizer_evidence(&mut result);
        assert_eq!(
            result
                .metadata
                .optimizer_evidence
                .as_ref()
                .unwrap()
                .confidence,
            roomeq_model::OptimizerConfidence::High
        );
        let peak = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            2.0,
            12.0,
        );
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&[peak])];
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        publish_baseline(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            "no_candidate_within_electrical_acoustic_limits",
            Vec::new(),
        )
        .unwrap();
        assert!(result.channels["L"].plugins.is_empty());
        assert!(result.channel_results["L"].biquads.is_empty());
        assert!(result.channel_results["L"].fir_coeffs.is_none());
        run.selected_for_output = false;
        assert_eq!(
            result.channel_results["L"].optimizer_evidence,
            vec![run.clone()]
        );
        let recorded = result.metadata.optimizer_evidence.as_ref().unwrap();
        assert_eq!(recorded.confidence, roomeq_model::OptimizerConfidence::Low);
        assert_eq!(
            recorded.runs_by_channel["L"],
            vec![roomeq_engine::report_adapter::to_optimizer_run_evidence(
                &run
            )]
        );
        assert_eq!(recorded.runs_by_channel["L"][0].evaluation_count, Some(123));
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!report.accepted);
        assert!(baseline_has_safety_evidence(report));
        // A safe fallback must still veto each independent acoustic safety
        // failure; an electrical output pass cannot clear these quantities.
        for gate in ["boost", "pre_ringing", "headroom", "missing_temporal"] {
            let mut unsafe_report = report.clone();
            let score = unsafe_report.acoustic_quality.as_mut().unwrap();
            match gate {
                "boost" => score.max_boost_db = 20.0,
                "pre_ringing" => score.temporal.pre_ringing_audible_db = Some(-10.0),
                "headroom" => score.temporal.available_headroom_db = Some(-20.0),
                "missing_temporal" => score.temporal.pre_ringing_audible_db = None,
                _ => unreachable!(),
            }
            assert!(!baseline_has_safety_evidence(&unsafe_report), "{gate}");
        }
        assert_eq!(
            report.decision,
            roomeq_model::CorrectionDecision::IdentityFallback
        );
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
        let score = report
            .acoustic_quality
            .as_ref()
            .expect("fallback must be replayed");
        assert!(!score.final_seats.is_empty());
        for seat in &score.final_seats {
            assert!(seat.improvement_db.abs() < 1e-9);
            assert!((seat.pre_weighted_rms_db - seat.post_weighted_rms_db).abs() < 1e-9);
        }
    }

    #[test]
    fn shared_stereo_eq_is_not_serial_overcorrection() {
        let (mut result, _) = fixture();
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            2.0,
            -6.0,
        );
        let eq = roomeq_engine::output::create_eq_plugin(&[filter]);
        result.channels.get_mut("L").unwrap().plugins = vec![eq.clone()];
        result
            .channels
            .insert("R".into(), result.channels["L"].clone());
        assert!(!has_repeated_eq_sections(&result));
        result.channels.get_mut("L").unwrap().plugins.push(eq);
        assert!(has_repeated_eq_sections(&result));
    }

    #[test]
    fn baseline_removes_complete_hybrid_stage_and_preserves_protection() {
        let (mut result, _) = fixture();
        let mark = |plugin| {
            roomeq_engine::topology::mark_plugin_correction_stage(
                plugin,
                roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE,
            )
        };
        let mut protection =
            roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Highpass,
                25.0,
                48_000.0,
                0.707,
                0.0,
            )]);
        protection.parameters["label"] = serde_json::json!("excursion_protection");
        let alignment = roomeq_engine::output::create_delay_plugin(2.0);
        result.channels.get_mut("L").unwrap().plugins = vec![
            protection.clone(),
            alignment.clone(),
            mark(roomeq_engine::output::create_band_split_plugin(
                300.0, "LR24",
            )),
            mark(roomeq_engine::output::create_convolution_plugin(
                "discarded.wav",
            )),
            mark(roomeq_engine::output::create_delay_plugin(10.0)),
            mark(roomeq_engine::output::create_band_merge_plugin(2)),
        ];
        seat_replay::restore_structural_baseline(&mut result);
        assert_eq!(
            serde_json::to_value(&result.channels["L"].plugins).unwrap(),
            serde_json::to_value(vec![protection, alignment]).unwrap()
        );
        sanity_check_result(&result).unwrap();
    }

    #[test]
    fn baseline_removes_spectral_level_fit_but_preserves_calibration_and_safety() {
        let (mut result, _) = fixture();
        let calibration = roomeq_engine::output::create_gain_plugin(-1.5);
        let alignment = roomeq_engine::spectral_align::SpectralAlignmentResult {
            lowshelf_gain_db: -2.0,
            highshelf_gain_db: 1.5,
            flat_gain_db: -11.0,
            residual_rms_db: 0.5,
        };
        let (eq, gain) =
            roomeq_engine::spectral_align::create_alignment_plugins(&alignment, 48_000.0);
        result.channels.get_mut("L").unwrap().plugins = vec![
            calibration.clone(),
            eq.expect("spectral shelves"),
            gain.expect("spectral level fit"),
        ];
        for label in [
            "post_dsp_input_level_alignment",
            "final_channel_level_alignment",
            "post_dsp_output_headroom_safety",
        ] {
            let mut derived = roomeq_engine::output::create_gain_plugin(-6.0);
            derived.parameters["label"] = serde_json::json!(label);
            result.channels.get_mut("L").unwrap().plugins.push(derived);
        }

        seat_replay::restore_structural_baseline(&mut result);

        // Spectral fit and derived alignment strip as rejected correction;
        // speaker calibration and deployed headroom safety stay structural.
        let mut expected_safety = roomeq_engine::output::create_gain_plugin(-6.0);
        expected_safety.parameters["label"] = serde_json::json!("post_dsp_output_headroom_safety");
        assert_eq!(
            serde_json::to_value(&result.channels["L"].plugins).unwrap(),
            serde_json::to_value(vec![calibration, expected_safety]).unwrap(),
            "rollback must not retain the rejected correction's broadband trim"
        );
    }

    #[test]
    fn selection_identity_is_unchanged_not_an_accepted_improvement() {
        let (mut result, config) = fixture();
        result.channels.get_mut("L").unwrap().plugins.clear();
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
        )
        .unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
        assert!(!report.accepted);
        assert!(report.metrics.improvement_db.abs() < 1e-9);
    }

    #[test]
    fn aligned_structural_baseline_is_flagged_only_when_every_replay_gate_passes() {
        for textured in [true, false] {
            let (mut result, mut config) = fixture();
            for (name, offset) in [("L", 0.8), ("R", 0.0)] {
                let mut measured = result.channel_results["L"].initial_curve.clone();
                measured.spl = measured.freq.mapv(|frequency| {
                    80.0 + offset
                        + if textured {
                            4.0 * (frequency.log2() * std::f64::consts::TAU).sin()
                        } else {
                            0.0
                        }
                });
                let mut channel = result.channel_results["L"].clone();
                channel.name = name.into();
                channel.initial_curve = measured.clone();
                channel.final_curve = measured.clone();
                let mut chain = result.channels["L"].clone();
                chain.channel = name.into();
                chain.plugins.clear();
                chain.initial_curve = Some((&measured).into());
                chain.final_curve = Some((&measured).into());
                result.channel_results.insert(name.into(), channel);
                result.channels.insert(name.into(), chain);
                config.speakers.insert(
                    name.into(),
                    SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
                );
            }
            let captures = seat_replay::capture_training(&config).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let store = autoeq_artifacts::FsArtifactStore::new();
            rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
            publish_baseline(
                &mut result,
                &captures,
                &HashMap::new(),
                &config,
                48_000.0,
                dir.path(),
                &store,
                "no_candidate_within_electrical_acoustic_limits",
                Vec::new(),
            )
            .unwrap();
            verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
            let report = result.metadata.correction_acceptance.as_mut().unwrap();
            super::super::validation_scorecard::align_report_metrics_to_scorecard(report);
            assert!(!report.accepted);
            if textured {
                assert_eq!(
                    report.outcome,
                    roomeq_model::RoomEqOutcome::SafeFallback,
                    "{report:?}"
                );
                assert!(report.metrics.improvement_db < 0.0);
                assert!(
                    report
                        .violations
                        .contains(&"baseline_structural_alignment_changes_response".into())
                );
            } else {
                assert_eq!(
                    report.outcome,
                    roomeq_model::RoomEqOutcome::Unchanged,
                    "{report:?}"
                );
                assert!(report.metrics.improvement_db.abs() < 1e-9);
                assert!(
                    !report
                        .violations
                        .contains(&"worst_position_regressed".into())
                );
                assert!(result.metadata.stage_outcomes.iter().any(|stage| {
                    stage.checks.iter().any(|check| {
                        check.id == "structural_baseline_optional_alignment_rejected"
                            && !check.passed
                    })
                }));
                let mut without_reference = result.clone();
                without_reference.metadata.stage_outcomes.retain(|stage| {
                    stage.stage != "structural_baseline_channel_alignment_reference"
                });
                verify_delivered_channel_alignment(
                    &mut without_reference,
                    &config,
                    48_000.0,
                    dir.path(),
                )
                .unwrap();
                assert_eq!(
                    without_reference
                        .metadata
                        .correction_acceptance
                        .as_ref()
                        .unwrap()
                        .outcome,
                    roomeq_model::RoomEqOutcome::Rejected
                );
                // The raw imbalance is allowed only while it is unchanged.
                result
                    .channels
                    .get_mut("L")
                    .unwrap()
                    .plugins
                    .push(roomeq_engine::output::create_gain_plugin(0.5));
                verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path())
                    .unwrap();
                assert_eq!(
                    result
                        .metadata
                        .correction_acceptance
                        .as_ref()
                        .unwrap()
                        .outcome,
                    roomeq_model::RoomEqOutcome::Rejected
                );
            }
        }
    }

    #[test]
    fn fallback_with_structural_gain_is_safe_and_not_reported_unchanged() {
        let (mut result, config) = fixture();
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_gain_plugin(6.0)];
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        // Evaluate the retained structural candidate itself. The publication
        // wrapper also competes with a separately gated configured graph.
        publish_baseline_with_alignment(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            "no_candidate_within_electrical_acoustic_limits",
            Vec::new(),
            true,
        )
        .unwrap();
        let outputs = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            outputs
                .iter()
                .all(|output| output.peak_dbfs.unwrap() <= 1e-6)
        );
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(
            report.outcome,
            roomeq_model::RoomEqOutcome::SafeFallback,
            "{report:#?}"
        );
        assert!(!report.accepted);
        assert!(
            report
                .violations
                .iter()
                .any(|v| v == "baseline_requires_safety_attenuation")
        );
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .flat_map(|stage| &stage.advisories)
                .any(|note| note.starts_with("baseline_safety_attenuation_db=6.000"))
        );
    }

    #[test]
    fn over_budget_structural_fallback_keeps_diagnostics_but_is_rejected() {
        let (mut result, mut config) = fixture();
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_gain_plugin(6.0)];
        config
            .optimizer
            .finalization
            .max_output_safety_attenuation_db
            .insert(serde_json::json!(["channel", "L"]).to_string(), 3.0);
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();

        // Evaluate the retained structural candidate itself. The publication
        // wrapper also competes with a separately gated configured graph.
        publish_baseline_with_alignment(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            "no_candidate_within_electrical_acoustic_limits",
            Vec::new(),
            true,
        )
        .unwrap();

        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("fallback keeps the correction report for inspection");
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Rejected);
        assert!(!report.accepted);
        assert!(
            report.violations.iter().any(|violation| {
                violation.starts_with("max_output_safety_attenuation_exceeded:")
            })
        );
        let budget_stage = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_output_safety_attenuation_budget")
            .expect("budget failure remains in the diagnostic output");
        assert_eq!(budget_stage.status, StageStatus::Degraded);
        assert!(budget_stage.checks.iter().any(|check| !check.passed));
        assert!(
            result.channels["L"].plugins.iter().any(|plugin| {
                plugin.parameters["room_eq_safety_gain"] == serde_json::json!(true)
            })
        );
    }

    #[test]
    fn electrical_attenuation_cannot_hide_in_single_seat_baseline() {
        let (mut result, config) = fixture();
        let mut correction_gain = roomeq_engine::output::create_gain_plugin(6.0);
        correction_gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        result.channels.get_mut("L").unwrap().plugins = vec![correction_gain];
        result
            .channels
            .get_mut("L")
            .unwrap()
            .target_curve
            .as_mut()
            .unwrap()
            .spl
            .fill(86.0);
        let captures = seat_replay::capture_training(&config).unwrap();
        let before = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            dir.path(),
            &store,
        )
        .unwrap();
        assert_ne!(
            serde_json::to_value(result.to_dsp_chain_output()).unwrap(),
            before,
            "an unsafe candidate must be replaced by the identity fallback"
        );
        assert!(result.channels["L"].plugins.is_empty());
        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("fallback retains an explicit acceptance report");
        assert!(!report.accepted);
        assert_eq!(
            report.decision,
            roomeq_model::CorrectionDecision::IdentityFallback
        );
        assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
        assert!(
            report.violations.iter().any(|violation| {
                matches!(
                    violation.as_str(),
                    "no_candidate_within_electrical_acoustic_limits"
                        | "no_candidate_with_meaningful_improvement"
                        | "audibility_regression_reverted"
                )
            }),
            "violations={:?}",
            report.violations
        );
        assert!(result.metadata.stage_outcomes.iter().any(|stage| {
            stage.stage == "final_correction_selection"
                && matches!(
                    stage.status,
                    roomeq_model::StageStatus::Applied | roomeq_model::StageStatus::Degraded
                )
        }));
    }

    #[test]
    fn declared_gain_allowance_delivers_electrically_bounded_final_graph() {
        let (mut result, mut config) = fixture();
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_gain_plugin(6.0)];
        result
            .channels
            .get_mut("L")
            .unwrap()
            .target_curve
            .as_mut()
            .unwrap()
            .spl
            .fill(86.0);
        config
            .optimizer
            .permitted_output_gain_db
            .insert("L".into(), -6.0);
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            dir.path(),
            &store,
        )
        .unwrap();
        let outputs = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(outputs.iter().all(|output| output.peak_amplitude <= 1.0));
        let quality = result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .acoustic_quality
            .as_ref()
            .unwrap();
        assert_eq!(quality.final_seats.len(), 1);
        assert!(quality.useful_output[0].mean_level_change_db < -5.99);
        assert_eq!(quality.useful_output[0].permitted_gain_db, -6.0);
    }

    #[test]
    fn cumulative_eq_refinement_preserves_useful_sub_correction() {
        let (mut result, mut config) = fixture();
        // This control tests gain-preserving bass refinement for a declared
        // bright spectral target. Default EPA favors the injected bass peak
        // over a flat spectrum and correctly refuses its removal separately.
        config.optimizer.epa_config = Some(roomeq_model::EpaConfig {
            target_sharpness: 1.8,
            evaluation_weight: 1.0,
            potency_weight: 0.0,
            activity_weight: 0.0,
            ..Default::default()
        });
        let peak = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            100.0,
            48000.0,
            0.7,
            6.0,
        );
        let source = result.channel_results["L"].initial_curve.clone();
        let mut acoustic = result.channels["L"].clone();
        acoustic.plugins = vec![roomeq_engine::output::create_eq_plugin(&[peak])];
        let measured =
            crate::ctc::apply_channel_dsp_chain_to_curve(&acoustic, &source, 48000.0).unwrap();
        result.channel_results.get_mut("L").unwrap().initial_curve = measured.clone();
        result.channels.get_mut("L").unwrap().initial_curve = Some((&measured).into());
        // This synthetic source has a known absolute flat target. Preserve its
        // level so removing the injected peak recovers the original spectrum.
        result
            .channels
            .get_mut("L")
            .unwrap()
            .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
            curve: (&source).into(),
            measurement_alignment_gain_db: 0.0,
        });
        let cut = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            100.0,
            48000.0,
            0.7,
            -6.0,
        );
        result.channels.get_mut("L").unwrap().plugins = vec![
            roomeq_engine::output::create_eq_plugin(&[cut.clone(), cut.clone()]),
        ];
        let mut sub_chain = result.channels["L"].clone();
        sub_chain.channel = "LFE".into();
        sub_chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&[cut])];
        result.channels.insert("LFE".into(), sub_chain);
        let mut sub_result = result.channel_results["L"].clone();
        sub_result.name = "LFE".into();
        result.channel_results.insert("LFE".into(), sub_result);
        config.speakers.insert(
            "LFE".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured.clone())),
        );
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
        );
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = autoeq_artifacts::FsArtifactStore::new();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            dir.path(),
            &store,
        )
        .unwrap();
        let quality = result
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .unwrap();
        assert!(quality.final_seats[0].improvement_db > 0.5, "{quality:?}");
        assert_eq!(quality.final_seats.len(), 2);
        assert!(
            quality
                .final_seats
                .iter()
                .all(|seat| seat.post_weighted_rms_db < 0.1)
        );
        assert!(
            quality.final_seats[0].post_weighted_rms_db
                < 0.1 * quality.final_seats[0].pre_weighted_rms_db,
            "{quality:?}"
        );
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .any(|stage| stage.stage == "final_correction_strength"
                    && stage.advisories.contains(&"selected_strength=0.5".into())
                    && stage.advisories.contains(&"selected_sub_strength=1".into()))
        );
    }
}

#[test]
fn runtime_sub_output_protection_is_terminal_and_keeps_linear_overload_evidence() {
    let (mut result, mut config) = tests::implicit_lfe_fixture();
    config.optimizer.finalization.subwoofer_limiter = true;
    let dir = tempfile::tempdir().unwrap();
    sub_output_limiter::install(&mut result, &config, 48_000.0).unwrap();
    let protected =
        sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization).unwrap();
    assert_eq!(
        protected,
        std::collections::BTreeSet::from(["Sub1".to_string()])
    );
    assert_eq!(
        result.channels["L"].plugins.last().unwrap().plugin_type,
        "delay"
    );
    assert_eq!(
        result.channels["Sub1"].plugins.last().unwrap().plugin_type,
        "limiter"
    );
    let outputs = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48_000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        outputs
            .iter()
            .find(|output| output.output == "Sub1")
            .unwrap()
            .peak_amplitude
            > 1.0
    );
    record_final_electrical_stage(
        &mut result,
        &outputs,
        &config.optimizer.finalization,
        "test".into(),
    )
    .unwrap();
    let stage = result.metadata.stage_outcomes.last().unwrap();
    assert!(stage.checks.iter().all(|check| check.passed));
    assert!(
        stage
            .checks
            .iter()
            .any(|check| check.id == "runtime_limiter_physical_output:Sub1")
    );
    install_output_attenuation_requirements(
        &mut result,
        &std::collections::BTreeMap::from([("Sub1".to_owned(), 6.0)]),
    )
    .unwrap();
    assert_eq!(
        sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization).unwrap(),
        protected
    );
    assert_eq!(
        result.channels["Sub1"].plugins.last().unwrap().plugin_type,
        "limiter"
    );
    let after = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48_000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    for (before, after) in outputs.iter().zip(&after) {
        assert_eq!(before.output, after.output);
        let expected = if before.output == "Sub1" {
            6.0 + 1e-6
        } else {
            0.0
        };
        assert!((before.peak_dbfs.unwrap() - after.peak_dbfs.unwrap() - expected).abs() < 1e-9);
    }
    result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(1.0));
    result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .plugins
        .last_mut()
        .unwrap()
        .parameters["room_eq_stage"] = serde_json::json!("post_route");
    assert!(
        sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization).is_err()
    );
}

#[cfg(test)]
mod configured_fallback_classification_tests {
    use super::*;

    fn comparison(
        improvement: Option<f64>,
        complete: bool,
    ) -> roomeq_model::ConfiguredBaselineComparison {
        roomeq_model::ConfiguredBaselineComparison {
            method: "configured_routing_unprocessed_captures_v1".into(),
            playback_graph_sha256: Some("a".repeat(64)),
            unavailable: Vec::new(),
            residuals: vec![roomeq_model::ConfiguredBaselineResidual {
                seat_index: 0,
                physical_outputs: vec!["L".into()],
                delivered_physical_outputs: vec!["L".into()],
                baseline_support: Vec::new(),
                delivered_support: Vec::new(),
                level_matched_epa: None,
                epa_unavailable: None,
                epa_spectral_flatness: None,
                score: roomeq_model::FrozenGridResidualEvidence {
                    logical_input: Some("L".into()),
                    curve_index: 0,
                    frequency_grid_sha256: "b".repeat(64),
                    baseline_samples_sha256: "c".repeat(64),
                    target_samples_sha256: "d".repeat(64),
                    sample_count: 128,
                    evaluated_band_hz: [20.0, 20000.0],
                    normalized_to_pre: true,
                    level_offset_db: 80.0,
                    relative_target_reference: None,
                    post_reference_gain_db: 0.0,
                    pre_weighted_rms_db: 6.2786,
                    post_weighted_rms_db: improvement.map(|delta| 6.2786 - delta),
                    improvement_db: improvement,
                    post_covers_baseline_grid: complete,
                },
            }],
        }
    }

    #[test]
    fn configured_changes_flag_marginal_identity_without_granting_benefit() {
        // The archived badroom marginal scores tied, while configured replay
        // regressed by 1.25 dB. Both signs represent changed playback, not an
        // unchanged identity; a positive change still does not grant acceptance.
        assert!(configured_reference_changed(&comparison(
            Some(-1.2523),
            true
        )));
        assert!(configured_reference_changed(&comparison(Some(0.44), true)));
        assert!(!configured_reference_changed(&comparison(
            Some(1e-12),
            true
        )));
        assert!(!configured_reference_changed(&comparison(Some(0.0), true)));
        assert!(!configured_reference_changed(&comparison(None, false)));
        assert!(!configured_reference_changed(&comparison(
            Some(f64::NAN),
            true
        )));
        assert!(!configured_reference_changed(&comparison(
            Some(-1.2523),
            false
        )));
    }
}
