
use super::super::*;
use super::failed::failed;
use super::helpers::sampled_physical_output_check;

pub(super) fn record_output_safety_attenuation_budget(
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

pub(super) fn finish_ctc_without_room_seat_evidence(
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

pub(super) fn record_rejected_crossover_checks(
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

pub(super) fn record_final_electrical_stage(
    result: &mut RoomOptimizationResult,
    outputs: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak],
    policy: &roomeq_model::FinalizationConfig,
    detail: String,
) -> Result<()> {
    let protected = super::sub_output_limiter::protected_outputs(result, policy)?;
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
