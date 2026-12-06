
use super::super::misc_mod::group_delay_budget_ms;
use super::super::*;
use super::apply::apply_safety_gate_with_level_recalibration;
#[cfg(test)]
use super::apply::apply_trial_output_attenuation_and_safety_gate;
use super::failed::refresh_responses;
use super::helpers::preserve_safety_reversion_decision;
use super::helpers::temporal_replay_inputs;
use super::types::CorrectionSafetyGateContext;
#[cfg(test)]
use super::types::prepare_candidate;

#[cfg(test)]
pub(in super::super) fn run_full_strength_output_attenuation_trial_for_test(
    original: &RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<(
    RoomOptimizationResult,
    std::collections::BTreeMap<String, f64>,
)> {
    let store = crate::artifacts::MemoryArtifactStore::new();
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
    let protected = super::sub_output_limiter::protected_outputs(
        &prepared.result,
        &config.optimizer.finalization,
    )?;
    let electrical: Vec<_> = prepared
        .electrical
        .iter()
        .filter(|output| !protected.contains(&output.output))
        .cloned()
        .collect();
    let required = super::physical_drive::combined_attenuations(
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

pub(in super::super) fn rebuild(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    validation: &HashMap<String, Vec<Curve>>,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    if super::super::validation_scorecard::needs_native_routed_acceptance(result)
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
        super::super::validation_scorecard::attach_validation_scorecard(
            result,
            validation,
            fs,
            roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
            config.optimizer.processing_mode.clone(),
        )?;
    }
    if super::super::validation_scorecard::needs_native_routed_acceptance(result) {
        super::super::validation_scorecard::defer_native_routed_acceptance(result);
    } else {
        preserve_safety_reversion_decision(result);
    }
    Ok(())
}
