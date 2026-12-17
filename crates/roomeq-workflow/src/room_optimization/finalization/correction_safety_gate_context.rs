use super::super::misc_mod::group_delay_budget_ms;
use super::super::*;
use super::apply::apply_safety_gate_with_level_recalibration;
use super::failed::refresh_responses;
use super::helpers::preserve_safety_reversion_decision;
use super::helpers::temporal_replay_inputs;
use super::types::CorrectionSafetyGateContext;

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
