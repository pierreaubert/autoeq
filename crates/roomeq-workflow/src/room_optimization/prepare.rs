
use super::apply::apply_final_channel_level_alignment;
use super::apply::apply_final_correction_safety_gate_preserving_routed_crossover;
use super::helpers::prepare_room_config_with_frequency_samples;
use super::refresh::refresh_non_routed_deployed_source_curves;
use super::room_optimization_progress::SharedPipelineObserver;
use super::room_optimization_progress::emit_pipeline_event;
pub use super::room_optimization_result::*;
use roomeq_engine::{PipelineEvent, PipelineObserver, PipelineStepId};
use roomeq_model::{AutoeqError, ProcessingMode, Result, RoomConfig, StageOutcome, StageStatus};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(super) fn prepare_room_optimization_with_frequency_samples(
    config: &RoomConfig,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
) -> Result<(SharedPipelineObserver, RoomConfig)> {
    let observer_shared: SharedPipelineObserver = Arc::new(Mutex::new(observer));

    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::started(
            PipelineStepId::ConfigPreparation,
            "Preparing room optimization configuration",
        ),
    )?;

    // Validate the raw config before policy adaptation fills defaults:
    // adaptation helpers are NaN-sensitive and an explicit invalid value
    // (e.g. a NaN deadband with override_existing) must fail here instead
    // of being silently overwritten by a preset. The full production
    // validation still runs after preparation.
    let raw_validation = roomeq_model::validation_rules::validate_room_config(config);
    if !raw_validation.is_valid {
        return Err(AutoeqError::OptimizationFailed {
            message: format!(
                "Configuration validation failed with {} errors: {}",
                raw_validation.errors.len(),
                raw_validation.errors.join("; ")
            ),
        });
    }

    let config = prepare_room_config_with_frequency_samples(config, frequency_samples);

    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::completed(
            PipelineStepId::ConfigPreparation,
            "Room optimization configuration prepared",
        ),
    )?;

    Ok((observer_shared, config))
}

#[allow(clippy::too_many_arguments)]
// Inner assembly may retain a rejected graph only as a refinement seed. The
// public pipeline must pass finalization::select before publishing any result.
pub(super) fn prepare_cumulative_correction(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Result<()> {
    // Routed replay already retains its rejected pre-gate graph on failure.
    // Unrouted stage reversions also need their original kernels available to
    // finalization's bounded-strength search, rather than only an identity seed.
    let refinement_seed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_none()
        .then(|| result.clone());
    let gate_result = apply_final_correction_safety_gate_preserving_routed_crossover(
        result,
        sample_rate,
        smoothing_n,
        evaluation_band,
        sidecar_dir,
        processing_mode,
        group_delay_budget_ms,
    );
    if gate_result.is_ok()
        && let Some(mut seed) = refinement_seed
        && !super::finalization::same_correction_kernels(&seed, result)
    {
        // The restored graph must have its own replayed carriers. Never keep
        // the gate's identity curves or revive an unreadable FIR resource.
        if let Err(error) =
            refresh_non_routed_deployed_source_curves(&mut seed, sample_rate, sidecar_dir)
        {
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "correction_refinement_seed_unavailable".into(),
                status: StageStatus::Degraded,
                advisories: vec![error.to_string()],
                checks: Vec::new(),
            });
        } else {
            let mut acceptance = result.metadata.correction_acceptance.take();
            if let Some(report) = acceptance.as_mut() {
                report.accepted = false;
                report.decision = roomeq_model::CorrectionDecision::Rejected;
                report.refresh_outcome();
            }
            let outcomes = std::mem::take(&mut result.metadata.stage_outcomes);
            *result = seed;
            result.metadata.correction_acceptance = acceptance;
            result.metadata.stage_outcomes = outcomes;
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "correction_seed_requires_final_refinement".into(),
                status: StageStatus::Degraded,
                advisories: vec![
                    "pre_gate_correction_kernels_retained_only_as_rejected_refinement_seed".into(),
                    "every_trial_requires_independent_final_safety_and_physical_seat_replay".into(),
                ],
                checks: Vec::new(),
            });
        }
    }
    if let Err(error) = gate_result {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "correction_candidate_requires_final_refinement".into(),
            status: StageStatus::Degraded,
            advisories: vec![error.to_string()],
            checks: Vec::new(),
        });
    }
    Ok(())
}

pub(super) fn prepare_final_channel_level_alignment(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> StageOutcome {
    apply_final_channel_level_alignment(result, config, sample_rate, sidecar_dir).unwrap_or_else(
        |error| StageOutcome {
            stage: "channel_level_candidate_requires_final_refinement".into(),
            status: StageStatus::Degraded,
            advisories: vec![error.to_string()],
            checks: Vec::new(),
        },
    )
}
