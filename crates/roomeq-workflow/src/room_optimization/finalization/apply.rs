
use super::super::*;
use super::failed::failed;
use super::failed::refresh_responses;
use super::install::install_attenuation;
use super::install::install_output_attenuation_requirements;
use super::install::install_spectral_attenuation;
use super::helpers::finalizer_signal_path_projection;
use super::types::CorrectionSafetyGateContext;

/// Apply the correction safety gate and refresh derived Home Cinema gains if
/// that gate changed the candidate's signal path.
pub(super) fn apply_safety_gate_with_level_recalibration(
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

pub(super) fn apply_trial_output_attenuation_and_safety_gate(
    candidate: &mut RoomOptimizationResult,
    required: &std::collections::BTreeMap<String, f64>,
    physical_requires_attenuation: bool,
    attenuation_mode: &str,
    attenuation_db: f64,
    context: &CorrectionSafetyGateContext<'_>,
) -> Result<()> {
    super::attenuation_budget::check(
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
        let sub_cuts =
            super::attenuation_budget::sub_requirements(candidate, context.config, required);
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
