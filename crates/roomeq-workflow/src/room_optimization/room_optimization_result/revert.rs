
use super::captured_branch_latency::capture_branch_latency;
use super::captured_branch_latency::reinstall_orphaned_latency_alignment;
use super::helpers::excursion_aware_band;
use super::helpers::supporting_source_output_names;
use crate::chain_realization::*;
pub use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::ChannelDspChain;
use std::collections::BTreeSet;
use std::path::Path;

pub(in super::super) fn revert_all_correction_stages(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    include_graph_routed_bass: bool,
) -> Vec<String> {
    let supporting_source_outputs = supporting_source_output_names(result);
    let names: Vec<_> = result.channel_results.keys().cloned().collect();
    let captured_latency = capture_branch_latency(result);
    let mut reverted = Vec::new();
    for name in names {
        if supporting_source_outputs.contains(&name) {
            continue;
        }
        let Some(existing_chain) = result.channels.get(&name) else {
            continue;
        };
        if !include_graph_routed_bass && is_graph_routed_bass_output(existing_chain) {
            continue;
        }
        let stages = correction_stages(existing_chain);
        if stages.is_empty() {
            continue;
        }
        let mut chain = existing_chain.clone();
        for stage in &stages {
            remove_correction_stage(&mut chain, *stage);
        }
        let initial = result.channel_results[&name].initial_curve.clone();
        let Ok(final_curve) =
            apply_logical_channel_chain(&chain, &initial, sample_rate, sidecar_dir)
        else {
            continue;
        };
        let mut target = chain
            .target_curve
            .clone()
            .map(roomeq_model::Curve::from)
            .unwrap_or_else(|| {
                let mean = initial.spl.mean().unwrap_or(0.0);
                let mut target = initial.clone();
                target.spl.fill(mean);
                target.phase = None;
                target
            });
        if chain.target_curve.is_none() {
            align_target_level(&initial, &mut target);
        }
        let _post_score = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &final_curve,
            &target,
            smoothing_n,
            excursion_aware_band(&chain, evaluation_band),
        )
        .map(|report| report.metrics.post_target_weighted_rms_db)
        .unwrap_or(result.channel_results[&name].pre_score);
        if let Some(channel) = result.channel_results.get_mut(&name) {
            channel.final_curve = final_curve.clone();
            // See the stage-revert path above: preserve the topology metric's
            // units and report a conservative identity-equivalent score.
            channel.post_score = channel.pre_score;
            channel.biquads.clear();
            channel.fir_coeffs = None;
        }
        chain.final_curve = Some((&final_curve).into());
        chain.eq_response = None;
        result.channels.insert(name.clone(), chain);
        reverted.extend(
            stages
                .into_iter()
                .map(|stage| format!("{name}:{}", stage.as_str())),
        );
    }
    reinstall_orphaned_latency_alignment(result, &captured_latency);
    reverted
}

pub(super) fn revert_regressed_correction_stages(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> Option<(
    ChannelDspChain,
    roomeq_model::Curve,
    BTreeSet<CorrectionStage>,
    roomeq_engine::quality::CorrectionAcceptanceReport,
)> {
    let mut remaining_stages = correction_stages(chain);
    let routed_baseline = routed_baseline_curve(chain, initial, sample_rate)?;
    let mut active_chain = chain.clone();
    let mut active_curve =
        apply_logical_channel_chain(&active_chain, initial, sample_rate, sidecar_dir).ok()?;
    let active_acceptance_curve =
        remove_routing_transfer(initial, &routed_baseline, &active_curve)?;
    let mut active_report = evaluate_passband_correction_acceptance(
        chain,
        initial,
        &active_acceptance_curve,
        target,
        smoothing_n,
        evaluation_band,
    )?;
    let mut reverted = BTreeSet::new();

    loop {
        let mut removed_stage = false;
        for stage in remaining_stages.iter().copied().collect::<Vec<_>>() {
            let mut candidate_chain = active_chain.clone();
            remove_correction_stage(&mut candidate_chain, stage);
            let candidate_curve =
                apply_logical_channel_chain(&candidate_chain, initial, sample_rate, sidecar_dir)
                    .ok()?;
            let candidate_acceptance_curve =
                remove_routing_transfer(initial, &routed_baseline, &candidate_curve)?;
            let candidate_report = evaluate_passband_correction_acceptance(
                &candidate_chain,
                initial,
                &candidate_acceptance_curve,
                target,
                smoothing_n,
                evaluation_band,
            )?;
            log::debug!(
                "Correction-stage safety {:?}: pre target RMS {:.4} dB, active {:.4} dB, without stage {:.4} dB",
                stage,
                active_report.metrics.pre_target_weighted_rms_db,
                active_report.metrics.post_target_weighted_rms_db,
                candidate_report.metrics.post_target_weighted_rms_db,
            );
            if candidate_report.metrics.post_target_weighted_rms_db
                + (active_report.metrics.pre_target_weighted_rms_db.abs() * 1e-6).max(1e-9)
                < active_report.metrics.post_target_weighted_rms_db
            {
                active_chain = candidate_chain;
                active_curve = candidate_curve;
                active_report = candidate_report;
                reverted.insert(stage);
                remaining_stages.remove(&stage);
                removed_stage = true;
                break;
            }
        }
        if !removed_stage {
            break;
        }
    }

    (!reverted.is_empty()).then_some((active_chain, active_curve, reverted, active_report))
}
