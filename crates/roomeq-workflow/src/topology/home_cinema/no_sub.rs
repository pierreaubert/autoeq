//! Home-cinema workflow optimization when no subwoofer is present.

use super::super::bass_management::*;
use super::super::run::run_channel_via_generic_path_with_frequency_samples;
use super::super::types::WorkflowAssembly;
use super::super::workflow::workflow_stage_event;
use super::consts::BASS_MANAGEMENT_LOG_TARGET;
use log::info;
use rayon::prelude::*;
use roomeq_engine::error::Result;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_engine::topology::align_channels_to_lowest;
use roomeq_engine::{
    Curve, PipelineStepId, PipelineStepStatus, home_cinema as engine_home_cinema, output,
};
use roomeq_model::{OptimizationMetadata, RoomConfig, SystemConfig};
use std::collections::HashMap;

#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_home_cinema_no_sub(
    config: &RoomConfig,
    sys: &SystemConfig,
    main_roles: &[String],
    curves: &HashMap<String, Curve>,
    sample_rate: f64,
    output_dir: &std::path::Path,
    assembly: &mut WorkflowAssembly<'_, '_, '_>,
    total_channels: usize,
) -> Result<RoomOptimizationResult> {
    // Level alignment: mains measured from 100 Hz to 2000 Hz
    let mut ranges = HashMap::new();
    for role in main_roles {
        ranges.insert(role.clone(), (100.0, 2000.0));
    }
    let gains = align_channels_to_lowest(curves, &ranges);

    let mut channel_chains = HashMap::new();
    let mut channel_results = HashMap::new();
    let mut pre_scores = Vec::new();
    let mut post_scores = Vec::new();
    let mut multi_seat_rejections: HashMap<String, Vec<String>> = HashMap::new();

    let max_iterations = config.optimizer.max_iter;
    let progress_factory = assembly.progress_factory;
    let probe_arrival_overrides = assembly.probe_arrival_overrides;
    let frequency_samples = assembly.frequency_samples;
    let channel_outputs: Result<Vec<_>> = main_roles
        .par_iter()
        .enumerate()
        .map(|(channel_index, role)| {
            let gain = *gains.get(role).unwrap_or(&0.0);
            let source = resolve_single_source(role, config, sys)?;

            info!(target: BASS_MANAGEMENT_LOG_TARGET, "  Optimizing '{}' with alignment gain {:.2} dB", role, gain);

            let (chain, ch_result, pre_score, post_score, _fir, multiseat_rejection) =
                run_channel_via_generic_path_with_frequency_samples(
                    role,
                    source,
                    config,
                    gain,
                    sample_rate,
                    output_dir,
                    &progress_factory,
                    channel_index,
                    total_channels,
                    max_iterations,
                    probe_arrival_overrides,
                    frequency_samples,
                )?;

            info!(target: BASS_MANAGEMENT_LOG_TARGET,
                "  '{}' pre_score={:.4} post_score={:.4}",
                role, pre_score, post_score
            );

            Ok((
                role.clone(),
                chain,
                ch_result,
                pre_score,
                post_score,
                multiseat_rejection,
            ))
        })
        .collect();
    for (role, chain, ch_result, pre_score, post_score, multiseat_rejection) in channel_outputs? {
        if let Some(advisories) = multiseat_rejection {
            multi_seat_rejections.insert(role.clone(), advisories);
        }
        channel_chains.insert(role.clone(), chain);
        channel_results.insert(role, ch_result);
        pre_scores.push(pre_score);
        post_scores.push(post_score);
    }
    workflow_stage_event(
        &mut assembly.stage_callback,
        PipelineStepId::GenericChannelOptimization,
        PipelineStepStatus::Completed,
        "Optimized home-cinema channels",
        0.90,
    )?;

    let avg_pre = pre_scores.iter().sum::<f64>() / pre_scores.len() as f64;
    let avg_post = post_scores.iter().sum::<f64>() / post_scores.len() as f64;

    info!(target: BASS_MANAGEMENT_LOG_TARGET,
        "Average pre-score: {:.4}, post-score: {:.4}",
        avg_pre, avg_post
    );

    let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
    let epa_per_channel = output::compute_epa_per_channel(&channel_chains, &epa_cfg);
    let epa_multichannel = output::compute_epa_multichannel(&channel_chains, &epa_cfg);
    let multi_seat_correction = Some(
        crate::home_cinema::multi_seat_correction_report_with_frequency_samples(
            config,
            &channel_results,
            Some(&multi_seat_rejections),
            assembly.frequency_samples,
        ),
    );
    Ok(RoomOptimizationResult {
        finalized_decisions: None,
        channels: channel_chains,
        channel_results,
        deployed_source_curves: HashMap::new(),
        combined_pre_score: avg_pre,
        combined_post_score: avg_post,
        metadata: OptimizationMetadata {
            final_convolution_sha256: None,
            pre_score: avg_pre,
            post_score: avg_post,
            algorithm: config.optimizer.algorithm.clone(),
            loss_type: Some(config.optimizer.loss_type.clone()),
            iterations: config.optimizer.max_iter,
            timestamp: chrono::Utc::now().to_rfc3339(),
            inter_channel_deviation: None,
            epa_per_channel,
            epa_multichannel,
            group_delay: None,
            mixed_phase_per_channel: None,
            perceptual_metrics: None,
            home_cinema_layout: Some(engine_home_cinema::analyze_layout(config)),
            multi_seat_coverage: Some(crate::home_cinema::multi_seat_coverage(config)),
            multi_seat_correction,
            bass_management: None,
            timing_diagnostics: None,
            ctc: None,
            perceptual_policy: None,
            bootstrap_uncertainty: None,
            validation_bundle: None,
            supporting_source: None,
            correction_acceptance: None,
            audibility_veto: None,
            veto_adjudication: None,
            optimizer_evidence: None,
            stage_outcomes: Vec::new(),
            qa_seed_distribution: None,
            effective_config: None,
            t60_flatness_tolerance_s: config.report_t60_tolerance_s(),
            operation_gates: None,
            provisional_decisions: Vec::new(),
            epa_provenance: None,
            playback_summary: None,
            ..Default::default()
        },
    })
}
