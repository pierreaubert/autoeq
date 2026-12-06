// Stereo 2.0 workflow executor.

use super::bass_management::resolve_single_source;
use super::run::run_channel_via_generic_path_with_frequency_samples;
use super::supporting_source::{
    load_single_source_curves_with_frequency_samples, partition_roles,
    process_supporting_source_channels_with_frequency_samples,
};
use super::types::{WorkflowAssembly, WorkflowExecutor};
use super::workflow::workflow_stage_event;
use log::info;
use rayon::prelude::*;
use roomeq_engine::error::Result;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_engine::topology::align_channels_to_lowest;
use roomeq_engine::{PipelineStepId, PipelineStepStatus};
use roomeq_model::OptimizationMetadata;
use std::collections::HashMap;

pub(super) struct Stereo20Executor;

impl WorkflowExecutor for Stereo20Executor {
    fn execute<'cfg, 'p, 's>(
        &self,
        assembly: &mut WorkflowAssembly<'cfg, 'p, 's>,
    ) -> Result<RoomOptimizationResult> {
        let config = assembly.config;
        let sys = assembly.sys;
        let sample_rate = assembly.sample_rate;
        let output_dir = assembly.output_dir;

        info!("Running Stereo 2.0 Optimization Workflow");

        // 1. Partition roles into single-source and supporting-source channels.
        let (single_roles, _supporting_roles) = partition_roles(config, sys)?;

        // 2. Load single-source measurements
        let curves = load_single_source_curves_with_frequency_samples(
            config,
            sys,
            &single_roles,
            assembly.frequency_samples,
        )?;

        // 3. Alignment
        let mut ranges = HashMap::new();
        for role in curves.keys() {
            ranges.insert(role.clone(), (100.0, 2000.0));
        }
        let gains = align_channels_to_lowest(&curves, &ranges);

        // 4. Optimization — delegate each single channel to the generic path so features apply.
        let mut channel_chains = HashMap::new();
        let mut channel_results = HashMap::new();
        let mut pre_scores = Vec::new();
        let mut post_scores = Vec::new();

        let total_channels = single_roles.len();
        let max_iterations = config.optimizer.max_iter;
        let progress_factory = assembly.progress_factory;
        let probe_arrival_overrides = assembly.probe_arrival_overrides;
        let frequency_samples = assembly.frequency_samples;
        let channel_outputs: Result<Vec<_>> = single_roles
            .par_iter()
            .enumerate()
            .map(|(channel_index, role)| {
                let gain = *gains.get(role).unwrap_or(&0.0);
                let source = resolve_single_source(role, config, sys)?;

                info!("  Optimizing '{}' with alignment gain {:.2} dB", role, gain);

                let (chain, ch_result, pre_score, post_score, _fir, _multiseat_rejection) =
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

                info!(
                    "  '{}' pre_score={:.4} post_score={:.4}",
                    role, pre_score, post_score
                );

                Ok((role.clone(), chain, ch_result, pre_score, post_score))
            })
            .collect();
        for (role, chain, ch_result, pre_score, post_score) in channel_outputs? {
            channel_chains.insert(role.clone(), chain);
            channel_results.insert(role, ch_result);
            pre_scores.push(pre_score);
            post_scores.push(post_score);
        }

        workflow_stage_event(
            &mut assembly.stage_callback,
            PipelineStepId::GenericChannelOptimization,
            PipelineStepStatus::Completed,
            "Optimized stereo channels",
            0.90,
        )?;

        let avg_pre = if pre_scores.is_empty() {
            0.0
        } else {
            pre_scores.iter().sum::<f64>() / pre_scores.len() as f64
        };
        let avg_post = if post_scores.is_empty() {
            0.0
        } else {
            post_scores.iter().sum::<f64>() / post_scores.len() as f64
        };

        info!(
            "Average pre-score: {:.4}, post-score: {:.4}",
            avg_pre, avg_post
        );

        let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
        let epa_per_channel =
            roomeq_engine::output::compute_epa_per_channel(&channel_chains, &epa_cfg);
        let epa_multichannel =
            roomeq_engine::output::compute_epa_multichannel(&channel_chains, &epa_cfg);

        let mut metadata = OptimizationMetadata {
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
            home_cinema_layout: None,
            multi_seat_coverage: None,
            multi_seat_correction: None,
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
        };

        // 5. Process supporting-source channels.
        process_supporting_source_channels_with_frequency_samples(
            config,
            sys,
            sample_rate,
            output_dir,
            &mut channel_chains,
            &mut channel_results,
            &mut metadata,
            assembly.frequency_samples,
        )?;

        Ok(RoomOptimizationResult {
            finalized_decisions: None,
            channels: channel_chains,
            channel_results,
            deployed_source_curves: HashMap::new(),
            combined_pre_score: avg_pre,
            combined_post_score: avg_post,
            metadata,
        })
    }
}

/// Default binaural-coherence split frequency (Hz). Below this frequency room
/// modes are spatially local and corrected independently per channel; above it,
/// a single shared symmetric filter bank preserves ILD and ITD stereo imaging.
pub const DEFAULT_BINAURAL_SPLIT_HZ: f64 = 400.0;

/// Compute the power-averaged stereo magnitude curve on `left.freq`:
/// $L_{\text{avg}}(f) = 10 \log_{10}\!\bigl(\tfrac{1}{2}(10^{L_L(f)/10} + 10^{L_R(f)/10})\bigr)$.
pub fn power_averaged_stereo_curve(
    left: &autoeq_core::Curve,
    right: &autoeq_core::Curve,
) -> autoeq_core::Curve {
    let right_aligned = if left.freq.len() == right.freq.len()
        && left
            .freq
            .iter()
            .zip(right.freq.iter())
            .all(|(a, b)| (a - b).abs() < 1e-6)
    {
        right.spl.clone()
    } else {
        autoeq_core::interpolate_log_space(&left.freq, right).spl
    };

    let spl = ndarray::Array1::from_vec(
        left.spl
            .iter()
            .zip(right_aligned.iter())
            .map(|(&l, &r)| {
                let m = l.max(r);
                m + 10.0
                    * (0.5 * (10.0_f64.powf((l - m) / 10.0) + 10.0_f64.powf((r - m) / 10.0)))
                        .log10()
            })
            .collect(),
    );

    autoeq_core::Curve {
        freq: left.freq.clone(),
        spl,
        phase: None,
        ..Default::default()
    }
}

/// Optimize a binaural-coherent stereo PEQ pair (`(left_filters, right_filters)`):
///
/// - Below `f_binaural_hz` (typically `400 Hz`): independent left and right
///   modal filters correct channel-specific room resonances.
/// - Above `f_binaural_hz`: one shared symmetric filter bank is fit to the
///   power-averaged `L+R` residual and applied identically to both channels,
///   guaranteeing `|H_L_eq(f) - H_R_eq(f)| = 0 dB` and `|phase_L_eq - phase_R_eq| = 0 deg`
///   across the binaural localization band.
pub fn optimize_binaural_coherent_stereo_peq(
    left: &autoeq_core::Curve,
    right: &autoeq_core::Curve,
    optimizer: &roomeq_model::OptimizerConfig,
    sample_rate: f64,
    f_binaural_hz: f64,
) -> Result<(
    Vec<math_audio_iir_fir::Biquad>,
    Vec<math_audio_iir_fir::Biquad>,
)> {
    let [active_min, active_max] = optimizer.active_correction_band();
    let split = f_binaural_hz.clamp(active_min, active_max);
    let total_filters = optimizer.num_filters.max(1);

    // If the entire correction band lies above the binaural split, fit one
    // shared symmetric EQ to the power-averaged stereo curve.
    if split <= active_min {
        let avg = power_averaged_stereo_curve(left, right);
        let shared_cfg = roomeq_model::OptimizerConfig {
            correction_band: None,
            min_freq: active_min,
            max_freq: active_max,
            ..optimizer.clone()
        };
        let shared =
            roomeq_engine::eq::optimize_channel_eq(&avg, &shared_cfg, None, sample_rate)
                .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
                    message: format!("Shared binaural stereo EQ failed: {e}"),
                })?
                .0;
        return Ok((shared.clone(), shared));
    }

    // If the entire correction band lies below the binaural split, optimize L and R independently.
    if split >= active_max || total_filters < 2 {
        let low_cfg = roomeq_model::OptimizerConfig {
            correction_band: None,
            min_freq: active_min,
            max_freq: active_max,
            ..optimizer.clone()
        };
        let left_filters =
            roomeq_engine::eq::optimize_channel_eq(left, &low_cfg, None, sample_rate)
                .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
                    message: format!("Left modal EQ failed: {e}"),
                })?
                .0;
        let right_filters =
            roomeq_engine::eq::optimize_channel_eq(right, &low_cfg, None, sample_rate)
                .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
                    message: format!("Right modal EQ failed: {e}"),
                })?
                .0;
        return Ok((left_filters, right_filters));
    }

    let low_filters = (total_filters / 2).max(1);
    let high_filters = (total_filters - low_filters).max(1);
    let low_max_iter = (optimizer.max_iter / 2).max(1);
    let high_max_iter = optimizer.max_iter.saturating_sub(low_max_iter).max(1);

    let low_cfg = roomeq_model::OptimizerConfig {
        num_filters: low_filters,
        min_freq: active_min,
        max_freq: split,
        correction_band: None,
        max_iter: low_max_iter,
        ..optimizer.clone()
    };
    let mut left_eq = roomeq_engine::eq::optimize_channel_eq(left, &low_cfg, None, sample_rate)
        .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
            message: format!("Left modal EQ failed: {e}"),
        })?
        .0;
    let mut right_eq = roomeq_engine::eq::optimize_channel_eq(right, &low_cfg, None, sample_rate)
        .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
            message: format!("Right modal EQ failed: {e}"),
        })?
        .0;

    let left_resp = autoeq_core::response::compute_peq_complex_response(
        &left_eq,
        &left.freq,
        sample_rate,
    );
    let right_resp = autoeq_core::response::compute_peq_complex_response(
        &right_eq,
        &right.freq,
        sample_rate,
    );
    let left_after_low = autoeq_core::response::apply_complex_response(left, &left_resp);
    let right_after_low = autoeq_core::response::apply_complex_response(right, &right_resp);

    let avg_upper = power_averaged_stereo_curve(&left_after_low, &right_after_low);
    let high_cfg = roomeq_model::OptimizerConfig {
        num_filters: high_filters,
        min_freq: split,
        max_freq: active_max,
        correction_band: None,
        max_iter: high_max_iter,
        max_q: optimizer.max_q.min(2.0),
        ..optimizer.clone()
    };
    let shared_upper =
        roomeq_engine::eq::optimize_channel_eq(&avg_upper, &high_cfg, None, sample_rate)
            .map_err(|e| roomeq_engine::error::AutoeqError::OptimizationFailed {
                message: format!("Shared upper-band stereo EQ failed: {e}"),
            })?
            .0;

    left_eq.extend(shared_upper.iter().cloned());
    right_eq.extend(shared_upper);
    Ok((left_eq, right_eq))
}

#[cfg(test)]
mod binaural_tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn binaural_coherent_upper_band_enforces_zero_ild_and_phase_delta_above_400hz() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 16_000.0_f64.log10(), 192);
        // Deliberately asymmetric L and R curves above 400 Hz (+6 dB peak at 2 kHz on L,
        // -5 dB dip at 3 kHz on R) and different bass modes below 400 Hz.
        let left = autoeq_core::Curve {
            freq: freq.clone(),
            spl: freq.mapv(|f| {
                80.0 + 7.0 * (-(f / 65.0).log2().powi(2) / 0.06).exp()
                    + 6.0 * (-(f / 2_000.0).log2().powi(2) / 0.15).exp()
            }),
            phase: None,
            ..Default::default()
        };
        let right = autoeq_core::Curve {
            freq: freq.clone(),
            spl: freq.mapv(|f| {
                80.0 + 6.0 * (-(f / 95.0).log2().powi(2) / 0.06).exp()
                    - 5.0 * (-(f / 3_000.0).log2().powi(2) / 0.15).exp()
            }),
            phase: None,
            ..Default::default()
        };

        let cfg = roomeq_model::OptimizerConfig {
            seed: Some(7),
            parallel_threads: Some(1),
            num_filters: 4,
            max_iter: 40,
            population: 8,
            refine: false,
            min_freq: 400.0,
            max_freq: 16_000.0,
            psychoacoustic: false,
            ..Default::default()
        };
        let (left_eq, right_eq) = optimize_binaural_coherent_stereo_peq(
            &left,
            &right,
            &cfg,
            48_000.0,
            DEFAULT_BINAURAL_SPLIT_HZ,
        )
        .expect("binaural stereo optimization succeeds");

        assert!(!left_eq.is_empty());
        assert_eq!(left_eq.len(), right_eq.len());

        let h_l = autoeq_core::response::compute_peq_complex_response(&left_eq, &freq, 48_000.0);
        let h_r = autoeq_core::response::compute_peq_complex_response(&right_eq, &freq, 48_000.0);
        for i in 0..freq.len() {
            if freq[i] > DEFAULT_BINAURAL_SPLIT_HZ {
                let mag_diff_db = (20.0 * h_l[i].norm().log10() - 20.0 * h_r[i].norm().log10()).abs();
                let phase_diff_deg = (h_l[i].arg() - h_r[i].arg()).to_degrees().abs();
                assert!(
                    mag_diff_db < 1e-12,
                    "ILD parity violated at {:.1} Hz: {mag_diff_db} dB",
                    freq[i]
                );
                assert!(
                    phase_diff_deg < 1e-12,
                    "ITD/phase parity violated at {:.1} Hz: {phase_diff_deg} deg",
                    freq[i]
                );
            }
        }
    }
}
