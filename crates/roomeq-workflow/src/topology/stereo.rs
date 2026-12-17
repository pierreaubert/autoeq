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
use roomeq_model::{
    Curve, HardwareTargetConfig, MeasurementSource, OptimizationMetadata,
};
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

        let adi2_target = config
            .optimizer
            .hardware_target
            .as_ref()
            .and_then(HardwareTargetConfig::adi2_settings);

        // 3. Alignment (skipped for RME ADI-2 DAC because hardware EQ has no per-channel gain trim)
        let gains = if adi2_target.is_some() {
            HashMap::new()
        } else {
            let mut ranges = HashMap::new();
            for role in curves.keys() {
                ranges.insert(role.clone(), (100.0, 2000.0));
            }
            align_channels_to_lowest(&curves, &ranges)
        };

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

        if let Some((dual_eq, use_bass_treble)) = adi2_target
            && single_roles.len() == 2
            && (use_bass_treble || !dual_eq)
        {
            let role0 = &single_roles[0];
            let role1 = &single_roles[1];
            let curve0 = curves.get(role0).expect("stereo role0 curve loaded");
            let curve1 = curves.get(role1).expect("stereo role1 curve loaded");

            if !dual_eq {
                // Linked stereo L+R: fit one shared 5-band or 7-band ADI-2 EQ on power-averaged L+R.
                let avg = power_averaged_stereo_curve(curve0, curve1);
                let avg_src = MeasurementSource::InMemory(avg);
                let (shared_chain, shared_res, _pre, _post, _fir, _reject) =
                    run_channel_via_generic_path_with_frequency_samples(
                        role0,
                        &avg_src,
                        config,
                        0.0,
                        sample_rate,
                        output_dir,
                        &progress_factory,
                        0,
                        1,
                        max_iterations,
                        probe_arrival_overrides,
                        frequency_samples,
                    )?;
                for (role, orig_curve) in [(role0, curve0), (role1, curve1)] {
                    let mut chain = shared_chain.clone();
                    chain.channel = role.clone();
                    let final_curve = crate::ctc::apply_channel_dsp_chain_to_curve(
                        &chain,
                        orig_curve,
                        sample_rate,
                    )?;
                    let pre_score = adi2_curve_flatness(orig_curve, &config.optimizer);
                    let post_score = adi2_curve_flatness(&final_curve, &config.optimizer);
                    chain.initial_curve = Some(orig_curve.into());
                    chain.final_curve = Some((&final_curve).into());
                    let mut ch_res = shared_res.clone();
                    ch_res.name = role.clone();
                    ch_res.pre_score = pre_score;
                    ch_res.post_score = post_score;
                    ch_res.initial_curve = orig_curve.clone();
                    ch_res.final_curve = final_curve;
                    channel_chains.insert(role.clone(), chain);
                    channel_results.insert(role.clone(), ch_res);
                    pre_scores.push(pre_score);
                    post_scores.push(post_score);
                }
            } else {
                // Dual EQ + shared stereo Bass/Treble:
                // 1) Jointly fit shared Bass/Treble shelves across L and R.
                let dev0 = adi2_mean_normalized_deviation(curve0);
                let dev1 = adi2_mean_normalized_deviation(curve1);
                let init_bt = roomeq_engine::rme_adi2::fit_shared_stereo_bass_treble(
                    &dev0,
                    &dev1,
                    &config.optimizer,
                    sample_rate,
                    None,
                );
                let res0 =
                    roomeq_engine::rme_adi2::apply_biquads_to_curve(curve0, &init_bt, sample_rate);
                let res1 =
                    roomeq_engine::rme_adi2::apply_biquads_to_curve(curve1, &init_bt, sample_rate);

                // 2) Optimize 5 independent ADI-2 PEQ bands on each channel's residual.
                let pairs = [(role0, curve0, res0), (role1, curve1, res1)];
                let per_channel: Result<Vec<_>> = pairs
                    .par_iter()
                    .enumerate()
                    .map(|(channel_index, (role, _orig, res_curve))| {
                        let res_src = MeasurementSource::InMemory(res_curve.clone());
                        let (chain, ch_res, _pre, _post, _fir, _reject) =
                            run_channel_via_generic_path_with_frequency_samples(
                                role,
                                &res_src,
                                config,
                                0.0,
                                sample_rate,
                                output_dir,
                                &progress_factory,
                                channel_index,
                                2,
                                max_iterations,
                                probe_arrival_overrides,
                                frequency_samples,
                            )?;
                        Ok(((*role).clone(), chain, ch_res))
                    })
                    .collect();
                let mut per_channel = per_channel?;

                // 3) Re-polish shared Bass/Treble shelves jointly with both channels' 5 PEQ bands fixed.
                let peq0 = adi2_extract_biquads_from_chain(&per_channel[0].1, sample_rate);
                let peq1 = adi2_extract_biquads_from_chain(&per_channel[1].1, sample_rate);
                let post_peq_dev0 =
                    roomeq_engine::rme_adi2::apply_biquads_to_curve(&dev0, &peq0, sample_rate);
                let post_peq_dev1 =
                    roomeq_engine::rme_adi2::apply_biquads_to_curve(&dev1, &peq1, sample_rate);
                let init_pair = adi2_bt_pair(&init_bt, sample_rate);
                let final_bt = roomeq_engine::rme_adi2::fit_shared_stereo_bass_treble(
                    &post_peq_dev0,
                    &post_peq_dev1,
                    &config.optimizer,
                    sample_rate,
                    Some(init_pair),
                );

                // 4) Combine per-channel 5-band PEQ + shared Bass/Treble and compute honest final curves.
                let origs = [curve0, curve1];
                let peqs = [peq0, peq1];
                for (((role, mut chain, mut ch_res), orig_curve), mut peq) in
                    per_channel.drain(..).zip(origs).zip(peqs)
                {
                    peq.extend(final_bt.iter().cloned());
                    chain.plugins.retain(|p| p.plugin_type != "eq");
                    if !peq.is_empty() {
                        chain
                            .plugins
                            .push(roomeq_engine::output::create_eq_plugin(&peq));
                    }
                    let final_curve = crate::ctc::apply_channel_dsp_chain_to_curve(
                        &chain,
                        orig_curve,
                        sample_rate,
                    )?;
                    let pre_score = adi2_curve_flatness(orig_curve, &config.optimizer);
                    let post_score = adi2_curve_flatness(&final_curve, &config.optimizer);
                    chain.initial_curve = Some(orig_curve.into());
                    chain.final_curve = Some((&final_curve).into());
                    ch_res.pre_score = pre_score;
                    ch_res.post_score = post_score;
                    ch_res.initial_curve = orig_curve.clone();
                    ch_res.final_curve = final_curve;
                    ch_res.biquads = peq;
                    channel_chains.insert(role.clone(), chain);
                    channel_results.insert(role, ch_res);
                    pre_scores.push(pre_score);
                    post_scores.push(post_score);
                }
            }
        } else {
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
            pre_score: avg_pre,
            post_score: avg_post,
            algorithm: config.optimizer.algorithm.clone(),
            loss_type: Some(config.optimizer.loss_type.clone()),
            iterations: config.optimizer.max_iter,
            timestamp: chrono::Utc::now().to_rfc3339(),
            epa_per_channel,
            epa_multichannel,
            t60_flatness_tolerance_s: config.report_t60_tolerance_s(),
            ..Default::default()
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
        let shared = roomeq_engine::eq::optimize_channel_eq(&avg, &shared_cfg, None, sample_rate)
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

    let left_resp =
        autoeq_core::response::compute_peq_complex_response(&left_eq, &left.freq, sample_rate);
    let right_resp =
        autoeq_core::response::compute_peq_complex_response(&right_eq, &right.freq, sample_rate);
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

fn adi2_mean_normalized_deviation(curve: &Curve) -> Curve {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (&f, &s) in curve.freq.iter().zip(curve.spl.iter()) {
        if (100.0..=2_000.0).contains(&f) && s.is_finite() {
            sum += s;
            count += 1;
        }
    }
    let mean = if count > 0 {
        sum / count as f64
    } else if !curve.spl.is_empty() {
        curve.spl.iter().copied().sum::<f64>() / curve.spl.len() as f64
    } else {
        0.0
    };
    Curve {
        freq: curve.freq.clone(),
        spl: curve.spl.mapv(|s| s - mean),
        phase: curve.phase.clone(),
        ..Default::default()
    }
}

fn adi2_curve_flatness(curve: &Curve, opt: &roomeq_model::OptimizerConfig) -> f64 {
    let dev = adi2_mean_normalized_deviation(curve);
    roomeq_engine::loss::flat_loss(&dev.freq, &dev.spl, opt.min_freq, opt.max_freq)
}

fn adi2_extract_biquads_from_chain(
    chain: &roomeq_model::ChannelDspChain,
    sample_rate: f64,
) -> Vec<math_audio_iir_fir::Biquad> {
    let mut out = Vec::new();
    for plugin in &chain.plugins {
        if plugin.plugin_type != "eq" {
            continue;
        }
        if let Some(filters) = plugin.parameters.get("filters").and_then(|v| v.as_array()) {
            for f in filters {
                let Some(ft) = f.get("filter_type").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(freq) = f.get("freq").and_then(|v| v.as_f64()) else {
                    continue;
                };
                let Some(q) = f.get("q").and_then(|v| v.as_f64()) else {
                    continue;
                };
                let Some(db_gain) = f.get("db_gain").and_then(|v| v.as_f64()) else {
                    continue;
                };
                if let Ok(kind) = crate::export_formats::parse_biquad_filter_type(ft) {
                    out.push(math_audio_iir_fir::Biquad::new(
                        kind,
                        freq,
                        sample_rate,
                        q,
                        db_gain,
                    ));
                }
            }
        }
    }
    out
}

fn adi2_bt_pair(
    shelves: &[math_audio_iir_fir::Biquad],
    sample_rate: f64,
) -> (math_audio_iir_fir::Biquad, math_audio_iir_fir::Biquad) {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let bass = shelves
        .iter()
        .find(|b| b.filter_type == BiquadFilterType::Lowshelf)
        .cloned()
        .unwrap_or_else(|| Biquad::new(BiquadFilterType::Lowshelf, 85.0, sample_rate, 0.7, 0.0));
    let treble = shelves
        .iter()
        .find(|b| b.filter_type == BiquadFilterType::Highshelf)
        .cloned()
        .unwrap_or_else(|| {
            Biquad::new(BiquadFilterType::Highshelf, 6_500.0, sample_rate, 0.7, 0.0)
        });
    (bass, treble)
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
                let mag_diff_db =
                    (20.0 * h_l[i].norm().log10() - 20.0 * h_r[i].norm().log10()).abs();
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

    #[test]
    fn stereo_2_0_rme_adi2_dual_eq_with_shared_bt_exports_exact_syx() {
        use roomeq_model::{
            HardwareTargetConfig, MeasurementSource, OptimizerConfig, RoomConfig, SpeakerConfig,
            SystemConfig, SystemModel, default_config_version,
        };
        use sotf_audio_player_midi::profiles::rme_adi2::{
            Adi2OutputChannel, Adi2StateAssembler, Adi2WriteTarget, decode_sysex_frame, split_syx,
        };

        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 18_000.0_f64.log10(), 160);
        // Shared +4 dB bass bump (<100 Hz) + asymmetric room modes on L (65 Hz) vs R (95 Hz).
        let left = autoeq_core::Curve {
            freq: freq.clone(),
            spl: freq.mapv(|f| {
                80.0 + 4.0 / (1.0 + (f / 80.0).powi(2))
                    + 5.5 * (-(f / 65.0).log2().powi(2) / 0.05).exp()
            }),
            phase: None,
            ..Default::default()
        };
        let right = autoeq_core::Curve {
            freq: freq.clone(),
            spl: freq.mapv(|f| {
                80.0 + 4.0 / (1.0 + (f / 80.0).powi(2))
                    + 5.0 * (-(f / 95.0).log2().powi(2) / 0.05).exp()
            }),
            phase: None,
            ..Default::default()
        };

        let mut opt = OptimizerConfig::default();
        opt.seed = Some(42);
        opt.parallel_threads = Some(1);
        opt.num_filters = 5;
        opt.max_iter = 60;
        opt.population = 12;
        opt.refine = false;
        opt.min_freq = 20.0;
        opt.max_freq = 18_000.0;
        opt.min_db = -12.0;
        opt.max_db = 6.0;
        opt.psychoacoustic = false;
        opt.hardware_target = Some(HardwareTargetConfig::RmeAdi2Dac {
            dual_eq: true,
            use_bass_treble: true,
        });

        let sys = SystemConfig {
            model: SystemModel::Stereo,
            speakers: HashMap::from([
                ("L".to_string(), "left".to_string()),
                ("R".to_string(), "right".to_string()),
            ]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        };
        let config = RoomConfig {
            version: default_config_version(),
            system: Some(sys.clone()),
            speakers: HashMap::from([
                (
                    "left".to_string(),
                    SpeakerConfig::Single(MeasurementSource::InMemory(left)),
                ),
                (
                    "right".to_string(),
                    SpeakerConfig::Single(MeasurementSource::InMemory(right)),
                ),
            ]),
            crossovers: None,
            target_curve: None,
            optimizer: opt,
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        };
        config.validate_structure().unwrap();

        let mut assembly = WorkflowAssembly {
            config: &config,
            sys: &sys,
            sample_rate: 48_000.0,
            output_dir: std::path::Path::new("."),
            probe_arrival_overrides: None,
            progress_factory: None,
            stage_callback: None,
            frequency_samples: 160,
        };
        let result = Stereo20Executor.execute(&mut assembly).unwrap();
        let dsp = result.to_dsp_chain_output();

        // Zero gain trim plugins installed on either channel.
        for chain in dsp.channels.values() {
            assert!(
                !chain.plugins.iter().any(|p| p.plugin_type == "gain"),
                "ADI-2 stereo should not install per-channel gain trims"
            );
        }

        // Export to RME ADI-2 .syx and round-trip decode.
        let pkg = crate::export_formats::build_export_package(
            &dsp,
            crate::export_formats::ExportFormat::RmeAdi2,
            std::path::Path::new("room_eq_rme_adi2.syx"),
            48_000.0,
            &[],
            &std::collections::BTreeSet::new(),
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(pkg.members.len(), 1);
        let frames = split_syx(&pkg.members[0].bytes).unwrap();
        assert!(!frames.is_empty());
        let target = Adi2WriteTarget::Live {
            channel: Adi2OutputChannel::LineOut,
        };
        let mut asm = Adi2StateAssembler::new(target);
        for f in &frames {
            asm.feed(&decode_sysex_frame(f).unwrap());
        }
        let decoded = asm.finish().unwrap();
        decoded.validate().unwrap();
    }
}
