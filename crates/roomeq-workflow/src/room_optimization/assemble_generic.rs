//! Generic multi-channel room optimization result assembly, decomposed into
//! discrete typed stages via `GenericAssemblyState`.

use super::apply::apply_topology_phase_alignment;
use super::broadband::{
    broadband_matching_within_correction_band, broadband_shelves_supported_by_band,
    shared_alignment_fit_band,
};
use super::gd::*;
use super::helpers::{
    ARRIVAL_TIME_WARNING_THRESHOLD_MS, LEVEL_DIFFERENCE_WARNING_THRESHOLD, find_sub_main_pairings,
    identify_acoustic_groups, is_subwoofer_channel,
};
use super::misc_mod::{
    create_time_alignment_plugin, group_delay_budget_ms, record_missing_fir_reversions,
    should_run_standalone_phase_correction,
};
use super::phase::*;
use super::prepare::{prepare_cumulative_correction, prepare_final_channel_level_alignment};
use super::reports::*;
use super::room_optimization_progress::{
    RoomOptimizationProgress, SharedPipelineObserver, emit_pipeline_event, send_progress,
};
use super::room_optimization_result::{RoomOptimizationResult, apply_ctc_if_enabled};
use super::types::GenericChannelCollection;
use crate::chain_realization::total_chain_delay_ms;
use log::{debug, info, warn};
use math_audio_dsp::analysis::compute_average_response;
use roomeq_engine::analysis::crossover_utils::check_group_consistency;
use roomeq_engine::{PipelineEvent, PipelineStepId, PipelineStepStatus, output, phase_alignment};
use roomeq_model::{
    ChannelDspChain, Curve, OptimizationMetadata, ProcessingMode, Result, RoomConfig, StageOutcome,
    StageStatus,
};
use std::collections::HashMap;
use std::path::Path;

struct GenericAssemblyState<'a> {
    channel_chains: HashMap<String, ChannelDspChain>,
    channel_results: HashMap<String, roomeq_engine::room_result::ChannelOptimizationResult>,
    curves: HashMap<String, Curve>,
    channel_arrivals: HashMap<String, f64>,
    stage_outcomes: Vec<StageOutcome>,
    config: &'a RoomConfig,
    sample_rate: f64,
    total_speakers: usize,
    output_dir: Option<&'a Path>,
    observer_shared: &'a SharedPipelineObserver,
    store: &'a dyn crate::artifacts::ArtifactStore,
    frequency_samples: usize,
}

impl<'a> GenericAssemblyState<'a> {
    fn apply_timing_alignment(&mut self) -> Result<()> {
        let Self {
            channel_chains,
            channel_results,
            curves,
            channel_arrivals,
            config,
            sample_rate,
            observer_shared,
            frequency_samples,
            ..
        } = self;
        let sample_rate = *sample_rate;
        let frequency_samples = *frequency_samples;
        // Auto IR sync: if no WAV-based arrivals were collected, estimate from phase data.
        // Runs unconditionally (does not require allow_delay = true).
        let phase_ir_sync = channel_arrivals.is_empty() && channel_results.len() > 1;
        if phase_ir_sync {
            for (channel_name, result) in channel_results.iter() {
                // Multi-measurement aggregation intentionally drops phase because
                // averaging wrapped complex arrival across seats is not physical.
                // Use the configured primary seat for channel timing instead.
                let primary_seat = config
                    .optimizer
                    .multi_seat
                    .as_ref()
                    .map(|policy| policy.primary_seat)
                    .unwrap_or(0);
                let primary_curve = super::gd::source_for_output_channel(config, channel_name)
                    .and_then(|source| {
                        crate::measurement::load_source_individual_with_frequency_samples(
                            source,
                            frequency_samples,
                        )
                        .ok()
                    })
                    .and_then(|curves| curves.get(primary_seat).cloned());
                let phase_curve = primary_curve.as_ref().unwrap_or(&result.initial_curve);
                let Some((phase_min, phase_max)) =
                    roomeq_engine::analysis::time_align::phase_arrival_regression_band(
                        phase_curve,
                        200.0,
                        2000.0,
                    )
                else {
                    debug!(
                        "Auto IR sync: channel '{}' has no usable phase-arrival regression band",
                        channel_name
                    );
                    continue;
                };

                match roomeq_engine::analysis::time_align::estimate_arrival_from_phase_detailed(
                    phase_curve,
                    phase_min,
                    phase_max,
                ) {
                    Ok(arrival_ms) => {
                        channel_arrivals.insert(channel_name.clone(), arrival_ms);
                    }
                    Err(roomeq_engine::analysis::time_align::PhaseArrivalError::MissingPhase)
                    | Err(roomeq_engine::analysis::time_align::PhaseArrivalError::InsufficientBandPoints { .. }) => {
                        debug!(
                            "Auto IR sync: channel '{}' lacks usable phase data in {:.1}-{:.1} Hz",
                            channel_name, phase_min, phase_max
                        );
                    }
                    Err(err) => {
                        warn!(
                            "Auto IR sync: rejected phase-derived arrival for channel '{}' in {:.1}-{:.1} Hz: {:?}",
                            channel_name, phase_min, phase_max, err
                        );
                    }
                }
            }
            if channel_arrivals.len() > 1 {
                info!(
                    "Auto IR sync: phase-estimated arrival times for {} channels",
                    channel_arrivals.len()
                );
                for (name, arrival) in channel_arrivals.iter() {
                    info!(
                        "  Channel '{}': phase-estimated arrival = {:.2} ms",
                        name, arrival
                    );
                }
            } else {
                // Clear partial arrivals — not enough channels have phase data
                channel_arrivals.clear();
            }
        }

        // Time alignment: add delay plugins to align all channels to the slowest one
        // This is done PRE-EQ by inserting at the beginning of the plugin chain
        if (config.optimizer.allow_delay() || phase_ir_sync) && channel_arrivals.len() > 1 {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::started(PipelineStepId::TimeAlignment, "Aligning channel timing"),
            )?;
            let arrivals: Vec<f64> = channel_arrivals.values().copied().collect();
            let min_arrival = arrivals.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_arrival = arrivals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let arrival_spread = max_arrival - min_arrival;

            // Warn if arrival time differences are significant (might indicate measurement issues)
            if arrival_spread > ARRIVAL_TIME_WARNING_THRESHOLD_MS {
                warn!(
                    "Channel arrival times differ by {:.1} ms (threshold: {:.1} ms). \
                    This may indicate measurement issues or very different speaker distances.",
                    arrival_spread, ARRIVAL_TIME_WARNING_THRESHOLD_MS
                );
                for (name, arrival) in channel_arrivals.iter() {
                    info!("  Channel '{}': arrival time = {:.2} ms", name, arrival);
                }
            }

            // Calculate alignment delays (slowest channel = reference, others get delays)
            let alignment_delays =
                roomeq_engine::analysis::time_align::calculate_alignment_delays(channel_arrivals);

            // Add delay plugins at the BEGINNING of the chain (pre-EQ)
            for (channel_name, delay_ms) in &alignment_delays {
                // Only add delay plugin if the adjustment is significant (> 0.01 ms = ~0.5 samples at 48kHz)
                let applied = if *delay_ms > 0.01
                    && let Some(chain) = channel_chains.get_mut(channel_name)
                {
                    chain
                        .plugins
                        .insert(0, create_time_alignment_plugin(config, *delay_ms));
                    true
                } else {
                    false
                };

                if applied {
                    sync_reported_phase_adjustment(
                        channel_name,
                        channel_results,
                        channel_chains,
                        *delay_ms,
                        false,
                        sample_rate,
                    );
                    info!(
                        "  Channel '{}': added {:.3} ms delay for time alignment",
                        channel_name, delay_ms
                    );
                }
            }
            *curves = collect_current_final_curves(channel_results);
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(PipelineStepId::TimeAlignment, "Channel timing aligned"),
            )?;
        } else if channel_arrivals.is_empty() && config.speakers.len() > 1 {
            info!("No arrival time data (WAV or phase) available for time alignment. Skipping.");
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::TimeAlignment,
                    "No arrival time data available for time alignment",
                ),
            )?;
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(PipelineStepId::TimeAlignment, "Time alignment not needed"),
            )?;
        }
        Ok(())
    }

    fn apply_spectral_alignment(&mut self) -> Result<(bool, (f64, f64))> {
        let Self {
            channel_chains,
            channel_results,
            curves,
            config,
            sample_rate,
            total_speakers,
            observer_shared,
            ..
        } = self;
        let sample_rate = *sample_rate;
        let total_speakers = *total_speakers;
        // Spectral channel alignment: fit low-shelf + high-shelf + flat gain to each
        // channel's deviation from the average post-EQ curve. This corrects both broadband
        // level differences and frequency-dependent tilt between channels.
        let spectral_curves: HashMap<String, Curve> = curves
            .iter()
            .filter(|(name, _)| !is_subwoofer_channel(config, name))
            .map(|(name, curve)| (name.clone(), curve.clone()))
            .collect();
        let spectral_reference_curves = channel_results
            .iter()
            .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
            .collect();
        let spectral_band = shared_alignment_fit_band(config, &spectral_reference_curves);
        let broadband_timbre_supported = broadband_matching_within_correction_band(config)
            && broadband_shelves_supported_by_band(spectral_band);
        if spectral_curves.len() > 1 && broadband_timbre_supported {
            // Group EQ has anchored each target to its measured upper band. Use
            // one shared absolute target when applying inter-channel level trims.
            let targets: Option<Vec<Curve>> = spectral_curves
                .keys()
                .map(|name| {
                    channel_chains
                        .get(name)?
                        .target_curve
                        .clone()
                        .map(Curve::from)
                })
                .collect();
            if let Some(targets) = targets {
                let mut shared = targets[0].clone();
                shared.spl.fill(0.0);
                for target in &targets {
                    shared.spl += &autoeq_core::interpolate_log_space(&shared.freq, target).spl;
                }
                shared.spl /= targets.len() as f64;
                for name in spectral_curves.keys() {
                    if let Some(chain) = channel_chains.get_mut(name) {
                        chain.target_curve = Some((&shared).into());
                    }
                }
            }
            send_progress(
                observer_shared,
                PipelineStepId::SpectralAlignment,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: "Spectral alignment".to_string(),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.92,
                    message: Some("Spectral channel alignment...".to_string()),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
            let (min_freq, max_freq) = spectral_band;
            // Compute post-EQ mean SPL per channel for the level spread warning
            let mut post_eq_means: HashMap<String, f64> = HashMap::new();
            for (channel_name, final_curve) in &spectral_curves {
                let freqs_f32: Vec<f32> = final_curve.freq.iter().map(|&f| f as f32).collect();
                let spl_f32: Vec<f32> = final_curve.spl.iter().map(|&s| s as f32).collect();
                let post_mean = compute_average_response(
                    &freqs_f32,
                    &spl_f32,
                    Some((min_freq as f32, max_freq as f32)),
                ) as f64;
                post_eq_means.insert(channel_name.clone(), post_mean);
            }

            let means: Vec<f64> = post_eq_means.values().copied().collect();
            let min_mean = means.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_mean = means.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let level_spread = max_mean - min_mean;

            info!(
                "Post-EQ spectral alignment: level spread = {:.2} dB across {} channels",
                level_spread,
                post_eq_means.len()
            );
            for (name, mean) in &post_eq_means {
                info!("  Channel '{}': post-EQ mean SPL = {:.1} dB", name, mean);
            }

            // Warn if level differences are significant (might indicate measurement issues)
            if level_spread > LEVEL_DIFFERENCE_WARNING_THRESHOLD {
                warn!(
                    "Channel levels differ by {:.1} dB (threshold: {:.1} dB). \
                    This may indicate measurement issues (mic placement, cable problems, etc.).",
                    level_spread, LEVEL_DIFFERENCE_WARNING_THRESHOLD
                );
            }

            // Compute spectral alignment (shelf + gain) for each channel
            let alignment_results = roomeq_engine::spectral_align::compute_spectral_alignment(
                &spectral_curves,
                sample_rate,
                min_freq,
                max_freq,
            );
            roomeq_engine::spectral_align::log_spectral_alignment(&alignment_results);

            // Insert alignment plugins after the per-channel PEQ.
            //
            // Shelves and flat-gain are gated independently: a constant SPL shift
            // can never change flatness (the score normalizes by mean), so a
            // legitimate inter-channel level correction must not be discarded just
            // because the shelves would regress flatness.
            for (channel_name, result) in &alignment_results {
                let shelf_filters =
                    roomeq_engine::spectral_align::create_alignment_filters(result, sample_rate);

                let (apply_shelves, apply_gain) = if channel_results.contains_key(channel_name) {
                    // No topology result yet at this stage: the applied crossover
                    // is unknown, so fall back to the configured static value.
                    let (score_min, score_max) =
                        final_score_band_for_channel(config, channel_name, None);
                    let shelves_ok = should_apply_spectral_shelves(
                        curves,
                        channel_name,
                        &shelf_filters,
                        sample_rate,
                        score_min,
                        score_max,
                    );

                    let gain_ok = result.flat_gain_db.abs()
                        >= roomeq_engine::spectral_align::MIN_CORRECTION_DB;
                    (shelves_ok, gain_ok)
                } else {
                    (false, false)
                };

                if !apply_shelves && !apply_gain {
                    continue;
                }

                if let Some(chain) = channel_chains.get_mut(channel_name) {
                    let (eq_plugin, gain_plugin) =
                        roomeq_engine::spectral_align::create_alignment_plugins(
                            result,
                            sample_rate,
                        );
                    if apply_shelves && let Some(eq) = eq_plugin {
                        chain.plugins.push(eq);
                    }
                    if apply_gain && let Some(gain) = gain_plugin {
                        chain.plugins.push(gain);
                    }
                }

                if apply_shelves {
                    sync_reported_biquad_adjustment(
                        channel_name,
                        channel_results,
                        channel_chains,
                        &shelf_filters,
                        sample_rate,
                    );
                }
                if apply_gain {
                    sync_reported_gain_adjustment(
                        channel_name,
                        channel_results,
                        channel_chains,
                        result.flat_gain_db,
                        false,
                        sample_rate,
                    );
                }
            }
            *curves = collect_current_final_curves(channel_results);
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::SpectralAlignment,
                    "Spectral channel alignment complete",
                ),
            )?;
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::SpectralAlignment,
                    "Spectral channel alignment not needed",
                ),
            )?;
        }
        Ok((broadband_timbre_supported, spectral_band))
    }

    fn apply_inter_channel_timbre_matching(
        &mut self,
        broadband_timbre_supported: bool,
        spectral_band: (f64, f64),
    ) -> Result<()> {
        let Self {
            channel_chains,
            channel_results,
            curves,
            stage_outcomes,
            config,
            sample_rate,
            total_speakers,
            observer_shared,
            ..
        } = self;
        let sample_rate = *sample_rate;
        let total_speakers = *total_speakers;
        // ========================================================================
        // Inter-channel timbre matching
        // ========================================================================
        let timbre_config = config.optimizer.inter_channel_timbre_matching.as_ref();
        if let Some(timbre_config) = timbre_config
            && timbre_config.enabled
            && broadband_timbre_supported
        {
            send_progress(
                observer_shared,
                PipelineStepId::InterChannelTimbreMatching,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: "Inter-channel timbre matching".to_string(),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.93,
                    message: Some(format!(
                        "Inter-channel timbre matching (ref: '{}')...",
                        timbre_config.reference_channel
                    )),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
            info!(
                "Running inter-channel timbre matching (reference: '{}')...",
                timbre_config.reference_channel
            );

            // Build corrected curves from the current channel results
            let corrected_curves: HashMap<String, Curve> = channel_results
                .iter()
                .filter(|(name, _)| !is_subwoofer_channel(config, name))
                .map(|(name, result)| (name.clone(), result.final_curve.clone()))
                .collect();
            let (fit_min_freq, fit_max_freq) = spectral_band;

            let stage_outcome = match roomeq_engine::inter_channel_timbre_matching::compute_inter_channel_timbre_matching_with_threshold(
                &corrected_curves,
                &timbre_config.reference_channel,
                sample_rate,
                fit_min_freq,
                fit_max_freq,
                timbre_config.min_improvement_db,
            ) {
                Ok(timbre_results) => {
                    let applied_count = timbre_results
                        .values()
                        .filter(|result| {
                            result.status == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Applied
                        })
                        .count();
                    let failed_count = timbre_results
                        .values()
                        .filter(|result| result.status == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Failed)
                        .count();
                    for (channel_name, timbre_result) in &timbre_results {
                        let plugins = roomeq_engine::inter_channel_timbre_matching::create_timbre_matching_plugins(timbre_result, sample_rate);
                        if !plugins.is_empty()
                            && let Some(chain) = channel_chains.get_mut(channel_name)
                        {
                            for plugin in plugins {
                                chain.plugins.push(plugin);
                            }
                        }
                        if let Some(alignment) = &timbre_result.alignment {
                            let shelf_filters =
                                roomeq_engine::spectral_align::create_alignment_filters(alignment, sample_rate);
                            sync_reported_biquad_adjustment(
                                channel_name,
                                channel_results,
                                channel_chains,
                                &shelf_filters,
                                sample_rate,
                            );
                            if alignment.flat_gain_db.abs() >= roomeq_engine::spectral_align::MIN_CORRECTION_DB
                            {
                                sync_reported_gain_adjustment(
                                    channel_name,
                                    channel_results,
                                    channel_chains,
                                    alignment.flat_gain_db,
                                    false,
                                    sample_rate,
                                );
                            }
                        }
                    }
                    *curves = collect_current_final_curves(channel_results);
                    let status = if failed_count > 0 && applied_count > 0 {
                        StageStatus::Degraded
                    } else if failed_count > 0 {
                        StageStatus::Failed
                    } else if applied_count > 0 {
                        StageStatus::Applied
                    } else {
                        StageStatus::Skipped
                    };
                    let mut advisories = timbre_results
                        .values()
                        .flat_map(|result| result.advisories.iter().cloned())
                        .filter(|advisory| advisory != "reference_channel")
                        .collect::<Vec<_>>();
                    advisories.sort();
                    advisories.dedup();
                    StageOutcome {
                        checks: Vec::new(),
                        stage: "inter_channel_timbre_matching".to_string(),
                        status,
                        advisories,
                    }
                }
                Err(e) => {
                    warn!("Inter-channel timbre matching failed: {}", e);
                    StageOutcome {
                        checks: Vec::new(),
                        stage: "inter_channel_timbre_matching".to_string(),
                        status: StageStatus::Failed,
                        advisories: vec![format!("invalid_reference: {e}")],
                    }
                }
            };
            let event = match stage_outcome.status {
                StageStatus::Applied | StageStatus::Degraded => PipelineEvent::completed(
                    PipelineStepId::InterChannelTimbreMatching,
                    format!("Inter-channel timbre matching: {:?}", stage_outcome.status),
                ),
                StageStatus::Skipped | StageStatus::Failed => PipelineEvent::skipped(
                    PipelineStepId::InterChannelTimbreMatching,
                    format!(
                        "Inter-channel timbre matching: {:?} ({})",
                        stage_outcome.status,
                        stage_outcome.advisories.join(", ")
                    ),
                ),
            };
            emit_pipeline_event(observer_shared, event)?;
            stage_outcomes.push(stage_outcome);
        }
        if !timbre_config.is_some_and(|config| config.enabled) || !broadband_timbre_supported {
            if timbre_config.is_some_and(|config| config.enabled) {
                stage_outcomes.push(StageOutcome {
                    stage: "inter_channel_timbre_matching".into(),
                    status: StageStatus::Skipped,
                    advisories: vec!["broadband_shelves_outside_supported_band".into()],
                    checks: Vec::new(),
                });
            }
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::InterChannelTimbreMatching,
                    "Inter-channel timbre matching disabled or outside correction band",
                ),
            )?;
        }
        Ok(())
    }

    fn apply_height_alignment(&mut self, broadband_timbre_supported: bool) -> Result<()> {
        let Self {
            channel_chains,
            channel_results,
            curves,
            channel_arrivals,
            stage_outcomes,
            config,
            sample_rate,
            total_speakers,
            observer_shared,
            ..
        } = self;
        let sample_rate = *sample_rate;
        let total_speakers = *total_speakers;
        // ========================================================================
        // Role-aware height-channel alignment
        // ========================================================================
        if let Some(height_config) = config
            .optimizer
            .height_channel_alignment
            .as_ref()
            .filter(|config| config.enabled)
        {
            send_progress(
                observer_shared,
                PipelineStepId::HeightChannelAlignment,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: "Height-channel alignment".to_string(),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.935,
                    message: Some(
                        "Aligning overhead channels to role-aware references...".to_string(),
                    ),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
            let mut height_config = height_config.clone();
            height_config.match_timbre &= broadband_timbre_supported;
            let corrected_curves = collect_current_final_curves(channel_results);
            let reference_curves = channel_results
                .iter()
                .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
                .collect();
            let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
            let stage_outcome =
                match roomeq_engine::height_channel_alignment::compute_height_channel_alignment_with_coherence_threshold(
                    &corrected_curves,
                    channel_arrivals,
                &height_config,
                sample_rate,
                fit_min_freq,
                fit_max_freq,
                config
                    .recording_config
                    .as_ref()
                    .and_then(|recording| recording.coherence_threshold)
                    .map(f64::from)
                    .unwrap_or(roomeq_engine::bass_phase_confidence::DEFAULT_COHERENCE_THRESHOLD),
            ) {
                    Ok(mut height_results) => {
                        let mut applied_count = 0;
                        let failed_count = height_results
                        .values()
                        .filter(|result| {
                            result.status
                                == roomeq_engine::height_channel_alignment::HeightAlignmentStatus::Failed
                        })
                        .count();
                        for (channel_name, height_result) in &mut height_results {
                            let mut applied = false;
                            if let Some(alignment) = &height_result.alignment {
                                let (eq_plugin, gain_plugin) =
                                    roomeq_engine::spectral_align::create_alignment_plugins(
                                        alignment,
                                        sample_rate,
                                    );
                                if let Some(chain) = channel_chains.get_mut(channel_name) {
                                    if let Some(eq) = eq_plugin {
                                        chain.plugins.push(eq);
                                    }
                                    if let Some(gain) = gain_plugin {
                                        chain.plugins.push(gain);
                                    }
                                }
                                let shelf_filters =
                                    roomeq_engine::spectral_align::create_alignment_filters(
                                        alignment,
                                        sample_rate,
                                    );
                                sync_reported_biquad_adjustment(
                                    channel_name,
                                    channel_results,
                                    channel_chains,
                                    &shelf_filters,
                                    sample_rate,
                                );
                                if alignment.flat_gain_db.abs()
                                    >= roomeq_engine::spectral_align::MIN_CORRECTION_DB
                                {
                                    sync_reported_gain_adjustment(
                                        channel_name,
                                        channel_results,
                                        channel_chains,
                                    alignment.flat_gain_db,
                                    false,
                                    sample_rate,
                                );
                                }
                                applied = true;
                            }
            let delay_applied = config.optimizer.allow_delay()
                && height_result.delay_ms > 0.01
                                && channel_chains.get_mut(channel_name).is_some_and(|chain| {
                                    if chain
                                        .plugins
                                        .iter()
                                        .any(|plugin| plugin.plugin_type == "delay")
                                    {
                                        height_result
                                            .advisories
                                            .push("height_arrival_already_aligned".to_string());
                                        false
                                    } else {
                                        chain.plugins.insert(
                                            0,
                                            output::create_delay_plugin(height_result.delay_ms),
                                        );
                                        true
                                    }
                                });
                            if delay_applied {
                                sync_reported_phase_adjustment(
                                    channel_name,
                                    channel_results,
                                    channel_chains,
                                    height_result.delay_ms,
                                    false,
                                    sample_rate,
                                );
                                applied = true;
                            }
                            if applied {
                                applied_count += 1;
                            }
                        }
                        *curves = collect_current_final_curves(channel_results);
                        let mut advisories = height_results
                            .values()
                            .flat_map(|result| result.advisories.iter().cloned())
                            .collect::<Vec<_>>();
                        if height_results.is_empty() {
                            advisories.push("no_height_channels".to_string());
                        }
                        advisories.sort();
                        advisories.dedup();
                        let degraded = advisories.iter().any(|advisory| {
                            advisory.ends_with("_missing")
                                || advisory.ends_with("_untrustworthy")
                                || advisory == "height_objective_acceptance_failed"
                                || advisory == "height_arrives_after_reference"
                                || advisory == "height_delay_limit_exceeded"
                        });
                        let status = if applied_count > 0 && (failed_count > 0 || degraded) {
                            StageStatus::Degraded
                        } else if failed_count > 0 {
                            StageStatus::Failed
                        } else if applied_count > 0 {
                            StageStatus::Applied
                        } else {
                            StageStatus::Skipped
                        };
                        StageOutcome {
                            checks: Vec::new(),
                            stage: "height_channel_alignment".to_string(),
                            status,
                            advisories,
                        }
                    }
                    Err(error) => StageOutcome {
                        checks: Vec::new(),
                        stage: "height_channel_alignment".to_string(),
                        status: StageStatus::Failed,
                        advisories: vec![format!("height_alignment_failed: {error}")],
                    },
                };
            let event = match stage_outcome.status {
                StageStatus::Applied | StageStatus::Degraded => PipelineEvent::completed(
                    PipelineStepId::HeightChannelAlignment,
                    format!("Height-channel alignment: {:?}", stage_outcome.status),
                ),
                StageStatus::Skipped | StageStatus::Failed => PipelineEvent::skipped(
                    PipelineStepId::HeightChannelAlignment,
                    format!(
                        "Height-channel alignment: {:?} ({})",
                        stage_outcome.status,
                        stage_outcome.advisories.join(", ")
                    ),
                ),
            };
            emit_pipeline_event(observer_shared, event)?;
            stage_outcomes.push(stage_outcome);
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::HeightChannelAlignment,
                    "Height-channel alignment not enabled",
                ),
            )?;
        }
        Ok(())
    }

    fn apply_phase_and_gd_stages(
        &mut self,
        provisional_decisions: Vec<roomeq_model::decision_ledger::DecisionRecord>,
    ) -> Result<(
        Vec<roomeq_model::eligibility::ChannelOperationGate>,
        Vec<roomeq_model::decision_ledger::DecisionRecord>,
        Option<roomeq_model::GroupDelayOptSummary>,
    )> {
        let Self {
            channel_chains,
            channel_results,
            curves,
            config,
            sample_rate,
            total_speakers,
            output_dir,
            observer_shared,
            frequency_samples,
            ..
        } = self;
        let sample_rate = *sample_rate;
        let total_speakers = *total_speakers;
        let output_dir = *output_dir;
        let frequency_samples = *frequency_samples;
        // ========================================================================
        // Phase Alignment Optimization (Scenario A: WITH Subwoofers)
        // ========================================================================
        // Phase alignment maximizes energy sum in the crossover region by optimizing
        // delay and polarity. This runs BEFORE group delay optimization.
        // Uses the same sub-main pairing logic as GD-Opt v2 (system config or heuristic).
        // (delay_ms, invert_polarity, sub_name) keyed by main speaker name
        let mut phase_alignment_results: HashMap<String, (f64, bool, String)> = HashMap::new();

        if !should_run_standalone_phase_correction(config)
            && config.optimizer.allow_delay()
            && let Some(phase_config) = &config.optimizer.phase_alignment
            && phase_config.enabled
        {
            let pairings = find_sub_main_pairings(config, curves);

            if pairings.is_empty() {
                warn!("Phase alignment enabled but no valid sub-main pairings found.");
            } else {
                info!("Running phase alignment optimization...");
                send_progress(
                    observer_shared,
                    PipelineStepId::PhaseAlignment,
                    PipelineStepStatus::Started,
                    &RoomOptimizationProgress {
                        current_speaker: String::new(),
                        speaker_index: 0,
                        total_speakers: pairings.len(),
                        iteration: 0,
                        max_iterations: 0,
                        loss: 0.0,
                        overall_progress: 0.0,
                        message: Some("Running phase alignment...".to_string()),
                        epa_preference: None,
                        step_id: None,
                        step_status: None,
                    },
                )?;

                for (sub_name, main_name) in &pairings {
                    let sub_curve = match curves.get(sub_name) {
                        Some(c) => c,
                        None => {
                            warn!(
                                "Subwoofer channel '{}' not found for phase alignment",
                                sub_name
                            );
                            continue;
                        }
                    };

                    if let Some(speaker_curve) = curves.get(main_name) {
                        // Phase alignment requires phase data
                        if sub_curve.phase.is_some() && speaker_curve.phase.is_some() {
                            match phase_alignment::optimize_phase_alignment(
                                sub_curve,
                                speaker_curve,
                                phase_config,
                            ) {
                                Ok(result) => {
                                    info!(
                                        "  Phase alignment '{}' with '{}': delay={:.2}ms, invert={}, improvement={:.2}dB",
                                        main_name,
                                        sub_name,
                                        result.delay_ms,
                                        result.invert_polarity,
                                        result.improvement_db
                                    );
                                    if phase_alignment_results
                                        .insert(
                                            main_name.clone(),
                                            (
                                                result.delay_ms,
                                                result.invert_polarity,
                                                sub_name.clone(),
                                            ),
                                        )
                                        .is_some()
                                    {
                                        warn!(
                                            "Multiple subwoofers mapped to main '{}'; retaining the latest phase-alignment result",
                                            main_name
                                        );
                                    }
                                }
                                Err(e) => {
                                    warn!("  Phase alignment failed for '{}': {}", main_name, e);
                                }
                            }
                        } else {
                            debug!(
                                "  Skipping phase alignment for '{}': no phase data available",
                                main_name
                            );
                        }
                    }
                }
            }
        }

        // Apply phase alignment results. The optimizer returns pairwise relative
        // delays, so resolve all pairs into one absolute non-negative delay schedule
        // before inserting DSP plugins.
        for (speaker_name, (delay_ms, invert, sub_name)) in &phase_alignment_results {
            if *invert {
                let applied = if let Some(chain) = channel_chains.get_mut(speaker_name) {
                    // Insert polarity inversion at the beginning of the chain
                    let invert_plugin = output::create_gain_plugin_with_invert(0.0, true);
                    chain.plugins.insert(0, invert_plugin);
                    true
                } else {
                    false
                };

                if applied {
                    sync_reported_phase_adjustment(
                        speaker_name,
                        channel_results,
                        channel_chains,
                        0.0,
                        true,
                        sample_rate,
                    );
                    info!("  Applied polarity inversion to '{}'", speaker_name);
                }
            }

            debug!(
                "  Phase alignment constraint: delay('{}') - delay('{}') = {:.3} ms",
                speaker_name, sub_name, delay_ms
            );
        }

        apply_phase_alignment_delay_schedule(
            &phase_alignment_results,
            channel_results,
            channel_chains,
            sample_rate,
        );
        if !phase_alignment_results.is_empty() {
            *curves = collect_current_final_curves(channel_results);
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::PhaseAlignment,
                    "Phase alignment complete",
                ),
            )?;
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::PhaseAlignment,
                    "Phase alignment not applied",
                ),
            )?;
        }

        // Group Delay Optimization v1 was removed in the 2.0 simplification pass.
        // The redesigned v2 integration runs below, after phase correction and
        // before IR/EPA/metadata generation.

        // Standalone phase correction (rePhase-style)
        if should_run_standalone_phase_correction(config) {
            send_progress(
                observer_shared,
                PipelineStepId::PhaseCorrection,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: "Phase correction".to_string(),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.96,
                    message: Some("Phase correction...".to_string()),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
        }
        // Evidence intake runs on every assembly: per-channel operation
        // boundaries are evaluated from declared provenance and attached to the
        // result whether or not phase correction is enabled.
        let mut phase_names: Vec<String> = channel_results.keys().cloned().collect();
        // Canonical order: HashMap iteration is per-process random; sort so
        // `operation_gates` (and hashes over it) are deterministic across runs.
        phase_names.sort();
        let gate_inputs: Vec<crate::evidence_intake::ChannelGateInput<'_>> = phase_names
            .iter()
            .filter_map(|name| {
                channel_results.get(name.as_str()).map(|ch| {
                    let source = crate::evidence_intake::resolve_channel_source(config, name);
                    crate::evidence_intake::ChannelGateInput {
                        channel: name,
                        source,
                        freq_hz: ch.initial_curve.freq.as_slice().unwrap_or(&[]),
                        has_phase_data: ch
                            .initial_curve
                            .phase
                            .as_ref()
                            .is_some_and(|p| !p.is_empty()),
                    }
                })
            })
            .collect();
        let phase_gates = crate::evidence_intake::gate_all_channels(&gate_inputs, None);
        let mut phase_refusals = provisional_decisions;
        if should_run_standalone_phase_correction(config)
            && let Some(ref pc_config) = config.optimizer.phase_correction
        {
            for name in &phase_names {
                if let Some(ch) = channel_results.get_mut(name.as_str())
                    && let Some(chain) = channel_chains.get_mut(name.as_str())
                    && let Some(gate) = phase_gates.iter().find(|gate| gate.channel == *name)
                {
                    phase_refusals.extend(apply_phase_correction(
                        name,
                        ch,
                        chain,
                        pc_config,
                        sample_rate,
                        Some(output_dir.unwrap_or(Path::new("."))),
                        gate,
                        config.optimizer.target_response.as_ref(),
                        config
                            .optimizer
                            .schroeder_split
                            .as_ref()
                            .filter(|split| split.enabled)
                            .map(|split| split.schroeder_freq),
                    ));
                }
            }
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::PhaseCorrection,
                    "Phase correction complete",
                ),
            )?;
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::PhaseCorrection,
                    "Phase correction not enabled",
                ),
            )?;
        }

        if should_run_standalone_phase_correction(config)
            && apply_topology_phase_alignment(
                config,
                channel_results,
                channel_chains,
                observer_shared,
                sample_rate,
            )?
        {
            *curves = collect_current_final_curves(channel_results);
        }

        // ─── GD-Opt v2 integration (Phase GD-5) ──────────────────────────────
        // Run after all earlier phase/EQ stages have updated final_curve, but
        // before IR/EPA/metadata so exported reports reflect the audible chain.
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::started(
                PipelineStepId::GroupDelayOptimization,
                "Running GD optimization",
            ),
        )?;
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::new(
                PipelineStepId::GroupDelayOptimization,
                PipelineStepStatus::InProgress,
            )
            .with_message(
                if config.optimizer.processing_mode == ProcessingMode::PhaseLinear {
                    "Phase-linear FIR group-delay optimization..."
                } else {
                    "Group-delay optimization..."
                },
            ),
        )?;
        let group_delay_summary = if config.optimizer.processing_mode == ProcessingMode::PhaseLinear
        {
            try_run_phase_linear_fir_gd(
                config,
                channel_results,
                channel_chains,
                sample_rate,
                output_dir,
            )
        } else {
            try_run_gd_opt_with_frequency_samples(
                config,
                channel_results,
                channel_chains,
                sample_rate,
                frequency_samples,
            )
        };
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::GroupDelayOptimization,
                "GD optimization complete",
            ),
        )?;
        if group_delay_summary
            .as_ref()
            .is_some_and(|summary| summary.applied)
        {
            *curves = collect_current_final_curves(channel_results);
        }

        // Compute IR waveforms (pre- and post-correction) for each channel
        send_progress(
            observer_shared,
            PipelineStepId::ImpulseResponseComputation,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "IR computation".to_string(),
                speaker_index: 0,
                total_speakers,
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.97,
                message: Some("Computing impulse responses...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let ir_total = channel_results.len();
        for (ir_index, (channel_name, result)) in channel_results.iter().enumerate() {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::new(
                    PipelineStepId::ImpulseResponseComputation,
                    PipelineStepStatus::InProgress,
                )
                .with_channel(channel_name.clone())
                .with_channels(ir_index, ir_total)
                .with_message(format!("Computing impulse response for {channel_name}"))
                .with_overall_progress(0.97),
            )?;
            let delay_ms = channel_chains
                .get(channel_name)
                .map(total_chain_delay_ms)
                .unwrap_or(0.0);

            if let Some((pre_ir, post_ir)) =
                roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
                    &result.initial_curve,
                    &result.biquads,
                    result.fir_coeffs.as_deref(),
                    delay_ms,
                    sample_rate,
                )
                && let Some(chain) = channel_chains.get_mut(channel_name)
            {
                chain.pre_ir = Some(pre_ir);
                chain.post_ir = Some(post_ir);
            }
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::ImpulseResponseComputation,
                "Impulse responses computed",
            ),
        )?;
        Ok((phase_gates, phase_refusals, group_delay_summary))
    }

    fn finalize_result(
        self,
        pre_scores: Vec<f64>,
        post_scores: Vec<f64>,
        channel_means: HashMap<String, f64>,
        phase_gates: Vec<roomeq_model::eligibility::ChannelOperationGate>,
        phase_refusals: Vec<roomeq_model::decision_ledger::DecisionRecord>,
        group_delay_summary: Option<roomeq_model::GroupDelayOptSummary>,
    ) -> Result<RoomOptimizationResult> {
        let Self {
            mut channel_chains,
            channel_results,
            curves,
            channel_arrivals,
            stage_outcomes,
            config,
            sample_rate,
            total_speakers,
            output_dir,
            observer_shared,
            store,
            ..
        } = self;
        // Aggregate scores
        let avg_pre_score = if !pre_scores.is_empty() {
            pre_scores.iter().sum::<f64>() / pre_scores.len() as f64
        } else {
            0.0
        };
        let avg_post_score = if !post_scores.is_empty() {
            post_scores.iter().sum::<f64>() / post_scores.len() as f64
        } else {
            0.0
        };

        info!(
            "Average pre-score: {:.4}, post-score: {:.4}",
            avg_pre_score, avg_post_score
        );

        // Identify acoustic groups for consistency checks
        let acoustic_groups = identify_acoustic_groups(config);
        for (group_name, group_channels) in &acoustic_groups {
            if group_channels.len() > 1 {
                debug!("Acoustic Group '{}': {:?}", group_name, group_channels);

                // Perform consistency checks between speakers in the same group
                check_group_consistency(group_name, group_channels, &channel_means, &curves);
            }
        }

        let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
        let epa_per_channel =
            roomeq_engine::output::compute_epa_per_channel(&channel_chains, &epa_cfg);
        let epa_multichannel =
            roomeq_engine::output::compute_epa_multichannel(&channel_chains, &epa_cfg);
        let mixed_phase_per_channel =
            roomeq_engine::output::take_mixed_phase_reports(&mut channel_chains);

        let metadata = OptimizationMetadata {
            final_convolution_sha256: None,
            pre_score: avg_pre_score,
            post_score: avg_post_score,
            algorithm: config.optimizer.algorithm.clone(),
            loss_type: Some(config.optimizer.loss_type.clone()),
            iterations: config.optimizer.max_iter,
            timestamp: chrono::Utc::now().to_rfc3339(),
            inter_channel_deviation: None,
            epa_per_channel,
            epa_multichannel,
            group_delay: group_delay_summary,
            mixed_phase_per_channel,
            perceptual_metrics: None,
            home_cinema_layout: None,
            multi_seat_coverage: None,
            multi_seat_correction: None,
            bass_management: None,
            timing_diagnostics: build_timing_diagnostics(
                config,
                &channel_arrivals,
                &channel_chains,
            ),
            ctc: None,
            perceptual_policy: None,
            bootstrap_uncertainty: None,
            validation_bundle: None,
            supporting_source: None,
            correction_acceptance: None,
            audibility_veto: None,
            veto_adjudication: None,
            optimizer_evidence: None,
            stage_outcomes,
            qa_seed_distribution: None,
            effective_config: None,
            t60_flatness_tolerance_s: config.report_t60_tolerance_s(),
            operation_gates: None,

            provisional_decisions: phase_refusals,
            epa_provenance: None,
            playback_summary: None,
            ..Default::default()
        };

        let mut result = RoomOptimizationResult {
            finalized_decisions: None,
            channels: channel_chains,
            channel_results,
            deployed_source_curves: HashMap::new(),
            combined_pre_score: avg_pre_score,
            combined_post_score: avg_post_score,
            metadata,
        };
        result.metadata.operation_gates = Some(phase_gates);

        // Compute inter-channel deviation and optionally correct it
        if curves.len() > 1 {
            send_progress(
                observer_shared,
                PipelineStepId::ChannelMatching,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: "Channel matching".to_string(),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.98,
                    message: Some("Channel matching analysis...".to_string()),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
            compute_and_correct_icd(&mut result, config, sample_rate);
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::ChannelMatching,
                    "Channel matching complete",
                ),
            )?;
        } else {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::skipped(
                    PipelineStepId::ChannelMatching,
                    "Channel matching not needed",
                ),
            )?;
        }

        let sidecar_dir = output_dir.unwrap_or(Path::new("."));
        refresh_temporal_ir_evidence(&mut result, config, sample_rate, sidecar_dir);
        prepare_cumulative_correction(
            &mut result,
            sample_rate,
            config.optimizer.smooth_n,
            (config.optimizer.min_freq, config.optimizer.max_freq),
            sidecar_dir,
            config.optimizer.processing_mode.clone(),
            group_delay_budget_ms(config),
        )?;
        record_missing_fir_reversions(
            &mut result,
            config.optimizer.processing_mode.clone(),
            config.optimizer.fir.is_some(),
        );
        let level_alignment =
            prepare_final_channel_level_alignment(&mut result, config, sample_rate, sidecar_dir);
        result.metadata.stage_outcomes.push(level_alignment);

        emit_pipeline_event(
            observer_shared,
            PipelineEvent::started(PipelineStepId::MetadataRefresh, "Refreshing reports"),
        )?;
        refresh_final_reports(&mut result, config, sample_rate, sidecar_dir);
        apply_ctc_if_enabled(&mut result, config, sample_rate, output_dir)?;
        crate::export::bind_final_convolution_artifacts(
            &mut result,
            sidecar_dir,
            store,
            sample_rate,
        )?;
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::MetadataRefresh, "Reports refreshed"),
        )?;

        Ok(result)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_generic_result_with_frequency_samples(
    generic: GenericChannelCollection,
    total_speakers: usize,
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    observer_shared: &SharedPipelineObserver,
    store: &dyn crate::artifacts::ArtifactStore,
    frequency_samples: usize,
) -> Result<RoomOptimizationResult> {
    let GenericChannelCollection {
        channel_chains,
        channel_results,
        pre_scores,
        post_scores,
        curves,
        channel_means,
        channel_arrivals,
        provisional_decisions,
    } = generic;

    let mut state = GenericAssemblyState {
        channel_chains,
        channel_results,
        curves,
        channel_arrivals,
        stage_outcomes: Vec::new(),
        config,
        sample_rate,
        total_speakers,
        output_dir,
        observer_shared,
        store,
        frequency_samples,
    };

    state.apply_timing_alignment()?;
    let (broadband_timbre_supported, spectral_band) = state.apply_spectral_alignment()?;
    state.apply_inter_channel_timbre_matching(broadband_timbre_supported, spectral_band)?;
    state.apply_height_alignment(broadband_timbre_supported)?;
    let (phase_gates, phase_refusals, group_delay_summary) =
        state.apply_phase_and_gd_stages(provisional_decisions)?;
    state.finalize_result(
        pre_scores,
        post_scores,
        channel_means,
        phase_gates,
        phase_refusals,
        group_delay_summary,
    )
}
