
use super::broadband::broadband_matching_within_correction_band;
use super::broadband::broadband_shelves_supported_by_band;
use super::broadband::shared_alignment_fit_band;
use super::consts::FINAL_CHANNEL_LEVEL_MAX_TRIM_DB;
use super::consts::FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
use super::consts::final_role_level_alignment_gains;
use super::insert::insert_final_level_gain;
use super::insert::insert_topology_height_residual_delay;
use super::helpers::find_sub_main_pairings;
use super::helpers::is_subwoofer_channel;
use super::misc_mod::commit_or_restore_routed_safety_replay;
use super::misc_mod::phase_arrivals_for_channels_with_frequency_samples;
use super::misc_mod::retained_fir_coeffs_by_channel;
use super::misc_mod::stage_logical_input_plugins;
use super::misc_mod::uses_routed_home_cinema_inputs;
use super::phase::*;
use super::refresh::refresh_deployed_inter_channel_deviation;
use super::refresh::refresh_non_routed_deployed_source_curves;
use super::room_optimization_progress::SharedPipelineObserver;
use super::room_optimization_progress::emit_pipeline_event;
use super::room_optimization_progress::send_progress;
pub use super::room_optimization_progress::*;
pub use super::room_optimization_result::*;
use super::routed::routed_correction_candidate_underfill_db;
use super::routed::routed_target_underfill_db;
use super::routed::routed_topology_owns_phase_alignment;
pub use super::types::*;
use crate::chain_realization::total_chain_delay_ms;
use log::{debug, warn};
use roomeq_engine::{PipelineEvent, PipelineStepId, PipelineStepStatus, output, phase_alignment};
use roomeq_model::{
    AutoeqError, ChannelDspChain, Curve, ProcessingMode, Result, RoomConfig, StageCheck,
    StageCheckKind, StageOutcome, StageStatus,
};
use std::collections::HashMap;
use std::path::Path;

pub(super) fn apply_inter_channel_timbre_matching_stage(
    config: &RoomConfig,
    sample_rate: f64,
    deployed_source_curves: &HashMap<String, Curve>,
    channel_results: &mut HashMap<String, ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
) -> Option<StageOutcome> {
    let timbre_config = config
        .optimizer
        .inter_channel_timbre_matching
        .as_ref()
        .filter(|config| config.enabled)?;
    if !broadband_matching_within_correction_band(config) {
        return Some(StageOutcome {
            stage: "inter_channel_timbre_matching".into(),
            status: StageStatus::Skipped,
            advisories: vec!["broadband_shelves_outside_correction_band".into()],
            checks: Vec::new(),
        });
    }
    let corrected_curves: HashMap<String, Curve> = channel_results
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, result)| {
            (
                name.clone(),
                deployed_source_curves
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| result.final_curve.clone()),
            )
        })
        .collect();
    let reference_curves = channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
    if !broadband_shelves_supported_by_band((fit_min_freq, fit_max_freq)) {
        return Some(StageOutcome {
            stage: "inter_channel_timbre_matching".into(),
            status: StageStatus::Skipped,
            advisories: vec!["broadband_shelves_outside_measured_passband".into()],
            checks: Vec::new(),
        });
    }

    Some(
        match roomeq_engine::inter_channel_timbre_matching::compute_inter_channel_timbre_matching_with_threshold(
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
                        result.status
                            == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Applied
                    })
                    .count();
                let failed_count = timbre_results
                    .values()
                    .filter(|result| {
                        result.status
                            == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Failed
                    })
                    .count();

            let mut routed_rejections = Vec::new();
            for (channel_name, timbre_result) in &timbre_results {
                let plugins =
                    roomeq_engine::inter_channel_timbre_matching::create_timbre_matching_plugins(
                        timbre_result,
                        sample_rate,
                    );
                let plugins = stage_logical_input_plugins(config, plugins);
                if let (Some(base_curve), Some(chain)) = (
                    deployed_source_curves.get(channel_name),
                    channel_chains.get(channel_name),
                ) && let Some(baseline_underfill_db) =
                    routed_target_underfill_db(base_curve, chain)
                    && let Some(underfill_db) = routed_correction_candidate_underfill_db(
                    base_curve,
                    chain,
                    &plugins,
                    sample_rate,
                ) && underfill_db > baseline_underfill_db + 1.0e-6
                {
                    routed_rejections.push(format!(
                        "{channel_name}: rejected timbre correction because routed target underfill would regress from {baseline_underfill_db:.3} to {underfill_db:.3} dB"
                    ));
                    continue;
                }
                if !plugins.is_empty()
                    && let Some(chain) = channel_chains.get_mut(channel_name)
                {
                        chain.plugins.extend(plugins);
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
                    }
                }

            let status = if !routed_rejections.is_empty()
                || (failed_count > 0 && applied_count > 0)
            {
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
            advisories.extend(routed_rejections);
                advisories.sort();
                advisories.dedup();
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status,
                    advisories,
                }
            }
            Err(error) => {
                warn!("Inter-channel timbre matching failed: {error}");
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("invalid_reference: {error}")],
                }
            }
        },
    )
}

/// Re-establish role-pair levels after the channel-local final safety gate.
/// The serialized pre-route gain scales both the main and redirected-bass
/// branches exactly once, and replay verifies the deployed result.
pub(super) fn apply_final_channel_level_alignment(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<StageOutcome> {
    apply_final_channel_level_alignment_with_evidence(
        result,
        config,
        sample_rate,
        sidecar_dir,
        &mut Vec::new(),
    )
}

fn sub_outputs_for_alignment(
    result: &RoomOptimizationResult,
) -> std::collections::BTreeSet<String> {
    result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .map(|graph| {
            graph
                .routes
                .iter()
                .filter(|route| {
                    matches!(
                        route.route_kind.as_str(),
                        "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
                    )
                })
                .map(|route| route.destination.clone())
                .collect()
        })
        .unwrap_or_default()
}

fn protected_outputs_for_alignment(
    result: &RoomOptimizationResult,
    policy: &roomeq_model::FinalizationConfig,
) -> std::collections::BTreeSet<String> {
    let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
    else {
        return std::collections::BTreeSet::new();
    };
    let Ok(physical) =
        roomeq_engine::physical_routing::resolve_physical_routing(&result.channels, graph)
    else {
        return std::collections::BTreeSet::new();
    };
    if physical
        .inputs
        .iter()
        .any(|input| input.plugins.iter().any(|p| p.plugin_type == "limiter"))
    {
        return std::collections::BTreeSet::new();
    }
    let subs = sub_outputs_for_alignment(result);
    let mut protected = std::collections::BTreeSet::new();
    for output in &physical.outputs {
        for (index, plugin) in output
            .plugins
            .iter()
            .enumerate()
            .filter(|(_, p)| p.plugin_type == "limiter")
        {
            let Ok(ceiling) = roomeq_engine::runtime_limiter::ceiling(plugin) else {
                return std::collections::BTreeSet::new();
            };
            if !policy.subwoofer_limiter
                || !subs.contains(&output.name)
                || index + 1 != output.plugins.len()
                || ceiling > policy.output_ceiling_dbfs
            {
                return std::collections::BTreeSet::new();
            }
            protected.insert(output.name.clone());
        }
    }
    if policy.subwoofer_limiter && protected != subs {
        return std::collections::BTreeSet::new();
    }
    protected
}

fn headroom_for_channel_db_from_peaks(
    electrical_peaks: &Result<
        Vec<roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak>,
    >,
    protected_outputs: &std::collections::BTreeSet<String>,
    ceiling_dbfs: f64,
    channel: &str,
) -> f64 {
    if !ceiling_dbfs.is_finite() {
        return 0.0;
    }
    let Ok(outputs) = electrical_peaks else {
        return 0.0;
    };
    let matching: Vec<_> = outputs
        .iter()
        .filter(|output| {
            !protected_outputs.contains(&output.output)
                && output.inputs.iter().any(|input| input == channel)
        })
        .collect();
    if matching.is_empty() {
        return 0.0;
    }
    let mut min_headroom = f64::INFINITY;
    let mut saw_finite_peak = false;
    for output in matching {
        match output.peak_dbfs {
            Some(peak) if peak.is_finite() => {
                saw_finite_peak = true;
                min_headroom = min_headroom.min((ceiling_dbfs - peak).max(0.0));
            }
            Some(_) => return 0.0,
            None => {}
        }
    }
    if saw_finite_peak { min_headroom } else { 0.0 }
}

pub(super) fn apply_final_channel_level_alignment_with_evidence(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
    refused_splices: &mut Vec<roomeq_model::CrossoverCancellationEvidence>,
) -> Result<StageOutcome> {
    let policy = &config.optimizer.finalization;
    let ceiling_dbfs = policy.output_ceiling_dbfs;
    let protected_outputs = protected_outputs_for_alignment(result, policy);
    let electrical_peaks = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        sample_rate,
        sidecar_dir,
        policy,
    );
    let headroom_for_channel_db = |ch: &str| {
        headroom_for_channel_db_from_peaks(&electrical_peaks, &protected_outputs, ceiling_dbfs, ch)
    };
    // Generic groups do not populate deployed_source_curves. Recheck the final
    // reported group response against its explicit shared target after ICD and
    // safety replay, which can change the upper-band level after initial alignment.
    if result.deployed_source_curves.is_empty() {
        let trims: Vec<_> = result
            .channel_results
            .iter()
            .filter_map(|(name, channel)| {
                let chain = result.channels.get(name)?;
                chain.drivers.as_ref()?;
                let target: Curve = chain.target_curve.clone()?.into();
                let residual = roomeq_engine::spectral_align::upper_band_target_reference(
                    &channel.final_curve,
                    &target,
                    config.optimizer.max_freq,
                )?;
                Some((name.clone(), residual))
            })
            .collect();
        if !trims.is_empty() {
            for (name, residual) in &trims {
                let max_positive_gain = headroom_for_channel_db(name).clamp(0.0, 12.0);
                let gain = (-residual).clamp(-12.0, max_positive_gain);
                if gain.abs() > 1e-6 {
                    if let Some(chain) = result.channels.get_mut(name) {
                        insert_final_level_gain(chain, gain, false);
                    }
                    sync_reported_gain_adjustment(
                        name,
                        &mut result.channel_results,
                        &mut result.channels,
                        gain,
                        false,
                        sample_rate,
                    );
                }
            }
            let worst_residual = trims
                .iter()
                .map(|(name, _)| {
                    let target: Curve = result.channels[name].target_curve.clone().unwrap().into();
                    roomeq_engine::spectral_align::upper_band_target_reference(
                        &result.channel_results[name].final_curve,
                        &target,
                        config.optimizer.max_freq,
                    )
                    .map(f64::abs)
                    .unwrap_or(f64::INFINITY)
                })
                .fold(0.0_f64, f64::max);
            let mut check =
                StageCheck::pass("final_upper_band_target_error_db", StageCheckKind::Safety);
            check.observed = Some(worst_residual);
            check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
            check.passed = worst_residual <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
            return Ok(StageOutcome {
                checks: vec![check],
                stage: "final_channel_level_alignment".to_string(),
                status: if worst_residual <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
                    StageStatus::Applied
                } else {
                    StageStatus::Degraded
                },
                advisories: Vec::new(),
            });
        }
    }
    let curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    // Freeze support from measurements, not the candidate being judged.
    // Otherwise a spectral correction can shrink the calibration band.
    let reference_curves = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect::<HashMap<_, _>>();
    let (mut gains, spread_before_db, alignment_band) =
        final_role_level_alignment_gains(config, &curves, &reference_curves);
    // Re-anchor the aligned channels to their calibrated target level.
    // Down-only alignment preserves relative levels but can leave every
    // channel below the absolute target the native seat gate scores
    // against; a common restore keeps the spread the verification below
    // checks while removing that broadband penalty. The restore only
    // compensates attenuation the alignment itself applied: a candidate
    // may deliberately trade common level for lower electrical or
    // physical drive, and re-anchoring that trade away would silently
    // defeat the drive ranking that selected it. It never raises a
    // channel above its measured level in the alignment band, and the
    // final level gains elsewhere in this module bound trims to 12 dB;
    // electrical and replay gates still bound the delivered graph.
    let band_mean = |curve: &Curve| -> Option<f64> {
        let (mut sum, mut count) = (0.0_f64, 0usize);
        for (freq, level) in curve.freq.iter().zip(curve.spl.iter()) {
            if *freq >= alignment_band.0 && *freq <= alignment_band.1 {
                sum += level;
                count += 1;
            }
        }
        (count > 0).then(|| sum / count as f64)
    };
    let target_restore = curves
        .iter()
        .filter_map(|(name, curve)| {
            let target: Curve = result
                .channels
                .get(name)
                .and_then(|chain| chain.target_curve.clone())?
                .into();
            let (mut sum, mut count) = (0.0_f64, 0usize);
            for (freq, level) in curve.freq.iter().zip(curve.spl.iter()) {
                if *freq < alignment_band.0 || *freq > alignment_band.1 {
                    continue;
                }
                let target_level = target
                    .freq
                    .iter()
                    .zip(target.spl.iter())
                    .min_by(|a, b| {
                        (a.0 - freq)
                            .abs()
                            .partial_cmp(&(b.0 - freq).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(_, value)| *value)?;
                sum += target_level - level;
                count += 1;
            }
            (count > 0).then(|| sum / count as f64)
        })
        .reduce(f64::min);
    let measured_restore = curves
        .iter()
        .filter_map(|(name, curve)| {
            let initial = reference_curves.get(name)?;
            Some(band_mean(initial)? - band_mean(curve)?)
        })
        .reduce(f64::min);
    let max_reanchor_headroom_db = curves
        .keys()
        .map(|name| {
            let base_gain = gains.get(name).copied().unwrap_or(0.0);
            (headroom_for_channel_db(name) - base_gain).max(0.0)
        })
        .fold(12.0_f64, f64::min);
    let deepest_alignment_gain = gains.values().copied().fold(0.0_f64, f64::min);
    let level_reanchor_db = if deepest_alignment_gain < -0.01 {
        target_restore
            .map(|restore| {
                restore
                    .min(measured_restore.unwrap_or(restore))
                    .min(-deepest_alignment_gain)
            })
            .unwrap_or(0.0)
            .min(max_reanchor_headroom_db)
            .clamp(0.0, 12.0)
    } else {
        0.0
    };
    if level_reanchor_db > 0.01 {
        for name in curves.keys() {
            *gains.entry(name.clone()).or_insert(0.0) += level_reanchor_db;
        }
    }
    // Cap alignment trims (see FINAL_CHANNEL_LEVEL_MAX_TRIM_DB). Relative
    // alignment is preserved; any spread the cap leaves behind is accepted
    // at the verification below instead of rejecting the candidate.
    for (name, gain) in &mut gains {
        *gain = (*gain)
            .max(-FINAL_CHANNEL_LEVEL_MAX_TRIM_DB)
            .min(headroom_for_channel_db(name).max(0.0));
    }

    if !spread_before_db.is_finite() {
        return Err(AutoeqError::OptimizationFailed {
            message: "final channel level spread is non-finite".to_string(),
        });
    }

    if gains.is_empty() {
        let mut check = StageCheck::pass("final_channel_level_spread_db", StageCheckKind::Safety);
        check.observed = Some(spread_before_db);
        check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
        return Ok(StageOutcome {
            checks: vec![check],
            stage: "final_channel_level_alignment".to_string(),
            status: StageStatus::Skipped,
            advisories: vec![format!(
                "alignment_band_hz={:.1}-{:.1}; spread_before_db={spread_before_db:.3}; spread_after_db={spread_before_db:.3}",
                alignment_band.0, alignment_band.1
            )],
        });
    }

    let snapshot = result.clone();
    let routed_sources = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|report| report.routing_graph.as_ref())
        .map(|graph| {
            graph
                .routes
                .iter()
                .map(|route| route.source_channel.clone())
                .collect::<std::collections::HashSet<_>>()
        })
        .unwrap_or_default();

    let mut applied = gains.iter().collect::<Vec<_>>();
    applied.sort_by_key(|(left, _)| *left);
    for (name, gain_db) in &applied {
        let routed = routed_sources.contains(*name);
        if let Some(chain) = result.channels.get_mut(*name) {
            insert_final_level_gain(chain, **gain_db, routed);
        }
        sync_reported_gain_adjustment(
            name,
            &mut result.channel_results,
            &mut result.channels,
            **gain_db,
            false,
            sample_rate,
        );
    }

    if let Some(graph) = result
        .metadata
        .bass_management
        .as_mut()
        .and_then(|report| report.routing_graph.as_mut())
    {
        for (name, gain_db) in &applied {
            *graph.input_trim_db.entry((*name).clone()).or_insert(0.0) += **gain_db;
        }
        graph
            .advisories
            .push("final_channel_levels_realigned_after_safety".to_string());
    }

    let replay = if let Some(report) = result.metadata.bass_management.as_ref()
        && let Some(graph) = report.routing_graph.as_ref()
    {
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // Without calibrated main/sub timing the coherent splice verdict is
        // arbitrary: verify levels on unenforced curves instead of rejecting
        // the alignment on luck. Level matching itself is phase-independent.
        if crate::topology::crossover_timing_refused(report.optimization.as_ref()) {
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &fir_coeffs,
                graph,
                report.optimization.as_ref(),
                sample_rate,
                sidecar_dir,
            )
        } else {
            let (curves, splices) =
                crate::topology::reconstruct_deployed_source_curves_with_evidence(
                    &result.channels,
                    &fir_coeffs,
                    graph,
                    report.optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                );
            if curves.is_err() {
                // Preserve observations on the trial before restoring its previous graph.
                refused_splices.extend(splices.into_iter().filter(|splice| !splice.accepted));
            }
            curves
        }
    } else {
        Ok(result
            .channel_results
            .iter()
            .map(|(name, channel)| (name.clone(), channel.final_curve.clone()))
            .collect())
    };
    result.deployed_source_curves = match replay {
        Ok(curves) => curves,
        Err(error) => {
            *result = snapshot;
            return Err(error);
        }
    };

    let verification_curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    let (_, spread_after_db, _) =
        final_role_level_alignment_gains(config, &verification_curves, &reference_curves);
    if !spread_after_db.is_finite() {
        *result = snapshot;
        return Err(AutoeqError::OptimizationFailed {
            message: format!(
                "final channel level spread {spread_after_db:.3} dB exceeds {:.3} dB",
                FINAL_CHANNEL_LEVEL_TOLERANCE_DB
            ),
        });
    }

    refresh_deployed_inter_channel_deviation(result, config);
    // Residual spread beyond tolerance is accepted as a Degraded outcome:
    // trims are capped (above), so exact broadband equality is no longer
    // chased at the cost of discarding the whole correction. The measured
    // spread stays on the check against its original limit.
    let spread_accepted = spread_after_db > FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
    let mut check = if spread_accepted {
        StageCheck::fail(
            "final_channel_level_spread_db",
            StageCheckKind::Safety,
            "residual spread accepted after trim cap",
        )
    } else {
        StageCheck::pass("final_channel_level_spread_db", StageCheckKind::Safety)
    };
    check.observed = Some(spread_after_db);
    check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
    Ok(StageOutcome {
        checks: vec![check],
        stage: "final_channel_level_alignment".to_string(),
        status: if spread_accepted {
            StageStatus::Degraded
        } else {
            StageStatus::Applied
        },
        advisories: std::iter::once(format!(
            "alignment_band_hz={:.1}-{:.1}; spread_before_db={spread_before_db:.3}; spread_after_db={spread_after_db:.3}",
            alignment_band.0, alignment_band.1
        ))
        .chain(
            applied
                .into_iter()
                .map(|(name, gain_db)| format!("{name}:{gain_db:.3}dB")),
        )
        .chain(
            spread_accepted.then(|| {
                format!(
                    "residual_spread_accepted_after_trim_cap:max_trim_db={FINAL_CHANNEL_LEVEL_MAX_TRIM_DB:.1}"
                )
            }),
        )
        .collect(),
    })
}

pub(super) fn apply_final_correction_safety_gate_preserving_routed_crossover(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Result<()> {
    let routed_snapshot = if let Some(report) = result.metadata.bass_management.as_ref()
        && let Some(graph) = report.routing_graph.clone()
    {
        let optimization = report.optimization.clone();
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // An accepted joint-route residual must not fail the run here after
        // surviving every correction stage: snapshot best-effort curves with
        // a degraded advisory instead. Anything else keeps the hard error.
        // Without calibrated main/sub timing there is no coherent verdict to
        // snapshot: use unenforced curves directly instead of rejecting the
        // safety replay on luck.
        let mut splice_degraded = Vec::new();
        let deployed = if crate::topology::crossover_timing_refused(optimization.as_ref()) {
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &fir_coeffs,
                &graph,
                optimization.as_ref(),
                sample_rate,
                sidecar_dir,
            )?
        } else {
            crate::topology::reconstruct_deployed_snapshot_best_effort(
                &result.channels,
                &fir_coeffs,
                &graph,
                optimization.as_ref(),
                sample_rate,
                sidecar_dir,
                &mut splice_degraded,
            )?
        };
        for entry in &splice_degraded {
            result.metadata.stage_outcomes.push(StageOutcome {
                checks: Vec::new(),
                stage: "routed_splice_final_replay".to_string(),
                status: StageStatus::Degraded,
                advisories: vec![format!("splice_cancellation_reverted_{entry}")],
            });
        }
        Some((result.clone(), deployed, graph, optimization))
    } else {
        None
    };

    super::room_optimization_result::apply_final_correction_safety_gate(
        result,
        sample_rate,
        smoothing_n,
        evaluation_band,
        sidecar_dir,
        processing_mode,
        group_delay_budget_ms,
    );

    // The safety gate may serialize per-output gain changes after the deployed
    // curves were captured. For non-routed results, publish the newly realized
    // channel curves before final role-pair alignment. An empty map is the
    // intentional sentinel for generic driver groups and must remain empty.
    if routed_snapshot.is_none() {
        refresh_non_routed_deployed_source_curves(result, sample_rate, sidecar_dir)?;
    }

    if let Some((pre_safety_result, pre_safety_deployed, graph, optimization)) = routed_snapshot {
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // Without calibrated main/sub timing the coherent splice verdict is
        // arbitrary: replay unenforced instead of restoring pre-gate DSP on
        // luck. Structural replay failures still restore and fail.
        let post_safety_deployed =
            if crate::topology::crossover_timing_refused(optimization.as_ref()) {
                crate::topology::reconstruct_deployed_source_curves_unenforced(
                    &result.channels,
                    &fir_coeffs,
                    &graph,
                    optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                )
            } else {
                crate::topology::reconstruct_deployed_source_curves(
                    &result.channels,
                    &fir_coeffs,
                    &graph,
                    optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                )
            };
        commit_or_restore_routed_safety_replay(
            result,
            pre_safety_result,
            pre_safety_deployed,
            post_safety_deployed,
        )?;
    }

    Ok(())
}

pub(super) fn apply_topology_phase_alignment(
    config: &RoomConfig,
    channel_results: &mut HashMap<String, roomeq_engine::room_result::ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
    observer_shared: &SharedPipelineObserver,
    sample_rate: f64,
) -> Result<bool> {
    let Some(phase_config) = config
        .optimizer
        .phase_alignment
        .as_ref()
        .filter(|phase| phase.enabled && config.optimizer.allow_delay())
    else {
        return Ok(false);
    };

    // Routed topologies already optimize main/sub relative delay and polarity
    // per logical source. Adding a physical-output delay here would shift every
    // sub route after that optimization and recreate a crossover cancellation.
    if routed_topology_owns_phase_alignment(channel_chains) {
        debug!("Skipping standalone phase alignment for route-owned topology");
        return Ok(false);
    }

    let curves = collect_current_final_curves(channel_results);
    let pairings = find_sub_main_pairings(config, &curves);
    if pairings.is_empty() {
        return Ok(false);
    }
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
            message: Some("Running topology phase alignment...".to_string()),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;
    let mut results = HashMap::new();
    for (sub_name, main_name) in pairings {
        let Some(sub_curve) = curves.get(&sub_name) else {
            continue;
        };
        let Some(main_curve) = curves.get(&main_name) else {
            continue;
        };
        if sub_curve.phase.is_none() || main_curve.phase.is_none() {
            continue;
        }
        match phase_alignment::optimize_phase_alignment(sub_curve, main_curve, phase_config) {
            Ok(result) => {
                results.insert(
                    main_name,
                    (result.delay_ms, result.invert_polarity, sub_name),
                );
            }
            Err(error) => warn!("Topology phase alignment failed: {error}"),
        }
    }
    for (main_name, (_, invert, _)) in &results {
        if *invert && let Some(chain) = channel_chains.get_mut(main_name) {
            chain
                .plugins
                .insert(0, output::create_gain_plugin_with_invert(0.0, true));
            sync_reported_phase_adjustment(
                main_name,
                channel_results,
                channel_chains,
                0.0,
                true,
                sample_rate,
            );
        }
    }
    apply_phase_alignment_delay_schedule(&results, channel_results, channel_chains, sample_rate);
    if !results.is_empty() {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::PhaseAlignment,
                "Topology phase alignment complete",
            ),
        )?;
    }
    Ok(!results.is_empty())
}

pub(super) fn apply_topology_height_alignment_with_frequency_samples(
    result: &mut RoomOptimizationResult,
    height_config: &roomeq_model::HeightChannelAlignmentConfig,
    config: &RoomConfig,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    sample_rate: f64,
    frequency_samples: usize,
) -> StageOutcome {
    let mut timbre_outside_band =
        height_config.match_timbre && !broadband_matching_within_correction_band(config);
    let mut height_config = height_config.clone();
    if timbre_outside_band {
        height_config.match_timbre = false;
    }
    let mut channel_arrivals = phase_arrivals_for_channels_with_frequency_samples(
        config,
        &result.channel_results,
        probe_arrival_overrides,
        frequency_samples,
    );
    for (channel_name, arrival_ms) in &mut channel_arrivals {
        if let Some(chain) = result.channels.get(channel_name) {
            *arrival_ms += total_chain_delay_ms(chain);
        }
    }
    let corrected_curves = collect_current_final_curves(&result.channel_results);
    let reference_curves = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
    if height_config.match_timbre
        && !broadband_shelves_supported_by_band((fit_min_freq, fit_max_freq))
    {
        timbre_outside_band = true;
        height_config.match_timbre = false;
    }
    let mut height_results =
        match roomeq_engine::height_channel_alignment::compute_height_channel_alignment_with_coherence_threshold(
            &corrected_curves,
            &channel_arrivals,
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
            Ok(results) => results,
            Err(error) => {
                return StageOutcome {
                    checks: Vec::new(),
                    stage: "height_channel_alignment".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("height_alignment_failed: {error}")],
                };
            }
        };

    let failed_count = height_results
        .values()
        .filter(|height| {
            height.status == roomeq_engine::height_channel_alignment::HeightAlignmentStatus::Failed
        })
        .count();
    let mut applied_count = 0;
    for (channel_name, height_result) in &mut height_results {
        let mut applied = false;
        if let Some(alignment) = &height_result.alignment {
            let (eq_plugin, gain_plugin) =
                roomeq_engine::spectral_align::create_alignment_plugins(alignment, sample_rate);
            let plugins = stage_logical_input_plugins(
                config,
                eq_plugin.into_iter().chain(gain_plugin).collect(),
            );
            if let (Some(base_curve), Some(chain)) = (
                result.deployed_source_curves.get(channel_name),
                result.channels.get(channel_name),
            ) && let Some(baseline_underfill_db) = routed_target_underfill_db(base_curve, chain)
                && let Some(candidate_underfill_db) = routed_correction_candidate_underfill_db(
                    base_curve,
                    chain,
                    &plugins,
                    sample_rate,
                )
                && candidate_underfill_db > baseline_underfill_db + 1.0e-6
            {
                height_result.advisories.push(format!(
                    "{channel_name}: rejected height spectral alignment because routed target underfill would regress from {baseline_underfill_db:.3} to {candidate_underfill_db:.3} dB"
                ));
                continue;
            }
            if let Some(chain) = result.channels.get_mut(channel_name) {
                chain.plugins.extend(plugins);
            }
            let filters =
                roomeq_engine::spectral_align::create_alignment_filters(alignment, sample_rate);
            sync_reported_biquad_adjustment(
                channel_name,
                &mut result.channel_results,
                &mut result.channels,
                &filters,
                sample_rate,
            );
            if alignment.flat_gain_db.abs() >= roomeq_engine::spectral_align::MIN_CORRECTION_DB {
                sync_reported_gain_adjustment(
                    channel_name,
                    &mut result.channel_results,
                    &mut result.channels,
                    alignment.flat_gain_db,
                    false,
                    sample_rate,
                );
            }
            applied = true;
        }
        // `channel_arrivals` already includes every delay currently present
        // in the chain. A positive residual is therefore additional delay,
        // even when an earlier alignment stage inserted another delay plugin.
        let delay_applied = result.channels.get_mut(channel_name).is_some_and(|chain| {
            insert_topology_height_residual_delay(
                chain,
                height_result.delay_ms,
                config.optimizer.allow_delay(),
                uses_routed_home_cinema_inputs(config),
            )
        });
        if delay_applied {
            sync_reported_phase_adjustment(
                channel_name,
                &mut result.channel_results,
                &mut result.channels,
                height_result.delay_ms,
                false,
                sample_rate,
            );
            applied = true;
        }
        applied_count += usize::from(applied);
    }

    let mut advisories = height_results
        .values()
        .flat_map(|height| height.advisories.iter().cloned())
        .collect::<Vec<_>>();
    if height_results.is_empty() {
        advisories.push("no_height_channels".to_string());
    }
    if timbre_outside_band {
        advisories.push("broadband_shelves_outside_correction_band".into());
    }
    advisories.sort();
    advisories.dedup();
    let degraded = advisories.iter().any(|advisory| {
        advisory.ends_with("_missing")
            || advisory.ends_with("_untrustworthy")
            || advisory == "height_objective_acceptance_failed"
            || advisory == "height_arrives_after_reference"
            || advisory == "height_delay_limit_exceeded"
            || advisory.contains("rejected height spectral alignment")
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

#[cfg(test)]
mod b1_tests {
    use super::*;
    use ndarray::Array1;
    use roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak;
    use roomeq_model::{DriverDspChain, MeasurementSource, OptimizerConfig, SpeakerConfig};
    use std::collections::{BTreeMap, BTreeSet};

    fn test_curve(level_db: f64) -> Curve {
        Curve {
            freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 96),
            spl: Array1::from_elem(96, level_db),
            phase: Some(Array1::zeros(96)),
            ..Curve::default()
        }
    }

    fn stereo_config(ceiling_dbfs: f64) -> RoomConfig {
        let mut speakers = HashMap::new();
        speakers.insert(
            "L".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(80.0))),
        );
        speakers.insert(
            "R".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(80.0))),
        );
        let mut optimizer = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            min_freq: 20.0,
            max_freq: 200.0,
            ..Default::default()
        };
        optimizer.finalization.output_ceiling_dbfs = ceiling_dbfs;
        RoomConfig {
            version: roomeq_model::default_config_version(),
            system: None,
            speakers,
            crossovers: None,
            target_curve: None,
            optimizer,
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        }
    }

    fn stereo_result(
        left_db: f64,
        right_db: f64,
        left_pre_gain_db: f64,
        right_pre_gain_db: f64,
        target_db: f64,
    ) -> RoomOptimizationResult {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut right_chain = result.channels["L"].clone();
        right_chain.channel = "R".to_string();
        result.channels.insert("R".to_string(), right_chain);
        let mut right_res = result.channel_results["L"].clone();
        right_res.name = "R".to_string();
        result.channel_results.insert("R".to_string(), right_res);

        let target: roomeq_model::CurveData = test_curve(target_db).into();
        for (name, level, pre_gain_db) in [
            ("L", left_db, left_pre_gain_db),
            ("R", right_db, right_pre_gain_db),
        ] {
            let chain = result.channels.get_mut(name).unwrap();
            chain.target_curve = Some(target.clone());
            if pre_gain_db.abs() > 1e-9 {
                chain
                    .plugins
                    .push(roomeq_engine::output::create_gain_plugin(pre_gain_db));
            }
            let ch_res = result.channel_results.get_mut(name).unwrap();
            ch_res.initial_curve = test_curve(80.0);
            ch_res.final_curve = test_curve(level);
            result
                .deployed_source_curves
                .insert(name.to_string(), test_curve(level));
        }
        result
    }

    fn alignment_gains(chain: &ChannelDspChain) -> Vec<f64> {
        chain
            .plugins
            .iter()
            .filter(|p| p.parameters["label"].as_str() == Some("final_channel_level_alignment"))
            .map(|p| p.parameters["gain_db"].as_f64().unwrap())
            .collect()
    }

    #[test]
    fn reanchor_is_clamped_to_zero_when_channels_are_at_ceiling() {
        // Both L and R already sit at 0.0 dBFS (0.0 dB headroom) with unrouted
        // `["channel", "L"]` / `["channel", "R"]` output IDs, while L is 2 dB
        // above R and R sits 2 dB below target. Re-anchoring must clamp to 0.0
        // so R is never boosted past output_ceiling_dbfs.
        let config = stereo_config(0.0);
        let mut result = stereo_result(78.0, 76.0, 0.0, 0.0, 80.0);
        let dir = tempfile::tempdir().unwrap();

        let outcome =
            apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path())
                .unwrap();
        assert_eq!(outcome.status, StageStatus::Applied);
        for gain in alignment_gains(&result.channels["L"]) {
            assert!(gain <= 0.0, "expected down-only trim on L, got {gain}");
        }
        assert!(
            alignment_gains(&result.channels["R"]).is_empty(),
            "R at ceiling must not receive positive re-anchor gain"
        );

        let peaks = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            peaks
                .iter()
                .all(|o| o.peak_dbfs.is_none_or(|p| p <= 0.0 + 1e-6)),
            "post-alignment electrical peaks exceeded ceiling: {peaks:?}"
        );
    }

    #[test]
    fn reanchor_recovers_level_when_positive_headroom_exists() {
        // Both channels have -4.0 dBFS electrical peaks under a 0.0 dBFS ceiling.
        // With L at 78 dB, R at 76 dB, initial 80 dB, and target 80 dB,
        // target_restore and measured_restore both allow +2.0 dB, so
        // re-anchoring safely restores +2.0 dB (L -> 0.0 dB, R -> +2.0 dB)
        // without clipping.
        let config = stereo_config(0.0);
        let mut result = stereo_result(78.0, 76.0, -4.0, -4.0, 80.0);
        let dir = tempfile::tempdir().unwrap();

        let outcome =
            apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path())
                .unwrap();
        assert_eq!(outcome.status, StageStatus::Applied);
        let r_gains = alignment_gains(&result.channels["R"]);
        assert_eq!(r_gains.len(), 1);
        assert!((r_gains[0] - 2.0).abs() < 1e-6, "got {r_gains:?}");

        let peaks = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            peaks
                .iter()
                .all(|o| o.peak_dbfs.is_none_or(|p| p <= 0.0 + 1e-6)),
            "post-alignment electrical peaks exceeded ceiling: {peaks:?}"
        );
    }

    #[test]
    fn generic_multi_driver_group_clamps_positive_trim_to_headroom() {
        // Generic groups leave deployed_source_curves empty and emit
        // `["driver", "L", 0, "woofer"]` output ports. At 0.0 dBFS ceiling with
        // 0.0 dB headroom, a +3.0 dB positive (-residual) must clamp to 0.0 dB.
        let config = stereo_config(0.0);
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        result.deployed_source_curves.clear();
        let chain = result.channels.get_mut("L").unwrap();
        chain.target_curve = Some(test_curve(80.0).into());
        chain.drivers = Some(vec![DriverDspChain {
            measured_acoustics: None,
            name: "woofer".to_string(),
            index: 0,
            plugins: Vec::new(),
            initial_curve: None,
            measured_band_hz: None,
        }]);
        result.channel_results.get_mut("L").unwrap().final_curve = test_curve(77.0);
        let dir = tempfile::tempdir().unwrap();

        let _outcome =
            apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path())
                .unwrap();
        assert!(
            alignment_gains(&result.channels["L"]).is_empty(),
            "zero-headroom generic group must not receive positive alignment gain"
        );
        let peaks = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            peaks
                .iter()
                .all(|o| o.peak_dbfs.is_none_or(|p| p <= 0.0 + 1e-6)),
            "post-alignment peaks exceeded ceiling: {peaks:?}"
        );

        // With 4.0 dB headroom on the driver chain, the +3.0 dB trim is allowed.
        result
            .channels
            .get_mut("L")
            .unwrap()
            .drivers
            .as_mut()
            .unwrap()[0]
            .plugins
            .push(roomeq_engine::output::create_gain_plugin(-4.0));
        let outcome =
            apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path())
                .unwrap();
        assert_eq!(outcome.status, StageStatus::Applied);
        let gains = alignment_gains(&result.channels["L"]);
        assert_eq!(gains.len(), 1);
        assert!((gains[0] - 3.0).abs() < 1e-6, "got {gains:?}");
        let peaks = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            peaks
                .iter()
                .all(|o| o.peak_dbfs.is_none_or(|p| p <= 0.0 + 1e-6)),
            "post-alignment peaks exceeded ceiling: {peaks:?}"
        );
    }

    #[test]
    fn headroom_helper_handles_inputs_protected_none_and_errors() {
        let mk_peak = |output: &str, inputs: &[&str], peak_dbfs: Option<f64>| {
            SampledElectricalOutputPeak {
                output: output.to_string(),
                inputs: inputs.iter().map(|s| (*s).to_string()).collect(),
                input_peak_limits: BTreeMap::new(),
                sample_rate_hz: 48_000.0,
                evaluated_band_hz: [20.0, 20_000.0],
                grid_points: 16,
                peak_frequency_hz: 1_000.0,
                peak_amplitude: peak_dbfs.map_or(0.0, |p| 10.0_f64.powf(p / 20.0)),
                peak_dbfs,
                required_attenuation_db: 0.0,
            }
        };

        let protected = BTreeSet::from(["Sub1".to_string()]);
        let ok = Ok(vec![
            mk_peak("[\"driver\",\"L\",0,\"woofer\"]", &["L"], Some(-2.5)),
            mk_peak("[\"driver\",\"L\",1,\"tweeter\"]", &["L"], None),
            mk_peak("Sub1", &["L", "R"], Some(5.0)),
            mk_peak("[\"channel\",\"Silent\"]", &["Silent"], None),
            mk_peak("[\"channel\",\"NanCh\"]", &["NanCh"], Some(f64::NAN)),
        ]);

        assert!(
            (headroom_for_channel_db_from_peaks(&ok, &protected, 0.0, "L") - 2.5).abs() < 1e-12
        );
        // R only feeds protected Sub1 -> 0.0 dB safe default.
        assert_eq!(
            headroom_for_channel_db_from_peaks(&ok, &protected, 0.0, "R"),
            0.0
        );
        // All-None outputs -> 0.0 dB safe default.
        assert_eq!(
            headroom_for_channel_db_from_peaks(&ok, &protected, 0.0, "Silent"),
            0.0
        );
        // Non-finite peak -> 0.0 dB safe default.
        assert_eq!(
            headroom_for_channel_db_from_peaks(&ok, &protected, 0.0, "NanCh"),
            0.0
        );
        // Err assessment -> 0.0 dB safe default.
        let err: Result<Vec<SampledElectricalOutputPeak>> = Err(AutoeqError::InvalidMeasurement {
            message: "missing IR".into(),
        });
        assert_eq!(
            headroom_for_channel_db_from_peaks(&err, &protected, 0.0, "L"),
            0.0
        );
    }
}
