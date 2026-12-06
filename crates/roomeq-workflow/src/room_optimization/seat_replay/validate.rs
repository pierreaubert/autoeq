
use super::super::RoomOptimizationResult;
use super::band::band_concealment_findings;
use super::band::band_improvements;
use super::capture::capture_measurement_contributors;
use super::helpers::aggregate_replay_temporal;
use super::helpers::concealment_stage;
use super::helpers::correction_differs;
use super::helpers::excursion_supported_min_frequency;
use super::helpers::final_seat_overlap;
use super::helpers::independent_input_channels;
use super::helpers::invalid;
use super::helpers::passband_observation_config;
use super::helpers::routed_crossover_hz;
use super::helpers::transplant_trial_safety;
use super::physical::physical_captures;
use super::physical::physical_main_quality;
use super::replay::replay;
use super::replay::replay_scorecard_temporal;
use super::types::FinalSeatReplayContext;
use super::types::PhysicalMainReplayContext;
use super::types::ReplayContext;
use super::types::UsefulOutputReplayCapture;
pub use crate::evidence_intake::{Capture, training_seat_label};
use roomeq_model::{
    AutoeqError, CoherentTimingEvidence, Curve, FinalSeatEvaluation, Result, RoomConfig,
    SpeakerConfig,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub(in super::super) fn validate_final_correlated_bass(
    result: &mut RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    super::correlated_bass::validate(result, captures, held_out, config, fs, dir)
}

#[cfg(test)]
pub(in super::super) fn validate_final_seats(
    result: &mut RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    validate_final_seats_impl(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        FinalSeatReplayContext {
            baseline: None,
            trace: None,
            baseline_cache: None,
        },
    )
}

/// Final selection also checks single-seat systems: a single capture is not an
/// exemption from delivered gain or useful-output limits.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_candidate_final_seats(
    result: &mut RoomOptimizationResult,
    baseline: &RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    validate_final_seats_impl(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        FinalSeatReplayContext {
            baseline: Some(baseline),
            trace: None,
            baseline_cache: None,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_candidate_final_seats_cached(
    result: &mut RoomOptimizationResult,
    baseline: &RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    baseline_cache: &super::types::BaselineReplayCache,
) -> Result<()> {
    validate_final_seats_impl(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        FinalSeatReplayContext {
            baseline: Some(baseline),
            trace: None,
            baseline_cache: Some(baseline_cache),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn validate_candidate_final_seats_with_diagnostic_trace(
    result: &mut RoomOptimizationResult,
    baseline: &RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    replay_trace: &mut Vec<UsefulOutputReplayCapture>,
) -> Result<()> {
    validate_final_seats_impl(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        FinalSeatReplayContext {
            baseline: Some(baseline),
            trace: Some(replay_trace),
            baseline_cache: None,
        },
    )
}

pub(super) fn validate_final_seats_impl(
    result: &mut RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    replay_context: FinalSeatReplayContext<'_>,
) -> Result<()> {
    for (channel, chain) in &result.channels {
        if let Some(target) = &chain.physical_correction_target
            && let Err(reason) = target.validate()
        {
            let message = format!("insufficient physical target evidence for {channel}: {reason}");
            super::super::validation_scorecard::defer_native_routed_acceptance(result);
            return Err(roomeq_model::AutoeqError::InvalidMeasurement { message });
        }
    }
    let routed = super::super::validation_scorecard::needs_native_routed_acceptance(result)
        && result
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                report
                    .observations
                    .iter()
                    .any(|observation| observation == "native_routed_acceptance_pending")
            });
    if routed {
        super::super::validation_scorecard::defer_native_routed_acceptance(result);
        if captures.is_empty() {
            return Err(invalid(
                "native routed acceptance requires training captures",
            ));
        }
        super::super::room_optimization_result::refresh_configured_native_acceptance(
            result, config, fs, dir,
        )?;
    }
    if let Some(report) = result.metadata.correction_acceptance.as_mut() {
        report
            .observations
            .retain(|observation| observation != "native_routed_acceptance_rejected");
    }
    let outcome =
        validate_final_seats_body(result, captures, held_out, config, fs, dir, replay_context);
    if routed && outcome.is_err() {
        let completed_rejection = matches!(&outcome, Err(AutoeqError::OptimizationFailed { .. }))
            && result
                .metadata
                .correction_acceptance
                .as_ref()
                .is_some_and(|report| {
                    report.decision == roomeq_model::CorrectionDecision::Rejected
                        && report
                            .acoustic_quality
                            .as_ref()
                            .is_some_and(|score| !score.final_seats.is_empty())
                });
        if completed_rejection {
            // A completed native refusal is evidence, not a missing replay.
            // Preserve its scorecard so trial diagnostics retain actual gates.
            if let Some(report) = result.metadata.correction_acceptance.as_mut() {
                report.accepted = false;
                report
                    .observations
                    .retain(|observation| observation != "native_routed_acceptance_pending");
                report
                    .observations
                    .push("native_routed_acceptance_rejected".into());
                report.observations.sort();
                report.observations.dedup();
                report.refresh_outcome();
            }
        } else {
            super::super::validation_scorecard::defer_native_routed_acceptance(result);
        }
    }
    outcome
}

pub(super) fn validate_final_seats_body(
    result: &mut RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    replay_context: FinalSeatReplayContext<'_>,
) -> Result<()> {
    let FinalSeatReplayContext {
        baseline,
        trace: mut replay_trace,
        baseline_cache,
    } = replay_context;
    crate::export::validate_final_routed_stage_ownership(result)?;
    if !super::super::validation_scorecard::needs_native_routed_acceptance(result)
        && baseline.is_none()
        && !captures.iter().any(|c| c.curves.len() > 1)
        && held_out.is_empty()
    {
        return Ok(());
    }
    if captures.iter().any(|capture| {
        let key = config
            .system
            .as_ref()
            .and_then(|system| system.speakers.get(&capture.channel))
            .unwrap_or(&capture.channel);
        capture.curves.len() > 1
            && matches!(config.speakers.get(key), Some(SpeakerConfig::Group(_)))
    }) {
        return Err(invalid(
            "final-seat replay of legacy driver groups requires explicit topology IDs",
        ));
    }
    let training = physical_captures(captures, result)?;
    let held: BTreeMap<_, _> = held_out
        .iter()
        .map(|(name, curves)| (name.clone(), curves.clone()))
        .collect();
    let mut evidence = Vec::new();
    // A power-averaged display curve intentionally has no phase. Establish
    // phase availability from every original capture and its delivered replay,
    // rather than rejecting measured multi-seat FIRs on that display omission.
    let mut phase_evidence_available = true;
    let mut training_scores = Vec::new();
    let mut held_scores = Vec::new();
    let mut inputs: Vec<_> = if let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.routing_graph.as_ref())
    {
        graph.input_channels.clone()
    } else {
        // A non-routed group can own several declared physical outputs under
        // its first output's logical channel. Replay the complete owning chain,
        // while retaining each physical capture and its original seat identity.
        independent_input_channels(captures, result)?
    };
    inputs.sort();
    inputs.dedup();
    // Some routing layouts retain a silent logical slot (e.g. an unused LFE
    // input). It has no acoustic branches in either graph. Do not confuse it
    // with a lost branch in a previously active input.
    if let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
    {
        let baseline_graph = baseline
            .and_then(|before| before.metadata.bass_management.as_ref())
            .and_then(|bass| bass.routing_graph.as_ref());
        let silent: Vec<_> = inputs
            .iter()
            .filter(|input| {
                !graph
                    .routes
                    .iter()
                    .any(|route| &route.source_channel == *input)
                    && baseline_graph.is_none_or(|before| {
                        !before
                            .routes
                            .iter()
                            .any(|route| &route.source_channel == *input)
                    })
            })
            .cloned()
            .collect();
        inputs.retain(|input| !silent.contains(input));
        for input in silent {
            result
                .metadata
                .stage_outcomes
                .push(roomeq_model::StageOutcome {
                    stage: "final_acoustic_silent_input".into(),
                    status: roomeq_model::StageStatus::Skipped,
                    advisories: vec![format!(
                        "logical_input={input}; no_routes_in_baseline_or_delivered_graph"
                    )],
                    checks: Vec::new(),
                });
        }
    }
    let lfe_target_reference =
        super::configured_reference::LfeTargetReference::new(baseline.unwrap_or(result), config)?;
    let lfe_resources = lfe_target_reference
        .as_ref()
        .map(|_| crate::prepare_eq_resources(&config.optimizer, config.target_curve.as_ref()))
        .transpose()
        .map_err(|error| invalid(error.to_string()))?;
    for (partition, physical) in [("training", &training), ("held_out", &held)] {
        if physical.is_empty() {
            continue;
        }
        phase_evidence_available &= physical.values().flatten().all(|curve| {
            curve.phase.as_ref().is_some_and(|phase| {
                phase.len() == curve.freq.len() && phase.iter().all(|value| value.is_finite())
            })
        });
        for curves in physical.values() {
            for curve in curves {
                curve.validate("final-seat replay")?;
            }
        }
        if partition == "held_out" {
            for output in physical.keys() {
                if !training.contains_key(output) {
                    return Err(invalid(format!(
                        "unknown held-out physical output '{output}'"
                    )));
                }
            }
        }
        for input in &inputs {
            // Independent channels may have distinct held-out sets. Routed
            // inputs require all contributing physical outputs for each seat.
            let routed = result
                .metadata
                .bass_management
                .as_ref()
                .and_then(|b| b.routing_graph.as_ref())
                .is_some();
            if partition == "held_out"
                && !routed
                && !physical.contains_key(input)
                && result
                    .channels
                    .get(input)
                    .and_then(|chain| chain.drivers.as_ref())
                    .is_none_or(|drivers| {
                        drivers
                            .iter()
                            .all(|driver| !physical.contains_key(&driver.name))
                    })
            {
                continue;
            }
            let seats = if routed {
                physical.values().map(Vec::len).max().unwrap_or(0)
            } else if let Some(drivers) =
                result.channels.get(input).and_then(|c| c.drivers.as_ref())
            {
                drivers
                    .iter()
                    .filter_map(|d| physical.get(&d.name))
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0)
            } else {
                physical.get(input).map_or(0, Vec::len)
            };
            if seats == 0 {
                return Err(invalid(format!("no final-seat evidence for '{input}'")));
            }
            for seat in 0..seats {
                // Filter placement and playback validation have different
                // domains. Bass-only optimization must still catch an upper-
                // passband gain or filter regression on the delivered graph.
                let correction_band = config
                    .optimizer
                    .correction_band
                    .map(|policy| [policy.min_hz, policy.max_hz])
                    .unwrap_or([config.optimizer.min_freq, config.optimizer.max_freq]);
                let observation =
                    passband_observation_config(config, result, physical, input, seat)?;
                let config = &observation;
                let context = ReplayContext {
                    config,
                    partition,
                    fs,
                    dir,
                };
                let baseline_source = baseline.unwrap_or(result);
                // Self-baseline replays already share deployment; cross-graph
                // trials need the trial's safety matched onto the baseline.
                let matched_baseline;
                let baseline_for_pre = if std::ptr::eq(baseline_source, result) {
                    baseline_source
                } else {
                    matched_baseline = transplant_trial_safety(baseline_source, result);
                    &matched_baseline
                };
                let (pre, outputs) = if let Some(cache) = baseline_cache {
                    let safety_hash = baseline_safety_fingerprint(baseline_for_pre, config);
                    let cache_key = (
                        partition.to_owned(),
                        input.clone(),
                        seat,
                        safety_hash,
                    );
                    if let Some(hit) = cache
                        .0
                        .read()
                        .ok()
                        .and_then(|map| map.get(&cache_key).cloned())
                    {
                        hit
                    } else {
                        let computed =
                            replay(baseline_for_pre, physical, input, seat, true, &context)?;
                        if let Ok(mut map) = cache.0.write() {
                            map.insert(cache_key, computed.clone());
                        }
                        computed
                    }
                } else {
                    replay(baseline_for_pre, physical, input, seat, true, &context)?
                };
                let (post, delivered_outputs) =
                    replay(result, physical, input, seat, false, &context)?;
                let uncertainty_db = pre.uncertainty_db() + post.uncertainty_db();
                let pre_support = pre.support;
                let post_support = post.support;
                let pre = pre.curve;
                let mut post = post.curve;
                phase_evidence_available &= [&pre, &post].iter().all(|curve| {
                    curve.phase.as_ref().is_some_and(|phase| {
                        phase.len() == curve.freq.len()
                            && phase.iter().all(|value| value.is_finite())
                    })
                });
                let mut target = result
                    .channels
                    .get(input)
                    .and_then(|c| c.target_curve.clone())
                    .map(Curve::from);
                let mut calibrated_lfe_target = false;
                if let (Some(reference), Some(resources)) = (&lfe_target_reference, &lfe_resources)
                    && let Some(lfe_target) =
                        reference.target(physical, input, seat, &context, resources)?
                {
                    target = Some(lfe_target);
                    calibrated_lfe_target = true;
                }
                // A physical carrier authenticates the coherent target's
                // calibrated level; relative targets use the frozen pre offset.
                let normalize_level = !calibrated_lfe_target
                    && (target.is_none()
                        || result
                            .channels
                            .get(input)
                            .is_none_or(|chain| chain.physical_correction_target.is_none()));
                let schroeder_hz =
                    roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer);
                let lo = config
                    .optimizer
                    .min_freq
                    .max(pre.freq[0])
                    .max(post.freq[0])
                    .max(excursion_supported_min_frequency(config).unwrap_or(0.0));
                let hi = config
                    .optimizer
                    .max_freq
                    .min(*pre.freq.last().unwrap())
                    .min(*post.freq.last().unwrap());
                // With a relative target level, a common level shift is
                // not seat regression: match the candidate's broadband
                // level to the baseline over the scored band before
                // evaluating, but only when a correction is actually
                // being judged (fallback verification against a frozen
                // pre-alignment baseline must keep the alignment shift
                // visible). Absolute (physical) targets keep the
                // unshifted candidate; broadband loss remains gated by
                // useful-output evidence from the unshifted report.
                let mut post_unshifted: Option<Curve> = None;
                if normalize_level && correction_differs(result, baseline_source, input) {
                    let aligned_post = autoeq_core::interpolate_log_space(&pre.freq, &post);
                    let (mut sum, mut count) = (0.0_f64, 0usize);
                    for ((freq, pre_level), post_level) in pre
                        .freq
                        .iter()
                        .zip(pre.spl.iter())
                        .zip(aligned_post.spl.iter())
                    {
                        if *freq >= lo && *freq <= hi {
                            sum += pre_level - post_level;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let shift = sum / count as f64;
                        if shift.is_finite() && shift.abs() > 1e-9 {
                            post_unshifted = Some(post.clone());
                            post.spl.mapv_inplace(|level| level + shift);
                        }
                    }
                }
                let mut score =
                    roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
                        std::slice::from_ref(&pre),
                        std::slice::from_ref(&post),
                        &[],
                        &[],
                        target.as_ref(),
                        roomeq_engine::quality::QualityEvaluationConfig {
                            min_freq_hz: lo,
                            max_freq_hz: hi,
                            schroeder_hz,
                            normalize_level,
                        },
                        replay_scorecard_temporal(
                            result,
                            input,
                            &pre,
                            &post,
                            fs,
                            config.optimizer.processing_mode.clone(),
                        ),
                        config
                            .optimizer
                            .permitted_output_gain_db
                            .get(input)
                            .copied()
                            .unwrap_or(0.0),
                    )
                    .map_err(invalid)?;
                if let Some(unshifted) = &post_unshifted {
                    // The level match above is a shape-scoring device only:
                    // useful-output evidence must describe the delivered
                    // (unshifted) playback, or a correction could hide an
                    // arbitrary broadband loss behind the match. Recompute
                    // just that evidence from the unshifted candidate.
                    let unshifted_score =
                        roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
                            std::slice::from_ref(&pre),
                            std::slice::from_ref(unshifted),
                            &[],
                            &[],
                            target.as_ref(),
                            roomeq_engine::quality::QualityEvaluationConfig {
                                min_freq_hz: lo,
                                max_freq_hz: hi,
                                schroeder_hz,
                                normalize_level,
                            },
                            replay_scorecard_temporal(
                                result,
                                input,
                                &pre,
                                unshifted,
                                fs,
                                config.optimizer.processing_mode.clone(),
                            ),
                            config
                                .optimizer
                                .permitted_output_gain_db
                                .get(input)
                                .copied()
                                .unwrap_or(0.0),
                        )
                        .map_err(invalid)?;
                    score.useful_output = unshifted_score.useful_output;
                }
                // Captured scorer output is reproducible from its numeric
                // inputs alone. Attach the workflow owner only to the report.
                let scorecard_for_replay = score.clone();
                for reference in &mut score.training.frozen_grid_residual {
                    reference.logical_input = Some(input.clone());
                }
                score.correction_band_hz = Some(correction_band);
                if let Some(main_score) = physical_main_quality(
                    result,
                    baseline.unwrap_or(result),
                    physical,
                    input,
                    seat,
                    &context,
                    PhysicalMainReplayContext {
                        target: target.as_ref(),
                        trace: replay_trace.as_deref_mut(),
                    },
                )? {
                    // Only replace the SPL-loss evidence. Combined-source
                    // shape, uncertainty, and crossover quality stay intact.
                    score.useful_output = main_score.useful_output;
                }
                // Retain the logical quality scorer as well as the isolated
                // Main useful-output scorer. They grade different transfers;
                // one must not stand in for the other's numeric evidence.
                if let Some(replay_trace) = replay_trace.as_deref_mut() {
                    replay_trace.push(UsefulOutputReplayCapture {
                        logical_input: input.clone(),
                        partition: partition.into(),
                        seat_index: seat,
                        sample_rate_hz: fs,
                        baseline_kind: "pre_finalization_optimized_graph_without_eq_correction"
                            .into(),
                        replayed_serialized_dsp_graph_projection_sha256: None,
                        replayed_playback_graph_sha256: None,
                        baseline_measurement_contributors: capture_measurement_contributors(
                            physical, &outputs, seat,
                        )?,
                        delivered_measurement_contributors: capture_measurement_contributors(
                            physical,
                            &delivered_outputs,
                            seat,
                        )?,
                        baseline_curve: pre.clone(),
                        delivered_curve: post.clone(),
                        target_curve: target.clone(),
                        min_freq_hz: lo,
                        max_freq_hz: hi,
                        schroeder_hz,
                        normalize_level,
                        permitted_gain_db: config
                            .optimizer
                            .permitted_output_gain_db
                            .get(input)
                            .copied()
                            .unwrap_or(0.0),
                        scorecard: scorecard_for_replay,
                    });
                }
                // Each evaluator invocation contains one seat, so its local index
                // is zero. Restore physical capture identity before aggregation.
                for output in &mut score.useful_output {
                    output.logical_input = Some(input.clone());
                    output.partition = partition.into();
                    output.seat_index = seat;
                }
                evidence.push(FinalSeatEvaluation {
                    partition: partition.into(),
                    logical_input: input.clone(),
                    seat_index: seat,
                    seat_label: if partition == "training" {
                        training_seat_label(captures, input, seat)
                    } else {
                        None
                    },
                    physical_outputs: outputs,
                    pre_summation_support: pre_support,
                    post_summation_support: post_support,
                    unassessed_bands_hz: {
                        let mut bands = Vec::new();
                        if lo > config.optimizer.min_freq * (1.0 + 1e-9) {
                            bands.push([config.optimizer.min_freq, lo]);
                        }
                        if hi < config.optimizer.max_freq * (1.0 - 1e-9) {
                            bands.push([hi, config.optimizer.max_freq]);
                        }
                        bands
                    },
                    evaluated_band_hz: score.evaluated_band_hz,
                    pre_weighted_rms_db: score.training.pre_weighted_rms_median_db,
                    post_weighted_rms_db: score.training.post_weighted_rms_median_db,
                    improvement_db: score.training.worst_position_improvement_db,
                    improvement_lower_bound_db: score.training.worst_position_improvement_db
                        - uncertainty_db,
                    band_improvement_db: Some(band_improvements(
                        &pre,
                        &post,
                        target.as_ref(),
                        lo,
                        hi,
                        schroeder_hz,
                        routed_crossover_hz(result, input),
                        config
                            .optimizer
                            .permitted_output_gain_db
                            .get(input)
                            .copied()
                            .unwrap_or(0.0),
                    )),
                });
                if partition == "training" {
                    training_scores.push(score);
                } else {
                    held_scores.push(score);
                }
            }
        }
    }
    let temporal = aggregate_replay_temporal(&training_scores, &held_scores);
    let mut score = super::super::room_optimization_result::aggregate_runtime_quality(
        &training_scores,
        temporal,
        config.optimizer.min_freq,
        config.optimizer.max_freq,
    )
    .ok_or_else(|| invalid("final-seat training evidence unavailable"))?;
    score.held_out = super::super::room_optimization_result::aggregate_runtime_quality(
        &held_scores,
        Default::default(),
        config.optimizer.min_freq,
        config.optimizer.max_freq,
    )
    .map(|s| s.training);
    score.useful_output.extend(
        held_scores
            .iter()
            .flat_map(|s| s.useful_output.iter().cloned()),
    );
    score.final_seats = evidence;
    score.evaluated_band_hz = [
        score
            .final_seats
            .iter()
            .map(|s| s.evaluated_band_hz[0])
            .fold(f64::INFINITY, f64::min),
        score
            .final_seats
            .iter()
            .map(|s| s.evaluated_band_hz[1])
            .fold(0.0_f64, f64::max),
    ];
    score.measurement_overlap_hz = final_seat_overlap(&score.final_seats)?;
    let report = result
        .metadata
        .correction_acceptance
        .as_mut()
        .ok_or_else(|| invalid("final-seat acceptance report unavailable"))?;
    if let Some(previous) = &report.acoustic_quality {
        score.temporal = previous.temporal.clone();
    }
    score.temporal.phase_evidence_available =
        phase_evidence_available && !score.final_seats.is_empty();
    // Presence is not verification: upgrade the scorecard verdict from the
    // evaluated inputs' declared provenance. Advisory-only: acceptance still
    // keys on phase presence; coherent claims must consult this verdict.
    score.temporal.coherent_timing =
        match crate::evidence_intake::shared_timing_reference(config, &inputs) {
            Ok(reference_id) => CoherentTimingEvidence::Verified { reference_id },
            Err(reason) => CoherentTimingEvidence::Refused { reason },
        };
    // Electrical upper bound: the gain backstop's checked quantity.
    // Enforcement compares this bound (see acceptance); the acoustic
    // ratio stays reported alongside for the near-null explanation.
    score.max_electrical_boost_db = crate::delay_compile::electrical_boost_bound_db(
        &result.channels,
        result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref())
            .map(|graph| graph.routes.as_slice()),
        crate::delay_compile::applied_lfe_playback_gain_db(
            result.metadata.bass_management.as_ref(),
        ),
    );
    if score.temporal.phase_evidence_available {
        let only_phase_missing = report.violations.as_slice() == ["phase_evidence_missing"];
        report
            .violations
            .retain(|violation| violation != "phase_evidence_missing");
        if only_phase_missing {
            report.accepted = true;
            report.decision = roomeq_model::CorrectionDecision::Accepted;
        }
        report.refresh_outcome();
    } else if report.runtime_policy.as_ref().is_some_and(|policy| {
        matches!(
            policy.output_class,
            roomeq_model::RuntimeOutputClass::Fir | roomeq_model::RuntimeOutputClass::Hybrid
        )
    }) {
        if !report
            .violations
            .iter()
            .any(|violation| violation == "phase_evidence_missing")
        {
            report
                .violations
                .push(String::from("phase_evidence_missing"));
        }
        report.accepted = false;
        if report.decision == roomeq_model::CorrectionDecision::Accepted {
            report.decision = roomeq_model::CorrectionDecision::IdentityFallback;
        }
        report.refresh_outcome();
    }
    let budget = report
        .runtime_policy
        .as_ref()
        .ok_or_else(|| invalid("final-seat runtime budget unavailable"))?
        .max_worst_position_regression_db;
    let failed: Vec<_> = score
        .final_seats
        .iter()
        .filter(|s| {
            !s.improvement_lower_bound_db.is_finite() || s.improvement_lower_bound_db < -budget
        })
        .map(|s| {
            format!(
                "{} '{}' seat {} regressed {:.3} dB beyond {:.3} dB budget",
                s.partition, s.logical_input, s.seat_index, -s.improvement_lower_bound_db, budget
            )
        })
        .collect();
    let output_budget = config.optimizer.finalization.max_useful_output_loss_db;
    let output_failed: Vec<_> = score.useful_output.iter().filter_map(|output| {
        // f64::max masks a NaN if its other operand is finite.
        let finite = output.unexplained_loss_rms_db.is_finite()
            && output.bass_unexplained_loss_rms_db.is_none_or(f64::is_finite)
            && output.extension_loss_db.is_none_or(f64::is_finite)
            && output.peak_demand_change_db.is_none_or(f64::is_finite);
        let loss = output.unexplained_loss_rms_db
            .max(output.bass_unexplained_loss_rms_db.unwrap_or(0.0));
        // Subwoofer peak cuts are not constrained by the main-speaker SPL
        // allowance. Keep their evidence and finite checks; electrical safety
        // and response-shape/crossover acceptance remain independent gates.
        let subwoofer = output.logical_input.as_deref().is_some_and(|input| {
            let key = config.system.as_ref()
                .and_then(|system| system.speakers.get(input))
                .map(String::as_str).unwrap_or(input);
            super::super::helpers::is_subwoofer_channel(config, input)
                || matches!(config.speakers.get(key),
                    Some(SpeakerConfig::MultiSub(_) | SpeakerConfig::Dba(_) | SpeakerConfig::Cardioid(_)))
        });
        (!finite || !loss.is_finite() || (!subwoofer && loss > output_budget)).then(|| {
            format!(
                "{} '{}' seat {} lost {:.3} dB useful output beyond {:.3} dB budget (permitted gain {:.3} dB)",
                output.partition, output.logical_input.as_deref().unwrap_or("unknown"),
                output.seat_index, loss, output_budget, output.permitted_gain_db
            )
        })
    }).collect();
    report.acoustic_quality = Some(score);
    if !output_failed.is_empty() {
        report
            .violations
            .push("unexplained_useful_output_loss".into());
    }
    if !failed.is_empty() {
        report.violations.push("worst_position_regressed".into());
    }
    // WP3 final boundary: the replayed score replaces the evidence the
    // safety gate enforced, so reevaluate the runtime policy against what
    // is now attached. Without this, the report can show a limit, an
    // exceeding replayed value, and an accepted outcome that was computed
    // from different evidence. New violations fail closed like the seat
    // and output regressions above.
    let mut boundary_failures = Vec::new();
    if report.policy == roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety
        && let Some(attached) = report.acoustic_quality.clone()
        && let Some(policy) = report.runtime_policy.clone()
    {
        if let Some(realization) = report.realization_quality.clone() {
            let before = report.violations.clone();
            roomeq_model::quality::enforce_runtime_acceptance_evidence(
                report,
                attached.clone(),
                realization,
                policy.clone(),
            )
            .map_err(|reason| invalid(format!("replayed evidence refused: {reason}")))?;
            let fresh: Vec<String> = report
                .violations
                .iter()
                .filter(|violation| !before.contains(violation))
                .cloned()
                .collect();
            for violation in &fresh {
                // The boost backstop carries two quantities; name the
                // values so a rejection names its evidence, not just the
                // limit. The applier re-pushes the same violation string,
                // deduplicated below.
                if violation == "max_boost_limit_exceeded"
                    && let Some(detail) = roomeq_model::quality::apply_boost_limit_agreement(
                        report,
                        attached.max_boost_db,
                        attached.max_electrical_boost_db,
                        &policy,
                    )
                {
                    boundary_failures.push(format!(
                        "replayed evidence violates max_boost_limit_exceeded ({detail})"
                    ));
                    continue;
                }
                boundary_failures.push(format!("replayed evidence violates {violation}"));
            }
            report.violations.sort();
            report.violations.dedup();
        } else if let Some(message) = roomeq_model::quality::apply_boost_limit_agreement(
            report,
            attached.max_boost_db,
            attached.max_electrical_boost_db,
            &policy,
        ) {
            boundary_failures.push(message);
        }
    }
    let failures: Vec<_> = failed
        .into_iter()
        .chain(output_failed)
        .chain(boundary_failures)
        .collect();
    if !failures.is_empty() {
        report.accepted = false;
        report.decision = roomeq_model::CorrectionDecision::Rejected;
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
        return Err(AutoeqError::OptimizationFailed {
            message: failures.join("; "),
        });
    }
    let concealment = band_concealment_findings(
        &report
            .acoustic_quality
            .as_ref()
            .map(|score| score.final_seats.clone())
            .unwrap_or_default(),
        config.optimizer.finalization.min_improvement_lower_bound_db,
        budget,
    );
    result
        .metadata
        .stage_outcomes
        .push(concealment_stage(concealment));
    super::correlated_bass::validate(result, captures, held_out, config, fs, dir)?;
    Ok(())
}

/// Compact deterministic fingerprint of the structural + safety controls that
/// can affect a `baseline = true` replay of `baseline_for_pre`.
fn baseline_safety_fingerprint(result: &RoomOptimizationResult, config: &RoomConfig) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    config.optimizer.max_freq.to_bits().hash(&mut hasher);
    if let Some(bass) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.routing_graph.as_ref())
    {
        for (ch, trim) in &bass.input_trim_db {
            ch.hash(&mut hasher);
            trim.to_bits().hash(&mut hasher);
        }
        for route in &bass.routes {
            route.source_channel.hash(&mut hasher);
            route.destination.hash(&mut hasher);
            route.gain_db.to_bits().hash(&mut hasher);
            route.delay_ms.to_bits().hash(&mut hasher);
            route.polarity_inverted.hash(&mut hasher);
        }
    }
    let mut channels: Vec<&String> = result.channels.keys().collect();
    channels.sort();
    for ch in channels {
        ch.hash(&mut hasher);
        if let Some(chain) = result.channels.get(ch) {
            for plugin in &chain.plugins {
                if !super::helpers::correction(plugin) || super::helpers::is_level_alignment(plugin)
                {
                    plugin.plugin_type.hash(&mut hasher);
                    plugin.parameters.to_string().hash(&mut hasher);
                }
            }
            if let Some(drivers) = &chain.drivers {
                for driver in drivers {
                    driver.name.hash(&mut hasher);
                    for plugin in &driver.plugins {
                        if !super::helpers::correction(plugin)
                            || super::helpers::is_level_alignment(plugin)
                        {
                            plugin.plugin_type.hash(&mut hasher);
                            plugin.parameters.to_string().hash(&mut hasher);
                        }
                    }
                }
            }
        }
    }
    hasher.finish()
}
