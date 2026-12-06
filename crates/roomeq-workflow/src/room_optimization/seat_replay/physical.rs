
use super::super::RoomOptimizationResult;
use super::capture::capture_measurement_contributors;
use super::helpers::correction;
use super::helpers::excursion_supported_min_frequency;
use super::helpers::invalid;
use super::helpers::measured;
use super::helpers::stage;
use super::helpers::transplant_trial_safety;
use super::replay::replay_output;
use super::replay::replay_scorecard_temporal;
use super::types::PhysicalMainReplayContext;
use super::types::ReplayContext;
use super::types::UsefulOutputReplayCapture;
pub use crate::evidence_intake::Capture;
use roomeq_model::{Curve, Result};
use std::collections::BTreeMap;

pub(super) fn physical_captures(
    captures: &[Capture],
    result: &RoomOptimizationResult,
) -> Result<BTreeMap<String, Vec<Curve>>> {
    let mut physical = BTreeMap::new();
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.routing_graph.as_ref())
        .is_some();
    for (i, capture) in captures.iter().enumerate() {
        for other in &captures[..i] {
            if (routed || capture.channel == other.channel)
                && let (Some(a), Some(b)) = (&capture.seat_labels, &other.seat_labels)
                // Single-curve captures carry the measurement name, not seat
                // order; only multi-seat label sequences can disagree.
                && a.len() > 1
                && b.len() > 1
                && a != b
            {
                return Err(invalid(
                    "final-seat branch labels differ; captures must use identical seat order",
                ));
            }
        }
    }
    for capture in captures {
        let name = if let Some((id, index)) = &capture.driver {
            result
                .channels
                .get(&capture.channel)
                .and_then(|chain| chain.drivers.as_ref())
                .and_then(|drivers| {
                    drivers.iter().find(|driver| match id {
                        Some(id) => driver.name == *id,
                        None => driver.index == *index,
                    })
                })
                .map(|driver| driver.name.clone())
                .ok_or_else(|| {
                    invalid(format!(
                        "missing driver identity for '{}' index {index}",
                        capture.channel
                    ))
                })?
        } else {
            capture.channel.clone()
        };
        if physical
            .insert(name.clone(), capture.curves.clone())
            .is_some()
        {
            return Err(invalid(format!(
                "ambiguous physical output identity '{name}'"
            )));
        }
    }
    Ok(physical)
}

/// Resolve a pre-optimization capture snapshot using runtime output identities.
pub fn training_physical_captures(
    captures: &[Capture],
    result: &RoomOptimizationResult,
) -> Result<BTreeMap<String, Vec<Curve>>> {
    physical_captures(captures, result)
}

/// Separate physical-main SPL evidence from the combined source's bass quality.
pub(super) fn physical_main_quality(
    result: &RoomOptimizationResult,
    baseline: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
    context: &ReplayContext<'_>,
    replay_context: PhysicalMainReplayContext<'_>,
) -> Result<Option<roomeq_model::AcousticQualityScorecard>> {
    let PhysicalMainReplayContext {
        target,
        trace: replay_trace,
    } = replay_context;
    let main = baseline
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .and_then(|graph| {
            graph.routes.iter().find(|route| {
                route.source_channel == input
                    && (route.high_pass_hz.is_some() || route.destination == input)
            })
        });
    let Some(main) = main else {
        return Ok(None);
    };
    let raw = measured(physical, &main.destination, seat)?;
    let (passband, _) =
        roomeq_engine::analysis::response_metrics::detect_fullrange_passband_and_mean(raw);
    let (low, high) = passband.ok_or_else(|| invalid("physical main has no measured passband"))?;
    // Freeze the supported band from the measurement and structural baseline;
    // a candidate may not hide damage by changing its own cutoff or response.
    let low = low
        .max(main.high_pass_hz.unwrap_or(low))
        .max(excursion_supported_min_frequency(context.config).unwrap_or(0.0));
    if low >= high {
        return Err(invalid("physical main has no supported playback band"));
    }
    let mut observation = context.config.clone();
    observation.optimizer.min_freq = low;
    observation.optimizer.max_freq = high;
    let main_context = ReplayContext {
        config: &observation,
        ..*context
    };
    let matched_baseline;
    let baseline_for_pre = if std::ptr::eq(baseline, result) {
        baseline
    } else {
        matched_baseline = transplant_trial_safety(baseline, result);
        &matched_baseline
    };
    let (pre, baseline_outputs) = replay_output(
        baseline_for_pre,
        physical,
        input,
        seat,
        true,
        &main_context,
        Some(&main.destination),
    )?;
    let (post, delivered_outputs) = replay_output(
        result,
        physical,
        input,
        seat,
        false,
        &main_context,
        Some(&main.destination),
    )?;
    let owning_target = if let Some(carrier) = result
        .channels
        .get(input)
        .and_then(|chain| chain.physical_correction_target.as_ref())
    {
        carrier.validate().map_err(invalid)?;
        let graph = baseline
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref())
            .ok_or_else(|| invalid("owning Main target requires fixed baseline routes"))?;
        let main_routes: Vec<_> = graph
            .routes
            .iter()
            .filter(|route| {
                route.source_channel == input
                    && (route.high_pass_hz.is_some() || route.destination == input)
            })
            .collect();
        if main_routes.len() != 1
            || graph
                .routes
                .iter()
                .filter(|route| {
                    route.source_channel == input && route.destination == main.destination
                })
                .count()
                != 1
        {
            return Err(invalid(
                "owning Main target requires one unambiguous isolated route",
            ));
        }
        let supporting =
            super::super::room_optimization_result::supporting_source_output_names(baseline);
        for (owner, stage_name) in [
            (input, "pre_route"),
            (main.destination.as_str(), "post_route"),
        ] {
            let chain = baseline
                .channels
                .get(owner)
                .ok_or_else(|| invalid("missing owning Main target DSP owner"))?;
            let mut plugins = stage(chain, stage_name);
            if stage_name == "post_route"
                && let Some(driver) = chain.drivers.as_ref().and_then(|drivers| {
                    drivers
                        .iter()
                        .find(|driver| driver.name == main.destination)
                })
            {
                plugins.extend(driver.plugins.clone());
            }
            for plugin in &plugins {
                if correction(plugin) {
                    if supporting.contains(owner) {
                        return Err(invalid(
                            "owning Main target cannot retain supporting-output correction",
                        ));
                    }
                    continue;
                }
                if !matches!(plugin.plugin_type.as_str(), "gain" | "delay" | "crossover")
                    && !(plugin.plugin_type == "eq"
                        && plugin.parameters["label"] == "excursion_protection")
                {
                    return Err(invalid(
                        "owning Main target has unverified nonstructural baseline transfer",
                    ));
                }
            }
        }
        // Target is magnitude evidence, not an acoustic phase observation.
        // Keep its phase absence and exactly the existing native grid/support.
        let desired: Curve = carrier.curve.clone().into();
        if desired.freq[0] > raw.freq[0] || desired.freq.last().unwrap() < raw.freq.last().unwrap()
        {
            return Err(invalid(
                "owning Main target does not cover measured native support",
            ));
        }
        let mut raw_target = autoeq_core::interpolate_log_space(&raw.freq, &desired);
        raw_target
            .spl
            .mapv_inplace(|level| level - carrier.measurement_alignment_gain_db);
        let mut target_physical = physical.clone();
        target_physical
            .get_mut(&main.destination)
            .ok_or_else(|| invalid("missing owning Main target capture"))?[seat] = raw_target;
        let (forward_target, target_outputs) = replay_output(
            baseline,
            &target_physical,
            input,
            seat,
            true,
            &main_context,
            Some(&main.destination),
        )?;
        if target_outputs != vec![main.destination.clone()] {
            return Err(invalid(
                "owning Main target replay included another physical destination",
            ));
        }
        Some(forward_target.curve)
    } else {
        None
    };
    let normalize_level = owning_target.is_none();
    let target = owning_target.as_ref().or(target);
    let permitted_gain_db = observation
        .optimizer
        .permitted_output_gain_db
        .get(input)
        .copied()
        .unwrap_or(0.0);
    let schroeder_hz = roomeq_model::auto_tune::resolved_schroeder_hz(&observation.optimizer);
    let scorecard = roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
        std::slice::from_ref(&pre.curve),
        std::slice::from_ref(&post.curve),
        &[],
        &[],
        target,
        roomeq_engine::quality::QualityEvaluationConfig {
            min_freq_hz: low,
            max_freq_hz: high,
            schroeder_hz,
            normalize_level,
        },
        replay_scorecard_temporal(
            result,
            input,
            &pre.curve,
            &post.curve,
            context.fs,
            context.config.optimizer.processing_mode.clone(),
        ),
        permitted_gain_db,
    )
    .map_err(invalid)?;
    if let Some(replay_trace) = replay_trace {
        replay_trace.push(UsefulOutputReplayCapture {
            logical_input: input.to_string(),
            partition: context.partition.to_string(),
            seat_index: seat,
            sample_rate_hz: context.fs,
            baseline_kind: "pre_finalization_optimized_graph_without_eq_correction_isolated_main"
                .into(),
            replayed_serialized_dsp_graph_projection_sha256: None,
            replayed_playback_graph_sha256: None,
            baseline_measurement_contributors: capture_measurement_contributors(
                physical,
                &baseline_outputs,
                seat,
            )?,
            delivered_measurement_contributors: capture_measurement_contributors(
                physical,
                &delivered_outputs,
                seat,
            )?,
            baseline_curve: pre.curve.clone(),
            delivered_curve: post.curve.clone(),
            target_curve: target.cloned(),
            min_freq_hz: low,
            max_freq_hz: high,
            schroeder_hz,
            normalize_level,
            permitted_gain_db,
            scorecard: scorecard.clone(),
        });
    }
    Ok(Some(scorecard))
}
