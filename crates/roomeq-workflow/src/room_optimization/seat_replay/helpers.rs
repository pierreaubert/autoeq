
use super::super::RoomOptimizationResult;
pub use crate::evidence_intake::Capture;
use roomeq_model::{
    AutoeqError, ChannelDspChain, Curve, FinalSeatEvaluation, PluginConfigWrapper, Result,
    RoomConfig, SpeakerConfig,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

pub(super) fn invalid(message: impl Into<String>) -> AutoeqError {
    AutoeqError::InvalidMeasurement {
        message: message.into(),
    }
}

pub(super) fn correction(plugin: &PluginConfigWrapper) -> bool {
    super::super::room_optimization_result::is_baseline_correction(plugin)
}

pub(super) fn is_level_alignment(plugin: &PluginConfigWrapper) -> bool {
    matches!(
        plugin
            .parameters
            .get("label")
            .and_then(serde_json::Value::as_str),
        Some(
            "automatic_input_level_alignment"
                | "post_dsp_input_level_alignment"
                | "final_channel_level_alignment"
        )
    )
}

pub(super) fn input_chain_owners(result: &RoomOptimizationResult, input: &str) -> BTreeSet<String> {
    let mut owners = BTreeSet::new();
    if result.channels.contains_key(input) {
        owners.insert(input.to_owned());
    }
    if let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
    {
        for route in graph
            .routes
            .iter()
            .filter(|route| route.source_channel == input)
        {
            for owner in route
                .pre_chain_channel
                .iter()
                .chain(route.post_chain_channel.iter())
                .chain(std::iter::once(&route.destination))
            {
                if result.channels.contains_key(owner) {
                    owners.insert(owner.clone());
                }
            }
        }
    }
    owners
}

pub(super) fn correction_differs(
    candidate: &RoomOptimizationResult,
    baseline: &RoomOptimizationResult,
    input: &str,
) -> bool {
    let stages = |result: &RoomOptimizationResult| {
        let mut stages = Vec::new();
        for owner in input_chain_owners(result, input) {
            if let Some(chain) = result.channels.get(&owner) {
                let mut append = |driver: &str, plugins: &[PluginConfigWrapper]| {
                    stages.extend(
                        plugins
                            .iter()
                            .filter(|plugin| correction(plugin) && !is_level_alignment(plugin))
                            .map(|plugin| {
                                format!(
                                    "{owner}/{driver}:{}:{}",
                                    plugin.plugin_type, plugin.parameters
                                )
                            }),
                    );
                };
                append("", &chain.plugins);
                for driver in chain.drivers.iter().flatten() {
                    append(&driver.name, &driver.plugins);
                }
            }
        }
        stages.sort();
        stages
    };
    stages(candidate) != stages(baseline)
}

/// Aggregate measured temporal evidence without losing an unevaluated seat.
pub(super) fn aggregate_replay_temporal(
    training: &[roomeq_model::AcousticQualityScorecard],
    held_out: &[roomeq_model::AcousticQualityScorecard],
) -> roomeq_model::TemporalQualityEvidence {
    let scores: Vec<_> = training
        .iter()
        .chain(held_out)
        .map(|score| &score.temporal)
        .collect();
    let aggregate = |field: fn(&roomeq_model::TemporalQualityEvidence) -> Option<f64>,
                     minimum: bool| {
        scores
            .iter()
            .map(|score| field(score))
            .collect::<Option<Vec<_>>>()
            .and_then(|values| {
                values.into_iter().reduce(|left, right| {
                    if minimum {
                        left.min(right)
                    } else {
                        left.max(right)
                    }
                })
            })
    };
    roomeq_model::TemporalQualityEvidence {
        pre_ringing_audible_db: aggregate(|score| score.pre_ringing_audible_db, false),
        latency_ms: aggregate(|score| score.latency_ms, false),
        available_headroom_db: aggregate(|score| score.available_headroom_db, true),
        temporal_evidence_available: !scores.is_empty()
            && scores.iter().all(|score| score.temporal_evidence_available),
        phase_evidence_available: !scores.is_empty()
            && scores.iter().all(|score| score.phase_evidence_available),
        ..Default::default()
    }
}

pub(super) fn apply(
    result: &RoomOptimizationResult,
    owner: &str,
    mut plugins: Vec<PluginConfigWrapper>,
    curve: &Curve,
    baseline: bool,
    fs: f64,
    dir: &Path,
) -> Result<Curve> {
    if baseline
        && !super::super::room_optimization_result::supporting_source_output_names(result)
            .contains(owner)
    {
        // Scoring only: level-alignment gains are structural calibration,
        // not the correction being judged. Retaining them on the baseline
        // keeps pre/post in the same level plane so the marginal EQ effect
        // is scored. Actual rollback (restore_structural_baseline) still
        // removes them via `correction`.
        plugins.retain(|p| !correction(p) || is_level_alignment(p));
    }
    let mut chain = result
        .channels
        .get(owner)
        .cloned()
        .ok_or_else(|| invalid(format!("missing DSP owner '{owner}'")))?;
    // channel_results[owner].fir_coeffs owns the channel-level FIR, not an
    // arbitrary single convolution in a driver/stage replay sharing this owner.
    let channel_convolutions: Vec<_> = chain
        .plugins
        .iter()
        .filter(|plugin| plugin.plugin_type == "convolution")
        .collect();
    let retained_reference = if channel_convolutions.len() == 1 {
        channel_convolutions[0]
            .parameters
            .get("ir_file")
            .and_then(|value| value.as_str())
            .map(str::to_owned)
    } else {
        None
    };
    chain.plugins = plugins;
    chain.drivers = None;
    let mut embedded = HashMap::new();
    // A retained single FIR and its sidecar must describe the same transfer.
    // Do not guess ownership for multiple FIR plugins.
    let paths: Vec<_> = chain
        .plugins
        .iter()
        .filter(|p| p.plugin_type == "convolution")
        .filter_map(|p| p.parameters.get("ir_file").and_then(|v| v.as_str()))
        .collect();
    if paths.len() == 1
        && retained_reference.as_deref() == Some(paths[0])
        && let Some(taps) = result
            .channel_results
            .get(owner)
            .and_then(|c| c.fir_coeffs.as_ref())
    {
        let path = dir.join(paths[0]);
        let evaluated_taps = if let Some(in_mem) =
            crate::ctc::lookup_trial_fir(&path, crate::ctc::checked_sample_rate(fs)?)
        {
            in_mem?.as_ref().clone()
        } else if path.exists() {
            let mut channels = crate::ctc::read_wav_channels_f64(
                &path,
                crate::ctc::checked_sample_rate(fs)?,
                "final-seat convolution",
            )?;
            if channels.len() != 1
                || channels[0].len() != taps.len()
                || channels[0].iter().zip(taps).any(|(stored, retained)| {
                    !stored.is_finite()
                        || !retained.is_finite()
                        || (*stored as f32) != (*retained as f32)
                })
            {
                return Err(invalid(format!(
                    "final-seat convolution '{}' conflicts with retained FIR coefficients for '{owner}'",
                    path.display(),
                )));
            }
            // Replay this validated snapshot, avoiding a second filesystem read.
            // Preserve the actual WAV's float32 serialization quantization.
            channels.remove(0)
        } else {
            taps.clone()
        };
        embedded.insert(paths[0].to_string(), evaluated_taps);
    }
    let mut corrected = crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
        &chain, curve, fs, dir, &embedded,
    )?;
    // The generic response helper also supports electrical-only curves and
    // supplies their filter phase. Here the curve is acoustic evidence:
    // multiplying by a known filter cannot recover unknown acoustic phase.
    if curve.phase.is_none() {
        corrected.phase = None;
    }
    Ok(corrected)
}

#[cfg(test)]
pub(super) fn sum(curves: &[Curve]) -> Result<Curve> {
    let branches: Vec<_> = curves
        .iter()
        .enumerate()
        .map(|(i, curve)| super::bounded_sum::Branch {
            output: i.to_string(),
            measured: curve.clone(),
            upper: None,
        })
        .collect();
    Ok(super::bounded_sum::sum_branches(&branches, 0.0, f64::INFINITY)?.curve)
}

pub(super) fn stage(chain: &ChannelDspChain, name: &str) -> Vec<PluginConfigWrapper> {
    chain
        .plugins
        .iter()
        .filter(|p| p.parameters.get("room_eq_stage").and_then(|v| v.as_str()) == Some(name))
        .cloned()
        .collect()
}

pub(super) fn measured<'a>(
    physical: &'a BTreeMap<String, Vec<Curve>>,
    output: &str,
    seat: usize,
) -> Result<&'a Curve> {
    physical.get(output).and_then(|curves| curves.get(seat))
        .ok_or_else(|| invalid(format!("missing physical output '{output}' at seat {seat}; singleton captures are not broadcast to other seats")))
}

/// Upper edge of the fixed mono-bass assessment band in Hz.
///
/// Covers every redirected-bass and LFE low-pass in the validated range
/// (the LFE low-pass validates within 20..=250 Hz) with margin, without
/// claiming a per-system crossover derivation.
pub(super) const MONO_BASS_MAX_HZ: f64 = 300.0;

/// Standalone subwoofer groups are assessed over their common measured band,
/// not the full-range optimizer ceiling. Do not apply this to routed main/sub
/// sums: their acoustic tails still need evidence across the main's band.
pub(super) fn standalone_summation_max_hz(
    config: &RoomConfig,
    input: &str,
    branches: &[super::bounded_sum::Branch],
) -> f64 {
    let key = config
        .system
        .as_ref()
        .and_then(|system| system.speakers.get(input))
        .map(String::as_str)
        .unwrap_or(input);
    let subwoofer = matches!(
        config.speakers.get(key),
        Some(SpeakerConfig::MultiSub(_) | SpeakerConfig::Dba(_) | SpeakerConfig::Cardioid(_))
    ) || super::super::helpers::is_subwoofer_channel(config, input);
    if subwoofer {
        branches
            .iter()
            .fold(config.optimizer.max_freq, |high, branch| {
                high.min(branch.measured.freq.last().copied().unwrap_or(high))
            })
    } else {
        config.optimizer.max_freq
    }
}

/// Observe routed playback over measured support, independently of EQ bounds.
pub(super) fn passband_observation_config(
    config: &RoomConfig,
    result: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
) -> Result<RoomConfig> {
    let mut observation = config.clone();
    let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
    else {
        // Independent stereo speakers have the same distinction between EQ
        // bounds and playback observation as routed home-cinema speakers.
        // Driver groups retain their separate common-support calculation.
        if let Some(raw) = physical.get(input).and_then(|curves| curves.get(seat)) {
            let (passband, _) =
                roomeq_engine::analysis::response_metrics::detect_fullrange_passband_and_mean(raw);
            let (low, high) = passband.ok_or_else(|| {
                invalid(format!("no measured passband for '{input}' seat {seat}"))
            })?;
            observation.optimizer.min_freq = low;
            observation.optimizer.max_freq = high;
        }
        return Ok(observation);
    };
    let routes: Vec<_> = graph
        .routes
        .iter()
        .filter(|route| route.source_channel == input)
        .collect();
    let main = routes
        .iter()
        .find(|route| route.high_pass_hz.is_some() || route.destination == input);
    let mut lower = f64::INFINITY;
    let mut upper = 0.0_f64;
    for route in &routes {
        let raw = measured(physical, &route.destination, seat)?;
        let (passband, _) =
            roomeq_engine::analysis::response_metrics::detect_fullrange_passband_and_mean(raw);
        let (lo, hi) = passband.ok_or_else(|| {
            invalid(format!(
                "no measured passband for '{}' seat {seat}",
                route.destination
            ))
        })?;
        lower = lower.min(lo);
        if main.is_some_and(|main| main.destination == route.destination) {
            upper = hi;
        } else if main.is_none() {
            // A native LFE input is assessed in its actual low-pass band, not
            // through the treble merely because the optimizer allows it.
            upper = upper.max(hi.min(route.low_pass_hz.unwrap_or(hi)));
        }
    }
    if lower.is_finite() && upper > lower {
        observation.optimizer.min_freq = lower;
        observation.optimizer.max_freq = upper;
    } else {
        return Err(invalid(format!(
            "no supported playback band for '{input}' seat {seat}"
        )));
    }
    Ok(observation)
}

/// Trial safety transplantable onto the replay baseline.
///
/// Only per-output (post_route) ceiling compliance is deployment-inherent.
/// Pre-route (input-level, e.g. common-mode blanket) safety is the trial's
/// own blunt choice and stays judged.
pub(super) fn transplantable_trial_safety(
    plugin: &PluginConfigWrapper,
    physical_driver: bool,
) -> bool {
    let stage = plugin
        .parameters
        .get("room_eq_stage")
        .and_then(serde_json::Value::as_str);
    // A physical driver's untagged safety gain is downstream of the logical
    // input's routing/sum. Legacy standalone driver outputs have no stage tags.
    // Shared-chain gains still need an explicit post-route owner; an explicit
    // pre-route tag never becomes transplantable merely by visiting a driver.
    let post_route = stage == Some("post_route") || (physical_driver && stage.is_none());
    if !post_route {
        return false;
    }
    plugin
        .parameters
        .get("room_eq_safety_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
        || plugin
            .parameters
            .get("label")
            .and_then(serde_json::Value::as_str)
            == Some("post_dsp_output_headroom_safety")
}

/// Copy the trial's post-route safety onto a baseline clone for replay.
///
/// The baseline predates trial safety, so without matching the trial's
/// per-output attenuation reads as loss/regression even at zero correction
/// strength. Transplanting makes pre/post deployment-identical, leaving pure
/// correction-marginal judgment. Unmatched chains/drivers keep baseline
/// values (fail-closed: unmatched trial safety stays charged).
///
pub(super) fn transplant_trial_safety(
    baseline: &RoomOptimizationResult,
    trial: &RoomOptimizationResult,
) -> RoomOptimizationResult {
    fn transplant_plugins(
        base: &mut Vec<PluginConfigWrapper>,
        trial_plugins: &[PluginConfigWrapper],
        physical_driver: bool,
    ) -> bool {
        let before = base.len();
        base.retain(|plugin| !transplantable_trial_safety(plugin, physical_driver));
        let mut changed = base.len() != before;
        for plugin in trial_plugins
            .iter()
            .filter(|plugin| transplantable_trial_safety(plugin, physical_driver))
        {
            base.insert(0, plugin.clone());
            changed = true;
        }
        changed
    }
    let mut matched = baseline.clone();
    for (name, trial_chain) in &trial.channels {
        let Some(base_chain) = matched.channels.get_mut(name) else {
            continue;
        };
        if transplant_plugins(&mut base_chain.plugins, &trial_chain.plugins, false) {
            base_chain.final_curve.take();
        }
        if let (Some(base_drivers), Some(trial_drivers)) =
            (base_chain.drivers.as_mut(), trial_chain.drivers.as_ref())
        {
            for trial_driver in trial_drivers {
                if let Some(base_driver) = base_drivers
                    .iter_mut()
                    .find(|driver| driver.name == trial_driver.name)
                {
                    transplant_plugins(&mut base_driver.plugins, &trial_driver.plugins, true);
                }
            }
        }
    }
    matched
}

/// Return the lowest frequency at which a deliberately configured excursion
/// high-pass is expected to preserve useful output.  Frequencies below this
/// point remain visible as `unassessed_bands_hz` rather than being counted as
/// an unexplained level loss.  Auto-detected F3 is intentionally not guessed
/// here; it must be carried as explicit evidence by a later measurement
/// contract instead of silently shrinking the score band.
pub(super) fn excursion_supported_min_frequency(config: &RoomConfig) -> Option<f64> {
    let protection = config.optimizer.excursion_protection.as_ref()?;
    if !protection.enabled {
        return None;
    }
    let f3 = protection.manual_f3_hz?;
    if !f3.is_finite() || f3 <= 0.0 || !protection.margin_octaves.is_finite() {
        return None;
    }
    Some(f3 * 2.0_f64.powf(-protection.margin_octaves))
}

/// Validate shared support per input without inventing overlap between independent inputs.
pub(super) fn final_seat_overlap(seats: &[FinalSeatEvaluation]) -> Result<Option<[f64; 2]>> {
    let mut input_bands = BTreeMap::<&str, [f64; 2]>::new();
    for seat in seats {
        let band = seat.evaluated_band_hz;
        if !band.iter().all(|edge| edge.is_finite()) || band[0] <= 0.0 || band[0] >= band[1] {
            return Err(invalid(
                "final-seat scorecard has invalid frequency support",
            ));
        }
        let overlap = input_bands.entry(&seat.logical_input).or_insert(band);
        overlap[0] = overlap[0].max(band[0]);
        overlap[1] = overlap[1].min(band[1]);
        if overlap[0] >= overlap[1] {
            return Err(invalid(format!(
                "final-seat input '{}' has no common supported frequency band",
                seat.logical_input
            )));
        }
    }
    if input_bands.is_empty() {
        return Err(invalid("final-seat scorecard has no frequency support"));
    }
    Ok(input_bands
        .values()
        .try_fold([0.0_f64, f64::INFINITY], |[low, high], band| {
            let overlap = [low.max(band[0]), high.min(band[1])];
            (overlap[0] < overlap[1]).then_some(overlap)
        }))
}

pub(super) fn independent_input_channels(
    captures: &[Capture],
    result: &RoomOptimizationResult,
) -> Result<Vec<String>> {
    captures
        .iter()
        .map(|capture| {
            let owners: Vec<_> = result
                .channels
                .iter()
                .filter_map(|(name, chain)| {
                    (name == &capture.channel
                        || chain.drivers.as_ref().is_some_and(|drivers| {
                            drivers.iter().any(|driver| driver.name == capture.channel)
                        }))
                    .then_some(name)
                })
                .collect();
            match owners.as_slice() {
                [owner] => Ok((*owner).clone()),
                [] => Err(invalid(format!(
                    "no DSP owner for final-seat capture '{}'",
                    capture.channel
                ))),
                _ => Err(invalid(format!(
                    "ambiguous DSP owners for final-seat capture '{}'",
                    capture.channel
                ))),
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
/// Routed crossover frequency for one logical input, when the graph states it.
///
/// Mirrors the splice assessment lookup: the redirected-bass low-pass first,
/// then the main high-pass fallback. Absent on unrouted graphs and inputs.
pub(super) fn routed_crossover_hz(result: &RoomOptimizationResult, input: &str) -> Option<f64> {
    let graph = result
        .metadata
        .bass_management
        .as_ref()?
        .routing_graph
        .as_ref()?;
    graph
        .routes
        .iter()
        .find(|route| {
            route.source_channel == input && route.route_kind == "redirected_bass_lowpass_to_sub"
        })
        .and_then(|route| route.low_pass_hz)
        .or_else(|| {
            graph
                .routes
                .iter()
                .find(|route| {
                    route.source_channel == input && route.route_kind == "main_highpass_to_self"
                })
                .and_then(|route| route.high_pass_hz)
        })
        .filter(|hertz| hertz.is_finite() && *hertz > 0.0)
}

/// Advisory stage carrying band-concealment findings, if any.
pub(super) fn concealment_stage(findings: Vec<String>) -> roomeq_model::StageOutcome {
    roomeq_model::StageOutcome {
        stage: "final_band_concealment".into(),
        status: roomeq_model::StageStatus::Applied,
        advisories: if findings.is_empty() {
            vec!["no_band_concealment_detected".to_string()]
        } else {
            findings
        },
        checks: Vec::new(),
    }
}
