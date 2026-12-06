
use super::super::RoomOptimizationResult;
use super::bounded_sum::{Summed, process_branch, sum_branches};
use super::helpers::MONO_BASS_MAX_HZ;
use super::helpers::apply;
use super::helpers::independent_input_channels;
use super::helpers::input_chain_owners;
use super::helpers::invalid;
use super::helpers::measured;
use super::helpers::stage;
use super::helpers::standalone_summation_max_hz;
use super::physical::training_physical_captures;
use super::types::FinalPhysicalSeatPlayback;
use super::types::ReplayContext;
use super::types::assess_mono_bass_sums;
pub use crate::evidence_intake::Capture;
use roomeq_model::{Curve, Result, RoomConfig};
use std::collections::BTreeMap;
use std::path::Path;

/// Per-input temporal evidence for one replayed scorecard, mirroring runtime
/// acceptance. The induced-GD metric must unwrap post phase with the bulk
/// FIR design delay actually present on this branch; a zero prior breaks
/// unwrapping on sparse grids and reads ~10 ms of spurious dispersion on a
/// 42.67 ms-delay graph at every correction strength. Inputs without
/// optimizer evidence (e.g. unoptimized LFE) keep the zero prior.
pub(super) fn replay_scorecard_temporal(
    result: &RoomOptimizationResult,
    input: &str,
    pre: &roomeq_model::Curve,
    post: &roomeq_model::Curve,
    sample_rate: f64,
    processing_mode: roomeq_model::ProcessingMode,
) -> roomeq_model::TemporalQualityEvidence {
    // Native LFE is a logical input; its FIR and measured temporal receipt
    // belong to the physical sub chain. A unique route owner establishes that
    // identity without borrowing an unrelated channel's latency prior.
    let owners = input_chain_owners(result, input);
    let input = if !result.channel_results.contains_key(input) && owners.len() == 1 {
        owners.iter().next().map(String::as_str).unwrap_or(input)
    } else {
        input
    };
    if !result.channel_results.contains_key(input) {
        let Some(chain) = result.channels.get(input) else {
            return roomeq_model::TemporalQualityEvidence::default();
        };
        let has_fir = {
            chain
                .plugins
                .iter()
                .chain(
                    chain
                        .drivers
                        .iter()
                        .flatten()
                        .flat_map(|driver| &driver.plugins),
                )
                .any(|plugin| plugin.plugin_type == "convolution")
        };
        // An implicit logical input can have no optimizer result. A real
        // convolution still requires measured temporal evidence; an identity
        // or IIR graph has no FIR precursor and uses the documented floor.
        return if has_fir {
            roomeq_model::TemporalQualityEvidence::default()
        } else {
            roomeq_model::quality::derive_temporal_quality_evidence(
                &[],
                std::slice::from_ref(pre),
                std::slice::from_ref(post),
                sample_rate,
            )
        };
    }
    let name = input.to_string();
    super::super::room_optimization_result::runtime_temporal_quality_evidence(
        result,
        std::slice::from_ref(&name),
        std::slice::from_ref(pre),
        std::slice::from_ref(post),
        sample_rate,
        processing_mode,
    )
}

/// Replay immutable physical captures through the same final playback contract
/// used by runtime seat acceptance. Missing branches/phase/sidecars are errors.
/// `partition` must match the partition of declared acoustic support bounds.
#[allow(clippy::too_many_arguments)]
pub fn replay_final_physical_seat(
    result: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    partition: &str,
) -> Result<FinalPhysicalSeatPlayback> {
    crate::export::validate_final_routed_stage_ownership(result)?;
    // Seat replay evaluates the per-channel RoomEQ chains at seat
    // microphones. A global CTC stage targets ears, is not part of that
    // path, and carries its own report and electrical bound; its presence
    // must not block validating the RoomEQ correction delivered with it.
    if !matches!(partition, "training" | "held_out") {
        return Err(invalid("unknown physical capture partition"));
    }
    for curves in physical.values() {
        for curve in curves {
            curve.validate("final physical-seat playback")?;
        }
    }
    let context = ReplayContext {
        config,
        partition,
        fs,
        dir,
    };
    let (pre, outputs) = replay(result, physical, input, seat, true, &context)?;
    let (post, _) = replay(result, physical, input, seat, false, &context)?;
    Ok(FinalPhysicalSeatPlayback {
        seat_label: None,
        partition: partition.into(),
        logical_input: input.into(),
        seat_index: seat,
        physical_outputs: outputs,
        baseline: pre.curve,
        delivered: post.curve,
        baseline_support: pre.support,
        delivered_support: post.support,
    })
}

/// Final-boundary correlated-bass stage for the delivered graph.
///
/// Replays every mains input at the prime training seat through the final
/// serialized matrix and sums them as identical-drive program. Never fails:
/// single-input systems, CTC, replay errors, and missing phase each record
/// an explicit skip/unassessed advisory instead of a verdict.
pub(in super::super) fn correlated_bass_stage(
    result: &RoomOptimizationResult,
    captures: &[Capture],
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> roomeq_model::StageOutcome {
    let skipped = |reason: String| roomeq_model::StageOutcome {
        stage: "final_correlated_bass_sum".into(),
        status: roomeq_model::StageStatus::Skipped,
        advisories: vec![reason],
        checks: Vec::new(),
    };
    if result.metadata.ctc.is_some() {
        return skipped("mono_bass_skipped:ctc".to_string());
    }
    let mut inputs: Vec<String> = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .map(|graph| {
            graph
                .input_channels
                .iter()
                .filter(|input| {
                    graph
                        .routes
                        .iter()
                        .any(|route| &route.source_channel == *input)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_else(|| independent_input_channels(captures, result).unwrap_or_default());
    inputs.retain(|input| {
        roomeq_model::home_cinema::role_for_channel(input) != roomeq_model::HomeCinemaRole::Lfe
    });
    inputs.sort();
    inputs.dedup();
    if inputs.len() < 2 {
        return skipped("mono_bass_skipped:single_mains_input".to_string());
    }
    let physical = match training_physical_captures(captures, result) {
        Ok(physical) => physical,
        Err(error) => return skipped(format!("mono_bass_unassessed:captures:{error}")),
    };
    let mut delivered = Vec::with_capacity(inputs.len());
    for input in &inputs {
        match replay_final_physical_seat(result, &physical, input, 0, config, fs, dir, "training") {
            Ok(playback) => delivered.push(playback.delivered),
            Err(error) => {
                return skipped(format!("mono_bass_unassessed:{input}:{error}"));
            }
        }
    }
    match assess_mono_bass_sums(&delivered, MONO_BASS_MAX_HZ) {
        Ok(assessment) => roomeq_model::StageOutcome {
            stage: "final_correlated_bass_sum".into(),
            status: roomeq_model::StageStatus::Applied,
            advisories: vec![format!(
                "mono_bass:inputs={}:band_hz={:.1}-{:.1}:peak_db={:.2}:peak_hz={:.1}:max_buildup_db={:.2}:buildup_hz={:.1}",
                assessment.inputs,
                assessment.band_hz[0],
                assessment.band_hz[1],
                assessment.peak_coherent_db,
                assessment.peak_freq_hz,
                assessment.max_buildup_db,
                assessment.buildup_freq_hz,
            )],
            checks: Vec::new(),
        },
        Err(reason) => skipped(format!("mono_bass_unassessed:{reason}")),
    }
}

pub(super) fn replay(
    result: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
    baseline: bool,
    context: &ReplayContext<'_>,
) -> Result<(Summed, Vec<String>)> {
    replay_output(result, physical, input, seat, baseline, context, None)
}

/// Replay the same serialized graph, optionally selecting one physical output.
pub(super) fn replay_output(
    result: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
    baseline: bool,
    context: &ReplayContext<'_>,
    destination: Option<&str>,
) -> Result<(Summed, Vec<String>)> {
    let ReplayContext {
        config,
        partition,
        fs,
        dir,
    } = *context;
    let mut grid: Vec<_> = physical
        .values()
        .filter_map(|curves| curves.get(seat))
        .flat_map(|curve| curve.freq.iter().copied())
        .collect();
    grid.push(config.optimizer.max_freq);
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let grid = ndarray::Array1::from(grid);
    if let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.routing_graph.as_ref())
    {
        let mut branches = Vec::new();
        let mut outputs = Vec::new();
        for route in graph.routes.iter().filter(|r| {
            r.source_channel == input && destination.is_none_or(|output| r.destination == output)
        }) {
            let raw = measured(physical, &route.destination, seat)?;
            // Match serialized routed export: input pre-route -> route matrix
            // gain/polarity, crossover/delay -> destination post-route.
            let pre_route_plugins = match result.channels.get(input) {
                Some(chain) => stage(chain, "pre_route"),
                None if roomeq_model::home_cinema::role_for_channel(input)
                    == roomeq_model::HomeCinemaRole::Lfe =>
                {
                    Vec::new()
                }
                None => return Err(invalid("missing route input")),
            };
            let (post_owner, post) = result
                .channels
                .get_key_value(&route.destination)
                .or_else(|| {
                    result
                        .channels
                        .get_key_value(&graph.physical_sub_output)
                        .filter(|(_, chain)| {
                            chain.drivers.as_ref().is_some_and(|drivers| {
                                drivers
                                    .iter()
                                    .any(|driver| driver.name == route.destination)
                            })
                        })
                })
                .ok_or_else(|| invalid("missing route output"))?;
            let mut route_plugins = vec![roomeq_engine::output::create_gain_plugin_with_invert(
                route.gain_db,
                route.polarity_inverted,
            )];
            let physical_low_pass = matches!(
                route.route_kind.as_str(),
                "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
            ) && post
                .plugins
                .iter()
                .chain(
                    post.drivers
                        .iter()
                        .flatten()
                        .filter(|driver| driver.name == route.destination)
                        .flat_map(|driver| &driver.plugins),
                )
                .any(|plugin| {
                    plugin.plugin_type == "crossover"
                        && plugin.parameters["output"] == "low"
                        && plugin.parameters["room_eq_stage"] == "post_route"
                });
            if let Some(f) = route.high_pass_hz.or(route.low_pass_hz) {
                route_plugins.push(roomeq_engine::output::create_crossover_plugin(
                    &route.crossover_type,
                    f,
                    if route.high_pass_hz.is_some() {
                        "high"
                    } else {
                        "low"
                    },
                ));
            } else if !physical_low_pass {
                // The routing graph omits the crossover when the physical
                // destination chain carries it as a route-owned plugin (the
                // serialized driver's own low-pass). Apply that serialized
                // filter only when there is no physical post-route low-pass.
                // A common route-owned compatibility LP can represent LFE;
                // adding it to a per-output bass path applies a second cutoff.
                route_plugins.extend(
                    post.plugins
                        .iter()
                        .filter(|plugin| {
                            plugin.plugin_type == "crossover"
                                && plugin
                                    .parameters
                                    .get("room_eq_stage")
                                    .and_then(serde_json::Value::as_str)
                                    == Some("route_owned")
                        })
                        .cloned(),
                );
            }
            if route.delay_ms != 0.0 {
                route_plugins.push(roomeq_engine::output::create_delay_plugin(route.delay_ms));
            }
            let subwoofer_low_pass_hz = matches!(
                route.route_kind.as_str(),
                "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
            )
            .then(|| {
                route.low_pass_hz.or_else(|| {
                    post.drivers
                        .as_ref()?
                        .iter()
                        .find(|driver| driver.name == route.destination)?
                        .plugins
                        .iter()
                        .filter(|plugin| {
                            plugin.plugin_type == "crossover"
                                && plugin.parameters["output"] == "low"
                                && plugin.parameters["room_eq_stage"] == "post_route"
                        })
                        .filter_map(|plugin| plugin.parameters["frequency"].as_f64())
                        .filter(|frequency| frequency.is_finite() && *frequency > 0.0)
                        .min_by(f64::total_cmp)
                })
            })
            .flatten();
            let branch = process_branch(
                &route.destination,
                raw,
                &config.optimizer.upper_band_acoustic_bounds,
                partition,
                seat,
                &grid,
                subwoofer_low_pass_hz,
                |curve| {
                    let curve = if pre_route_plugins.is_empty() {
                        curve.clone()
                    } else {
                        apply(
                            result,
                            input,
                            pre_route_plugins.clone(),
                            curve,
                            baseline,
                            fs,
                            dir,
                        )?
                    };
                    let curve = apply(
                        result,
                        post_owner,
                        route_plugins.clone(),
                        &curve,
                        false,
                        fs,
                        dir,
                    )?;
                    let mut curve = apply(
                        result,
                        post_owner,
                        stage(post, "post_route"),
                        &curve,
                        baseline,
                        fs,
                        dir,
                    )?;
                    if let Some(driver) = post.drivers.as_ref().and_then(|drivers| {
                        drivers
                            .iter()
                            .find(|driver| driver.name == route.destination)
                    }) {
                        // Route plugins above already realize this output's
                        // gain, delay, and polarity: the routing graph folds
                        // the per-output settings into every route
                        // (`trim + output.gain`, `bass_route_delay +
                        // output.delay`, `source_pol ^ output_pol`). The
                        // serialized driver chain carries the same controls
                        // for non-routed consumers, so applying them again
                        // here would double-apply gain/delay and cancel the
                        // selected polarity. Mirror the physical-routing
                        // ownership contract: only correction-tagged driver
                        // gain/delay plugins are realized on top of a route.
                        let driver_plugins = driver
                            .plugins
                            .iter()
                            .filter(|plugin| match plugin.plugin_type.as_str() {
                                "gain" => {
                                    plugin
                                        .parameters
                                        .get("room_eq_correction_gain")
                                        .and_then(serde_json::Value::as_bool)
                                        == Some(true)
                                }
                                "delay" => {
                                    plugin
                                        .parameters
                                        .get("room_eq_correction_delay")
                                        .and_then(serde_json::Value::as_bool)
                                        == Some(true)
                                }
                                _ => true,
                            })
                            .cloned()
                            .collect::<Vec<_>>();
                        curve = apply(
                            result,
                            post_owner,
                            driver_plugins,
                            &curve,
                            baseline,
                            fs,
                            dir,
                        )?;
                    }
                    Ok(curve)
                },
            )?;
            branches.push(branch);
            outputs.push(route.destination.clone());
        }
        outputs.sort();
        outputs.dedup();
        return Ok((
            // Keep the configured observation band visible. `sum_branches`
            // requires an explicit acoustic bound for any branch that does
            // not cover it; capping at the common measured endpoint would
            // silently turn missing evidence into a better-looking score.
            sum_branches(
                &branches,
                config.optimizer.min_freq,
                config.optimizer.max_freq,
            )?,
            outputs,
        ));
    }
    let chain = result.channels.get(input).ok_or_else(|| {
        invalid(format!(
            "missing channel '{input}' for final seat replay (available: {:?})",
            result
                .channels
                .keys()
                .collect::<std::collections::BTreeSet<_>>()
        ))
    })?;
    if let Some(drivers) = &chain.drivers {
        let mut branches = Vec::new();
        let mut outputs = Vec::new();
        for driver in drivers {
            let raw = measured(physical, &driver.name, seat)?;
            branches.push(process_branch(
                &driver.name,
                raw,
                &config.optimizer.upper_band_acoustic_bounds,
                partition,
                seat,
                &grid,
                None,
                |curve| {
                    let curve = apply(
                        result,
                        input,
                        driver.plugins.clone(),
                        curve,
                        baseline,
                        fs,
                        dir,
                    )?;
                    apply(
                        result,
                        input,
                        chain.plugins.clone(),
                        &curve,
                        baseline,
                        fs,
                        dir,
                    )
                },
            )?);
            outputs.push(driver.name.clone());
        }
        let max_hz = standalone_summation_max_hz(config, input, &branches);
        return Ok((
            sum_branches(&branches, config.optimizer.min_freq, max_hz)?,
            outputs,
        ));
    }
    Ok((
        Summed {
            curve: apply(
                result,
                input,
                chain.plugins.clone(),
                measured(physical, input, seat)?,
                baseline,
                fs,
                dir,
            )?,
            support: vec![],
        },
        vec![input.into()],
    ))
}
