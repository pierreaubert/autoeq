
use super::helpers::canonical_electrical_routing;
use super::helpers::independent_graph_output_ports;
use super::types::ExpandedElectricalPath;
use roomeq_model::{AutoeqError, ChannelDspChain, Result};
use std::collections::{BTreeMap, HashMap};

/// Expand independent channel/driver chains using an explicit physical-output
/// map. Driver names are local to their parent channel and are never treated as
/// globally unique amplifier identities. The map keys are `(channel, driver)`;
/// an unbranched channel uses `None` for the driver.
pub fn expand_independent_electrical_paths(
    channels: &HashMap<String, ChannelDspChain>,
    physical_outputs: &BTreeMap<(String, Option<String>), String>,
) -> Result<Vec<ExpandedElectricalPath>> {
    let invalid = |message: &str| AutoeqError::InvalidMeasurement {
        message: message.into(),
    };
    if channels.is_empty() {
        return Err(invalid("electrical graph requires channels"));
    }
    let mut paths = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    let mut names: Vec<_> = channels.keys().collect();
    names.sort();
    for name in names {
        let chain = &channels[name];
        if name.is_empty() || chain.channel != *name {
            return Err(invalid("electrical channel has inconsistent identity"));
        }
        let mut common = chain.clone();
        common.drivers = None;
        let branches: Vec<_> = match chain.drivers.as_deref() {
            Some(drivers) if !drivers.is_empty() => drivers.iter().map(Some).collect(),
            _ => vec![None],
        };
        let mut driver_indices = std::collections::BTreeSet::new();
        for driver in branches {
            if let Some(driver) = driver
                && (driver.name.is_empty() || !driver_indices.insert(driver.index))
            {
                return Err(invalid(
                    "electrical drivers require unique indices and names",
                ));
            }
            let key = (name.clone(), driver.map(|d| d.name.clone()));
            if !used.insert(key.clone()) {
                return Err(invalid("duplicate electrical driver identity"));
            }
            let output = physical_outputs
                .get(&key)
                .filter(|output| !output.is_empty())
                .ok_or_else(|| invalid("missing explicit physical-output assignment"))?;
            let mut stages = vec![common.clone()];
            if let Some(driver) = driver {
                let mut branch = common.clone();
                branch.channel = output.clone();
                branch.plugins = driver.plugins.clone();
                stages.push(branch);
            }
            paths.push(ExpandedElectricalPath {
                input: name.clone(),
                output: output.clone(),
                stages,
            });
        }
    }
    if used.len() != physical_outputs.len() {
        return Err(invalid("physical-output map contains an unused assignment"));
    }
    Ok(paths)
}

/// Expand the shared resolved physical routing contract for linear electrical
/// evaluation. The engine resolver owns legacy channel/driver translation;
/// `matrix_gain`, input trims, and baked-in driver controls are not reapplied.
pub fn expand_routed_electrical_paths(
    channels: &HashMap<String, ChannelDspChain>,
    graph: &roomeq_model::BassManagementRoutingGraph,
) -> Result<Vec<ExpandedElectricalPath>> {
    let physical = roomeq_engine::physical_routing::resolve_physical_routing(channels, graph)?;
    Ok(physical
        .routes
        .iter()
        .map(|route| {
            let input = &physical.inputs[route.input_index];
            let output = &physical.outputs[route.output_index];
            // The electrical evaluator consumes linear per-path transfers. The native
            // adapter must retain output processing after summation, not duplicate
            // arbitrary nonlinear output plugins on each incoming branch.
            let stages = [
                input.plugins.clone(),
                roomeq_engine::physical_routing::physical_route_plugins(route),
                output.plugins.clone(),
            ]
            .into_iter()
            .map(|plugins| ChannelDspChain {
                physical_correction_target: None,
                // Virtual LFE inputs and physical driver outputs need not
                // share a name with any stored logical channel. Resolved
                // plugins completely describe each electrical stage.
                channel: output.name.clone(),
                plugins,
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
                pre_ir: None,
                post_ir: None,
                fir_temporal_masking: None,
                direct_early_late_correction: None,
                joint_sub: None,
                early_reflections: None,
                t60_octaves: None,
                speech_transmission: None,
                waterfall: None,
                resonance_decays: None,
                wavelet: None,
                early_late_curves: None,
            })
            .collect();
            ExpandedElectricalPath {
                input: input.name.clone(),
                output: output.name.clone(),
                stages,
            }
        })
        .collect())
}

/// Sum tagged static safety gains along every physical input-to-output path.
///
/// Values are positive attenuation amounts in dB. A common pre-route gain is
/// counted on each physical output path it affects, then serial route/output
/// gains are added. If several logical inputs reach one physical output, the
/// largest path total is returned for that output. Untagged calibration and
/// level trims, frequency-selective EQ, and dynamic limiters are not counted.
///
/// # Errors
/// Rejects an invalid or unsupported graph, malformed safety-gain metadata,
/// and nonfinite cumulative attenuation.
pub fn room_eq_safety_attenuation_by_output(
    graph: &roomeq_model::DspGraph,
) -> Result<BTreeMap<String, f64>> {
    let paths = if let Some(routing) = canonical_electrical_routing(graph)? {
        expand_routed_electrical_paths(&graph.channels, routing)?
    } else {
        expand_independent_electrical_paths(
            &graph.channels,
            &independent_graph_output_ports(&graph.channels),
        )?
    };
    let mut attenuation_by_output = BTreeMap::new();
    for path in paths {
        let mut attenuation_db = 0.0_f64;
        for plugin in path.stages.iter().flat_map(|stage| &stage.plugins) {
            let Some(tag) = plugin.parameters.get("room_eq_safety_gain") else {
                continue;
            };
            match tag.as_bool() {
                Some(true) => {}
                Some(false) => continue,
                None => {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "physical output '{}' has a malformed room_eq_safety_gain tag",
                            path.output
                        ),
                    });
                }
            }
            if plugin.plugin_type != "gain" {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "physical output '{}' tags non-gain processor '{}' as a static safety gain",
                        path.output, plugin.plugin_type
                    ),
                });
            }
            let gain_db = plugin
                .parameters
                .get("gain_db")
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite() && *value <= 0.0)
                .ok_or_else(|| AutoeqError::InvalidMeasurement {
                    message: format!(
                        "physical output '{}' has a malformed or positive tagged safety gain",
                        path.output
                    ),
                })?;
            attenuation_db += -gain_db;
            if !attenuation_db.is_finite() {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "physical output '{}' has nonfinite cumulative safety attenuation",
                        path.output
                    ),
                });
            }
        }
        attenuation_by_output
            .entry(path.output)
            .and_modify(|previous: &mut f64| *previous = previous.max(attenuation_db))
            .or_insert(attenuation_db);
    }
    Ok(attenuation_by_output)
}
