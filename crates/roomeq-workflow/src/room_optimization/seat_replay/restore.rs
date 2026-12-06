
use super::super::RoomOptimizationResult;
use super::helpers::correction;
use roomeq_model::{PluginConfigWrapper, Result, RoomConfig};

/// Materialize the same structural baseline used by physical-seat replay.
/// Visit every output and driver, including outputs with no optimizer result.
pub(in super::super) fn restore_structural_baseline(result: &mut RoomOptimizationResult) {
    let supporting = super::super::room_optimization_result::supporting_source_output_names(result);
    for (name, chain) in &mut result.channels {
        if supporting.contains(name) {
            continue;
        }
        chain.plugins.retain(|plugin| !correction(plugin));
        if let Some(drivers) = &mut chain.drivers {
            for driver in drivers {
                driver.plugins.retain(|plugin| !correction(plugin));
            }
        }
        chain.eq_response = None;
    }
    for (name, channel) in &mut result.channel_results {
        if supporting.contains(name) {
            continue;
        }
        channel.biquads.clear();
        channel.fir_coeffs = None;
        for run in &mut channel.optimizer_evidence {
            run.selected_for_output = false;
        }
    }
    // Retain search history and counts, but do not bind discarded parameters
    // to the structural playback graph or retain its old confidence summary.
    super::super::room_optimization_result::refresh_optimizer_evidence(result);
}

/// Roll back automatic route steering while retaining physical array controls.
pub(in super::super) fn restore_configured_bass_routes(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) -> Result<()> {
    for chain in result.channels.values_mut() {
        // Configured per-sub low-passes are now represented in the route graph.
        // Retaining the optimized branch copies would apply a second low-pass.
        let keep = |plugin: &PluginConfigWrapper| {
            !(plugin.plugin_type == "crossover"
                && (plugin.parameters["room_eq_stage"] == "route_owned"
                    || (plugin.parameters["room_eq_stage"] == "post_route"
                        && plugin.parameters["output"] == "low")))
        };
        chain.plugins.retain(keep);
        for driver in chain.drivers.iter_mut().flatten() {
            driver.plugins.retain(keep);
        }
    }
    let physical_per_sub =
        super::configured_reference::restore_physical_sub_crossovers(result, config)?;
    let mut graph = super::configured_reference::configured_bass_graph(config, physical_per_sub)?;
    // The measured alignment band is fixed observation support, not an
    // optimized route control. Retain it so publication can recompute trims.
    graph.post_dsp_main_alignment_band_hz = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .and_then(|previous| previous.post_dsp_main_alignment_band_hz)
        .or(graph.post_dsp_main_alignment_band_hz);
    if result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_some_and(|previous| {
            previous
                .advisories
                .iter()
                .any(|value| value == "post_dsp_input_levels_aligned_down")
        })
        && !graph
            .advisories
            .iter()
            .any(|value| value == "post_dsp_input_levels_aligned_down")
    {
        graph
            .advisories
            .push("post_dsp_input_levels_aligned_down".into());
    }
    if let Some(bass) = result.metadata.bass_management.as_mut() {
        bass.routing_graph = Some(graph);
        bass.optimization = None;
    }
    Ok(())
}
