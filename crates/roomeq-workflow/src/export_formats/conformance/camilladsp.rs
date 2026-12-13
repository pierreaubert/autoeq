use super::super::types::ExportFormat;
use super::consts::CAMILLADSP_PLUGIN_TYPES;
use super::consts::CAMILLADSP_ROUTED_STAGES;
use super::helpers::normalize_export_identifier;
use super::types::CamillaDspPhysicalRouting;
use super::types::ExportCapabilities;
use super::validate::validate_camilladsp_plugin;
use roomeq_model::{BassManagementRoutingGraph, DspGraph};
use std::collections::{BTreeSet, HashMap};

pub(super) fn camilladsp_capabilities() -> ExportCapabilities {
    ExportCapabilities {
        format: ExportFormat::CamillaDsp,
        supported_plugin_types: CAMILLADSP_PLUGIN_TYPES,
        supports_driver_branches: true,
        routed_stages: CAMILLADSP_ROUTED_STAGES,
        normalize_identifier: normalize_export_identifier,
        validate_plugin: validate_camilladsp_plugin,
    }
}

/// Resolve routed ports and factor declared output controls exactly once.
pub(in super::super) fn camilladsp_physical_routing(
    output: &DspGraph,
    graph: &BassManagementRoutingGraph,
) -> anyhow::Result<CamillaDspPhysicalRouting> {
    let physical =
        roomeq_model::dsp::physical_routing::resolve_physical_routing(&output.channels, graph)
            .map_err(|error| {
                anyhow::anyhow!("CamillaDsp physical routing is unavailable: {error}")
            })?;
    let mut controls = HashMap::new();
    if let Some(report) = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.bass_management.as_ref())
    {
        if report.sub_outputs.len() > 1 {
            let declared: BTreeSet<_> = report
                .sub_outputs
                .iter()
                .map(|control| control.output_role.as_str())
                .collect();
            let routed: BTreeSet<_> = graph
                .physical_sub_outputs
                .iter()
                .map(String::as_str)
                .collect();
            anyhow::ensure!(
                declared.len() == report.sub_outputs.len()
                    && routed.len() == graph.physical_sub_outputs.len()
                    && declared == routed,
                "CamillaDsp declared sub outputs do not match routed physical outputs"
            );
        }
        for control in &report.sub_outputs {
            anyhow::ensure!(
                graph.output_channels.contains(&control.output_role)
                    && control.gain_db.is_finite()
                    && control.delay_ms.is_finite()
                    && control.delay_ms >= 0.0,
                "CamillaDsp declared sub output has invalid or unrouted controls"
            );
            anyhow::ensure!(
                controls
                    .insert(control.output_role.as_str(), control)
                    .is_none(),
                "CamillaDsp declared sub output is repeated"
            );
        }
    }

    let mut adjusted = graph.clone();
    for route in &mut adjusted.routes {
        if let Some(control) = controls.get(route.destination.as_str()) {
            route.gain_db -= control.gain_db;
            let remaining_delay_ms = route.delay_ms - control.delay_ms;
            route.polarity_inverted ^= control.polarity_inverted;
            anyhow::ensure!(
                route.gain_db.is_finite() && remaining_delay_ms.is_finite(),
                "factoring the physical sub controls produced a nonfinite gain or delay on route '{}' to '{}'",
                route.source_channel,
                route.destination,
            );
            anyhow::ensure!(
                remaining_delay_ms >= -1e-9,
                "route '{}' to '{}' has {:.6} ms total delay and requires {:.6} ms for the shared sub output ({:.9} ms short)",
                route.source_channel,
                route.destination,
                route.delay_ms,
                control.delay_ms,
                -remaining_delay_ms,
            );
            route.delay_ms = remaining_delay_ms.max(0.0);
            route.gain_linear = 10.0_f64.powf(route.gain_db / 20.0);
            route.matrix_gain = route.gain_linear;
        }
    }
    adjusted.matrix = None;
    let post_plugins = physical
        .outputs
        .iter()
        .map(|port| {
            let mut plugins = port.plugins.clone();
            if let Some(control) = controls.get(port.name.as_str()) {
                if control.gain_db != 0.0 || control.polarity_inverted {
                    let mut gain = roomeq_model::dsp::output::create_gain_plugin_with_invert(
                        control.gain_db,
                        control.polarity_inverted,
                    );
                    gain.parameters["room_eq_stage"] = serde_json::json!("post_route");
                    plugins.push(gain);
                }
                if control.delay_ms > 0.0 {
                    let mut delay =
                        roomeq_model::dsp::output::create_delay_plugin(control.delay_ms);
                    delay.parameters["room_eq_stage"] = serde_json::json!("post_route");
                    plugins.push(delay);
                }
            }
            plugins
        })
        .collect();
    Ok(CamillaDspPhysicalRouting {
        graph: adjusted,
        physical,
        post_plugins,
    })
}
