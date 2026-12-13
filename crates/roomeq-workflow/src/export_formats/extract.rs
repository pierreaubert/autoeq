use super::types::BiquadExport;
use anyhow::Context;
use roomeq_model::{DspGraph, PluginConfigWrapper};
use std::collections::BTreeSet;

/// Reject stages whose extra coefficients would be lost in a biquad export.
pub(super) fn validate_biquad_topology(
    filter: &serde_json::Map<String, serde_json::Value>,
    context: &str,
) -> anyhow::Result<()> {
    if let Some(topology) = filter.get("topology")
        && !topology.is_null()
        && topology.as_str() != Some("biquad")
    {
        anyhow::bail!("{context} cannot represent non-biquad topology {topology}");
    }
    Ok(())
}

/// Extract all biquad filters from a plugin list
pub(super) fn extract_eq_filters(
    plugins: &[PluginConfigWrapper],
) -> anyhow::Result<Vec<BiquadExport>> {
    let mut filters = Vec::new();
    for (plugin_index, plugin) in plugins.iter().enumerate() {
        if plugin.plugin_type != "eq" {
            continue;
        }
        let arr = plugin
            .parameters
            .get("filters")
            .and_then(|value| value.as_array())
            .ok_or_else(|| {
                anyhow::anyhow!("EQ plugin #{plugin_index} requires an array field 'filters'")
            })?;
        for (filter_index, value) in arr.iter().enumerate() {
            let filter = value.as_object().ok_or_else(|| {
                anyhow::anyhow!(
                    "EQ plugin #{plugin_index} filter #{filter_index} must be an object"
                )
            })?;
            let context = format!("EQ plugin #{plugin_index} filter #{filter_index}");
            validate_biquad_topology(filter, &context)?;
            let required_f64 = |name: &str| {
                filter
                    .get(name)
                    .and_then(|value| value.as_f64())
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| anyhow::anyhow!("{context} requires finite numeric '{name}'"))
            };
            filters.push(BiquadExport {
                filter_type: filter
                    .get("filter_type")
                    .and_then(|value| value.as_str())
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("{context} requires string 'filter_type'"))?
                    .to_string(),
                freq: required_f64("freq")?,
                q: required_f64("q")?,
                gain_db: required_f64("db_gain")?,
            });
        }
    }
    Ok(filters)
}

fn sum_stage_parameter(
    plugins: &[PluginConfigWrapper],
    stage: &str,
    field: &str,
) -> anyhow::Result<f64> {
    let total = plugins
        .iter()
        .enumerate()
        .filter(|(_, plugin)| plugin.plugin_type == stage)
        .map(|(index, plugin)| {
            plugin
                .parameters
                .get(field)
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    anyhow::anyhow!("{stage} plugin #{index} requires finite numeric '{field}'")
                })
        })
        .sum::<anyhow::Result<f64>>()?;
    anyhow::ensure!(
        total.is_finite(),
        "combined {stage} '{field}' exceeds the finite numeric range"
    );
    Ok(total)
}

/// Sum channel trims in dB.
pub(super) fn extract_gain_db(plugins: &[PluginConfigWrapper]) -> anyhow::Result<f64> {
    sum_stage_parameter(plugins, "gain", "gain_db")
}

/// Extract delay in ms (sum of all delay plugins).
///
/// A delay plugin with a missing, non-numeric, or non-finite
/// `delay_ms` is a refusal, never a silent zero: exporting the wrong
/// chain delay would corrupt every downstream latency claim. Any
/// nonzero finite total is preserved, including representable delays
/// at or below the historical 0.001 ms cutoff.
pub(super) fn extract_delay_ms(plugins: &[PluginConfigWrapper]) -> anyhow::Result<Option<f64>> {
    let total = sum_stage_parameter(plugins, "delay", "delay_ms")?;
    Ok(if total != 0.0 { Some(total) } else { None })
}

fn collect_references(plugins: &[PluginConfigWrapper], references: &mut BTreeSet<String>) {
    for plugin in plugins {
        if plugin.plugin_type == "convolution"
            && let Some(reference) = plugin
                .parameters
                .get("ir_file")
                .and_then(serde_json::Value::as_str)
        {
            references.insert(reference.to_string());
        }
    }
}

/// Best-effort reference discovery for legacy inspection callers.
/// Finalization and export must use `checked_convolution_resource_references`.
pub fn convolution_resource_references(graph: &DspGraph) -> Vec<String> {
    let mut references = BTreeSet::new();
    collect_references(&graph.global_plugins, &mut references);
    for chain in graph.channels.values() {
        collect_references(&chain.plugins, &mut references);
        if let Some(drivers) = &chain.drivers {
            for driver in drivers {
                collect_references(&driver.plugins, &mut references);
            }
        }
    }
    if let Some(mimo) = graph
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled)
    {
        for route in &mimo.routes {
            if let Some(ref wav_path) = route.fir_wav_path {
                references.insert(wav_path.clone());
            }
        }
    }
    references.into_iter().collect()
}

/// Collect every declared FIR resource, rejecting malformed stages rather than
/// silently omitting them from the final playback inventory.
pub fn checked_convolution_resource_references(graph: &DspGraph) -> anyhow::Result<Vec<String>> {
    let validate = |plugins: &[PluginConfigWrapper], owner: &str| -> anyhow::Result<()> {
        for (index, plugin) in plugins.iter().enumerate() {
            if plugin.plugin_type != "convolution" {
                continue;
            }
            let reference = plugin
                .parameters
                .get("ir_file")
                .and_then(serde_json::Value::as_str)
                .with_context(|| {
                    format!("{owner} convolution stage {index} requires string field 'ir_file'")
                })?;
            anyhow::ensure!(
                !reference.trim().is_empty() && !reference.contains('\0'),
                "{owner} convolution stage {index} requires a nonblank, NUL-free 'ir_file'"
            );
        }
        Ok(())
    };
    validate(&graph.global_plugins, "global")?;
    for (name, chain) in &graph.channels {
        validate(&chain.plugins, &format!("channel '{name}'"))?;
        for driver in chain.drivers.iter().flatten() {
            validate(
                &driver.plugins,
                &format!("channel '{name}' driver '{}'", driver.name),
            )?;
        }
    }
    if let Some(mimo) = graph
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled)
    {
        for (index, route) in mimo.routes.iter().enumerate() {
            let reference = route.fir_wav_path.as_deref().with_context(|| {
                format!(
                    "MIMO active damping route #{index} ({} -> {}) requires 'fir_wav_path'",
                    route.input_channel, route.output_channel
                )
            })?;
            anyhow::ensure!(
                !reference.trim().is_empty() && !reference.contains('\0'),
                "MIMO active damping route #{index} requires a nonblank, NUL-free 'fir_wav_path'"
            );
        }
    }
    Ok(convolution_resource_references(graph))
}

/// Extract convolution IR file paths
pub(super) fn extract_convolution_paths(plugins: &[PluginConfigWrapper]) -> Vec<String> {
    plugins
        .iter()
        .filter(|p| p.plugin_type == "convolution")
        .filter_map(|p| {
            p.parameters
                .get("ir_file")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .collect()
}
