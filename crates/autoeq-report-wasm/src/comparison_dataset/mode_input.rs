
use super::append::append_comparison_channel;
use super::append::append_mode_evidence;
use super::append::append_summary;
use super::consts::TARGET_MATCH_HIGH_HZ;
use super::consts::TARGET_MATCH_LOW_HZ;
use super::helpers::nonnull;
use super::types::ChannelCurves;
use super::types::ModeInput;
use crate::{PreparedReportData, report_dataset::ReportDatasetOptions};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// Builds a complete comparison payload from ordered prepared report modes.
///
/// Each mode contains `name`, `prepared`, `options`, and optional
/// `figure_context`. The context carries canonical precomputed comparison
/// arrays such as group delay and the coherence-gated L+R source. Missing
/// context remains explicitly unavailable.
///
/// # Errors
/// Returns an error for invalid prepared modes, options, or evidence shapes.
pub fn build_comparison_report(request: &Value) -> Result<Value, String> {
    let requested_modes = request
        .get("modes")
        .and_then(Value::as_array)
        .ok_or("comparison request requires a modes array")?;
    if requested_modes.is_empty() {
        return Err("comparison request requires at least one mode".into());
    }

    let mut modes = Vec::with_capacity(requested_modes.len());
    let mut preparation_status = Vec::new();
    for (index, mode) in requested_modes.iter().enumerate() {
        let name = mode
            .get("name")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("comparison mode {index} requires a nonempty name"))?
            .to_owned();
        let prepared: PreparedReportData = serde_json::from_value(
            mode.get("prepared")
                .cloned()
                .ok_or_else(|| format!("comparison mode {name} requires prepared data"))?,
        )
        .map_err(|error| format!("invalid prepared comparison mode {name}: {error}"))?;
        let options: ReportDatasetOptions = match mode.get("options") {
            Some(value) => serde_json::from_value(value.clone())
                .map_err(|error| format!("invalid options for comparison mode {name}: {error}"))?,
            None => ReportDatasetOptions::default(),
        };
        prepared.validate()?;
        options.validate()?;
        let figure_context = mode
            .get("figure_context")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if !figure_context.is_object() {
            return Err(format!(
                "comparison mode {name} figure_context must be an object"
            ));
        }
        let channel_blocks =
            crate::report_dataset_channel::build_dataset_channel_blocks(&prepared, &options)?;
        let global =
            crate::report_dataset_global::build_global_report_sections(&prepared, &options)?;
        for item in global["preparation_status"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let mut item = item.clone();
            item["mode"] = json!(name);
            preparation_status.push(item);
        }
        modes.push(ModeInput {
            name,
            prepared,
            options,
            figure_context,
            channel_blocks,
        });
    }

    let page_title = format!(
        "RoomEQ Mode Comparison: {}",
        modes
            .iter()
            .map(|mode| mode.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut sections = Vec::new();
    append_mode_evidence(&modes, &mut sections)?;
    append_summary(&modes, &mut sections)?;

    let mut names = BTreeSet::new();
    for mode in &modes {
        if let Some(channels) = mode.prepared.graph["channels"].as_object() {
            names.extend(channels.keys().cloned());
        }
    }
    let mut sorted_channels: Vec<_> = names.into_iter().collect();
    sorted_channels.sort_by(|left, right| {
        crate::report_helpers::channel_sort_key(left)
            .cmp(&crate::report_helpers::channel_sort_key(right))
    });
    let has_lr_pair = modes.iter().any(|mode| {
        mode.prepared.graph["channels"].get("L").is_some()
            && mode.prepared.graph["channels"].get("R").is_some()
    });
    if has_lr_pair {
        sorted_channels.push("L+R".into());
    }

    for channel in &sorted_channels {
        append_comparison_channel(channel, &modes, &mut sections, &mut preparation_status)?;
    }

    let payload = json!({
        "schema":"autoeq-report-data-v1",
        "title":page_title,
        "sections":sections,
        "provenance":request.get("provenance").cloned().unwrap_or(Value::Null),
    });
    Ok(json!({"payload":payload,"preparation_status":preparation_status}))
}

pub(super) fn channel_curves(mode: &ModeInput, channel_name: &str) -> ChannelCurves {
    if channel_name == "L+R" {
        let lr = &mode.figure_context["lr_channel"];
        return ChannelCurves {
            initial: nonnull(lr.get("initial_curve")),
            final_curve: nonnull(lr.get("final_curve")),
            target: None,
            pre_ir: nonnull(lr.get("pre_ir")),
            post_ir: nonnull(lr.get("post_ir")),
            eq_response: nonnull(lr.get("eq_response")),
        };
    }
    let channel = &mode.prepared.graph["channels"][channel_name];
    let baseline = if mode.prepared.replay.is_some()
        && channel["drivers"]
            .as_array()
            .is_some_and(|drivers| !drivers.is_empty())
    {
        mode.prepared
            .replay
            .as_ref()
            .and_then(|replay| replay.context.get("channel_baselines"))
            .and_then(|items| items.get(channel_name))
            .filter(|state| state["status"] == "available")
            .and_then(|state| nonnull(state.get("curve")))
    } else {
        nonnull(channel.get("initial_curve"))
    };
    let final_curve = source_curve(mode, channel_name);
    let target = if mode.prepared.target_snapshot["state"] == "available" {
        nonnull(mode.prepared.target_snapshot.get("target")).and_then(|target| {
            if crate::target_overlay::has_lfe_lowpass_route(&mode.prepared.graph, channel_name) {
                comparison_routed_target(mode, channel_name, &target, final_curve.as_ref())
            } else {
                Some(target)
            }
        })
    } else if mode.prepared.target_snapshot["state"] == "unavailable" {
        None
    } else {
        nonnull(channel.get("target_curve"))
    };
    let context = &mode.figure_context["channels"][channel_name];
    let eq_response = context
        .get("eq_response")
        .and_then(|value| nonnull(Some(value)))
        .or_else(|| block_eq_response(mode, channel_name));
    ChannelCurves {
        initial: baseline,
        final_curve,
        target,
        pre_ir: nonnull(context.get("pre_ir")).or_else(|| nonnull(channel.get("pre_ir"))),
        post_ir: nonnull(context.get("post_ir")).or_else(|| nonnull(channel.get("post_ir"))),
        eq_response: eq_response.or_else(|| nonnull(channel.get("eq_response"))),
    }
}

pub(super) fn comparison_routed_target(
    mode: &ModeInput,
    channel_name: &str,
    target: &Value,
    reference: Option<&Value>,
) -> Option<Value> {
    let reference = reference?;
    let mut graph = mode.prepared.graph.clone();
    if let Some(channel) = graph
        .get_mut("channels")
        .and_then(Value::as_object_mut)
        .and_then(|channels| channels.get_mut(channel_name))
        .and_then(Value::as_object_mut)
    {
        // The comparison target is the loaded file snapshot; a graph-local absolute
        // target must not bypass its saved route crossover on this path.
        channel.remove("target_curve");
    }
    let references = json!({channel_name:reference});
    crate::target_overlay::build_target_overlay_curves_with_status(
        &graph,
        &references,
        Some(target),
        mode.options.route_crossover_db.as_ref(),
        mode.options.route_crossover_status.as_ref(),
    )
    .get(channel_name)
    .cloned()
}

pub(super) fn block_eq_response(mode: &ModeInput, channel_name: &str) -> Option<Value> {
    let block = mode
        .channel_blocks
        .iter()
        .find(|block| block["label"] == channel_name)?;
    let figures = block["groups"]["speakers"].as_array()?;
    for section in figures {
        let Some(series) = section["figure"]["series"].as_array() else {
            continue;
        };
        let traces = series
            .iter()
            .filter(|trace| trace["y_axis"].as_u64() == Some(1))
            .map(|trace| json!({"freq":trace["x"],"spl":trace["y"]}))
            .collect::<Vec<_>>();
        if let Some(trace) = traces.into_iter().next() {
            return Some(trace);
        }
    }
    None
}

pub(super) fn source_curve(mode: &ModeInput, channel: &str) -> Option<Value> {
    if let Some(replay) = &mode.prepared.replay {
        return replay
            .context
            .get("routed_sources")
            .and_then(|items| items.get(channel))
            .filter(|state| state["status"] == "available")
            .and_then(|state| nonnull(state.get("curve")));
    }
    mode.options
        .legacy_source_curves
        .as_ref()?
        .get(channel)
        .and_then(|curve| nonnull(Some(curve)))
}

pub(super) fn global_target_offset(modes: &[ModeInput]) -> Option<f64> {
    for mode in modes {
        let left = channel_curves(mode, "L");
        let right = channel_curves(mode, "R");
        let target = left.target.as_ref().or(right.target.as_ref());
        if let Some(offset) = crate::target_overlay::global_target_offset_for_pair(
            left.final_curve.as_ref().or(left.initial.as_ref()),
            right.final_curve.as_ref().or(right.initial.as_ref()),
            target,
            TARGET_MATCH_LOW_HZ,
            TARGET_MATCH_HIGH_HZ,
        ) {
            return Some(offset);
        }
    }
    None
}

pub(super) fn has_redirected_route(mode: &ModeInput, source: &str) -> bool {
    mode.prepared.graph["metadata"]["bass_management"]["routing_graph"]["routes"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|route| {
            route["source_channel"] == source
                && route["route_kind"] == "redirected_bass_lowpass_to_sub"
        })
}
