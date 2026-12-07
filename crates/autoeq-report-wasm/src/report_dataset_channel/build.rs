
use super::driver::driver_replay_reason;
use super::driver::driver_shaping_summary;
use super::filter::eq_passes;
use super::filter::split_driver_passes;
use super::helpers::is_curve;
use super::helpers::push_figure;
use super::helpers::routed_source_reason;
use super::select::select_channel_baseline;
use super::select::select_channel_curve;
use super::select::select_driver_curve;
use super::select::selected_eq_figure;
use super::types::ChannelBlockInput;
use crate::PreparedReportData;
use crate::report_dataset::ReportDatasetOptions;
use serde_json::{Map, Value, json};

/// Builds ordered channel-tab blocks for [`crate::report_assembly`].
///
/// Native replay states are authoritative when present. Markerless legacy
/// data uses only the explicitly supplied `legacy_source_curves`; the saved
/// graph's optimizer/final curves are not treated as a replay substitute.
/// Driver identities are matched by their original graph index and name, not
/// by the filtered display-tab index.
///
/// # Errors
/// Returns an error for invalid prepared input or report options.
pub fn build_dataset_channel_blocks(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<Vec<Value>, String> {
    let mut blocks = build_document_channel_blocks(prepared, options)?;
    for block in &mut blocks {
        if let Some(groups) = block["groups"].as_object_mut() {
            for group in groups.values_mut().filter_map(Value::as_array_mut) {
                for section in group {
                    crate::report_document::project_section(section)?;
                }
            }
        }
    }
    Ok(blocks)
}

pub(crate) fn build_document_channel_blocks(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<Vec<Value>, String> {
    prepared.validate()?;
    options.validate()?;

    let Some(channels) = prepared.graph.get("channels").and_then(Value::as_object) else {
        return Ok(Vec::new());
    };
    let entries = crate::report_data::driver_display_entries(&prepared.graph);
    let entries = entries
        .as_array()
        .ok_or("driver display entries must be an array")?;
    let mut reference_curves = Map::new();
    for channel_name in channels.keys() {
        let channel = &channels[channel_name];
        let curve = select_channel_curve(prepared, options, channel_name)
            .or_else(|| select_channel_baseline(prepared, channel_name, channel, None));
        if let Some(curve) = curve {
            reference_curves.insert(channel_name.clone(), curve);
        }
    }
    let mut selected = Vec::with_capacity(entries.len());
    for entry in entries {
        let channel_name = entry["channel"]
            .as_str()
            .ok_or("channel tab entry requires a channel name")?;
        let channel = channels
            .get(channel_name)
            .ok_or("channel tab entry must reference a graph channel")?;
        let driver_position = entry["source_driver_position"]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok());
        let driver = driver_position
            .and_then(|position| channel["drivers"].as_array()?.get(position))
            .filter(|driver| driver.is_object());
        let label = entry["label"].as_str().unwrap_or(channel_name);
        let baseline = select_channel_baseline(prepared, channel_name, channel, driver);
        let final_curve = match driver {
            Some(driver) => select_driver_curve(prepared, options, channel_name, entry, driver),
            None => select_channel_curve(prepared, options, channel_name),
        };
        selected.push((
            entry,
            channel_name.to_owned(),
            label.to_owned(),
            channel.clone(),
            driver.cloned(),
            baseline,
            final_curve,
        ));
    }

    let target = (prepared.target_snapshot["state"] == "available")
        .then(|| prepared.target_snapshot["target"].clone());
    let reference_values = Value::Object(reference_curves);
    let overlays = crate::target_overlay::build_target_overlay_curves_with_status(
        &prepared.graph,
        &reference_values,
        target.as_ref(),
        options.route_crossover_db.as_ref(),
        options.route_crossover_status.as_ref(),
    );
    let mut blocks = Vec::with_capacity(selected.len());
    for (entry, channel_name, label, channel, driver, baseline, final_curve) in selected {
        let mut block = build_channel_block(ChannelBlockInput {
            prepared,
            options,
            entry,
            channel_name: &channel_name,
            label: &label,
            channel: &channel,
            driver: driver.as_ref(),
            baseline,
            final_curve,
            target_curve: overlays.get(&channel_name),
        })?;
        if let Some(target) = target.as_ref()
            && let Some(reason) = crate::target_overlay::route_target_unavailable_reason(
                &prepared.graph,
                &channel_name,
                target,
                options.route_crossover_db.as_ref(),
                options.route_crossover_status.as_ref(),
                reference_values.get(&channel_name),
            )
        {
            block["preparation_status"] = json!([{
                "section":"target_overlay",
                "channel":channel_name,
                "status":"unavailable",
                "reason":reason
            }]);
        }
        blocks.push(block);
    }
    Ok(blocks)
}

pub(super) fn build_channel_block(input: ChannelBlockInput<'_>) -> Result<Value, String> {
    let ChannelBlockInput {
        prepared,
        options,
        entry,
        channel_name,
        label,
        channel,
        driver,
        baseline,
        final_curve,
        target_curve,
    } = input;
    let mut speakers = Vec::new();
    let mut time_domain = Vec::new();
    let mut epa = Vec::new();
    let is_driver = driver.is_some();
    let acoustic = if let Some(driver) = driver {
        driver
            .get("measured_acoustics")
            .filter(|value| value.is_object())
            .unwrap_or(driver)
    } else {
        channel
    };
    let mut caption = String::new();
    if driver.is_some() && final_curve.is_some() && prepared.replay.is_some() {
        caption = format!(
            "Corrected physical-driver response for {} includes the prepared driver response. Total driver EQ preview unavailable; individual filter details remain below.",
            channel_name
        );
    } else if driver.is_some() && final_curve.is_some() {
        caption = format!(
            "Physical driver output of {}: its measurement through this driver's own DSP chain (shared EQ + driver gain/crossover/route). The EQ plot below shows this total driver shaping.",
            channel_name
        );
    }
    if let Some(replay) = &prepared.replay {
        if let Some(driver) = driver.filter(|_| final_curve.is_none()) {
            caption = driver_replay_reason(replay, channel_name, entry, driver);
        } else if driver.is_none() && final_curve.is_none() {
            caption = routed_source_reason(replay, channel_name);
        }
    } else if let Some(driver) = driver.filter(|_| final_curve.is_none()) {
        let driver_label = entry["label"].as_str().unwrap_or(channel_name);
        let reason = if driver.get("initial_curve").is_some_and(is_curve) {
            "no prepared driver response was supplied"
        } else {
            "no measured driver response is available"
        };
        caption = format!(
            "Raw measurement only; corrected response unavailable for {driver_label}: {reason}."
        );
    }

    speakers.push(crate::report_document::channel_heading(label, &caption));
    if driver.is_none()
        && let Some(method) = prepared
            .replay
            .as_ref()
            .and_then(|replay| replay.context.get("channel_baselines"))
            .and_then(|baselines| baselines.get(channel_name))
            .and_then(|state| state.get("summation"))
            .and_then(Value::as_str)
    {
        let note = match method {
            "single_driver" => "Baseline uses the single available measured driver.",
            "coherent" => "Baseline uses the coherent measured-driver sum with saved phase.",
            "incoherent_power_estimate" => {
                "Baseline is an incoherent power estimate because measured phase is unavailable."
            }
            _ => "Baseline summation method is unavailable.",
        };
        speakers.push(crate::report_document::caption_section(note, false));
    }

    let response = crate::response_figures::response_figure_report(&json!({
        "channel_name": label,
        "initial_curve": baseline,
        "final_curve": final_curve,
        "target_curve": if is_driver { Value::Null } else { target_curve.cloned().unwrap_or(Value::Null) },
        "tab": label,
        "title_suffix": " (Full Range)",
    }));
    let mut figure = response["channel_figure_with_overlays"].clone();
    if !figure.is_null() {
        if let Some(eq_figure) =
            selected_eq_figure(prepared, options, entry, channel_name, channel, driver)?
        {
            let traces = eq_figure["figure"]["series"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            if !traces.is_empty() {
                figure["figure"]["y2"] =
                    json!({"label":"EQ gain (dB)","scale":"linear","min":-25.0,"max":25.0});
                if let Some(series) = figure["figure"]["series"].as_array_mut() {
                    series.extend(traces.into_iter().map(|mut trace| {
                        trace["y_axis"] = json!(1);
                        trace
                    }));
                }
            }
        }
        push_figure(&mut speakers, figure);
    }
    let mut landmark_channel = channel.clone();
    if let Some(curve) = &baseline {
        landmark_channel["initial_curve"] = curve.clone();
    }
    let landmarks = crate::acoustic_curves::response_landmarks(&landmark_channel);
    if let Some(table) = crate::acoustic_curves::landmarks_table([(label.into(), landmarks)]) {
        speakers.push(crate::report_document::diagnostic_section(vec![table]));
    }

    if is_driver {
        let rate = acoustic.get("sample_rate_hz").and_then(Value::as_f64);
        if let Some(rate) = rate {
            time_domain.push(crate::report_document::paragraph_section(&[format!(
                "Independent measured driver IR: {label}; native sample rate {rate:.1} Hz. This is not the summed parent-speaker response. No measured post-DSP capture is implied."
            )]));
            if rate <= 16_000.0 {
                time_domain.push(crate::report_document::paragraph_section(&[
                    "1–8 kHz reflection analysis is unavailable at this native sample rate. T60 bands beyond Nyquist are marked unavailable."
                ]));
            }
        }
    }
    let ir_pre = if is_driver {
        acoustic
            .get("pre_ir")
            .or_else(|| driver.and_then(|value| value.get("pre_ir")))
    } else {
        channel.get("pre_ir")
    };
    let ir_post = if is_driver {
        driver.and_then(|value| value.get("post_ir"))
    } else {
        channel.get("post_ir")
    };
    let ir = crate::temporal_figures::build_temporal_figure(
        "create_ir_figure",
        &json!({
            "channel_name":label,"pre_ir":ir_pre.unwrap_or(&Value::Null),"post_ir":ir_post.unwrap_or(&Value::Null),"tab":label
        }),
    )?;
    push_figure(&mut time_domain, ir);
    let gd = crate::temporal_figures::build_temporal_figure(
        "create_group_delay_figure",
        &json!({
            "channel_name":label,"pre_ir":ir_pre.unwrap_or(&Value::Null),"post_ir":ir_post.unwrap_or(&Value::Null),"tab":label
        }),
    )?;
    push_figure(&mut time_domain, gd);

    let has_acoustic_evidence = !is_driver
        || driver
            .and_then(|value| value.get("measured_acoustics"))
            .and_then(Value::as_object)
            .is_some_and(|value| !value.is_empty());
    if has_acoustic_evidence {
        time_domain.push(crate::report_document::diagnostic_section(
            crate::channel_evidence::speech_transmission(acoustic, label),
        ));
        let (reflection, figures) =
            crate::acoustic_reflections::reflection_document(acoustic, label, Some(label));
        time_domain.push(crate::report_document::diagnostic_section(vec![reflection]));
        for figure in figures {
            push_figure(&mut time_domain, figure);
        }
        let early_late = acoustic
            .get("early_late_curves")
            .filter(|value| !value.is_null());
        if let Some(curves) = early_late {
            let figure = crate::temporal_figures::build_temporal_figure(
                "create_early_late_figure",
                &json!({
                    "label":label,"report":curves,"tab":label
                }),
            )?;
            let caption = if figure.is_null() {
                "Early vs late sound figure is unavailable for the saved evidence."
            } else {
                push_figure(&mut time_domain, figure);
                "Third-octave early and late energy contributions share the full curve's peak-band reference. Full is an incoherent energy sum, not a coherent pressure response."
            };
            time_domain.push(crate::report_document::caption_section(caption, false));
        } else {
            time_domain.push(crate::report_document::caption_section(
                "Early vs late sound: pending roomeq field early_late_curves with a shared level reference.",
                true,
            ));
        }

        let rows = crate::acoustic_t60::t60_rows(acoustic);
        if is_driver || rows.is_some() {
            let reference =
                crate::acoustic_t60::itu_reference(&json!({"channels":{label:acoustic}}));
            time_domain.push(crate::report_document::diagnostic_section(vec![
                crate::acoustic_t60::t60_band_table(rows.as_deref()),
            ]));
            let mut t60 = crate::temporal_figures::build_temporal_figure(
                "create_t60_octaves_figure",
                &json!({
                    "label":label,"rows":rows,"tab":label,"itu_reference":reference
                }),
            )?;
            let has_t60_figure = !t60.is_null();
            if has_t60_figure {
                t60["figure"]["bands"] =
                    json!([crate::audibility_envelopes::lf_modal_decay_threshold_band()]);
            }
            push_figure(&mut time_domain, t60);
            if has_t60_figure {
                time_domain.push(crate::report_document::diagnostic_section(vec![
                    crate::acoustic_t60::t60_reference(reference.as_ref().unwrap_or(&Value::Null)),
                ]));
            }
        }
        if let Some(waterfall) = crate::channel_evidence::optimization_waterfall(
            &acoustic["waterfall"],
            &acoustic["resonance_decays"],
        ) {
            time_domain.push(crate::report_document::diagnostic_section(waterfall));
        } else {
            time_domain.push(crate::report_document::caption_section(
                "Waterfall and resonance decay: pending roomeq fields waterfall and resonance_decays from a measured room impulse response.", true,
            ));
        }
        if let Some(wavelet) = crate::channel_evidence::optimization_wavelet(&acoustic["wavelet"]) {
            time_domain.push(crate::report_document::diagnostic_section(wavelet));
        } else {
            time_domain.push(crate::report_document::caption_section(
                "Three-cycle wavelet: pending roomeq field wavelet from a measured room impulse response.", true,
            ));
        }
    }

    let epa_input = &prepared.graph["metadata"]["epa_per_channel"][channel_name];
    if let Some(scores) = crate::evidence_sections::epa_channel_block(epa_input) {
        epa.push(crate::report_document::diagnostic_section(vec![scores]));
    }

    let passes = if let Some(driver) = driver {
        split_driver_passes(channel, driver)
    } else {
        eq_passes(channel)
    };
    if let Some(driver) = driver {
        let driver_passes = passes.0;
        let shared_passes = passes.1;
        if let Some(listing) = crate::eq_sections::driver_filter_listing(&json!({
            "driver_name":label,"channel_name":channel_name,"id_prefix":format!("eq_{}",entry["driver"].as_u64().unwrap_or(0)),
            "driver_passes":driver_passes,"shared_passes":shared_passes
        })) {
            speakers.push(crate::report_document::eq_filter_section(listing));
        }
        speakers.push(crate::report_document::filter_summary(
            "Sub DSP Chain",
            driver_shaping_summary(driver),
        ));
    } else {
        let filters = passes.0;
        let has_labeled = filters.as_array().into_iter().flatten().any(|pass| {
            pass["label"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        });
        let filter_count = filters.as_array().into_iter().flatten().any(|pass| {
            pass["filters"]
                .as_array()
                .is_some_and(|items| !items.is_empty())
        });
        if filter_count {
            let listing = crate::eq_sections::channel_filter_listing(&json!({
                "title":if has_labeled {"EQ Filters (3-Pass Pipeline)"} else {"EQ Filters"},"labeled":has_labeled,"passes":filters
            }));
            speakers.push(crate::report_document::eq_filter_section(listing));
        }
    }

    for group in [&mut speakers, &mut time_domain, &mut epa] {
        for section in group {
            section["tab"] = json!(label);
        }
    }
    Ok(json!({"label":label,"groups":{"speakers":speakers,"time_domain":time_domain,"epa":epa}}))
}
