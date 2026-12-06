
use super::consts::BASS_MAX_HZ;
use super::consts::BASS_MIN_HZ;
use super::consts::DEFAULT_SMOOTHING_OCTAVES;
use super::helpers::axis;
use super::helpers::finite_option;
use super::helpers::is_lr_channel;
use super::helpers::number_or_zero;
use super::helpers::offset_curve;
use super::helpers::percentile_range;
use super::helpers::push_html_section;
use super::helpers::series;
use super::helpers::valid_curve;
use super::mode::mode_color;
use super::mode::mode_label;
use super::mode_input::channel_curves;
use super::mode_input::global_target_offset;
use super::mode_input::has_redirected_route;
use super::select::select_comparison_target;
use super::select::select_lr_target;
use super::types::ChannelCurves;
use super::types::ModeInput;
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(super) fn append_mode_evidence(
    modes: &[ModeInput],
    sections: &mut Vec<Value>,
) -> Result<(), String> {
    for mode in modes {
        let binding = crate::report_dataset::binding_evidence(&mode.prepared, &mode.options)?;
        let metadata = mode.prepared.graph.get("metadata").unwrap_or(&Value::Null);
        let playback = crate::evidence_sections::evidence_section(&json!({
            "builder":"playback_status",
            "metadata":metadata,
            "label":mode.name,
            "binding_verified":binding["verified"],
            "binding_reason":binding["reason"],
        }))?;
        push_html_section(sections, playback.as_str().unwrap_or_default(), true, None);
        let evidence = crate::report_sections::build_global_evidence_sections(
            &mode.prepared.graph,
            &mode.name,
            &binding,
        );
        for key in ["capture_clock_qa_html", "capture_reflections_html"] {
            push_html_section(
                sections,
                evidence
                    .get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                false,
                None,
            );
        }
        for key in [
            "correction_explanation_html",
            "acceptance_views_html",
            "waveform_status_html",
        ] {
            push_html_section(
                sections,
                evidence
                    .get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                false,
                None,
            );
        }
        if let (Some(capture), Some(view_bindings)) = (
            mode.options.capture_verification.as_ref(),
            mode.options.capture_view_bindings.as_ref(),
        ) {
            let html = crate::evidence_sections::capture_views_html(capture, view_bindings);
            push_html_section(sections, &html, false, None);
        }
    }
    Ok(())
}

pub(super) fn append_summary(modes: &[ModeInput], sections: &mut Vec<Value>) -> Result<(), String> {
    let has_playback = modes.iter().any(|mode| {
        !mode.prepared.graph["metadata"]["correction_acceptance"]["acoustic_quality"]
            ["training"]["configured_baseline"].is_null()
    });
    if has_playback {
        let mut html = String::from(
            "<h2>Delivered playback</h2><table class=\"summary-table\"><thead><tr><th>Mode</th><th>Outcome</th><th>Pre RMS (dB)</th><th>Post RMS (dB)</th><th>Improvement (dB)</th><th>Responses</th></tr></thead><tbody>",
        );
        for mode in modes {
            let metadata = &mode.prepared.graph["metadata"];
            let label = crate::report_helpers::escape_html(mode_label(&mode.name));
            let outcome = crate::report_helpers::escape_html(
                metadata["correction_acceptance"]["outcome"]
                    .as_str()
                    .unwrap_or("Unavailable"),
            );
            match super::playback_scores::configured_mean(metadata) {
                Some((pre, post, count)) => html.push_str(&format!(
                    "<tr><td>{label}</td><td>{outcome}</td><td>{pre:.4}</td><td>{post:.4}</td><td>{:+.4}</td><td>{count}</td></tr>", pre-post,
                )),
                None => html.push_str(&format!(
                    "<tr><td>{label}</td><td>{outcome}</td><td colspan=\"4\">Unavailable: complete playback comparison evidence is missing</td></tr>",
                )),
            }
        }
        html.push_str("</tbody></table><p>Scores average the configured playback responses on their fixed baseline grid and level reference. Compare modes only when their baseline, target and level match. Response counts do not establish coverage of multiple listening positions.</p>");
        push_html_section(sections, &html, false, None);
    }
    let has_gd = modes
        .iter()
        .any(|mode| !mode.prepared.graph["metadata"]["group_delay"].is_null());
    let has_auto = modes.iter().any(|mode| mode.name.contains("_auto"));
    let mut losses = BTreeSet::new();
    for mode in modes {
        if let Some(loss) = mode.prepared.graph["metadata"]["loss_type"]
            .as_str()
            .filter(|loss| !loss.is_empty())
        {
            losses.insert(loss.to_owned());
        }
    }
    let mut html = String::from(
        "<h2>Summary</h2>\n<table class=\"summary-table\">\n<thead><tr><th>Mode</th><th>Loss</th><th title=\"Flat loss before EQ (always computed via compute_flat_loss, regardless of which objective was minimized)\">Pre flat-loss</th><th title=\"Flat loss after EQ (always computed via compute_flat_loss, regardless of which objective was minimized)\">Post flat-loss</th><th>Improvement</th><th>EPA Pref (pre)</th><th>EPA Pref (post)</th><th>EPA Δ</th>",
    );
    if has_playback {
        html = html.replacen("<h2>Summary</h2>", "<h2>Optimizer training</h2>", 1);
    }
    if has_auto {
        html.push_str("<th title=\"Emitted EQ sections per channel, including driver-local sections; Kautz banks count all basis sections and shared entries count once; ranges show min-max across channels\">EQ sections</th>");
    }
    if has_gd {
        html.push_str("<th title=\"Group-delay optimization advisory\">GD advisory</th><th title=\"Whether GD controls were inserted into exported DSP\">GD applied</th><th title=\"Summed in-band GD RMS before and after GD optimization\">GD RMS</th><th title=\"GD RMS improvement, 20*log10(pre/post)\">GD Δ</th><th title=\"Total emitted all-pass filters; coh is mean in-band coherence\">GD AP/coh</th>");
    }
    html.push_str("</tr></thead>\n<tbody>\n");
    let mut score_rows = Vec::new();
    let loss_values: Vec<_> = modes
        .iter()
        .map(|mode| mode.prepared.graph["metadata"]["loss_type"].clone())
        .collect();
    for mode in modes {
        let metadata = &mode.prepared.graph["metadata"];
        let pre = number_or_zero(&metadata["pre_score"]);
        let post = number_or_zero(&metadata["post_score"]);
        let improvement = if pre > 0.0 {
            (pre - post) / pre * 100.0
        } else {
            0.0
        };
        score_rows.push(json!({"label":mode_label(&mode.name),"pre":pre,"post":post}));
        let color = mode_color(&mode.name);
        let loss = metadata["loss_type"].as_str();
        let loss_cell = loss.map_or_else(
            || "<td style=\"color:#999\">-</td>".to_owned(),
            |value| format!("<td>{}</td>", crate::report_helpers::escape_html(value)),
        );
        let epa = crate::evidence_sections::evidence_section(&json!({
            "builder":"epa_summary","metadata":metadata
        }))?;
        let (epa_pre, epa_post) = epa.as_array().map_or((None, None), |values| {
            (finite_option(values.first()), finite_option(values.get(1)))
        });
        let epa_cells = match (epa_pre, epa_post) {
            (Some(before), Some(after)) => {
                let delta = after - before;
                let color = if delta >= 0.0 { "#2ecc71" } else { "#e74c3c" };
                format!("<td>{before:.2}</td><td>{after:.2}</td><td style=\"color:{color};font-weight:600\">{delta:+.2}</td>")
            }
            _ => "<td style=\"color:#999\">-</td><td style=\"color:#999\">-</td><td style=\"color:#999\">-</td>".into(),
        };
        let mut row = format!(
            "<tr><td style=\"color:{color};font-weight:600\">{}</td>{loss_cell}<td>{pre:.4}</td><td>{post:.4}</td><td class=\"improvement\">{improvement:.1}%</td>{epa_cells}",
            crate::report_helpers::escape_html(mode_label(&mode.name))
        );
        if has_auto {
            let counts = mode
                .figure_context
                .get("eq_filter_counts")
                .cloned()
                .unwrap_or_else(|| json!([]));
            let eq_summary =
                crate::eq_sections::eq_section_html("summary", &json!({"counts":counts}))
                    .map_err(|error| error.to_string())?;
            row.push_str(&eq_summary);
        }
        if has_gd {
            let gd = crate::evidence_sections::evidence_section(&json!({
                "builder":"group_delay","metadata":metadata
            }))?;
            row.push_str(gd.as_str().unwrap_or_default());
        }
        row.push_str("</tr>\n");
        html.push_str(&row);
    }
    html.push_str("</tbody></table>\n");
    push_html_section(sections, &html, false, None);

    if losses.len() >= 2 {
        let losses = losses.into_iter().collect::<Vec<_>>().join(", ");
        push_html_section(
            sections,
            &format!(
                "<p style=\"color:#555;font-size:0.9em;margin-top:10px;\">ℹ This report mixes runs that minimized different loss functions ({losses}). The <strong>Pre flat-loss</strong> and <strong>Post flat-loss</strong> columns are <em>always</em> computed via the flat-loss helper (<code>compute_flat_loss</code> over <code>[min_freq, max_freq]</code>), regardless of which objective each mode actually minimized — this keeps every mode on the same scale so the columns answer <em>“how flat is the response?”</em> for all modes. For <em>perceptual</em> outcomes across loss types, the <strong>EPA Pref</strong> columns are the right place to look.</p>\n"
            ),
            false,
            None,
        );
    }
    if has_gd {
        push_html_section(
            sections,
            "<p style=\"color:#555;font-size:0.9em;margin-top:10px;\">GD columns come from <code>metadata.group_delay</code>. A non-success advisory is expected for recordings that do not carry coherence or independent sweep realisations; it means the production safety gates downgraded or skipped the requested GD path.</p>\n",
            false,
            None,
        );
    }
    if has_auto {
        push_html_section(
            sections,
            "<p style=\"color:#555;font-size:0.9em;margin-top:10px;\">Auto columns show emitted EQ filter counts from the output JSON. Resolved automatic Q and gain bounds are logged by roomeq during the run but are not currently persisted in comparison JSON.</p>\n",
            false,
            None,
        );
    }
    let score = crate::comparison_tables::score_comparison_figure(&json!({
        "scores":score_rows,
        "loss_types":loss_values,
        "tab":Value::Null
    }));
    sections.push(score);
    Ok(())
}

pub(super) fn append_comparison_channel(
    channel: &str,
    modes: &[ModeInput],
    sections: &mut Vec<Value>,
    preparation_status: &mut Vec<Value>,
) -> Result<(), String> {
    let is_lr = channel == "L+R";
    let mode_curves = modes
        .iter()
        .map(|mode| channel_curves(mode, channel))
        .collect::<Vec<_>>();
    let includes_route = !is_lr && modes.iter().any(|mode| has_redirected_route(mode, channel));
    let source_label = if includes_route {
        format!("Logical source {channel} (physical {channel} + redirected bass)")
    } else if is_lr {
        "Logical source L+R".into()
    } else {
        format!("Logical source {channel}")
    };
    let tab = channel;
    let heading = if is_lr {
        "<h2>Logical source L+R</h2>\n<p>Complex sums require valid per-microphone clock evidence and measured phase. Otherwise the plot uses a magnitude-only power sum, which is not a coherent pressure prediction.</p>\n".to_owned()
    } else {
        format!(
            "<h2>{}</h2>\n",
            crate::report_helpers::escape_html(&source_label)
        )
    };
    push_html_section(sections, &heading, false, Some(tab));
    if includes_route {
        push_html_section(
            sections,
            &format!(
                "<p style=\"color:#666;font-size:0.9em;margin:-10px 0 15px 0;\">The response traces are the coherent microphone prediction for this input source: its high-passed physical speaker output plus its low-passed route through the physical subwoofer. They are not the isolated {channel} loudspeaker output.</p>"
            ),
            false,
            Some(tab),
        );
    }

    let mut selected = Vec::new();
    for (mode, curves) in modes.iter().zip(mode_curves) {
        if is_lr && let Some(reason) = mode.figure_context["lr_fallback_reason"].as_str() {
            push_html_section(
                sections,
                &format!(
                    "<p><strong>{}: magnitude-only fallback.</strong> {}</p>\n",
                    crate::report_helpers::escape_html(&mode.name),
                    crate::report_helpers::escape_html(reason)
                ),
                false,
                Some(tab),
            );
        }
        if curves.initial.is_some() || curves.final_curve.is_some() {
            selected.push((mode, curves));
        }
    }
    if selected.is_empty() {
        push_html_section(
            sections,
            "<p>No data for this channel.</p>\n",
            false,
            Some(tab),
        );
        return Ok(());
    }

    let mut comparison_target = if is_lr {
        select_lr_target(&selected)
    } else {
        select_comparison_target(&selected)
    };
    if !is_lr && let Some(offset) = global_target_offset(modes) {
        comparison_target = comparison_target.map(|curve| offset_curve(&curve, offset));
    }
    append_overlay_figures(
        channel,
        tab,
        &source_label,
        &selected,
        comparison_target.as_ref(),
        sections,
        preparation_status,
    )?;
    append_phase_figures(channel, tab, &selected, sections);
    append_group_delay_figures(channel, tab, &selected, sections, preparation_status);
    append_ir_figures(channel, tab, &selected, sections);
    append_mode_details(
        channel,
        tab,
        &selected,
        comparison_target.as_ref(),
        sections,
    );
    append_eq_figure(channel, tab, &selected, sections);
    append_epa_table(channel, &selected, sections)?;
    Ok(())
}

pub(super) fn append_overlay_figures(
    channel: &str,
    tab: &str,
    source_label: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    target: Option<&Value>,
    sections: &mut Vec<Value>,
    preparation_status: &mut Vec<Value>,
) -> Result<(), String> {
    let initial = selected
        .iter()
        .find_map(|(_, curves)| curves.initial.as_ref());
    let mut overview_series = Vec::new();
    let mut all_curves = Vec::new();
    if let Some(curve) = initial {
        all_curves.push(curve.clone());
        if let Some(smoothed) =
            crate::acoustic_curves::smooth_curve(curve, DEFAULT_SMOOTHING_OCTAVES)
        {
            overview_series.push(series(
                "Before EQ",
                &smoothed,
                "rgba(200, 200, 200, 0.6)",
                2.0,
                "solid",
            ));
        }
    }
    let mut bass_series = overview_series.clone();
    let mut any_target = false;
    for (mode, curves) in selected {
        if let Some(final_curve) = &curves.final_curve {
            all_curves.push(final_curve.clone());
            if let Some(smoothed) =
                crate::acoustic_curves::smooth_curve(final_curve, DEFAULT_SMOOTHING_OCTAVES)
            {
                let trace = series(
                    mode_label(&mode.name),
                    &smoothed,
                    mode_color(&mode.name),
                    2.0,
                    "solid",
                );
                overview_series.push(trace.clone());
                bass_series.push(trace);
            }
        }
    }
    if let Some(target) = target.filter(|curve| valid_curve(curve)) {
        all_curves.push(target.clone());
        overview_series.push(series(
            "Target",
            target,
            "rgba(40, 40, 40, 0.9)",
            2.0,
            "dot",
        ));
        any_target = true;
    }
    let (min, max) = crate::report_data::compute_y_range(&Value::Array(all_curves));
    let descriptors = json!({"figures":[{
        "title":format!("{source_label}: Mode Comparison"),
        "x":axis("Frequency (Hz)","log",Some(20.0),Some(20_000.0)),
        "y":axis("SPL (dB)","linear",Some(min),Some(max)),
        "tab":tab,"series":overview_series
    }]});
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&descriptors)
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );

    let ref_curve = selected
        .iter()
        .find_map(|(_, curves)| curves.final_curve.as_ref())
        .or(initial);
    let average = ref_curve
        .map(|curve| crate::report_data::average_spl(curve, BASS_MIN_HZ, BASS_MAX_HZ))
        .unwrap_or(0.0);
    let bass = json!({"figures":[{
        "title":format!("{source_label}: Bass (20-500 Hz)"),
        "x":axis("Frequency (Hz)","log",Some(BASS_MIN_HZ),Some(BASS_MAX_HZ)),
        "y":axis("SPL (dB)","linear",Some(average-25.0),Some(average+25.0)),
        "tab":tab,"series":bass_series
    }]});
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&bass)
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
    let has_route_target_status = preparation_status
        .iter()
        .any(|item| item["section"] == "target_overlay" && item["channel"] == channel);
    if !any_target && !is_lr_channel(channel) && !has_route_target_status {
        preparation_status.push(json!({"section":"comparison_target","channel":channel,"status":"unavailable","reason":"no saved absolute target curve is available"}));
    }
    Ok(())
}

pub(super) fn append_phase_figures(
    channel: &str,
    tab: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    sections: &mut Vec<Value>,
) {
    let has_phase = selected.iter().any(|(_, curves)| {
        curves
            .initial
            .as_ref()
            .is_some_and(|curve| curve["phase"].is_array())
            || curves
                .final_curve
                .as_ref()
                .is_some_and(|curve| curve["phase"].is_array())
    });
    if !has_phase {
        return;
    }
    let mut figures = Vec::new();
    for (mode, curves) in selected {
        let mut traces = Vec::new();
        for (curve, label, color, width) in [
            (
                curves.initial.as_ref(),
                "Before EQ",
                "rgba(200, 200, 200, 0.6)",
                1.5,
            ),
            (
                curves.final_curve.as_ref(),
                mode_label(&mode.name),
                mode_color(&mode.name),
                2.0,
            ),
        ] {
            if let Some(curve) = curve {
                let frequency = curve["freq"].as_array().cloned().unwrap_or_default();
                let phase = curve["phase"].as_array().cloned().unwrap_or_default();
                if !phase.is_empty() {
                    let wrapped = phase
                        .iter()
                        .map(|value| {
                            value
                                .as_f64()
                                .filter(|value| value.is_finite())
                                .map(|value| json!((value + 180.0).rem_euclid(360.0) - 180.0))
                                .unwrap_or(Value::Null)
                        })
                        .collect::<Vec<_>>();
                    traces.push(json!({"name":label,"x":frequency,"y":wrapped,"color":color,"width":width,"dash":"solid"}));
                }
            }
        }
        figures.push(json!({
            "title":format!("{channel}: Phase Before / After EQ — {}",mode_label(&mode.name)),
            "x":axis("Frequency (Hz)","log",Some(20.0),Some(20_000.0)),
            "y":axis("Phase (°)","linear",None,None),"tab":tab,"series":traces
        }));
    }
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&json!({"figures":figures}))
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
}

pub(super) fn append_group_delay_figures(
    channel: &str,
    tab: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    sections: &mut Vec<Value>,
    status: &mut Vec<Value>,
) {
    let has_context = selected
        .iter()
        .any(|(mode, _)| !mode.figure_context["group_delay"][channel].is_null());
    if !has_context {
        status.push(json!({"section":"comparison_group_delay","channel":channel,"status":"unavailable","reason":"canonical group-delay traces were not supplied"}));
        return;
    }
    let all_values = selected
        .iter()
        .flat_map(|(mode, _)| {
            ["before", "after"].into_iter().flat_map(|kind| {
                mode.figure_context["group_delay"][channel][kind]["spl"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_f64)
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>();
    let (min, max) = percentile_range(&all_values);
    let mut figures = Vec::new();
    for (mode, _) in selected {
        let traces = &mode.figure_context["group_delay"][channel];
        let mut trace_values = Vec::new();
        for (key, name, color, width) in [
            ("before", "Before EQ", "rgba(200, 200, 200, 0.6)", 1.5),
            ("after", mode_label(&mode.name), mode_color(&mode.name), 2.0),
        ] {
            if let Some(curve) = traces.get(key).filter(|curve| valid_curve(curve)) {
                trace_values.push(series(name, curve, color, width, "solid"));
            }
        }
        figures.push(json!({
            "title":format!("{channel}: Group Delay Before / After EQ — {}",mode_label(&mode.name)),
            "x":axis("Frequency (Hz)","log",Some(20.0),Some(20_000.0)),
            "y":axis("Group Delay (ms)","linear",min,max),"tab":tab,"series":trace_values
        }));
    }
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&json!({"figures":figures}))
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
    status.push(json!({"section":"comparison_group_delay","channel":channel,"status":"available","reason":"canonical group-delay traces were supplied"}));
}

pub(super) fn append_ir_figures(
    channel: &str,
    tab: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    sections: &mut Vec<Value>,
) {
    let has_ir = selected
        .iter()
        .any(|(_, curves)| curves.pre_ir.is_some() || curves.post_ir.is_some());
    if !has_ir {
        return;
    }
    let mut figures = Vec::new();
    for (mode, curves) in selected {
        let mut traces = Vec::new();
        for (ir, label, color) in [
            (
                curves.pre_ir.as_ref(),
                "Before EQ",
                "rgba(200, 200, 200, 0.6)",
            ),
            (
                curves.post_ir.as_ref(),
                mode_label(&mode.name),
                mode_color(&mode.name),
            ),
        ] {
            if let Some(ir) = ir {
                let (times, amplitudes) =
                    crate::plot_sampling::display_samples(&ir["time_ms"], &ir["amplitude"]);
                traces.push(json!({"name":label,"x":times,"y":amplitudes,"color":color,"width":1.0,"dash":"solid"}));
            }
        }
        figures.push(json!({"title":format!("{channel}: Impulse Response Before / After EQ — {}",mode_label(&mode.name)),"x":axis("Time (ms)","linear",Some(0.0),Some(100.0)),"y":axis("Amplitude","linear",Some(-1.1),Some(1.1)),"tab":tab,"series":traces}));
    }
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&json!({"figures":figures}))
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
}

pub(super) fn append_mode_details(
    channel: &str,
    tab: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    target: Option<&Value>,
    sections: &mut Vec<Value>,
) {
    let mut all = Vec::new();
    for (_, curves) in selected {
        all.extend(
            curves
                .initial
                .iter()
                .chain(curves.final_curve.iter())
                .cloned(),
        );
    }
    if let Some(target) = target {
        all.push(target.clone());
    }
    let (min, max) = crate::report_data::compute_y_range(&Value::Array(all));
    let mut figures = Vec::new();
    for (mode, curves) in selected {
        let mut traces = Vec::new();
        for (curve, name, color, width) in [
            (
                curves.initial.as_ref(),
                "Before EQ",
                "rgba(200, 200, 200, 0.6)",
                1.5,
            ),
            (
                curves.final_curve.as_ref(),
                mode_label(&mode.name),
                mode_color(&mode.name),
                2.0,
            ),
            (target, "Target", "rgba(40, 40, 40, 0.9)", 1.5),
        ] {
            if let Some(curve) = curve {
                let curve = if name == "Target" {
                    curve.clone()
                } else {
                    crate::acoustic_curves::smooth_curve(curve, DEFAULT_SMOOTHING_OCTAVES)
                        .unwrap_or_else(|| curve.clone())
                };
                traces.push(series(
                    name,
                    &curve,
                    color,
                    width,
                    if name == "Target" { "dot" } else { "solid" },
                ));
            }
        }
        figures.push(json!({"title":format!("{}: {channel} Per-Mode Detail",mode_label(&mode.name)),"x":axis("Frequency (Hz)","log",Some(20.0),Some(20_000.0)),"y":axis("SPL (dB)","linear",Some(min),Some(max)),"tab":tab,"series":traces}));
    }
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&json!({"figures":figures}))
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
}

pub(super) fn append_eq_figure(
    channel: &str,
    tab: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    sections: &mut Vec<Value>,
) {
    let mut traces = Vec::new();
    for (mode, curves) in selected {
        let curve = curves.eq_response.as_ref().or_else(|| {
            mode.figure_context["eq_response"][channel]
                .as_object()
                .map(|_| &mode.figure_context["eq_response"][channel])
        });
        if let Some(curve) = curve.filter(|curve| valid_curve(curve)) {
            traces.push(series(
                mode_label(&mode.name),
                curve,
                mode_color(&mode.name),
                2.0,
                "solid",
            ));
        }
    }
    if traces.is_empty() {
        return;
    }
    let mut series = traces;
    series.push(json!({"name":"0 dB","x":[20.000000000000004,20000.000000000004],"y":[0.0,0.0],"color":"rgba(150, 150, 150, 0.5)","width":1.0,"dash":"dash"}));
    let figure = json!({"figures":[{"title":format!("EQ Response Comparison: {channel}"),"x":axis("Frequency (Hz)","log",Some(20.0),Some(20_000.0)),"y":axis("Gain (dB)","linear",Some(-15.0),Some(15.0)),"tab":tab,"series":series}]});
    sections.extend(
        crate::comparison_figures::comparison_figure_sections(&figure)
            .as_array()
            .cloned()
            .unwrap_or_default(),
    );
}

pub(super) fn append_epa_table(
    channel: &str,
    selected: &[(&ModeInput, ChannelCurves)],
    sections: &mut Vec<Value>,
) -> Result<(), String> {
    let entries = selected.iter().filter_map(|(mode, _)| {
        let epa = &mode.prepared.graph["metadata"]["epa_per_channel"][channel];
        if epa.is_null() || (epa["pre"].is_null() && epa["post"].is_null()) { return None; }
        Some(json!({"mode_label":mode_label(&mode.name),"pre":epa.get("pre").cloned().unwrap_or_else(|| json!({})) ,"post":epa.get("post").cloned().unwrap_or_else(|| json!({}))}))
    }).collect::<Vec<_>>();
    if entries.is_empty() {
        return Ok(());
    }
    let table =
        crate::comparison_tables::epa_comparison_tables(&json!({"channels":{channel:entries}}))?;
    push_html_section(
        sections,
        table[channel].as_str().unwrap_or_default(),
        false,
        Some(channel),
    );
    Ok(())
}
