
use super::helpers::capture_view_bindings_verified;
use super::helpers::combined_overview;
use super::helpers::push_figure;
use super::helpers::unavailable_capture_view;
use crate::PreparedReportData;
use crate::report_dataset::ReportDatasetOptions;
use serde_json::{Map, Value, json};

/// Builds global report sections from prepared graph and host evidence.
///
/// The result has `status_sections`, `global_groups`, `relative_levels_html`,
/// `modes_html`, and structured `preparation_status` fields.
///
/// # Errors
/// Returns an error for invalid prepared data, options, or required evidence shapes.
pub fn build_global_report_sections(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<Value, String> {
    let mut global = build_global_document_sections(prepared, options)?;
    if let Some(groups) = global["global_groups"].as_object_mut() {
        for group in groups.values_mut().filter_map(Value::as_array_mut) {
            for section in group {
                crate::report_document::project_section(section)?;
            }
        }
    }
    if let Some(sections) = global["status_sections"].as_array_mut() {
        for section in sections {
            crate::report_document::project_section(section)?;
        }
    }
    if let Some(shared) = global["shared_sections"].as_object_mut() {
        crate::report_sections::project_shared_sections(shared)?;
    }
    let object = global.as_object_mut().expect("global document object");
    for (key, html_key) in [
        ("relative_levels", "relative_levels_html"),
        ("modes", "modes_html"),
    ] {
        let section = object.shift_remove(key).unwrap_or_default();
        object.insert(
            html_key.into(),
            json!(crate::report_document::section_fragment(section)?),
        );
    }
    Ok(global)
}

pub(crate) fn build_global_document_sections(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<Value, String> {
    prepared.validate()?;
    options.validate()?;
    let graph = &prepared.graph;
    let mut groups = Map::new();
    for role in [
        "why",
        "overview",
        "speakers",
        "timing",
        "symmetric",
        "time_domain",
        "epa",
    ] {
        groups.insert(role.to_string(), Value::Array(Vec::new()));
    }
    let mut preparation_status = Vec::new();
    let shared = crate::report_sections::build_shared_document_sections(graph);
    let mut status_sections = Vec::new();

    let binding = crate::report_dataset::binding_evidence(prepared, options)?;
    if let Some(field) = &options.field_verification {
        let (summary, figures, availability) = crate::field_verification::sections(field, prepared);
        status_sections.push(summary);
        for figure in figures {
            push_figure(&mut groups, "overview", figure);
        }
        preparation_status.push(availability);
    }
    let playback = crate::evidence_sections::playback_notices(&json!({
        "metadata": graph.get("metadata").unwrap_or(&Value::Null),
        "binding_verified": binding["verified"],
        "binding_reason": binding["reason"],
    }));
    status_sections.push(json!({"kind":"playback_notices","notices":playback}));
    if options.payload_binding.is_none() {
        preparation_status.push(json!({
            "section":"playback_status",
            "status":"unavailable",
            "reason":"canonical payload-binding evidence was not supplied"
        }));
    }
    if prepared.target_snapshot["state"] != "available" {
        preparation_status.push(json!({
            "section":"target_overlay",
            "status":prepared.target_snapshot["state"],
            "reason":prepared.target_snapshot["error"].as_str().unwrap_or("no available target snapshot was supplied")
        }));
    }

    let global_evidence = crate::evidence_sections::global_document_evidence(graph, "", &binding);
    push_figure(
        &mut groups,
        "why",
        global_evidence["correction_explanation_html"].clone(),
    );
    push_figure(
        &mut groups,
        "why",
        global_evidence["acceptance_views_html"].clone(),
    );
    push_figure(
        &mut groups,
        "why",
        global_evidence["waveform_status_html"].clone(),
    );
    push_figure(
        &mut groups,
        "time_domain",
        global_evidence["capture_reflections_html"].clone(),
    );
    push_figure(
        &mut groups,
        "time_domain",
        global_evidence["capture_clock_qa_html"].clone(),
    );

    if let Some(mixed_phase) =
        crate::evidence_sections::mixed_phase_block(&graph["metadata"], &graph["channels"])
    {
        push_figure(
            &mut groups,
            "why",
            crate::report_document::diagnostic_section(vec![mixed_phase]),
        );
    }
    push_figure(
        &mut groups,
        "overview",
        crate::report_document::diagnostic_section(vec![crate::acoustic_summary::results_summary(
            graph,
        )]),
    );
    let combined = combined_overview(prepared, options, &mut preparation_status)?;
    for figure in combined.as_array().into_iter().flatten() {
        push_figure(&mut groups, "overview", figure.clone());
    }
    push_figure(&mut groups, "overview", shared["gain_summary_html"].clone());
    push_figure(
        &mut groups,
        "overview",
        shared["crossover_config_html"].clone(),
    );
    let bass = graph["metadata"]["bass_management"]
        .as_object()
        .is_some_and(|value| !value.is_empty());
    if bass {
        for key in [
            "bass_management_summary_html",
            "bass_management_groups_table_html",
            "bass_management_sub_outputs_table_html",
        ] {
            if let Some(section) = shared.get(key) {
                push_figure(&mut groups, "overview", section.clone());
            }
        }
        for builder in ["routing", "headroom"] {
            let figure = match builder {
                "routing" => crate::bass_figures::routing_figure(graph, None),
                _ => crate::bass_figures::headroom_figure(graph, None),
            };
            if let Some(figure) = figure {
                push_figure(&mut groups, "overview", figure);
            }
        }
    }

    let levels = crate::acoustic_curves::level_compensation(&graph["channels"]);
    let relative_levels = crate::acoustic_curves::level_table(&levels)
        .map(|table| crate::report_document::diagnostic_section(vec![table]));
    let (t60, room_table) = crate::acoustic_t60::t60_document_data(graph);
    if let Some(rows) = t60
        .get("room_rows")
        .filter(|value| value.is_array() && !value.as_array().unwrap().is_empty())
    {
        if let Some(table) = room_table {
            push_figure(
                &mut groups,
                "time_domain",
                crate::report_document::diagnostic_section(vec![table]),
            );
        }
        let figure = crate::temporal_figures::build_temporal_figure(
            "create_t60_octaves_figure",
            &json!({
                "label":"Room mean",
                "rows": rows,
                "itu_reference": t60.get("reference").unwrap_or(&Value::Null),
            }),
        )?;
        push_figure(&mut groups, "time_domain", figure);
        let counts = rows
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| {
                Some(format!(
                    "{} Hz: {}",
                    row["centre_hz"].as_u64()?,
                    row["speaker_count"].as_u64()?
                ))
            })
            .collect::<Vec<_>>()
            .join(", ");
        push_figure(
            &mut groups,
            "time_domain",
            crate::report_document::caption_section(
                format!("Room T60 contributing speakers by octave: {counts}"),
                false,
            ),
        );
        push_figure(
            &mut groups,
            "time_domain",
            crate::report_document::diagnostic_section(vec![crate::acoustic_t60::t60_reference(
                &t60["reference"],
            )]),
        );
    }

    let tof = shared
        .get("time_of_flight_html")
        .cloned()
        .unwrap_or(Value::Null);
    push_figure(&mut groups, "timing", tof);
    // Reuse the report's stable channel-tab order so global and channel views
    // traverse the same prepared entries. This deliberately avoids relying on
    // JSON object insertion order, which is not retained by PreparedReportData.
    let mut channel_names = Vec::new();
    for entry in crate::report_data::display_channel_entries(graph)
        .as_array()
        .into_iter()
        .flatten()
    {
        let Some(name) = entry["channel"].as_str() else {
            continue;
        };
        if !channel_names.iter().any(|existing| existing == name) {
            channel_names.push(name.to_owned());
        }
    }
    let pair_groups = crate::symmetric_pairs::symmetric_groups(&channel_names);
    let pairs = &pair_groups[0];
    let unpaired = &pair_groups[1];
    if !pairs.as_array().is_none_or(Vec::is_empty) || !unpaired.as_array().is_none_or(Vec::is_empty)
    {
        let mut summary = vec!["Rust aligns final curves within their shared frequency range. The absolute sum assumes equal phase; it is an upper bound, not a prediction of interference from simultaneous playback. The complex sum is the coherent pressure sum from measured phase; the sum difference between them is the cancellation loss.".to_owned()];
        if let Some(unpaired) = unpaired.as_array().filter(|channels| !channels.is_empty()) {
            let names = unpaired
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            summary.push(format!("Unpaired channels (not summed): {names}"));
        }
        push_figure(
            &mut groups,
            "symmetric",
            crate::report_document::paragraph_section(&summary),
        );
        for pair in pairs.as_array().into_iter().flatten() {
            let Some(label) = pair[0].as_str() else {
                continue;
            };
            let Some(combo) = prepared
                .symmetric_pairs
                .as_ref()
                .and_then(|value| value.get(label))
            else {
                let mut note = crate::report_document::paragraph_section(&[format!(
                    "Symmetric pair {label}: no Rust pair export in this output bundle. Regenerate with the updated RoomEQ exporter."
                )]);
                note["tab"] = json!(label);
                push_figure(&mut groups, "symmetric", note);
                continue;
            };
            let members = pair[1]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>();
            let complex_sum = combo
                .get("complex_spl")
                .filter(|value| !value.is_null())
                .cloned();
            let figure = crate::temporal_figures::build_temporal_figure(
                "create_symmetric_pair_figure",
                &json!({
                    "label":label,
                    "freq":combo["freq"],
                    "abs_spl":combo["sum_spl"],
                    "complex_spl":complex_sum,
                    "tab":label,
                }),
            )?;
            if figure.is_null() {
                preparation_status.push(json!({
                    "section":"symmetric_pair",
                    "label":label,
                    "status":"unavailable",
                    "reason":"the saved pair export lacks a finite aligned magnitude sum"
                }));
            } else {
                push_figure(&mut groups, "symmetric", figure);
            }
            if complex_sum.is_none() {
                let names = if members.len() == 2 {
                    format!("{} and {}", members[0], members[1])
                } else {
                    "both paired channels".to_owned()
                };
                let mut note = crate::report_document::caption_section(
                    format!(
                        "Symmetric pair {label}: complex sum unavailable without finite measured phase on both {names} final curves; showing the absolute (magnitude) sum only."
                    ),
                    false,
                );
                note["tab"] = json!(label);
                push_figure(&mut groups, "symmetric", note);
                preparation_status.push(json!({
                    "section":"symmetric_complex_sum",
                    "label":label,
                    "status":"unavailable",
                    "reason":format!("prepared measured-phase sum is unavailable for {names}")
                }));
            }
        }
    }

    let flow = shared
        .get("signal_flow_sections")
        .cloned()
        .unwrap_or_else(|| json!([]));
    groups.insert("flow".to_string(), flow);

    let mut capture_view = Value::Null;
    if let Some(capture) = &options.capture_verification {
        if binding["verified"] != true {
            let reason = binding["reason"]
                .as_str()
                .unwrap_or("payload binding is unavailable");
            capture_view = unavailable_capture_view(format!(
                "saved optimization graph binding is invalid: {reason}"
            ));
            preparation_status.push(json!({
                "section":"capture_views",
                "status":"unavailable",
                "reason":"capture verification cannot be displayed without a verified frozen payload binding"
            }));
        } else if capture["graph_id"] != binding["graph_identity"] {
            capture_view = unavailable_capture_view(
                "verification candidate graph does not match the saved optimization graph".into(),
            );
            preparation_status.push(json!({
                "section":"capture_views",
                "status":"unavailable",
                "reason":"verification candidate graph does not match the verified saved optimization graph"
            }));
        } else if let Some(view_bindings) = &options.capture_view_bindings {
            let (section, rendered_available) =
                crate::evidence_sections::capture_views_section(capture, view_bindings);
            let bindings_verified = capture_view_bindings_verified(capture, view_bindings);
            capture_view = section;
            preparation_status.push(json!({
                "section":"capture_views",
                "status":if bindings_verified && rendered_available { "available" } else { "unavailable" },
                "reason":if bindings_verified && rendered_available {
                    "capture report and per-view payload bindings match the saved optimization graph"
                } else {
                    "one or more capture views lack valid matching payload bindings or renderable evidence"
                }
            }));
        } else {
            capture_view = unavailable_capture_view(
                "capture-view payload verification is unavailable.".into(),
            );
            preparation_status.push(json!({
                "section":"capture_views",
                "status":"unavailable",
                "reason":"capture-view payload verification is unavailable"
            }));
        }
    } else {
        preparation_status.push(json!({
            "section":"capture_acceptance",
            "status":"unavailable",
            "reason":"capture verification evidence was not supplied"
        }));
    }
    push_figure(&mut groups, "why", capture_view);
    let modes = global_evidence
        .get("modes_summary_html")
        .cloned()
        .unwrap_or_default();
    if graph["channels"].as_object().is_some_and(|channels| {
        channels.values().any(|channel| {
            channel.get("waterfall").is_some()
                || channel.get("resonance_decays").is_some()
                || channel["drivers"].as_array().is_some_and(|drivers| {
                    drivers.iter().any(|driver| {
                        let acoustic = &driver["measured_acoustics"];
                        acoustic.get("waterfall").is_some()
                            || acoustic.get("resonance_decays").is_some()
                    })
                })
        })
    }) {
        let rendered = !modes.is_null();
        preparation_status.push(json!({
            "section":"modes_summary",
            "status":if rendered { "available" } else { "unavailable" },
            "reason":if rendered {
                "saved waterfall/resonance data was rendered by the shared report owner"
            } else {
                "saved waterfall/resonance fields did not produce a valid resonance summary"
            }
        }));
    }
    let captured_arrival_evidence = graph["metadata"]["effective_config"]["speakers"]
        .as_object()
        .is_some_and(|speakers| {
            speakers
                .values()
                .any(|speaker| speaker["provenance"]["capture"]["reflection_report"].is_object())
        });
    if captured_arrival_evidence {
        let rendered = !global_evidence["capture_reflections_html"].is_null();
        preparation_status.push(json!({
            "section":"capture_reflections",
            "status":if rendered { "available" } else { "unavailable" },
            "reason":if rendered {
                "serialized captured-arrival evidence was rendered by the shared report owner"
            } else {
                "captured-arrival evidence did not produce a report section"
            }
        }));
    }

    Ok(json!({
        "title":"Room EQ",
        "status_sections":status_sections,
        "global_groups":groups,
        "relative_levels":relative_levels,
        "modes":modes,
        "preparation_status":preparation_status,
        "shared_sections":shared,
        "provenance":crate::report_provenance::report_provenance(
            options.header_provenance.as_ref().or(prepared.provenance.as_ref()).unwrap_or(&Value::Null)
        ),
    }))
}
