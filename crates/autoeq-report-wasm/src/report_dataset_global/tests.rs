use super::{build::build_global_report_sections, helpers::capture_view_bindings_verified};
use crate::PreparedReportData;
use crate::report_dataset::ReportDatasetOptions;
use serde_json::json;

#[test]
fn saved_absolute_pair_sum_reaches_symmetric_figure_builder() {
    let prepared = PreparedReportData::new(
        json!({"channels":{"L":{},"R":{}},"metadata":{}}),
        None,
        None,
        Some(json!({"L+R":{"freq":[100.0,1000.0],"sum_spl":[86.0,87.0],"diff_spl":[null,null]}})),
        json!({"schema_version":1,"state":"not_configured","target":null}),
        None,
    )
    .unwrap();

    let result = build_global_report_sections(&prepared, &ReportDatasetOptions::default()).unwrap();
    let sections = result["global_groups"]["symmetric"].as_array().unwrap();
    assert!(sections.iter().any(|section| {
        section["kind"] == "figure"
            && section["figure"]["title"]
                .as_str()
                .is_some_and(|title| title.starts_with("Symmetric pair: L+R (absolute sum only"))
            && section["figure"]["series"][0]["y"] == json!([86.0, 87.0])
    }));
    assert!(sections.iter().any(|section| {
        section["kind"] == "html"
            && section["html"].as_str().is_some_and(|html| {
                html.contains("complex sum unavailable without finite measured phase")
            })
    }));
}

#[test]
fn prepared_measured_phase_sum_reaches_the_symmetric_figure() {
    let prepared = PreparedReportData::new(
            json!({
                "channels":{
                    "L":{"final_curve":{"freq":[100.0,1000.0],"spl":[80.0,80.0],"phase":[0.0,0.0]}},
                    "R":{"final_curve":{"freq":[100.0,1000.0],"spl":[80.0,80.0],"phase":[0.0,0.0]}}
                },
                "metadata":{}
            }),
            None,
            None,
            Some(json!({"L+R":{"freq":[100.0,1000.0],"sum_spl":[86.0,86.0],"diff_spl":[null,null],"complex_spl":[86.02059991327963,86.02059991327963]}})),
            json!({"schema_version":1,"state":"not_configured","target":null}),
            None,
        )
        .unwrap();

    let result = build_global_report_sections(&prepared, &ReportDatasetOptions::default()).unwrap();
    let figure = result["global_groups"]["symmetric"]
        .as_array()
        .unwrap()
        .iter()
        .find(|section| section["kind"] == "figure")
        .unwrap();
    let series = figure["figure"]["series"].as_array().unwrap();
    assert_eq!(series.len(), 3);
    assert!(series[1]["name"] == "L+R complex sum");
    assert_eq!(
        series[1]["y"],
        json!([86.02059991327963, 86.02059991327963])
    );
    assert!(
        !result["preparation_status"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| { entry["section"] == "symmetric_complex_sum" })
    );
}

#[test]
fn native_replay_is_authoritative_and_binding_options_fail_closed() {
    let prepared = PreparedReportData::new(
            json!({"channels":{"L":{"initial_curve":{"freq":[20.0],"spl":[70.0]},"final_curve":{"freq":[20.0],"spl":[99.0]}}}}),
            None,
            None,
            None,
            json!({"schema_version":1,"state":"not_configured","target":null}),
            Some(crate::PreparedReplay {
                sample_rate_hz: Some(48_000),
                context: serde_json::Map::from_iter([("routed_sources".into(), json!({
                    "L":{"status":"unavailable","reason":"required phase missing"}
                }))]),
            }),
        ).unwrap();
    let options = ReportDatasetOptions {
        payload_binding: Some(json!({"verified":false,"reason":"hash mismatch"})),
        ..ReportDatasetOptions::default()
    };
    let output = build_global_report_sections(&prepared, &options).unwrap();
    assert_eq!(output["status_sections"][0]["kind"], "html");
    assert!(
        output["preparation_status"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| {
                entry["section"] == "corrected_routed_response"
                    && entry["reason"] == "required phase missing"
            })
    );
    assert!(
        output["global_groups"]["overview"]
            .as_array()
            .unwrap()
            .iter()
            .all(|section| {
                !section["figure"]["series"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|series| series["y"] == json!([99.0]))
            })
    );
}

#[test]
fn loaded_target_reports_unavailable_for_unshaped_lfe_route() {
    let graph = json!({
        "channels":{"LFE":{"initial_curve":{"freq":[40.0,80.0,160.0],"spl":[70.0,70.0,70.0]}}},
        "metadata":{"bass_management":{"routing_graph":{"routes":[{
            "source_channel":"LFE","route_kind":"lfe_lowpass_to_sub","low_pass_hz":80.0
        }]}}}
    });
    let prepared = PreparedReportData::new(
            graph,
            None,
            None,
            None,
            json!({"schema_version":1,"state":"available","target":{"freq":[20.0,20000.0],"spl":[75.0,75.0]}}),
            None,
        )
        .unwrap();
    let options = ReportDatasetOptions {
        route_crossover_db: Some(json!({})),
        route_crossover_status: Some(json!({
            "LFE":{"status":"unavailable","reason":"an explicit playback sample rate is required"}
        })),
        legacy_source_curves: Some(json!({
            "LFE":{"freq":[40.0,80.0,160.0],"spl":[70.0,70.0,70.0]}
        })),
        ..ReportDatasetOptions::default()
    };
    let result = build_global_report_sections(&prepared, &options).unwrap();
    assert!(
        result["preparation_status"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| {
                item["section"] == "target_overlay"
                    && item["channel"] == "LFE"
                    && item["status"] == "unavailable"
                    && item["reason"]
                        .as_str()
                        .unwrap()
                        .contains("playback sample rate")
            })
    );
    assert!(
        result["global_groups"]["overview"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|section| section["figure"]["series"].as_array().into_iter().flatten())
            .all(|series| series["name"] != "LFE target")
    );
}

#[test]
fn combined_overview_uses_native_eq_transfer_instead_of_stale_saved_curve() {
    let prepared = PreparedReportData::new(
        json!({"channels":{"L":{
            "initial_curve":{"freq":[20.0, 100.0],"spl":[70.0, 70.0]},
            "eq_response":{"freq":[20.0, 100.0],"spl":[99.0, 99.0]}
        }}}),
        None,
        None,
        None,
        json!({"schema_version":1,"state":"not_configured","target":null}),
        Some(crate::PreparedReplay {
            sample_rate_hz: Some(48_000),
            context: serde_json::Map::from_iter([(
                "channels".into(),
                json!({
                    "L":{"status":"available","transfer_curve":{
                        "freq":[20.0, 100.0],"spl":[-5.0, -5.0]
                    }}
                }),
            )]),
        }),
    )
    .unwrap();
    let output = build_global_report_sections(&prepared, &ReportDatasetOptions::default()).unwrap();
    let eq_series = output["global_groups"]["overview"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|section| section["figure"]["series"].as_array().into_iter().flatten())
        .filter(|series| {
            series["name"]
                .as_str()
                .is_some_and(|name| name.starts_with("EQ:"))
        })
        .collect::<Vec<_>>();
    assert_eq!(eq_series.len(), 1);
    assert_eq!(eq_series[0]["y"], json!([-5.0, -5.0]));
    assert!(
        !eq_series
            .iter()
            .any(|series| series["y"] == json!([99.0, 99.0]))
    );
}

#[test]
fn verified_payload_binding_requires_matching_graph_and_payload_digests() {
    let prepared = PreparedReportData::new(
        json!({"channels":{}}),
        Some(json!({"slim_graph_sha256":"loaded-digest"})),
        None,
        None,
        json!({"schema_version":1,"state":"not_configured","target":null}),
        None,
    )
    .unwrap();
    let options = |graph_digest: &str, payload_digest: &str| ReportDatasetOptions {
        payload_binding: Some(json!({
            "verified":true,
            "reason":"hash verified",
            "slim_graph_sha256":graph_digest,
            "graph_identity":"stable-graph-id",
            "canonical_payload_sha256":payload_digest
        })),
        ..ReportDatasetOptions::default()
    };
    let valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let matching =
        build_global_report_sections(&prepared, &options("loaded-digest", valid_sha)).unwrap();
    assert!(
        matching["status_sections"][0]["html"]
            .as_str()
            .unwrap()
            .contains("Delivered payload: verified")
    );
    let wrong_graph =
        build_global_report_sections(&prepared, &options("other-digest", valid_sha)).unwrap();
    assert!(
        wrong_graph["status_sections"][0]["html"]
            .as_str()
            .unwrap()
            .contains("Delivered payload: not verified")
    );
    let bad_payload =
        build_global_report_sections(&prepared, &options("loaded-digest", "not-a-sha256")).unwrap();
    assert!(
        bad_payload["status_sections"][0]["html"]
            .as_str()
            .unwrap()
            .contains("Delivered payload: not verified")
    );
}

#[test]
fn capture_view_status_requires_every_matching_verified_entry() {
    let report = json!({
        "graph_id":"graph-1",
        "comparisons":[{
            "source":"L", "seat":"seat-1",
            "capture_views_binding":{"algorithm":"sha256-json-typed-v1","graph_identity":"graph-1","sha256":"abc"},
            "capture_views":{"candidate_graph_id":"graph-1","source":"L","seat":"seat-1"}
        }]
    });
    let valid = json!({"graph_id":"graph-1","comparisons":[{
        "index":0,"verified":true,"source":"L","seat":"seat-1","payload_sha256":"abc"
    }]});
    assert!(capture_view_bindings_verified(&report, &valid));

    let unverified = json!({"graph_id":"graph-1","comparisons":[{
        "index":0,"verified":false,"source":"L","seat":"seat-1","payload_sha256":"abc"
    }]});
    assert!(!capture_view_bindings_verified(&report, &unverified));
    let wrong_digest = json!({"graph_id":"graph-1","comparisons":[{
        "index":0,"verified":true,"source":"L","seat":"seat-1","payload_sha256":"changed"
    }]});
    assert!(!capture_view_bindings_verified(&report, &wrong_digest));
}
