use super::build::build_dataset_channel_blocks;
use crate::report_dataset::ReportDatasetOptions;
use crate::{PreparedReplay, PreparedReportData};
use serde_json::{Map, Value, json};

fn prepared(graph: Value, replay: Value) -> PreparedReportData {
    let replay: PreparedReplay = serde_json::from_value(replay).unwrap();
    PreparedReportData::new(
        graph,
        None,
        None,
        None,
        json!({"schema_version":1,"state":"not_configured","target":null}),
        Some(replay),
    )
    .unwrap()
}

fn graph() -> Value {
    json!({"channels":{"Sub":{
            "initial_curve":{"freq":[50.0,100.0,200.0],"spl":[70.0,71.0,72.0]},
            "plugins":[],
            "drivers":[
                {"index":2,"name":"unplottable","initial_curve":null},
                {"index":7,"name":"Driver Seven","initial_curve":{"freq":[20.0,50.0,100.0,200.0,500.0],"spl":[65.0,70.0,71.0,72.0,60.0]},"measured_band_hz":[50.0,200.0],"plugins":[]}
            ]
        }},"metadata":{"epa_per_channel":{}}})
}

fn figure_series(block: &Value) -> Vec<Value> {
    block["groups"]["speakers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|section| section["kind"] == "figure")
        .and_then(|section| section["figure"]["series"].as_array())
        .unwrap()
        .clone()
}

#[test]
fn driver_tab_uses_original_identity_not_filtered_display_index() {
    let data = prepared(
        graph(),
        json!({
            "sample_rate_hz":48000,
            "drivers":{"Sub":[
                {"index":7,"name":"Driver Seven","state":{"status":"available","curve":{"freq":[50.0,100.0,200.0],"spl":[68.0,69.0,70.0]}}}
            ]},
            "routed_sources":{}
        }),
    );
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["label"], "Driver Seven");
    let series = figure_series(&blocks[0]);
    assert!(series.iter().any(
            |series| series["name"] == "Before EQ" && series["y"] == json!([70.0, 71.0, 72.0])
        ));
    assert!(
        series
            .iter()
            .any(|series| series["name"] == "After EQ" && series["y"] == json!([68.0, 69.0, 70.0]))
    );
}

#[test]
fn serialized_early_late_evidence_reaches_temporal_figure_builder() {
    let curves = json!({
        "method":"incoherent_band_energy",
        "reference":"full_peak_band",
        "smoothing":"third_octave",
        "split_ms":20.0,
        "full":{"freq":[100.0,125.0],"spl":[0.0,-1.0]},
        "early":{"freq":[100.0,125.0],"spl":[-1.0,-2.0]},
        "late":{"freq":[100.0,125.0],"spl":[-7.0,-8.0]}
    });
    let prepared = PreparedReportData::new(
            json!({"channels":{"L":{"initial_curve":{"freq":[100.0,125.0],"spl":[0.0,-1.0]},"early_late_curves":curves}},"metadata":{}}),
            None,
            None,
            None,
            json!({"schema_version":1,"state":"not_configured","target":null}),
            None,
        ).unwrap();

    let blocks = build_dataset_channel_blocks(&prepared, &ReportDatasetOptions::default()).unwrap();
    let time_domain = &blocks[0]["groups"]["time_domain"];
    assert!(time_domain.as_array().unwrap().iter().any(|section| {
        section["kind"] == "figure"
            && section["figure"]["title"] == "L: early vs late band energy (20 ms split)"
    }));
}

#[test]
fn native_unavailable_driver_does_not_fall_back_to_saved_final_curve() {
    let mut source = graph();
    source["channels"]["Sub"]["drivers"][1]["final_curve"] =
        json!({"freq":[50.0,100.0,200.0],"spl":[99.0,99.0,99.0]});
    let data = prepared(
        source,
        json!({
            "sample_rate_hz":48000,
            "drivers":{"Sub":[
                {"index":7,"name":"Driver Seven","state":{"status":"unavailable","reason":"required route resource is absent"}}
            ]},
            "routed_sources":{}
        }),
    );
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    assert!(
        blocks[0]["groups"]["speakers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|section| {
                section["html"]
                    .as_str()
                    .is_some_and(|html| html.contains("required route resource is absent"))
            })
    );
    assert!(
        !figure_series(&blocks[0])
            .iter()
            .any(|series| series["name"] == "After EQ")
    );
}

#[test]
fn channel_block_exposes_unavailable_lfe_target_shaping() {
    let mut source = graph();
    source["metadata"]["bass_management"]["routing_graph"]["routes"] = json!([{
        "source_channel":"Sub","route_kind":"lfe_lowpass_to_sub","low_pass_hz":80.0
    }]);
    let replay: PreparedReplay = serde_json::from_value(json!({
            "sample_rate_hz":null,
            "drivers":{"Sub":[
                {"index":7,"name":"Driver Seven","state":{"status":"unavailable","reason":"driver replay unavailable"}}
            ]},
            "routed_sources":{"Sub":{"status":"available","curve":{"freq":[50.0,100.0,200.0],"spl":[70.0,71.0,72.0]}}}
        }))
        .unwrap();
    let prepared = PreparedReportData::new(
            source,
            None,
            None,
            None,
            json!({"schema_version":1,"state":"available","target":{"freq":[20.0,20000.0],"spl":[75.0,75.0]}}),
            Some(replay),
        )
        .unwrap();
    let options = ReportDatasetOptions {
        route_crossover_db: Some(json!({})),
        route_crossover_status: Some(json!({})),
        ..ReportDatasetOptions::default()
    };
    let blocks = build_dataset_channel_blocks(&prepared, &options).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(
        blocks[0]["preparation_status"][0]["section"],
        "target_overlay"
    );
    assert_eq!(blocks[0]["preparation_status"][0]["channel"], "Sub");
    assert_eq!(blocks[0]["preparation_status"][0]["status"], "unavailable");
    assert!(
        blocks[0]["groups"]["speakers"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|section| section["figure"]["series"].as_array())
            .flatten()
            .all(|series| series["name"] != "Sub target")
    );
}

#[test]
fn ambiguous_driver_identity_and_missing_identity_fail_closed() {
    let mut replay = Map::new();
    replay.insert("sample_rate_hz".into(), json!(48000));
    replay.insert("drivers".into(), json!({"Sub":[
            {"index":7,"name":"Driver Seven","state":{"status":"available","curve":{"freq":[50.0,100.0],"spl":[90.0,90.0]}}},
            {"index":7,"name":"Driver Seven","state":{"status":"available","curve":{"freq":[50.0,100.0],"spl":[80.0,80.0]}}}
        ]}));
    replay.insert("routed_sources".into(), json!({}));
    let data = prepared(graph(), Value::Object(replay));
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    assert!(
        !figure_series(&blocks[0])
            .iter()
            .any(|series| series["name"] == "After EQ")
    );

    let mut source = graph();
    source["channels"]["Sub"]["drivers"][1]
        .as_object_mut()
        .unwrap()
        .remove("index");
    source["channels"]["Sub"]["drivers"][1]
        .as_object_mut()
        .unwrap()
        .remove("name");
    let data = prepared(
        source,
        json!({"sample_rate_hz":48000,"drivers":{"Sub":[
                {"index":7,"name":"Driver Seven","state":{"status":"available","curve":{"freq":[50.0,100.0],"spl":[90.0,90.0]}}}
            ]},"routed_sources":{}}),
    );
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    assert!(
        !figure_series(&blocks[0])
            .iter()
            .any(|series| series["name"] == "After EQ")
    );
}

#[test]
fn channel_baseline_and_routed_response_are_taken_from_native_preparation() {
    // Driver tabs remain authoritative for multi-driver channels; channel-level
    // baseline routing is exercised by a channel without plottable drivers.
    let mut source = graph();
    source["channels"]["Sub"]["drivers"] =
        json!([{"index":3,"name":"unmeasured","initial_curve":null}]);
    let data = prepared(
        source,
        json!({
            "sample_rate_hz":48000,
            "channel_baselines":{"Sub":{"status":"available","summation":"single_driver","curve":{"freq":[50.0,100.0,200.0],"spl":[60.0,61.0,62.0]}}},
            "routed_sources":{"Sub":{"status":"available","curve":{"freq":[50.0,100.0,200.0],"spl":[55.0,56.0,57.0]}}}
        }),
    );
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    let series = figure_series(&blocks[0]);
    assert!(series.iter().any(
            |series| series["name"] == "Before EQ" && series["y"] == json!([60.0, 61.0, 62.0])
        ));
    assert!(
        series
            .iter()
            .any(|series| series["name"] == "After EQ" && series["y"] == json!([55.0, 56.0, 57.0]))
    );
    assert!(
        blocks[0]["groups"]["speakers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|section| {
                section["html"].as_str().is_some_and(|html| {
                    html.contains("Baseline uses the single available measured driver.")
                })
            })
    );
}

#[test]
fn available_file_target_uses_measured_baseline_when_corrected_curve_is_missing() {
    let source = json!({"channels":{"L":{
            "initial_curve":{"freq":[50.0,100.0,200.0],"spl":[70.0,71.0,72.0]},
            "plugins":[]
        }},"metadata":{"effective_config":{"optimizer":{"min_freq":50.0,"max_freq":200.0}}}});
    let mut data = prepared(
        source,
        json!({
            "sample_rate_hz":48000,
            "channels":{"L":{"status":"unavailable","reason":"no prepared corrected response"}},
            "routed_sources":{"L":{"status":"unavailable","reason":"no prepared corrected response"}}
        }),
    );
    data.target_snapshot = json!({
        "schema_version":1,
        "state":"available",
        "target":{"freq":[50.0,100.0,200.0],"spl":[75.0,76.0,77.0]}
    });

    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    let series = figure_series(&blocks[0]);
    assert!(
        series
            .iter()
            .any(|item| { item["name"] == "Before EQ" && item["y"] == json!([70.0, 71.0, 72.0]) })
    );
    assert!(series.iter().any(|item| item["name"] == "Target"));
    assert!(!series.iter().any(|item| item["name"] == "After EQ"));
    assert!(
        blocks[0]["groups"]["speakers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|section| section["html"]
                .as_str()
                .is_some_and(|html| { html.contains("no prepared corrected response") }))
    );
}

#[test]
fn native_channel_eq_preview_uses_prepared_transfer_not_saved_curve() {
    let source = json!({"channels":{"L":{
        "initial_curve":{"freq":[50.0,100.0,200.0],"spl":[70.0,71.0,72.0]},
        "eq_response":{"freq":[50.0,100.0,200.0],"spl":[99.0,99.0,99.0]},
        "plugins":[]
    }}});
    let available = prepared(
        source.clone(),
        json!({
            "sample_rate_hz":48000,
            "channels":{"L":{"status":"available","transfer_curve":{"freq":[50.0,100.0,200.0],"spl":[-5.0,-4.0,-3.0]}}},
            "routed_sources":{"L":{"status":"available","curve":{"freq":[50.0,100.0,200.0],"spl":[65.0,67.0,69.0]}}}
        }),
    );
    let blocks =
        build_dataset_channel_blocks(&available, &ReportDatasetOptions::default()).unwrap();
    let series = figure_series(&blocks[0]);
    assert!(
        series
            .iter()
            .any(|item| item["y"] == json!([-5.0, -4.0, -3.0]))
    );
    assert!(
        !series
            .iter()
            .any(|item| item["y"] == json!([99.0, 99.0, 99.0]))
    );

    let unavailable = prepared(
        source,
        json!({
            "sample_rate_hz":48000,
            "channels":{"L":{"status":"unavailable","reason":"no canonical transfer was prepared"}},
            "routed_sources":{"L":{"status":"unavailable","reason":"no routed source was prepared"}}
        }),
    );
    let blocks =
        build_dataset_channel_blocks(&unavailable, &ReportDatasetOptions::default()).unwrap();
    assert!(
        !figure_series(&blocks[0])
            .iter()
            .any(|item| item["y"] == json!([99.0, 99.0, 99.0]))
    );
}

#[test]
fn native_available_driver_replay_uses_prepared_curve_and_keeps_measured_ir() {
    let mut source = graph();
    let driver = &mut source["channels"]["Sub"]["drivers"][1];
    driver["final_curve"] = json!({"freq":[50.0,100.0,200.0],"spl":[99.0,99.0,99.0]});
    driver["sample_rate_hz"] = json!(48000);
    driver["pre_ir"] = json!({"time_ms":[0.0,1.0,2.0,3.0],"amplitude":[0.0,1.0,0.5,0.0]});
    driver["post_ir"] = json!({"time_ms":[0.0,1.0,2.0,3.0],"amplitude":[0.0,0.8,0.4,0.0]});
    let data = prepared(
        source,
        json!({
            "sample_rate_hz":48000,
            "drivers":{"Sub":[
                {"index":7,"name":"Driver Seven","state":{"status":"available","curve":{"freq":[50.0,100.0,200.0],"spl":[62.0,63.0,64.0]}}}
            ]},
            "routed_sources":{}
        }),
    );
    let blocks = build_dataset_channel_blocks(&data, &ReportDatasetOptions::default()).unwrap();
    assert_eq!(blocks.len(), 1);
    let block = &blocks[0];
    assert_eq!(block["label"], "Driver Seven");
    let series = figure_series(block);
    assert!(
        series
            .iter()
            .any(|item| { item["name"] == "After EQ" && item["y"] == json!([62.0, 63.0, 64.0]) })
    );
    assert!(
        !series
            .iter()
            .any(|item| item["y"] == json!([99.0, 99.0, 99.0]))
    );
    let time_sections = block["groups"]["time_domain"].as_array().unwrap();
    assert!(time_sections.iter().any(|section| {
        section["kind"] == "html"
            && section["html"].as_str().is_some_and(|html| {
                html.contains("Independent measured driver IR") && html.contains("48000.0 Hz")
            })
    }));
    let ir = time_sections
        .iter()
        .find(|section| section["kind"] == "figure")
        .expect("driver metadata IR should produce a temporal figure");
    let ir_series = ir["figure"]["series"].as_array().unwrap();
    assert!(ir_series.iter().any(|item| item["name"] == "Before EQ"));
    assert!(ir_series.iter().any(|item| item["name"] == "After EQ"));
}
