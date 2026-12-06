use autoeq_report_wasm::target_overlay::{
    align_target_to_curve, build_target_overlay_curves, global_target_offset_for_pair,
    interpolate_log_space, shift_target_to_reference_band_mean,
};
use serde_json::json;

#[test]
fn stereo_target_overlay_aligns_each_channel_on_its_own_frequency_grid() {
    let target = json!({"freq": [100.0, 1000.0, 10000.0], "spl": [0.0, 10.0, 20.0]});
    let data = json!({"channels": {"L": {"target_curve": target}, "R": {"target_curve": target}}});
    let references = json!({
        "L": {"freq": [100.0, 1000.0], "spl": [70.0, 80.0]},
        "R": {"freq": [1000.0, 10000.0], "spl": [80.0, 90.0]}
    });

    let overlays = build_target_overlay_curves(&data, &references, None, None);
    assert_eq!(overlays["L"]["spl"], json!([70.0, 80.0]));
    assert_eq!(overlays["R"]["spl"], json!([80.0, 90.0]));
}

#[test]
fn display_and_offset_use_only_supported_reference_samples() {
    let target = json!({"freq": [100.0, 1000.0], "spl": [0.0, 10.0]});
    let left = json!({"freq": [20.0, 100.0, 1000.0, 10000.0], "spl": [0.0, 70.0, 80.0, 200.0]});
    let right = json!({"freq": [20.0, 100.0, 1000.0, 10000.0], "spl": [200.0, 70.0, 80.0, 0.0]});
    let data = json!({"channels": {"L": {"target_curve": target}, "R": {"target_curve": target}}});
    let references = json!({"L": left, "R": right});
    let overlays = build_target_overlay_curves(&data, &references, None, None);
    assert_eq!(
        overlays["L"],
        json!({"freq": [100.0, 1000.0], "spl": [70.0, 80.0]})
    );
    assert_eq!(overlays["R"], overlays["L"]);
    assert_eq!(
        align_target_to_curve(&target, &left, 20.0, 10000.0).unwrap(),
        overlays["L"]
    );
    assert_eq!(
        shift_target_to_reference_band_mean(&target, &left, 20.0, 10000.0).unwrap(),
        overlays["L"]
    );
    assert_eq!(
        interpolate_log_space(&target, &[20.0, 10000.0]).unwrap(),
        vec![0.0, 10.0]
    );
}

#[test]
fn unavailable_channel_does_not_bias_offset_and_no_overlap_is_omitted() {
    let target = json!({"freq": [100.0, 1000.0], "spl": [0.0, 10.0]});
    let left = json!({"freq": [100.0, 1000.0], "spl": [70.0, 80.0]});
    let outside = json!({"freq": [2000.0, 10000.0], "spl": [0.0, 0.0]});
    assert_eq!(
        global_target_offset_for_pair(Some(&left), Some(&outside), Some(&target), 20.0, 10000.0),
        Some(70.0)
    );
    assert_eq!(
        global_target_offset_for_pair(Some(&outside), Some(&outside), Some(&target), 20.0, 10000.0),
        None
    );
    let data = json!({"channels": {"L": {"target_curve": target}, "R": {"target_curve": target}}});
    let overlays =
        build_target_overlay_curves(&data, &json!({"L": left, "R": outside}), None, None);
    assert!(overlays.get("L").is_some());
    assert!(overlays.get("R").is_none());
}

#[test]
fn loaded_and_routed_targets_do_not_extend_beyond_their_knots() {
    let target = json!({"freq": [100.0, 1000.0], "spl": [0.0, 0.0]});
    let reference =
        json!({"LFE": {"freq": [20.0, 100.0, 1000.0, 10000.0], "spl": [70.0, 70.0, 70.0, 70.0]}});
    let plain =
        build_target_overlay_curves(&json!({"channels": {}}), &reference, Some(&target), None);
    assert_eq!(plain["LFE"]["freq"], json!([100.0, 1000.0]));
    let graph = json!({"channels": {}, "metadata": {"bass_management": {"routing_graph": {"routes": [{"source_channel": "LFE", "route_kind": "lfe_lowpass_to_sub", "low_pass_hz": 80.0}]}}}});
    let routed = autoeq_report_wasm::target_overlay::build_target_overlay_curves_with_status(
        &graph,
        &reference,
        Some(&target),
        Some(&json!({"LFE": [0.0, -1.0, -2.0, -3.0]})),
        Some(&json!({"LFE": {"status": "available"}})),
    );
    assert_eq!(routed["LFE"]["freq"], json!([100.0, 1000.0]));
    assert_eq!(routed["LFE"]["spl"], json!([70.5, 69.5]));
}

#[test]
fn global_report_plot_receives_only_supported_target_points() {
    use autoeq_report_wasm::{
        PreparedReportData, report_dataset::ReportDatasetOptions,
        report_dataset_global::build_global_report_sections,
    };

    let target = json!({"freq": [100.0, 1000.0], "spl": [0.0, 10.0]});
    let curve = json!({"freq": [20.0, 100.0, 1000.0, 10000.0], "spl": [70.0, 70.0, 80.0, 80.0]});
    let graph = json!({"channels": {"L": {"target_curve": target}}, "metadata": {}});
    let prepared = PreparedReportData::new(
        graph,
        None,
        None,
        None,
        json!({"schema_version": 1, "state": "not_configured", "target": null}),
        None,
    )
    .unwrap();
    let options = ReportDatasetOptions {
        legacy_source_curves: Some(json!({"L": curve})),
        ..Default::default()
    };
    let report = build_global_report_sections(&prepared, &options).unwrap();
    fn find_target(value: &serde_json::Value) -> Option<&serde_json::Value> {
        if value["name"] == "L target" {
            return Some(value);
        }
        match value {
            serde_json::Value::Object(map) => map.values().find_map(find_target),
            serde_json::Value::Array(items) => items.iter().find_map(find_target),
            _ => None,
        }
    }
    let trace = find_target(&report).expect("target trace appears in the global report");
    assert_eq!(trace["x"], json!([100.0, 1000.0]));
}
