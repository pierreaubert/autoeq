//! Regression controls for frozen stereo and routed output-loss reports.

// Rust guideline compliant 2026-10-09

use super::*;
use roomeq_model::DspGraph;

const CONFIG: QualityEvaluationConfig = QualityEvaluationConfig {
    min_freq_hz: 20.0,
    max_freq_hz: 500.0,
    schroeder_hz: None,
    normalize_level: true,
};

fn flat(freq: &[f64], level: f64) -> Curve {
    Curve {
        freq: freq.to_vec().into(),
        spl: vec![level; freq.len()].into(),
        ..Default::default()
    }
}

fn seat(input: &str, partition: &str, index: usize, level: f64) -> FinalPhysicalSeatPlayback {
    let freq = [20., 50., 200., 500.];
    FinalPhysicalSeatPlayback {
        logical_input: input.into(),
        partition: partition.into(),
        seat_index: index,
        seat_label: Some(format!("seat {index}")),
        physical_outputs: vec![input.into()],
        baseline: flat(&freq, 80.),
        delivered: flat(&freq, level),
        baseline_support: vec![],
        delivered_support: vec![],
    }
}

#[test]
fn channel_targets_and_worst_seats_follow_the_frozen_variant() {
    let mut graph = DspGraph::new("3.0.0");
    for (input, level) in [("L", 70.), ("R", 80.)] {
        graph.add_channel(input, vec![]);
        graph.channels.get_mut(input).unwrap().target_curve =
            Some(flat(&[20., 500.], level).into());
    }
    let rows = [
        seat("R", "training", 0, 74.),
        seat("L", "training", 0, 74.),
        seat("L", "held_out", 0, 64.),
        seat("R", "held_out", 1, 72.),
    ];
    let report = OutputLossReport::evaluate(&rows, &graph.channels, None, CONFIG, None).unwrap();
    let train = &report.worst_by_partition["training"];
    assert_eq!(
        train.gross_bass.as_ref().unwrap().position.logical_input,
        "L"
    );
    assert_eq!(
        train
            .target_relative
            .as_ref()
            .unwrap()
            .position
            .logical_input,
        "R"
    );
    assert_eq!(
        report.seats[1]
            .loss
            .target_relative
            .as_ref()
            .unwrap()
            .full_band_db,
        0.
    );
    let held = &report.worst_by_partition["held_out"];
    assert_eq!(held.gross.as_ref().unwrap().position.logical_input, "L");
    let worst = held.target_relative_bass.as_ref().unwrap();
    assert_eq!(worst.position.seat_label.as_deref(), Some("seat 1"));
    assert!((worst.rms_db - 8.).abs() < 1e-12);
    assert!(
        (report.seats[2]
            .loss
            .delivered_target_shortfall_rms_db
            .unwrap()
            - 6.)
            .abs()
            < 1e-12
    );
    assert!(
        report
            .markdown_rows("room", "current")
            .contains("8.00 · R #1 (seat 1)")
    );
    graph.channels.get_mut("R").unwrap().target_curve = Some(flat(&[20., 500.], 65.).into());
    let other = OutputLossReport::evaluate(&rows, &graph.channels, None, CONFIG, None).unwrap();
    assert_eq!(
        other.worst_by_partition["held_out"]
            .target_relative_bass
            .as_ref()
            .unwrap()
            .rms_db,
        0.
    );
}

#[test]
fn missing_routed_disjoint_and_above_bass_targets_report_only_supported_evidence() {
    let mut graph = DspGraph::new("3.0.0");
    for (input, target) in [
        ("missing", None),
        ("routed", Some([20., 500.])),
        ("disjoint", Some([700., 900.])),
        ("treble", Some([250., 400.])),
    ] {
        graph.add_channel(input, vec![]);
        graph.channels.get_mut(input).unwrap().target_curve = target.map(|f| flat(&f, 80.).into());
    }
    let mut rows =
        ["missing", "routed", "disjoint", "treble"].map(|input| seat(input, "training", 0, 75.));
    rows[1].physical_outputs.push("Sub".into());
    let report = OutputLossReport::evaluate(&rows, &graph.channels, None, CONFIG, None).unwrap();
    for row in &report.seats[..3] {
        assert!(row.target_unavailable_reason.is_some());
        assert!(row.loss.target_relative.is_none());
        assert!((row.loss.gross.full_band_db - 5.).abs() < 1e-12);
    }
    let last = &report.seats[3].loss;
    assert_eq!(last.evaluated_band_hz, [250., 400.]);
    assert!(
        last.gross.bass_db.is_none() && last.target_relative.as_ref().unwrap().bass_db.is_none()
    );
    let p = &report.worst_by_partition["training"];
    assert_eq!(
        (
            p.seats,
            p.seats_with_target,
            p.seats_with_bass,
            p.seats_with_target_bass
        ),
        (4, 1, 3, 0)
    );
    assert!(p.target_relative_bass.is_none());
    let global = OutputLossReport::evaluate(
        &rows,
        &graph.channels,
        None,
        CONFIG,
        Some("missing ear transfer"),
    )
    .unwrap();
    assert!(global.seats.is_empty() && global.worst_by_partition.is_empty());
    assert!(
        global
            .markdown_rows("room", "current")
            .contains("missing ear transfer")
    );
}

#[test]
fn coherent_main_uses_its_logical_target_on_the_complete_published_route() {
    let mut graph = DspGraph::new("3.0.0");
    for (name, level) in [("L", 70.), ("Sub", 90.), ("LFE", 90.)] {
        graph.add_channel(name, vec![]);
        graph.channels.get_mut(name).unwrap().target_curve = Some(flat(&[20., 500.], level).into());
    }
    graph
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
        curve: flat(&[20., 500.], 80.).into(),
        measurement_alignment_gain_db: 3.,
    });
    let route = |source, input, dest, output, kind| {
        serde_json::json!({
            "source_channel":source, "source_index":input, "destination":dest, "destination_index":output,
            "route_kind":kind, "crossover_type":"LR24", "gain_db":0., "gain_linear":1.,
            "delay_ms":0., "polarity_inverted":false
        })
    };
    let routing: BassManagementRoutingGraph = serde_json::from_value(serde_json::json!({
        "physical_sub_outputs":["Sub"], "input_channels":["L","LFE"], "output_channels":["L","Sub"],
        "routes":[route("L",0,"L",0,"main_highpass_to_self"), route("L",0,"Sub",1,"redirected_bass_lowpass_to_sub"),
                  route("LFE",1,"Sub",1,"lfe_to_sub")], "advisories":[]
    })).unwrap();
    let mut main = seat("L", "training", 0, 74.);
    main.physical_outputs = vec!["Sub".into(), "L".into()];
    let mut missing_branch = main.clone();
    missing_branch.physical_outputs.pop();
    let mut lfe = seat("LFE", "held_out", 0, 74.);
    lfe.physical_outputs = vec!["Sub".into()];
    let rows = [main, missing_branch, lfe];
    let report =
        OutputLossReport::evaluate(&rows, &graph.channels, Some(&routing), CONFIG, None).unwrap();
    assert_eq!(
        report.seats[0].target_observation,
        Some(TargetObservation::RoutedMainSum)
    );
    assert_eq!(
        report.seats[0]
            .loss
            .target_relative
            .as_ref()
            .unwrap()
            .full_band_db,
        0.
    );
    assert!(
        report.seats[1]
            .target_unavailable_reason
            .as_deref()
            .unwrap()
            .contains("outputs differ")
    );
    assert!(
        report.seats[2]
            .target_unavailable_reason
            .as_deref()
            .unwrap()
            .contains("no owning routed Main")
    );
    graph.channels.get_mut("L").unwrap().target_curve = None;
    let missing_target =
        OutputLossReport::evaluate(&rows[..1], &graph.channels, Some(&routing), CONFIG, None)
            .unwrap();
    assert!(missing_target.seats[0].loss.target_relative.is_none());
}

#[test]
fn selected_target_is_bound_to_the_captured_sidecar_and_corruption_fails_reload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graph.json");
    let mut graph = DspGraph::new("3.0.0");
    graph.add_channel("Left", vec![]);
    graph.channels.get_mut("Left").unwrap().target_curve = Some(flat(&[20., 500.], -6.).into());
    roomeq_workflow::save_output_bundle(&mut graph, &path).unwrap();
    let frozen = roomeq_workflow::load_output_bundle_frozen(&path).unwrap();
    let bindings = target_files(&frozen).unwrap();
    let target = &bindings["Left"];
    let member = target.member.as_deref().unwrap();
    let path_to_target = dir.path().join("graph_files").join(member);
    assert_eq!(
        target.sha256,
        sha256_hex(&std::fs::read(&path_to_target).unwrap())
    );
    std::fs::write(path_to_target, b"{}").unwrap();
    assert_eq!(target_files(&frozen).unwrap()["Left"].sha256, target.sha256);
    assert!(roomeq_workflow::load_output_bundle_frozen(&path).is_err());
}
