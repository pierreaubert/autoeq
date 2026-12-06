
use crate::final_ledger::GraphIdentity;
use roomeq_engine::quality::CaptureTolerances;
use roomeq_engine::quality::DeclaredAlignment;
use roomeq_engine::quality::PlaybackBinding;
use roomeq_engine::quality::PlaybackEvidenceKind;
use roomeq_model::DspGraph;
use roomeq_model::decision_ledger::CaptureKind;
use roomeq_model::decision_ledger::PlaybackComparison;

use super::capture_assessment::CaptureAssessment;
use super::capture_assessment::assess_imported_capture;
use super::capture_assessment::update_playback_status;
use super::helpers::channel_delay_ms;
use super::planned_route::count_lfe_gain_stages;
use super::planned_route::plan_routes;
use super::trial_level::TrialLevel;
use super::types::BundleResource;
use super::types::ImportedCapture;
use super::types::PlaybackStatus;
use super::types::VerificationRoute;
use super::verification_bundle::VerificationBundle;
use super::verification_bundle::verify_fir_tails_and_delays;

use ndarray::Array1;
use roomeq_model::contracts::Plugin;

#[test]
fn roadmap_correction_capture_batch_cannot_hide_failed_or_missing_seats() {
    let binding = binding_fixture("graph-test");
    let mut prediction = flat_curve(20.0, 20_000.0, 64, 80.0);
    prediction.phase = Some(prediction.freq.mapv(|_| 0.0));
    let (declared, tolerances) = tolerances_fixture();
    let assess = |level: f64, kind| {
        let mut curve = prediction.clone();
        curve.spl.fill(level);
        assess_imported_capture(
            &binding,
            Some(&ImportedCapture {
                binding: binding.clone(),
                curve,
                evidence_kind: kind,
            }),
            &prediction,
            &declared,
            &tolerances,
            [40.0, 4000.0],
        )
        .unwrap()
    };
    let good = assess(80.0, PlaybackEvidenceKind::Acoustic);
    let failed = assess(70.0, PlaybackEvidenceKind::Acoustic);
    let missing = CaptureAssessment::Unassessed {
        reason: "missing required seat".to_owned(),
    };
    for (bad, expected) in [
        (&failed, PlaybackStatus::Failed),
        (&missing, PlaybackStatus::InsufficientEvidence),
    ] {
        for sequence in [[&good, bad], [bad, &good]] {
            let status =
                sequence
                    .into_iter()
                    .fold(PlaybackStatus::Unassessed, |status, assessment| {
                        update_playback_status(status, assessment, PlaybackEvidenceKind::Acoustic)
                    });
            assert_eq!(status, expected);
        }
    }
    let simulated = assess(80.0, PlaybackEvidenceKind::Simulated);
    let status = update_playback_status(
        PlaybackStatus::Verified,
        &simulated,
        PlaybackEvidenceKind::Simulated,
    );
    assert_eq!(status, PlaybackStatus::SimulatedPass);
    assert_eq!(
        update_playback_status(status, &good, PlaybackEvidenceKind::Acoustic),
        PlaybackStatus::SimulatedPass
    );
    assert_eq!(
        update_playback_status(
            PlaybackStatus::Unassessed,
            &simulated,
            PlaybackEvidenceKind::Acoustic
        ),
        PlaybackStatus::InsufficientEvidence
    );
}

fn fingerprint_graph(channels: &[&str]) -> (DspGraph, GraphIdentity) {
    let mut graph = DspGraph::new("test");
    for channel in channels {
        graph.add_channel(
            (*channel).to_string(),
            vec![Plugin {
                kind: String::from("eq"),
                parameters: serde_json::json!({}),
            }],
        );
    }
    let identity = crate::final_ledger::canonical_graph_identity(&graph);
    (graph, identity)
}

fn flat_curve(first_hz: f64, last_hz: f64, points: usize, level_db: f64) -> roomeq_model::Curve {
    roomeq_model::Curve {
        freq: Array1::logspace(10.0, first_hz.log10(), last_hz.log10(), points),
        spl: Array1::from_elem(points, level_db),
        phase: None,
        ..Default::default()
    }
}

fn bundle_fixture() -> (VerificationBundle, DspGraph) {
    let (_, baseline) = fingerprint_graph(&["left"]);
    let (mut graph, _) = fingerprint_graph(&["left", "lfe"]);
    graph
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: String::from("convolution"),
            parameters: serde_json::json!({"ir_file": "left_fir.wav"}),
        });
    graph
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: String::from("delay"),
            parameters: serde_json::json!({"delay_ms": 0.35}),
        });
    let candidate = crate::final_ledger::canonical_graph_identity(&graph);
    let bundle = VerificationBundle::build(
        &baseline,
        &candidate,
        &graph,
        vec![String::from("left"), String::from("lfe")],
        vec![String::from("seat-a"), String::from("seat-held")],
        vec![String::from("seat-held")],
        48_000.0,
        String::from("cal-1"),
        String::from("stim-1"),
        String::from("capture-v2"),
        TrialLevel::SmallSignal,
        vec![BundleResource {
            resource_id: String::from("left_fir.wav"),
            taps: 1024,
            content_hash: String::from("hash-fir-1"),
        }],
    )
    .unwrap();
    (bundle, graph)
}

fn binding_fixture(graph_fingerprint: &str) -> PlaybackBinding {
    PlaybackBinding {
        graph_id: graph_fingerprint.to_string(),
        source_id: String::from("left"),
        seat_id: String::from("seat-a"),
        stimulus_hash: String::from("stim-1"),
        sample_rate_hz: 48_000.0,
        calibration_id: String::from("cal-1"),
        processing_state: String::from("final-delivered"),
    }
}

fn tolerances_fixture() -> (DeclaredAlignment, CaptureTolerances) {
    (
        DeclaredAlignment {
            gain_db: 0.0,
            delay_ms: 0.0,
        },
        CaptureTolerances {
            max_magnitude_deviation_db: 3.0,
            max_timing_error_ms: 1.0,
            max_output_loss_db: 1.0,
        },
    )
}

#[test]
fn workflow_verification_bundle_matches_final_graph() {
    let (bundle, graph) = bundle_fixture();
    let candidate = crate::final_ledger::canonical_graph_identity(&graph);
    assert_eq!(bundle.candidate_graph, candidate.fingerprint);
    assert_ne!(bundle.baseline_graph, bundle.candidate_graph);
    // Routes cover isolated, overlap, L+R, LFE, and held-out seats.
    let routes = plan_routes(
        &bundle.manifest.source_ids,
        &[(String::from("left"), String::from("lfe"))],
        Some("lfe"),
        &bundle.manifest.held_out_seats,
        10.0,
    )
    .unwrap();
    assert!(
        routes
            .iter()
            .any(|route| matches!(route.route, VerificationRoute::Isolated { .. }))
    );
    assert!(
        routes
            .iter()
            .any(|route| matches!(route.route, VerificationRoute::Overlap { .. }))
    );
    assert!(
        routes
            .iter()
            .any(|route| matches!(route.route, VerificationRoute::CoherentLrBass))
    );
    assert!(
        routes
            .iter()
            .any(|route| matches!(route.route, VerificationRoute::Lfe { .. }))
    );
    assert!(
        routes
            .iter()
            .any(|route| matches!(route.route, VerificationRoute::HeldOut { .. }))
    );
    // Bundle JSON round-trips with identities intact.
    let json = serde_json::to_value(&bundle).unwrap();
    let back: VerificationBundle = serde_json::from_value(json).unwrap();
    assert_eq!(back, bundle);
    // The K5 descriptor is assessable only with all identities present.
    let comparison = bundle.comparison_for("left", "seat-a", CaptureKind::StationaryIr);
    assert!(comparison.is_assessed());
    assert!(comparison.unassessed_reason().is_none());
    let missing_hash = PlaybackComparison {
        stimulus_hash: None,
        ..comparison
    };
    assert!(!missing_hash.is_assessed());
}

#[test]
fn workflow_capture_manifest_mismatch_not_accepted() {
    // F13: valid but mismatched graph/capture/stimulus hashes stay
    // unassessed. No promotion, no scored comparison.
    let (bundle, _) = bundle_fixture();
    let expected = binding_fixture(&bundle.candidate_graph);
    let mut prediction = flat_curve(20.0, 20_000.0, 64, 80.0);
    prediction.phase = Some(prediction.freq.mapv(|_| 0.0));
    let (declared, tolerances) = tolerances_fixture();
    for (label, mutate) in [
        (
            "graph",
            Box::new(|binding: &mut PlaybackBinding| {
                binding.graph_id = String::from("graph-other");
            }) as Box<dyn Fn(&mut PlaybackBinding)>,
        ),
        (
            "source",
            Box::new(|binding: &mut PlaybackBinding| {
                binding.source_id = String::from("source-other");
            }),
        ),
        (
            "stimulus",
            Box::new(|binding: &mut PlaybackBinding| {
                binding.stimulus_hash = String::from("stim-other");
            }),
        ),
        (
            "seat",
            Box::new(|binding: &mut PlaybackBinding| {
                binding.seat_id = String::from("seat-other");
            }),
        ),
        (
            "calibration",
            Box::new(|binding: &mut PlaybackBinding| {
                binding.calibration_id = String::from("cal-other");
            }),
        ),
    ] {
        let mut binding = expected.clone();
        mutate(&mut binding);
        let capture = ImportedCapture {
            binding,
            curve: flat_curve(20.0, 20_000.0, 64, 80.0),
            evidence_kind: PlaybackEvidenceKind::Acoustic,
        };
        let assessment = assess_imported_capture(
            &expected,
            Some(&capture),
            &prediction,
            &declared,
            &tolerances,
            [40.0, 4000.0],
        )
        .unwrap();
        match &assessment {
            CaptureAssessment::Unassessed { reason } => {
                assert!(reason.contains("mismatch"), "{label}: {reason}");
            }
            CaptureAssessment::Assessed(_) => {
                panic!("{label} mismatch must not reach a scored comparison")
            }
        }
        assert!(!assessment.verifies_room(), "{label}");
        assert_eq!(
            update_playback_status(
                PlaybackStatus::Unassessed,
                &assessment,
                PlaybackEvidenceKind::Acoustic
            ),
            PlaybackStatus::InsufficientEvidence,
            "{label}"
        );
    }
    // A fully bound acoustic capture that passes V2 verifies the room;
    // the identical backend-rendered pass does not.
    let capture = ImportedCapture {
        binding: expected.clone(),
        curve: prediction.clone(),
        evidence_kind: PlaybackEvidenceKind::Acoustic,
    };
    let assessment = assess_imported_capture(
        &expected,
        Some(&capture),
        &prediction,
        &declared,
        &tolerances,
        [40.0, 4000.0],
    )
    .unwrap();
    assert!(matches!(assessment, CaptureAssessment::Assessed(_)));
    assert!(assessment.verifies_room());
    assert_eq!(
        update_playback_status(
            PlaybackStatus::Unassessed,
            &assessment,
            PlaybackEvidenceKind::Acoustic
        ),
        PlaybackStatus::Verified
    );
    let rendered = ImportedCapture {
        evidence_kind: PlaybackEvidenceKind::BackendRendered,
        ..capture
    };
    let rendered_assessment = assess_imported_capture(
        &expected,
        Some(&rendered),
        &prediction,
        &declared,
        &tolerances,
        [40.0, 4000.0],
    )
    .unwrap();
    assert!(!rendered_assessment.verifies_room());
}

#[test]
fn workflow_missing_capture_stays_unassessed() {
    let (bundle, _) = bundle_fixture();
    let expected = binding_fixture(&bundle.candidate_graph);
    let prediction = flat_curve(20.0, 20_000.0, 64, 80.0);
    let (declared, tolerances) = tolerances_fixture();
    let assessment = assess_imported_capture(
        &expected,
        None,
        &prediction,
        &declared,
        &tolerances,
        [40.0, 4000.0],
    )
    .unwrap();
    assert!(matches!(assessment, CaptureAssessment::Unassessed { .. }));
    assert!(!assessment.verifies_room());
    assert_eq!(
        update_playback_status(
            PlaybackStatus::Unassessed,
            &assessment,
            PlaybackEvidenceKind::Acoustic
        ),
        PlaybackStatus::InsufficientEvidence
    );
}

#[test]
fn roadmap_correction_verification_cascaded_delays() {
    let (bundle, mut graph) = bundle_fixture();
    graph
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".into(),
            parameters: serde_json::json!({"delay_ms": 0.65}),
        });
    let identity = crate::final_ledger::canonical_graph_identity(&graph);
    let rebuilt = VerificationBundle::build(
        &identity,
        &identity,
        &graph,
        bundle.manifest.source_ids.clone(),
        bundle.manifest.seat_ids.clone(),
        bundle.manifest.held_out_seats.clone(),
        bundle.manifest.sample_rate_hz,
        bundle.manifest.calibration_id.clone(),
        bundle.manifest.stimulus_hash.clone(),
        bundle.manifest.comparison_policy_version.clone(),
        bundle.trial_level,
        bundle.resources.clone(),
    )
    .unwrap();
    assert_eq!(
        rebuilt
            .channels
            .iter()
            .find(|c| c.channel == "left")
            .unwrap()
            .delay_ms,
        Some(1.0)
    );
    assert!(verify_fir_tails_and_delays(&rebuilt, &graph, &[("left".into(), 1.0)]).is_ok());
    assert!(verify_fir_tails_and_delays(&rebuilt, &graph, &[("left".into(), 0.35)]).is_err());
    // An omitted external ledger must not hide a changed snapshot delay.
    assert!(verify_fir_tails_and_delays(&bundle, &graph, &[]).is_err());
}

#[test]
fn roadmap_correction_verification_invalid_delay_is_not_absent() {
    for parameters in [
        serde_json::json!({}),
        serde_json::json!({"delay_ms": "1"}),
        serde_json::json!({"delay_ms": -1.0}),
        serde_json::json!({"delay_ms": null}),
    ] {
        let (bundle, mut graph) = bundle_fixture();
        graph
            .channels
            .get_mut("left")
            .unwrap()
            .plugins
            .push(roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".into(),
                parameters,
            });
        assert!(verify_fir_tails_and_delays(&bundle, &graph, &[]).is_err());
    }
    let delay = roomeq_model::PluginConfigWrapper {
        plugin_type: "delay".into(),
        parameters: serde_json::json!({"delay_ms": f64::MAX}),
    };
    assert!(channel_delay_ms(&[delay.clone(), delay]).is_err());
    let split = roomeq_model::PluginConfigWrapper {
        plugin_type: "band_split".into(),
        parameters: serde_json::json!({}),
    };
    let delay = roomeq_model::PluginConfigWrapper {
        plugin_type: "delay".into(),
        parameters: serde_json::json!({"delay_ms": 1.0}),
    };
    assert!(channel_delay_ms(&[split, delay]).is_err());
}

#[test]
fn roadmap_correction_verification_unknown_delay_channel() {
    let (bundle, graph) = bundle_fixture();
    assert!(verify_fir_tails_and_delays(&bundle, &graph, &[("missing".into(), 1.0)]).is_err());
}

#[test]
fn workflow_verification_preserves_fir_tail_and_delay() {
    let (bundle, graph) = bundle_fixture();
    let delay_ledger = vec![(String::from("left"), 0.35)];
    assert!(verify_fir_tails_and_delays(&bundle, &graph, &delay_ledger).is_ok());
    // A truncated FIR tail is detected, never silently accepted.
    let mut short_resources = bundle.clone();
    short_resources.resources[0].taps = 512;
    assert!(verify_fir_tails_and_delays(&short_resources, &graph, &delay_ledger).is_err());
    // A dropped convolution plugin is detected.
    let mut dropped = graph.clone();
    dropped
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .retain(|plugin| {
            plugin
                .parameters
                .get("ir_file")
                .and_then(|value| value.as_str())
                != Some("left_fir.wav")
        });
    assert!(verify_fir_tails_and_delays(&bundle, &dropped, &delay_ledger).is_err());
    // A re-derived delay is detected.
    let drifted_ledger = vec![(String::from("left"), 0.5)];
    assert!(verify_fir_tails_and_delays(&bundle, &graph, &drifted_ledger).is_err());
    // A lost channel is detected.
    let mut lost = graph.clone();
    lost.channels.remove("left");
    assert!(verify_fir_tails_and_delays(&bundle, &lost, &delay_ledger).is_err());
}

#[test]
fn workflow_no_double_lfe_gain_in_verification_routes() {
    let sources = vec![String::from("left"), String::from("right")];
    let routes = plan_routes(
        &sources,
        &[(String::from("left"), String::from("sub"))],
        Some("lfe"),
        &[String::from("seat-held")],
        10.0,
    )
    .unwrap();
    // Exactly one LFE gain application across all routes.
    assert_eq!(count_lfe_gain_stages(&routes, "lfe"), 1);
    let lfe_routes: Vec<_> = routes
        .iter()
        .filter(|route| matches!(route.route, VerificationRoute::Lfe { .. }))
        .collect();
    assert_eq!(lfe_routes.len(), 1);
    assert_eq!(
        lfe_routes[0].gain_stages_db,
        vec![(String::from("lfe"), 10.0)]
    );
    // Isolated and coherent routes carry no LFE gain.
    for route in &routes {
        if !matches!(route.route, VerificationRoute::Lfe { .. }) {
            assert!(
                route
                    .gain_stages_db
                    .iter()
                    .all(|(channel, _)| channel != "lfe"),
                "non-LFE route must not re-apply LFE gain: {:?}",
                route.route
            );
        }
    }
    assert!(plan_routes(&sources, &[], Some("lfe"), &[], f64::NAN).is_err());
}
