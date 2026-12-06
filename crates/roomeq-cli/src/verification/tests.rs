
use super::{
    capture_manifest::load_and_validate_manifest, capture_source::CaptureSource,
    capture_source::classify_capture_kind, consts::TRIAL_SMALL_SIGNAL,
    helpers::exit_code_for_verification_status, helpers::refuse_raw_take_overwrite,
    helpers::require_explicit_destination, processing_state::ProcessingState, types::CaptureEntry,
    types::CaptureManifest, verification_status_for_outcome, write::write_verification_report,
};
use std::path::PathBuf;

fn write_capture(dir: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, "capture-bytes").expect("write capture");
    path
}

fn manifest_json(graph_id: &str, stimulus_hash: &str, entries: Vec<CaptureEntry>) -> String {
    serde_json::to_string_pretty(&CaptureManifest {
        graph_id: graph_id.to_string(),
        stimulus_hash: stimulus_hash.to_string(),
        trial_level: Some(TRIAL_SMALL_SIGNAL.to_string()),
        captures: entries,
    })
    .expect("serialize manifest")
}

fn entry(
    source: &str,
    seat: &str,
    graph_id: &str,
    stimulus_hash: &str,
    path: &str,
) -> CaptureEntry {
    CaptureEntry {
        ir_analysis: None,
        source: source.to_string(),
        seat: seat.to_string(),
        graph_id: graph_id.to_string(),
        stimulus_hash: stimulus_hash.to_string(),
        path: path.to_string(),
        synthetic: false,
    }
}

#[test]
fn cli_verification_missing_or_mismatched_capture_fails() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    // Missing manifest file fails with the manifest path in context.
    let missing = dir.path().join("no-such-manifest.json");
    let error =
        load_and_validate_manifest(&missing, None, None).expect_err("missing manifest must fail");
    assert!(
        format!("{error:#}").contains("no-such-manifest.json"),
        "{error:#}"
    );

    // Malformed JSON fails with the manifest path in context.
    let malformed = dir.path().join("malformed.json");
    std::fs::write(&malformed, "{ not json").expect("write malformed");
    let error = load_and_validate_manifest(&malformed, None, None)
        .expect_err("malformed manifest must fail");
    assert!(format!("{error:#}").contains("malformed.json"), "{error:#}");

    write_capture(&dir, "left.wav");
    let manifest_path = dir.path().join("manifest.json");
    std::fs::write(
        &manifest_path,
        manifest_json(
            "graph-a",
            "stimulus-a",
            vec![entry("L", "MLP", "graph-a", "stimulus-a", "left.wav")],
        ),
    )
    .expect("write manifest");

    // Mismatched graph identity fails before any result is reported.
    let error = load_and_validate_manifest(&manifest_path, Some("graph-b"), None)
        .expect_err("graph mismatch must fail");
    assert!(format!("{error:#}").contains("graph-b"), "{error:#}");

    // Mismatched stimulus hash fails as well.
    let error = load_and_validate_manifest(&manifest_path, None, Some("stimulus-b"))
        .expect_err("stimulus mismatch must fail");
    assert!(format!("{error:#}").contains("stimulus-b"), "{error:#}");

    // Duplicate source/seat entries fail.
    std::fs::write(
        &manifest_path,
        manifest_json(
            "graph-a",
            "stimulus-a",
            vec![
                entry("L", "MLP", "graph-a", "stimulus-a", "left.wav"),
                entry("L", "MLP", "graph-a", "stimulus-a", "left.wav"),
            ],
        ),
    )
    .expect("write duplicate manifest");
    let error = load_and_validate_manifest(&manifest_path, None, None)
        .expect_err("duplicate source/seat must fail");
    assert!(format!("{error:#}").contains("duplicates"), "{error:#}");

    // Missing capture file fails.
    std::fs::write(
        &manifest_path,
        manifest_json(
            "graph-a",
            "stimulus-a",
            vec![entry("L", "MLP", "graph-a", "stimulus-a", "gone.wav")],
        ),
    )
    .expect("write missing-capture manifest");
    let error = load_and_validate_manifest(&manifest_path, None, None)
        .expect_err("missing capture must fail");
    assert!(format!("{error:#}").contains("gone.wav"), "{error:#}");

    // Matching manifest validates.
    std::fs::write(
        &manifest_path,
        manifest_json(
            "graph-a",
            "stimulus-a",
            vec![entry("L", "MLP", "graph-a", "stimulus-a", "left.wav")],
        ),
    )
    .expect("write valid manifest");
    let validated = load_and_validate_manifest(&manifest_path, Some("graph-a"), Some("stimulus-a"))
        .expect("matching manifest must validate");
    assert_eq!(validated.entries.len(), 1);
}

#[test]
fn cli_verification_bundle_has_explicit_destination() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let error = require_explicit_destination(None).expect_err("missing destination must fail");
    assert!(
        format!("{error:#}").contains("--verification-bundle"),
        "{error:#}"
    );
    let explicit = dir.path().join("bundle");
    assert_eq!(
        require_explicit_destination(Some(explicit.as_path()))
            .expect("explicit destination must pass"),
        explicit.as_path()
    );
}

#[test]
fn cli_does_not_overwrite_raw_capture() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let raw = write_capture(&dir, "take-001.wav");
    let error = refuse_raw_take_overwrite(&raw, &raw)
        .expect_err("identical raw/destination paths must fail");
    assert!(format!("{error:#}").contains("take-001.wav"), "{error:#}");
    let separate = dir.path().join("derived-report.json");
    refuse_raw_take_overwrite(&raw, &separate).expect("separate destination must pass");
}

#[test]
fn cli_synthetic_capture_not_labelled_real_playback() {
    assert_eq!(classify_capture_kind(true), CaptureSource::Synthetic);
    assert_eq!(classify_capture_kind(true).as_label(), "synthetic_capture");
    assert!(!classify_capture_kind(true).is_real_playback());
    assert!(classify_capture_kind(false).is_real_playback());
    // Source and processing-state vocabularies stay distinct.
    assert_ne!(
        CaptureSource::Predicted.as_label(),
        CaptureSource::BackendSimulation.as_label()
    );
    assert_ne!(
        CaptureSource::BackendSimulation.as_label(),
        CaptureSource::Recorded.as_label()
    );
    assert_ne!(
        ProcessingState::SmallSignal.as_label(),
        ProcessingState::Dynamic.as_label()
    );
}

#[test]
fn cli_verification_end_to_end_temp_fixture_reports_status_and_exit() {
    use roomeq_model::RoomEqOutcome;

    // End-to-end invocation over temporary fixture files only: no
    // microphone, network, or hardware dependency.
    let dir = tempfile::TempDir::new().expect("temp dir");
    write_capture(&dir, "left.wav");
    write_capture(&dir, "right.wav");
    let manifest_path = dir.path().join("captures.json");
    std::fs::write(
        &manifest_path,
        manifest_json(
            "graph-final",
            "stimulus-final",
            vec![
                entry("L", "MLP", "graph-final", "stimulus-final", "left.wav"),
                entry("R", "MLP", "graph-final", "stimulus-final", "right.wav"),
            ],
        ),
    )
    .expect("write manifest");

    let bundle_dir = dir.path().join("bundle");
    std::fs::create_dir(&bundle_dir).expect("create bundle dir");
    let destination = require_explicit_destination(Some(bundle_dir.as_path()))
        .expect("explicit destination")
        .join("verification-report.json");

    let manifest =
        load_and_validate_manifest(&manifest_path, Some("graph-final"), Some("stimulus-final"))
            .expect("fixture manifest must validate");
    refuse_raw_take_overwrite(&manifest.entries[0].path, &destination)
        .expect("report destination must differ from raw takes");
    let written =
        write_verification_report(&destination, &manifest, Some(RoomEqOutcome::Accepted), None)
            .expect("report must write");
    assert!(written.is_file(), "verification report file must exist");

    let report: super::VerificationReport =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("read report"))
            .expect("parse report");
    assert_eq!(report.status, "accepted");
    assert_eq!(report.exit_code, 0);
    assert_eq!(report.verified_captures, 2);
    assert_eq!(
        verification_status_for_outcome(Some(RoomEqOutcome::Rejected)),
        "rejected"
    );
    assert_eq!(
        verification_status_for_outcome(Some(RoomEqOutcome::InsufficientEvidence)),
        "insufficient_evidence"
    );
    assert_eq!(
        verification_status_for_outcome(None),
        "insufficient_evidence"
    );
    assert_eq!(exit_code_for_verification_status("accepted"), 0);
    assert_eq!(exit_code_for_verification_status("unchanged"), 0);
    assert_eq!(exit_code_for_verification_status("rejected"), 1);
    assert_eq!(
        exit_code_for_verification_status("insufficient_evidence"),
        1
    );
}

fn write_wav(dir: &tempfile::TempDir, name: &str, rate: u32, frames: usize) -> PathBuf {
    let path = dir.path().join(name);
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).expect("create wav");
    for index in 0..frames {
        writer
            .write_sample((index % 997) as i16)
            .expect("write sample");
    }
    writer.finalize().expect("finalize wav");
    path
}

fn fixture_graph() -> roomeq_model::DspGraph {
    let mut graph = roomeq_model::DspGraph::new("test");
    graph.add_channel("left", Vec::new());
    graph.add_channel("right", Vec::new());
    graph
}

fn bundle_request(seats: Vec<String>) -> super::BundleRequest {
    super::BundleRequest {
        prediction_manifest: None,
        baseline_graph: "0123456789abcdef".to_string(),
        calibration_id: "cal-1".to_string(),
        stimulus_hash: "stim-1".to_string(),
        seats,
        sample_rate_hz: 48_000.0,
    }
}

static MANIFEST_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn manifest_with_trial(
    dir: &tempfile::TempDir,
    trial: Option<&str>,
    pairs: &[(&str, &str)],
    rate: u32,
    graph_id: &str,
    stimulus_hash: &str,
) -> PathBuf {
    let entries = pairs
        .iter()
        .map(|(source, seat)| {
            let file = format!("{source}-{seat}-{rate}.wav");
            write_wav(dir, &file, rate, 64);
            CaptureEntry {
                ir_analysis: None,
                source: source.to_string(),
                seat: seat.to_string(),
                graph_id: graph_id.to_string(),
                stimulus_hash: stimulus_hash.to_string(),
                path: file,
                synthetic: false,
            }
        })
        .collect();
    let manifest = CaptureManifest {
        graph_id: graph_id.to_string(),
        stimulus_hash: stimulus_hash.to_string(),
        trial_level: trial.map(str::to_string),
        captures: entries,
    };
    let tag = MANIFEST_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = dir.path().join(format!("captures-{tag}.json"));
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&manifest).expect("serialize manifest"),
    )
    .expect("write manifest");
    path
}

/// Generate a bundle plan whose candidate/stimulus identities the
/// manifest fixtures reuse; returns the plan path, candidate
/// fingerprint, and stimulus hash.
fn generate_plan(dir: &tempfile::TempDir, seats: &[&str]) -> (PathBuf, String, String) {
    let bundle_dir = dir.path().join("bundle");
    let graph = fixture_graph();
    let candidate = roomeq_workflow::final_ledger::canonical_graph_identity(&graph).fingerprint;
    let request = super::BundleRequest {
        stimulus_hash: "stimulus-final".to_string(),
        ..bundle_request(seats.iter().map(|seat| seat.to_string()).collect())
    };
    let path = super::generate_verification_bundle(&graph, &request, dir.path(), &bundle_dir)
        .expect("bundle must generate");
    (path, candidate, "stimulus-final".to_string())
}

/// Bundle generation binds the finalized graph: candidate identity,
/// sources, seats, rate, and trial all land in the machine-readable
/// plan; missing operator identities refuse instead of inventing.
#[test]
fn roadmap_correction_verify_bundle_generation() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let mut graph = fixture_graph();
    for delay_ms in [0.35, 0.65] {
        graph
            .channels
            .get_mut("left")
            .unwrap()
            .plugins
            .push(roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".into(),
                parameters: serde_json::json!({"delay_ms": delay_ms}),
            });
    }
    let bundle_dir = dir.path().join("bundle");
    let path = super::generate_verification_bundle(
        &graph,
        &bundle_request(vec!["MLP".to_string(), "Seat2".to_string()]),
        dir.path(),
        &bundle_dir,
    )
    .expect("bundle must generate");
    assert!(path.is_file());
    let bundle: roomeq_workflow::verification::VerificationBundle =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read bundle"))
            .expect("parse bundle");
    let expected = roomeq_workflow::final_ledger::canonical_graph_identity(&graph).fingerprint;
    assert_eq!(bundle.candidate_graph, expected);
    assert_eq!(bundle.baseline_graph, "0123456789abcdef");
    assert_eq!(bundle.manifest.source_ids, vec!["left", "right"]);
    assert_eq!(bundle.manifest.seat_ids, vec!["MLP", "Seat2"]);
    assert_eq!(bundle.manifest.sample_rate_hz, 48_000.0);
    assert_eq!(
        bundle
            .channels
            .iter()
            .find(|c| c.channel == "left")
            .unwrap()
            .delay_ms,
        Some(1.0)
    );
    assert_eq!(
        bundle.trial_level,
        roomeq_workflow::verification::TrialLevel::SmallSignal
    );

    let bad = super::BundleRequest {
        baseline_graph: String::new(),
        ..bundle_request(vec!["MLP".to_string()])
    };
    super::generate_verification_bundle(&graph, &bad, dir.path(), &bundle_dir)
        .expect_err("empty baseline must refuse");
    let bad = super::BundleRequest {
        seats: Vec::new(),
        ..bundle_request(Vec::new())
    };
    super::generate_verification_bundle(&graph, &bad, dir.path(), &bundle_dir)
        .expect_err("empty seats must refuse");
}

/// A synthetic round-trip validates but never claims real playback:
/// the report stays insufficient_evidence with exit 1 and the
/// synthetic capture label is explicit.
#[test]
fn roadmap_correction_verify_synthetic_roundtrip_stays_unapproved() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let (plan, candidate, stimulus) = generate_plan(&dir, &["MLP"]);
    write_wav(&dir, "left.wav", 48_000, 64);
    write_wav(&dir, "right.wav", 48_000, 64);
    let manifest_path = dir.path().join("captures.json");
    let entries = ["left", "right"]
        .iter()
        .map(|source| CaptureEntry {
            ir_analysis: None,
            source: source.to_string(),
            seat: "MLP".to_string(),
            graph_id: candidate.clone(),
            stimulus_hash: stimulus.clone(),
            path: format!("{source}.wav"),
            synthetic: true,
        })
        .collect();
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&CaptureManifest {
            graph_id: candidate.clone(),
            stimulus_hash: stimulus.clone(),
            trial_level: Some(super::TRIAL_SMALL_SIGNAL.to_string()),
            captures: entries,
        })
        .expect("serialize manifest"),
    )
    .expect("write manifest");
    let report_path = dir.path().join("report.json");
    let (written, exit_code) = super::verify_operator_captures(&super::VerifyRequest {
        manifest: manifest_path,
        report: report_path,
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan),
    })
    .expect("synthetic round-trip must validate");
    assert!(written.is_file());
    assert_eq!(exit_code, 1);
    let report: super::VerificationReport =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("read report"))
            .expect("parse report");
    assert_eq!(report.status, "insufficient_evidence");
    assert_eq!(report.exit_code, 1);
    let detail = report.detail.expect("report explains itself");
    assert!(detail.contains("synthetic_capture"), "{detail}");
    assert!(
        detail.contains("prediction comparison outstanding"),
        "{detail}"
    );
}

/// A complete recorded fixture with a matching plan validates with the
/// explicitly labeled outstanding comparison: still unapproved.
#[test]
fn roadmap_correction_verify_recorded_fixture_labels_outstanding_comparison() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let (plan, candidate, stimulus) = generate_plan(&dir, &["MLP"]);
    let manifest_path = manifest_with_trial(
        &dir,
        Some(super::TRIAL_SMALL_SIGNAL),
        &[("left", "MLP"), ("right", "MLP")],
        48_000,
        &candidate,
        &stimulus,
    );
    let (written, exit_code) = super::verify_operator_captures(&super::VerifyRequest {
        manifest: manifest_path,
        report: dir.path().join("report.json"),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan),
    })
    .expect("recorded fixture must validate");
    assert_eq!(exit_code, 1);
    let report: super::VerificationReport =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("read report"))
            .expect("parse report");
    assert_eq!(report.status, "insufficient_evidence");
    assert_eq!(report.verified_captures, 2);
}

/// Stale identities, missing coverage, corrupted takes, unmatched
/// settings, and trial mismatches all reject with reasons.
#[test]
fn roadmap_correction_verify_rejections() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let (plan, candidate, stimulus) = generate_plan(&dir, &["MLP"]);
    let full = manifest_with_trial(
        &dir,
        Some(super::TRIAL_SMALL_SIGNAL),
        &[("left", "MLP"), ("right", "MLP")],
        48_000,
        &candidate,
        &stimulus,
    );
    let report = || dir.path().join("report.json");
    // Stale graph and stimulus hashes are rejected.
    for (graph, stimulus) in [
        (Some("graph-stale".to_string()), None),
        (None, Some("stimulus-stale".to_string())),
    ] {
        super::verify_operator_captures(&super::VerifyRequest {
            manifest: full.clone(),
            report: report(),
            expected_graph: graph,
            expected_stimulus: stimulus,
            coverage_plan: None,
        })
        .expect_err("stale identity must reject");
    }
    // A manifest bound to another graph is rejected against the plan.
    let foreign = manifest_with_trial(
        &dir,
        Some(super::TRIAL_SMALL_SIGNAL),
        &[("left", "MLP"), ("right", "MLP")],
        48_000,
        "ffffffffffffffff",
        &stimulus,
    );
    let error = super::verify_operator_captures(&super::VerifyRequest {
        manifest: foreign,
        report: report(),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan.clone()),
    })
    .expect_err("foreign plan binding must reject");
    assert!(
        format!("{error:#}").contains("bundle plan binds candidate"),
        "{error:#}"
    );
    // Missing route/seat coverage is rejected and named.
    let partial = manifest_with_trial(
        &dir,
        Some(super::TRIAL_SMALL_SIGNAL),
        &[("left", "MLP")],
        48_000,
        &candidate,
        &stimulus,
    );
    let error = super::verify_operator_captures(&super::VerifyRequest {
        manifest: partial,
        report: report(),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan.clone()),
    })
    .expect_err("missing coverage must reject");
    assert!(format!("{error:#}").contains("right/MLP"), "{error:#}");
    // Corrupted takes are rejected, not compared.
    let corrupt_path = dir.path().join("corrupt.json");
    std::fs::write(&corrupt_path, b"not a wav file at all").expect("write garbage");
    let corrupt_manifest = dir.path().join("corrupt-manifest.json");
    std::fs::write(
        &corrupt_manifest,
        serde_json::to_string_pretty(&CaptureManifest {
            graph_id: "graph-final".to_string(),
            stimulus_hash: "stimulus-final".to_string(),
            trial_level: Some(super::TRIAL_SMALL_SIGNAL.to_string()),
            captures: vec![CaptureEntry {
                ir_analysis: None,
                source: "left".to_string(),
                seat: "MLP".to_string(),
                graph_id: "graph-final".to_string(),
                stimulus_hash: "stimulus-final".to_string(),
                path: "corrupt.json".to_string(),
                synthetic: false,
            }],
        })
        .expect("serialize manifest"),
    )
    .expect("write manifest");
    super::verify_operator_captures(&super::VerifyRequest {
        manifest: corrupt_manifest,
        report: report(),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: None,
    })
    .expect_err("corrupted capture must reject");
    // Unmatched sample-rate settings are rejected.
    let wrong_rate = manifest_with_trial(
        &dir,
        Some(super::TRIAL_SMALL_SIGNAL),
        &[("left", "MLP"), ("right", "MLP")],
        44_100,
        &candidate,
        &stimulus,
    );
    let error = super::verify_operator_captures(&super::VerifyRequest {
        manifest: wrong_rate,
        report: report(),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan.clone()),
    })
    .expect_err("unmatched settings must reject");
    assert!(format!("{error:#}").contains("44100"), "{error:#}");
    // Trial type mismatch is rejected.
    let wrong_trial = manifest_with_trial(
        &dir,
        Some(super::TRIAL_DYNAMIC_LIMITER),
        &[("left", "MLP"), ("right", "MLP")],
        48_000,
        &candidate,
        &stimulus,
    );
    let error = super::verify_operator_captures(&super::VerifyRequest {
        manifest: wrong_trial,
        report: report(),
        expected_graph: None,
        expected_stimulus: None,
        coverage_plan: Some(plan),
    })
    .expect_err("trial mismatch must reject");
    assert!(
        format!("{error:#}").contains("Trial type mismatch"),
        "{error:#}"
    );
}
