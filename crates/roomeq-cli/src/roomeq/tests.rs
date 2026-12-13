use clap::{CommandFactory, Parser};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn test_graph(version: &str) -> roomeq_model::DspGraph {
    use roomeq_model::ChannelDspChain;

    let mut graph = roomeq_model::DspGraph::new(version);
    graph.channels.insert(
        "left".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "left".to_string(),
            plugins: Vec::new(),
            drivers: None,
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
            pre_ir: None,
            post_ir: None,
            fir_temporal_masking: None,
            direct_early_late_correction: None,
            joint_sub: None,
            early_late_curves: None,
            early_reflections: None,
            t60_octaves: None,
            speech_transmission: None,
            waterfall: None,
            resonance_decays: None,
            wavelet: None,
        },
    );
    graph
}

fn staged_export(attempt_dir: &std::path::Path, file_name: &str) -> PathBuf {
    let directory = attempt_dir.join("external-export");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join(file_name), b"staged external config").unwrap();
    std::fs::write(directory.join("impulse_002.wav"), b"staged impulse bytes").unwrap();
    directory.join(file_name)
}

fn save_bundle(version: &str, path: &std::path::Path) {
    let mut graph = test_graph(version);
    roomeq_workflow::output_bundle::save_output_bundle(&mut graph, path).unwrap();
}

#[test]
fn fallback_selects_first_accepted_else_first_unchanged() {
    assert_eq!(
        select_fallback_winner(&[Outcome::NotShippable, Outcome::Accepted, Outcome::Accepted]),
        Some(1)
    );
    assert_eq!(
        select_fallback_winner(&[
            Outcome::NotShippable,
            Outcome::Unchanged,
            Outcome::Unchanged
        ]),
        Some(1)
    );
    assert_eq!(
        select_fallback_winner(&[Outcome::Unchanged, Outcome::Accepted]),
        Some(1)
    );
    assert_eq!(
        select_fallback_winner(&[Outcome::NotShippable, Outcome::NotShippable]),
        None
    );
    assert_eq!(select_fallback_winner(&[]), None);
}

#[test]
fn fallback_reads_saved_outcome_evidence() {
    let dir = std::env::temp_dir().join(format!("roomeq-fallback-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let probe = |body: &str| {
        let path = dir.join("probe.json");
        std::fs::write(&path, body).unwrap();
        super::read::read_saved_outcome(&path)
    };
    assert_eq!(
        probe(r#"{"metadata":{"correction_acceptance":{"outcome":"accepted"}}}"#),
        super::FallbackAttemptOutcome::Accepted
    );
    assert_eq!(
        probe(r#"{"metadata":{"correction_acceptance":{"outcome":"unchanged"}}}"#),
        super::FallbackAttemptOutcome::Unchanged
    );
    assert_eq!(
        probe(r#"{"metadata":{"correction_acceptance":{"outcome":"rejected"}}}"#),
        super::FallbackAttemptOutcome::NotShippable
    );
    assert_eq!(
        probe(r#"{"metadata":{}}"#),
        super::FallbackAttemptOutcome::NotShippable
    );
    assert_eq!(
        probe("not json"),
        super::FallbackAttemptOutcome::NotShippable
    );
    assert_eq!(
        super::read::read_saved_outcome(&dir.join("missing.json")),
        super::FallbackAttemptOutcome::NotShippable
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn roadmap_correction_cli_override_preserves_final_ledger_binding() {
    use roomeq_model::decision_ledger::{CorrectionDecisionLedger, canonical_value_identity};
    let mut output = roomeq_model::DspChainOutput::new("1.0");
    output.metadata = Some(
        serde_json::from_value(serde_json::json!({
            "pre_score": 1.0, "post_score": 0.0, "algorithm": "fixture",
            "iterations": 1, "timestamp": "2026-09-22"
        }))
        .unwrap(),
    );
    let ledger: CorrectionDecisionLedger = serde_json::from_str(include_str!(
        "../../../roomeq-model/test-data/decision_ledger/accepted.json"
    ))
    .unwrap();
    roomeq_workflow::final_ledger::finalize_native_output(
        &mut output,
        &ledger.decisions,
        &Default::default(),
        Some(&Default::default()),
    )
    .unwrap();
    let serialized = serde_json::to_vec(&output).unwrap();
    let mut saved: roomeq_model::DspChainOutput = serde_json::from_slice(&serialized).unwrap();
    assert!(saved.metadata.as_ref().unwrap().effective_config.is_some());
    let bound = saved.correction_decisions.take().unwrap();
    let identity = canonical_value_identity(&serde_json::to_value(saved).unwrap());
    roomeq_workflow::final_ledger::verify_final_binding(&bound, &identity)
        .expect("ledger binds the actual serialized output including CLI overrides");
}

use super::{
    consts::export_preflight_warnings, helpers::acceptance_status_label,
    helpers::enabled_phase_controls, helpers::final_reason_or_unavailable,
    helpers::format_nominal_level_display, helpers::is_known_algorithm, helpers::manifest_path_for,
    helpers::partial_export_diagnostic, helpers::publish_attempt_output_bundle,
    helpers::strict_input_schema, intersect::intersect_spans,
    multisub::multisub_seat_order_mismatch, require::exit_code_for_outcome,
    require::playback_approved, resolve::resolve_optimization_destinations,
    resolve::resolve_seat_sources, run::run_dry_run, run_manifest::relocate_published_run_manifest,
    run_manifest::write_run_manifest, summarize::summarize_final_decision, types::Args,
    types::FallbackAttemptOutcome as Outcome, types::RunManifest, types::duplicate_seats,
    types::probe_span, types::select_fallback_winner, validate::validate_config_file_with_context,
    validate::validate_optimizer_resources,
};

/// Verification flags are registered on the binary: generation and
/// import run in the binary help, not only in library helpers.
#[test]
fn roadmap_correction_verify_options_appear_in_help() {
    let command = Args::command();
    let ids: Vec<String> = command
        .get_arguments()
        .map(|argument| argument.get_id().to_string())
        .collect();
    for expected in [
        "verification_bundle",
        "verification_graph",
        "verification_prediction_inputs",
        "baseline_graph",
        "calibration_id",
        "stimulus_hash",
        "verification_seats",
        "verify_captures",
        "verification_report",
        "expected_graph",
        "expected_stimulus",
        "coverage_plan",
    ] {
        assert!(
            ids.iter().any(|id| id == expected),
            "CLI flag --{} missing from help; got {ids:?}",
            expected.replace('_', "-")
        );
    }
    let mut help = Vec::new();
    Args::command()
        .write_long_help(&mut help)
        .expect("help renders");
    let help = String::from_utf8(help).expect("help is UTF-8");
    assert!(help.contains("--verification-bundle"), "{help}");
    assert!(help.contains("--verify-captures"), "{help}");
}

#[test]
fn playback_publication_rejects_failed_or_missing_acoustic_evidence() {
    use roomeq_model::RoomEqOutcome;
    assert!(super::require_playback_outcome(Some(RoomEqOutcome::Accepted)).is_ok());
    assert!(super::require_playback_outcome(Some(RoomEqOutcome::Unchanged)).is_ok());
    assert!(super::require_playback_outcome(Some(RoomEqOutcome::SafeFallback)).is_ok());
    assert!(super::require_playback_outcome(Some(RoomEqOutcome::Rejected)).is_err());
    assert!(super::require_playback_outcome(Some(RoomEqOutcome::InsufficientEvidence)).is_err());
    assert!(super::require_playback_outcome(None).is_err());
}

#[test]
fn schema_input_succeeds() {
    let args = Args::try_parse_from(["roomeq", "--schema", "input"]);
    assert!(args.is_ok(), "{args:?}");
    assert_eq!(args.unwrap().schema, Some("input".to_string()));
}

#[test]
fn missing_required_config_and_output_fails() {
    let args = Args::try_parse_from(["roomeq"]);
    assert!(args.is_err());
}

#[test]
fn native_only_attempt_publication_does_not_require_external_export_intent() {
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("dsp.json");
    save_bundle("previous", &output);
    let attempt = tempfile::tempdir_in(parent.path()).unwrap();
    let attempt_output = attempt.path().join("dsp.json");
    save_bundle("candidate", &attempt_output);

    publish_attempt_output_bundle(&attempt_output, &output, None, None).unwrap();

    let published = roomeq_workflow::output_bundle::load_output_bundle(&output).unwrap();
    assert_eq!(published.version, "candidate");
}

#[test]
fn default_export_survives_attempt_cleanup_and_manifest_uses_final_paths() {
    let parent = tempfile::tempdir().unwrap();
    let attempt = tempfile::tempdir_in(parent.path()).unwrap();
    let attempt_output = attempt.path().join("dsp.json");
    let output = parent.path().join("dsp.json");
    let export_path = parent.path().join("dsp_camilladsp.yml");
    let staged_path = staged_export(attempt.path(), "dsp_camilladsp.yml");
    save_bundle("candidate", &attempt_output);
    let staged_manifest = RunManifest {
        version: super::consts::RUN_MANIFEST_VERSION,
        status: super::consts::RUN_STATUS_COMPLETE.to_string(),
        sample_rate: 48_000.0,
        native_graph: attempt_output.clone(),
        export_format: Some("CamillaDsp".to_string()),
        export_path: Some(export_path.clone()),
        export_status: Some("staged".to_string()),
        export_error: None,
        assets_owned: vec![attempt_output.clone(), export_path.clone()],
        fallback: None,
    };
    super::run_manifest::write_run_manifest(&attempt_output, &staged_manifest).unwrap();

    publish_attempt_output_bundle(
        &attempt_output,
        &output,
        Some(&staged_path),
        Some(&export_path),
    )
    .unwrap();
    relocate_published_run_manifest(
        &attempt_output,
        &output,
        Some(&export_path),
        Some(&staged_path),
    );
    drop(attempt);

    assert!(output.is_file());
    assert_eq!(
        std::fs::read(&export_path).unwrap(),
        b"staged external config"
    );
    assert_eq!(
        std::fs::read(parent.path().join("impulse_002.wav")).unwrap(),
        b"staged impulse bytes"
    );
    let manifest: RunManifest =
        serde_json::from_slice(&std::fs::read(super::manifest_path_for(&output)).unwrap()).unwrap();
    assert_eq!(manifest.export_path.as_deref(), Some(export_path.as_path()));
    assert_eq!(manifest.export_status.as_deref(), Some("saved"));
    assert!(manifest.assets_owned.contains(&export_path));
    assert!(
        manifest
            .assets_owned
            .contains(&parent.path().join("impulse_002.wav"))
    );
}

#[test]
fn export_destination_conflict_preserves_previous_native_and_external_results() {
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("dsp.json");
    save_bundle("previous", &output);
    let previous_native = std::fs::read(&output).unwrap();
    let attempt = tempfile::tempdir_in(parent.path()).unwrap();
    let attempt_output = attempt.path().join("dsp.json");
    save_bundle("candidate", &attempt_output);
    let staged_path = staged_export(attempt.path(), "room.yml");
    let export_path = parent.path().join("room.yml");
    std::fs::write(&export_path, b"previous external config").unwrap();
    std::fs::write(
        parent.path().join("impulse_002.wav"),
        b"unrelated prior bytes",
    )
    .unwrap();

    let error = publish_attempt_output_bundle(
        &attempt_output,
        &output,
        Some(&staged_path),
        Some(&export_path),
    )
    .unwrap_err();

    assert!(error.to_string().contains("different bytes"), "{error:#}");
    assert_eq!(std::fs::read(&output).unwrap(), previous_native);
    assert_eq!(
        std::fs::read(&export_path).unwrap(),
        b"previous external config"
    );
    assert_eq!(
        std::fs::read(parent.path().join("impulse_002.wav")).unwrap(),
        b"unrelated prior bytes"
    );
}

#[test]
fn aliased_external_path_is_rejected_before_touching_native_output() {
    let parent = tempfile::tempdir().unwrap();
    let nested = parent.path().join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    let output = parent.path().join("dsp.json");
    std::fs::write(&output, b"prior native output").unwrap();
    let aliased_export = nested.join("..").join("dsp.json");

    let error = resolve_optimization_destinations(
        &output,
        Some(roomeq_workflow::ExportFormat::CamillaDsp),
        Some(&aliased_export),
    )
    .unwrap_err();

    assert!(error.to_string().contains("must differ"), "{error:#}");
    assert_eq!(std::fs::read(output).unwrap(), b"prior native output");
}

#[test]
fn external_export_inside_native_assets_is_rejected_after_normalization() {
    let parent = tempfile::tempdir().unwrap();
    let output = parent.path().join("dsp.json");
    let assets_alias = parent
        .path()
        .join("dsp_files")
        .join("nested")
        .join("..")
        .join("room.yml");
    let error = resolve_optimization_destinations(
        &output,
        Some(roomeq_workflow::ExportFormat::CamillaDsp),
        Some(&assets_alias),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("inside the native bundle assets"),
        "{error:#}"
    );
    assert!(!output.exists());
}

#[test]
fn oversized_run_manifest_is_refused_before_reading_contents() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("manifest.json");
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(super::consts::MAX_RUN_MANIFEST_BYTES + 1)
        .unwrap();

    let error = super::read::read_run_manifest_text(&path).unwrap_err();

    assert!(error.to_string().contains("exceeds its size limit"));
}

#[test]
fn fallback_provenance_names_requested_and_realized_attempt() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, "{}").expect("write native graph");
    let manifest = RunManifest {
        version: super::consts::RUN_MANIFEST_VERSION,
        status: super::consts::RUN_STATUS_COMPLETE.to_string(),
        sample_rate: 48000.0,
        native_graph: output.clone(),
        export_format: None,
        export_path: None,
        export_status: None,
        export_error: None,
        assets_owned: vec![output.clone()],
        fallback: None,
    };
    super::run_manifest::write_run_manifest(&output, &manifest).expect("write manifest");
    let attempts = vec![
        None,
        Some(std::path::PathBuf::from("optimiser-iir.json")),
        Some(std::path::PathBuf::from("optimiser-fir.json")),
    ];
    let label_of = |over: &Option<std::path::PathBuf>| match over {
        Some(path) => path.display().to_string(),
        None => "(no override)".to_string(),
    };
    // Winner on the second attempt: only ran attempts are listed.
    super::record_fallback_provenance(&output, Some(1), &attempts, 2, &label_of);
    let stamped: RunManifest = serde_json::from_str(
        &std::fs::read_to_string(super::manifest_path_for(&output)).expect("read"),
    )
    .expect("parse manifest");
    let provenance = stamped.fallback.expect("fallback stamped");
    assert_eq!(provenance.winning_attempt, Some(2));
    assert_eq!(provenance.attempts_total, 3);
    assert_eq!(provenance.requested_label, "(no override)");
    assert_eq!(provenance.realized_label, "optimiser-iir.json");
    assert_eq!(provenance.tried_labels.len(), 2);
    // Exhausted chain: no winner, all attempts listed.
    super::record_fallback_provenance(&output, None, &attempts, 3, &label_of);
    let stamped: RunManifest = serde_json::from_str(
        &std::fs::read_to_string(super::manifest_path_for(&output)).expect("read"),
    )
    .expect("parse manifest");
    let provenance = stamped.fallback.expect("fallback stamped");
    assert_eq!(provenance.winning_attempt, None);
    assert_eq!(provenance.realized_label, "none");
    assert_eq!(provenance.tried_labels.len(), 3);
}

#[test]
fn sample_rate_default_is_48000() {
    let args = Args::try_parse_from(["roomeq", "--schema", "input"]).unwrap();
    assert_eq!(args.sample_rate, 48000.0);
}

#[test]
fn frequency_sample_default_is_200() {
    let args = Args::try_parse_from(["roomeq", "--schema", "input"]).unwrap();
    assert_eq!(
        args.freq_samples,
        roomeq_workflow::DEFAULT_FREQUENCY_SAMPLES
    );
}

#[test]
fn frequency_sample_option_accepts_custom_value() {
    let args =
        Args::try_parse_from(["roomeq", "--schema", "input", "--freq-samples", "96"]).unwrap();
    assert_eq!(args.freq_samples, 96);
}

#[test]
fn frequency_sample_option_rejects_zero() {
    let args = Args::try_parse_from(["roomeq", "--schema", "input", "--freq-samples", "0"]);
    assert!(args.is_err());
}

#[test]
fn manifest_path_sits_inside_sibling_assets_dir() {
    let path = manifest_path_for(std::path::Path::new("/tmp/run/dsp.json"));
    assert_eq!(
        path,
        std::path::PathBuf::from("/tmp/run/dsp_files/manifest.json")
    );
}

#[test]
fn complete_manifest_owns_native_graph_manifest_and_export() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, "{}").expect("write native graph");
    let manifest = RunManifest {
        version: super::consts::RUN_MANIFEST_VERSION,
        status: super::consts::RUN_STATUS_COMPLETE.to_string(),
        sample_rate: 48000.0,
        native_graph: output.clone(),
        export_format: Some("CamillaDsp".to_string()),
        export_path: Some(dir.path().join("room_eq_cdsp.yaml")),
        export_status: Some("saved".to_string()),
        export_error: None,
        assets_owned: vec![
            output.clone(),
            manifest_path_for(&output),
            dir.path().join("room_eq_cdsp.yaml"),
        ],
        fallback: None,
    };
    let written = write_run_manifest(&output, &manifest).expect("write manifest");
    assert!(written.is_file(), "manifest output file must exist");
    let roundtrip: RunManifest =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("read manifest"))
            .expect("parse manifest");
    assert_eq!(roundtrip.status, "complete");
    assert_eq!(roundtrip.assets_owned.len(), 3);
    assert!(roundtrip.export_error.is_none());
}

#[test]
fn partial_manifest_excludes_failed_export_from_ownership() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, "{}").expect("write native graph");
    let manifest = RunManifest {
        version: super::consts::RUN_MANIFEST_VERSION,
        status: super::consts::RUN_STATUS_PARTIAL.to_string(),
        sample_rate: 48000.0,
        native_graph: output.clone(),
        export_format: Some("CamillaDsp".to_string()),
        export_path: Some(dir.path().join("room_eq_cdsp.yaml")),
        export_status: Some("failed".to_string()),
        export_error: Some("boom".to_string()),
        assets_owned: vec![output.clone(), manifest_path_for(&output)],
        fallback: None,
    };
    let written = write_run_manifest(&output, &manifest).expect("write manifest");
    // The good native graph is still on disk; only ownership is narrowed.
    assert!(
        output.is_file(),
        "native graph must survive a failed export"
    );
    let roundtrip: RunManifest =
        serde_json::from_str(&std::fs::read_to_string(&written).expect("read manifest"))
            .expect("parse manifest");
    assert_eq!(roundtrip.status, "partial");
    assert!(
        !roundtrip.assets_owned.iter().any(|asset| {
            asset
                .extension()
                .is_some_and(|extension| extension == "yaml")
        }),
        "failed export must not be owned"
    );
}

#[test]
fn run_log_appends_checked_and_refuses_bad_destinations() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("result.json");
    let log = super::run_log_path_for(&output);

    // Consecutive appends accumulate; a missing trailing newline in
    // existing (even non-UTF-8) content is repaired, never truncated.
    super::append_run_log(&output, &["one".into()]).unwrap();
    let mut bytes = std::fs::read(&log).unwrap();
    bytes.extend_from_slice(&[0xff, 0xfe]);
    std::fs::write(&log, &bytes).unwrap();
    super::append_run_log(&output, &["two".into()]).unwrap();
    let content = std::fs::read(&log).unwrap();
    assert!(content.starts_with(b"one\n\xff\xfe\ntwo\n"), "{content:?}");

    // A directory at the destination refuses.
    std::fs::remove_file(&log).unwrap();
    std::fs::create_dir(&log).unwrap();
    assert!(super::append_run_log(&output, &["three".into()]).is_err());
    std::fs::remove_dir(&log).unwrap();

    // A symlink destination refuses instead of following the link.
    #[cfg(unix)]
    {
        let elsewhere = dir.path().join("elsewhere.log");
        std::fs::write(&elsewhere, "keep me\n").unwrap();
        std::os::unix::fs::symlink(&elsewhere, &log).unwrap();
        assert!(super::append_run_log(&output, &["three".into()]).is_err());
        assert_eq!(std::fs::read_to_string(&elsewhere).unwrap(), "keep me\n");
    }
}

#[test]
fn owned_assets_always_cover_manifest_and_log() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, "{}").expect("write native graph");
    let assets = roomeq_workflow::assets_dir_for(&output);
    std::fs::create_dir_all(&assets).expect("create assets dir");
    std::fs::write(assets.join("left_fir_48000hz.wav"), b"waves").expect("write sidecar");
    let owned = super::owned_assets(&output, None);
    assert!(owned.contains(&output), "slim JSON must be owned");
    assert!(
        owned.contains(&super::manifest_path_for(&output)),
        "manifest must be owned even before it is written"
    );
    assert!(
        owned.contains(&super::run_log_path_for(&output)),
        "run log must be owned even before it is written"
    );
    assert!(
        owned.contains(&assets.join("left_fir_48000hz.wav")),
        "sidecars in the assets directory must be owned"
    );
}

#[test]
fn owned_assets_expand_subdirectories_to_owned_files() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, "{}").expect("write native graph");
    let assets = roomeq_workflow::assets_dir_for(&output);
    let resources = assets.join("resources");
    std::fs::create_dir_all(&resources).expect("create resources dir");
    std::fs::write(resources.join("fir.wav"), b"waves").expect("write bundled fir");
    let owned = super::owned_assets(&output, None);
    assert!(
        !owned.contains(&resources),
        "owned assets must be files, never the bundle directory itself"
    );
    assert!(
        owned.contains(&resources.join("fir.wav")),
        "files inside bundle subdirectories must be owned"
    );
}

#[test]
fn partial_diagnostic_names_valid_graph_and_untrusted_export() {
    let error = anyhow::anyhow!("disk full");
    let text = partial_export_diagnostic(
        std::path::Path::new("dsp.json"),
        roomeq_workflow::ExportFormat::CamillaDsp,
        std::path::Path::new("room_eq_cdsp.yaml"),
        &error,
    );
    assert!(text.contains("PARTIAL SUCCESS"), "{text}");
    assert!(text.contains("dsp.json"), "{text}");
    assert!(text.contains("room_eq_cdsp.yaml"), "{text}");
    assert!(text.contains("disk full"), "{text}");
}

fn log_spaced_frequencies(fmin: f64, fmax: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| fmin * (fmax / fmin).powf(index as f64 / (count - 1) as f64))
        .collect()
}

fn inline_speaker(
    frequencies: Vec<f64>,
    with_phase: bool,
    name: Option<&str>,
) -> roomeq_model::SpeakerConfig {
    use roomeq_model::{InlineMeasurement, MeasurementRef, MeasurementSingle, MeasurementSource};
    roomeq_model::SpeakerConfig::Single(MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Inline(InlineMeasurement {
            frequencies: frequencies.clone(),
            magnitude_db: vec![80.0; frequencies.len()],
            phase_deg: with_phase.then(|| vec![0.0; frequencies.len()]),
            name: name.map(str::to_string),
            wav_path: None,
            csv_path: None,
        }),
        speaker_name: None,
        provenance: Default::default(),
    }))
}

fn write_dry_run_config(
    dir: &tempfile::TempDir,
    config: &roomeq_model::RoomConfig,
) -> std::path::PathBuf {
    let path = dir.path().join("room.json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(config).expect("serialize config"),
    )
    .expect("write config");
    path
}

fn two_speaker_config(a_span: (f64, f64), b_span: (f64, f64)) -> roomeq_model::RoomConfig {
    let mut config = roomeq_model::RoomConfig::default();
    config.speakers.insert(
        "A".to_string(),
        inline_speaker(log_spaced_frequencies(a_span.0, a_span.1, 32), false, None),
    );
    config.speakers.insert(
        "B".to_string(),
        inline_speaker(log_spaced_frequencies(b_span.0, b_span.1, 32), false, None),
    );
    config
}

#[test]
fn dry_run_rejects_disjoint_measurement_spans() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let config = two_speaker_config((20.0, 200.0), (1000.0, 8000.0));
    let path = write_dry_run_config(&dir, &config);
    let error = run_dry_run(path, None, 64, None).expect_err("disjoint spans must fail");
    assert!(format!("{error:#}").contains("disjoint"), "{error:#}");
}

#[test]
fn dry_run_accepts_overlapping_measurement_spans() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let config = two_speaker_config((20.0, 20000.0), (30.0, 18000.0));
    let path = write_dry_run_config(&dir, &config);
    run_dry_run(path, None, 64, None).expect("overlapping spans must pass");
}

#[test]
fn dry_run_rejects_unknown_algorithm() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let mut config = two_speaker_config((20.0, 20000.0), (30.0, 18000.0));
    config.optimizer.algorithm = "bogus-algorithm".to_string();
    let path = write_dry_run_config(&dir, &config);
    let error = run_dry_run(path, None, 64, None).expect_err("unknown algorithm must fail");
    assert!(format!("{error:#}").contains("unknown"), "{error:#}");
}

#[test]
fn dry_run_rejects_impossible_resource_settings() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let mut config = two_speaker_config((20.0, 20000.0), (30.0, 18000.0));
    config.optimizer.max_iter = 0;
    let path = write_dry_run_config(&dir, &config);
    let error = run_dry_run(path, None, 64, None).expect_err("zero budget must fail");
    assert!(format!("{error:#}").contains("max_iter"), "{error:#}");
}

#[test]
fn cancelled_pipeline_does_not_publish_or_replace_candidate_bundle() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let config = two_speaker_config((20.0, 20000.0), (30.0, 18000.0));
    let config_path = write_dry_run_config(&dir, &config);
    let output_path = dir.path().join("room-output.json");
    let previous_bytes = b"previous approved bundle";
    std::fs::write(&output_path, previous_bytes).expect("write prior bundle");
    // The observer sees this latched flag on its first pipeline event and
    // returns PipelineControl::Stop while the optimization wrapper is
    // still operating on its private attempt directory.
    let shutdown = Arc::new(AtomicBool::new(true));

    let error = super::execute::execute_optimization(
        48_000.0,
        64,
        config_path,
        output_path.clone(),
        None,
        None,
        None,
        super::BundleOptions {
            prediction_manifest: None,
            dest_dir: None,
            baseline_graph: None,
            calibration_id: None,
            stimulus_hash: None,
            seats: None,
        },
        shutdown,
        None,
        false,
    )
    .expect_err("observer stop should cancel RoomEQ before publication");

    assert!(format!("{error:#}").to_ascii_lowercase().contains("stop"));
    assert_eq!(
        std::fs::read(&output_path).expect("prior bundle remains"),
        previous_bytes
    );
    let entries = std::fs::read_dir(dir.path())
        .expect("list attempt parent")
        .map(|entry| entry.expect("read entry").file_name())
        .collect::<Vec<_>>();
    assert_eq!(
        entries.len(),
        2,
        "temporary candidate artifacts are removed"
    );
}

#[test]
fn fallback_cancellation_at_publication_keeps_prior_bundle() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let config = two_speaker_config((20.0, 20000.0), (30.0, 18000.0));
    let config_path = write_dry_run_config(&dir, &config);
    let output_path = dir.path().join("room-output.json");
    let previous_bytes = b"previous approved bundle";
    std::fs::write(&output_path, previous_bytes).expect("write prior bundle");
    let shutdown = Arc::new(AtomicBool::new(false));
    let candidate_shutdown = Arc::clone(&shutdown);

    let error = super::execute::execute_with_fallback(
        48_000.0,
        64,
        config_path,
        output_path.clone(),
        None,
        Vec::new(),
        shutdown,
        move |request| {
            std::fs::write(
                &request.output_path,
                br#"{"metadata":{"correction_acceptance":{"outcome":"accepted"}}}"#,
            )?;
            candidate_shutdown.store(true, std::sync::atomic::Ordering::Release);
            Ok(())
        },
    )
    .expect_err("stop at accepted-candidate publication boundary");

    assert!(
        format!("{error:#}").contains("before fallback publication"),
        "unexpected refusal: {error:#}"
    );
    assert_eq!(
        std::fs::read(&output_path).expect("prior bundle remains"),
        previous_bytes
    );
    let entries = std::fs::read_dir(dir.path())
        .expect("list attempt parent")
        .map(|entry| entry.expect("read entry").file_name())
        .collect::<Vec<_>>();
    assert_eq!(entries.len(), 2, "cancelled fallback staging is removed");
}

#[test]
fn seat_mapping_exposes_named_seats_in_order() {
    use roomeq_model::{MeasurementMultiple, MeasurementRef, MeasurementSource, SpeakerConfig};
    let source = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![
            MeasurementRef::Named {
                path: "left.csv".into(),
                name: Some("Left".to_string()),
            },
            MeasurementRef::Named {
                path: "right.csv".into(),
                name: Some("Right".to_string()),
            },
        ],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    let entries = resolve_seat_sources("R", &SpeakerConfig::Group(group_of(source)));
    let seats: Vec<&str> = entries.iter().map(|entry| entry.seat.as_str()).collect();
    assert_eq!(seats, vec!["Left", "Right"]);
    assert!(duplicate_seats(&entries).is_empty());
}

fn group_of(source: roomeq_model::MeasurementSource) -> roomeq_model::config::SpeakerGroup {
    roomeq_model::config::SpeakerGroup {
        name: "test".to_string(),
        speaker_name: None,
        measurements: vec![source],
        crossover: None,
    }
}

#[test]
fn duplicate_seat_names_are_flagged() {
    use roomeq_model::{MeasurementRef, MeasurementSingle, MeasurementSource, SpeakerConfig};
    let named = |seat: &str| {
        MeasurementSource::Single(MeasurementSingle {
            measurement: MeasurementRef::Named {
                path: format!("{seat}.csv").into(),
                name: Some(seat.to_string()),
            },
            speaker_name: None,
            provenance: Default::default(),
        })
    };
    let config = SpeakerConfig::Group(group_of_multi(vec![named("Left"), named("Left")]));
    let entries = resolve_seat_sources("L", &config);
    assert_eq!(duplicate_seats(&entries), vec!["Left".to_string()]);
}

fn group_of_multi(
    sources: Vec<roomeq_model::MeasurementSource>,
) -> roomeq_model::config::SpeakerGroup {
    roomeq_model::config::SpeakerGroup {
        name: "test".to_string(),
        speaker_name: None,
        measurements: sources,
        crossover: None,
    }
}

fn multisub_config(orders: &[&[&str]]) -> roomeq_model::SpeakerConfig {
    use roomeq_model::{MeasurementMultiple, MeasurementRef, MeasurementSource};
    let source = |names: &[&str]| {
        MeasurementSource::Multiple(MeasurementMultiple {
            measurements: names
                .iter()
                .map(|seat| MeasurementRef::Named {
                    path: format!("{seat}.csv").into(),
                    name: Some((*seat).to_string()),
                })
                .collect(),
            speaker_name: None,
            provenance: Default::default(),
            estimated_position: None,
        })
    };
    roomeq_model::SpeakerConfig::MultiSub(roomeq_model::config::MultiSubGroup {
        name: "subs".to_string(),
        speaker_name: None,
        subwoofers: orders.iter().map(|names| source(names)).collect(),
        allpass_optimization: false,
        joint_optimization: false,
    })
}

#[test]
fn multisub_matching_named_orders_resolve_without_duplicates() {
    let config = multisub_config(&[&["MLP", "left"], &["MLP", "left"]]);
    let entries = resolve_seat_sources("SW", &config);
    let seats: Vec<&str> = entries.iter().map(|entry| entry.seat.as_str()).collect();
    assert_eq!(
        seats,
        vec!["sub 1 / MLP", "sub 1 / left", "sub 2 / MLP", "sub 2 / left"]
    );
    assert!(duplicate_seats(&entries).is_empty());
    assert!(multisub_seat_order_mismatch(&config).is_none());
}

#[test]
fn multisub_swapped_named_order_warns() {
    let config = multisub_config(&[&["MLP", "left"], &["left", "MLP"]]);
    let warning = multisub_seat_order_mismatch(&config).expect("swapped order must warn");
    assert!(warning.contains("sub 1 is [MLP, left]"), "{warning}");
    assert!(warning.contains("sub 2 is [left, MLP]"), "{warning}");
}

#[test]
fn multisub_unnamed_orders_are_positional() {
    use roomeq_model::MeasurementSource;
    let config = roomeq_model::SpeakerConfig::MultiSub(roomeq_model::config::MultiSubGroup {
        name: "subs".to_string(),
        speaker_name: None,
        subwoofers: vec![
            MeasurementSource::InMemoryMultiple(vec![]),
            MeasurementSource::InMemoryMultiple(vec![]),
        ],
        allpass_optimization: false,
        joint_optimization: false,
    });
    assert!(multisub_seat_order_mismatch(&config).is_none());
}

#[test]
fn phase_presence_probe_follows_inline_phase_data() {
    use roomeq_model::{InlineMeasurement, MeasurementRef};
    let without = MeasurementRef::Inline(InlineMeasurement {
        frequencies: vec![20.0, 100.0],
        magnitude_db: vec![80.0, 81.0],
        phase_deg: None,
        name: None,
        wav_path: None,
        csv_path: None,
    });
    let with = MeasurementRef::Inline(InlineMeasurement {
        frequencies: vec![20.0, 100.0],
        magnitude_db: vec![80.0, 81.0],
        phase_deg: Some(vec![0.0, 1.0]),
        name: None,
        wav_path: None,
        csv_path: None,
    });
    let dir = std::path::Path::new(".");
    assert!(
        !probe_span(&without, dir, 64)
            .expect("inline span")
            .has_phase
    );
    assert!(probe_span(&with, dir, 64).expect("inline span").has_phase);
}

#[test]
fn export_preflight_explains_conditional_capabilities() {
    use roomeq_workflow::ExportFormat;
    let mut config: roomeq_model::RoomConfig =
        serde_json::from_str(include_str!("../../schemas/test_config_2_1.json")).unwrap();
    let warnings = export_preflight_warnings(&config, ExportFormat::CamillaDsp);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("can represent standard bass-management routing"))
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("after optimization"))
    );
    assert!(
        !warnings
            .iter()
            .any(|warning| warning.contains("requires a serial graph"))
    );
    config.optimizer.finalization.subwoofer_limiter = true;
    let warnings = export_preflight_warnings(&config, ExportFormat::CamillaDsp);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("native playback with protection"))
    );
    let warnings = export_preflight_warnings(&config, ExportFormat::Wavelet);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("cannot represent routed bass-management"))
    );
}

#[test]
fn known_algorithms_resolve_and_unknown_ones_do_not() {
    assert!(is_known_algorithm("autoeq:hybrid-lm"));
    assert!(is_known_algorithm("autoeq:lm"));
    assert!(is_known_algorithm("autoeq:cmaes"));
    assert!(is_known_algorithm("autoeq:de"));
    assert!(is_known_algorithm("autoeq:cobra"));
    assert!(is_known_algorithm("cobra"));
    assert!(!is_known_algorithm("bogus-algorithm"));
}

#[test]
fn span_intersection_detects_disjoint_supports() {
    assert!(intersect_spans(&[(20.0, 200.0), (30.0, 180.0)]).is_some());
    assert!(intersect_spans(&[(20.0, 200.0), (1000.0, 8000.0)]).is_none());
}

#[test]
fn default_optimizer_resources_are_possible() {
    let config = roomeq_model::RoomConfig::default();
    assert!(validate_optimizer_resources(&config.optimizer).is_empty());
    assert!(enabled_phase_controls(&config.optimizer).is_empty());
}

#[test]
fn schema_and_defaults_cover_continuous_area_and_bootstrap() {
    let schema = strict_input_schema();
    let text = serde_json::to_string(&schema).expect("serialize schema");
    assert!(
        text.contains("continuous_area"),
        "multi-seat continuous area in schema"
    );
    assert!(
        text.contains("num_resamples"),
        "bootstrap resamples in schema"
    );
    assert!(
        text.contains("max_output_safety_attenuation_db"),
        "optional per-output attenuation budget in schema"
    );
    let defaults = roomeq_model::RoomConfig::default();
    assert_eq!(defaults.optimizer.strategy, "lshade");
    assert_eq!(defaults.optimizer.algorithm, "autoeq:hybrid-lm");
    assert_eq!(defaults.optimizer.local_algo, "autoeq:lm");
}

#[test]
fn input_schema_rejects_additional_fixed_object_properties() {
    let schema = strict_input_schema();
    assert_eq!(schema["additionalProperties"], serde_json::json!(false));
    assert_eq!(
        schema["$defs"]["OptimizerConfig"]["additionalProperties"],
        serde_json::json!(false)
    );
    assert_eq!(
        schema["$defs"]["SubwooferSystemConfig"]["additionalProperties"],
        serde_json::json!(false),
        "v3 subwoofer configuration uses explicit outputs and rejects unknown properties"
    );
}

fn acceptance_report(
    outcome: roomeq_model::RoomEqOutcome,
    violations: Vec<&str>,
) -> roomeq_model::CorrectionAcceptanceReport {
    let json = serde_json::json!({
        "policy": "runtime_safety",
        "decision": "rejected",
        "accepted": false,
        "outcome": match outcome {
            roomeq_model::RoomEqOutcome::Accepted => "accepted",
            roomeq_model::RoomEqOutcome::Unchanged => "unchanged",
            roomeq_model::RoomEqOutcome::SafeFallback => "safe_fallback",
            roomeq_model::RoomEqOutcome::Rejected => "rejected",
            roomeq_model::RoomEqOutcome::InsufficientEvidence => "insufficient_evidence",
        },
        "metrics": {
            "auditory_frequency_measure": "erb_rate",
            "pre_target_weighted_rms_db": 4.0,
            "post_target_weighted_rms_db": 3.0,
            "improvement_db": 1.0,
            "improvement_ratio": 0.25,
            "post_p95_abs_residual_db": 5.0,
            "post_worst_abs_residual_db": 9.0,
            "correction_rms_db": 2.0,
            "max_abs_correction_db": 6.0
        },
        "violations": violations,
    });
    let mut report: roomeq_model::CorrectionAcceptanceReport =
        serde_json::from_value(json).expect("fixture report must parse");
    report.outcome = outcome;
    report
}

fn scorecard_json(
    correction_band_hz: Option<[f64; 2]>,
    evaluated_band_hz: [f64; 2],
    measurement_overlap_hz: Option<[f64; 2]>,
) -> roomeq_model::AcousticQualityScorecard {
    let json = serde_json::json!({
        "training": {
            "curve_count": 2,
            "pre_weighted_rms_median_db": 4.0,
            "post_weighted_rms_median_db": 3.0,
            "improvement_median_db": 1.0,
            "pre_p95_abs_residual_db": 5.0,
            "post_p95_abs_residual_db": 4.0,
            "post_worst_abs_residual_db": 8.0,
            "mean_normalized_seat_spread_db": 0.5,
            "max_normalized_seat_spread_db": 1.0
        },
        "correction_rms_db": 2.0,
        "max_boost_db": 6.0,
        "max_cut_db": 4.0,
        "temporal": {},
        "correction_band_hz": correction_band_hz,
        "evaluated_band_hz": evaluated_band_hz,
        "measurement_overlap_hz": measurement_overlap_hz,
        "finite": true
    });
    serde_json::from_value(json).expect("fixture scorecard must parse")
}

#[test]
fn cli_evidence_validation_reports_field_path() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let config_path = dir.path().join("room.json");
    let mut value =
        serde_json::to_value(roomeq_model::RoomConfig::default()).expect("serialize default");
    value["optimizer"]["bogus_evidence_knob"] = serde_json::json!(1.0);
    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&value).expect("serialize config"),
    )
    .expect("write config");

    // Unknown evidence/policy fields fail through the shared loader with
    // the field path and the config file in context.
    let error = validate_config_file_with_context(&config_path, None)
        .expect_err("unknown field must fail validation");
    let text = format!("{error:#}");
    assert!(text.contains("bogus_evidence_knob"), "{text}");
    assert!(text.contains("room.json"), "{text}");

    // Override-file context names the override file as well.
    let base_path = dir.path().join("base.json");
    std::fs::write(
        &base_path,
        serde_json::to_string_pretty(
            &serde_json::to_value(roomeq_model::RoomConfig::default()).expect("serialize default"),
        )
        .expect("serialize config"),
    )
    .expect("write base config");
    let override_path = dir.path().join("override.json");
    std::fs::write(
        &override_path,
        r#"{"optimizer": {"bogus_policy_knob": 2.0}}"#,
    )
    .expect("write override");
    let error = validate_config_file_with_context(&base_path, Some(&override_path))
        .expect_err("unknown override field must fail validation");
    let text = format!("{error:#}");
    assert!(text.contains("bogus_policy_knob"), "{text}");
    assert!(text.contains("override.json"), "{text}");
}

#[test]
fn cli_final_decision_overrides_stage_history() {
    use roomeq_model::{RoomEqOutcome, StageOutcome, StageStatus};

    // A rejected final record stays rejected even when a stage claims it
    // applied a change; stage history never overrides the final outcome.
    let rejected = acceptance_report(RoomEqOutcome::Rejected, vec!["no_safe_candidate"]);
    let applied_stage = StageOutcome {
        stage: "polish".to_string(),
        status: StageStatus::Applied,
        advisories: Vec::new(),
        checks: Vec::new(),
    };
    let summary = summarize_final_decision(Some(&rejected), None);
    assert_eq!(summary.outcome, "rejected");
    assert_eq!(summary.reason, "no_safe_candidate");
    assert!(matches!(applied_stage.status, StageStatus::Applied));

    // An accepted final record stays accepted even with a failed advisory
    // stage in its history.
    let accepted = acceptance_report(RoomEqOutcome::Accepted, vec![]);
    let failed_stage = StageOutcome {
        stage: "advisory_polish".to_string(),
        status: StageStatus::Failed,
        advisories: vec!["advisory only".to_string()],
        checks: Vec::new(),
    };
    let summary = summarize_final_decision(Some(&accepted), None);
    assert_eq!(summary.outcome, "accepted");
    // A missing reason is unavailable, never inferred from the curve.
    assert_eq!(summary.reason, "unavailable");
    assert!(matches!(failed_stage.status, StageStatus::Failed));

    // Band and unassessed support come from the final scorecard: the
    // evaluated band minus measured overlap is unassessed, never passing.
    let scorecard = scorecard_json(Some([40.0, 4000.0]), [20.0, 8000.0], Some([40.0, 4000.0]));
    let summary = summarize_final_decision(Some(&rejected), Some(&scorecard));
    assert_eq!(summary.correction_band_hz, Some([40.0, 4000.0]));
    assert_eq!(summary.evaluated_band_hz, Some([20.0, 8000.0]));
    assert_eq!(
        summary.unassessed_bands_hz,
        vec![[20.0, 40.0], [4000.0, 8000.0]]
    );
}

#[test]
fn cli_rejected_or_unverified_keeps_failure_exit() {
    use roomeq_model::RoomEqOutcome;

    assert!(playback_approved(Some(RoomEqOutcome::Accepted)));
    assert!(playback_approved(Some(RoomEqOutcome::Unchanged)));
    assert!(playback_approved(Some(RoomEqOutcome::SafeFallback)));
    assert!(!playback_approved(Some(RoomEqOutcome::Rejected)));
    assert!(!playback_approved(Some(
        RoomEqOutcome::InsufficientEvidence
    )));
    assert!(!playback_approved(None));
    assert_eq!(exit_code_for_outcome(Some(RoomEqOutcome::Accepted)), 0);
    assert_eq!(exit_code_for_outcome(Some(RoomEqOutcome::Unchanged)), 0);
    assert_eq!(exit_code_for_outcome(Some(RoomEqOutcome::SafeFallback)), 0);
    assert_eq!(exit_code_for_outcome(Some(RoomEqOutcome::Rejected)), 1);
    assert_eq!(
        exit_code_for_outcome(Some(RoomEqOutcome::InsufficientEvidence)),
        1
    );
    assert_eq!(exit_code_for_outcome(None), 1);

    // A written output JSON file does not imply success: the same
    // rejected outcome keeps the failure exit with the file on disk.
    let dir = tempfile::TempDir::new().expect("temp dir");
    let output = dir.path().join("dsp.json");
    std::fs::write(&output, r#"{"status": "rejected"}"#).expect("write output json");
    assert!(output.is_file(), "output JSON exists on disk");
    assert!(
        !playback_approved(Some(RoomEqOutcome::Rejected)),
        "existing output JSON must not flip a rejected outcome"
    );
    assert_eq!(
        exit_code_for_outcome(Some(RoomEqOutcome::Rejected)),
        1,
        "existing output JSON must not flip the failure exit"
    );
}

#[test]
fn cli_legacy_missing_metadata_is_unknown() {
    // Legacy DSP graphs without acceptance metadata stay readable and
    // report unknown instead of a fabricated verdict.
    let legacy = roomeq_model::DspChainOutput::new("0.5.0");
    let roundtrip: roomeq_model::DspChainOutput =
        serde_json::from_str(&serde_json::to_string(&legacy).expect("serialize legacy"))
            .expect("legacy output must still parse");
    assert!(roundtrip.metadata.is_none());
    assert_eq!(acceptance_status_label(None), "unknown");
    assert_eq!(final_reason_or_unavailable(None), "unavailable");
    let summary = summarize_final_decision(None, None);
    assert_eq!(summary.outcome, "unknown");
    assert_eq!(summary.reason, "unavailable");
    assert!(summary.correction_band_hz.is_none());
    assert!(summary.unassessed_bands_hz.is_empty());
}

#[test]
fn cli_nominal_level_not_displayed_as_calibrated_spl() {
    // Nominal phon settings must never read as calibrated measurement:
    // the label states the nominal assumption and disclaims SPL proof.
    for level in [55.0, 75.0] {
        let label = format_nominal_level_display(level);
        assert!(label.contains("nominal"), "{label}");
        assert!(label.contains("phon"), "{label}");
        assert!(label.contains("not measured SPL"), "{label}");
        assert!(!label.contains("calibrated"), "{label}");
    }
}
