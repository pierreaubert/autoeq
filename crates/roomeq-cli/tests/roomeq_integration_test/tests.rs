
use super::common::binary_runner::run_roomeq;
#[cfg(unix)]
use super::consts::ROOM_CANCELLATION_TIMEOUT;
#[cfg(unix)]
use super::consts::ROOM_CONFIGURATION_TIMEOUT;
#[cfg(unix)]
use super::consts::ROOM_OPTIMIZATION_READINESS_TIMEOUT;
#[cfg(unix)]
use super::consts::ROOM_RECOVERY_CHECKPOINT_TIMEOUT;
#[cfg(unix)]
use super::consts::ROOM_RECOVERY_EVALUATION_BUDGET;
#[cfg(unix)]
use super::helpers::exact_room_signature;
#[cfg(unix)]
use super::helpers::room_stage_directories;
#[cfg(unix)]
use super::helpers::snapshot_room_bundle;
#[cfg(unix)]
use super::read::read_exact_checkpoint;
#[cfg(unix)]
use super::read::read_recovery_journal;
#[cfg(unix)]
use super::spawned_room_eq::SpawnedRoomEq;
#[cfg(unix)]
use super::spawned_room_eq::wait_for_nonterminal_recovery_checkpoint;
#[cfg(unix)]
use super::write::write_prior_room_bundle;
#[cfg(unix)]
use super::write::write_recovery_test_config;
#[cfg(unix)]
use super::write::write_signal_test_config;
use std::fs;
use std::path::PathBuf;

#[test]
fn convert_refuses_stored_accepted_outcome_when_acceptance_details_derive_rejected() {
    let directory = tempfile::TempDir::new().expect("temporary export directory");
    let graph_path = directory.path().join("contradictory-acceptance.json");
    let export_path = directory.path().join("room.yml");
    let prior_export = b"prior external preset";

    let mut graph = roomeq_model::DspGraph::new("1");
    graph.add_channel("left", Vec::new());
    graph.metadata = Some(
        serde_json::from_value(serde_json::json!({
            "pre_score": 1.0,
            "post_score": 1.0,
            "algorithm": "synthetic-contradictory-acceptance",
            "iterations": 0,
            "timestamp": "fixture",
            "correction_acceptance": {
                "policy": "runtime_safety",
                "decision": "rejected",
                "accepted": true,
                "outcome": "accepted",
                "metrics": {
                    "auditory_frequency_measure": "erb_rate",
                    "pre_target_weighted_rms_db": 1.0,
                    "post_target_weighted_rms_db": 1.0,
                    "improvement_db": 0.0,
                    "improvement_ratio": 0.0,
                    "post_p95_abs_residual_db": 1.0,
                    "post_worst_abs_residual_db": 1.0,
                    "correction_rms_db": 0.0,
                    "max_abs_correction_db": 0.0
                }
            }
        }))
        .expect("fixture metadata satisfies the serialized output contract"),
    );
    std::fs::write(&graph_path, serde_json::to_vec_pretty(&graph).unwrap())
        .expect("write contradictory diagnostic graph");
    std::fs::write(&export_path, prior_export).expect("write prior preset");

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .args([
            "--convert",
            graph_path.to_str().unwrap(),
            "--export-format",
            "camilladsp",
            "--export-path",
            export_path.to_str().unwrap(),
        ])
        .env("RUST_LOG", "error")
        .output()
        .expect("run the RoomEQ CLI conversion path");

    assert!(
        !output.status.success(),
        "stored Accepted must not override a derived Rejected outcome"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no approved playback result") && stderr.contains("Rejected"),
        "CLI should report the derived rejection: {stderr}"
    );
    assert_eq!(std::fs::read(&export_path).unwrap(), prior_export);
}

#[cfg(unix)]
#[test]
fn room_cli_sigint_drains_stereo_optimization_and_preserves_prior_bundle() {
    let directory = tempfile::TempDir::new().expect("create RoomEQ signal test directory");
    let output_path = directory.path().join("room-output.json");
    let config_path = write_signal_test_config(directory.path(), 100);

    let mut baseline =
        SpawnedRoomEq::spawn(&config_path, &output_path, 64).expect("spawn baseline RoomEQ CLI");
    let baseline_status = baseline
        .wait_until_exit(ROOM_CONFIGURATION_TIMEOUT)
        .unwrap_or_else(|error| {
            panic!(
                "baseline RoomEQ run did not finish: {error}; {}",
                baseline.output_text()
            )
        });
    assert!(
        baseline_status.success(),
        "baseline RoomEQ run failed: {}",
        baseline.output_text()
    );
    assert_eq!(
        baseline.try_wait().expect("cached baseline status"),
        Some(baseline_status)
    );
    roomeq_workflow::load_output_bundle(&output_path)
        .expect("baseline must produce a valid prior bundle");
    let manifest = roomeq_workflow::bundle_manifest_path_for(&output_path);
    assert!(manifest.is_file(), "baseline bundle manifest is present");
    let prior_bundle = snapshot_room_bundle(&output_path).expect("snapshot prior graph and assets");

    // The source curves, stereo mapping, DE seed/population, rate, PEQ count,
    // sample grid, and two-thread Rayon pool are identical to the baseline.
    // Only the optimizer iteration ceiling increases to provide a bounded
    // window for observing live progress and sending SIGINT.
    let config_path = write_signal_test_config(directory.path(), 100_000);
    let mut interrupted = SpawnedRoomEq::spawn(&config_path, &output_path, 64)
        .expect("spawn RoomEQ CLI to interrupt");
    let readiness_evidence = interrupted
        .wait_for_parallel_progress(ROOM_OPTIMIZATION_READINESS_TIMEOUT)
        .unwrap_or_else(|error| panic!("RoomEQ readiness failed: {error}"));
    eprintln!(
        "RoomEQ SIGINT test observed route and both channel progress events:\n{}",
        readiness_evidence.join("\n")
    );
    interrupted
        .send_interrupt()
        .expect("send SIGINT to the owned RoomEQ process");
    let interrupted_status = interrupted
        .wait_until_exit(ROOM_CANCELLATION_TIMEOUT)
        .unwrap_or_else(|error| {
            panic!(
                "RoomEQ did not drain after SIGINT within the bounded wait: {error}; {}",
                interrupted.output_text()
            )
        });
    assert_eq!(
        interrupted.try_wait().expect("cached terminal status"),
        Some(interrupted_status),
        "repeated status checks must retain the already-reaped child status"
    );
    assert!(
        interrupted_status.code().is_some(),
        "Tokio should handle SIGINT and the CLI should exit normally, not by signal"
    );
    assert!(
        !interrupted_status.success(),
        "cancelled run must not report success"
    );
    let child_output = interrupted.output_text();
    assert!(
        child_output
            .to_ascii_lowercase()
            .contains("stopped by observer")
            || child_output
                .to_ascii_lowercase()
                .contains("cancelled before"),
        "expected an explicit cancellation error; {child_output}"
    );

    assert_eq!(
        snapshot_room_bundle(&output_path).expect("snapshot preserved bundle"),
        prior_bundle,
        "cancellation during optimization must preserve the full graph and asset bundle"
    );
    roomeq_workflow::load_output_bundle(&output_path)
        .expect("preserved prior bundle remains loadable");
    assert!(
        room_stage_directories(directory.path())
            .expect("inspect output parent")
            .is_empty(),
        "cancelled optimization must remove its private staging directories"
    );

    if std::env::var_os("ROOMEQ_KEEP_SIGNAL_TEST_ARTIFACTS").is_some() {
        assert!(
            !baseline
                .save_output(directory.path(), "baseline")
                .expect("save baseline child output"),
            "baseline child output exceeded its bounded capture"
        );
        assert!(
            !interrupted
                .save_output(directory.path(), "interrupted")
                .expect("save interrupted child output"),
            "interrupted child output exceeded its bounded capture"
        );
        let retained_path = directory.keep();
        eprintln!(
            "Retained RoomEQ SIGINT child evidence: directory={}, baseline_config={}, cancel_config={}, canonical_bundle={}, assets={}",
            retained_path.display(),
            retained_path.join("signal-room-100.json").display(),
            retained_path.join("signal-room-100000.json").display(),
            retained_path.join("room-output.json").display(),
            retained_path.join("room-output_files").display()
        );
    }
}

#[cfg(unix)]
#[test]
fn room_cli_recovers_exact_de_after_sigkill_and_rejects_changed_config() {
    let directory = tempfile::TempDir::new().expect("create RoomEQ recovery test directory");
    let retain_artifacts = std::env::var_os("ROOMEQ_KEEP_RECOVERY_TEST_ARTIFACTS").is_some();
    let directory_path = if retain_artifacts {
        let path = directory.keep();
        eprintln!(
            "Retaining RoomEQ recovery test artifacts at {}",
            path.display()
        );
        path
    } else {
        directory.path().to_path_buf()
    };
    let baseline_output = directory_path.join("baseline-room.json");
    let baseline_recovery = directory_path.join("baseline-recovery");
    let output_path = directory_path.join("room-output.json");
    let recovery_dir = directory_path.join("recovery");
    let config_path = write_recovery_test_config(&directory_path, ROOM_RECOVERY_EVALUATION_BUDGET);
    let original_config = fs::read(&config_path).expect("read exact-recovery config");

    let mut baseline =
        SpawnedRoomEq::spawn_recovery(&config_path, &output_path, &baseline_recovery, 64, false)
            .expect("spawn uninterrupted exact-DE baseline");
    let baseline_status = baseline
        .wait_until_exit(ROOM_CONFIGURATION_TIMEOUT)
        .unwrap_or_else(|error| {
            let _ = baseline.save_output(&directory_path, "baseline");
            panic!(
                "uninterrupted exact-DE baseline did not finish: {error}; {}",
                baseline.output_text()
            )
        });
    baseline
        .save_output(&directory_path, "baseline")
        .expect("save baseline process output");
    assert!(
        baseline_status.success(),
        "uninterrupted exact-DE baseline failed: {}",
        baseline.output_text()
    );
    roomeq_workflow::load_output_bundle(&output_path).expect("baseline exact-DE bundle is valid");
    let baseline_journal = read_recovery_journal(&baseline_recovery);
    assert_eq!(baseline_journal["status"], "committed");
    let baseline_checkpoint = read_exact_checkpoint(&baseline_recovery);
    let baseline_signature = exact_room_signature(&output_path);
    roomeq_workflow::publish_output_bundle_from(&output_path, &baseline_output)
        .expect("retain an independent copy of the uninterrupted baseline bundle");

    write_prior_room_bundle(&output_path);
    let prior_bundle = snapshot_room_bundle(&output_path).expect("snapshot prior native bundle");
    let mut interrupted =
        SpawnedRoomEq::spawn_recovery(&config_path, &output_path, &recovery_dir, 64, false)
            .expect("spawn recoverable RoomEQ process");
    let (generation, evaluations) = wait_for_nonterminal_recovery_checkpoint(
        &mut interrupted,
        &recovery_dir.join("room-recovery.json"),
        ROOM_RECOVERY_CHECKPOINT_TIMEOUT,
    )
    .unwrap_or_else(|error| {
        let _ = interrupted.save_output(&directory_path, "interrupted");
        panic!("RoomEQ did not reach a durable generation barrier: {error}");
    });
    assert!(generation >= 1 && evaluations > 0);
    assert_eq!(read_recovery_journal(&recovery_dir)["status"], "running");

    interrupted
        .send_kill()
        .expect("send SIGKILL to the owned RoomEQ process");
    let killed_status = interrupted
        .wait_until_exit(ROOM_CANCELLATION_TIMEOUT)
        .unwrap_or_else(|error| {
            let _ = interrupted.save_output(&directory_path, "interrupted");
            panic!(
                "SIGKILL did not reap the RoomEQ process within the bounded wait: {error}; {}",
                interrupted.output_text()
            )
        });
    interrupted
        .save_output(&directory_path, "interrupted")
        .expect("save interrupted process output");
    assert!(
        !killed_status.success(),
        "SIGKILL must not be reported as success"
    );
    assert_eq!(
        snapshot_room_bundle(&output_path).expect("snapshot after process death"),
        prior_bundle,
        "process death during optimization must preserve the prior canonical bundle"
    );

    let interrupted_journal_bytes =
        fs::read(recovery_dir.join("room-recovery.json")).expect("read interrupted journal");
    let interrupted_journal: serde_json::Value =
        serde_json::from_slice(&interrupted_journal_bytes).expect("parse interrupted journal");
    assert_eq!(interrupted_journal["status"], "running");
    assert!(interrupted_journal["checkpoint"]["checkpoint"]["terminal"].is_null());

    let mut changed_config: serde_json::Value =
        serde_json::from_slice(&original_config).expect("parse original recovery config");
    changed_config["optimizer"]["max_iter"] =
        serde_json::json!(ROOM_RECOVERY_EVALUATION_BUDGET + 1);
    let changed_config =
        serde_json::to_vec_pretty(&changed_config).expect("serialize changed recovery config");
    fs::write(directory_path.join("changed-config.json"), &changed_config)
        .expect("retain changed recovery config");
    fs::write(&config_path, &changed_config).expect("write intentionally changed config");
    let mut incompatible =
        SpawnedRoomEq::spawn_recovery(&config_path, &output_path, &recovery_dir, 64, true)
            .expect("spawn changed-identity refusal process");
    let incompatible_status = incompatible
        .wait_until_exit(ROOM_CANCELLATION_TIMEOUT)
        .unwrap_or_else(|error| {
            let _ = incompatible.save_output(&directory_path, "incompatible");
            panic!(
                "changed-input refusal did not finish promptly: {error}; {}",
                incompatible.output_text()
            )
        });
    incompatible
        .save_output(&directory_path, "incompatible")
        .expect("save identity-refusal process output");
    assert!(!incompatible_status.success());
    assert!(
        incompatible.output_text().contains("identity mismatch"),
        "changed budget must be refused as a run-identity mismatch: {}",
        incompatible.output_text()
    );
    assert_eq!(
        fs::read(recovery_dir.join("room-recovery.json")).expect("re-read refusal journal"),
        interrupted_journal_bytes,
        "identity refusal must leave the prior journal bytes untouched"
    );
    assert_eq!(
        snapshot_room_bundle(&output_path).expect("snapshot after identity refusal"),
        prior_bundle,
        "identity refusal must preserve the prior canonical bundle"
    );

    fs::write(&config_path, &original_config).expect("restore exact original config bytes");
    let mut resumed =
        SpawnedRoomEq::spawn_recovery(&config_path, &output_path, &recovery_dir, 64, true)
            .expect("spawn exact fresh-process resume");
    let resumed_status = resumed
        .wait_until_exit(ROOM_CONFIGURATION_TIMEOUT)
        .unwrap_or_else(|error| {
            let _ = resumed.save_output(&directory_path, "resumed");
            panic!(
                "exact fresh-process resume did not finish: {error}; {}",
                resumed.output_text()
            )
        });
    resumed
        .save_output(&directory_path, "resumed")
        .expect("save resumed process output");
    assert!(
        resumed_status.success(),
        "exact fresh-process resume failed: {}",
        resumed.output_text()
    );
    roomeq_workflow::load_output_bundle(&output_path).expect("resumed exact-DE bundle is valid");
    let final_journal = read_recovery_journal(&recovery_dir);
    assert_eq!(final_journal["status"], "committed");
    assert!(final_journal["attempt"].as_u64().unwrap() >= 2);
    assert_eq!(final_journal["recovery_count"], 1);
    assert!(
        read_exact_checkpoint(&recovery_dir) == baseline_checkpoint,
        "resumed solver must reproduce the complete terminal DE checkpoint"
    );
    let resumed_signature = exact_room_signature(&output_path);
    assert_eq!(resumed_signature, baseline_signature);
    assert_eq!(
        resumed_signature.3,
        final_journal["logical_search_evaluations"]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok()),
        "published optimizer evidence must retain cumulative logical evaluations"
    );

    if retain_artifacts {
        eprintln!(
            "Retained RoomEQ recovery evidence: directory={}, config={}, baseline_output={}, resumed_output={}, interrupted_journal={}",
            directory_path.display(),
            directory_path.join("recovery-room.json").display(),
            directory_path.join("baseline-room.json").display(),
            directory_path.join("room-output.json").display(),
            directory_path.join("recovery/room-recovery.json").display()
        );
    }
}

#[cfg(unix)]
#[test]
fn room_cli_cobra_publishes_a_loadable_stereo_bundle() {
    let directory = tempfile::TempDir::new().expect("COBRA RoomEQ test directory");
    let config_path = write_signal_test_config(directory.path(), 24);
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    config["optimizer"]["algorithm"] = serde_json::json!("autoeq:cobra");
    config["optimizer"]["num_filters"] = serde_json::json!(1);
    config["optimizer"]["refine"] = serde_json::json!(false);
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let output_path = directory.path().join("cobra-room.json");
    let mut child =
        SpawnedRoomEq::spawn(&config_path, &output_path, 64).expect("spawn COBRA RoomEQ");
    let status = child
        .wait_until_exit(ROOM_CONFIGURATION_TIMEOUT)
        .unwrap_or_else(|error| {
            panic!(
                "COBRA RoomEQ did not finish: {error}; {}",
                child.output_text()
            )
        });
    assert!(
        status.success(),
        "COBRA RoomEQ failed: {}",
        child.output_text()
    );
    roomeq_workflow::load_output_bundle(&output_path).expect("COBRA bundle is valid and loadable");
    let graph: serde_json::Value =
        serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    assert_eq!(graph["metadata"]["algorithm"], "autoeq:cobra");
    assert!(graph["channels"].get("L").is_some());
    assert!(graph["channels"].get("R").is_some());
    let evidence = graph["metadata"]["optimizer_evidence"].to_string();
    assert!(
        evidence.contains("AutoEQ COBRA:"),
        "missing actual COBRA run evidence: {evidence}"
    );
    assert!(room_stage_directories(directory.path()).unwrap().is_empty());
}

#[test]
fn test_roomeq_multidriver_missing_phase_exports_rejected_diagnostic() {
    let temp_dir = tempfile::TempDir::new().expect("Failed to create temp dir");
    let output_path = temp_dir.path().join("output_multidriver.json");

    let config_path = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .join("tests/data/roomeq/test_config_multidriver.json");

    // Run roomeq binary
    let output = run_roomeq(&[
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
        "--sample-rate",
        "48000",
        "--verbose",
    ]);

    // Magnitude-only branches cannot establish coherent playback.
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not approved for playback"));

    // An unapproved diagnostic is retained inside its attempt directory; it
    // must not replace or create the canonical playback output.
    assert!(
        !output_path.exists(),
        "rejected diagnostic must not publish canonical output"
    );
    let mut retained_attempts = Vec::new();
    for entry in fs::read_dir(temp_dir.path()).expect("inspect output parent") {
        let entry = entry.expect("read output-parent entry");
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with(".roomeq-attempt-")
        {
            retained_attempts.push(entry.path());
        }
    }
    assert_eq!(
        retained_attempts.len(),
        1,
        "expected exactly one retained diagnostic attempt"
    );
    let diagnostic_path =
        retained_attempts[0].join(output_path.file_name().expect("output filename"));
    assert!(
        diagnostic_path.is_file(),
        "retained diagnostic is missing: {}",
        diagnostic_path.display()
    );

    // Parse and validate output
    let json_str = fs::read_to_string(&diagnostic_path).expect("Failed to read diagnostic output");
    let json: serde_json::Value =
        serde_json::from_str(&json_str).expect("Failed to parse output JSON");

    let acceptance = &json["metadata"]["correction_acceptance"];
    assert_eq!(acceptance["accepted"], false);
    assert_eq!(acceptance["outcome"], "insufficient_evidence");
    assert!(
        acceptance["violations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|reason| {
                reason
                    .as_str()
                    .is_some_and(|reason| reason.contains("phase"))
            })
    );

    // Verify the rejected diagnostic retains its full topology.
    let channels = json["channels"]
        .as_object()
        .expect("channels should be an object");

    // Should have left channel
    assert!(channels.contains_key("left"), "Missing 'left' channel");

    let left_channel = &channels["left"];
    let plugins = left_channel["plugins"]
        .as_array()
        .expect("plugins should be an array");

    // Multi-driver exports keep active-crossover DSP on each driver branch.
    // The EQ computed on the combined (summed) response is intentionally
    // placed at channel level, upstream of the crossover split — see
    // `build_multidriver_dsp_chain` ("Build combined EQ (applied to summed
    // output)"). Final channel-level alignment may add one labelled gain;
    // crossover processing must remain on the driver branches.
    for plugin in plugins {
        let combined_eq = plugin["plugin_type"] == "eq";
        let level_alignment = plugin["plugin_type"] == "gain"
            && plugin["parameters"]["label"] == "final_channel_level_alignment"
            && plugin["parameters"]["gain_db"]
                .as_f64()
                .is_some_and(f64::is_finite);
        let safety_headroom = plugin["plugin_type"] == "gain"
            && plugin["parameters"]["label"] == "final_electrical_headroom"
            && plugin["parameters"]["room_eq_safety_gain"] == true
            && plugin["parameters"]["gain_db"]
                .as_f64()
                .is_some_and(|gain| gain.is_finite() && gain <= 0.0);
        assert!(
            combined_eq || level_alignment || safety_headroom,
            "unexpected multi-driver channel-level processing: {plugin}"
        );
    }
    assert!(
        plugins
            .iter()
            .filter(|plugin| plugin["parameters"]["label"] == "final_channel_level_alignment")
            .count()
            <= 1,
        "final channel-level alignment must not be applied more than once"
    );
    assert!(
        plugins
            .iter()
            .filter(|plugin| { plugin["parameters"]["label"] == "final_electrical_headroom" })
            .count()
            <= 1,
        "headroom attenuation must have a single channel-level owner"
    );

    let drivers = left_channel["drivers"]
        .as_array()
        .expect("drivers should be an array");
    assert_eq!(drivers.len(), 2, "Expected woofer/tweeter driver branches");

    for driver in drivers {
        let driver_plugins = driver["plugins"]
            .as_array()
            .expect("driver plugins should be an array");
        assert!(
            !driver_plugins.is_empty(),
            "No plugins in multi-driver branch"
        );
        assert!(
            driver_plugins.iter().any(|p| {
                p.get("plugin_type")
                    .and_then(|t| t.as_str())
                    .map(|t| t == "crossover")
                    .unwrap_or(false)
            }),
            "Missing crossover plugin in multi-driver branch"
        );
    }

    // Verify we can parse the optimizer metadata
    let metadata = json["metadata"]
        .as_object()
        .expect("metadata should be an object");
    assert!(
        metadata.contains_key("algorithm"),
        "Missing algorithm in metadata"
    );
    assert!(
        metadata.contains_key("iterations"),
        "Missing iterations in metadata"
    );
}

#[test]
fn test_roomeq_multidriver_known_phase_exports_approved_playback() {
    let directory = tempfile::tempdir().unwrap();
    // Ideal unit-gain drivers have a known impulse response (a delta), hence
    // zero phase. These generated data do not invent phase for measured files.
    let mut csv = String::from("freq,spl,phase\n");
    for index in 0..=200 {
        let frequency = 20.0 * 1000.0_f64.powf(index as f64 / 200.0);
        csv.push_str(&format!("{frequency},80,0\n"));
    }
    fs::write(directory.path().join("woofer.csv"), &csv).unwrap();
    fs::write(directory.path().join("tweeter.csv"), &csv).unwrap();
    let config: serde_json::Value = serde_json::json!({
        "speakers": {"left": {
            "name": "Synthetic ideal two-way",
            "measurements": ["woofer.csv", "tweeter.csv"],
            "crossover": "split"
        }},
        "crossovers": {"split": {"type": "LR24", "frequency": 1000.0}},
        "optimizer": {
            "algorithm": "autoeq:cobyla", "seed": 7, "max_iter": 100,
            "num_filters": 3, "min_freq": 100.0, "max_freq": 10000.0,
            "min_q": 0.5, "max_q": 10.0, "min_db": -12.0, "max_db": 12.0,
            "loss_type": "flat"
        }
    });
    let config_path = directory.path().join("config.json");
    let output_path = directory.path().join("output.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let output = run_roomeq(&[
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
        "--sample-rate",
        "48000",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let graph: serde_json::Value = serde_json::from_slice(&fs::read(output_path).unwrap()).unwrap();
    // A flat ideal system needs no correction. Approved unchanged playback
    // is distinct from claiming an accepted improvement.
    let acceptance = &graph["metadata"]["correction_acceptance"];
    assert_eq!(acceptance["outcome"], "unchanged", "{acceptance}");
    assert!(
        acceptance
            .get("violations")
            .is_none_or(|value| value == &serde_json::json!([]))
    );
    let drivers = graph["channels"]["left"]["drivers"].as_array().unwrap();
    assert_eq!(drivers.len(), 2);
    for driver in drivers {
        assert!(
            driver["plugins"]
                .as_array()
                .unwrap()
                .iter()
                .any(|plugin| plugin["plugin_type"] == "crossover")
        );
    }
}

#[test]
fn test_roomeq_invalid_config() {
    let temp_dir = tempfile::TempDir::new().expect("Failed to create temp dir");
    let output_path = temp_dir.path().join("output_invalid.json");
    let config_path = temp_dir.path().join("invalid_config.json");

    // Create invalid config
    fs::write(&config_path, r#"{"invalid": "config"}"#).expect("Failed to write invalid config");

    // Run roomeq binary - should fail
    let output = run_roomeq(&[
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
    ]);

    // Should fail
    assert!(
        !output.status.success(),
        "roomeq should fail with invalid config"
    );
    assert!(!output_path.exists());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .to_ascii_lowercase()
            .contains("speakers")
    );
}

#[test]
fn test_roomeq_missing_measurement() {
    let temp_dir = tempfile::TempDir::new().expect("Failed to create temp dir");
    let output_path = temp_dir.path().join("output_missing.json");
    let config_path = temp_dir.path().join("missing_measurement_config.json");

    // Create config with non-existent measurement
    let config = serde_json::json!({
        "speakers": {
            "left": "nonexistent_file.csv"
        },
        "optimizer": {
            "num_filters": 3,
            "algorithm": "nlopt:cobyla",
            "max_iter": 100,
            "min_freq": 20.0,
            "max_freq": 20000.0,
            "min_q": 0.5,
            "max_q": 10.0,
            "min_db": -12.0,
            "max_db": 12.0,
            "loss_type": "flat"
        }
    });

    fs::write(&config_path, serde_json::to_string(&config).unwrap())
        .expect("Failed to write config");

    // Run roomeq binary - should fail
    let output = run_roomeq(&[
        "--config",
        config_path.to_str().unwrap(),
        "--output",
        output_path.to_str().unwrap(),
    ]);

    // Should fail
    assert!(
        !output.status.success(),
        "roomeq should fail with missing measurement file"
    );
    assert!(!output_path.exists());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("nonexistent_file.csv"),
        "missing path should be reported: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_roomeq_help() {
    // Test that --help works
    let output = run_roomeq(&["--help"]);

    assert!(output.status.success(), "roomeq --help should succeed");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Automatic equalization"),
        "Help text should contain description"
    );
    assert!(stdout.contains("examples/roomeq/README.md"));
    assert!(stdout.contains("autoeq --curve"));
    assert!(
        stdout.contains("--config"),
        "Help text should mention --config"
    );
    assert!(
        stdout.contains("--output"),
        "Help text should mention --output"
    );
}
