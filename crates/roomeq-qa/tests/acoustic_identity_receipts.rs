//! Verify historical and current acoustic receipts through the public QA executable.

// Rust guideline compliant 2026-10-09

use roomeq_model::{CurveData, DspGraph};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::{Command, Output};

fn verify(path: &Path, report: &Value) -> Output {
    std::fs::write(path, serde_json::to_vec(report).unwrap()).unwrap();
    Command::new(env!("CARGO_BIN_EXE_roomeq-qa-acoustic"))
        .arg("verify-identities")
        .arg(path)
        .output()
        .unwrap()
}

fn file_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn acoustic_cli_verifies_untagged_archives_and_refuses_wrong_version_or_content() {
    let directory = tempfile::tempdir().unwrap();
    let bundles = directory.path().join("bundles");
    std::fs::create_dir(&bundles).unwrap();
    let path = bundles.join("graph.json");
    let mut graph = DspGraph::new("3.0.0");
    graph.add_channel("L", Vec::new());
    graph.channels.get_mut("L").unwrap().target_curve = Some(CurveData {
        freq: vec![100.0, 1000.0],
        spl: vec![0.0, 0.0],
        ..Default::default()
    });
    roomeq_workflow::save_output_bundle(&mut graph, &path).unwrap();
    let raw = file_sha256(&std::fs::read(&path).unwrap());
    // Independently encoded v1 document for one empty channel at 48 kHz.
    let legacy = "c1d0b95822e98bba8a12976c138093eac6c2bd4aa65c435638ef8e611399079b";
    let receipt = json!({"dsp_sha256": legacy, "bundle_json_sha256": raw, "bundle_path": "bundles/graph.json"});
    let mut report = json!({"scenario_count": 1, "scenarios": [
        {"id": "serial", "sample_rate_hz": 48000, "frozen_graph": receipt,
         "candidate": {"frozen_graph": receipt}}
    ]});
    report["scenarios"][0]["candidate"]["frozen_graph"]["bundle_path"] =
        json!(r"bundles\graph.json");
    let report_path = directory.path().join("report.json");
    let archive = verify(&report_path, &report);
    assert!(
        archive.status.success(),
        "{}",
        String::from_utf8_lossy(&archive.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&archive.stdout).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["recorded_version"], 1);
    assert_eq!(rows[0]["recorded_dsp_sha256"], legacy);
    assert_eq!(rows[1]["variant"], "candidate");
    assert_eq!(rows[1]["current_version"], 2);
    let current = &rows[0]["current_dsp_sha256"];
    assert_ne!(current, legacy);
    assert_eq!(current, &rows[1]["current_dsp_sha256"]);

    let candidate = &mut report["scenarios"][0]["candidate"]["frozen_graph"];
    candidate["dsp_identity_version"] = json!(2);
    candidate["dsp_sha256"] = current.clone();
    let mixed = verify(&report_path, &report);
    assert!(
        mixed.status.success(),
        "{}",
        String::from_utf8_lossy(&mixed.stderr)
    );
    let checked: Vec<Value> = serde_json::from_slice(&mixed.stdout).unwrap();
    assert_eq!(checked[1]["recorded_version"], 2);
    for (field, value, reason) in [
        ("dsp_identity_version", json!(1), "saved version 1 SHA-256"),
        (
            "dsp_identity_version",
            json!(3),
            "unsupported DSP identity version 3",
        ),
        ("dsp_sha256", json!(legacy), "saved version 2 SHA-256"),
        (
            "bundle_json_sha256",
            json!(legacy),
            "native graph bytes differ",
        ),
    ] {
        let mut altered = report.clone();
        altered["scenarios"][0]["candidate"]["frozen_graph"][field] = value;
        let rejected = verify(&report_path, &altered);
        assert!(!rejected.status.success() && rejected.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&rejected.stderr).contains(reason),
            "{}",
            String::from_utf8_lossy(&rejected.stderr)
        );
    }
    let target = roomeq_workflow::assets_dir_for(&path).join("L__target.csv.json");
    let mut bytes = std::fs::read(&target).unwrap();
    bytes.push(b'\n');
    std::fs::write(&target, bytes).unwrap();
    let rejected = verify(&report_path, &report);
    assert!(!rejected.status.success() && rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("L__target.csv.json"));
}

#[test]
fn acoustic_cli_reproduces_the_two_archived_large_room_receipts() {
    // Both v1 digests were recorded by five-seed nightlies before the algorithm changed.
    let later = include_bytes!("fixtures/fem_large_21_identity.json");
    let mut earlier: Value = serde_json::from_slice(later).unwrap();
    let advisories = earlier["global_plugins"][0]["parameters"]["metadata"]["advisories"]
        .as_array_mut()
        .unwrap();
    let added = advisories
        .iter()
        .position(|note| note == "final_channel_levels_realigned_after_safety")
        .unwrap();
    advisories.remove(added);
    let earlier = serde_json::to_vec(&earlier).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut scenarios = Vec::new();
    for (name, bytes, recorded) in [
        (
            "before",
            earlier.as_slice(),
            "35d0851c0b6ef52f2b283292e0895502fda4fb6c29e31b7c90e87e1c05b7408d",
        ),
        (
            "after",
            later.as_slice(),
            "9b791a93a6caec0c314412e9e79bba23ba59832acbea74818946491306eec0b1",
        ),
    ] {
        let file = format!("{name}.json");
        std::fs::write(directory.path().join(&file), bytes).unwrap();
        scenarios.push(json!({"id": name, "sample_rate_hz": 48000, "frozen_graph": {
            "bundle_path": file, "bundle_json_sha256": file_sha256(bytes), "dsp_sha256": recorded
        }}));
    }
    let output = verify(
        &directory.path().join("report.json"),
        &json!({"scenario_count": scenarios.len(), "scenarios": scenarios}),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(rows.len(), 2);
    for checked in rows {
        assert_eq!(checked["recorded_version"], 1);
        assert_eq!(checked["current_version"], 2);
        assert_eq!(
            checked["current_dsp_sha256"],
            "4f0faa90fc55c337094ba7ac5f8048f11a89e5121225bd8624e97147528e2647"
        );
    }
}
