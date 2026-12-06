
use super::helpers::read_json;
use super::write::write_impulse;
use super::write::write_json;
use roomeq_cli::verification::{BundleRequest, generate_verification_bundle};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Command, Output};

pub(super) struct Fixture {
    pub(super) dir: tempfile::TempDir,
    pub(super) plan: PathBuf,
    pub(super) manifest: PathBuf,
    pub(super) report: PathBuf,
}

pub(super) fn prediction_inputs(fixture: &Fixture, synthetic: bool) -> (PathBuf, PathBuf) {
    let mut graph = roomeq_model::DspGraph::new("generated-prediction-test");
    for channel in ["left", "right"] {
        graph.add_channel(
            channel,
            vec![
                roomeq_model::Plugin {
                    kind: "gain".into(),
                    parameters: json!({"gain_db": -6.020599913279624}),
                },
                roomeq_model::Plugin {
                    kind: "delay".into(),
                    parameters: json!({"delay_ms": 1.0}),
                },
            ],
        );
    }
    let graph_path = fixture.dir.path().join("native.json");
    write_json(&graph_path, &serde_json::to_value(graph).unwrap());
    let plant = fixture.dir.path().join("plant.wav");
    write_impulse(&plant, 1.0, 0);
    let settings = json!({"method": "full_ir_dtft_v1", "calibration_id": "test-calibration",
        "timing_reference_id": "test-loopback", "magnitude_offset_db": 0.0});
    let captures: Vec<_> = ["out-left", "out-right"].iter().map(|output| json!({
        "output": output, "seat": "MLP", "file": "plant.wav",
        "file_sha256": roomeq_cli::verification::sha256_file_hex(&plant).unwrap(),
        "valid_band_hz": [100,500], "settings": settings, "protection_chain_id": "test-external-protection"
    })).collect();
    let input_path = fixture.dir.path().join("prediction-inputs.json");
    write_json(
        &input_path,
        &json!({
            "version": "physical-ir-prediction-v1",
            "capture_plane": "unit_physical_output_transfer_after_serialized_dsp",
            "sample_rate_hz": 48000, "settings": settings,
        "frequencies_hz": [100,200,300,400,500], "band_hz": [100,500], "max_capture_samples": 128,
            "alignment": {"gain_db": 0, "delay_ms": 0},
            "tolerances": {"max_magnitude_deviation_db": 0.01, "max_timing_error_ms": 0.01, "max_output_loss_db": 0.01},
            "synthetic": synthetic, "captures": captures,
            "output_assignments": [{"channel": "left", "driver": null, "output": "out-left"},
                {"channel": "right", "driver": null, "output": "out-right"}],
            "coherent_trials": []
        }),
    );
    (graph_path, input_path)
}

pub(super) fn generate_binary(
    fixture: &Fixture,
    graph: &std::path::Path,
    inputs: &std::path::Path,
    dest: &str,
) -> Output {
    Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .env("TMPDIR", fixture.dir.path())
        .args(["--verification-graph"])
        .arg(graph)
        .arg("--verification-prediction-inputs")
        .arg(inputs)
        .arg("--verification-bundle")
        .arg(fixture.dir.path().join(dest))
        .args([
            "--baseline-graph",
            "1111111111111111",
            "--calibration-id",
            "test-calibration",
            "--stimulus-hash",
            "test-stimulus",
            "--verification-seats",
            "MLP",
            "--sample-rate",
            "48000",
        ])
        .output()
        .unwrap()
}

#[test]
fn roadmap_correction_report_preserves_existing_file_and_hardlink() {
    for hardlink in [false, true] {
        let fixture = Fixture::new(false, 0.5, 0);
        let raw = fixture.dir.path().join("left.wav");
        let raw_before = std::fs::read(&raw).unwrap();
        if hardlink {
            std::fs::hard_link(&raw, &fixture.report).unwrap();
        } else {
            std::fs::write(&fixture.report, b"previous evidence").unwrap();
        }
        let before = std::fs::read(&fixture.report).unwrap();
        let output = fixture.run();
        assert_eq!(output.status.code(), Some(2));
        assert_eq!(std::fs::read(&fixture.report).unwrap(), before);
        assert_eq!(std::fs::read(&raw).unwrap(), raw_before);
    }
}

impl Fixture {
    pub(super) fn new(synthetic: bool, amplitude: f32, delay_samples: usize) -> Self {
        // Honor TMPDIR first so sandboxed runs (where the shared scratch volume
        // exists but is not writable) land in a writable directory.
        let preferred = std::path::PathBuf::from("/Volumes/home_tmp/tmp");
        let temp_root = if let Some(tmpdir) = std::env::var_os("TMPDIR").filter(|v| !v.is_empty()) {
            let dir = std::path::PathBuf::from(tmpdir);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        } else if preferred.is_dir() {
            preferred
        } else {
            let fallback = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
                .join("target/qa/capture-verification-tmp");
            std::fs::create_dir_all(&fallback).unwrap();
            fallback
        };
        let dir = tempfile::TempDir::new_in(temp_root).unwrap();
        let mut graph = roomeq_model::DspGraph::new("capture-test");
        graph.add_channel("left", Vec::new());
        graph.add_channel("right", Vec::new());
        let plan = generate_verification_bundle(
            &graph,
            &BundleRequest {
                prediction_manifest: None,
                baseline_graph: "1111111111111111".to_owned(),
                calibration_id: "test-calibration".to_owned(),
                stimulus_hash: "test-stimulus".to_owned(),
                seats: vec!["MLP".to_owned()],
                sample_rate_hz: 48_000.0,
            },
            dir.path(),
            &dir.path().join("bundle"),
        )
        .unwrap();
        let mut bundle = read_json(&plan);
        let settings = json!({
            "method": "full_ir_dtft_v1", "calibration_id": "test-calibration",
            "timing_reference_id": "test-loopback", "magnitude_offset_db": 0.0
        });
        let mut comparisons = Vec::new();
        let mut captures = Vec::new();
        for source in ["left", "right"] {
            let file = dir.path().join(format!("{source}.wav"));
            let mut wav = hound::WavWriter::create(
                &file,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 48_000,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .unwrap();
            for sample in 0..64 {
                wav.write_sample(if sample == delay_samples {
                    amplitude
                } else {
                    0.0
                })
                .unwrap();
            }
            wav.finalize().unwrap();
            let hash = roomeq_cli::verification::sha256_file_hex(&file).unwrap();
            comparisons.push(json!({
                "source": source, "seat": "MLP", "settings": settings,
                "prediction": {"freq": [100, 200, 300, 400, 500],
                    "spl": [-6.020599913, -6.020599913, -6.020599913, -6.020599913, -6.020599913],
                    "phase": [0, 0, 0, 0, 0]},
                "band_hz": [100, 500], "alignment": {"gain_db": 0, "delay_ms": 0},
                "tolerances": {"max_magnitude_deviation_db": 0.1,
                    "max_timing_error_ms": 0.1, "max_output_loss_db": 0.1}
            }));
            captures.push(json!({
                "source": source, "seat": "MLP", "path": file,
                "graph_id": bundle["candidate_graph"], "stimulus_hash": "test-stimulus",
                "synthetic": synthetic,
                "ir_analysis": {"file_sha256": hash, "settings": settings, "valid_band_hz": [100, 500]}
            }));
        }
        bundle["ir_comparisons"] = json!(comparisons);
        write_json(&plan, &bundle);
        let manifest = dir.path().join("captures.json");
        write_json(
            &manifest,
            &json!({
                "graph_id": bundle["candidate_graph"], "stimulus_hash": "test-stimulus",
                "trial_level": "small_signal", "captures": captures
            }),
        );
        let report = dir.path().join("report.json");
        Self {
            dir,
            plan,
            manifest,
            report,
        }
    }

    pub(super) fn run(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .env("TMPDIR", self.dir.path())
            .arg("--verify-captures")
            .arg(&self.manifest)
            .arg("--coverage-plan")
            .arg(&self.plan)
            .arg("--verification-report")
            .arg(&self.report)
            .output()
            .unwrap()
    }

    pub(super) fn expect_code(&self, code: i32) -> Value {
        let output = self.run();
        assert_eq!(
            output.status.code(),
            Some(code),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        read_json(&self.report)
    }
}

#[test]
fn roadmap_correction_capture_binary_preserves_evidence_kind() {
    let synthetic = Fixture::new(true, 0.5, 0);
    let report = synthetic.expect_code(1);
    assert_eq!(report["status"], "insufficient_evidence");
    for comparison in report["comparisons"].as_array().unwrap() {
        assert_eq!(comparison["report"]["evidence_class"], "simulated");
        assert_eq!(comparison["report"]["passed"], true);
        assert_eq!(
            comparison["report"]["metric_outcomes"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(comparison["capture_sha256"].as_str().unwrap().len(), 64);
    }
    // Exercise the operator-declared acoustic branch with test data. This is
    // software classification coverage, not an actual microphone measurement.
    let declared = Fixture::new(false, 0.5, 0);
    let report = declared.expect_code(0);
    assert_eq!(report["status"], "accepted");
    assert!(
        report["detail"]
            .as_str()
            .unwrap()
            .contains("operator supplied")
    );
}

pub(super) fn manifest_graph(fixture: &Fixture) -> Value {
    read_json(&fixture.plan)["candidate_graph"].clone()
}

pub(super) fn add_baseline_captures(fixture: &Fixture) -> Value {
    let mut manifest = read_json(&fixture.manifest);
    let bundle = read_json(&fixture.plan);
    for entry in manifest["captures"].as_array_mut().unwrap() {
        let filename = format!("baseline-{}.wav", entry["source"].as_str().unwrap());
        let path = fixture.dir.path().join(&filename);
        write_impulse(&path, 0.25, 2);
        entry["ir_analysis"]["baseline"] = json!({
            "path": filename, "file_sha256": roomeq_cli::verification::sha256_file_hex(&path).unwrap(),
            "graph_id": bundle["baseline_graph"], "source": entry["source"], "seat": entry["seat"],
            "stimulus_hash": entry["stimulus_hash"], "settings": entry["ir_analysis"]["settings"],
            "valid_band_hz": entry["ir_analysis"]["valid_band_hz"], "synthetic": true
        });
    }
    write_json(&fixture.manifest, &manifest);
    manifest
}

#[test]
fn roadmap_correction_capture_binary_checks_gain_and_delay() {
    for (amplitude, delay, failed_metric, expected) in [
        (0.25, 0, "magnitude_agreement", 6.020599913),
        (0.5, 48, "timing_agreement", 1.0),
    ] {
        let fixture = Fixture::new(false, amplitude, delay);
        let report = fixture.expect_code(1);
        assert_eq!(report["status"], "rejected");
        let metrics = report["comparisons"][0]["report"]["metric_outcomes"]
            .as_array()
            .unwrap();
        let metric = metrics
            .iter()
            .find(|m| m["metric"] == failed_metric)
            .unwrap();
        assert_eq!(metric["passed"], false);
        assert!((metric["observed"].as_f64().unwrap() - expected).abs() < 1e-6);
    }
}

#[test]
fn roadmap_correction_capture_binary_preserves_input_files() {
    for input in ["capture", "manifest", "plan"] {
        let mut fixture = Fixture::new(true, 0.5, 0);
        fixture.report = match input {
            "capture" => fixture.dir.path().join("left.wav"),
            "manifest" => fixture.manifest.clone(),
            "plan" => fixture.plan.clone(),
            _ => unreachable!(),
        };
        let original = std::fs::read(&fixture.report).unwrap();
        let output = fixture.run();
        assert_eq!(
            output.status.code(),
            Some(2),
            "must refuse overwriting {input}"
        );
        assert_eq!(std::fs::read(&fixture.report).unwrap(), original);
    }
}
