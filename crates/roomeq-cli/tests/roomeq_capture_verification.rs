//! Binary-level controls for declared IR comparison, not real acoustic evidence.

use std::path::PathBuf;
use std::process::{Command, Output};

use roomeq_cli::verification::{BundleRequest, generate_verification_bundle};
use serde_json::{Value, json};

struct Fixture {
    dir: tempfile::TempDir,
    plan: PathBuf,
    manifest: PathBuf,
    report: PathBuf,
}

fn write_json(path: &std::path::Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn field_dashboard(report: &std::path::Path, graph: Option<&std::path::Path>) -> Value {
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let html = report.with_extension("html");
    let mut command = Command::new(report_python());
    command.arg(root.join("ui/display-roomeq"));
    if let Some(graph) = graph {
        command.arg(graph);
    }
    let out = command
        .arg("--field-report")
        .arg(report)
        .arg("-o")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let output = std::fs::read_to_string(html).unwrap();
    let (_, payload) = output
        .split_once("<script id=\"report-payload\" type=\"application/json\">")
        .unwrap();
    serde_json::from_str(payload.split_once("</script>").unwrap().0).unwrap()
}

fn native_field_sections(report: &std::path::Path, graph: &std::path::Path) -> String {
    autoeq_report_native::load_saved_bundle(graph)
        .unwrap()
        .field_report_document(report)
        .unwrap()
        .browser_payload()["sections"]
        .to_string()
}

fn report_python() -> std::ffi::OsString {
    if let Some(python) = std::env::var_os("ROOMEQ_REPORT_PYTHON") {
        return python;
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    for candidate in ["venv/bin/python", ".venv/bin/python"] {
        let path = root.join(candidate);
        if path.is_file() {
            return path.into_os_string();
        }
    }
    "python3".into()
}

fn write_impulse(path: &std::path::Path, amplitude: f32, delay: usize) {
    let mut wav = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for i in 0..64 {
        wav.write_sample(if i == delay { amplitude } else { 0.0 })
            .unwrap();
    }
    wav.finalize().unwrap();
}

fn prediction_inputs(fixture: &Fixture, synthetic: bool) -> (PathBuf, PathBuf) {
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

fn generate_binary(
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
fn roadmap_correction_generated_prediction_binary_roundtrip() {
    for synthetic_plant in [false, true] {
        // All data are synthetic. false exercises only operator-declared classification.
        let mut fixture = Fixture::new(false, 0.5, 48);
        let (graph, inputs) = prediction_inputs(&fixture, synthetic_plant);
        let output = generate_binary(&fixture, &graph, &inputs, "generated");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        fixture.plan = fixture
            .dir
            .path()
            .join("generated/verification-bundle.json");
        let bundle = read_json(&fixture.plan);
        assert_eq!(bundle["ir_comparisons"].as_array().unwrap().len(), 2);
        let predicted = &bundle["ir_comparisons"][0]["prediction"];
        for level in predicted["spl"].as_array().unwrap() {
            assert!((level.as_f64().unwrap() + 6.020599913279624).abs() < 1e-9);
        }
        assert!((predicted["phase"][0].as_f64().unwrap() + 36.0).abs() < 1e-9);
        assert_eq!(
            bundle["prediction_provenance"]["kind"],
            "serialized_graph_prediction"
        );
        let mut captures = read_json(&fixture.manifest);
        captures["graph_id"] = bundle["candidate_graph"].clone();
        for capture in captures["captures"].as_array_mut().unwrap() {
            capture["graph_id"] = bundle["candidate_graph"].clone();
        }
        write_json(&fixture.manifest, &captures);
        let report = fixture.expect_code(if synthetic_plant { 1 } else { 0 });
        assert_eq!(
            report["coverage_plan_sha256"],
            roomeq_cli::verification::sha256_file_hex(&fixture.plan).unwrap()
        );
        assert!(
            report["comparisons"]
                .as_array()
                .unwrap()
                .iter()
                .all(|c| c["report"]["passed"] == true)
        );
        if synthetic_plant {
            assert_eq!(
                report["comparisons"][0]["report"]["evidence_class"],
                "simulated"
            );
        }
        // Existing plans must never be overwritten, including a raw file at this path.
        let before = std::fs::read(&fixture.plan).unwrap();
        assert_eq!(
            generate_binary(&fixture, &graph, &inputs, "generated")
                .status
                .code(),
            Some(2)
        );
        assert_eq!(std::fs::read(&fixture.plan).unwrap(), before);
    }
}

#[test]
fn roadmap_correction_generated_binding_rejects_mutations() {
    for case in [
        "prediction",
        "budget",
        "synthetic",
        "provenance",
        "graph",
        "resource",
        "binding_missing",
        "rebound_synthetic",
        "rebound_graph",
        "rebound_budget",
    ] {
        let mut fixture = Fixture::new(false, 0.5, 48);
        let (graph, inputs) = prediction_inputs(&fixture, true);
        let output = generate_binary(&fixture, &graph, &inputs, "bound");
        assert_eq!(output.status.code(), Some(0));
        fixture.plan = fixture.dir.path().join("bound/verification-bundle.json");
        let mut plan = read_json(&fixture.plan);
        let mut manifest = read_json(&fixture.manifest);
        manifest["graph_id"] = plan["candidate_graph"].clone();
        for capture in manifest["captures"].as_array_mut().unwrap() {
            capture["graph_id"] = plan["candidate_graph"].clone();
        }
        write_json(&fixture.manifest, &manifest);
        match case {
            "prediction" => plan["ir_comparisons"][0]["prediction"]["spl"][0] = json!(-3.0),
            "budget" | "rebound_budget" => {
                plan["ir_comparisons"][0]["tolerances"]["max_magnitude_deviation_db"] = json!(100.0)
            }
            "synthetic" | "rebound_synthetic" => {
                for comparison in plan["ir_comparisons"].as_array_mut().unwrap() {
                    comparison["synthetic_prediction"] = json!(false);
                }
            }
            "provenance" => plan["prediction_provenance"]["inputs"]["synthetic"] = json!(false),
            "graph" | "rebound_graph" => {
                plan["prediction_graph"]["channels"]["left"]["plugins"][0]["parameters"]["gain_db"] =
                    json!(0.0)
            }
            "resource" => {
                plan["prediction_provenance"]["resource_sha256"]["unexpected.wav"] = json!("hash")
            }
            "binding_missing" => {
                plan.as_object_mut().unwrap().remove("prediction_binding");
            }
            _ => unreachable!(),
        }
        if case.starts_with("rebound_") {
            plan.as_object_mut().unwrap().remove("prediction_binding");
            let binding = roomeq_model::payload_binding::PayloadBinding::new(
                &plan,
                plan["candidate_graph"].as_str().unwrap(),
            );
            plan["prediction_binding"] = serde_json::to_value(binding).unwrap();
        }
        write_json(&fixture.plan, &plan);
        let output = fixture.run();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!fixture.report.exists());
    }
}

#[test]
fn roadmap_correction_generated_identity_excludes_decision_metadata() {
    let fixture = Fixture::new(true, 0.5, 48);
    let (graph_path, inputs) = prediction_inputs(&fixture, true);
    let mut graph: roomeq_model::DspGraph = serde_json::from_value(read_json(&graph_path)).unwrap();
    let identity =
        roomeq_workflow::final_ledger::finalize_output_ledger(&mut graph, &[], &Default::default())
            .unwrap();
    assert!(graph.correction_decisions.is_some());
    write_json(&graph_path, &serde_json::to_value(graph).unwrap());
    let output = generate_binary(&fixture, &graph_path, &inputs, "finalized");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan = read_json(
        &fixture
            .dir
            .path()
            .join("finalized/verification-bundle.json"),
    );
    assert_eq!(plan["candidate_graph"], identity.fingerprint);
    assert!(
        plan["prediction_graph"]
            .get("correction_decisions")
            .is_none()
    );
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

#[test]
fn roadmap_correction_generated_prediction_routes_and_correlated_inputs() {
    let fixture = Fixture::new(true, 0.5, 48);
    let (graph_path, inputs_path) = prediction_inputs(&fixture, true);
    let mut graph = read_json(&graph_path);
    for channel in ["left", "right"] {
        for plugin in graph["channels"][channel]["plugins"]
            .as_array_mut()
            .unwrap()
        {
            plugin["parameters"]["room_eq_stage"] = json!("pre_route");
        }
    }
    graph["channels"]["sub"] = json!({"channel": "sub", "plugins": [
        {"plugin_type": "gain", "parameters": {"gain_db": 3.0, "room_eq_stage": "post_route"}}
    ]});
    let routes: Vec<_> = ["left", "right"].iter().enumerate().map(|(index, input)| json!({
        "source_channel": input, "source_index": index, "destination": "sub", "destination_index": 0,
        "pre_chain_channel": input, "post_chain_channel": "sub", "route_kind": "low", "crossover_type": "LR24",
        "gain_db": 6.020599913279624, "gain_linear": 2.0, "matrix_gain": 1.0,
        "delay_ms": 0.0, "polarity_inverted": false
    })).collect();
    graph["metadata"] = json!({"pre_score": 0, "post_score": 0, "algorithm": "test", "iterations": 0, "timestamp": "test",
    "bass_management": {"routing_title": "test", "enabled": true, "crossover_type": "LR24",
        "redirected_bass_enabled": true, "sub_trim_db": 0, "max_sub_boost_db": 0, "headroom_margin_db": 0,
        "gain_limited": false, "physical_sub_outputs": ["sub"], "redirected_bass_channel_count": 2,
        "lfe_headroom_required_db": 0, "signal_flow": [], "signal_flow_advisories": [], "advisory": "test only",
        "routing_graph": {"physical_sub_outputs": ["sub"], "input_channels": ["left","right"],
            "output_channels": ["sub"], "routes": routes, "advisories": []}
    }});
    write_json(&graph_path, &graph);
    let mut inputs = read_json(&inputs_path);
    inputs["output_assignments"] = json!([]);
    let mut capture = inputs["captures"][0].clone();
    capture["output"] = json!("sub");
    inputs["captures"] = json!([capture]);
    inputs["coherent_trials"] = json!([{"source": "mono", "inputs": {"left": 1.0, "right": 1.0}}]);
    write_json(&inputs_path, &inputs);
    let output = generate_binary(&fixture, &graph_path, &inputs_path, "routed");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bundle = read_json(&fixture.dir.path().join("routed/verification-bundle.json"));
    assert_eq!(
        bundle["manifest"]["source_ids"],
        json!(["left", "mono", "right"])
    );
    for plan in bundle["ir_comparisons"].as_array().unwrap() {
        let expected = if plan["source"] == "mono" {
            9.020599913279624
        } else {
            3.0
        };
        for level in plan["prediction"]["spl"].as_array().unwrap() {
            assert!((level.as_f64().unwrap() - expected).abs() < 1e-9);
        }
    }
    graph["metadata"]["bass_management"]["routing_graph"]["routes"][1]["polarity_inverted"] =
        json!(true);
    write_json(&graph_path, &graph);
    let output = generate_binary(&fixture, &graph_path, &inputs_path, "cancelled");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("zero or nonfinite"));
}

#[test]
fn roadmap_correction_generated_prediction_driver_fir_and_timing_budget() {
    let fixture = Fixture::new(true, 0.5, 48);
    let (graph_path, inputs_path) = prediction_inputs(&fixture, true);
    let mut graph = read_json(&graph_path);
    let mut inputs = read_json(&inputs_path);
    write_impulse(&fixture.dir.path().join("driver.wav"), 0.5, 1);
    for (index, channel) in ["left", "right"].iter().enumerate() {
        graph["channels"][channel]["drivers"] = json!([{"name": "way", "index": 0,
            "plugins": [{"plugin_type": "convolution", "parameters": {"ir_file": "driver.wav"}}]}]);
        inputs["output_assignments"][index]["driver"] = json!("way");
    }
    inputs["max_capture_samples"] = json!(192);
    write_json(&graph_path, &graph);
    write_json(&inputs_path, &inputs);
    let output = generate_binary(&fixture, &graph_path, &inputs_path, "driver");
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bundle = read_json(&fixture.dir.path().join("driver/verification-bundle.json"));
    let level = bundle["ir_comparisons"][0]["prediction"]["spl"][0]
        .as_f64()
        .unwrap();
    assert!((level + 12.041199826559248).abs() < 1e-9);
    assert_eq!(
        bundle["prediction_provenance"]["resource_sha256"]["driver.wav"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    graph["channels"]["left"]["plugins"][1]["parameters"]["delay_ms"] = json!(20.0);
    write_json(&graph_path, &graph);
    let output = generate_binary(&fixture, &graph_path, &inputs_path, "aliased-delay");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("capture duration"));
}

#[test]
fn roadmap_correction_generated_prediction_binary_refuses_invalid_inputs() {
    let fixture = Fixture::new(true, 0.5, 48);
    let (graph, inputs) = prediction_inputs(&fixture, true);
    let original = read_json(&inputs);
    for case in [
        "missing",
        "duplicate",
        "hash",
        "settings",
        "band",
        "plane",
        "calibration",
        "rate",
        "grid",
        "protection",
    ] {
        let mut data = original.clone();
        match case {
            "missing" => {
                data["captures"].as_array_mut().unwrap().pop();
            }
            "duplicate" => {
                let item = data["captures"][0].clone();
                data["captures"].as_array_mut().unwrap().push(item);
            }
            "hash" => data["captures"][0]["file_sha256"] = json!("incorrect"),
            "settings" => {
                data["captures"][0]["settings"]["timing_reference_id"] =
                    json!("different-reference")
            }
            "band" => data["captures"][0]["valid_band_hz"] = json!([200, 500]),
            "plane" => data["capture_plane"] = json!("already_corrected_playback"),
            "calibration" => data["settings"]["calibration_id"] = json!("uncalibrated"),
            "rate" => data["sample_rate_hz"] = json!(44100),
            "grid" => data["frequencies_hz"] = json!([100, 300, 200, 400, 500]),
            "protection" => data["captures"][0]["protection_chain_id"] = json!(""),
            _ => unreachable!(),
        }
        write_json(&inputs, &data);
        let output = generate_binary(&fixture, &graph, &inputs, case);
        assert_eq!(
            output.status.code(),
            Some(2),
            "case {case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !fixture
                .dir
                .path()
                .join(case)
                .join("verification-bundle.json")
                .exists()
        );
    }
}

impl Fixture {
    fn new(synthetic: bool, amplitude: f32, delay_samples: usize) -> Self {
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

    fn run(&self) -> Output {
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

    fn expect_code(&self, code: i32) -> Value {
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
fn roadmap_correction_capture_unknown_calibration_cannot_pass_on_matching_text() {
    let fixture = Fixture::new(false, 0.5, 0);
    let mut plan = read_json(&fixture.plan);
    let mut captures = read_json(&fixture.manifest);
    plan["manifest"]["calibration_id"] = json!(" UnCaLiBrAtEd ");
    for entry in plan["ir_comparisons"].as_array_mut().unwrap() {
        entry["settings"]["calibration_id"] = json!(" UnCaLiBrAtEd ");
    }
    for entry in captures["captures"].as_array_mut().unwrap() {
        entry["ir_analysis"]["settings"]["calibration_id"] = json!(" UnCaLiBrAtEd ");
    }
    write_json(&fixture.plan, &plan);
    write_json(&fixture.manifest, &captures);
    let output = fixture.run();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("settings mismatch"));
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

#[test]
fn roadmap_correction_capture_calibrated_noise_reaches_report_without_baseline() {
    let mut fixture = Fixture::new(true, 0.5, 0);
    let noise_path = fixture.dir.path().join("silent-playback.wav");
    let mut writer = hound::WavWriter::create(
        &noise_path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for index in 0..8192 {
        writer
            .write_sample(
                (0.01 * (std::f64::consts::TAU * 80.0 * index as f64 / 4096.0).sin()) as f32,
            )
            .unwrap();
    }
    writer.finalize().unwrap();
    let calibration_path = fixture.dir.path().join("pressure-calibration.json");
    write_json(
        &calibration_path,
        &json!({
            "calibration_id": "synthetic-pressure-calibration", "pascals_per_sample": 2.0,
            "microphone_id": "synthetic-microphone", "orientation": "synthetic-omnidirectional",
            "acquisition_gain_id": "synthetic-fixed-gain", "reference_conditions": "synthetic numeric oracle, not hardware calibration",
            "response_freqs_hz": [20.0, 20000.0], "response_correction_db": [0.0, 0.0],
            "uncertainty_db": null, "self_noise_note": "not characterized; synthetic fixture"
        }),
    );
    let mut manifest = read_json(&fixture.manifest);
    for entry in manifest["captures"].as_array_mut().unwrap() {
        entry["ir_analysis"]["ambient_noise"] = json!({
            "path": "silent-playback.wav",
            "file_sha256": roomeq_cli::verification::sha256_file_hex(&noise_path).unwrap(),
            "calibration_path": "pressure-calibration.json",
            "calibration_sha256": roomeq_cli::verification::sha256_file_hex(&calibration_path).unwrap(),
            "graph_id": manifest_graph(&fixture), "source": entry["source"], "seat": entry["seat"],
            "acquisition_gain_id": "synthetic-fixed-gain", "synthetic": true,
            "playback_state": "silent", "conditions": "synthetic stationary tone during declared silent playback",
            "settings": {"frame_samples": 4096, "valid_band_hz": [20.0, 20000.0]}
        });
    }
    write_json(&fixture.manifest, &manifest);
    let report = fixture.expect_code(1);
    assert_eq!(report["status"], "insufficient_evidence");
    for comparison in report["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert!(views["ir_step"].is_null());
        let noise = &views["ambient_noise"];
        assert_eq!(noise["evidence_kind"], "synthetic_noise_capture");
        let spectrum = &noise["analysis"]["spectrum"];
        let index = spectrum["freqs"]
            .as_array()
            .unwrap()
            .iter()
            .position(|f| f.as_f64() == Some(1000.0))
            .unwrap();
        let expected = 20.0 * (0.02_f64 / 2.0_f64.sqrt() / 20e-6).log10();
        assert!((spectrum["noise_spl_db"][index].as_f64().unwrap() - expected).abs() < 1e-5);
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let html = fixture.dir.path().join("noise.html");
    let rendered = Command::new(report_python())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .arg(root.join("ui/display-roomeq"))
        .arg("--capture-verification")
        .arg(&fixture.report)
        .arg("-o")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    assert!(
        std::fs::read_to_string(html)
            .unwrap()
            .contains("Calibrated ambient noise")
    );
    let original_calibration = read_json(&calibration_path);
    // Protect both newly referenced raw resources, including hard-link aliases.
    let alias = fixture.dir.path().join("noise-alias.wav");
    std::fs::hard_link(&noise_path, &alias).unwrap();
    for destination in [&noise_path, &calibration_path, &alias] {
        let original = std::fs::read(destination).unwrap();
        fixture.report = destination.clone();
        let output = fixture.run();
        assert_eq!(output.status.code(), Some(2));
        let expected_guard = if destination == &alias {
            "Verification report destination must be new"
        } else {
            "must not replace its noise capture or calibration"
        };
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected_guard),
            "{}: {}",
            destination.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(std::fs::read(destination).unwrap(), original);
    }
    for (field, value, message) in [
        ("graph_id", "stale-graph", "declaration mismatch"),
        ("seat", "other-seat", "declaration mismatch"),
        ("source", "other-source", "declaration mismatch"),
        ("playback_state", "stimulus-playing", "declaration mismatch"),
        (
            "acquisition_gain_id",
            "changed-gain",
            "acquisition gain differs",
        ),
        (
            "file_sha256",
            "changed-hash",
            "capture content hash mismatch",
        ),
    ] {
        let mut invalid = manifest.clone();
        invalid["captures"][0]["ir_analysis"]["ambient_noise"][field] = json!(value);
        write_json(&fixture.manifest, &invalid);
        fixture.report = fixture
            .dir
            .path()
            .join(format!("noise-invalid-{field}.json"));
        let output = fixture.run();
        assert_eq!(output.status.code(), Some(2), "{field}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{field}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let mut reused_ir = manifest.clone();
    let ir_path = reused_ir["captures"][0]["path"].clone();
    let ir_hash = reused_ir["captures"][0]["ir_analysis"]["file_sha256"].clone();
    reused_ir["captures"][0]["ir_analysis"]["ambient_noise"]["path"] = ir_path;
    reused_ir["captures"][0]["ir_analysis"]["ambient_noise"]["file_sha256"] = ir_hash;
    write_json(&fixture.manifest, &reused_ir);
    fixture.report = fixture.dir.path().join("noise-reused-ir.json");
    let output = fixture.run();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("separate from the imported IR"));

    // Explicitly supplied but unsupported numeric calibration withholds SPL.
    // It neither invents a floor nor upgrades the acoustic comparison.
    let mut unsupported = original_calibration.clone();
    unsupported["pascals_per_sample"] = json!(0.0);
    write_json(&calibration_path, &unsupported);
    for entry in manifest["captures"].as_array_mut().unwrap() {
        entry["ir_analysis"]["ambient_noise"]["calibration_sha256"] =
            json!(roomeq_cli::verification::sha256_file_hex(&calibration_path).unwrap());
    }
    write_json(&fixture.manifest, &manifest);
    fixture.report = fixture.dir.path().join("noise-unsupported.json");
    let unsupported = fixture.expect_code(1);
    for comparison in unsupported["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert!(views["ambient_noise"].is_null());
        assert!(
            views["unavailable"]["ambient_noise"]
                .as_str()
                .unwrap()
                .contains("numeric pressure calibration")
        );
    }
    // A modified calibration resource cannot silently authorize absolute SPL.
    write_json(&calibration_path, &json!({"pascals_per_sample": 200.0}));
    fixture.report = fixture.dir.path().join("noise-modified.json");
    let output = fixture.run();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("noise calibration content hash mismatch")
    );
}

fn manifest_graph(fixture: &Fixture) -> Value {
    read_json(&fixture.plan)["candidate_graph"].clone()
}

fn add_baseline_captures(fixture: &Fixture) -> Value {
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
fn roadmap_correction_capture_matched_ir_step_views() {
    let fixture = Fixture::new(true, 0.5, 0);
    add_baseline_captures(&fixture);
    let report = fixture.expect_code(1);
    assert_eq!(report["status"], "insufficient_evidence");
    for comparison in report["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert_eq!(views["evidence_kind"], "synthetic_capture_pair");
        let view = &views["ir_step"];
        assert_eq!(view["pre_ir"][0], 0.0);
        assert_eq!(view["pre_ir"][2], 0.25);
        assert_eq!(view["pre_step"][1], 0.0);
        assert_eq!(view["pre_step"][63], 0.25);
        assert_eq!(view["post_ir"][0], 0.5);
        assert_eq!(view["post_step"][63], 0.5);
        assert_eq!(view["times_ms"][48], 1.0);
        assert_eq!(view["common_reference"], "test-loopback");
        assert_eq!(
            view["provenance"]["measurement_ids"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(views["unavailable"]["decay"].is_string());
        assert!(
            views["etc"].is_null(),
            "short bass-only IR cannot supply full octave ETC"
        );
        assert!(views["unavailable"]["etc"].is_string());
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let html = fixture.dir.path().join("captures.html");
    let rendered = Command::new(report_python())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .arg(root.join("ui/display-roomeq"))
        .arg("--capture-verification")
        .arg(&fixture.report)
        .arg("-o")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    let rendered = std::fs::read_to_string(html).unwrap();
    assert!(rendered.contains("synthetic_capture_pair"));
    assert!(rendered.contains("&quot;STEP&quot;"));
    assert!(rendered.contains("raw sample units"));
    assert!(!rendered.contains("binding changed"));
    assert_eq!(rendered.matches("class=\"report-figure\"").count(), 4);
    let legacy = Fixture::new(true, 0.5, 0).expect_code(1);
    assert!(legacy["comparisons"][0]["capture_views"]["ir_step"].is_null());
    assert!(legacy["comparisons"][0]["capture_views"]["unavailable"]["ir_step"].is_string());
}

#[test]
fn roadmap_correction_capture_baseline_mismatch_and_overwrite_refuse() {
    for field in [
        "graph_id",
        "file_sha256",
        "source",
        "seat",
        "stimulus_hash",
        "settings",
        "valid_band_hz",
    ] {
        let fixture = Fixture::new(true, 0.5, 0);
        let mut manifest = add_baseline_captures(&fixture);
        let baseline = &mut manifest["captures"][0]["ir_analysis"]["baseline"];
        match field {
            "settings" => baseline["settings"]["magnitude_offset_db"] = json!(1.0),
            "valid_band_hz" => baseline[field] = json!([100, 400]),
            _ => baseline[field] = json!("wrong"),
        }
        write_json(&fixture.manifest, &manifest);
        assert_eq!(fixture.run().status.code(), Some(2), "{field}");
    }
    let mut fixture = Fixture::new(true, 0.5, 0);
    add_baseline_captures(&fixture);
    fixture.report = fixture.dir.path().join("baseline-left.wav");
    let before = std::fs::read(&fixture.report).unwrap();
    assert_eq!(fixture.run().status.code(), Some(2));
    assert_eq!(std::fs::read(&fixture.report).unwrap(), before);
}

#[test]
fn roadmap_correction_capture_matched_etc_reaches_report() {
    let fixture = Fixture::new(true, 0.5, 0);
    let mut manifest = add_baseline_captures(&fixture);
    let mut plan = read_json(&fixture.plan);
    for entry in manifest["captures"].as_array_mut().unwrap() {
        let candidate = PathBuf::from(entry["path"].as_str().unwrap());
        let baseline = fixture
            .dir
            .path()
            .join(entry["ir_analysis"]["baseline"]["path"].as_str().unwrap());
        for (path, amplitude) in [(&candidate, 0.5_f32), (&baseline, 0.25_f32)] {
            let mut writer = hound::WavWriter::create(
                path,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 48_000,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .unwrap();
            for index in 0..4096 {
                writer
                    .write_sample(if index == 480 { amplitude } else { 0.0 })
                    .unwrap();
            }
            writer.finalize().unwrap();
        }
        entry["ir_analysis"]["file_sha256"] =
            json!(roomeq_cli::verification::sha256_file_hex(&candidate).unwrap());
        entry["ir_analysis"]["valid_band_hz"] = json!([100.0, 6000.0]);
        entry["ir_analysis"]["baseline"]["file_sha256"] =
            json!(roomeq_cli::verification::sha256_file_hex(&baseline).unwrap());
        entry["ir_analysis"]["baseline"]["valid_band_hz"] = json!([100.0, 6000.0]);
    }
    for comparison in plan["ir_comparisons"].as_array_mut().unwrap() {
        let frequencies: Vec<f64> = (100..=500).map(f64::from).collect();
        comparison["prediction"] = json!({"freq": frequencies,
            "spl": vec![20.0 * 0.5_f64.log10(); 401],
            "phase": frequencies.iter().map(|frequency| -360.0 * frequency * 0.01).collect::<Vec<_>>()});
    }
    write_json(&fixture.plan, &plan);
    write_json(&fixture.manifest, &manifest);
    let report = fixture.expect_code(1);
    for comparison in report["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert_eq!(views["evidence_kind"], "synthetic_capture_pair");
        assert!(views["unavailable"].get("etc").is_none());
        for band in views["etc"]["bands"].as_array().unwrap() {
            assert!((band["pre_db"][480].as_f64().unwrap()).abs() < 1e-10);
            assert!(
                (band["post_db"][480].as_f64().unwrap() - 20.0 * 2.0_f64.log10()).abs() < 1e-10
            );
        }
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let html = fixture.dir.path().join("etc.html");
    let rendered = Command::new(report_python())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .arg(root.join("ui/display-roomeq"))
        .arg("--capture-verification")
        .arg(&fixture.report)
        .arg("-o")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    let rendered = std::fs::read_to_string(html).unwrap();
    assert!(rendered.contains("Matched octave ETC"));
    assert!(rendered.contains("ETC 500 Hz"));
    assert!(rendered.contains("ETC 4000 Hz"));
    assert_eq!(rendered.matches("class=\"report-figure\"").count(), 12);
}

#[test]
fn roadmap_correction_capture_matched_decay_reaches_report() {
    let mut fixture = Fixture::new(true, 0.5, 0);
    let mut manifest = add_baseline_captures(&fixture);
    let mut plan = read_json(&fixture.plan);
    for entry in manifest["captures"].as_array_mut().unwrap() {
        let candidate = PathBuf::from(entry["path"].as_str().unwrap());
        let baseline = fixture
            .dir
            .path()
            .join(entry["ir_analysis"]["baseline"]["path"].as_str().unwrap());
        for (path, amplitude) in [(&candidate, 0.125_f64), (&baseline, 0.25_f64)] {
            let mut writer = hound::WavWriter::create(
                path,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 48_000,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .unwrap();
            for index in 0..5760 {
                let t = index as f64 / 48_000.0;
                let signal = if t < 0.08 {
                    [500.0, 1000.0, 2000.0, 4000.0]
                        .iter()
                        .map(|frequency| (std::f64::consts::TAU * frequency * t).cos())
                        .sum::<f64>()
                        * amplitude
                        * (-3.0 * 10.0_f64.ln() * t / 0.04).exp()
                } else {
                    0.0
                };
                writer.write_sample(signal as f32).unwrap();
            }
            writer.finalize().unwrap();
        }
        entry["ir_analysis"]["file_sha256"] =
            json!(roomeq_cli::verification::sha256_file_hex(&candidate).unwrap());
        entry["ir_analysis"]["valid_band_hz"] = json!([100.0, 6000.0]);
        entry["ir_analysis"]["baseline"]["file_sha256"] =
            json!(roomeq_cli::verification::sha256_file_hex(&baseline).unwrap());
        entry["ir_analysis"]["baseline"]["valid_band_hz"] = json!([100.0, 6000.0]);
        entry["ir_analysis"]["decay"] = json!({
            "noise_window_ms": [90.0, 120.0],
            "minimum_fit_margin_db": 10.0,
            "minimum_r_squared": 0.95
        });
    }
    for comparison in plan["ir_comparisons"].as_array_mut().unwrap() {
        comparison["prediction"] = json!({"freq": (100..=500).map(f64::from).collect::<Vec<_>>(),
            "spl": vec![0.0; 401], "phase": vec![0.0; 401]});
    }
    write_json(&fixture.plan, &plan);
    write_json(&fixture.manifest, &manifest);
    let report = fixture.expect_code(1);
    for comparison in report["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert_eq!(views["evidence_kind"], "synthetic_capture_pair");
        let decay = &views["decay"];
        assert_eq!(decay["method"], "finite_window_octave_schroeder_v1");
        for center in [500.0, 1000.0, 2000.0, 4000.0] {
            let band = decay["bands"]
                .as_array()
                .unwrap()
                .iter()
                .find(|band| band["center_hz"].as_f64() == Some(center))
                .unwrap();
            assert!((band["post_db"][0].as_f64().unwrap() + 20.0 * 2.0_f64.log10()).abs() < 1e-8);
            let pre_fit = band["pre_fit"]["extrapolated_60_db_seconds"]
                .as_f64()
                .unwrap();
            let post_fit = band["post_fit"]["extrapolated_60_db_seconds"]
                .as_f64()
                .unwrap();
            assert!((pre_fit - 0.04).abs() < 0.005, "{center}: {pre_fit}");
            assert!((pre_fit - post_fit).abs() < 1e-10);
        }
    }
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let html = fixture.dir.path().join("decay.html");
    let rendered = Command::new(report_python())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .arg(root.join("ui/display-roomeq"))
        .arg("--capture-verification")
        .arg(&fixture.report)
        .arg("-o")
        .arg(&html)
        .output()
        .unwrap();
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    let rendered = std::fs::read_to_string(html).unwrap();
    assert!(rendered.contains("Matched octave decay"));
    assert!(rendered.contains("Normalized decay 500 Hz"));
    assert!(rendered.contains("not passive-room RT"));

    // Unsupported noise support withholds decay, never a fitted success or
    // a fabricated noise floor. The independently supported IR view survives.
    for entry in manifest["captures"].as_array_mut().unwrap() {
        entry["ir_analysis"]["decay"]["noise_window_ms"] = json!([110.0, 150.0]);
    }
    write_json(&fixture.manifest, &manifest);
    fixture.report = fixture.dir.path().join("decay-unsupported.json");
    let unavailable = fixture.expect_code(1);
    for comparison in unavailable["comparisons"].as_array().unwrap() {
        let views = &comparison["capture_views"];
        assert!(views["decay"].is_null());
        assert!(
            views["unavailable"]["decay"]
                .as_str()
                .unwrap()
                .contains("noise window")
        );
        assert!(views["ir_step"].is_object());
    }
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
fn roadmap_correction_capture_binary_requires_every_route() {
    for reverse in [false, true] {
        for case in ["mixed_evidence", "missing_phase", "failed_route"] {
            let fixture = Fixture::new(false, 0.5, 0);
            let mut manifest = read_json(&fixture.manifest);
            let mut plan = read_json(&fixture.plan);
            match case {
                "mixed_evidence" => manifest["captures"][0]["synthetic"] = json!(true),
                "missing_phase" => plan["ir_comparisons"][0]["prediction"]["phase"] = Value::Null,
                "failed_route" => {
                    plan["ir_comparisons"][0]["prediction"]["spl"] = json!([0, 0, 0, 0, 0])
                }
                _ => unreachable!(),
            }
            if reverse {
                plan["ir_comparisons"].as_array_mut().unwrap().reverse();
            }
            write_json(&fixture.manifest, &manifest);
            write_json(&fixture.plan, &plan);
            let report = fixture.expect_code(1);
            assert_eq!(
                report["status"],
                if case == "failed_route" {
                    "rejected"
                } else {
                    "insufficient_evidence"
                }
            );
            assert_eq!(report["comparisons"].as_array().unwrap().len(), 2);
        }
    }
}

#[test]
fn roadmap_correction_capture_binary_rejects_invalid_handoffs() {
    for case in [
        "hash",
        "settings",
        "coverage",
        "duplicate",
        "band",
        "phase_grid",
        "trial",
        "nan",
    ] {
        let fixture = Fixture::new(true, if case == "nan" { f32::NAN } else { 0.5 }, 0);
        let mut manifest = read_json(&fixture.manifest);
        let mut plan = read_json(&fixture.plan);
        match case {
            "hash" => manifest["captures"][0]["ir_analysis"]["file_sha256"] = json!("wrong"),
            "settings" => {
                manifest["captures"][0]["ir_analysis"]["settings"]["timing_reference_id"] =
                    json!("different")
            }
            "coverage" => {
                manifest["captures"].as_array_mut().unwrap().pop();
            }
            "duplicate" => {
                let duplicate = plan["ir_comparisons"][0].clone();
                plan["ir_comparisons"]
                    .as_array_mut()
                    .unwrap()
                    .push(duplicate);
            }
            "band" => manifest["captures"][0]["ir_analysis"]["valid_band_hz"] = json!([200, 500]),
            "phase_grid" => plan["ir_comparisons"][0]["prediction"]["freq"][4] = json!(10_000),
            "trial" => manifest["trial_level"] = json!("dynamic_limiter"),
            "nan" => {}
            _ => unreachable!(),
        }
        write_json(&fixture.manifest, &manifest);
        write_json(&fixture.plan, &plan);
        let output = fixture.run();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{case}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !fixture.report.exists(),
            "{case} must not emit a successful report"
        );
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

#[test]
fn commissioning_session_resumes_relocates_and_detects_stale_take() {
    let fixture = Fixture::new(true, 0.5, 0);
    let mut graph = roomeq_model::DspGraph::new("capture-test");
    graph.add_channel("left", Vec::new());
    graph.add_channel("right", Vec::new());
    let graph_path = fixture.dir.path().join("graph.json");
    write_json(&graph_path, &serde_json::to_value(graph).unwrap());
    let mut manifest = add_baseline_captures(&fixture);
    let right = fixture.dir.path().join("right.wav");
    write_impulse(&right, 0.4, 0);
    manifest["captures"][1]["ir_analysis"]["file_sha256"] =
        json!(roomeq_cli::verification::sha256_file_hex(&right).unwrap());
    let left_only = fixture.dir.path().join("left.json");
    let right_only = fixture.dir.path().join("right.json");
    let mut partial = manifest.clone();
    partial["captures"] = json!([manifest["captures"][0].clone()]);
    write_json(&left_only, &partial);
    partial["captures"] = json!([manifest["captures"][1].clone()]);
    write_json(&right_only, &partial);
    let session = fixture.dir.path().join("session.json");
    let invoke = || {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .arg("--verification-session")
            .arg(&session)
            .output()
            .unwrap()
    };
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--coverage-plan")
        .arg(&fixture.plan)
        .arg("--verification-session-graph")
        .arg(&graph_path)
        .arg("--verify-captures")
        .arg(&left_only)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("right, seat MLP"));
    let mut wrong = partial.clone();
    wrong["captures"][0]["seat"] = json!("wrong-seat");
    let wrong_manifest = fixture.dir.path().join("wrong-seat.json");
    write_json(&wrong_manifest, &wrong);
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--verify-captures")
        .arg(&wrong_manifest)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("wrong-seat"));
    let wrong_rate = fixture.dir.path().join("wrong-rate.wav");
    let mut wav = hound::WavWriter::create(
        &wrong_rate,
        hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    wav.write_sample(0.5_f32).unwrap();
    wav.finalize().unwrap();
    let mut rate_manifest = partial.clone();
    rate_manifest["captures"][0]["path"] = json!(wrong_rate);
    rate_manifest["captures"][0]["ir_analysis"]["file_sha256"] =
        json!(roomeq_cli::verification::sha256_file_hex(&wrong_rate).unwrap());
    let rate_path = fixture.dir.path().join("wrong-rate.json");
    write_json(&rate_path, &rate_manifest);
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--verify-captures")
        .arg(rate_path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("sample rate"));
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--verify-captures")
        .arg(&right_only)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("coverage complete"));
    let output = invoke();
    assert!(output.status.success());
    // Reopen a copied session whose index lost one take's evidence references.
    let copied_session = fixture.dir.path().join("copied-session.json");
    let complete_state = read_json(&session);
    for keep in [Some("baseline-right.wav"), Some("right.wav"), None] {
        let mut copied = complete_state.clone();
        let takes = copied["revisions"][0]["takes"].as_array_mut().unwrap();
        for take in takes {
            let is_right = take["entry"]["source"] == "right";
            let deps = take["dependencies"].as_array_mut().unwrap();
            if is_right {
                deps.retain(|item| keep.is_some_and(|path| item["path"] == path));
            } else {
                deps.reverse();
            }
        }
        write_json(&copied_session, &copied);
        let resume = |args: &[&std::ffi::OsStr]| {
            Command::new(env!("CARGO_BIN_EXE_roomeq"))
                .arg("--verification-session")
                .arg(&copied_session)
                .args(args)
                .output()
                .unwrap()
        };
        let pending = resume(&[]);
        let message = String::from_utf8_lossy(&pending.stdout);
        assert!(pending.status.success());
        assert!(
            message.contains("stale capture for source right, seat MLP"),
            "retained {keep:?}: {message}"
        );
        assert!(!message.contains("stale capture for source left"));
        let incomplete_report = fixture.dir.path().join("incomplete-report.json");
        assert_eq!(
            resume(&[
                "--verification-report".as_ref(),
                incomplete_report.as_os_str()
            ])
            .status
            .code(),
            Some(2)
        );
        assert!(!incomplete_report.exists());
        let repaired = resume(&["--verify-captures".as_ref(), right_only.as_os_str()]);
        assert!(
            repaired.status.success(),
            "{}",
            String::from_utf8_lossy(&repaired.stderr)
        );
        assert!(String::from_utf8_lossy(&repaired.stdout).contains("coverage complete"));
        let repaired_history = read_json(&copied_session)["revisions"][0]["takes"].clone();
        let repeated = resume(&["--verify-captures".as_ref(), left_only.as_os_str()]);
        assert!(
            repeated.status.success(),
            "{}",
            String::from_utf8_lossy(&repeated.stderr)
        );
        assert!(
            read_json(&copied_session)["revisions"][0]["takes"] == repaired_history,
            "reimporting the same left take changed the session history"
        );
    }
    let report = fixture.dir.path().join("session-report.json");
    let request_report = || {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .arg("--verification-session")
            .arg(&session)
            .arg("--verification-report")
            .arg(&report)
            .output()
            .unwrap()
    };
    let output = request_report();
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(report.is_file());
    // Reproduce a crash after the report was published and before the session index was saved.
    let mut state = read_json(&session);
    state["revisions"][0]["reports"] = json!([]);
    write_json(&session, &state);
    assert_eq!(request_report().status.code(), Some(1));
    assert_eq!(request_report().status.code(), Some(1));
    assert_eq!(
        read_json(&session)["revisions"][0]["reports"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut second_graph = roomeq_model::DspGraph::new("second-candidate");
    second_graph.add_channel(
        "left",
        vec![roomeq_model::Plugin {
            kind: "gain".into(),
            parameters: json!({"gain_db": -1.0}),
        }],
    );
    second_graph.add_channel("right", Vec::new());
    let second_graph_path = fixture.dir.path().join("graph-2.json");
    write_json(
        &second_graph_path,
        &serde_json::to_value(&second_graph).unwrap(),
    );
    let second_plan = generate_verification_bundle(
        &second_graph,
        &BundleRequest {
            prediction_manifest: None,
            baseline_graph: "1111111111111111".into(),
            calibration_id: "test-calibration".into(),
            stimulus_hash: "test-stimulus".into(),
            seats: vec!["MLP".into()],
            sample_rate_hz: 48_000.0,
        },
        fixture.dir.path(),
        &fixture.dir.path().join("bundle-2"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--coverage-plan")
        .arg(&second_plan)
        .arg("--verification-session-graph")
        .arg(&second_graph_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("Record candidate source left"));
    assert_eq!(
        read_json(&session)["revisions"].as_array().unwrap().len(),
        2
    );
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--coverage-plan")
        .arg(&fixture.plan)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("coverage complete"));
    std::fs::write(&right, b"changed").unwrap();
    let output = invoke();
    assert!(output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains("stale capture for source right, seat MLP")
    );
    let relocated = tempfile::tempdir().unwrap();
    let dst = relocated.path().join("moved");
    std::fs::rename(fixture.dir.path(), &dst).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(dst.join("session.json"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("source right, seat MLP"));
    std::fs::write(dst.join("graph.json"), b"changed").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(dst.join("session.json"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("source left, seat MLP"));
    assert!(message.contains("source right, seat MLP"));
}

#[test]
fn commissioning_registers_baseline_repeats_before_candidate_and_binds_selected_take() {
    let fixture = Fixture::new(true, 0.5, 0);
    let mut graph = roomeq_model::DspGraph::new("capture-test");
    graph.add_channel("left", Vec::new());
    graph.add_channel("right", Vec::new());
    let graph_path = fixture.dir.path().join("graph.json");
    write_json(&graph_path, &serde_json::to_value(&graph).unwrap());
    let session = fixture.dir.path().join("prefit-session.json");
    let settings = json!({"method":"full_ir_dtft_v1", "calibration_id":"test-calibration", "timing_reference_id":"loopback", "magnitude_offset_db":0.0});
    let calibration = fixture.dir.path().join("calibration.json");
    std::fs::write(&calibration, b"calibration-v1").unwrap();
    let setup = json!({"baseline_graph":"1111111111111111", "stimulus_hash":"test-stimulus", "calibration_id":"test-calibration", "sample_rate_hz":48000, "source_ids":["left","right"], "seat_ids":["MLP"], "calibration":{"path":"calibration.json", "sha256":roomeq_cli::verification::sha256_file_hex(&calibration).unwrap()}});
    let mut takes = Vec::new();
    for (source, repeat, amp) in [("left", "a", 0.2), ("left", "b", 0.3), ("right", "a", 0.4)] {
        let filename = format!("pre-{source}-{repeat}.wav");
        let path = fixture.dir.path().join(&filename);
        write_impulse(&path, amp, 2);
        takes.push(json!({"source":source, "seat":"MLP", "repeat_id":repeat,
            "path":filename, "file_sha256":roomeq_cli::verification::sha256_file_hex(&path).unwrap(),
            "settings":settings, "valid_band_hz":[100,500], "synthetic":true}));
    }
    let baseline_path = fixture.dir.path().join("baseline-input.json");
    write_json(
        &baseline_path,
        &json!({"version":"roomeq.baseline-import/v1", "setup":setup, "captures":[takes[0].clone()]}),
    );
    let run_baseline = || {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .arg("--verification-session")
            .arg(&session)
            .arg("--verification-baseline")
            .arg(&baseline_path)
            .output()
            .unwrap()
    };
    let output = run_baseline();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("baseline source right, seat MLP"));
    write_json(
        &baseline_path,
        &json!({"version":"roomeq.baseline-import/v1", "setup":setup, "captures":takes}),
    );
    let output = run_baseline();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        read_json(&session)["baseline"]["takes"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let mut copied = takes[0].clone();
    copied["repeat_id"] = json!("fake-repeat");
    write_json(
        &baseline_path,
        &json!({"version":"roomeq.baseline-import/v1", "setup":setup, "captures":[copied]}),
    );
    let output = run_baseline();
    assert_eq!(output.status.code(), Some(2));
    let failure = &read_json(&session)["failed_attempts"][0];
    assert_eq!(failure["action"], "baseline_import");
    assert!(failure["reason"].as_str().unwrap().contains("fake-repeat"));
    let output = run_baseline();
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(
        read_json(&session)["failed_attempts"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("Previous baseline_import failure"));
    assert_eq!(
        read_json(&session)["baseline"]["takes"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let right = fixture.dir.path().join("right.wav");
    write_impulse(&right, 0.45, 0);
    let mut candidate = read_json(&fixture.manifest);
    for entry in candidate["captures"].as_array_mut().unwrap() {
        entry["ir_analysis"]["settings"] = settings.clone();
        if entry["source"] == "right" {
            entry["ir_analysis"]["file_sha256"] =
                json!(roomeq_cli::verification::sha256_file_hex(&right).unwrap());
        }
    }
    write_json(&fixture.manifest, &candidate);
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--coverage-plan")
        .arg(&fixture.plan)
        .arg("--verification-session-graph")
        .arg(&graph_path)
        .arg("--verify-captures")
        .arg(&fixture.manifest)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Multiple baseline repeats"));
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--coverage-plan")
        .arg(&fixture.plan)
        .arg("--verification-session-graph")
        .arg(&graph_path)
        .arg("--verification-baseline-repeat")
        .arg("a")
        .arg("--verify-captures")
        .arg(&fixture.manifest)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state = read_json(&session);
    assert_eq!(state["revisions"][0]["takes"][0]["baseline_repeat"], "a");
    assert_eq!(
        state["revisions"][0]["takes"][0]["entry"]["ir_analysis"]["baseline"]["file_sha256"],
        takes[0]["file_sha256"]
    );
    let deployment = fixture.dir.path().join("deployment.json");
    write_json(
        &deployment,
        &json!({"graph_id":read_json(&fixture.plan)["candidate_graph"], "endpoint":"operator endpoint", "sample_rate_hz":48000, "output_assignments":{"left":0,"right":1}, "evidence":{"kind":"operator_declared"}}),
    );
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--verification-deployment")
        .arg(deployment)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        read_json(&session)["revisions"][0]["deployments"][0]["evidence_kind"],
        "operator_declared"
    );
    std::fs::write(calibration, b"different calibration").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("source left, seat MLP"));
}

#[test]
fn commissioning_accepts_legacy_baseline_with_unknown_timing_without_claiming_a_comparison() {
    let fixture = Fixture::new(true, 0.5, 0);
    let take = fixture.dir.path().join("left.wav");
    let import = fixture.dir.path().join("legacy-baseline.json");
    let session = fixture.dir.path().join("legacy-session.json");
    write_json(
        &import,
        &json!({"version":"roomeq.baseline-import/v1",
        "setup":{"baseline_graph":"1111111111111111","stimulus_hash":"test-stimulus","calibration_id":"test-calibration","sample_rate_hz":48000,"source_ids":["left"],"seat_ids":["MLP"]},
        "captures":[{"source":"left","seat":"MLP","path":"left.wav","file_sha256":roomeq_cli::verification::sha256_file_hex(&take).unwrap(),"settings":{"method":"full_ir_dtft_v1","calibration_id":"test-calibration","timing_reference_id":"unknown","magnitude_offset_db":0.0},"valid_band_hz":[100,500],"synthetic":true}]}),
    );
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .arg("--verification-session")
        .arg(&session)
        .arg("--verification-baseline")
        .arg(import)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state = read_json(&session);
    assert_eq!(
        state["baseline"]["takes"][0]["repeat_id"],
        "legacy-single-take"
    );
    assert_eq!(
        state["baseline"]["takes"][0]["settings"]["timing_reference_id"],
        "unknown"
    );
    assert!(state["revisions"].as_array().unwrap().is_empty());
}

#[test]
fn commissioning_reports_select_the_frozen_source_on_a_stereo_rig() {
    let fixture = Fixture::new(true, 0.5, 0);
    let dir = fixture.dir.path();
    let mut graph = roomeq_model::DspGraph::new("capture-test");
    for source in ["left", "right"] {
        graph.add_channel(source, Vec::new());
    }
    write_json(
        &dir.join("graph.json"),
        &serde_json::to_value(graph).unwrap(),
    );
    let bundle = read_json(&fixture.plan);
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .current_dir(dir)
            .args(["--verification-session", "session.json"])
            .args(args)
            .output()
            .unwrap()
    };
    let plan = fixture.plan.strip_prefix(dir).unwrap().to_str().unwrap();
    assert!(
        run(&[
            "--coverage-plan",
            plan,
            "--verification-session-graph",
            "graph.json"
        ])
        .status
        .success()
    );
    for source in ["left", "right"] {
        let path = format!("{source}.protocol.json");
        write_json(
            &dir.join(&path),
            &json!({
                "version":"roomeq.field-session-protocol/v1", "stimulus_hash":"test-stimulus",
                "sample_rate_hz":48000, "baseline_repeat_id":"b",
                "protocol":{
                    "version":"field-decision-v1","rig_id":"stereo","source_id":source,
                    "calibration_id":"test-calibration","level_reference_id":"fixed",
                    "baseline_graph_id":bundle["baseline_graph"],"candidate_graph_id":bundle["candidate_graph"],
                    "candidate_frozen_before_held_out":true,"frequencies_hz":[100,200],
                    "target_db":[80,80],"band_hz":[100,200],"training_seat_ids":["train"],
                    "seats":[{"seat_id":"MLP","held_out":true,"protected":true,"max_regression_db":1}],
                    "minimum_improvement_db":0.2,"repeat_multiplier":1,"calibration_uncertainty_db":0.1,
                    "max_output_dbfs":-3
                }
            }),
        );
        assert!(
            run(&["--verification-field-protocol", &path])
                .status
                .success()
        );
    }
    let frozen = read_json(&dir.join("session.json"))["revisions"][0]["field_protocols"].clone();
    for (field, value, reason) in [
        ("training_seat_ids", json!(["MLP"]), "MLP"),
        ("max_out_of_band_change_db", json!(0.5), "out-of-band"),
    ] {
        let mut invalid = read_json(&dir.join("left.protocol.json"));
        invalid["protocol"][field] = value;
        write_json(&dir.join("invalid.json"), &invalid);
        let refused = run(&["--verification-field-protocol", "invalid.json"]);
        assert_eq!(refused.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&refused.stderr).contains(reason));
    }
    assert_eq!(
        read_json(&dir.join("session.json"))["revisions"][0]["field_protocols"],
        frozen
    );
    for source in ["left", "right"] {
        let protocol = format!("{source}.protocol.json");
        let destination = format!("{source}.report.json");
        let report = run(&[
            "--verification-field-protocol",
            &protocol,
            "--verification-field-report",
            &destination,
        ]);
        assert_eq!(
            report.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&report.stderr)
        );
        let payload = &read_json(&dir.join(&destination))["payload"];
        assert_eq!(
            payload["source_id"], source,
            "selected protocol for {source}"
        );
        assert_eq!(
            payload["measured_decision"]["decision"],
            "insufficient_evidence"
        );
        assert_eq!(
            payload["protocol_sha256"],
            roomeq_cli::verification::sha256_file_hex(&dir.join(protocol)).unwrap()
        );
    }
    let ambiguous = run(&["--verification-field-report", "new.json"]);
    assert_eq!(ambiguous.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&ambiguous.stderr).contains("--verification-field-protocol"));
    assert!(!dir.join("new.json").exists());
    let previous = std::fs::read(dir.join("left.report.json")).unwrap();
    assert_eq!(
        run(&["--verification-field-report", "left.report.json"])
            .status
            .code(),
        Some(1)
    );
    assert_eq!(
        run(&[
            "--verification-field-protocol",
            "right.protocol.json",
            "--verification-field-report",
            "left.report.json"
        ])
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        std::fs::read(dir.join("left.report.json")).unwrap(),
        previous
    );
}

#[test]
fn commissioning_field_decision_keeps_absolute_levels_and_protected_seat_visible() {
    for (protected_amplitude, synthetic, expected_diagnostic) in [
        (0.6_f32, false, "accept"),
        (0.1_f32, false, "retain_baseline"),
        (0.6_f32, true, "accept"),
    ] {
        // This is an analytic software fixture. Its operator identities are test declarations, not field measurements.
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        let mut graph = roomeq_model::DspGraph::new("field-control");
        graph.add_channel("left", Vec::new());
        let graph_path = base.join("graph.json");
        write_json(&graph_path, &serde_json::to_value(&graph).unwrap());
        let plan = generate_verification_bundle(
            &graph,
            &BundleRequest {
                prediction_manifest: None,
                baseline_graph: "1111111111111111".into(),
                calibration_id: "cal".into(),
                stimulus_hash: "stim".into(),
                seats: vec!["held".into(), "protected".into()],
                sample_rate_hz: 48000.0,
            },
            base,
            &base.join("bundle"),
        )
        .unwrap();
        let graph_id = read_json(&plan)["candidate_graph"]
            .as_str()
            .unwrap()
            .to_owned();
        let settings = json!({"method":"full_ir_dtft_v1","calibration_id":"cal","timing_reference_id":"clock","magnitude_offset_db":20.0});
        let cal = base.join("cal.json");
        std::fs::write(&cal, b"calibrated numeric test fixture").unwrap();
        let mut baseline_takes = Vec::new();
        let mut candidate_takes = Vec::new();
        let mut attestations = Vec::new();
        for (seat, b, r, c) in [
            ("held", 0.5_f32, 0.49_f32, 0.9_f32),
            ("protected", 0.51_f32, 0.48_f32, protected_amplitude),
        ] {
            for (arm, repeat, amp) in [("base", "a", b), ("repeat", "b", r), ("candidate", "", c)] {
                let filename = format!("{seat}-{arm}.wav");
                let path = base.join(&filename);
                if seat == "held" && arm == "base" {
                    let csv = base.join("held-base.csv");
                    let mut text = String::from("time_ms,amplitude\n");
                    for i in 0..64 {
                        text.push_str(&format!(
                            "{:.12},{}\n",
                            i as f64 * 1000.0 / 48000.0,
                            if i == 0 { amp } else { 0.0 }
                        ));
                    }
                    std::fs::write(&csv, text).unwrap();
                    let conversion = base.join("conversion.json");
                    write_json(
                        &conversion,
                        &json!({"version":"roomeq.csv-ir-conversion/v1","source_csv":"held-base.csv","output_wav":filename,"handoff_json":"held-handoff.json","sample_rate_hz":48000,"sample_units":"linear_transfer","calibration_id":"cal","level_reference_id":"level","magnitude_offset_db":20.0,"valid_band_hz":[100,500],"timing_reference_id":"clock"}),
                    );
                    let out = Command::new(env!("CARGO_BIN_EXE_roomeq"))
                        .arg("--verification-convert-ir")
                        .arg(&conversion)
                        .output()
                        .unwrap();
                    assert!(
                        out.status.success(),
                        "{}",
                        String::from_utf8_lossy(&out.stderr)
                    );
                    assert_eq!(
                        read_json(&base.join("held-handoff.json"))["settings"]["magnitude_offset_db"],
                        20.0
                    );
                } else {
                    write_impulse(&path, amp, 0);
                }
                let digest = roomeq_cli::verification::sha256_file_hex(&path).unwrap();
                let arm_graph = if arm == "candidate" {
                    graph_id.as_str()
                } else {
                    "1111111111111111"
                };
                attestations.push(json!({"source":"left","seat":seat,"graph_id":arm_graph,"file_sha256":digest,"evidence_class":"independent_measured"}));
                if arm == "candidate" {
                    candidate_takes.push(json!({"source":"left","seat":seat,"path":filename,"graph_id":graph_id,"stimulus_hash":"stim","synthetic":synthetic,"ir_analysis":{"file_sha256":digest,"settings":settings,"valid_band_hz":[100,500]}}));
                } else {
                    baseline_takes.push(json!({"source":"left","seat":seat,"repeat_id":repeat,"path":filename,"file_sha256":digest,"settings":settings,"valid_band_hz":[100,500],"synthetic":synthetic}));
                }
            }
        }
        let baseline = base.join("baseline.json");
        write_json(
            &baseline,
            &json!({"version":"roomeq.baseline-import/v1","setup":{"baseline_graph":"1111111111111111","stimulus_hash":"stim","calibration_id":"cal","rig_id":"rig","level_reference_id":"level","operator_id":"operator","sample_rate_hz":48000,"source_ids":["left"],"seat_ids":["held","protected"],"calibration":{"path":"cal.json","sha256":roomeq_cli::verification::sha256_file_hex(&cal).unwrap()}},"captures":baseline_takes}),
        );
        let session = base.join("session.json");
        let run = |args: &[&std::ffi::OsStr]| {
            Command::new(env!("CARGO_BIN_EXE_roomeq"))
                .arg("--verification-session")
                .arg(&session)
                .args(args)
                .output()
                .unwrap()
        };
        let out = run(&["--verification-baseline".as_ref(), baseline.as_os_str()]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let protocol = base.join("field-protocol.json");
        write_json(
            &protocol,
            &json!({"version":"roomeq.field-session-protocol/v1","stimulus_hash":"stim","sample_rate_hz":48000,"baseline_repeat_id":"b","protocol":{
            "version":"field-decision-v1","rig_id":"rig","source_id":"left","calibration_id":"cal","level_reference_id":"level",
            "baseline_graph_id":"1111111111111111","candidate_graph_id":graph_id,"candidate_frozen_before_held_out":true,
            "frequencies_hz":[100,200,300,400,500],"target_db":[20,20,20,20,20],"band_hz":[100,500],"training_seat_ids":["protected"],
            "seats":[{"seat_id":"held","held_out":true,"protected":true,"max_regression_db":1},{"seat_id":"protected","held_out":false,"protected":true,"max_regression_db":1}],
            "minimum_improvement_db":0.1,"repeat_multiplier":1.0,"calibration_uncertainty_db":0.0,"max_output_dbfs":-3.0,"max_out_of_band_change_db":null}}),
        );
        let out = run(&[
            "--coverage-plan".as_ref(),
            plan.as_os_str(),
            "--verification-session-graph".as_ref(),
            graph_path.as_os_str(),
            "--verification-field-protocol".as_ref(),
            protocol.as_os_str(),
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let manifest = base.join("candidate.json");
        write_json(
            &manifest,
            &json!({"graph_id":graph_id,"stimulus_hash":"stim","trial_level":"small_signal","captures":candidate_takes}),
        );
        let out = run(&[
            "--verify-captures".as_ref(),
            manifest.as_os_str(),
            "--verification-baseline-repeat".as_ref(),
            "a".as_ref(),
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let changed_protocol = base.join("changed-protocol.json");
        let mut changed = read_json(&protocol);
        changed["protocol"]["minimum_improvement_db"] = json!(0.2);
        write_json(&changed_protocol, &changed);
        let out = run(&[
            "--verification-field-protocol".as_ref(),
            changed_protocol.as_os_str(),
        ]);
        assert_eq!(out.status.code(), Some(2));
        let observation = base.join("observation.json");
        let outputs = json!({"left":0});
        write_json(
            &observation,
            &json!({"version":"roomeq.operator-playback-check/v1","operator_id":"operator","graph_id":graph_id,"endpoint":"test-endpoint","sample_rate_hz":48000,"output_assignments":outputs,"playback_and_routing_observed":true,"observed_output_dbfs":-20.0}),
        );
        let deployment = base.join("deployment.json");
        write_json(
            &deployment,
            &json!({"graph_id":graph_id,"endpoint":"test-endpoint","sample_rate_hz":48000,"output_assignments":outputs,"evidence":{"kind":"operator_observed","operator_id":"operator","path":"observation.json","file_sha256":roomeq_cli::verification::sha256_file_hex(&observation).unwrap()}}),
        );
        let out = run(&["--verification-deployment".as_ref(), deployment.as_os_str()]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let missing_report = base.join("missing-evidence-report.json");
        let out = run(&[
            "--verification-field-report".as_ref(),
            missing_report.as_os_str(),
        ]);
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(
            read_json(&missing_report)["payload"]["measured_decision"]["decision"],
            "insufficient_evidence"
        );
        let evidence = base.join("evidence.json");
        write_json(
            &evidence,
            &json!({"version":"roomeq.field-capture-handoff/v1","operator_id":"operator","rig_id":"rig","stimulus_hash":"stim","calibration_id":"cal","level_reference_id":"level","sample_rate_hz":48000,"takes":attestations}),
        );
        let report = base.join("field-report.json");
        let request_field_report = || {
            run(&[
                "--verification-field-evidence".as_ref(),
                evidence.as_os_str(),
                "--verification-field-report".as_ref(),
                report.as_os_str(),
            ])
        };
        let out = request_field_report();
        assert_eq!(
            out.status.code(),
            Some(if !synthetic && expected_diagnostic == "accept" {
                0
            } else {
                1
            }),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let result = read_json(&report);
        let intake = base.join("pilot-intake.json");
        write_json(
            &intake,
            &json!({
                "version": "roomeq.pilot-intake/v1", "attempts": [{
                    "origin": "generated", "rig_id": "rig", "task_id": "field-contract",
                    "target": "native", "endpoint": "test-endpoint",
                    "scope": {"kind": "source", "sources": [{"source_id": "left", "reserved_seats": ["held"]}]},
                    "history": [{"sequence": 1, "target_eligibility": "eligible", "state": "completed",
                                 "reports": [{"source_id": "left", "path": "field-report.json"}]}]
                }]
            }),
        );
        let pilot = Command::new(report_python())
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../scripts/roomeq_pilot_inventory.py"
            ))
            .arg(&intake)
            .output()
            .unwrap();
        assert!(
            pilot.status.success(),
            "{}",
            String::from_utf8_lossy(&pilot.stderr)
        );
        let inventory: Value = serde_json::from_slice(&pilot.stdout).unwrap();
        let source = &inventory["attempts"][0]["source_results"][0];
        let expected = match (synthetic, expected_diagnostic) {
            (true, _) => "generated_evidence",
            (_, "accept") => "verified_improvement",
            _ => "baseline_retained",
        };
        assert_eq!(source["outcome"], expected, "{}", source["reason"]);
        assert_eq!(inventory["field"]["attempted_rigs"], 0);
        let binding: roomeq_model::payload_binding::PayloadBinding =
            serde_json::from_value(result["payload_binding"].clone()).unwrap();
        assert!(binding.matches(&result["payload"], &graph_id));
        assert!(!binding.matches(&result["payload"], "wrong-graph"));
        let dashboard = field_dashboard(&report, None);
        let contents = dashboard["sections"].to_string();
        let headline = match (synthetic, expected_diagnostic) {
            (true, _) => "Insufficient field evidence",
            (_, "accept") => "Measured improvement",
            _ => "Retain the baseline preset",
        };
        for sections in [&contents, &native_field_sections(&report, &graph_path)] {
            assert!(
                sections.contains(headline),
                "field dashboard did not show {headline}"
            );
            assert!(sections.contains("Paired seat measurements"));
            if !synthetic {
                assert!(sections.contains("test-endpoint"));
                assert!(sections.contains("-20.00 dBFS"));
            }
        }
        if !synthetic && expected_diagnostic == "retain_baseline" {
            assert!(contents.contains("Worst protected seat protected"));
            assert!(contents.contains("left · protected · calibrated sweeps"));
            assert!(
                dashboard["sections"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|section| {
                        section["field_measurement"]
                            == json!({"source_id":"left","seat_id":"protected"})
                    })
            );
            let mut other_graph = read_json(&graph_path);
            other_graph["channels"]["left"]["plugins"] =
                json!([{"plugin_type":"gain","parameters":{"gain_db":-6.0}}]);
            let other = base.join("same-speaker-different-preset.json");
            write_json(&other, &other_graph);
            let detached = field_dashboard(&report, Some(&other))["sections"].to_string();
            assert!(detached.contains("different preset"));
            assert!(!detached.contains("Paired seat measurements"));
            assert!(native_field_sections(&report, &other).contains("different preset"));
            let mut incomplete = result.clone();
            incomplete["payload"]["dependencies"]
                .as_array_mut()
                .unwrap()
                .retain(|item| item["path"] != "protected-candidate.wav");
            incomplete["payload_binding"] =
                json!(roomeq_model::payload_binding::PayloadBinding::new(
                    &incomplete["payload"],
                    &graph_id
                ));
            let incomplete_report = base.join("incomplete-report.json");
            write_json(&incomplete_report, &incomplete);
            assert!(
                native_field_sections(&incomplete_report, &graph_path)
                    .contains("missing a candidate take for seat protected")
            );
            let protected_take = base.join("protected-candidate.wav");
            let original = std::fs::read(&protected_take).unwrap();
            std::fs::write(&protected_take, b"replacement").unwrap();
            for sections in [
                field_dashboard(&report, Some(&graph_path))["sections"].to_string(),
                native_field_sections(&report, &graph_path),
            ] {
                assert!(
                    sections
                        .contains("repeat the candidate sweep for source left at seat protected")
                );
                assert!(!sections.contains("Paired seat measurements"));
            }
            std::fs::write(protected_take, original).unwrap();
        }
        assert_eq!(
            result["payload"]["unverified_numerical_diagnostic"]["decision"],
            expected_diagnostic
        );
        assert_eq!(
            result["payload"]["measured_decision"]["decision"],
            if synthetic {
                "insufficient_evidence"
            } else {
                expected_diagnostic
            }
        );
        let held = &result["payload"]["unverified_numerical_diagnostic"]["seats"][0];
        assert!((held["baseline_residual_db"].as_f64().unwrap() - 6.0206).abs() < 0.001);
        if expected_diagnostic == "retain_baseline" {
            assert_eq!(
                result["payload"]["unverified_numerical_diagnostic"]["worst_protected_seat"],
                "protected"
            );
        }
        let mut state_before_index = read_json(&session);
        state_before_index["revisions"][0]["field_reports"]
            .as_array_mut()
            .unwrap()
            .pop();
        for take in state_before_index["revisions"][0]["takes"]
            .as_array_mut()
            .unwrap()
        {
            take["dependencies"].as_array_mut().unwrap().reverse();
        }
        write_json(&session, &state_before_index);
        let retry = request_field_report();
        assert_eq!(
            retry.status.code(),
            out.status.code(),
            "{}",
            String::from_utf8_lossy(&retry.stderr)
        );
        assert_eq!(request_field_report().status.code(), out.status.code());
        assert_eq!(read_json(&report), result);
        assert_eq!(
            read_json(&session)["revisions"][0]["field_reports"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        std::fs::write(&evidence, b"changed").unwrap();
        if !synthetic && expected_diagnostic == "retain_baseline" {
            for sections in [
                field_dashboard(&report, Some(&graph_path))["sections"].to_string(),
                native_field_sections(&report, &graph_path),
            ] {
                assert!(sections.contains("evidence.json changed or is missing"));
                assert!(!sections.contains("Paired seat measurements"));
            }
            let mut tampered = result.clone();
            tampered["payload"]["measured_decision"]["decision"] = json!("accept");
            let edited = base.join("edited-report.json");
            write_json(&edited, &tampered);
            let sections = native_field_sections(&edited, &graph_path);
            assert!(sections.contains("saved comparison changed"));
            assert!(!sections.contains("Measured improvement"));
        }
        let out = run(&[]);
        assert!(String::from_utf8_lossy(&out.stderr).contains("Historical field report"));
    }
}

#[test]
fn commissioning_concurrent_baseline_imports_keep_both_takes_and_retries_are_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let session = dir.path().join("session.json");
    let setup = json!({"baseline_graph":"1111111111111111","stimulus_hash":"stim","calibration_id":"cal","sample_rate_hz":48000,"source_ids":["left"],"seat_ids":["seat"]});
    let init = dir.path().join("init.json");
    write_json(
        &init,
        &json!({"version":"roomeq.baseline-import/v1","setup":setup,"captures":[]}),
    );
    let run = |path: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .arg("--verification-session")
            .arg(&session)
            .arg("--verification-baseline")
            .arg(path)
            .output()
            .unwrap()
    };
    assert!(run(&init).status.success());
    let mut imports = Vec::new();
    for (id, amplitude) in [("a", 0.2), ("b", 0.3)] {
        let wav = dir.path().join(format!("{id}.wav"));
        write_impulse(&wav, amplitude, 0);
        let import = dir.path().join(format!("{id}.json"));
        write_json(
            &import,
            &json!({"version":"roomeq.baseline-import/v1","setup":setup,"captures":[{
            "source":"left","seat":"seat","repeat_id":id,"path":format!("{id}.wav"),
            "file_sha256":roomeq_cli::verification::sha256_file_hex(&wav).unwrap(),"settings":{"method":"full_ir_dtft_v1","calibration_id":"cal","timing_reference_id":"clock","magnitude_offset_db":0.0},"valid_band_hz":[100,500],"synthetic":true}]}),
        );
        imports.push(import);
    }
    let mut children = Vec::new();
    for path in &imports {
        children.push(
            Command::new(env!("CARGO_BIN_EXE_roomeq"))
                .arg("--verification-session")
                .arg(&session)
                .arg("--verification-baseline")
                .arg(path)
                .spawn()
                .unwrap(),
        );
    }
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    assert!(run(&imports[0]).status.success());
    let state = read_json(&session);
    let takes = state["baseline"]["takes"].as_array().unwrap();
    assert_eq!(takes.len(), 2);
    assert!(takes.iter().any(|take| take["repeat_id"] == "a"));
    assert!(takes.iter().any(|take| take["repeat_id"] == "b"));
}

#[test]
fn csv_ir_conversion_requires_units_and_preserves_raw_input_on_refusal() {
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("take.csv");
    let mut data = String::from("time_ms,amplitude\n");
    for i in 0..64 {
        data.push_str(&format!(
            "{:.12},{}\n",
            i as f64 * 1000.0 / 48000.0,
            if i == 0 { 0.5 } else { 0.0 }
        ));
    }
    std::fs::write(&csv, &data).unwrap();
    let spec = dir.path().join("spec.json");
    let mut request = json!({"version":"roomeq.csv-ir-conversion/v1","source_csv":"take.csv","output_wav":"take.wav","handoff_json":"take-handoff.json","sample_rate_hz":48000,"sample_units":"unknown","calibration_id":"cal","level_reference_id":"level","magnitude_offset_db":20.0,"valid_band_hz":[100,500]});
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .arg("--verification-convert-ir")
            .arg(&spec)
            .output()
            .unwrap()
    };
    write_json(&spec, &request);
    assert_eq!(run().status.code(), Some(2));
    assert!(!dir.path().join("take.wav").exists());
    assert_eq!(std::fs::read_to_string(&csv).unwrap(), data);
    request["sample_units"] = json!("linear_transfer");
    request["sample_rate_hz"] = json!(44100);
    write_json(&spec, &request);
    assert_eq!(run().status.code(), Some(2));
    assert!(!dir.path().join("take.wav").exists());
    request["sample_rate_hz"] = json!(48000);
    write_json(&spec, &request);
    let out = run();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(run().status.success());
    let handoff = read_json(&dir.path().join("take-handoff.json"));
    assert_eq!(handoff["settings"]["timing_reference_id"], "unknown");
    assert_eq!(handoff["settings"]["magnitude_offset_db"], 20.0);
    assert_eq!(
        handoff["file_sha256"],
        roomeq_cli::verification::sha256_file_hex(&dir.path().join("take.wav")).unwrap()
    );
}
