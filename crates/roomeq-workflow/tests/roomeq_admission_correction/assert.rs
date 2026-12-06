
use super::helpers::finalize_bound;
use super::helpers::test_temp_root;
use roomeq_model::{RoomConfig, SpeakerConfig};
use roomeq_workflow::{RoomPipeline, RoomPipelineRequest, final_ledger};

const PYTHON_REPORT_PREAMBLE: &str = r#"
import json, os, subprocess
from scripts.src.payload_binding import (
    ALGORITHM,
    frozen_slim_provenance,
    payload_digest,
    slim_graph_digest,
    verify_payload_binding,
)

def _produce(request):
    producer = os.environ["AUTOEQ_REPORT_PRODUCER"]
    completed = subprocess.run(
        [producer],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"report-producer failed: {completed.stderr}")
    return json.loads(completed.stdout)

def _verify_acceptance_evidence(data, verified, reason, identity):
    if not verified:
        return False, reason
    evidence = (data.get("correction_decisions") or {}).get("acceptance_evidence")
    if evidence is None:
        return False, "no production acceptance views were recorded"
    if evidence.get("version") != "acceptance-evidence-v1":
        return False, "unsupported acceptance-evidence version"
    payload = evidence.get("payload")
    binding = evidence.get("binding") or {}
    if (
        binding.get("algorithm") != ALGORITHM
        or binding.get("graph_identity") != identity
        or payload_digest(payload, identity) != binding.get("sha256")
    ):
        return False, "acceptance-view payload or graph binding changed"
    return True, "Acceptance-view payload binding verified."

def correction_explanation_html(data, label=""):
    verified, reason, _ = verify_payload_binding(data)
    return _produce({
        "operation": "evidence_section",
        "builder": "correction_explanation",
        "data": data,
        "label": label,
        "binding_verified": verified,
        "binding_reason": reason,
    })

def acceptance_views_html(data, label=""):
    verified, reason, identity = verify_payload_binding(data)
    acc_verified, acc_reason = _verify_acceptance_evidence(data, verified, reason, identity)
    return _produce({
        "operation": "evidence_section",
        "builder": "acceptance_views",
        "data": data,
        "label": label,
        "binding_verified": verified,
        "binding_reason": reason,
        "binding_graph_identity": identity or "",
        "acceptance_evidence_verified": acc_verified,
        "acceptance_evidence_reason": acc_reason,
    })

def _prepared_and_options(data):
    verified, reason, identity = verify_payload_binding(data)
    acc_verified, acc_reason = _verify_acceptance_evidence(data, verified, reason, identity)
    prov = frozen_slim_provenance(data)
    slim_sha = prov["slim_graph_sha256"] if isinstance(prov, dict) else None
    payload_sha = ((data.get("correction_decisions") or {}).get("payload_binding") or {}).get("sha256")
    prepared = {
        "schema_version": 1,
        "graph": data,
        "provenance": prov,
        "target_snapshot": {"schema_version": 1, "state": "not_configured", "target": None},
    }
    options = {
        "smoothed_octaves": 1.0,
        "payload_binding": {
            "verified": verified,
            "reason": reason,
            "graph_identity": identity,
            "slim_graph_sha256": slim_sha,
            "canonical_payload_sha256": payload_sha,
            "acceptance_evidence_verified": acc_verified,
            "acceptance_evidence_reason": acc_reason,
        },
        "header_provenance": {"generated_at": "2026-10-12T00:00:00Z"},
    }
    return prepared, options

def report_html_sections(data):
    prepared, options = _prepared_and_options(data)
    result = _produce({"operation": "report_dataset", "data": prepared, "options": options})
    return [s.get("html", "") for s in result["payload"]["sections"] if s.get("kind") == "html"]

def comparison_html_sections(named_datasets):
    modes = []
    for name, data in named_datasets:
        prepared, options = _prepared_and_options(data)
        modes.append({"name": name, "prepared": prepared, "options": options})
    result = _produce({"operation": "comparison_dataset", "modes": modes})
    return [s.get("html", "") for s in result["payload"]["sections"] if s.get("kind") == "html"]
"#;

pub(super) fn assert_python_report(output: &roomeq_model::DspChainOutput, script: &str) {
    use std::io::Seek;
    use std::process::{Command, Stdio};
    let full_script = format!("{PYTHON_REPORT_PREAMBLE}\n{script}");
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let python = std::env::var_os("ROOMEQ_REPORT_PYTHON").unwrap_or_else(|| {
        for candidate in [
            "venv/bin/python",
            ".venv/bin/python",
            "venv/Scripts/python.exe",
            ".venv/Scripts/python.exe",
        ] {
            let path = root.join(candidate);
            if path.is_file() {
                return path.into_os_string();
            }
        }
        "python3".into()
    });
    let mut command = Command::new(&python);
    if std::env::var_os("AUTOEQ_REPORT_PRODUCER").is_none_or(|path| path.is_empty()) {
        // Standalone and affected-package runs also need a stable producer for both reports.
        command
            .arg(root.join("scripts/run_with_report_producer.py"))
            .args(["--profile", "dev", "--"])
            .arg(&python);
    }
    // The producer may emit build diagnostics before Python reads its payload.
    // File-backed stdin lets wait_with_output drain those diagnostics immediately.
    let mut input = tempfile::tempfile_in(test_temp_root()).unwrap();
    serde_json::to_writer(&mut input, output).unwrap();
    input.rewind().unwrap();
    let child = command
        .arg("-c")
        .arg(&full_script)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        // Payload JSON is UTF-8; Windows Python otherwise decodes stdin
        // and files with the locale codepage, corrupting non-ASCII text.
        .env("PYTHONUTF8", "1")
        .env("ROOMEQ_TEST_TMP_ROOT", test_temp_root())
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .stdin(Stdio::from(input))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Python 3 with report dependencies is required (ROOMEQ_REPORT_PYTHON)");
    let checked = child.wait_with_output().unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
}

pub(super) fn assert_joint_drive_weight_discriminates(config: &RoomConfig) {
    let mut tradeoff = config.clone();
    // This helper observes weight→ranking coupling in gain-candidate
    // scores, not benefit gating: open the benefit floor so zero-benefit
    // gain candidates stay observable as passing trials.
    tradeoff
        .optimizer
        .finalization
        .min_improvement_lower_bound_db = -1e9;
    let SpeakerConfig::MultiSub(group) = tradeoff.speakers.get_mut("subs").unwrap() else {
        panic!("tradeoff requires the joint-sub fixture");
    };
    // Put the peak on the fixed reference: filling from the flatter second
    // source reduces spectral error but costs more declared electrical drive.
    group.subwoofers.swap(0, 1);
    // Both positive weights retain exactly the same candidate family. These
    // deliberately separated engineering weights are not perceptual thresholds.
    let weights = [0.000001, 1000.0];
    let runs = weights.map(|weight| {
        let mut config = tradeoff.clone();
        config.optimizer.finalization.physical_drive_weight = weight;
        let result = RoomPipeline::new(RoomPipelineRequest {
            config: &config,
            sample_rate: 48_000.0,
            output_dir: None,
            probe_arrival_overrides: None,
        })
        .run(None)
        .unwrap();
        finalize_bound(&result);
        let output: roomeq_model::DspChainOutput =
            serde_json::from_slice(&serde_json::to_vec(&result.to_dsp_chain_output()).unwrap())
                .unwrap();
        let chain = &output.channels["subs"];
        let declarations = &config
            .optimizer
            .finalization
            .physical_drive
            .as_ref()
            .unwrap()
            .outputs;
        let mut utilization = 0.0_f64;
        for driver in chain.drivers.as_ref().unwrap() {
            // Independent steady-sine oracle from delivered plugin parameters,
            // with no production DSP response or physical-assessment helper.
            let mut gain_db = 0.0;
            for plugin in output
                .global_plugins
                .iter()
                .chain(&chain.plugins)
                .chain(&driver.plugins)
            {
                match plugin.plugin_type.as_str() {
                    "gain" => gain_db += plugin.parameters["gain_db"].as_f64().unwrap(),
                    "delay" => {}
                    other => panic!("unsupported oracle plugin {other}"),
                }
            }
            let peak =
                config.optimizer.finalization.default_input_peak * 10.0_f64.powf(gain_db / 20.0);
            let id = serde_json::json!(["driver", "subs", driver.index, driver.name]).to_string();
            for declaration in &declarations[&id] {
                assert!(peak <= declaration.linear_valid_output_peak);
                for (reference, limit) in declaration
                    .demand_at_reference
                    .iter()
                    .zip(&declaration.limits)
                {
                    let demand = reference * peak / declaration.reference_output_peak;
                    assert!(demand <= *limit);
                    utilization = utilization.max(demand / limit);
                }
            }
        }
        let check = &result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_candidate_objective")
            .unwrap()
            .checks[0];
        let score: serde_json::Value =
            serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
        let error = score["mean_seat_target_error_db"].as_f64().unwrap();
        assert!(
            (score["worst_declared_drive_utilization"].as_f64().unwrap() - utilization).abs()
                < 1e-12
        );
        assert!((check.observed.unwrap() - (error + weight * utilization.powi(2))).abs() < 1e-10);
        let trials: std::collections::BTreeMap<_, _> = result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.checks)
            .filter(|trial| {
                trial.id.starts_with("joint_drive_gain_")
                    || trial.id.starts_with("correction_strength_")
            })
            .map(|trial| {
                (
                    trial.id.clone(),
                    (trial.passed, trial.observed, trial.diagnostic.clone()),
                )
            })
            .collect();
        assert!(
            trials
                .iter()
                .any(|(id, (passed, _, _))| id.starts_with("joint_drive_gain_") && *passed)
        );
        trials
    });
    let [low_trials, high_trials] = runs;
    assert_eq!(
        low_trials.keys().collect::<Vec<_>>(),
        high_trials.keys().collect::<Vec<_>>(),
        "weights must not change candidate identities"
    );
    for (id, (passed, _, diagnostic)) in &low_trials {
        let other = &high_trials[id];
        assert_eq!((*passed, diagnostic), (other.0, &other.2), "{id}");
    }
    let flips = low_trials
        .iter()
        .any(|(gain_id, (gain_passed, gain_low, _))| {
            if !gain_id.starts_with("joint_drive_gain_") || !gain_passed {
                return false;
            }
            let (Some(gain_low), Some(gain_high)) = (*gain_low, high_trials[gain_id].1) else {
                return false;
            };
            low_trials
                .iter()
                .any(|(other_id, (other_passed, other_low, _))| {
                    if gain_id == other_id || !other_passed {
                        return false;
                    }
                    let (Some(other_low), Some(other_high)) = (*other_low, high_trials[other_id].1)
                    else {
                        return false;
                    };
                    (gain_low - other_low) * (gain_high - other_high) < -1e-12
                })
        });
    assert!(
        flips,
        "positive physical-drive weights must reverse at least one valid gain-candidate ranking"
    );
}

pub(super) fn assert_joint_rejection_ledger(output: &roomeq_model::DspChainOutput, reason: &str) {
    use roomeq_model::decision_ledger::{DecisionStage, DecisionStatus};
    let ledger = output.correction_decisions.as_ref().unwrap();
    let records: Vec<_> = ledger
        .decisions
        .iter()
        .filter(|record| record.reason_codes.iter().any(|code| code == reason))
        .collect();
    assert_eq!(
        records.len(),
        2,
        "expected rejection history for both physical subs"
    );
    for record in records {
        assert_eq!(record.status, DecisionStatus::Reverted);
        assert_eq!(record.stage, DecisionStage::Provisional);
        assert!(record.final_graph_identity.is_none());
        assert_eq!(record.seat_refs.len(), 3);
        assert!(record.frequency_band_hz.is_some());
        assert!(
            record
                .reason_codes
                .iter()
                .any(|code| code.contains("seat_target_weighted_rms_regressed"))
        );
    }
    let mut rebound = output.clone();
    final_ledger::finalize_output_ledger(
        &mut rebound,
        &ledger.decisions,
        &final_ledger::ReconciliationEvents::default(),
    )
    .unwrap();
    let repeated = rebound.correction_decisions.as_ref().unwrap();
    assert_eq!(
        repeated
            .decisions
            .iter()
            .filter(|record| record.reason_codes.iter().any(|code| code == reason))
            .count(),
        2,
        "repeated finalization must not duplicate stage history",
    );
    let mut forged = ledger.decisions.clone();
    let record = forged
        .iter_mut()
        .find(|record| record.reason_codes.iter().any(|code| code == reason))
        .unwrap();
    record.status = DecisionStatus::Applied;
    let error = final_ledger::finalize_output_ledger(
        &mut rebound,
        &forged,
        &final_ledger::ReconciliationEvents::default(),
    )
    .unwrap_err();
    assert!(error.contains("conflicting joint-stage history"), "{error}");
    assert_python_report(
        output,
        r#"
import sys, tempfile
from pathlib import Path
from scripts.src.loaders import load_roomeq_json
def section_index(sections, marker):
    for i, html in enumerate(sections):
        if marker in html:
            return i
    raise AssertionError(f'section marker missing from report payload: {marker}')
data = json.load(sys.stdin)
assert verify_payload_binding(data)[0]
section = correction_explanation_html(data)
assert 'proposal reverted' in section
assert 'stage history, not approval of later routing or recorded playback' in section
assert 'seat_target_weighted_rms_regressed' in section
assert 'fixture-clock:seat-index-0' in section
assert 'subs_1' in section and 'subs_2' in section
assert 'stage_correction_band_min' in section
with tempfile.TemporaryDirectory(dir=os.environ['ROOMEQ_TEST_TMP_ROOT']) as directory:
    root = Path(directory)
    path = root / 'joint.json'
    path.write_text(json.dumps(data))
    loaded = load_roomeq_json(path)
    sections = report_html_sections(loaded)
    verdict = section_index(sections, '<section class="playback-status"')
    explanation = section_index(sections, '<section class="correction-explanation"')
    views = section_index(sections, '<section class="acceptance-views"')
    assert verdict < explanation < views
    assert 'proposal reverted' in sections[explanation]
    compared_sections = comparison_html_sections([('joint', loaded), ('same', loaded)])
    compared = "\n".join(compared_sections)
    assert sum('<section class="correction-explanation"' in html for html in compared_sections) == 2
    assert compared.count('stage history, not approval of later routing or recorded playback') >= 2
"#,
    );
}
