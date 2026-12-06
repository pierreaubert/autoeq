
use super::assert::assert_joint_drive_weight_discriminates;
use super::assert::assert_joint_rejection_ledger;
use super::assert::assert_python_report;
use super::declared::declared_joint_sub_fixture;
use super::declared::declared_voltage_config;
use super::helpers::finalize_bound;
use super::helpers::phased_curve;
use super::helpers::stereo_config;
use super::multisub::multisub_group;
use super::multisub::multisub_room_config;
use roomeq_model::{MeasurementSource, ProcessingMode, RoomConfig, SpeakerConfig};
use roomeq_workflow::{RoomPipeline, RoomPipelineRequest};

#[test]
fn limited_measurement_fir_exports_observed_curve_and_realized_wav() {
    let frequencies = ndarray::Array1::logspace(10.0, 100.0_f64.log10(), 10_000.0_f64.log10(), 200);
    let measurement = autoeq_core::Curve {
        spl: frequencies.mapv(|f| 80.0 + 5.0 * (-((f / 1000.0).ln() / 0.5).powi(2)).exp()),
        phase: Some(ndarray::Array1::zeros(frequencies.len())),
        freq: frequencies,
        ..Default::default()
    };
    let mut config = stereo_config();
    for speaker in config.speakers.values_mut() {
        *speaker = SpeakerConfig::Single(serde_json::from_value(serde_json::json!({
            "inline": {"frequencies": measurement.freq.to_vec(), "magnitude_db": measurement.spl.to_vec(), "phase_deg": measurement.phase.as_ref().unwrap().to_vec()},
            "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": "fixture-common-clock"}
        })).unwrap());
    }
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20_000.0;
    config.optimizer.processing_mode = ProcessingMode::PhaseLinear;
    config.optimizer.finalization.min_improvement_lower_bound_db = -100.0;
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 2048,
        phase: "kirkeby".into(),
        ..Default::default()
    });
    let directory = tempfile::tempdir().unwrap();
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: Some(directory.path()),
        probe_arrival_overrides: None,
    })
    .run(None)
    .unwrap();
    assert!(result.metadata.stage_outcomes.iter().any(|stage| {
        stage
            .stage
            .starts_with("final_correction_candidate_assessment_")
            && stage.checks.iter().any(|check| {
                check
                    .diagnostic
                    .as_deref()
                    .is_some_and(|text| text.contains("band_hz=(100.0, 10000.0)"))
            })
    }));
    let output = result.to_dsp_chain_output();
    for channel in output.channels.values() {
        for curve in [
            channel.initial_curve.as_ref().unwrap(),
            channel.final_curve.as_ref().unwrap(),
        ] {
            assert!((curve.freq[0] - 100.0).abs() < 1e-8);
            assert!((curve.freq[curve.freq.len() - 1] - 10_000.0).abs() < 1e-8);
        }
        let convolution = channel
            .plugins
            .iter()
            .find(|plugin| plugin.plugin_type == "convolution")
            .expect("accepted FIR must be present in output");
        let filename = convolution.parameters["ir_file"].as_str().unwrap();
        let mut reader = hound::WavReader::open(directory.path().join(filename)).unwrap();
        assert_eq!(reader.spec().sample_rate, 48_000);
        let taps: Vec<f64> = reader
            .samples::<f32>()
            .map(|sample| f64::from(sample.unwrap()))
            .collect();
        assert_eq!(taps.len(), 2048);
        assert!(taps.iter().all(|tap| tap.is_finite()));
        for frequency in [30.0, 1000.0, 15_000.0] {
            let omega = std::f64::consts::TAU * frequency / 48_000.0;
            let (real, imaginary) =
                taps.iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(re, im), (i, tap)| {
                        (
                            re + tap * (omega * i as f64).cos(),
                            im - tap * (omega * i as f64).sin(),
                        )
                    });
            let db = 20.0 * real.hypot(imaginary).log10();
            if frequency == 1000.0 {
                assert!(db < -0.5, "in-band correction was not realized: {db} dB");
            } else {
                assert!(db.abs() < 0.5, "{frequency} Hz out-of-support gain {db} dB");
            }
        }
    }
}

#[test]
fn roadmap_correction_admission_physical_search_finds_permitted_lower_drive() {
    let mut config = declared_voltage_config(1000.0);
    let run = |config: &RoomConfig| {
        RoomPipeline::new(RoomPipelineRequest {
            config,
            sample_rate: 48_000.0,
            output_dir: None,
            probe_arrival_overrides: None,
        })
        .run(None)
    };
    let original = run(&config).unwrap();
    let original_assessments =
        roomeq_workflow::electrical_headroom::assess_final_graph_physical_drive(
            &original.to_dsp_chain_output(),
            48_000.0,
            std::path::Path::new("."),
            &config.optimizer.finalization,
        )
        .unwrap();
    for assessment in &original_assessments {
        let envelope = &mut config
            .optimizer
            .finalization
            .physical_drive
            .as_mut()
            .unwrap()
            .outputs
            .get_mut(&assessment.output)
            .unwrap()[0];
        // This synthetic limit forces the search to change the delivered DSP.
        envelope.limits = assessment
            .demands
            .iter()
            .map(|value| value * 0.98)
            .collect();
    }
    let constrained = run(&config).expect("a modest physical cut fits the existing search budgets");
    let graph = finalize_bound(&constrained);
    let after = roomeq_workflow::electrical_headroom::assess_final_graph_physical_drive(
        &graph,
        48_000.0,
        std::path::Path::new("."),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        after
            .iter()
            .all(|assessment| assessment.passes_declared_samples)
    );
    assert!(
        after
            .iter()
            .zip(&original_assessments)
            .all(|(after, before)| {
                after
                    .demands
                    .iter()
                    .zip(&before.demands)
                    .all(|(a, b)| *a <= b * 0.98)
            })
    );
    assert!(
        constrained.metadata.stage_outcomes.iter().any(|stage| {
            stage.stage == "final_correction_selection"
                && stage.checks.iter().any(|check| check.passed)
        }),
        "must select an assessed candidate, not merely return an attenuated rejected fallback"
    );
}

#[test]
fn roadmap_correction_admission_physical_voltage_pass_is_scoped_and_bound() {
    let config = declared_voltage_config(1000.0);
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .unwrap();
    let stage = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_graph_declared_physical_drive")
        .unwrap();
    assert_eq!(stage.checks.len(), 2);
    assert!(
        stage
            .checks
            .iter()
            .all(|check| check.passed && check.observed.unwrap() <= 1.0)
    );
    assert!(
        stage
            .advisories
            .iter()
            .any(|text| text.contains("undeclared_physical_constraints_remain_unknown"))
    );
    for check in &stage.checks {
        let evidence: serde_json::Value =
            serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
        assert_eq!(evidence["unit"], "V RMS");
        assert_eq!(
            evidence["declaration"]["calibration_id"],
            "synthetic-voltmeter-reference"
        );
        assert_eq!(
            evidence["digital_output_peaks"].as_array().unwrap().len(),
            2
        );
    }
    finalize_bound(&result);
}

#[test]
fn roadmap_correction_admission_delivered_gains_have_bound_explanations() {
    let mut config = stereo_config();
    // Explicit engineering headroom request, not an audibility threshold.
    config.optimizer.finalization.output_ceiling_dbfs = -1.0;
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("public workflow with final headroom gains");
    let output = finalize_bound(&result);
    let ledger = output.correction_decisions.as_ref().unwrap();
    let mut checked = 0;
    for (name, channel) in &output.channels {
        for plugin in &channel.plugins {
            if plugin.plugin_type != "gain"
                || !matches!(
                    plugin.parameters["label"].as_str(),
                    Some("final_electrical_headroom" | "final_channel_level_alignment")
                )
            {
                continue;
            }
            checked += 1;
            let gain_db = plugin.parameters["gain_db"].as_f64().unwrap();
            assert!(
                ledger.decisions.iter().any(|record| {
                    record.logical_input == *name
                        && record.action
                            == roomeq_model::decision_ledger::DecisionAction::GainAdjust
                        && record.stage == roomeq_model::decision_ledger::DecisionStage::Final
                        && record
                            .reason_codes
                            .iter()
                            .any(|reason| reason == "serialized_final_gain")
                        && record.observed.iter().any(|value| {
                            value.name == "delivered_gain_db"
                                && (value.value - gain_db).abs() < 1e-12
                        })
                }),
                "missing final gain explanation for {name}: {gain_db} dB"
            );
        }
    }
    assert!(checked > 0, "fixture must actually install a final gain");
    assert_python_report(
        &output,
        r#"
import json, sys
from scripts.src.correction_explanation import correction_explanation_html
data = json.load(sys.stdin)
html = correction_explanation_html(data)
assert 'Gain present in the delivered DSP' in html, html
assert 'Attenuation for the configured digital headroom ceiling' in html
assert 'not net parallel-path gain or measured acoustic benefit' in html
assert 'delivered_gain_db:' in html
assert 'Delivered payload and referenced resource bytes verified' in html
"#,
    );
}

#[test]
fn roadmap_correction_admission_report_binds_production_payload() {
    let config = stereo_config();
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("public workflow");
    let output = finalize_bound(&result);
    for (name, channel) in &output.channels {
        let evidence = output
            .correction_decisions
            .as_ref()
            .unwrap()
            .acceptance_evidence
            .as_ref()
            .unwrap();
        assert!(
            !evidence.payload["channels"][name]["bundle"]["magnitude"].is_null(),
            "magnitude unavailable: {name}; pre grid {:?}, post grid {:?}; normalization {:?} / {:?}",
            channel.initial_curve.as_ref().map(|curve| (
                curve.freq.len(),
                curve.freq.first(),
                curve.freq.last()
            )),
            channel.final_curve.as_ref().map(|curve| (
                curve.freq.len(),
                curve.freq.first(),
                curve.freq.last()
            )),
            channel.initial_curve.as_ref().map(|curve| curve.norm_range),
            channel.final_curve.as_ref().map(|curve| curve.norm_range)
        );
    }
    assert!(
        !output
            .correction_decisions
            .as_ref()
            .unwrap()
            .decisions
            .is_empty()
    );
    // Python independently recomputes the digest from the actual serialized
    // public output; it does not receive an oracle pass flag from Rust.
    let script = r#"
import copy, json, os, re, sys, tempfile
from pathlib import Path
from scripts.src.payload_binding import verify_payload_binding
from scripts.src.correction_explanation import correction_explanation_html
from scripts.src.loaders import load_roomeq_json
from scripts.src.report import create_html_report, create_comparison_html_report
def payload_html_sections(rendered):
    match = re.search(r'<script id="report-payload" type="application/json">(.*?)</script>', rendered, re.S)
    assert match, 'report payload script tag missing'
    return [s.get('html', '') for s in json.loads(match.group(1))['sections'] if s.get('kind') == 'html']
def section_index(sections, marker):
    for i, html in enumerate(sections):
        if marker in html:
            return i
    raise AssertionError(f'section marker missing from report payload: {marker}')
data = json.load(sys.stdin)
valid, reason, _ = verify_payload_binding(data)
assert valid, reason
html = correction_explanation_html(data)
assert 'Delivered payload and referenced resource bytes verified' in html
from scripts.src.acceptance_views import acceptance_views_html
views = acceptance_views_html(data)
assert 'General magnitude' in views, views
assert 'Fine magnitude' in views
assert 'no complete routed true-peak trial' in views
assert 'No complete acoustic/headroom acceptance' in views
tampered_views = copy.deepcopy(data)
tampered_views['correction_decisions']['acceptance_evidence']['payload']['scope'] = 'forged'
assert 'acceptance-view payload or graph binding changed' in acceptance_views_html(tampered_views)
changed = copy.deepcopy(data)
changed.setdefault('global_plugins', []).append({'plugin_type': 'gain', 'parameters': {'gain_db': 12.0}})
assert not verify_payload_binding(changed)[0]
assert 'Delivered payload changed' in correction_explanation_html(changed)
assert '0 applied delivery claims' in correction_explanation_html(changed)
assert 'Delivered payload changed' in acceptance_views_html(changed)
with tempfile.TemporaryDirectory(dir=os.environ['ROOMEQ_TEST_TMP_ROOT']) as directory:
    root = Path(directory)
    result_path = root / 'production.json'
    result_path.write_text(json.dumps(data), encoding='utf-8')
    loaded = load_roomeq_json(result_path)
    assert verify_payload_binding(loaded)[0]
    report_path = root / 'report.html'
    create_html_report(loaded, report_path, result_path)
    rendered = report_path.read_text()
    sections = payload_html_sections(rendered)
    assert section_index(sections, '<section class="playback-status"') < section_index(sections, '<section class="correction-explanation"')
    assert 'Delivered payload and referenced resource bytes verified' in rendered
    assert section_index(sections, '<section class="correction-explanation"') < section_index(sections, '<section class="acceptance-views"')
    assert 'General magnitude' in rendered
    create_comparison_html_report([('original', loaded), ('mutated', changed)], root / 'comparison.html')
    compared = (root / 'comparison.html').read_text()
    assert 'Delivered payload changed' in compared
    assert 'Not approved for playback' in compared
assert sum('<section class="acceptance-views"' in html for html in payload_html_sections(compared)) == 2
"#;
    assert_python_report(&output, script);
}

#[test]
fn roadmap_correction_joint_drive_search_reaches_final_graph_trials() {
    for source_specific_peak in [false, true] {
        let mut config = multisub_room_config();
        config.optimizer.min_freq = 30.0;
        config.optimizer.max_freq = 120.0;
        config.optimizer.min_db = -4.0;
        config.optimizer.finalization.default_input_peak = 0.1;
        config.optimizer.finalization.physical_drive_weight = 1000.0;
        let outputs: serde_json::Map<String, serde_json::Value> = (0..2)
        .map(|index| {
            let name = format!("subs_{}", index + 1);
            let id = serde_json::json!(["driver", "subs", index, name]).to_string();
            (
                id,
                serde_json::json!([{
                    "quantity":"voltage_rms", "calibration_id":"synthetic-drive",
                    "reference_conditions_id":"load", "limit_conditions_id":"load",
                    "sine_duration_seconds":1.0, "reference_output_peak":0.1,
                    "linear_valid_output_peak":1.0, "frequencies_hz":[40.0,80.0],
                    "demand_at_reference": if index == 0 { vec![0.01,0.01] } else { vec![1.0,1.0] }, "limits":[10.0,10.0]
                }]),
            )
        })
        .collect();
        config.optimizer.finalization.physical_drive =
            Some(serde_json::from_value(serde_json::json!({"outputs": outputs})).unwrap());
        let mut group = declared_joint_sub_fixture();
        for (sub, source) in group.subwoofers.iter_mut().enumerate() {
            let mut value = serde_json::to_value(&*source).unwrap();
            for measurement in value["measurements"].as_array_mut().unwrap() {
                let frequencies = measurement["frequencies"].as_array().unwrap().clone();
                for (frequency, magnitude) in frequencies
                    .iter()
                    .zip(measurement["magnitude_db"].as_array_mut().unwrap())
                {
                    let offset = (frequency.as_f64().unwrap() / 70.0).log2();
                    let peak = if !source_specific_peak || sub == 1 {
                        10.0 * (-offset * offset).exp()
                    } else {
                        0.0
                    };
                    *magnitude = serde_json::json!(magnitude.as_f64().unwrap() + peak);
                }
            }
            *source = serde_json::from_value(value).unwrap();
        }
        config
            .speakers
            .insert("subs".into(), SpeakerConfig::MultiSub(group));
        let result = RoomPipeline::new(RoomPipelineRequest {
            config: &config,
            sample_rate: 48_000.0,
            output_dir: None,
            probe_arrival_overrides: None,
        })
        .run(None)
        .expect("calibrated joint candidate workflow");
        if source_specific_peak {
            assert_joint_drive_weight_discriminates(&config);
        }
        let trials: Vec<_> = result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.checks)
            .filter(|check| check.id.starts_with("joint_drive_gain_"))
            .collect();
        let refined = result.channels["subs"]
            .drivers
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|driver| &driver.plugins)
            .any(|plugin| plugin.parameters["label"] == "joint_physical_drive_refinement");
        let gain_delay_trials: Vec<_> = trials
            .iter()
            .copied()
            .filter(|trial| trial.id.starts_with("joint_drive_gain_delay_"))
            .collect();
        let gain_only_trials: Vec<_> = trials
            .iter()
            .copied()
            .filter(|trial| !trial.id.starts_with("joint_drive_gain_delay_"))
            .collect();
        if source_specific_peak {
            assert!(refined, "source-specific drive must select a gain trim");
            assert!(trials.iter().any(|trial| trial.passed), "{trials:?}");
            let drivers = result.channels["subs"].drivers.as_ref().unwrap();
            assert!(
                drivers[0]
                    .plugins
                    .iter()
                    .all(|plugin| plugin.parameters["label"] != "joint_physical_drive_refinement")
            );
            let gain: f64 = drivers[1]
                .plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "gain")
                .map(|plugin| plugin.parameters["gain_db"].as_f64().unwrap())
                .sum();
            assert!((config.optimizer.min_db..=config.optimizer.max_db).contains(&gain));
            let output = result.to_dsp_chain_output();
            assert!(
                !output.channels["subs"]
                    .joint_sub
                    .as_ref()
                    .unwrap()
                    .channel_processing_matches
            );
            let check = result
                .metadata
                .stage_outcomes
                .iter()
                .find(|stage| stage.stage == "final_candidate_objective")
                .unwrap()
                .checks
                .first()
                .unwrap();
            let score: serde_json::Value =
                serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
            let expected = score["mean_seat_target_error_db"].as_f64().unwrap()
                + config.optimizer.finalization.physical_drive_weight
                    * score["worst_declared_drive_utilization"]
                        .as_f64()
                        .unwrap()
                        .powi(2);
            assert!((check.observed.unwrap() - expected).abs() < 1e-10);
        } else {
            assert!(
                gain_only_trials.iter().all(|trial| !trial.passed),
                "gain-only proposals must still fail the primary-target gate: {trials:?}"
            );
            assert!(
                refined,
                "this fixture must select a gain-and-delay candidate unavailable to gain-only search"
            );
            let drivers = result.channels["subs"].drivers.as_ref().unwrap();
            assert!(
                drivers
                    .iter()
                    .any(|driver| driver.plugins.iter().any(|plugin| {
                        plugin.parameters["label"] == "joint_physical_drive_delay_refinement"
                    }))
            );
            let selected_score = result
                .metadata
                .stage_outcomes
                .iter()
                .find(|stage| stage.stage == "final_candidate_objective")
                .unwrap()
                .checks[0]
                .observed
                .unwrap();
            assert!(
                gain_delay_trials.iter().any(|trial| {
                    trial.passed
                        && trial
                            .observed
                            .is_some_and(|score| (score - selected_score).abs() < 1e-9)
                }),
                "selected gain must belong to a passing combined trial"
            );
        }
        assert!(
            !trials.is_empty(),
            "calibrated ranking must explore array controls, not only common trims"
        );
        assert!(
            trials
                .iter()
                .all(|trial| trial.observed.is_some() || trial.diagnostic.is_some())
        );
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .any(|stage| stage.stage == "final_graph_declared_physical_drive")
        );
        // Independent amplitude oracle for this gain/delay-only fixture. Read
        // the delivered JSON, not the optimizer controls or reported demand.
        let delivered: roomeq_model::DspChainOutput =
            serde_json::from_slice(&serde_json::to_vec(&result.to_dsp_chain_output()).unwrap())
                .unwrap();
        let physical = delivered
            .metadata
            .as_ref()
            .unwrap()
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_graph_declared_physical_drive")
            .unwrap();
        let chain = &delivered.channels["subs"];
        let policy = config
            .optimizer
            .finalization
            .physical_drive
            .as_ref()
            .unwrap();
        let mut worst = 0.0_f64;
        for driver in chain.drivers.as_ref().unwrap() {
            let mut gain_db = 0.0;
            for plugin in delivered
                .global_plugins
                .iter()
                .chain(&chain.plugins)
                .chain(&driver.plugins)
            {
                match plugin.plugin_type.as_str() {
                    "gain" => gain_db += plugin.parameters["gain_db"].as_f64().unwrap(),
                    "delay" => {} // A pure delay has unit steady-sine magnitude.
                    other => {
                        panic!("independent fixture oracle does not support {other}: {plugin:?}")
                    }
                }
            }
            let peak = 0.1 * 10.0_f64.powf(gain_db / 20.0);
            let id = serde_json::json!(["driver", "subs", driver.index, driver.name]).to_string();
            let declaration = &policy.outputs[&id][0];
            let assessment: serde_json::Value = physical
                .checks
                .iter()
                .map(|check| {
                    serde_json::from_str::<serde_json::Value>(check.diagnostic.as_ref().unwrap())
                        .unwrap()
                })
                .find(|assessment| assessment["output"] == id)
                .unwrap();
            for index in 0..declaration.frequencies_hz.len() {
                let demand = declaration.demand_at_reference[index] * peak
                    / declaration.reference_output_peak;
                let ratio = demand / declaration.limits[index];
                worst = worst.max(ratio);
                assert!(
                    (assessment["digital_output_peaks"][index].as_f64().unwrap() - peak).abs()
                        < 1e-12
                );
                assert!((assessment["demands"][index].as_f64().unwrap() - demand).abs() < 1e-12);
                assert!(ratio <= 1.0 && peak <= declaration.linear_valid_output_peak);
            }
        }
        if source_specific_peak {
            let selected = result
                .metadata
                .stage_outcomes
                .iter()
                .find(|stage| stage.stage == "final_candidate_objective")
                .unwrap();
            let score: serde_json::Value =
                serde_json::from_str(selected.checks[0].diagnostic.as_ref().unwrap()).unwrap();
            assert!(
                (score["worst_declared_drive_utilization"].as_f64().unwrap() - worst).abs() < 1e-12
            );
            let mut acoustic_config = config.clone();
            acoustic_config.optimizer.finalization.physical_drive_weight = 0.0;
            let acoustic = RoomPipeline::new(RoomPipelineRequest {
                config: &acoustic_config,
                sample_rate: 48_000.0,
                output_dir: None,
                probe_arrival_overrides: None,
            })
            .run(None)
            .unwrap();
            assert!(
                acoustic
                    .metadata
                    .stage_outcomes
                    .iter()
                    .flat_map(|stage| &stage.checks)
                    .all(|check| !check.id.starts_with("joint_drive_gain_"))
            );
            let acoustic_output = acoustic.to_dsp_chain_output();
            let original_drivers = acoustic_output.channels["subs"].drivers.as_ref().unwrap();
            let selected_drivers = chain.drivers.as_ref().unwrap();
            assert_eq!(
                serde_json::to_value(&original_drivers[0].plugins).unwrap(),
                serde_json::to_value(&selected_drivers[0].plugins).unwrap()
            );
            // This fixture has no frequency-dependent electrical filters.
            // Compare the complete demanding branch, including common gains.
            let branch_gain = |graph: &roomeq_model::DspChainOutput| -> f64 {
                let channel = &graph.channels["subs"];
                graph
                    .global_plugins
                    .iter()
                    .chain(&channel.plugins)
                    .chain(&channel.drivers.as_ref().unwrap()[1].plugins)
                    .map(|plugin| match plugin.plugin_type.as_str() {
                        "gain" => plugin.parameters["gain_db"].as_f64().unwrap(),
                        "delay" => 0.0,
                        other => panic!("unsupported independent comparison stage {other}"),
                    })
                    .sum()
            };
            let initial_peak = 0.1 * 10.0_f64.powf(branch_gain(&acoustic_output) / 20.0);
            let selected_peak = 0.1 * 10.0_f64.powf(branch_gain(&delivered) / 20.0);
            assert!(
                selected_peak < initial_peak - 1e-12,
                "independent demanding-branch peak: {initial_peak} -> {selected_peak}"
            );
        }
        finalize_bound(&result);
        if !source_specific_peak
            && let Ok(path) = std::env::var("ROOMEQ_SELECTED_GAIN_DELAY_ARTIFACT")
        {
            std::fs::write(
                path,
                serde_json::to_vec_pretty(&result.to_dsp_chain_output()).unwrap(),
            )
            .expect("write selected gain-delay QA artifact");
        }
    }
}

#[test]
fn roadmap_correction_joint_drive_pair_reaches_public_finalization() {
    let mut config = multisub_room_config();
    config.optimizer.min_freq = 30.0;
    config.optimizer.max_freq = 120.0;
    config.optimizer.min_db = -4.0;
    config.optimizer.finalization.default_input_peak = 0.1;
    config.optimizer.finalization.physical_drive_weight = 1000.0;
    // The candidate score penalizes the worst declared utilization only,
    // so the pair can beat every single trim only when the two
    // non-reference drivers are tied-worst: cutting one leaves the other
    // at the worst utilization, cutting both is what lowers it.
    let outputs: serde_json::Map<String, serde_json::Value> = (0..3)
        .map(|index| {
            let name = format!("subs_{}", index + 1);
            let id = serde_json::json!(["driver", "subs", index, name]).to_string();
            let demand = if index == 0 { 0.01 } else { 2.0 };
            (
                id,
                serde_json::json!([{
                    "quantity": "voltage_rms", "calibration_id": "synthetic-pair-drive",
                    "reference_conditions_id": "load", "limit_conditions_id": "load",
                    "sine_duration_seconds": 1.0, "reference_output_peak": 0.1,
                    "linear_valid_output_peak": 1.0, "frequencies_hz": [40.0, 80.0],
                    "demand_at_reference": [demand, demand], "limits": [10.0, 10.0]
                }]),
            )
        })
        .collect();
    config.optimizer.finalization.physical_drive =
        Some(serde_json::from_value(serde_json::json!({ "outputs": outputs })).unwrap());
    let mut group = declared_joint_sub_fixture();
    group.subwoofers.push(group.subwoofers[1].clone());
    config
        .speakers
        .insert("subs".into(), SpeakerConfig::MultiSub(group));
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("three-driver calibrated joint candidate workflow");
    let pairs: Vec<_> = result
        .metadata
        .stage_outcomes
        .iter()
        .flat_map(|stage| &stage.checks)
        .filter(|check| check.id.starts_with("joint_drive_gain_pair_"))
        .collect();
    assert!(
        !pairs.is_empty(),
        "pairwise proposals must reach public selection"
    );
    assert!(
        pairs
            .iter()
            .all(|check| check.observed.is_some() || check.diagnostic.is_some())
    );
    assert!(
        pairs.iter().any(|check| check.passed),
        "at least one pair must survive complete-graph gates: {pairs:?}"
    );
    let best_pair = pairs
        .iter()
        .filter_map(|check| check.observed)
        .fold(f64::INFINITY, f64::min);
    let best_single = result
        .metadata
        .stage_outcomes
        .iter()
        .flat_map(|stage| &stage.checks)
        .filter(|check| {
            check.id.starts_with("joint_drive_gain_")
                && !check.id.starts_with("joint_drive_gain_pair_")
                && !check.id.starts_with("joint_drive_gain_delay_")
        })
        .filter_map(|check| check.observed)
        .fold(f64::INFINITY, f64::min);
    assert!(best_single.is_finite() && best_pair.is_finite());
    let gain_delay_trials: Vec<_> = result
        .metadata
        .stage_outcomes
        .iter()
        .flat_map(|stage| &stage.checks)
        .filter(|check| check.id.starts_with("joint_drive_gain_delay_"))
        .collect();
    assert!(
        !gain_delay_trials.is_empty(),
        "combined gain-and-delay proposals must reach public selection"
    );
    assert!(
        gain_delay_trials.iter().any(|check| check.passed),
        "at least one combined candidate must survive complete-graph gates: {gain_delay_trials:?}"
    );
    assert!(
        best_pair < best_single - 1e-9,
        "pair must beat every valid single-driver alternative: pair={best_pair}, single={best_single}"
    );
    assert!(pairs.iter().all(|check| {
        !check
            .diagnostic
            .as_deref()
            .unwrap_or("")
            .contains("ownership")
    }));
    let drivers = result.channels["subs"].drivers.as_ref().unwrap();
    let pair_selected = drivers[1..].iter().all(|driver| {
        driver
            .plugins
            .iter()
            .any(|plugin| plugin.parameters["label"] == "joint_physical_drive_refinement")
    });
    let delay_selected = drivers.iter().any(|driver| {
        driver
            .plugins
            .iter()
            .any(|plugin| plugin.parameters["label"] == "joint_physical_drive_delay_refinement")
    });
    assert!(
        pair_selected || delay_selected,
        "selected output has no joint-control trim"
    );
    if delay_selected {
        let selected_score = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_candidate_objective")
            .unwrap()
            .checks[0]
            .observed
            .unwrap();
        assert!(
            selected_score < best_pair - 1e-9,
            "selected delay must beat the best valid gain pair: delay={selected_score}, pair={best_pair}"
        );
        let selected_delay = result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.checks)
            .find(|check| {
                check.id.starts_with("joint_drive_delay_")
                    && check
                        .observed
                        .is_some_and(|score| (score - selected_score).abs() < 1e-9)
            })
            .expect("selected delay must have a passing complete-graph trial");
        let suffix = selected_delay
            .id
            .strip_prefix("joint_drive_delay_subs_")
            .unwrap();
        let (index, target_ms) = suffix.split_once("_to_").unwrap();
        let index: usize = index.parse().unwrap();
        let target_ms: f64 = target_ms.parse().unwrap();
        let delay_inventory: Vec<(f64, f64)> = drivers
            .iter()
            .map(|driver| {
                let mut emitted_ms = 0.0;
                let mut added_ms = 0.0;
                for plugin in driver
                    .plugins
                    .iter()
                    .filter(|plugin| plugin.plugin_type == "delay")
                {
                    let delay = plugin.parameters["delay_ms"].as_f64().unwrap();
                    assert!(delay.is_finite() && delay >= 0.0);
                    emitted_ms += delay;
                    if plugin.parameters["label"] == "joint_physical_drive_delay_refinement" {
                        assert_eq!(plugin.parameters["room_eq_stage"], "post_route");
                        assert_eq!(plugin.parameters["room_eq_correction_delay"], true);
                        assert!(delay > 0.0);
                        added_ms += delay;
                    }
                }
                (emitted_ms, added_ms)
            })
            .collect();
        assert!(
            (delay_inventory[index].0 - delay_inventory[0].0 - target_ms).abs() < 1e-9,
            "selected physical delay target is absent from delivered plugins"
        );
        for other in 1..drivers.len() {
            if other != index {
                assert!(
                    (delay_inventory[other].1 - delay_inventory[0].1).abs() < 1e-9,
                    "unselected correction delay moved relative to reference"
                );
            }
        }
        let delivered: roomeq_model::DspChainOutput =
            serde_json::from_slice(&serde_json::to_vec(&result.to_dsp_chain_output()).unwrap())
                .unwrap();
        assert_eq!(
            serde_json::to_value(delivered.channels["subs"].drivers.as_ref().unwrap()).unwrap(),
            serde_json::to_value(drivers).unwrap(),
            "serialized public output lost physical delay controls"
        );
    }
    finalize_bound(&result);
    if let Ok(path) = std::env::var("ROOMEQ_SELECTED_DELAY_ARTIFACT") {
        assert!(
            delay_selected,
            "QA handoff requires a selected physical delay"
        );
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&result.to_dsp_chain_output()).unwrap(),
        )
        .expect("write selected-delay QA artifact");
    }
}

#[test]
fn roadmap_correction_physical_phase_refusal_is_delivered_with_opt_in_policy() {
    for (mixed, upper_band) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut config = multisub_room_config();
        config.optimizer.min_freq = 30.0;
        config.optimizer.max_freq = if upper_band { 400.0 } else { 120.0 };
        config.optimizer.processing_mode = if mixed {
            ProcessingMode::MixedPhase
        } else {
            ProcessingMode::PhaseLinear
        };
        config.optimizer.fir = Some(roomeq_model::FirConfig {
            placement: roomeq_model::FirPlacement::PerDriver,
            phase: "kirkeby".into(),
            correct_excess_phase: true,
            taps: 1024,
            ..Default::default()
        });
        let mut group = declared_joint_sub_fixture();
        group.joint_optimization = false;
        // A coherent physical FIR needs one phase-referenced capture per
        // branch, not the phase-less spatial power average of several seats.
        for (index, source) in group.subwoofers.iter_mut().enumerate() {
            let curve = phased_curve(80.0 + index as f64, 0.001 * index as f64);
            *source = MeasurementSource::Single(autoeq_core::MeasurementSingle {
                measurement: autoeq_core::MeasurementRef::Inline(autoeq_core::InlineMeasurement {
                    frequencies: curve.freq.to_vec(),
                    magnitude_db: curve.spl.to_vec(),
                    phase_deg: curve.phase.map(|phase| phase.to_vec()),
                    name: Some("fixture-seat".into()),
                    wav_path: None,
                    csv_path: None,
                }),
                speaker_name: None,
                provenance: autoeq_core::MeasurementProvenance {
                    capture_kind: autoeq_core::ProvenanceCaptureKind::StationaryIr,
                    timing_reference_id: Some("fixture-clock".into()),
                    ..Default::default()
                },
            });
        }
        config
            .speakers
            .insert("subs".into(), SpeakerConfig::MultiSub(group));
        let dir = tempfile::tempdir().unwrap();
        let run = |config: &RoomConfig| {
            RoomPipeline::new(RoomPipelineRequest {
                config,
                sample_rate: 48_000.0,
                output_dir: Some(dir.path()),
                probe_arrival_overrides: None,
            })
            .run(None)
        };
        let error = run(&config).expect_err("default policy must still abort unsupported phase");
        let refusal_kind = if upper_band {
            "target policy refused"
        } else {
            "excess-phase assessment"
        };
        assert!(error.to_string().contains(refusal_kind), "{error}");
        config
            .optimizer
            .mixed_phase
            .get_or_insert_with(|| serde_json::from_value(serde_json::json!({})).unwrap())
            .assessment
            .retain_magnitude_on_refusal = true;
        let result = run(&config).expect("opt-in must retain supported magnitude processing");
        finalize_bound(&result);
        let output = result.to_dsp_chain_output();
        let ledger = output.correction_decisions.as_ref().unwrap();
        let refusals: Vec<_> = ledger
            .decisions
            .iter()
            .filter(|record| {
                record.action == roomeq_model::decision_ledger::DecisionAction::PhaseCorrect
            })
            .collect();
        assert!(
            refusals.iter().any(|record| record
                .reason_codes
                .iter()
                .any(|reason| reason == "existing_magnitude_retained_by_policy")),
            "{refusals:?}"
        );
        assert!(
            refusals
                .iter()
                .all(|record| record.status
                    != roomeq_model::decision_ledger::DecisionStatus::Applied)
        );
        let refusal = refusals
            .iter()
            .find(|record| {
                record
                    .reason_codes
                    .iter()
                    .any(|reason| reason == "existing_magnitude_retained_by_policy")
            })
            .unwrap();
        // The bound final ledger retains refusal history; it must not promote
        // missing evidence into a final claim of delivered phase processing.
        assert_eq!(
            refusal.status,
            roomeq_model::decision_ledger::DecisionStatus::InsufficientEvidence
        );
        assert_eq!(
            refusal.stage,
            roomeq_model::decision_ledger::DecisionStage::Provisional
        );
        assert!(refusal.final_graph_identity.is_none());
        assert_eq!(refusal.measurement_refs.len(), 2);
        assert!(
            refusal
                .reason_codes
                .iter()
                .any(|reason| reason.contains(refusal_kind))
        );
        assert!(
            output.channels["subs"]
                .drivers
                .as_ref()
                .unwrap()
                .iter()
                .flat_map(|driver| &driver.plugins)
                .all(|plugin| plugin.plugin_type != "convolution")
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}

#[test]
fn roadmap_correction_admission_joint_sub_preserves_seat_diagnostics() {
    let group = declared_joint_sub_fixture();
    let mut config = multisub_room_config();
    config.optimizer.min_freq = 30.0;
    config.optimizer.max_freq = 120.0;
    config
        .speakers
        .insert("subs".into(), SpeakerConfig::MultiSub(group));
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("declared two-sub, three-seat joint workflow");
    let output = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
    let report = &output["channels"]["subs"]["joint_sub"];
    assert!(
        report.is_object(),
        "joint diagnostics must survive the public pipeline: {report}"
    );
    let seats = report["seats"].as_array().expect("per-seat diagnostics");
    assert_eq!(seats.len(), 3);
    assert_eq!(report["array_gains_db"].as_array().unwrap().len(), 2);
    assert_eq!(report["array_delays_ms"].as_array().unwrap().len(), 2);
    assert_eq!(
        report["physical_outputs"],
        serde_json::json!(["subs_1", "subs_2"])
    );
    for seat in seats {
        for stage in ["before", "after_array", "after_shared_eq"] {
            assert!(!seat[stage]["spl"].as_array().unwrap().is_empty());
        }
        assert!(
            seat["reference_scope"]
                .as_str()
                .unwrap()
                .contains("fixture-clock")
        );
    }
    let actual_ids: Vec<_> = output["channels"]["subs"]["drivers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|driver| driver["name"].clone())
        .collect();
    assert_eq!(report["physical_outputs"], serde_json::json!(actual_ids));
    // One common EQ cannot change pairwise per-seat level differences.
    for (index, value) in seats[0]["after_array"]["spl"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let before =
            value.as_f64().unwrap() - seats[1]["after_array"]["spl"][index].as_f64().unwrap();
        let after = seats[0]["after_shared_eq"]["spl"][index].as_f64().unwrap()
            - seats[1]["after_shared_eq"]["spl"][index].as_f64().unwrap();
        assert!((before - after).abs() < 1e-8);
    }
    // A valid finalized graph retains the complete diagnostic history in packaging.
    let original: roomeq_model::DspChainOutput = serde_json::from_value(output.clone()).unwrap();
    let (packaged, _) = roomeq_workflow::export_formats::package_convolution_sidecars(
        &original,
        &[],
        &Default::default(),
        &Default::default(),
    )
    .expect("unchanged finalized output must package successfully");
    assert_eq!(
        serde_json::to_value(packaged.channels["subs"].joint_sub.as_ref().unwrap()).unwrap(),
        *report
    );
    // A forged current-processing flag cannot authorize rebinding stale decisions.
    let mut changed = original;
    let channel = changed.channels.get_mut("subs").unwrap();
    channel.drivers.as_mut().unwrap()[1]
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(1.0));
    channel
        .joint_sub
        .as_mut()
        .unwrap()
        .channel_processing_matches = true;
    let error = roomeq_workflow::export_formats::package_convolution_sidecars(
        &changed,
        &[],
        &Default::default(),
        &Default::default(),
    )
    .expect_err("packaging must refuse a mutation made after finalization");
    assert!(error.to_string().contains("stale source"), "{error:#}");
}

#[test]
fn roadmap_correction_admission_joint_sub_reverts_damaged_seat() {
    let mut group = declared_joint_sub_fixture();
    // Seat 0 arrives aligned from both subs; seats 1-2 see sub 2 delayed by
    // 3 ms. Any relative-delay/gain move that improves the band objective at
    // the majority seats imposes the same comb magnitude on seat 0, whose
    // full-band target RMS then regresses, so the array stage must revert.
    group.subwoofers = (0..2)
        .map(|sub| {
            let measurements: Vec<_> = (0..3).map(|seat| {
            let delay_s = if sub == 1 && seat > 0 { 0.003 } else { 0.0 };
            let curve = phased_curve(80.0, delay_s);
            serde_json::json!({
                "name": format!("seat-{seat}"), "frequencies": curve.freq.to_vec(),
                "magnitude_db": curve.spl.to_vec(), "phase_deg": curve.phase.unwrap().to_vec()
            })
        }).collect();
            serde_json::from_value(serde_json::json!({
            "measurements": measurements,
            "speaker_name": "identical-sub-model",
            "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": "fixture-clock"}
        })).unwrap()
        })
        .collect();
    let mut config = multisub_room_config();
    config.optimizer.min_freq = 30.0;
    config.optimizer.max_freq = 120.0;
    // The tiny default budget stops at a benign partial move; reach the
    // damaging joint optimum so the seat-protection gate is what decides.
    config.optimizer.max_iter = 60;
    config.optimizer.population = 16;
    config
        .speakers
        .insert("subs".into(), SpeakerConfig::MultiSub(group));
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .unwrap();
    let output = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
    let report = &output["channels"]["subs"]["joint_sub"];
    assert!(
        report["array_rejection_reason"]
            .as_str()
            .unwrap()
            .contains("seat_target_weighted_rms_regressed")
    );
    assert_eq!(report["array_gains_db"], serde_json::json!([0.0, 0.0]));
    assert_eq!(report["array_delays_ms"], serde_json::json!([0.0, 0.0]));
    assert_eq!(report["before_objective"], report["after_array_objective"]);
    for seat in report["seats"].as_array().unwrap() {
        assert_eq!(seat["before"], seat["after_array"]);
    }
    let decoded: roomeq_model::DspChainOutput = serde_json::from_value(output).unwrap();
    assert!(
        decoded.channels["subs"]
            .joint_sub
            .as_ref()
            .unwrap()
            .array_rejection_reason
            .is_some()
    );
    assert_joint_rejection_ledger(&decoded, "joint_array_proposal_reverted");
}

#[test]
fn roadmap_correction_admission_joint_shared_eq_protects_flat_seat() {
    let mut group = declared_joint_sub_fixture();
    group.subwoofers = (0..2)
        .map(|_| {
            let measurements: Vec<_> = (0..3).map(|seat| {
            let mut curve = phased_curve(80.0, 0.0);
            // Only the other two seats have this peak. Fitting the spatial
            // average with a shared cut must not damage the flat seat.
            for (frequency, level) in curve.freq.iter().zip(curve.spl.iter_mut()) {
                *level = 80.0 + if seat == 0 { 0.0 } else {
                    12.0 * (-((frequency / 65.0).ln() / 0.22).powi(2)).exp()
                };
            }
            serde_json::json!({
                "name": format!("seat-{seat}"), "frequencies": curve.freq.to_vec(),
                "magnitude_db": curve.spl.to_vec(), "phase_deg": curve.phase.unwrap().to_vec()
            })
        }).collect();
            serde_json::from_value(serde_json::json!({
            "measurements": measurements, "speaker_name": "identical-sub-model",
            "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": "fixture-clock"}
        })).unwrap()
        })
        .collect();
    let mut config = multisub_room_config();
    config.optimizer.min_freq = 30.0;
    config.optimizer.max_freq = 120.0;
    config
        .speakers
        .insert("subs".into(), SpeakerConfig::MultiSub(group));
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .unwrap();
    let output = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
    let report = &output["channels"]["subs"]["joint_sub"];
    assert!(
        report["shared_eq_rejection_reason"]
            .as_str()
            .unwrap_or("")
            .contains("seat_target_weighted_rms_regressed"),
        "expected numerical rejection, got {}",
        report["shared_eq_rejection_reason"]
    );
    for seat in report["seats"].as_array().unwrap() {
        assert_eq!(seat["after_array"]["spl"], seat["after_shared_eq"]["spl"]);
    }
    let decoded: roomeq_model::DspChainOutput = serde_json::from_value(output).unwrap();
    let channel = &decoded.channels["subs"];
    assert!(
        channel
            .plugins
            .iter()
            .all(|plugin| plugin.plugin_type != "eq")
    );
    assert!(
        channel
            .joint_sub
            .as_ref()
            .unwrap()
            .shared_eq_rejection_reason
            .is_some()
    );
    assert_joint_rejection_ledger(&decoded, "joint_shared_eq_proposal_reverted");
}

#[test]
fn roadmap_correction_admission_multisub_detailed_and_joint_refusal() {
    use roomeq_engine::eq::EqResources;
    use roomeq_engine::group_processing::{PreparedMultiSubGroup, process_multisub_group};
    let room_config = multisub_room_config();
    let resources = EqResources::default();
    for joint in [false, true] {
        // A phased seat matrix with unknown timing scope must not authorize
        // selected joint processing through a different optimizer's fallback.
        // Explicit legacy detailed selection remains a separate contract.
        let prepared = PreparedMultiSubGroup {
            subwoofers: vec![phased_curve(80.0, 0.0), phased_curve(78.0, 0.0)],
            seat_measurements: Some(vec![
                vec![phased_curve(80.0, 0.0)],
                vec![phased_curve(78.0, 0.001)],
            ]),
            reference_scope: None,
        };
        let result = process_multisub_group(
            "subs",
            &multisub_group(joint),
            &room_config,
            48_000.0,
            &prepared,
            &resources,
            &resources,
        );
        if joint {
            let error = result.expect_err("unknown timing must refuse selected joint mode");
            assert!(error.to_string().contains("timing reference"), "{error}");
            continue;
        }
        let (chain, ..) = result.expect("explicit detailed mode");
        assert!(
            !chain.plugins.is_empty(),
            "multisub joint={joint} must emit a chain"
        );
    }
}
