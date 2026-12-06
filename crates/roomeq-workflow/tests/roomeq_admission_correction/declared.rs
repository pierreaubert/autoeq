
use super::helpers::finalize_bound;
use super::helpers::home_cinema_config;
use super::helpers::phased_curve;
use super::helpers::stereo_config;
use super::multisub::multisub_group;
use roomeq_model::{
    MeasurementSource, RoomConfig, SpeakerConfig, SubwooferCrossoverRef, SubwooferOutput,
    SubwooferStrategy,
};
use roomeq_workflow::{RoomPipeline, RoomPipelineRequest};

pub(super) fn declared_voltage_config(limit: f64) -> RoomConfig {
    let mut config = stereo_config();
    config.optimizer.finalization.default_input_peak = 0.01;
    let envelope = serde_json::json!({
        "quantity": "voltage_rms", "calibration_id": "synthetic-voltmeter-reference",
        "reference_conditions_id": "synthetic-resistive-load", "limit_conditions_id": "synthetic-resistive-load",
        "sine_duration_seconds": 1.0, "reference_output_peak": 0.1, "linear_valid_output_peak": 1.0,
        "frequencies_hz": [50.0, 100.0], "demand_at_reference": [1.0, 1.0], "limits": [limit, limit]
    });
    config.optimizer.finalization.physical_drive = Some(serde_json::from_value(serde_json::json!({
        "outputs": { "[\"channel\",\"L\"]": [envelope.clone()], "[\"channel\",\"R\"]": [envelope] }
    })).unwrap());
    config
}

#[test]
fn roadmap_correction_admission_physical_drive_changes_candidate_ranking() {
    let mut config = declared_voltage_config(1.0);
    // A broad dip admits partial positive correction: reducing its strength
    // trades target fit for lower drive without destroying all improvement.
    // The asymmetric loss deliberately under-corrects dips, so use the plain
    // gain mismatch here: this scenario asserts drive ranking of a positive
    // correction, not asymmetric-loss voicing.
    config.optimizer.asymmetric_loss = false;
    config.optimizer.min_db = 0.0;
    for source in config.speakers.values_mut() {
        let SpeakerConfig::Single(MeasurementSource::InMemory(curve)) = source else {
            panic!("in-memory fixture");
        };
        curve.spl = curve
            .freq
            .mapv(|frequency| 80.0 - 6.0 * (-((frequency / 100.0).ln() / 0.3).powi(2)).exp());
    }
    let run = |config: &RoomConfig| {
        RoomPipeline::new(RoomPipelineRequest {
            config,
            sample_rate: 48_000.0,
            output_dir: None,
            probe_arrival_overrides: None,
        })
        .run(None)
        .unwrap()
    };
    let before = run(&config);
    config.optimizer.finalization.physical_drive_weight = 1000.0;
    let after = run(&config);
    let objective = |result: &roomeq_workflow::RoomOptimizationResult| {
        let stage = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_candidate_objective")
            .unwrap();
        serde_json::from_str::<serde_json::Value>(stage.checks[0].diagnostic.as_ref().unwrap())
            .unwrap()
    };
    let initial = objective(&before);
    let ranked = objective(&after);
    assert!(
        ranked["worst_declared_drive_utilization"].as_f64().unwrap()
            < initial["worst_declared_drive_utilization"]
                .as_f64()
                .unwrap(),
        "{initial} -> {ranked}"
    );
    let replay = roomeq_workflow::electrical_headroom::assess_final_graph_physical_drive(
        &after.to_dsp_chain_output(),
        48_000.0,
        std::path::Path::new("."),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        replay
            .iter()
            .all(|assessment| assessment.passes_declared_samples)
    );
    let utilization = replay
        .iter()
        .map(|assessment| assessment.max_utilization)
        .fold(0.0_f64, f64::max);
    assert!(
        (ranked["worst_declared_drive_utilization"].as_f64().unwrap() - utilization).abs() < 1e-12
    );
    assert!(
        after
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .accepted
    );
}

#[test]
fn roadmap_correction_admission_physical_voltage_limit_is_enforced() {
    let config = declared_voltage_config(1e-9);
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None);
    assert!(
        result.is_err(),
        "an explicit physical voltage overload must not be delivered"
    );
    let error = result.err().unwrap().to_string();
    // The 1 nV limit demands ~160 dB of mains attenuation, which the
    // structural-baseline budget gate refuses before physical-drive
    // assessment runs. Delivery is still refused; only the refusal stage
    // changed, and it still names the responsible physical outputs.
    assert!(error.contains("structural baseline needs"), "{error}");
    assert!(error.contains("beyond 12.000 dB limit"), "{error}");
    assert!(error.contains("[\"channel\",\"L\"]"), "{error}");
}

#[test]
fn roadmap_correction_admission_physical_attenuation_does_not_grant_acoustic_budget() {
    let mut config = declared_voltage_config(0.01);
    config.optimizer.finalization.max_attenuation_db = 60.0;
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("retain a safely attenuated but explicitly rejected fallback artifact");
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
    assert!(
        report
            .violations
            .iter()
            .any(|reason| reason == "baseline_requires_safety_attenuation")
    );
    assert!(result.metadata.stage_outcomes.iter().any(|stage| {
        stage.stage == "final_graph_declared_physical_drive"
            && !stage.checks.is_empty()
            && stage.checks.iter().all(|check| check.passed)
    }));
    assert!(
        !result
            .metadata
            .stage_outcomes
            .iter()
            .filter(|stage| stage.stage == "final_correction_selection")
            .flat_map(|stage| &stage.checks)
            .any(|check| check.passed)
    );
}

#[test]
fn roadmap_correction_admission_physical_evidence_is_fail_closed() {
    for invalid in 0..3 {
        let mut config = declared_voltage_config(1000.0);
        let policy = config
            .optimizer
            .finalization
            .physical_drive
            .as_mut()
            .unwrap();
        let expected = match invalid {
            0 => {
                policy.outputs.remove("[\"channel\",\"R\"]");
                "output coverage mismatch"
            }
            1 => {
                policy.outputs.values_mut().next().unwrap()[0].calibration_id =
                    "uncalibrated".into();
                "missing calibration"
            }
            _ => {
                let envelope = &mut policy.outputs.values_mut().next().unwrap()[0];
                envelope.reference_output_peak = 1e-6;
                envelope.linear_valid_output_peak = 1e-6;
                envelope.limits = vec![1e12; 2];
                // Absurd peaks demand ~80 dB of mains attenuation, refused at
                // the structural-baseline gate before physical-drive
                // assessment. Fail-closed holds at the earlier stage.
                "structural baseline needs"
            }
        };
        let result = RoomPipeline::new(RoomPipelineRequest {
            config: &config,
            sample_rate: 48_000.0,
            output_dir: None,
            probe_arrival_overrides: None,
        })
        .run(None);
        let error = result
            .expect_err("invalid physical evidence must refuse delivery")
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

pub(super) fn declared_joint_sub_fixture() -> roomeq_model::MultiSubGroup {
    let mut group = multisub_group(true);
    group.subwoofers = (0..2)
        .map(|sub| {
            let measurements: Vec<_> = (0..3).map(|seat| {
            let curve = phased_curve(80.0 + (sub + seat) as f64, 0.001 * sub as f64);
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
    group
}

#[test]
fn roadmap_correction_admission_routed_joint_sub_retains_stage_history() {
    check_routed_joint_sub_refinement(false);
}

#[test]
fn roadmap_correction_admission_routed_joint_sub_named_outputs_reach_refinement() {
    check_routed_joint_sub_refinement(true);
}

fn check_routed_joint_sub_refinement(named_outputs: bool) {
    let mut config = home_cinema_config();
    // Exercise joint array control and routed transport, not a second route
    // optimization benchmark. Structural bass routing still changes the chain.
    config
        .system
        .as_mut()
        .unwrap()
        .bass_management
        .get_or_insert_with(Default::default)
        .optimize_groups = false;
    let group = declared_joint_sub_fixture();
    for key in ["l", "r"] {
        config.speakers.insert(
            key.into(),
            SpeakerConfig::Single(group.subwoofers[0].clone()),
        );
    }
    config
        .speakers
        .insert("sub".into(), SpeakerConfig::MultiSub(group));
    config
        .system
        .as_mut()
        .unwrap()
        .subwoofers
        .as_mut()
        .unwrap()
        .config = SubwooferStrategy::Mso;
    if named_outputs {
        let subs = config.system.as_mut().unwrap().subwoofers.as_mut().unwrap();
        subs.outputs.push(SubwooferOutput {
            id: "RearBass".into(),
            speaker: "sub".into(),
        });
        subs.crossover = Some(SubwooferCrossoverRef::PerSub(vec![
            "sub_xover".into(),
            "sub_xover".into(),
        ]));
    }
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("routed joint-sub pipeline");
    let output = result.to_dsp_chain_output();
    let report = output.channels["Sub1"]
        .joint_sub
        .as_ref()
        .expect("routed preprocessing must retain joint stage report");
    assert_eq!(report.seats.len(), 3);
    assert!(
        !report.channel_processing_matches,
        "routing adds processing after the joint stage"
    );
    assert!(report.scope.contains("excludes later trims"));
    if named_outputs {
        assert_eq!(
            output.channels["Sub1"].drivers.as_ref().unwrap()[1].name,
            "RearBass"
        );
        assert_ne!(report.physical_outputs[1], "RearBass");
    }
    config.optimizer.finalization.default_input_peak = 0.1;
    let ports = roomeq_workflow::electrical_headroom::assess_final_graph(
        &output,
        48_000.0,
        std::path::Path::new("."),
        &config.optimizer.finalization,
    )
    .unwrap();
    let outputs: serde_json::Map<String, serde_json::Value> = ports
        .iter()
        .map(|port| {
            (
                port.output.clone(),
                serde_json::json!([{
                    "quantity":"voltage_rms", "calibration_id":"synthetic-routed-drive",
                    "reference_conditions_id":"load", "limit_conditions_id":"load",
                    "sine_duration_seconds":1.0, "reference_output_peak":0.1,
                    "linear_valid_output_peak":1.0, "frequencies_hz":[40.0,80.0],
                    "demand_at_reference":[1.0,1.0], "limits":[100.0,100.0]
                }]),
            )
        })
        .collect();
    config.optimizer.finalization.physical_drive =
        Some(serde_json::from_value(serde_json::json!({"outputs": outputs})).unwrap());
    config.optimizer.finalization.physical_drive_weight = 1.0;
    let ranked = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(None)
    .expect("routed calibrated joint-sub pipeline");
    assert_eq!(
        ranked.channels["Sub1"]
            .joint_sub
            .as_ref()
            .unwrap()
            .physical_outputs,
        report.physical_outputs,
        "refinement must preserve historical stage identities"
    );
    let trials: Vec<_> = ranked
        .metadata
        .stage_outcomes
        .iter()
        .flat_map(|stage| &stage.checks)
        .filter(|check| check.id.starts_with("joint_drive_gain_"))
        .collect();
    assert!(
        !trials.is_empty(),
        "routed joint groups must reach calibrated refinement"
    );
    for trial in trials {
        let diagnostic = trial.diagnostic.as_deref().unwrap_or("");
        assert!(!diagnostic.contains("ownership"), "{trial:?}");
        assert!(
            !diagnostic.contains("inconsistent physical identities"),
            "{trial:?}"
        );
    }
    finalize_bound(&ranked);
    if named_outputs && let Ok(path) = std::env::var("ROOMEQ_ROUTED_JOINT_ARTIFACT") {
        roomeq_workflow::output::save_dsp_chain(
            &ranked.to_dsp_chain_output(),
            std::path::Path::new(&path),
        )
        .expect("write routed joint-sub QA artifact");
    }
}
