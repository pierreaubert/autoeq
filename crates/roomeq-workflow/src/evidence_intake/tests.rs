use autoeq_core::ProvenanceCaptureKind;
use autoeq_measurements::MatrixKey;
use autoeq_measurements::Take;
use autoeq_measurements::TakeDecision;
use autoeq_measurements::TakeMatrix;
use roomeq_model::decision_ledger::CaptureKind;
use roomeq_model::eligibility::ChannelOperationGate;
use roomeq_model::eligibility::CorrectionOperation;
use roomeq_model::eligibility::EligibilityVerdict;

use super::boundary_budgets::INTAKE_BOUNDARY_BUDGETS;
use super::crossover::crossover_timing_reference;
use super::gate::gate_all_channels;
use super::gate::gate_channel_operations;
use super::helpers::shared_timing_reference;
use super::raw_capture_ref::RawCaptureRef;
use super::types::BandEvidence;
use super::types::ChannelGateInput;
use super::types::build_channel_evidence;
use super::workflow_intake::WorkflowIntake;

use autoeq_measurements::AverageKind;
use ndarray::Array1;

#[test]
fn capture_phase_gate_respects_frequency_without_narrowing_magnitude() {
    let takes: Vec<_> = (0..2)
        .map(|index| {
            serde_json::json!({
                "microphone_id": format!("mic-{index}"), "device_id": "aggregate",
                "offset_samples": 100.0, "skew_ppm": 10.0,
                "residual_uncertainty_us": 40.0, "correction_applied": "resampled",
                "timing_reference_id": "fixed-emitter", "calibration_id": "frozen-cal",
                "gain_db": 0.0, "calibration_orientation": "on_axis",
                "position_m": [index as f64 * 0.06, 0.0, 0.0],
                "position_uncertainty_mm": 0.5, "preserves_acoustic_delay": true,
                "quality_passed": true,
            })
        })
        .collect();
    let source: MeasurementSource = serde_json::from_value(serde_json::json!({
            "measurements": [{"path": "seat-a.csv", "name": "seat-a"}, {"path": "seat-b.csv", "name": "seat-b"}],
            "provenance": {"capture_kind": "stationary_ir",
                "timing_reference_id": "fixed-emitter",
                "capture": {"geometry": "compact", "takes": takes}}
        })).unwrap();
    for (upper_hz, supported) in [(500.0, true), (20_000.0, false)] {
        let evidence = build_channel_evidence("left", &source, &[20.0, upper_hz], true).unwrap();
        let gate = gate_channel_operations(&evidence, None, &INTAKE_BOUNDARY_BUDGETS, true);
        for operation in [
            CorrectionOperation::ExcessPhaseCorrection,
            CorrectionOperation::CoherentSummation,
        ] {
            let record = gate
                .records
                .iter()
                .find(|record| record.operation == operation)
                .unwrap();
            if supported {
                assert_eq!(record.verdict, EligibilityVerdict::Eligible);
            } else {
                assert_eq!(record.verdict, EligibilityVerdict::Unsupported);
                assert!(
                    record
                        .observations
                        .iter()
                        .any(|reason| reason.contains("timing bound"))
                );
            }
        }
        let magnitude = gate
            .records
            .iter()
            .find(|record| record.operation == CorrectionOperation::MagnitudeCorrection)
            .unwrap();
        assert_eq!(magnitude.band_hz, Some([20.0, upper_hz]));
        assert_eq!(magnitude.verdict, EligibilityVerdict::Unknown);
        assert_eq!(
            crate::group_measurements::multisub_source_reference_scope(
                std::slice::from_ref(&source),
                [20.0, upper_hz]
            )
            .is_some(),
            supported
        );
    }
}

#[test]
fn gate_cites_rew_header_facts_without_changing_verdicts() {
    let dir = std::env::temp_dir().join(format!(
        "autoeq_gate_header_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let headed = dir.join("headed.txt");
    std::fs::write(
        &headed,
        "* Measurement data measured by REW V5.40 beta 124\n\
             * Source: EXCL: Line (UMIK-2)\n\
             * Format: 512k Log Swept Sine using an acoustic timing reference\n\
             * Smoothing: Variable\n\
             * Frequency Step: 96 ppo\n\
             * Freq(Hz), SPL(dB), Phase(degrees)\n\
             20.0, 80.0, 0.0\n100.0, 81.0, 1.0\n1000.0, 82.0, 2.0\n",
    )
    .unwrap();
    let plain = dir.join("plain.csv");
    std::fs::write(
        &plain,
        "freq_hz,spl_db,phase_deg\n20.0,80.0,0.0\n100.0,81.0,1.0\n1000.0,82.0,2.0\n",
    )
    .unwrap();
    let grid = [20.0, 100.0, 1000.0];
    let gate_for = |path: &std::path::Path| {
        let source: MeasurementSource = serde_json::from_value(serde_json::json!({
            "path": path.to_string_lossy(),
            "provenance": {"capture_kind": "stationary_ir",
                "timing_reference_id": "fixed-emitter"}
        }))
        .unwrap();
        gate_all_channels(
            &[ChannelGateInput {
                channel: "left",
                source: Some(&source),
                freq_hz: &grid,
                has_phase_data: true,
            }],
            None,
        )
        .pop()
        .unwrap()
    };
    let with_facts = gate_for(&headed);
    let facts = with_facts
        .rew_header_facts
        .as_ref()
        .expect("headed source cites its header declarations");
    assert_eq!(facts.microphone.as_deref(), Some("UMIK-2"));
    assert!(facts.acoustic_timing_reference);
    assert_eq!(facts.smoothing.as_deref(), Some("Variable"));
    let without_facts = gate_for(&plain);
    assert!(
        without_facts.rew_header_facts.is_none(),
        "headerless source keeps a precise absent state"
    );
    // Verdicts are declaration-independent: same (operation, verdict)
    // pairs with and without transcribed headers.
    let verdicts = |gate: &ChannelOperationGate| {
        gate.records
            .iter()
            .map(|record| (record.operation, record.verdict))
            .collect::<Vec<_>>()
    };
    assert_eq!(verdicts(&with_facts), verdicts(&without_facts));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shared_timing_reference_verifies_common_stationary_reference() {
    use roomeq_model::{RoomConfig, SpeakerConfig};
    let stationary = |id: &str| -> MeasurementSource {
        serde_json::from_value(serde_json::json!({
            "path": "not-loaded.csv",
            "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": id}
        }))
        .unwrap()
    };
    let config = RoomConfig {
        speakers: std::collections::HashMap::from([
            ("L".into(), SpeakerConfig::Single(stationary("clock-a"))),
            ("R".into(), SpeakerConfig::Single(stationary("clock-a"))),
        ]),
        ..Default::default()
    };
    assert_eq!(
        shared_timing_reference(&config, &["L".into(), "R".into()]).unwrap(),
        "clock-a"
    );
    // Mismatched references refuse with the offending channel named.
    let mut mismatched = config.clone();
    mismatched
        .speakers
        .insert("R".into(), SpeakerConfig::Single(stationary("clock-b")));
    assert!(
        shared_timing_reference(&mismatched, &["L".into(), "R".into()])
            .unwrap_err()
            .contains("incompatible")
    );
    // Missing references and non-stationary captures refuse precisely.
    let missing: MeasurementSource = serde_json::from_value(serde_json::json!({
        "path": "not-loaded.csv",
        "provenance": {"capture_kind": "stationary_ir"}
    }))
    .unwrap();
    let mut no_id = config.clone();
    no_id
        .speakers
        .insert("R".into(), SpeakerConfig::Single(missing));
    assert!(
        shared_timing_reference(&no_id, &["L".into(), "R".into()])
            .unwrap_err()
            .contains("lacks a timing reference")
    );
    let moving: MeasurementSource = serde_json::from_value(serde_json::json!({
        "path": "not-loaded.csv",
        "provenance": {"capture_kind": "spatial_magnitude", "timing_reference_id": "clock-a"}
    }))
    .unwrap();
    let mut non_stationary = config.clone();
    non_stationary
        .speakers
        .insert("R".into(), SpeakerConfig::Single(moving));
    assert!(
        shared_timing_reference(&non_stationary, &["L".into(), "R".into()])
            .unwrap_err()
            .contains("stationary")
    );
    // Unknown channels fail closed.
    assert!(
        shared_timing_reference(&config, &["L".into(), "C".into()])
            .unwrap_err()
            .contains("no single measurement source")
    );
}

#[test]
fn roadmap_correction_crossover_checks_grouped_physical_output_sources() {
    use roomeq_model::{
        MultiSubGroup, RoomConfig, SpeakerConfig, SubwooferOutput, SubwooferStrategy,
        SubwooferSystemConfig, SystemConfig,
    };
    let source: MeasurementSource = serde_json::from_value(serde_json::json!({
        "path": "not-loaded.csv",
        "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": "clock-a"}
    }))
    .unwrap();
    let mut config = RoomConfig {
        speakers: std::collections::HashMap::from([
            ("left-source".into(), SpeakerConfig::Single(source.clone())),
            (
                "sub-group".into(),
                SpeakerConfig::MultiSub(MultiSubGroup {
                    name: "subs".into(),
                    speaker_name: None,
                    subwoofers: vec![source.clone(), source],
                    allpass_optimization: false,
                    joint_optimization: true,
                }),
            ),
        ]),
        system: Some(SystemConfig {
            speakers: std::collections::HashMap::from([("L".into(), "left-source".into())]),
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                crossover: None,
                routing: Default::default(),
                outputs: vec![SubwooferOutput {
                    id: "physical-out".into(),
                    speaker: "sub-group".into(),
                }],
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mains = vec!["L".into()];
    assert_eq!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0]).unwrap(),
        "clock-a"
    );
    let SpeakerConfig::MultiSub(group) = config.speakers.get_mut("sub-group").unwrap() else {
        panic!("fixture group");
    };
    let MeasurementSource::Single(second) = &mut group.subwoofers[1] else {
        panic!("fixture capture");
    };
    second.provenance.timing_reference_id = Some("clock-b".into());
    assert!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0])
            .unwrap_err()
            .contains("incompatible")
    );
    let SpeakerConfig::MultiSub(group) = config.speakers.get_mut("sub-group").unwrap() else {
        unreachable!();
    };
    let MeasurementSource::Single(second) = &mut group.subwoofers[1] else {
        unreachable!();
    };
    second.provenance.timing_reference_id = Some("clock-a".into());
    second.provenance.valid_band_hz = Some([40.0, 100.0]);
    assert!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0])
            .unwrap_err()
            .contains("overlap band")
    );
    let SpeakerConfig::MultiSub(group) = config.speakers.get_mut("sub-group").unwrap() else {
        unreachable!();
    };
    let MeasurementSource::Single(second) = &mut group.subwoofers[1] else {
        unreachable!();
    };
    second.provenance.valid_band_hz = None;
    second.provenance.capture_kind = ProvenanceCaptureKind::DirectSound;
    assert!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0])
            .unwrap_err()
            .contains("missing_direct_sound")
    );
    let SpeakerConfig::MultiSub(group) = config.speakers.get_mut("sub-group").unwrap() else {
        unreachable!();
    };
    let MeasurementSource::Single(second) = &mut group.subwoofers[1] else {
        unreachable!();
    };
    second.provenance.direct_sound = Some(autoeq_core::direct_sound::DirectSoundEvidence {
        facts: autoeq_core::direct_sound::DirectSoundCaptureFacts {
            gate_s: Some(0.002),
            direct_path_m: Some(1.0),
            first_reflection_path_m: Some(40.0),
            averaging: autoeq_core::direct_sound::AveragingMethod::Stationary,
            capture_kind: autoeq_core::evidence::CaptureKind::DirectSound,
            sample_rate_hz: Some(48_000.0),
            ..Default::default()
        },
        policy: Some(autoeq_core::direct_sound::QuasiAnechoicPolicy::v1()),
    });
    assert!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0]).is_err(),
        "short gate cannot authorize bass overlap"
    );
    let SpeakerConfig::MultiSub(group) = config.speakers.get_mut("sub-group").unwrap() else {
        unreachable!();
    };
    let MeasurementSource::Single(second) = &mut group.subwoofers[1] else {
        unreachable!();
    };
    second
        .provenance
        .direct_sound
        .as_mut()
        .unwrap()
        .facts
        .gate_s = Some(0.1);
    assert_eq!(
        crossover_timing_reference(&config, &mains, [40.0, 160.0]).unwrap(),
        "clock-a"
    );
}

fn test_curve(first_hz: f64, last_hz: f64, points: usize, level_db: f64) -> autoeq_core::Curve {
    autoeq_core::Curve {
        freq: Array1::logspace(10.0, first_hz.log10(), last_hz.log10(), points),
        spl: Array1::from_elem(points, level_db),
        phase: None,
        ..Default::default()
    }
}

fn raw_ref(
    measurement_id: &str,
    source: &str,
    seat: &str,
    take: &str,
    kind: CaptureKind,
    first_hz: f64,
    last_hz: f64,
) -> RawCaptureRef {
    RawCaptureRef {
        measurement_id: measurement_id.to_string(),
        source_id: source.to_string(),
        seat_id: seat.to_string(),
        take_id: take.to_string(),
        capture_kind: kind,
        calibration_id: None,
        artifact_hash: None,
        grid_hz: vec![first_hz, (first_hz + last_hz) / 2.0, last_hz],
        validity_mask: None,
    }
}

fn stored_take(source: &str, seat: &str, take: &str, level_db: f64) -> Take {
    Take {
        take_id: take.to_string(),
        source_id: source.to_string(),
        seat_id: seat.to_string(),
        weight: 1.0,
        decision: TakeDecision::Accepted,
        curve: Some(test_curve(20.0, 20_000.0, 32, level_db)),
        reference_id: None,
    }
}

fn band_evidence(kind: CaptureKind) -> BandEvidence {
    BandEvidence {
        measurement_id: String::from("meas-1"),
        seat_ids: vec![String::from("seat-a")],
        band_hz: [40.0, 400.0],
        capture_kind: kind,
        has_timing_ref: false,
        snr_db: Some(20.0),
        decay_noise_range_db: None,
        has_measured_spl: false,
        evidence_refs: vec![String::from("ev-1")],
    }
}

#[test]
fn workflow_source_seat_matrix_not_collapsed_by_average() {
    // Two seats x two takes, one rejection, one zero-weight take: the
    // matrix keeps every row with its reason after averaging.
    let mut intake = WorkflowIntake::default();
    intake.takes.average_kind = AverageKind::Power;
    let mut rows = vec![
        (stored_take("left", "seat-a", "take-0", 80.0), None),
        (stored_take("left", "seat-a", "take-1", 81.0), None),
        (stored_take("left", "seat-b", "take-0", 79.0), None),
        (
            stored_take("left", "seat-b", "take-1", 120.0),
            Some(String::from("clipped take")),
        ),
    ];
    for (take, reject_reason) in rows.drain(..) {
        let raw = raw_ref(
            &format!("meas-{}-{}", take.seat_id, take.take_id),
            &take.source_id,
            &take.seat_id,
            &take.take_id,
            CaptureKind::StationaryIr,
            20.0,
            20_000.0,
        );
        intake.record_take(raw, take, reject_reason).unwrap();
    }
    let mut zero_weight = stored_take("left", "seat-b", "take-2", 80.0);
    zero_weight.weight = 0.0;
    zero_weight.decision = TakeDecision::ZeroWeight {
        reason: String::from("held-out seat"),
    };
    intake
        .record_take(
            raw_ref(
                "meas-seat-b-take-2",
                "left",
                "seat-b",
                "take-2",
                CaptureKind::StationaryIr,
                20.0,
                20_000.0,
            ),
            zero_weight,
            None,
        )
        .unwrap();

    // The average draws only the three eligible takes ...
    let average = intake.takes.average(None).unwrap();
    assert!(average.phase.is_none(), "power average carries no phase");
    // ... and the matrix still holds all five rows with their reasons.
    assert_eq!(intake.takes.takes.len(), 5);
    assert_eq!(intake.raw_refs.len(), 5);
    let (accepted, rejected) = intake.acceptance_counts();
    assert_eq!((accepted, rejected), (3, 2));

    let report = intake.completeness(&[
        MatrixKey {
            source_id: String::from("left"),
            seat_id: String::from("seat-a"),
        },
        MatrixKey {
            source_id: String::from("left"),
            seat_id: String::from("seat-b"),
        },
        MatrixKey {
            source_id: String::from("left"),
            seat_id: String::from("seat-c"),
        },
    ]);
    assert!(!report.is_complete());
    assert_eq!(report.missing.len(), 1);
    assert_eq!(report.missing[0].seat_id, "seat-c");
    assert_eq!(report.rejected.len(), 2);
    assert!(
        report
            .rejected
            .iter()
            .any(|row| row.reason == "clipped take")
    );
    assert!(
        report
            .rejected
            .iter()
            .any(|row| row.reason == "held-out seat")
    );
    // An empty eligible set is an error, never a fabricated curve.
    let empty = TakeMatrix {
        takes: Vec::new(),
        average_kind: AverageKind::Power,
    };
    assert!(empty.average(None).is_err());
}

use roomeq_model::MeasurementSource;

