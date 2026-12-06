
use autoeq_core::MeasurementProvenance;
use autoeq_core::ProvenanceCaptureKind;
use autoeq_measurements::MatrixKey;
use autoeq_measurements::Take;
use autoeq_measurements::TakeDecision;
use autoeq_measurements::TakeMatrix;
use roomeq_model::decision_ledger::CaptureKind;
use roomeq_model::eligibility::ChannelOperationGate;
use roomeq_model::eligibility::CorrectionOperation;
use roomeq_model::eligibility::EligibilityVerdict;

use super::band_evidence::apply_operation_boundary;
use super::boundary_budgets::BoundaryBudgets;
use super::boundary_budgets::INTAKE_BOUNDARY_BUDGETS;
use super::conditioning_ledger::ConditioningLedger;
use super::crossover::crossover_timing_reference;
use super::gate::gate_all_channels;
use super::gate::gate_channel_operations;
use super::helpers::assess_direct_capture;
use super::helpers::provenance_capture_kind;
use super::helpers::shared_timing_reference;
use super::helpers::supported_overlap;
use super::raw_capture_ref::RawCaptureRef;
use super::raw_capture_ref::validate_intake_grids;
use super::types::BandEvidence;
use super::types::ChannelGateInput;
use super::types::build_channel_evidence;
use super::workflow_intake::WorkflowIntake;
use super::workflow_outcome::WorkflowOutcome;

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

#[test]
fn workflow_mmm_does_not_enable_phase_processing() {
    let budgets = BoundaryBudgets::fixture_v1();
    // MMM-style spatial magnitude capture without a stationary timing
    // reference: magnitude work is possible, coherent and excess-phase
    // work is unsupported even with excellent band SNR.
    let mut evidence = band_evidence(CaptureKind::SpatialMagnitude);
    evidence.snr_db = Some(40.0);
    for operation in [
        CorrectionOperation::CoherentSummation,
        CorrectionOperation::ExcessPhaseCorrection,
    ] {
        let record = apply_operation_boundary(
            format!("mmm-{operation:?}"),
            operation,
            &evidence,
            None,
            &budgets,
            true,
        );
        assert_eq!(
            record.verdict,
            EligibilityVerdict::Unsupported,
            "{operation:?}"
        );
        assert!(record.validate().is_ok());
    }
    // The same capture still allows magnitude correction ...
    let magnitude = apply_operation_boundary(
        "mmm-magnitude",
        CorrectionOperation::MagnitudeCorrection,
        &evidence,
        None,
        &budgets,
        false,
    );
    assert_eq!(magnitude.verdict, EligibilityVerdict::Eligible);
    assert!(magnitude.validate().is_ok());
    // ... but a low-SNR band restricts even that to policy limits (F06):
    // band-local quality rules, never the broadband median.
    let mut poor_band = evidence.clone();
    poor_band.snr_db = Some(3.0);
    let limited = apply_operation_boundary(
        "mmm-poor-band",
        CorrectionOperation::MagnitudeCorrection,
        &poor_band,
        None,
        &budgets,
        false,
    );
    assert_eq!(limited.verdict, EligibilityVerdict::Limited);
    assert!(limited.validate().is_ok());
    // Unknown capture kind without evidence never enables anything.
    let unknown_kind = BandEvidence {
        capture_kind: CaptureKind::Unknown,
        snr_db: None,
        evidence_refs: Vec::new(),
        ..evidence.clone()
    };
    let unknown = apply_operation_boundary(
        "mmm-unknown",
        CorrectionOperation::MagnitudeCorrection,
        &unknown_kind,
        None,
        &budgets,
        false,
    );
    assert_eq!(unknown.verdict, EligibilityVerdict::Unknown);
    // Permission without cited evidence degrades to unknown, never passes.
    let unreferenced = BandEvidence {
        evidence_refs: Vec::new(),
        ..evidence.clone()
    };
    let degraded = apply_operation_boundary(
        "mmm-unreferenced",
        CorrectionOperation::MagnitudeCorrection,
        &unreferenced,
        None,
        &budgets,
        false,
    );
    assert_eq!(degraded.verdict, EligibilityVerdict::Unknown);
}

#[test]
fn workflow_normalization_and_recenter_offsets_retained() {
    let mut intake = WorkflowIntake::default();
    intake
        .record_take(
            raw_ref(
                "meas-left-a-0",
                "left",
                "seat-a",
                "take-0",
                CaptureKind::StationaryIr,
                20.0,
                20_000.0,
            ),
            stored_take("left", "seat-a", "take-0", 80.0),
            None,
        )
        .unwrap();
    // Conditioning steps are recorded in their own ledgers ...
    intake
        .conditioning
        .record_gain("left:seat-a:take-0", -6.0, "display_normalization")
        .unwrap();
    intake
        .conditioning
        .record_alignment("left:seat-a:take-0", 0.35, -0.35, "arrival_recenter")
        .unwrap();
    assert!(
        intake
            .conditioning
            .record_gain("x", f64::NAN, "bad")
            .is_err()
    );
    assert!(
        intake
            .conditioning
            .record_alignment("x", 0.0, f64::INFINITY, "bad")
            .is_err()
    );
    // ... while the raw reference is untouched: no gain folded in, no
    // arrival rewritten, grid intact.
    let raw = &intake.raw_refs[0];
    assert_eq!(raw.grid_hz.len(), 3);
    assert_eq!(intake.conditioning.gains.len(), 1);
    assert_eq!(intake.conditioning.gains[0].gain_db, -6.0);
    assert_eq!(intake.conditioning.alignments.len(), 1);
    assert_eq!(intake.conditioning.alignments[0].recenter_offset_ms, -0.35);
    let json = serde_json::to_value(&intake.conditioning).unwrap();
    let back: ConditioningLedger = serde_json::from_value(json).unwrap();
    assert_eq!(back, intake.conditioning);
}

#[test]
fn workflow_intake_grids_refuse_disjoint_support() {
    // F05: two grids with disjoint support must fail intake, never zip.
    let overlapping = vec![
        raw_ref(
            "meas-a",
            "left",
            "seat-a",
            "take-0",
            CaptureKind::StationaryIr,
            20.0,
            500.0,
        ),
        raw_ref(
            "meas-b",
            "left",
            "seat-b",
            "take-0",
            CaptureKind::StationaryIr,
            100.0,
            20_000.0,
        ),
    ];
    assert!(validate_intake_grids(&overlapping).is_ok());
    assert_eq!(
        supported_overlap(&overlapping[0].grid_hz, &overlapping[1].grid_hz),
        Some([100.0, 500.0])
    );
    let disjoint = vec![
        raw_ref(
            "meas-a",
            "left",
            "seat-a",
            "take-0",
            CaptureKind::StationaryIr,
            20.0,
            100.0,
        ),
        raw_ref(
            "meas-b",
            "left",
            "seat-b",
            "take-0",
            CaptureKind::StationaryIr,
            10_000.0,
            20_000.0,
        ),
    ];
    let error = validate_intake_grids(&disjoint).unwrap_err();
    assert!(error.contains("meas-a") && error.contains("meas-b"));
    assert!(error.contains("disjoint"));
    assert!(supported_overlap(&disjoint[0].grid_hz, &disjoint[1].grid_hz).is_none());
    let invalid = vec![
        raw_ref(
            "meas-a",
            "left",
            "seat-a",
            "take-0",
            CaptureKind::StationaryIr,
            20.0,
            500.0,
        ),
        RawCaptureRef {
            measurement_id: String::from("meas-bad"),
            source_id: String::from("left"),
            seat_id: String::from("seat-b"),
            take_id: String::from("take-0"),
            capture_kind: CaptureKind::Unknown,
            calibration_id: None,
            artifact_hash: None,
            grid_hz: vec![500.0, 100.0],
            validity_mask: None,
        },
    ];
    assert!(validate_intake_grids(&invalid).is_err());
}

#[test]
fn workflow_intake_grids_do_not_bridge_an_internal_coverage_gap() {
    let mut gapped = raw_ref(
        "gapped",
        "left",
        "seat-a",
        "take-0",
        CaptureKind::StationaryIr,
        20.0,
        20_000.0,
    );
    gapped.grid_hz = vec![20.0, 100.0, 500.0, 1000.0, 5000.0, 20_000.0];
    gapped.validity_mask = Some(vec![true, true, false, false, true, true]);
    let mut inside_gap = raw_ref(
        "inside-gap",
        "left",
        "seat-b",
        "take-0",
        CaptureKind::StationaryIr,
        200.0,
        2000.0,
    );
    inside_gap.grid_hz = vec![200.0, 800.0, 2000.0];
    assert_eq!(
        supported_overlap(&gapped.grid_hz, &inside_gap.grid_hz),
        Some([200.0, 2000.0])
    );
    let error = validate_intake_grids(&[gapped.clone(), inside_gap]).unwrap_err();
    assert!(error.contains("gapped") && error.contains("inside-gap"));
    let mut overlapping = raw_ref(
        "overlapping",
        "left",
        "seat-c",
        "take-0",
        CaptureKind::StationaryIr,
        50.0,
        75.0,
    );
    overlapping.grid_hz = vec![50.0, 75.0];
    assert!(validate_intake_grids(&[gapped.clone(), overlapping]).is_ok());
    gapped.validity_mask = Some(vec![true]);
    assert!(gapped.validate().unwrap_err().contains("validity mask"));
}

use crate::optimize_room;
use roomeq_model::{
    MeasurementSource, OptimizerConfig, ProcessingMode, RoomConfig, SpeakerConfig, SystemConfig,
    SystemModel, default_config_version,
};
use std::collections::HashMap;

fn fast_optimizer() -> OptimizerConfig {
    OptimizerConfig {
        processing_mode: ProcessingMode::LowLatency,
        num_filters: 1,
        max_iter: 10,
        population: 6,
        min_freq: 20.0,
        max_freq: 500.0,
        psychoacoustic: false,
        refine: false,
        seed: Some(7),
        parallel_threads: Some(1),
        ..Default::default()
    }
}

fn room_config(
    speakers: HashMap<String, SpeakerConfig>,
    system: Option<SystemConfig>,
) -> RoomConfig {
    RoomConfig {
        version: default_config_version(),
        system,
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: fast_optimizer(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn stereo_system() -> SystemConfig {
    SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            (String::from("L"), String::from("left")),
            (String::from("R"), String::from("right")),
        ]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    }
}

/// Build intake storage from a room config's measurement sources: one
/// take per in-memory curve, capture kind from phase presence,
/// calibration unattributed (unknown stays unknown).
fn intake_from_config(config: &RoomConfig) -> WorkflowIntake {
    let mut intake = WorkflowIntake::default();
    let mut sources: Vec<_> = config.speakers.iter().collect();
    sources.sort_by(|left, right| left.0.cmp(right.0));
    for (source_id, speaker) in sources {
        let SpeakerConfig::Single(source) = speaker else {
            continue;
        };
        let curves: Vec<autoeq_core::Curve> = match source {
            MeasurementSource::InMemory(curve) => vec![curve.clone()],
            MeasurementSource::InMemoryMultiple(curves) => curves.clone(),
            _ => Vec::new(),
        };
        for (seat_index, curve) in curves.iter().enumerate() {
            let seat_id = format!("seat-{seat_index}");
            let kind = if curve.phase.is_some() {
                CaptureKind::StationaryIr
            } else {
                CaptureKind::SpatialMagnitude
            };
            let grid_hz = curve.freq.iter().copied().collect();
            intake
                .record_take(
                    RawCaptureRef {
                        measurement_id: format!("meas-{source_id}-{seat_id}-take-0"),
                        source_id: source_id.clone(),
                        seat_id: seat_id.clone(),
                        take_id: String::from("take-0"),
                        capture_kind: kind,
                        calibration_id: None,
                        artifact_hash: None,
                        grid_hz,
                        validity_mask: None,
                    },
                    Take {
                        take_id: String::from("take-0"),
                        source_id: source_id.clone(),
                        seat_id: seat_id.clone(),
                        weight: 1.0,
                        decision: TakeDecision::Accepted,
                        curve: Some(curve.clone()),
                        reference_id: None,
                    },
                    None,
                )
                .unwrap();
        }
    }
    intake
}

fn assert_channel_evidence_survives(
    result: &crate::room_optimization::RoomOptimizationResult,
    expected_channels: &[&str],
) {
    for channel in expected_channels {
        let chain = result
            .channels
            .get(*channel)
            .unwrap_or_else(|| panic!("final graph lost channel '{channel}'"));
        let channel_result = result
            .channel_results
            .get(*channel)
            .unwrap_or_else(|| panic!("channel results lost '{channel}'"));
        assert_eq!(chain.channel, *channel);
        assert_eq!(
            channel_result.initial_curve.freq.len(),
            channel_result.final_curve.freq.len()
        );
        for value in channel_result
            .initial_curve
            .spl
            .iter()
            .chain(channel_result.final_curve.spl.iter())
        {
            assert!(value.is_finite(), "channel '{channel}' evidence is finite");
        }
    }
    assert_eq!(result.channels.len(), result.channel_results.len());
}

#[test]
fn workflow_evidence_survives_all_topologies() {
    let budgets = BoundaryBudgets::fixture_v1();
    // Generic mono, multi-seat multi-measurement, stereo 2.0, and
    // routed home-cinema without sub: evidence must survive intake to
    // the delivered graph on every topology.
    let mono = room_config(
        HashMap::from([(
            String::from("left"),
            SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                20.0, 20_000.0, 48, 80.0,
            ))),
        )]),
        None,
    );
    let multi_seat = room_config(
        HashMap::from([(
            String::from("left"),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                test_curve(20.0, 20_000.0, 48, 80.0),
                test_curve(20.0, 20_000.0, 48, 82.0),
            ])),
        )]),
        None,
    );
    let stereo = room_config(
        HashMap::from([
            (
                String::from("left"),
                SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                    20.0, 20_000.0, 48, 80.0,
                ))),
            ),
            (
                String::from("right"),
                SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                    20.0, 20_000.0, 48, 81.0,
                ))),
            ),
        ]),
        Some(stereo_system()),
    );
    let home_cinema = room_config(
        HashMap::from([
            (
                String::from("left"),
                SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                    20.0, 20_000.0, 48, 80.0,
                ))),
            ),
            (
                String::from("right"),
                SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                    20.0, 20_000.0, 48, 81.0,
                ))),
            ),
            (
                String::from("center"),
                SpeakerConfig::Single(MeasurementSource::InMemory(test_curve(
                    20.0, 20_000.0, 48, 79.0,
                ))),
            ),
        ]),
        Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([
                (String::from("L"), String::from("left")),
                (String::from("R"), String::from("right")),
                (String::from("Center"), String::from("center")),
            ]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        }),
    );
    let topologies = [
        ("generic-mono", mono, vec!["left"]),
        ("multi-seat", multi_seat, vec!["left"]),
        ("stereo-2.0", stereo, vec!["L", "R"]),
        ("home-cinema", home_cinema, vec!["L", "R", "Center"]),
    ];
    for (label, config, expected) in &topologies {
        let result = optimize_room(config, 48_000.0, None, None)
            .unwrap_or_else(|error| panic!("topology '{label}' failed: {error:?}"));
        // Per-channel evidence survives to the delivered graph ...
        let mut channels: Vec<&str> = result.channels.keys().map(String::as_str).collect();
        channels.sort();
        for channel in expected {
            assert!(
                channels.iter().any(|name| name.contains(channel)),
                "topology '{label}' lost expected channel '{channel}': {channels:?}"
            );
        }
        let present: Vec<&str> = channels.clone();
        assert_channel_evidence_survives(&result, &present);
        // ... and the intake matrix behind it stays complete: every
        // source/seat/take retained, none collapsed by averaging.
        let intake = intake_from_config(config);
        let (accepted, rejected) = intake.acceptance_counts();
        assert_eq!(rejected, 0, "topology '{label}'");
        assert!(!intake.raw_refs.is_empty(), "topology '{label}'");
        let expected_keys: Vec<MatrixKey> = intake
            .raw_refs
            .iter()
            .map(|raw| MatrixKey {
                source_id: raw.source_id.clone(),
                seat_id: raw.seat_id.clone(),
            })
            .collect();
        assert!(intake.completeness(&expected_keys).is_complete());
        // K2 at the operation boundary for this topology's evidence.
        for raw in &intake.raw_refs {
            let evidence = BandEvidence {
                measurement_id: raw.measurement_id.clone(),
                seat_ids: vec![raw.seat_id.clone()],
                band_hz: [40.0, 400.0],
                capture_kind: raw.capture_kind,
                has_timing_ref: false,
                snr_db: Some(20.0),
                decay_noise_range_db: None,
                has_measured_spl: false,
                evidence_refs: vec![format!("ev-{}", raw.measurement_id)],
            };
            let magnitude = apply_operation_boundary(
                format!("{label}-magnitude"),
                CorrectionOperation::MagnitudeCorrection,
                &evidence,
                None,
                &budgets,
                false,
            );
            assert_eq!(magnitude.verdict, EligibilityVerdict::Eligible, "{label}");
            assert!(magnitude.validate().is_ok());
            // Phase-critical common-reference checks stay separate
            // from magnitude averaging: no timing reference here, so
            // coherent work is unsupported (MMM) or unknown — never
            // eligible.
            let coherent = apply_operation_boundary(
                format!("{label}-coherent"),
                CorrectionOperation::CoherentSummation,
                &evidence,
                None,
                &budgets,
                true,
            );
            assert_ne!(
                coherent.verdict,
                EligibilityVerdict::Eligible,
                "{label}: no timing reference, coherent work must not be eligible"
            );
        }
        let _ = accepted;
    }
}

#[test]
fn workflow_evidence_gaps_and_unknowns_pass_through_optimize_room() {
    // F05: two different frequency grids with supported overlap pass
    // through the real entry point on explicit overlap — no
    // zip-by-index, no interpolation across invalid support.
    let grid_a = test_curve(20.0, 20_000.0, 48, 80.0);
    let grid_b = test_curve(30.0, 16_000.0, 40, 82.0);
    let overlap = supported_overlap(
        &grid_a.freq.iter().copied().collect::<Vec<_>>(),
        &grid_b.freq.iter().copied().collect::<Vec<_>>(),
    );
    let overlap = overlap.expect("F05 grids share supported overlap");
    assert!(
        (overlap[0] - 30.0).abs() < 1e-6 && (overlap[1] - 16_000.0).abs() < 1.0,
        "F05 overlap is the explicit grid intersection: {overlap:?}"
    );
    let config = room_config(
        HashMap::from([(
            String::from("left"),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![grid_a, grid_b])),
        )]),
        None,
    );
    let result = optimize_room(&config, 48_000.0, None, None).unwrap();
    let channel_result = &result.channel_results["left"];
    assert!(
        channel_result
            .final_curve
            .spl
            .iter()
            .all(|value| value.is_finite()),
        "F05: final curve finite on explicit overlap"
    );
    // F06: a poor local band (deep notch) still optimizes, and the
    // composite correction stays inside the configured envelope.
    let mut notched = test_curve(20.0, 20_000.0, 48, 80.0);
    notched.spl[24] -= 20.0;
    let notch_config = room_config(
        HashMap::from([(
            String::from("left"),
            SpeakerConfig::Single(MeasurementSource::InMemory(notched)),
        )]),
        None,
    );
    let notch_result = optimize_room(&notch_config, 48_000.0, None, None).unwrap();
    let correction = &notch_result.channel_results["left"];
    let worst_correction = correction
        .final_curve
        .spl
        .iter()
        .zip(correction.initial_curve.spl.iter())
        .map(|(post, pre)| (post - pre).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst_correction <= 12.5,
        "F06: composite correction stays in the envelope (got {worst_correction:.2} dB)"
    );
    // F07/F15: spatial-magnitude captures (no phase, no calibration,
    // no metadata) get magnitude correction only — no fabricated
    // all-pass, no absolute-SPL claim machinery, unknown stays unknown.
    for (channel_name, chain) in &notch_result.channels {
        for plugin in &chain.plugins {
            assert_ne!(
                plugin.plugin_type, "group_delay_allpass",
                "F07/F15: no phase correction on '{channel_name}' without timing evidence"
            );
            if let Some(filters) = plugin
                .parameters
                .get("filters")
                .and_then(|value| value.as_array())
            {
                assert!(
                    filters.iter().all(|filter| {
                        filter.get("filter_type").and_then(|value| value.as_str())
                            != Some("allpass")
                    }),
                    "F07/F15: no fabricated all-pass on '{channel_name}'"
                );
            }
        }
    }
    let unknown_loudness = apply_operation_boundary(
        "f15-loudness",
        CorrectionOperation::AbsoluteLoudnessAnalysis,
        &band_evidence(CaptureKind::SpatialMagnitude),
        None,
        &BoundaryBudgets::fixture_v1(),
        false,
    );
    assert_eq!(unknown_loudness.verdict, EligibilityVerdict::Unknown);
    let unknown_direct = apply_operation_boundary(
        "f15-direct",
        CorrectionOperation::DirectSoundSpeakerCorrection,
        &band_evidence(CaptureKind::Unknown),
        None,
        &BoundaryBudgets::fixture_v1(),
        false,
    );
    assert_eq!(unknown_direct.verdict, EligibilityVerdict::Unknown);
}

fn inline_single(provenance: MeasurementProvenance) -> MeasurementSource {
    MeasurementSource::Single(autoeq_core::MeasurementSingle {
        measurement: autoeq_core::MeasurementRef::Inline(autoeq_core::InlineMeasurement {
            frequencies: vec![20.0, 100.0, 1000.0, 8000.0, 20000.0],
            magnitude_db: vec![80.0; 5],
            phase_deg: Some(vec![0.0; 5]),
            name: Some(String::from("left")),
            wav_path: None,
            csv_path: None,
        }),
        speaker_name: None,
        provenance,
    })
}

#[test]
fn workflow_f05_disjoint_gap_optimizes_with_segment_authorization() {
    // Disjoint support reaches the real `optimize_room` entry point:
    // each segment is conditioned independently, the union is corrected
    // and scored, and gap-centered filters would refuse the channel.
    // Curve-only single-curve loaders still refuse this source (see
    // `curve_only_workflow_load_refuses_disjoint_support` in
    // `measurement.rs`); the support-aware channel path accepts it.
    let source = MeasurementSource::Single(autoeq_core::MeasurementSingle {
        measurement: autoeq_core::MeasurementRef::Inline(autoeq_core::InlineMeasurement {
            frequencies: vec![20.0, 30.0, 45.0, 60.0, 100.0, 200.0, 300.0, 400.0, 500.0],
            // Test authorized cuts rather than filling a detected narrow null.
            magnitude_db: vec![80.0, 80.0, 92.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0],
            phase_deg: None,
            name: Some(String::from("left")),
            wav_path: None,
            csv_path: None,
        }),
        speaker_name: None,
        provenance: MeasurementProvenance {
            valid_bands_hz: vec![[20.0, 60.0], [200.0, 500.0]],
            ..Default::default()
        },
    });
    let config = room_config(
        HashMap::from([("left".to_string(), SpeakerConfig::Single(source))]),
        None,
    );
    let result = optimize_room(&config, 48_000.0, None, None)
        .expect("F05 disjoint support optimizes end to end");
    assert!(
        !result.channels.is_empty(),
        "expected a corrected channel for disjoint support"
    );
}

#[test]
fn direct_capture_assessment_does_not_bridge_disjoint_support() {
    let provenance = MeasurementProvenance {
        capture_kind: ProvenanceCaptureKind::DirectSound,
        valid_bands_hz: vec![[1200.0, 2000.0], [4000.0, 8000.0]],
        direct_sound: Some(autoeq_core::direct_sound::DirectSoundEvidence {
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
        }),
        ..Default::default()
    };
    let error = assess_direct_capture(&provenance, [1500.0, 5000.0], "take-1").unwrap_err();
    assert!(error.contains("coverage_gap"), "{error}");
    assert!(assess_direct_capture(&provenance, [2500.0, 3500.0], "take-1").is_err());
    let segment = assess_direct_capture(&provenance, [4500.0, 6000.0], "take-1").unwrap();
    assert_eq!(segment.valid_lower_hz, Some(4500.0));
    assert_eq!(segment.valid_upper_hz, Some(6000.0));
    assert_eq!(
        segment.gate_label(3000.0),
        roomeq_engine::analysis::quasi_anechoic::GateLabel::ReflectionContaminated
    );
}

#[test]
fn roadmap_correction_unknown_timing_label_cannot_authorize_phase() {
    for reference in ["unknown", " UnKnOwN ", "", " "] {
        let source = inline_single(MeasurementProvenance {
            capture_kind: ProvenanceCaptureKind::StationaryIr,
            timing_reference_id: Some(reference.into()),
            ..Default::default()
        });
        let evidence = build_channel_evidence(
            "left",
            &source,
            &[20.0, 100.0, 1000.0, 8000.0, 20000.0],
            true,
        )
        .unwrap();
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
            assert_ne!(
                record.verdict,
                EligibilityVerdict::Eligible,
                "{reference:?}: {operation:?}"
            );
        }
        assert!(gate.records.iter().any(|record| record.operation
            == CorrectionOperation::MagnitudeCorrection
            && record.verdict != EligibilityVerdict::Unsupported));
        assert!(
            crate::group_measurements::multisub_source_reference_scope(&[source], [20.0, 100.0])
                .is_none()
        );
    }
}

#[test]
fn roadmap_correction_assessments_respect_declared_usable_band() {
    for (declared_band, expected_band) in [
        (None, [20.0, 20000.0]),
        (Some([100.0, 8000.0]), [100.0, 8000.0]),
        (Some([1.0, 8000.0]), [20.0, 8000.0]),
        (Some([50.0, 10000.0]), [100.0, 8000.0]),
    ] {
        let source = inline_single(MeasurementProvenance {
            capture_kind: ProvenanceCaptureKind::StationaryIr,
            valid_band_hz: declared_band,
            has_measured_spl: true,
            ..Default::default()
        });
        let evidence = build_channel_evidence(
            "left",
            &source,
            &[20.0, 100.0, 1000.0, 8000.0, 20000.0],
            true,
        )
        .unwrap();
        assert_eq!(evidence.valid_band_hz, expected_band);
        let gate = gate_channel_operations(&evidence, None, &INTAKE_BOUNDARY_BUDGETS, false);
        for operation in [
            CorrectionOperation::MagnitudeCorrection,
            CorrectionOperation::DecayAnalysis,
            CorrectionOperation::AbsoluteLoudnessAnalysis,
        ] {
            let records: Vec<_> = gate
                .records
                .iter()
                .filter(|record| record.operation == operation)
                .collect();
            let assessed = records
                .iter()
                .find(|record| record.verdict != EligibilityVerdict::Unsupported)
                .expect("usable band retains its assessment");
            assert_eq!(
                assessed.band_hz,
                Some(evidence.valid_band_hz),
                "{operation:?}"
            );
            assert_eq!(
                assessed.verdict,
                if operation == CorrectionOperation::AbsoluteLoudnessAnalysis {
                    EligibilityVerdict::Eligible
                } else {
                    EligibilityVerdict::Unknown
                }
            );
            for band in [
                [evidence.support_hz[0], evidence.valid_band_hz[0]],
                [evidence.valid_band_hz[1], evidence.support_hz[1]],
            ]
            .into_iter()
            .filter(|band| band[0] < band[1])
            {
                let refused = records
                    .iter()
                    .find(|record| record.band_hz == Some(band))
                    .expect("unusable measured band must be explicitly refused");
                assert_eq!(refused.verdict, EligibilityVerdict::Unsupported);
                assert!(
                    refused
                        .observations
                        .iter()
                        .any(|reason| reason.contains("declared usable"))
                );
            }
            assert!(records.iter().all(|record| record.validate().is_ok()));
        }
        let serialized = serde_json::to_value(&gate).unwrap();
        let restored: ChannelOperationGate = serde_json::from_value(serialized).unwrap();
        assert_eq!(restored, gate);
        if declared_band.is_some() {
            let config = room_config(
                HashMap::from([("left".into(), SpeakerConfig::Single(source))]),
                None,
            );
            let result = optimize_room(&config, 48_000.0, None, None).unwrap();
            let gates = result
                .metadata
                .operation_gates
                .as_ref()
                .expect("public workflow must retain operation assessments");
            let delivered = gates
                .iter()
                .find(|gate| gate.channel == "left")
                .expect("left channel assessment");
            for operation in [
                CorrectionOperation::MagnitudeCorrection,
                CorrectionOperation::DecayAnalysis,
                CorrectionOperation::AbsoluteLoudnessAnalysis,
            ] {
                let expected: Vec<_> = gate
                    .records
                    .iter()
                    .filter(|r| r.operation == operation)
                    .collect();
                let actual: Vec<_> = delivered
                    .records
                    .iter()
                    .filter(|r| r.operation == operation)
                    .collect();
                assert_eq!(actual, expected);
            }
        }
    }
}

/// Duplicate calibration application on one target is rejected, while
/// gain/alignment offsets stay traceable per target with reasons.
#[test]
fn roadmap_correction_conditioning_ledger_rejects_duplicates() {
    let mut ledger = ConditioningLedger::default();
    ledger
        .record_gain("left", 3.0, "display_normalization")
        .unwrap();
    ledger
        .record_alignment("left", 1.5, 0.25, "arrival_recenter")
        .unwrap();
    ledger
        .record_calibration("left", "spl-cal-94db", "acquisition")
        .unwrap();
    let error = ledger
        .record_calibration("left", "spl-cal-94db", "reapply")
        .expect_err("duplicate calibration refused");
    assert!(error.contains("already applied"), "{error}");
    // Same calibration on another target is a separate application.
    ledger
        .record_calibration("right", "spl-cal-94db", "acquisition")
        .unwrap();
    // Offsets stay traceable: every entry names its target and reason.
    assert_eq!(ledger.gains.len(), 1);
    assert_eq!(ledger.alignments.len(), 1);
    assert_eq!(ledger.calibrations.len(), 2);
    assert!(
        ledger
            .gains
            .iter()
            .all(|entry| !entry.target_id.is_empty() && !entry.reason.is_empty())
    );
    assert!(
        ledger
            .alignments
            .iter()
            .all(|entry| !entry.target_id.is_empty() && !entry.reason.is_empty())
    );
    // Raw arrival offsets are kept: alignment stores delay and recenter
    // separately instead of collapsing them.
    assert_eq!(ledger.alignments[0].delay_ms, 1.5);
    assert_eq!(ledger.alignments[0].recenter_offset_ms, 0.25);
}

/// The loader declaration selects the K2 rules: only the declaration,
/// never data shape, maps a moving-microphone average to spatial rules.
#[test]
fn roadmap_correction_provenance_adapter_maps_kinds() {
    use autoeq_core::ProvenanceCaptureKind;
    assert_eq!(
        provenance_capture_kind(ProvenanceCaptureKind::SpatialMagnitude),
        CaptureKind::SpatialMagnitude
    );
    assert_eq!(
        provenance_capture_kind(ProvenanceCaptureKind::Unknown),
        CaptureKind::Unknown
    );
}

/// Incoherent grids and valid bands fail evidence assembly with reasons.
#[test]
fn roadmap_correction_incoherent_evidence_rejected() {
    let source = inline_single(MeasurementProvenance::default());
    assert!(build_channel_evidence("left", &source, &[100.0], true).is_err());
    assert!(build_channel_evidence("left", &source, &[200.0, 100.0], true).is_err());
    let bad_band = MeasurementProvenance {
        valid_band_hz: Some([9000.0, 1000.0]),
        ..Default::default()
    };
    let source = inline_single(bad_band);
    assert!(build_channel_evidence("left", &source, &[20.0, 20000.0], true).is_err());
    for band in [[90.0, 110.0], [110.0, 900.0]] {
        let source = inline_single(MeasurementProvenance {
            valid_band_hz: Some(band),
            ..Default::default()
        });
        let error =
            build_channel_evidence("left", &source, &[20.0, 100.0, 1000.0], true).unwrap_err();
        assert!(error.contains("at least two loaded samples"), "{error}");
    }
    let disjoint = MeasurementProvenance {
        valid_band_hz: Some([30000.0, 40000.0]),
        ..Default::default()
    };
    let source = inline_single(disjoint);
    assert!(build_channel_evidence("left", &source, &[20.0, 20000.0], true).is_err());
}

#[test]
fn disjoint_support_gap_cannot_authorize_channel_wide_correction() {
    let source = inline_single(MeasurementProvenance {
        valid_bands_hz: vec![[100.0, 200.0], [500.0, 600.0]],
        ..Default::default()
    });
    let evidence = build_channel_evidence(
        "left",
        &source,
        &[100.0, 150.0, 200.0, 300.0, 400.0, 500.0, 550.0, 600.0],
        true,
    )
    .unwrap();
    assert_eq!(
        evidence.valid_bands_hz,
        vec![[100.0, 200.0], [500.0, 600.0]]
    );
    let gate = gate_channel_operations(&evidence, None, &INTAKE_BOUNDARY_BUDGETS, false);
    assert!(gate.records.iter().any(|record| {
        record.band_hz == Some([200.0, 500.0])
            && record
                .observations
                .iter()
                .any(|note| note.contains("internal gap"))
    }));
    assert!(gate.records.iter().all(|record| record.validate().is_ok()));
    assert!(!gate.authorizes(CorrectionOperation::MagnitudeCorrection));
    assert!(!gate.authorizes(CorrectionOperation::ExcessPhaseCorrection));
}

#[test]
fn workflow_outcome_maps_room_outcome_for_r3() {
    // Accepted/unchanged/rejected/unknown JSON vocabulary for root R3.
    let cases = [
        (
            roomeq_model::RoomEqOutcome::Accepted,
            WorkflowOutcome::Accepted,
        ),
        (
            roomeq_model::RoomEqOutcome::Unchanged,
            WorkflowOutcome::Unchanged,
        ),
        (
            roomeq_model::RoomEqOutcome::Rejected,
            WorkflowOutcome::Rejected,
        ),
        (
            roomeq_model::RoomEqOutcome::InsufficientEvidence,
            WorkflowOutcome::Unknown,
        ),
    ];
    for (room, workflow) in cases {
        assert_eq!(WorkflowOutcome::from_room_outcome(room), workflow);
        let json = serde_json::to_value(workflow).unwrap();
        let back: WorkflowOutcome = serde_json::from_value(json).unwrap();
        assert_eq!(back, workflow);
    }
}
