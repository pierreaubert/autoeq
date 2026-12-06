
use super::estimated_position::EstimatedPosition;
use super::inline_measurement::InlineMeasurement;
use super::measurement_multiple::MeasurementMultiple;
use super::measurement_provenance::MeasurementProvenance;
use super::measurement_ref::MeasurementRef;
use super::measurement_single::MeasurementSingle;
use super::measurement_source::MeasurementSource;
use super::helpers::ESTIMATED_POSITION_MAX_RMS_M;
use super::helpers::ESTIMATED_POSITION_MAX_SIGMA_M;
use super::types::EstimatedRangeCell;
use super::types::ProvenanceCaptureKind;
use crate::Curve;
use std::path::Path;
use std::path::PathBuf;

fn gated_position() -> EstimatedPosition {
    EstimatedPosition {
        position_m: Some([2.3, -1.1, 0.7]),
        sigma_m: Some([0.004, 0.005, 0.006]),
        rms_residual_m: Some(0.003),
        mirror_ambiguous: false,
        reason: None,
        ranges: vec![EstimatedRangeCell {
            microphone_id: "mic-0".into(),
            distance_m: Some(2.55),
            sigma_m: Some(0.002),
            reason: None,
        }],
    }
}

#[test]
fn estimated_position_gate_accepts_tight_estimate() {
    assert_eq!(
        gated_position().gated(),
        Ok([2.3, -1.1, 0.7]),
        "a clean estimate is consumed"
    );
}

#[test]
fn estimated_position_gate_names_every_fallback() {
    let mut refused = gated_position();
    refused.reason = Some("solve_failed".into());
    assert_eq!(refused.gated(), Err("refused_upstream"));

    let mut missing = gated_position();
    missing.position_m = None;
    assert_eq!(missing.gated(), Err("position_missing"));

    let mut non_finite = gated_position();
    non_finite.position_m = Some([f64::NAN, 0.0, 0.0]);
    assert_eq!(non_finite.gated(), Err("non_finite"));

    let mut mirror = gated_position();
    mirror.mirror_ambiguous = true;
    assert_eq!(mirror.gated(), Err("mirror_ambiguous"));

    let mut rms = gated_position();
    rms.rms_residual_m = Some(ESTIMATED_POSITION_MAX_RMS_M + 0.001);
    assert_eq!(rms.gated(), Err("residual_high"));

    let mut rms_missing = gated_position();
    rms_missing.rms_residual_m = None;
    assert_eq!(rms_missing.gated(), Err("residual_high"));

    let mut sigma = gated_position();
    sigma.sigma_m = Some([0.004, ESTIMATED_POSITION_MAX_SIGMA_M + 0.001, 0.006]);
    assert_eq!(sigma.gated(), Err("sigma_high"));

    let mut sigma_missing = gated_position();
    sigma_missing.sigma_m = None;
    assert_eq!(sigma_missing.gated(), Err("sigma_high"));
}

#[test]
fn estimated_position_gate_holds_at_threshold() {
    let mut block = gated_position();
    block.rms_residual_m = Some(ESTIMATED_POSITION_MAX_RMS_M);
    block.sigma_m = Some([ESTIMATED_POSITION_MAX_SIGMA_M; 3]);
    assert!(block.gated().is_ok(), "at-threshold estimates pass");
}

fn inline(wav_path: Option<&str>) -> MeasurementRef {
    MeasurementRef::Inline(InlineMeasurement {
        frequencies: vec![100.0],
        magnitude_db: vec![80.0],
        phase_deg: None,
        name: None,
        wav_path: wav_path.map(String::from),
        csv_path: None,
    })
}

#[test]
fn loaded_reference_preserves_inline_recording_metadata() {
    let reference = MeasurementRef::Loaded {
        original: Box::new(inline(Some("original-recording.wav"))),
        loaded_response: Box::new(Curve {
            freq: vec![40.0, 80.0].into(),
            spl: vec![80.0, 81.0].into(),
            ..Default::default()
        }),
    };
    assert!(reference.is_inline());
    assert_eq!(
        reference.inline_data().unwrap().wav_path.as_deref(),
        Some("original-recording.wav")
    );
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: reference,
        speaker_name: Some("speaker metadata".into()),
        provenance: MeasurementProvenance::default(),
    });
    let mut decoded: MeasurementSource =
        serde_json::from_value(serde_json::to_value(&source).unwrap()).unwrap();
    assert_eq!(decoded.wav_path(), source.wav_path());
    decoded.resolve_paths(Path::new("/Volumes/home_tmp/tmp"));
    assert_eq!(
        decoded.wav_path(),
        Some("/Volumes/home_tmp/tmp/original-recording.wav")
    );
    let MeasurementSource::Single(single) = decoded else {
        panic!("single snapshot");
    };
    let MeasurementRef::Loaded {
        loaded_response, ..
    } = single.measurement
    else {
        panic!("snapshot retained");
    };
    assert_eq!(loaded_response.spl.to_vec(), vec![80.0, 81.0]);
}

#[test]
fn provenance_disjoint_support_preserves_gap_and_rejects_ambiguous_bands() {
    let mut provenance = MeasurementProvenance {
        valid_bands_hz: vec![[100.0, 200.0], [500.0, 600.0]],
        ..Default::default()
    };
    assert_eq!(
        provenance.declared_support_bands().unwrap(),
        Some(vec![[100.0, 200.0], [500.0, 600.0]])
    );
    assert!(provenance.supports_frequency(150.0).unwrap());
    assert!(!provenance.supports_frequency(350.0).unwrap());
    let decoded: MeasurementProvenance =
        serde_json::from_value(serde_json::to_value(&provenance).unwrap()).unwrap();
    assert_eq!(decoded, provenance);
    provenance.valid_band_hz = Some([100.0, 600.0]);
    assert!(provenance.declared_support_bands().is_err());
    provenance.valid_band_hz = None;
    provenance.valid_bands_hz[1] = [200.0, 600.0];
    assert!(provenance.declared_support_bands().is_err());
    provenance.valid_bands_hz[1] = [f64::NAN, 600.0];
    assert!(provenance.declared_support_bands().is_err());
}

#[test]
fn provenance_defaults_to_unknown_and_old_json_stays_readable() {
    // Bare path JSON predates provenance: it reads with unknown kind.
    let source: MeasurementSource = serde_json::from_str("\"meas.csv\"").unwrap();
    assert_eq!(
        source.provenance().capture_kind,
        ProvenanceCaptureKind::Unknown
    );
    let named: MeasurementSource =
        serde_json::from_str("{\"path\": \"meas.csv\", \"speaker_name\": \"s\"}").unwrap();
    assert_eq!(
        named.provenance().capture_kind,
        ProvenanceCaptureKind::Unknown
    );
}

#[test]
fn provenance_round_trips_and_in_memory_stays_unknown() {
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Path(PathBuf::from("meas.csv")),
        speaker_name: None,
        provenance: MeasurementProvenance {
            verified_fixed_projection: None,
            capture_kind: ProvenanceCaptureKind::StationaryIr,
            calibration_id: Some(String::from("spl-cal-94db")),
            timing_reference_id: Some(String::from("loopback-1")),
            has_measured_spl: true,
            valid_band_hz: Some([50.0, 8000.0]),
            valid_bands_hz: Vec::new(),
            has_direct_angular: false,
            direct_sound: None,
            capture: None,
        },
    });
    let json = serde_json::to_string(&source).unwrap();
    let back: MeasurementSource = serde_json::from_str(&json).unwrap();
    assert_eq!(back.provenance(), source.provenance());
    // In-memory curves carry no declaration: never inferred.
    assert_eq!(
        MeasurementSource::InMemory(Curve::default()).provenance(),
        MeasurementProvenance::default()
    );
}

#[test]
fn unknown_timing_labels_do_not_authorize_capture_provenance() {
    for label in ["", " \t", "unknown", " UnKnOwN "] {
        let source: MeasurementSource = serde_json::from_value(serde_json::json!({
            "path": "not-loaded.csv",
            "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": label}
        }))
        .unwrap();
        assert_eq!(source.provenance().timing_reference_id, None, "{label:?}");
        // Admission sanitization must not rewrite the retained declaration.
        assert_eq!(
            serde_json::to_value(&source).unwrap()["provenance"]["timing_reference_id"],
            label
        );
    }
    let source: MeasurementSource = serde_json::from_value(serde_json::json!({
        "path": "not-loaded.csv",
        "provenance": {"capture_kind": "stationary_ir", "timing_reference_id": "clock-a"}
    }))
    .unwrap();
    assert_eq!(
        source.provenance().timing_reference_id.as_deref(),
        Some("clock-a")
    );
}

#[test]
fn measurement_source_wav_path_uses_single_or_first_position() {
    let single = MeasurementSource::Single(MeasurementSingle {
        measurement: inline(Some("single.wav")),
        speaker_name: None,
        provenance: MeasurementProvenance::default(),
    });
    assert_eq!(single.wav_path(), Some("single.wav"));

    let multiple = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![inline(Some("first.wav")), inline(Some("second.wav"))],
        speaker_name: None,
        provenance: MeasurementProvenance::default(),
        estimated_position: None,
    });
    assert_eq!(multiple.wav_path(), Some("first.wav"));
    assert!(
        MeasurementSource::InMemory(Curve::default())
            .wav_path()
            .is_none()
    );
}
