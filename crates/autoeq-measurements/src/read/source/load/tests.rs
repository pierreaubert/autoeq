use super::helpers::average_curves_power_domain;
use super::load_measurement;
use super::load_source_unaligned;
use super::snapshot_source;

use super::super::inline_measurement::InlineMeasurement;
use super::super::measurement_ref::MeasurementRef;
use super::super::measurement_single::MeasurementSingle;
use super::super::measurement_source::MeasurementSource;
use super::super::types::MeasurementMultiple;
use super::*;
use ndarray::Array1;

fn sample_inline() -> InlineMeasurement {
    InlineMeasurement {
        frequencies: vec![100.0, 1000.0, 10000.0],
        magnitude_db: vec![80.0, 75.0, 70.0],
        phase_deg: Some(vec![0.0, 45.0, 90.0]),
        name: Some("inline".to_string()),
        wav_path: None,
        csv_path: None,
    }
}

fn sample_curve(spl_offset: f64) -> Curve {
    Curve {
        freq: Array1::from(vec![100.0, 1000.0, 10000.0]),
        spl: Array1::from(vec![
            80.0 + spl_offset,
            75.0 + spl_offset,
            70.0 + spl_offset,
        ]),
        phase: None,
        ..Default::default()
    }
}

#[test]
fn power_average_retains_original_grid_resolution_after_alignment() {
    let coarse = sample_curve(0.0);
    let grid = Array1::linspace(100.0, 10000.0, 2048);
    let aligned = interpolate_log_space(&grid, &coarse);
    let dense = Curve {
        freq: grid,
        spl: Array1::zeros(2048),
        ..Default::default()
    };
    let averaged = average_curves_power_domain(&[aligned, dense]);
    assert_eq!(
        averaged.retained_resolution().width_octaves(1000.0),
        coarse.retained_resolution().width_octaves(1000.0)
    );
}

#[test]
fn snapshot_source_preserves_full_curve_metadata_and_roundtrip_without_reopening() {
    let mut curve = Curve {
        freq: vec![40.0, 80.0, 160.0].into(),
        spl: vec![80.0, 84.0, 80.0].into(),
        phase: Some(vec![0.0, -10.0, -20.0].into()),
        coherence: Some(vec![0.9; 3].into()),
        noise_floor_db: Some(vec![20.0; 3].into()),
        ..Default::default()
    };
    let provenance = autoeq_core::MeasurementProvenance {
        capture_kind: autoeq_core::ProvenanceCaptureKind::StationaryIr,
        calibration_id: Some("declared-cal".into()),
        timing_reference_id: Some("declared-time".into()),
        ..Default::default()
    };
    for multiple in [false, true] {
        let reference = MeasurementRef::Loaded {
            original: Box::new(MeasurementRef::Named {
                path: "/Volumes/home_tmp/tmp/absent-snapshot-source.csv".into(),
                name: Some("seat-label".into()),
            }),
            loaded_response: Box::new(curve.clone()),
        };
        let source = if multiple {
            MeasurementSource::Multiple(MeasurementMultiple {
                measurements: vec![reference],
                speaker_name: Some("speaker".into()),
                provenance: provenance.clone(),
                estimated_position: None,
            })
        } else {
            MeasurementSource::Single(MeasurementSingle {
                measurement: reference,
                speaker_name: Some("speaker".into()),
                provenance: provenance.clone(),
            })
        };
        let frozen = snapshot_source(&source).unwrap();
        let encoded = serde_json::to_value(&frozen).unwrap();
        let decoded: MeasurementSource = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(decoded.provenance(), provenance);
        assert_eq!(decoded.speaker_name(), Some("speaker"));
        assert_eq!(
            serde_json::to_value(load_source_unaligned(&decoded).unwrap()[0].clone()).unwrap(),
            serde_json::to_value(&curve).unwrap()
        );
        assert_eq!(
            serde_json::to_value(snapshot_source(&decoded).unwrap()).unwrap(),
            encoded
        );
        curve.spl[1] += 1.0;
    }
}

#[test]
fn snapshot_source_refuses_malformed_phase_before_freezing() {
    let mut inline = sample_inline();
    inline.phase_deg = Some(vec![0.0]);
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Inline(inline),
        speaker_name: None,
        provenance: Default::default(),
    });
    assert!(snapshot_source(&source).is_err());
}

#[test]
fn load_measurement_inline_ok() {
    let m = MeasurementRef::Inline(sample_inline());
    let curve = load_measurement(&m).unwrap();
    assert_eq!(curve.freq.len(), 3);
    assert_eq!(curve.spl[0], 80.0);
    assert!(curve.phase.is_some());
}

#[test]
fn load_measurement_inline_ignores_mismatched_phase() {
    let mut inline = sample_inline();
    inline.phase_deg = Some(vec![0.0, 45.0]);
    let curve = load_measurement(&MeasurementRef::Inline(inline)).unwrap();
    assert!(curve.phase.is_none());
}

