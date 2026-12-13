use crate::Curve;
use crate::measurement_quality::*;
use ndarray::Array1;

fn curve(spl: Vec<f64>) -> Curve {
    Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0]),
        spl: Array1::from(spl),
        ..Default::default()
    }
}

#[test]
fn coherent_high_snr_measurement_is_good() {
    let mut input = curve(vec![80.0, 81.0, 79.0]);
    input.coherence = Some(Array1::from(vec![0.95, 0.98, 0.94]));
    input.noise_floor_db = Some(Array1::from(vec![40.0, 42.0, 41.0]));
    let report = assess_measurement_quality(&input);
    assert_eq!(report.quality, MeasurementQuality::Good);
    assert_eq!(report.correction_depth_scale, 1.0);
}

#[test]
fn low_confidence_and_high_variance_limit_correction() {
    let mut left = curve(vec![70.0, 85.0, 70.0]);
    left.coherence = Some(Array1::from(vec![0.4, 0.5, 0.45]));
    left.noise_floor_db = Some(Array1::from(vec![65.0, 80.0, 65.0]));
    let right = curve(vec![85.0, 70.0, 85.0]);
    let report = assess_multiple_measurement_quality(&[left, right]);
    assert_eq!(report.quality, MeasurementQuality::Poor);
    assert!(report.max_seat_variance_db.unwrap() > 6.0);
    assert_eq!(report.correction_depth_scale, 0.35);
}

#[test]
fn high_confidence_high_variance_does_not_force_poor() {
    // Exact (e.g. simulated) data: coherence ~= 1, large SNR. Seat-to-seat
    // variance is then genuine room behavior, not measurement uncertainty, so
    // it must not throttle correction depth to the Poor level — the
    // multi-measurement objective already prices spatial variance in.
    let mut left = curve(vec![70.0, 85.0, 70.0]);
    left.coherence = Some(Array1::from(vec![0.99, 0.99, 0.99]));
    left.noise_floor_db = Some(Array1::from(vec![40.0, 40.0, 40.0]));
    let mut right = curve(vec![85.0, 70.0, 85.0]);
    right.coherence = Some(Array1::from(vec![0.99, 0.99, 0.99]));
    right.noise_floor_db = Some(Array1::from(vec![40.0, 40.0, 40.0]));
    let report = assess_multiple_measurement_quality(&[left, right]);
    assert!(report.max_seat_variance_db.unwrap() > 6.0);
    assert_ne!(report.quality, MeasurementQuality::Poor);
    assert!(report.correction_depth_scale > 0.35);
}

#[test]
fn mismatched_grids_are_unusable() {
    let left = curve(vec![80.0, 80.0, 80.0]);
    let mut right = curve(vec![80.0, 80.0, 80.0]);
    right.freq[1] = 110.0;
    assert_eq!(
        assess_multiple_measurement_quality(&[left, right]).quality,
        MeasurementQuality::Unusable
    );
}

#[test]
fn poor_secondary_seat_is_not_masked_by_good_first_seat() {
    let mut seat0 = curve(vec![80.0, 80.0, 80.0]);
    seat0.coherence = Some(Array1::from(vec![0.98, 0.98, 0.98]));
    seat0.noise_floor_db = Some(Array1::from(vec![40.0, 40.0, 40.0]));

    let mut seat1 = curve(vec![80.0, 80.0, 80.0]);
    seat1.coherence = Some(Array1::from(vec![0.35, 0.35, 0.35]));
    seat1.noise_floor_db = Some(Array1::from(vec![75.0, 75.0, 75.0]));

    let report = assess_multiple_measurement_quality(&[seat0, seat1]);
    assert_eq!(report.quality, MeasurementQuality::Poor);
    assert_eq!(report.correction_depth_scale, 0.35);
}

#[test]
fn narrowband_room_null_on_unannotated_multiseat_csv_does_not_force_poor() {
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 2000.0_f64.log10(), 64);
    let seat0 = Curve {
        spl: Array1::from_elem(freq.len(), 80.0),
        freq: freq.clone(),
        ..Default::default()
    };
    let mut seat1_spl = Array1::from_elem(freq.len(), 80.0);
    // Single narrowband -25 dB room cancellation null at one bin on seat 1.
    seat1_spl[20] = 55.0;
    let seat1 = Curve {
        spl: seat1_spl,
        freq,
        ..Default::default()
    };
    let report = assess_multiple_measurement_quality(&[seat0, seat1]);
    assert!(report.max_seat_variance_db.unwrap() > 10.0);
    assert_eq!(report.quality, MeasurementQuality::Degraded);
    assert!(report.correction_depth_scale >= 0.75);
}
