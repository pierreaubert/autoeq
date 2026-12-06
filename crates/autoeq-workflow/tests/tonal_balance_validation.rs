// Rust guideline compliant 2026-10-09

use autoeq_workflow::plot::calculate_tonal_balance;
use ndarray::array;

#[test]
fn invalid_curve_data_has_no_tonal_balance() {
    assert!(calculate_tonal_balance(&array![100.0, 1000.0], &array![1.0], 20.0, 2000.0).is_none());
    assert!(
        calculate_tonal_balance(&array![0.0, 1000.0], &array![1.0, 2.0], 0.0, 2000.0).is_none()
    );
    assert!(
        calculate_tonal_balance(&array![100.0, 1000.0], &array![1.0, f64::NAN], 20.0, 2000.0)
            .is_none()
    );
}

#[test]
fn known_slope_is_reported_in_decibels_per_octave() {
    let frequencies = array![250.0, 500.0, 1000.0, 2000.0];
    let levels = array![76.0, 78.0, 80.0, 82.0];
    let (slope, at_one_khz) =
        calculate_tonal_balance(&frequencies, &levels, 250.0, 2000.0).unwrap();
    assert!((slope - 2.0).abs() < 1e-10);
    assert!((at_one_khz - 80.0).abs() < 1e-10);
}
