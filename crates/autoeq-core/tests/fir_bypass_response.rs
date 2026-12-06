// Rust guideline compliant 2026-10-09

use autoeq_core::response::{compute_fir_complex_response, try_compute_fir_complex_response};
use ndarray::array;
use num_complex::Complex64;

#[test]
fn empty_fir_matches_playback_bypass_and_checked_api_rejects_it() {
    let frequencies = array![20.0, 1000.0, 20_000.0];
    let response = compute_fir_complex_response(&[], &frequencies, 48_000.0);
    assert_eq!(response, vec![Complex64::new(1.0, 0.0); frequencies.len()]);
    assert!(try_compute_fir_complex_response(&[], &frequencies, 48_000.0).is_err());
}
