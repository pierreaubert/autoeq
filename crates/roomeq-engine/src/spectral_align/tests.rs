use super::compute::compute_spectral_alignment;
use crate::Curve;
use std::collections::HashMap;

mod helpers;
mod make;

use helpers::SAMPLE_RATE;
use make::make_curve;

#[test]
fn target_reference_does_not_require_full_band_subwoofer_measurement() {
    let curve = Curve {
        freq: ndarray::array![20.0, 40.0, 80.0, 120.0, 160.0, 250.0],
        spl: ndarray::Array1::from_elem(6, 80.0),
        ..Curve::default()
    };
    let target = Curve {
        freq: curve.freq.clone(),
        spl: ndarray::Array1::zeros(6),
        ..Curve::default()
    };
    let reference = super::measured_target_reference(&curve, &target).unwrap();
    assert!((reference - 80.0).abs() < 1e-9);
}

#[test]
fn target_reference_ignores_bass_excess_and_treble_rolloff_outside_calibration_band() {
    let curve = make_curve(|frequency| {
        if frequency < 200.0 {
            90.0
        } else if frequency > 4_000.0 {
            60.0
        } else {
            80.0
        }
    });
    let target = Curve {
        freq: curve.freq.clone(),
        spl: ndarray::Array1::zeros(curve.freq.len()),
        ..Curve::default()
    };
    let reference = super::measured_target_reference(&curve, &target).unwrap();
    assert!(
        (reference - 80.0).abs() < 1e-9,
        "reference was pulled to {reference} dB"
    );
}

#[test]
fn bass_only_alignment_uses_upper_level_not_bass_shelf_intercept() {
    let mut curves = HashMap::new();
    // Different modal responses below 200 Hz, identical upper-band shape.
    // Include the actual pre-alignment main trims from the paired-sub report.
    curves.insert(
        "L".to_string(),
        make_curve(|f| {
            80.0 - 0.8999688409227122 - 8.0 * (f / 20.0).log10() / 3.0
                + if f < 200.0 {
                    12.0 * (f / 20.0).ln().sin()
                } else {
                    0.0
                }
        }),
    );
    curves.insert(
        "R".to_string(),
        make_curve(|f| {
            86.0 - 8.0 * (f / 20.0).log10() / 3.0
                + if f < 200.0 {
                    -9.0 * (f / 20.0).ln().sin()
                } else {
                    0.0
                }
        }),
    );
    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 200.0);
    for result in results.values() {
        assert_eq!(result.lowshelf_gain_db, 0.0);
        assert_eq!(result.highshelf_gain_db, 0.0);
        assert!(result.flat_gain_db.abs() < 4.0);
    }
    let l = &results["L"];
    let r = &results["R"];
    assert!((-0.8999688409227122 + l.flat_gain_db - 6.0 - r.flat_gain_db).abs() < 0.05);
}

#[test]
fn upper_target_reference_preserves_bass_to_treble_target_relationship() {
    let target = make_curve(|f| -8.0 * (f / 20.0).log10() / 3.0);
    let measured =
        make_curve(|f| 80.0 - 8.0 * (f / 20.0).log10() / 3.0 + if f < 190.0 { 10.0 } else { 0.0 });
    let reference = super::compute::upper_band_target_reference(&measured, &target, 200.0).unwrap();
    assert!((reference - 80.0).abs() < 1e-9);
    // The bass excess remains a 10 dB correction demand, not a new zero.
    assert!((measured.spl[0] - reference - target.spl[0] - 10.0).abs() < 1e-9);
}

#[test]
fn test_flat_offset() {
    // L is 2 dB above flat, R is 0 dB. Reference = 1 dB.
    // Expected: L gets -1 dB flat, R gets +1 dB flat, shelves ≈ 0.
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 2.0));
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    let l = &results["L"];
    let r = &results["R"];

    // Shelves should be near zero
    assert!(
        l.lowshelf_gain_db.abs() < 0.3,
        "L lowshelf should be ~0, got {}",
        l.lowshelf_gain_db
    );
    assert!(
        l.highshelf_gain_db.abs() < 0.3,
        "L highshelf should be ~0, got {}",
        l.highshelf_gain_db
    );
    assert!(
        r.lowshelf_gain_db.abs() < 0.3,
        "R lowshelf should be ~0, got {}",
        r.lowshelf_gain_db
    );
    assert!(
        r.highshelf_gain_db.abs() < 0.3,
        "R highshelf should be ~0, got {}",
        r.highshelf_gain_db
    );

    // Flat gains should be opposite and sum to 0 (after renormalization)
    assert!(
        (l.flat_gain_db + r.flat_gain_db).abs() < 0.01,
        "flat gains should sum to 0"
    );
    // L should get negative correction, R positive
    assert!(
        l.flat_gain_db < -0.5,
        "L flat should be negative, got {}",
        l.flat_gain_db
    );
    assert!(
        r.flat_gain_db > 0.5,
        "R flat should be positive, got {}",
        r.flat_gain_db
    );
}

// ---------------------------------------------------------------------------
// compute_spectral_alignment edge-case tests
// ---------------------------------------------------------------------------

