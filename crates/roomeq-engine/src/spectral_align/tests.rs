use super::channel_matching_correction_profile::ChannelMatchingCorrectionProfile;
use super::channel_matching_correction_profile::correct_inter_channel_deviation_with_profile;
use super::compute::compute_inter_channel_deviation;
use super::compute::compute_spectral_alignment;
use super::compute::compute_target_alignment;
use super::consts::MAX_FLAT_GAIN_DB;
use super::consts::MAX_SHELF_GAIN_DB;
use super::consts::MIN_CORRECTION_DB;
use super::types::ChannelMatchingResult;
use crate::Curve;
use std::collections::HashMap;

mod make;
mod helpers;

use make::make_curve;
use make::make_narrow_curve;
use helpers::SAMPLE_RATE;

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

/// Correct inter-channel deviations by adding targeted PEQ filters.
///
/// For each channel, finds the N largest deviations from the group average
/// and adds parametric EQ filters to reduce them. Filters are designed as
/// corrections (if channel is above average → cut, if below → boost).
///
/// Returns one `ChannelMatchingResult` per channel (empty filters if no correction needed).
#[cfg(test)]
fn correct_inter_channel_deviation(
    final_curves: &HashMap<String, crate::Curve>,
    f3_hz: f64,
    max_filters: usize,
    sample_rate: f64,
) -> Vec<ChannelMatchingResult> {
    correct_inter_channel_deviation_with_profile(
        final_curves,
        f3_hz,
        max_filters,
        sample_rate,
        ChannelMatchingCorrectionProfile::default(),
    )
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

#[test]
fn test_bass_tilt() {
    // L has 3 dB extra bass (low frequencies boosted), R is flat.
    // This should produce a lowshelf correction on L.
    let mut curves = HashMap::new();
    // L: +3 dB below 200 Hz, tapering to 0 above
    curves.insert(
        "L".to_string(),
        make_curve(|f| if f < 200.0 { 3.0 } else { 0.0 }),
    );
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    let l = &results["L"];
    // L should have negative lowshelf correction (cut bass to match reference)
    assert!(
        l.lowshelf_gain_db < -0.3,
        "L should need LS cut, got {}",
        l.lowshelf_gain_db
    );
    // Highshelf should be small
    assert!(
        l.highshelf_gain_db.abs() < 1.5,
        "L HS should be small, got {}",
        l.highshelf_gain_db
    );
}

#[test]
fn test_treble_tilt() {
    // L has 3 dB extra treble, R is flat.
    let mut curves = HashMap::new();
    curves.insert(
        "L".to_string(),
        make_curve(|f| if f > 4000.0 { 3.0 } else { 0.0 }),
    );
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    let l = &results["L"];
    // L should have negative highshelf correction (cut treble)
    assert!(
        l.highshelf_gain_db < -0.3,
        "L should need HS cut, got {}",
        l.highshelf_gain_db
    );
    // Lowshelf should be small relative to highshelf
    assert!(
        l.lowshelf_gain_db.abs() < l.highshelf_gain_db.abs(),
        "LS ({}) should be smaller than HS ({})",
        l.lowshelf_gain_db,
        l.highshelf_gain_db
    );
}

#[test]
fn test_clamping() {
    // L is 20 dB above R — shelves should be clamped to ±6 dB
    let mut curves = HashMap::new();
    curves.insert(
        "L".to_string(),
        make_curve(|f| if f < 200.0 { 20.0 } else { 0.0 }),
    );
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    for result in results.values() {
        assert!(
            result.lowshelf_gain_db.abs() <= MAX_SHELF_GAIN_DB + 0.01,
            "LS gain {} exceeds max ±{}",
            result.lowshelf_gain_db,
            MAX_SHELF_GAIN_DB
        );
        assert!(
            result.highshelf_gain_db.abs() <= MAX_SHELF_GAIN_DB + 0.01,
            "HS gain {} exceeds max ±{}",
            result.highshelf_gain_db,
            MAX_SHELF_GAIN_DB
        );
    }
}

#[test]
fn test_flat_gain_saturation_does_not_pull_unsaturated_channels() {
    // L sits 30 dB above C/R, so LS would solve flat_gain ≈ -20 for L
    // and ≈ +10 for C/R. The OLD broken pipeline (clamp first, then
    // mean-center) produced two regressions:
    //   1. L's reported gain leaked past the safety limit at ≈ -14.7 dB
    //      because the mean-shift moved an already-clamped value.
    //   2. Untouched C/R were dragged from their LS solution at +10 to
    //      ≈ +7.3 dB even though their LS fit was well within range.
    // The fix mean-centers first and clamps once, leaving C/R alone.
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 30.0));
    curves.insert("C".to_string(), make_curve(|_| 0.0));
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    let l = results["L"].flat_gain_db;
    assert!(
        l.abs() <= MAX_FLAT_GAIN_DB + 0.01,
        "L flat_gain {l:.3} dB must respect ±{MAX_FLAT_GAIN_DB} dB"
    );
    assert!(
        (l + MAX_FLAT_GAIN_DB).abs() < 0.5,
        "L should saturate near -{MAX_FLAT_GAIN_DB} dB, got {l:.3} dB"
    );

    // Untouched channels must keep their LS-derived gain (+10 dB)
    // within ~1 dB; the old broken flow would land near +7.3 dB.
    for ch in ["C", "R"] {
        let g = results[ch].flat_gain_db;
        assert!(
            (9.0..=MAX_FLAT_GAIN_DB + 0.01).contains(&g),
            "{ch} flat_gain {g:.3} dB should stay near LS value (+10 dB); \
                 saturating L must not pull unsaturated channels"
        );
    }
}

#[test]
fn test_single_channel() {
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);
    assert!(
        results.is_empty(),
        "Single channel should produce no alignment"
    );
}

#[test]
fn test_spectral_alignment_interpolates_mismatched_frequency_grids() {
    // The same log-linear acoustic shape on two different native grids.
    // Constant curves cannot distinguish interpolation from indexing by row.
    let shape = |f: f64| 6.0 * (f / 1000.0).log2();
    let left = make_curve(shape);
    let mut right = left.clone();
    let low = right.freq[0].ln();
    let span = right.freq[right.freq.len() - 1].ln() - low;
    for (frequency, level) in right.freq.iter_mut().zip(right.spl.iter_mut()) {
        let t = (frequency.ln() - low) / span;
        let warped = t + 0.08 * (std::f64::consts::PI * t).sin();
        *frequency = (low + span * warped).exp();
        *level = shape(*frequency) + 1.0;
    }

    let curves = HashMap::from([
        ("L".to_string(), left.clone()),
        ("R".to_string(), right.clone()),
    ]);

    let alignment = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);
    assert_eq!(alignment.len(), 2);
    let icd = compute_inter_channel_deviation(&curves, 50.0);
    assert_eq!(icd.deviation_per_freq.len(), left.freq.len());
    assert!(
        icd.deviation_per_freq
            .iter()
            .all(|point| point.1.is_finite())
    );
    assert!(
        icd.passband_rms_db < 1e-8,
        "same acoustic shape diverged: {icd:?}"
    );
    assert!(
        icd.midrange_peak_db < 1e-8,
        "grid interpolation introduced a peak: {icd:?}"
    );
    let corrections = correct_inter_channel_deviation(&curves, 50.0, 4, SAMPLE_RATE);
    assert_eq!(corrections.len(), 2);
}

#[test]
fn channel_matching_correction_profile_sanitizes_negative_and_swapped_fields() {
    let bad = ChannelMatchingCorrectionProfile {
        peak_tolerance_db: -1.5,
        correction_weight: -0.5,
        min_freq_hz: 5_000.0,
        max_freq_hz: 100.0,
        max_q: 8.0,
    };
    let s = bad.sanitized();
    assert_eq!(s.peak_tolerance_db, 0.0);
    assert_eq!(s.correction_weight, 0.0);
    assert_eq!(s.min_freq_hz, 100.0);
    assert_eq!(s.max_freq_hz, 5_000.0);
    assert_eq!(s.max_q, 8.0);
}

#[test]
fn channel_matching_default_profile_keeps_filters_broad() {
    let mut curves = HashMap::new();
    curves.insert(
        "L".to_string(),
        make_curve(|f| {
            if (f / 1_000.0).ln().abs() < 0.12 {
                10.0
            } else {
                0.0
            }
        }),
    );
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = correct_inter_channel_deviation_with_profile(
        &curves,
        50.0,
        4,
        SAMPLE_RATE,
        ChannelMatchingCorrectionProfile::default(),
    );
    let filters: Vec<_> = results
        .iter()
        .flat_map(|result| result.filters.iter())
        .collect();
    assert!(
        !filters.is_empty(),
        "narrow deviation should nominate a filter"
    );
    assert!(filters.iter().all(|filter| filter.q <= 1.0 + 1e-9));
}

#[test]
fn channel_matching_correction_profile_replaces_nonfinite_with_zero() {
    let bad = ChannelMatchingCorrectionProfile {
        peak_tolerance_db: f64::NAN,
        correction_weight: f64::INFINITY,
        min_freq_hz: f64::NEG_INFINITY,
        max_freq_hz: f64::NAN,
        max_q: f64::NAN,
    };
    let s = bad.sanitized();
    assert_eq!(s.peak_tolerance_db, 0.0);
    assert_eq!(s.correction_weight, 0.0);
    assert_eq!(s.min_freq_hz, 0.0);
    assert_eq!(s.max_freq_hz, 0.0);
    assert_eq!(s.max_q, 0.5);
    assert!(s.matching_band(50.0).0.is_finite());
    assert!(s.matching_band(50.0).1.is_finite());
}

#[test]
fn correct_inter_channel_deviation_with_profile_does_not_panic_on_bad_profile() {
    // Two flat-but-offset channels so there is a real deviation to correct.
    let mut curves = HashMap::new();
    curves.insert(
        "L".to_string(),
        make_curve(|f| {
            if (200.0..=4000.0).contains(&f) {
                90.0
            } else {
                80.0
            }
        }),
    );
    curves.insert(
        "R".to_string(),
        make_curve(|f| {
            if (200.0..=4000.0).contains(&f) {
                95.0
            } else {
                80.0
            }
        }),
    );

    let bad = ChannelMatchingCorrectionProfile {
        peak_tolerance_db: f64::NAN,
        correction_weight: -1.0,
        min_freq_hz: 5_000.0,
        max_freq_hz: 100.0,
        max_q: 8.0,
    };
    // Must not panic even with malformed profile fields.
    let results = correct_inter_channel_deviation_with_profile(&curves, 50.0, 4, SAMPLE_RATE, bad);
    // Sanitized profile has zero correction_weight, so every gain is zero
    // and every filter is filtered out by MIN_CORRECTION_DB.
    for result in &results {
        for filter in &result.filters {
            assert!(
                filter.db_gain.abs() < MIN_CORRECTION_DB,
                "sanitized zero-weight profile must produce no real corrections; got {}",
                filter.db_gain
            );
        }
    }
}

#[test]
fn test_three_channels() {
    // Three channels: L boosted bass, C flat, R boosted treble
    let mut curves = HashMap::new();
    curves.insert(
        "L".to_string(),
        make_curve(|f| if f < 200.0 { 2.0 } else { 0.0 }),
    );
    curves.insert("C".to_string(), make_curve(|_| 0.0));
    curves.insert(
        "R".to_string(),
        make_curve(|f| if f > 4000.0 { 2.0 } else { 0.0 }),
    );

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    assert_eq!(results.len(), 3);
    // Sum of flat gains should be ~0 after renormalization
    let flat_sum: f64 = results.values().map(|r| r.flat_gain_db).sum();
    assert!(
        flat_sum.abs() < 0.1,
        "flat gains should sum to ~0, got {}",
        flat_sum
    );
}

#[test]
fn test_narrow_band_no_divergence() {
    // Narrow frequency range 100-400 Hz: lowshelf (200 Hz) and flat basis
    // become nearly collinear. The old Gauss-Newton solver diverged here
    // with flat_gain exploding to ±60+ dB. LM damping prevents this.
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_narrow_curve(|_| -30.0, 100.0, 400.0));
    curves.insert("R".to_string(), make_narrow_curve(|_| -32.0, 100.0, 400.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 100.0, 400.0);

    for (name, r) in &results {
        assert!(
            r.flat_gain_db.abs() <= MAX_FLAT_GAIN_DB + 0.01,
            "Channel '{}' flat_gain {:.2} dB exceeds ±{} dB",
            name,
            r.flat_gain_db,
            MAX_FLAT_GAIN_DB
        );
        assert!(
            r.flat_gain_db.is_finite(),
            "Channel '{}' flat_gain is not finite",
            name
        );
        assert!(
            r.lowshelf_gain_db.is_finite(),
            "Channel '{}' lowshelf_gain is not finite",
            name
        );
        assert!(
            r.highshelf_gain_db.is_finite(),
            "Channel '{}' highshelf_gain is not finite",
            name
        );
    }
}

#[test]
fn test_identical_channels_zero_correction() {
    // Two identical channels should produce zero corrections
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 0.0));
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);

    for (name, r) in &results {
        assert!(
            r.flat_gain_db.abs() < MIN_CORRECTION_DB,
            "Channel '{}' flat_gain should be ~0, got {:.4}",
            name,
            r.flat_gain_db
        );
        assert!(
            r.lowshelf_gain_db.abs() < MIN_CORRECTION_DB,
            "Channel '{}' lowshelf should be ~0, got {:.4}",
            name,
            r.lowshelf_gain_db
        );
        assert!(
            r.highshelf_gain_db.abs() < MIN_CORRECTION_DB,
            "Channel '{}' highshelf should be ~0, got {:.4}",
            name,
            r.highshelf_gain_db
        );
    }
}

/// Regression test: broadband target matching must not produce large corrections
/// when the measurement is level-shifted relative to the target.
///
/// Before the fix, `compute_target_alignment` compared a measurement at +5dB mean
/// against a 0dB-centered target, producing a catastrophic -5dB flat_gain that
/// cascaded into +20dB EQ boosts. The caller must level-align the target to the
/// measurement's mean before calling this function.
#[test]
fn test_target_alignment_level_offset_must_not_cause_large_correction() {
    // Simulate a measurement at ~5 dB mean (typical room measurement)
    let measurement = make_curve(|_| 5.0);
    // Target: level-aligned to measurement mean (5.0) + small tilt (-0.8 dB/oct)
    let target = make_curve(|f| 5.0 + (-0.8) * (f / 1000.0).log2());

    let result = compute_target_alignment(&measurement, &target, 20.0, 20000.0, SAMPLE_RATE);

    // With a level-aligned target, the flat gain should be small (only tilt mismatch)
    if let Some(r) = &result {
        assert!(
            r.flat_gain_db.abs() < 3.0,
            "flat_gain should be small when target is level-aligned, got {:.2}dB",
            r.flat_gain_db
        );
    }

    // Now test the BAD case: target NOT level-aligned (centered at 0dB).
    // This is what caused the catastrophic bug. The correction should be large.
    let bad_target = make_curve(|f| (-0.8) * (f / 1000.0).log2());
    let bad_result =
        compute_target_alignment(&measurement, &bad_target, 20.0, 20000.0, SAMPLE_RATE);

    if let Some(r) = &bad_result {
        // The flat_gain will be clamped to MAX_FLAT_GAIN_DB, but it's still large
        assert!(
            r.flat_gain_db.abs() > 3.0,
            "un-aligned target should produce large flat_gain, got {:.2}dB",
            r.flat_gain_db
        );
    }
}

/// Test that target alignment with a flat measurement and flat target at same level
/// produces negligible corrections.
#[test]
fn test_target_alignment_same_level_flat() {
    let mean_level = 7.0; // arbitrary absolute SPL
    let measurement = make_curve(|_| mean_level);
    let target = make_curve(|_| mean_level);

    let result = compute_target_alignment(&measurement, &target, 20.0, 20000.0, SAMPLE_RATE);

    // Should be None (negligible corrections) or have very small values
    if let Some(r) = &result {
        assert!(
            r.flat_gain_db.abs() < MIN_CORRECTION_DB,
            "flat_gain should be negligible, got {:.4}dB",
            r.flat_gain_db
        );
        assert!(
            r.lowshelf_gain_db.abs() < MIN_CORRECTION_DB,
            "lowshelf should be negligible, got {:.4}dB",
            r.lowshelf_gain_db
        );
        assert!(
            r.highshelf_gain_db.abs() < MIN_CORRECTION_DB,
            "highshelf should be negligible, got {:.4}dB",
            r.highshelf_gain_db
        );
    }
}

/// Test that target alignment with tilt produces shelf corrections, not flat gain.
#[test]
fn test_target_alignment_tilt_produces_shelf_not_flat() {
    let mean_level = 5.0;
    // Flat measurement
    let measurement = make_curve(|_| mean_level);
    // Tilted target at same mean level
    let target = make_curve(|f| mean_level + (-0.8) * (f / 1000.0).log2());

    let result = compute_target_alignment(&measurement, &target, 20.0, 20000.0, SAMPLE_RATE);

    if let Some(r) = result {
        // Should have shelf corrections (the tilt shape) but small flat gain
        assert!(
            r.flat_gain_db.abs() < 2.0,
            "flat_gain should be small for pure tilt, got {:.2}dB",
            r.flat_gain_db
        );
        // At least one shelf should be non-trivial to correct the tilt
        let has_shelf = r.lowshelf_gain_db.abs() > MIN_CORRECTION_DB
            || r.highshelf_gain_db.abs() > MIN_CORRECTION_DB;
        assert!(has_shelf, "tilt should produce shelf corrections");
    }
}

/// Regression test: broadband target matching must use a FLAT target
/// (at the measurement's mean level), NOT a tilted target.
///
/// If the target includes the tilt, the broadband shelves push the measurement
/// toward the tilt, and then the EQ optimizer subtracts the tilt again — double-
/// applying it. The correct pattern is:
///   broadband target = flat at mean_spl  (only corrects broadband shape)
///   EQ optimizer target = measurement - tilt_curve  (handles tilt)
///
/// With a tilted target, the broadband shelves add the tilt shape.
/// Then `optimization_curve = curve_for_optim - tilt_curve` subtracts it
/// again, but the shelf approximation doesn't perfectly cancel, leaving
/// artifacts that the EQ fights against. We verify the flat target
/// does NOT include tilt-shaped shelves.
#[test]
fn test_broadband_must_use_flat_target_not_tilted() {
    // Flat measurement at uniform level
    let measurement = make_curve(|_| 5.0);

    // CORRECT: flat target at measurement level → negligible corrections
    let flat_target = make_curve(|_| 5.0);
    let flat_result =
        compute_target_alignment(&measurement, &flat_target, 20.0, 20000.0, SAMPLE_RATE);

    // BAD: tilted target → shelves try to impose the tilt shape
    let tilted_target = make_curve(|f| 5.0 + (-0.8) * (f / 1000.0).log2());
    let tilted_result =
        compute_target_alignment(&measurement, &tilted_target, 20.0, 20000.0, SAMPLE_RATE);

    // With flat measurement + flat target: corrections should be negligible
    let flat_total = flat_result
        .as_ref()
        .map(|r| r.flat_gain_db.abs() + r.lowshelf_gain_db.abs() + r.highshelf_gain_db.abs())
        .unwrap_or(0.0);
    assert!(
        flat_total < 1.0,
        "flat measurement + flat target should need negligible correction, got {:.2}dB",
        flat_total
    );

    // With flat measurement + tilted target: shelves must be non-trivial
    // (the alignment tries to impose a tilt that doesn't exist in the data)
    if let Some(r) = &tilted_result {
        let tilted_total =
            r.flat_gain_db.abs() + r.lowshelf_gain_db.abs() + r.highshelf_gain_db.abs();
        assert!(
            tilted_total > 1.0,
            "flat measurement + tilted target should produce shelf corrections, got {:.2}dB",
            tilted_total
        );
    }
}

/// Test that broadband alignment only produces low-Q (gentle) corrections.
/// The shelf filters have fixed frequencies (200Hz, 4000Hz) and the
/// gains are clamped to MAX_SHELF_GAIN_DB (6dB). This ensures the
/// broadband stage never produces aggressive narrow corrections.
#[test]
fn test_broadband_corrections_are_gentle() {
    // Measurement with a 10dB peak at 300Hz (aggressive room mode)
    let measurement = make_curve(|f| {
        let peak = 10.0 * (-((f.log2() - 300.0_f64.log2()).powi(2)) / 0.5).exp();
        5.0 + peak
    });
    let target = make_curve(|_| 5.0);

    let result = compute_target_alignment(&measurement, &target, 20.0, 20000.0, SAMPLE_RATE);

    if let Some(r) = result {
        // Shelf gains must be within the clamped limits
        assert!(
            r.lowshelf_gain_db.abs() <= MAX_SHELF_GAIN_DB + 0.01,
            "lowshelf {:.2}dB exceeds limit {:.1}dB",
            r.lowshelf_gain_db,
            MAX_SHELF_GAIN_DB
        );
        assert!(
            r.highshelf_gain_db.abs() <= MAX_SHELF_GAIN_DB + 0.01,
            "highshelf {:.2}dB exceeds limit {:.1}dB",
            r.highshelf_gain_db,
            MAX_SHELF_GAIN_DB
        );
        assert!(
            r.flat_gain_db.abs() <= MAX_FLAT_GAIN_DB + 0.01,
            "flat_gain {:.2}dB exceeds limit {:.1}dB",
            r.flat_gain_db,
            MAX_FLAT_GAIN_DB
        );
    }
}

// ---------------------------------------------------------------------------
// compute_spectral_alignment edge-case tests
// ---------------------------------------------------------------------------

#[test]
fn spectral_alignment_empty_map_returns_empty() {
    let curves: HashMap<String, Curve> = HashMap::new();
    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);
    assert!(
        results.is_empty(),
        "empty input should produce empty output"
    );
}

#[test]
fn spectral_alignment_single_channel_returns_empty() {
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 0.0));
    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);
    assert!(
        results.is_empty(),
        "single channel should produce no alignment"
    );
}

#[test]
fn spectral_alignment_narrow_freq_range_less_than_3_points() {
    // All curves are flat but the analysis range contains < 3 active points
    let mut curves = HashMap::new();
    curves.insert("L".to_string(), make_curve(|_| 2.0));
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    // Pick a range so narrow it catches fewer than 3 points
    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 19990.0, 20000.0);
    assert!(
        results.is_empty(),
        "< 3 active points should yield empty result"
    );
}

#[test]
fn spectral_alignment_respects_min_max_freq() {
    let mut curves = HashMap::new();
    // L boosted only below 200 Hz, R flat everywhere
    curves.insert(
        "L".to_string(),
        make_curve(|f| if f < 200.0 { 6.0 } else { 0.0 }),
    );
    curves.insert("R".to_string(), make_curve(|_| 0.0));

    // Limit range to high freqs only — no bass difference visible
    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 1000.0, 20000.0);
    for r in results.values() {
        assert!(
            r.lowshelf_gain_db.abs() < 0.5,
            "HS-only range should see no LS correction, got {:.2}",
            r.lowshelf_gain_db
        );
        assert!(
            r.flat_gain_db.abs() < MIN_CORRECTION_DB,
            "flat_gain should be negligible in HS-only range, got {:.2}",
            r.flat_gain_db
        );
    }
}

#[test]
fn spectral_alignment_many_channels_renormalizes() {
    // 5 channels: 4 flat, 1 with +10 dB bass boost
    let mut curves = HashMap::new();
    curves.insert("FL".to_string(), make_curve(|_| 0.0));
    curves.insert("FR".to_string(), make_curve(|_| 0.0));
    curves.insert("C".to_string(), make_curve(|_| 0.0));
    curves.insert("SL".to_string(), make_curve(|_| 0.0));
    curves.insert(
        "SR".to_string(),
        make_curve(|f| if f < 200.0 { 10.0 } else { 0.0 }),
    );

    let results = compute_spectral_alignment(&curves, SAMPLE_RATE, 20.0, 20000.0);
    assert_eq!(results.len(), 5);

    // Mean flat gain across all channels should be ~0 after renormalization
    let mean_flat: f64 = results.values().map(|r| r.flat_gain_db).sum::<f64>() / 5.0;
    assert!(
        mean_flat.abs() < 0.1,
        "mean flat_gain should be ~0 after renormalization, got {:.4}",
        mean_flat
    );

    // The boosted channel should get a negative LS correction
    let sr = &results["SR"];
    assert!(
        sr.lowshelf_gain_db < -1.0,
        "SR should need LS cut, got {:.2}",
        sr.lowshelf_gain_db
    );
}
