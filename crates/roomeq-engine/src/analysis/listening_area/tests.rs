
use super::ListeningArea;
use super::listening_area_interpolator_config::ListeningAreaInterpolatorConfig;
use super::helpers::PHASE_AMBIGUITY_THRESHOLD;
use super::helpers::contains_2d_calibration_hull;

use super::*;

fn make_curve(freq: Vec<f64>, spl: Vec<f64>, phase: Vec<f64>) -> Curve {
    Curve {
        freq: Array1::from_vec(freq),
        spl: Array1::from_vec(spl),
        phase: Some(Array1::from_vec(phase)),
        ..Default::default()
    }
}

// Analytic truth: flat field plus a deep dip localized near (2, 2).
fn field_spl(x: f64, y: f64) -> f64 {
    let d2 = (x - 2.0).powi(2) + (y - 2.0).powi(2);
    80.0 - 24.0 * (-d2 / 0.32).exp()
}

fn field_curve(x: f64, y: f64) -> Curve {
    make_curve(
        vec![40.0, 80.0, 160.0],
        vec![field_spl(x, y); 3],
        vec![0.0, 0.0, 0.0],
    )
}

#[test]
fn next_position_selector_finds_the_unmeasured_dip_region() {
    // Calibration corners/edges away from the dip corner (2, 2):
    // a contiguous patch around the dip is withheld from fitting.
    let calibration = [
        [0.0, 0.0],
        [2.0, 0.0],
        [0.0, 2.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [2.0, 1.0],
        [1.0, 2.0],
        [1.0, 1.0],
    ];
    let build = |extra: &[[f64; 2]]| {
        let positions: Vec<[f64; 2]> = calibration
            .iter()
            .copied()
            .chain(extra.iter().copied())
            .collect();
        let curves = positions.iter().map(|p| field_curve(p[0], p[1])).collect();
        ListeningArea::new(
            positions,
            vec![curves],
            ListeningAreaInterpolatorConfig::default(),
        )
        .unwrap()
    };
    let area = build(&[]);
    let candidates = [[1.5, 0.5], [1.8, 1.8], [0.2, 0.2]];
    let suggestion = area
        .suggest_next_position(&candidates, [0.0, 0.0], [40.0, 160.0], 0.0, 6.0)
        .expect("in-support candidates");
    assert_eq!(suggestion.position, [1.8, 1.8], "{suggestion:?}");

    // Withheld-patch check with the interpolator held fixed: adding
    // the suggested sweep cuts the error at a withheld point inside
    // the patch far more than adding the fixed center sweep does.
    let withheld = [1.9, 1.9];
    let truth = field_spl(withheld[0], withheld[1]);
    let error_after = |extra: [f64; 2]| {
        let extended = build(&[extra]);
        (extended.interpolate_at(withheld)[0].spl[1] - truth).abs()
    };
    let suggested_error = error_after([1.8, 1.8]);
    let fixed_error = error_after([1.0, 1.0]);
    assert!(
        suggested_error < 0.35 * fixed_error,
        "suggested {suggested_error:.3} dB vs fixed {fixed_error:.3} dB"
    );

    // Out-of-support candidates are skipped, never extrapolated to.
    let ranked = area.rank_next_positions(
        &[[4.0, 4.0], [1.0, 1.0]],
        [0.0, 0.0],
        [40.0, 160.0],
        0.0,
        6.0,
    );
    assert_eq!(ranked.len(), 1);
    assert_eq!(ranked[0].position, [1.0, 1.0]);
}

#[test]
fn bounding_box_and_measured_hull_report_different_support() {
    let curve = make_curve(vec![40.0, 80.0], vec![80.0, 80.0], vec![0.0, 0.0]);
    let area = ListeningArea::new(
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        vec![vec![curve; 3]],
        ListeningAreaInterpolatorConfig::default(),
    )
    .unwrap();
    assert!(area.contains([0.9, 0.9]));
    assert!(!area.contains_measured_hull([0.9, 0.9]));
    assert!(area.contains_measured_hull([0.2, 0.2]));
    assert!(area.contains_measured_hull([0.5, 0.5]));
    assert!(!area.contains_measured_hull([f64::NAN, 0.0]));
    assert!(!contains_2d_calibration_hull(&[], [0.0, 0.0]));
    assert!(contains_2d_calibration_hull(&[[0.0, 0.0]], [0.0, 0.0]));
    assert!(!contains_2d_calibration_hull(
        &[[f64::NAN, 0.0]],
        [0.0, 0.0]
    ));
}

#[test]
fn held_out_corner_can_be_wrong_despite_full_phase_agreement() {
    let curve = make_curve(vec![40.0, 80.0], vec![0.0, 0.0], vec![0.0, 0.0]);
    let area = ListeningArea::new(
        vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        vec![vec![curve; 3]],
        ListeningAreaInterpolatorConfig::default(),
    )
    .unwrap();
    // Independent synthetic field: SPL is 10*x*y dB, phase is zero.
    // The unmeasured corner and nearby patch cannot be checked by the
    // unit-phasor resultant, which measures phase agreement only.
    for p in [[1.0, 1.0], [0.9, 0.9], [0.8, 0.9]] {
        let result = area.interpolate_with_evidence(p).unwrap();
        let error = (result.curves[0].spl[0] - 10.0 * p[0] * p[1]).abs();
        assert!(error >= 7.2);
        assert!((result.confidence[0][0] - 1.0).abs() < 1e-12);
        assert!(!area.contains_measured_hull(p));
    }
}

#[test]
fn interpolate_at_calibration_point_returns_calibration_curve() {
    let positions = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let curves: Vec<Curve> = (0..4)
        .map(|k| {
            make_curve(
                vec![100.0, 1000.0],
                vec![80.0 + k as f64, 85.0 + k as f64],
                vec![10.0 * k as f64, 20.0 * k as f64],
            )
        })
        .collect();
    let area: ListeningArea<2> = ListeningArea::new(
        positions.clone(),
        vec![curves.clone()],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("constructible");

    for (k, p) in positions.iter().enumerate() {
        let interp = area.interpolate_at(*p);
        assert_eq!(interp.len(), 1);
        assert!(
            (interp[0].spl[0] - curves[k].spl[0]).abs() < 1e-6,
            "at {:?}: spl[0] expected {}, got {}",
            p,
            curves[k].spl[0],
            interp[0].spl[0]
        );
        assert!(
            (interp[0].spl[1] - curves[k].spl[1]).abs() < 1e-6,
            "at {:?}: spl[1] expected {}, got {}",
            p,
            curves[k].spl[1],
            interp[0].spl[1]
        );
    }
}

#[test]
fn interpolate_midpoint_brackets_calibration_values() {
    // Two calibration points with SPL 70 and 90 at the same freq;
    // midpoint should give a value strictly between them under IDW.
    let positions = vec![[0.0], [1.0]];
    let curves = vec![
        make_curve(vec![100.0, 200.0], vec![70.0, 71.0], vec![0.0, 0.0]),
        make_curve(vec![100.0, 200.0], vec![90.0, 91.0], vec![0.0, 0.0]),
    ];
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let mid = area.interpolate_at([0.5]);
    assert!(mid[0].spl[0] > 70.0 && mid[0].spl[0] < 90.0);
    // With IDW power=2 and equal distance, midpoint is the arithmetic mean.
    assert!((mid[0].spl[0] - 80.0).abs() < 1e-6);
}

#[test]
fn rejects_nonfinite_positions_and_nonpositive_idw_power() {
    let curve = make_curve(vec![100.0, 200.0], vec![80.0, 80.0], vec![0.0, 0.0]);

    let nonfinite_position = ListeningArea::<1>::new(
        vec![[f64::NAN]],
        vec![vec![curve.clone()]],
        ListeningAreaInterpolatorConfig::default(),
    )
    .unwrap_err();
    assert!(
        nonfinite_position
            .to_string()
            .contains("positions must be finite")
    );

    for idw_power in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = ListeningArea::<1>::new(
            vec![[0.0]],
            vec![vec![curve.clone()]],
            ListeningAreaInterpolatorConfig {
                idw_power,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("idw_power must be finite and positive"),
            "unexpected error for idw_power={idw_power}: {error}"
        );
    }
}

#[test]
fn rejects_curves_without_phase() {
    let positions = vec![[0.0]];
    let no_phase = Curve {
        freq: Array1::from_vec(vec![100.0]),
        spl: Array1::from_vec(vec![80.0]),
        phase: None,
        ..Default::default()
    };
    let err = ListeningArea::<1>::new(
        positions,
        vec![vec![no_phase]],
        ListeningAreaInterpolatorConfig::default(),
    )
    .unwrap_err();
    assert!(format!("{err}").contains("phase"));
}

#[test]
fn rejects_curves_with_mismatched_phase_length() {
    let positions = vec![[0.0]];
    let short_phase = Curve {
        freq: Array1::from_vec(vec![100.0, 1_000.0]),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        phase: Some(Array1::from_vec(vec![0.0])),
        ..Default::default()
    };

    let err = ListeningArea::<1>::new(
        positions,
        vec![vec![short_phase]],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect_err("mismatched phase length must be rejected at construction");

    assert!(format!("{err}").contains("freq/phase length mismatch"));
}

#[test]
fn rejects_mismatched_position_count() {
    let positions = vec![[0.0], [1.0]];
    let curves = vec![make_curve(vec![100.0], vec![80.0], vec![0.0])];
    let err = ListeningArea::<1>::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .unwrap_err();
    assert!(format!("{err}").contains("positions"));
}

#[test]
fn bounding_box_matches_extremes() {
    let positions = vec![[-1.0, 2.0], [3.0, -4.0], [0.0, 0.0]];
    let curves: Vec<Curve> = (0..3)
        .map(|_| make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![0.0, 5.0]))
        .collect();
    let area: ListeningArea<2> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let bb = area.bounding_box();
    assert_eq!(bb[0], (-1.0, 3.0));
    assert_eq!(bb[1], (-4.0, 2.0));
}

#[test]
fn phase_interpolation_handles_wraparound() {
    // Two cal points with phases 170° and -170° at the same freq.
    // The shortest arc midpoint should be 180° (or -180°), not 0°.
    let positions = vec![[0.0], [1.0]];
    let curves = vec![
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![170.0, 170.0]),
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![-170.0, -170.0]),
    ];
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let mid = area.interpolate_at([0.5]);
    let p = mid[0].phase.as_ref().unwrap()[0];
    // Should be near ±180°, definitely not near 0°.
    assert!(p.abs() > 170.0, "expected near ±180°, got {}", p);
}

/// Build the P1 probe area under a calibration-point permutation.
///
/// Equal-SPL curves at equal distances from the query `[0, 0]`:
/// positions `[-1,0],[0,1],[1,0]`, phases `0/100/-160` deg (spread
/// >180° in both bins, so the old position-0-referenced unwrap picked
/// > its branch from an arbitrary reference).
fn probe_area(order: &[usize]) -> ListeningArea<2> {
    let positions_all = [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    let phases_all = [0.0_f64, 100.0, -160.0];
    let positions: Vec<[f64; 2]> = order.iter().map(|&k| positions_all[k]).collect();
    let curves: Vec<Curve> = order
        .iter()
        .map(|&k| {
            make_curve(
                vec![100.0, 1000.0],
                vec![80.0, 82.0],
                vec![phases_all[k], phases_all[k] + 20.0],
            )
        })
        .collect();
    ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("probe area must construct")
}

fn probe_phase(area: &ListeningArea<2>) -> [f64; 2] {
    let out = area
        .try_interpolate_at([0.0, 0.0])
        .expect("query [0,0] is in support");
    let phase = out[0].phase.as_ref().expect("phase present");
    [phase[0], phase[1]]
}

#[test]
fn broad_spread_phase_is_permutation_invariant() {
    // Reproduces P1: the old reference-0 unwrap returned -20° in one
    // order and 100° with the first two pairs swapped (120° shift on
    // identical physics). The complex mean must agree for every order.
    let reference = probe_phase(&probe_area(&[0, 1, 2]));
    for order in [
        &[1, 0, 2][..],
        &[2, 1, 0][..],
        &[0, 2, 1][..],
        &[2, 0, 1][..],
    ] {
        let got = probe_phase(&probe_area(order));
        for bin in 0..2 {
            assert!(
                (got[bin] - reference[bin]).abs() < 1e-9,
                "order {order:?} bin {bin}: {} vs {}",
                got[bin],
                reference[bin]
            );
            assert!(got[bin].is_finite(), "non-finite phase for {order:?}");
        }
    }
    // Both bins carry a >180° spread; confidence must still be
    // meaningful (partial agreement, not total cancellation).
    let evidence = probe_area(&[0, 1, 2])
        .interpolate_with_evidence([0.0, 0.0])
        .expect("in support");
    for bin in 0..2 {
        let conf = evidence.confidence[0][bin];
        assert!(
            (0.0..=1.0).contains(&conf) && conf > 1e-6,
            "bin {bin}: unexpected confidence {conf}"
        );
        assert!(
            !evidence.phase_ambiguous[0][bin],
            "bin {bin}: partial agreement must not be flagged ambiguous"
        );
    }
}

#[test]
fn broad_spread_invariance_holds_for_five_point_field() {
    // Five phases spanning the full circle at five 1D positions.
    let positions = [[-2.0], [-1.0], [0.0], [1.0], [2.0]];
    let phases = [0.0_f64, 120.0, -120.0, 45.0, -90.0];
    let build = |order: &[usize]| {
        let ordered_positions: Vec<[f64; 1]> = order.iter().map(|&k| positions[k]).collect();
        let curves: Vec<Curve> = order
            .iter()
            .map(|&k| {
                make_curve(
                    vec![100.0, 200.0],
                    vec![80.0, 81.0],
                    vec![phases[k], phases[k]],
                )
            })
            .collect();
        ListeningArea::new(
            ordered_positions,
            vec![curves],
            ListeningAreaInterpolatorConfig::default(),
        )
        .expect("constructible")
    };
    let reference = build(&[0, 1, 2, 3, 4]).interpolate_at([0.3]);
    let ref_phase = reference[0].phase.as_ref().unwrap().to_vec();
    for order in [&[4, 3, 2, 1, 0][..], &[2, 0, 4, 1, 3][..]] {
        let got = build(order).interpolate_at([0.3]);
        let got_phase = got[0].phase.as_ref().unwrap();
        for (bin, (&g, &r)) in got_phase.iter().zip(ref_phase.iter()).enumerate() {
            assert!(
                (g - r).abs() < 1e-9,
                "order {order:?} bin {bin}: {g} vs {r}"
            );
        }
    }
}

#[test]
fn total_cancellation_flags_phase_ambiguous() {
    // Equal and opposite phasors cancel: the mean angle is arbitrary
    // and must be flagged, while SPL still interpolates.
    let positions = vec![[0.0], [1.0]];
    let curves = vec![
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![0.0, 0.0]),
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![180.0, 180.0]),
    ];
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let evidence = area
        .interpolate_with_evidence([0.5])
        .expect("midpoint is in support");
    for bin in 0..2 {
        assert!(
            evidence.confidence[0][bin] < PHASE_AMBIGUITY_THRESHOLD,
            "bin {bin}: opposing phasors must (near-)cancel, got R={}",
            evidence.confidence[0][bin]
        );
        assert!(
            evidence.phase_ambiguous[0][bin],
            "bin {bin}: cancelled phase must be flagged ambiguous"
        );
    }
    assert!((evidence.curves[0].spl[0] - 80.0).abs() < 1e-9);
}

#[test]
fn identical_calibration_positions_interpolate_cleanly() {
    // Duplicate positions: exact-hit collapse picks one copy, and
    // off-point queries stay finite with weights summing to 1.
    let positions = vec![[0.0], [0.0], [1.0]];
    let curves = vec![
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![10.0, 10.0]),
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![10.0, 10.0]),
        make_curve(vec![100.0, 200.0], vec![90.0, 91.0], vec![20.0, 20.0]),
    ];
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves.clone()],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let at_origin = area.interpolate_at([0.0]);
    assert!((at_origin[0].spl[0] - 80.0).abs() < 1e-9);
    let evidence = area.interpolate_with_evidence([0.5]).expect("in support");
    assert!((evidence.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        evidence.curves[0]
            .spl
            .iter()
            .chain(evidence.curves[0].phase.as_ref().unwrap().iter())
            .all(|v| v.is_finite())
    );
}

#[test]
fn fallible_query_rejects_nonfinite_and_out_of_support() {
    let positions = vec![[0.0], [1.0]];
    let curves = vec![
        make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![0.0, 5.0]),
        make_curve(vec![100.0, 200.0], vec![90.0, 91.0], vec![10.0, 15.0]),
    ];
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");

    assert!(!area.contains([f64::NAN]));
    assert!(!area.contains([2.0]));
    assert!(area.contains([0.5]));
    // Boundary queries are in support (inclusive box).
    assert!(area.contains([0.0]));
    assert!(area.contains([1.0]));

    let nonfinite = area.try_interpolate_at([f64::NAN]).unwrap_err();
    assert!(format!("{nonfinite}").contains("finite"));

    let outside = area.try_interpolate_at([2.0]).unwrap_err();
    assert!(format!("{outside}").contains("support"));

    // In-support evidence: weights sum to 1, confidence in [0, 1].
    let evidence = area.interpolate_with_evidence([0.5]).expect("in support");
    assert!((evidence.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for conf in &evidence.confidence[0] {
        assert!(
            (0.0..=1.0).contains(conf),
            "confidence out of range: {conf}"
        );
    }

    // At a calibration point the evidence collapses exactly with full
    // confidence.
    let at_cal = area
        .interpolate_with_evidence([0.0])
        .expect("calibration point is in support");
    assert_eq!(at_cal.weights, vec![1.0, 0.0]);
    assert!((at_cal.confidence[0][0] - 1.0).abs() < 1e-12);
    assert!(!at_cal.phase_ambiguous[0][0]);

    // Legacy path still extrapolates finitely outside support.
    let extrapolated = area.interpolate_at([2.0]);
    assert!(
        extrapolated[0]
            .spl
            .iter()
            .chain(extrapolated[0].phase.as_ref().unwrap().iter())
            .all(|v| v.is_finite())
    );
}

#[test]
fn new_rejects_nonfinite_curve_values() {
    // Curve::validate contract: non-finite SPL / phase rejected.
    for (spl, phase) in [
        (vec![80.0, f64::NAN], vec![0.0, 0.0]),
        (vec![80.0, 81.0], vec![0.0, f64::INFINITY]),
    ] {
        let bad = make_curve(vec![100.0, 200.0], spl, phase);
        let err = ListeningArea::<1>::new(
            vec![[0.0]],
            vec![vec![bad]],
            ListeningAreaInterpolatorConfig::default(),
        )
        .expect_err("non-finite curve values must be rejected");
        assert!(
            format!("{err}").contains("finite"),
            "unexpected error: {err}"
        );
    }
    // Single-bin curves violate the shared curve contract (≥2 points).
    let single = make_curve(vec![100.0], vec![80.0], vec![0.0]);
    assert!(
        ListeningArea::<1>::new(
            vec![[0.0]],
            vec![vec![single]],
            ListeningAreaInterpolatorConfig::default(),
        )
        .is_err()
    );
    // Invalid ambiguity thresholds rejected like the other config knobs.
    let good = make_curve(vec![100.0, 200.0], vec![80.0, 81.0], vec![0.0, 0.0]);
    for threshold in [f64::NAN, -1.0] {
        let err = ListeningArea::<1>::new(
            vec![[0.0]],
            vec![vec![good.clone()]],
            ListeningAreaInterpolatorConfig {
                ambiguity_threshold: threshold,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{err}").contains("ambiguity_threshold"));
    }
}

/// Hold-out on a smooth spatial field with room-like physics: SPL varies
/// linearly with position and phase advances linearly (pure delay).
/// Symmetric IDW weights recover odd-symmetric fields exactly, so the
/// held-out centre must match to numerical precision with ~1 confidence.
#[test]
fn holdout_recovers_smooth_spatial_field() {
    let freq = vec![100.0, 200.0];
    // Hold out x = 0; train on ±0.5 and ±1.
    let train = [-1.0_f64, -0.5, 0.5, 1.0];
    let positions: Vec<[f64; 1]> = train.map(|x| [x]).to_vec();
    let curves: Vec<Curve> = train
        .iter()
        .map(|&x| {
            make_curve(
                freq.clone(),
                vec![80.0 + 3.0 * x, 82.0],
                vec![20.0 * x, 0.0],
            )
        })
        .collect();
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let evidence = area
        .interpolate_with_evidence([0.0])
        .expect("held-out centre is in support");
    assert!((evidence.curves[0].spl[0] - 80.0).abs() < 1e-9);
    let phase = evidence.curves[0].phase.as_ref().unwrap()[0];
    assert!(phase.abs() < 1e-9, "expected ~0°, got {phase}");
    // ±20° calibration spread at bin 0 gives R ≈ 0.976: high but
    // honestly below 1.
    assert!(evidence.confidence[0][0] > 0.95);
    assert!(!evidence.phase_ambiguous[0][0]);
}

/// Hold-out on a gently curved field (standing-wave-like SPL ripple
/// plus delay-like phase slope) from an asymmetric stencil: error must
/// stay bounded and confidence high.
#[test]
fn holdout_bounds_error_on_curved_spatial_field() {
    let freq = vec![100.0, 200.0];
    let field = |x: f64| (80.0 + 0.5 * (std::f64::consts::PI * x).sin(), 10.0 * x);
    // Asymmetric stencil around the held-out x = 0.5.
    let train = [-1.0_f64, -0.5, 0.0, 1.0];
    let positions: Vec<[f64; 1]> = train.map(|x| [x]).to_vec();
    let curves: Vec<Curve> = train
        .iter()
        .map(|&x| {
            let (spl, phase) = field(x);
            make_curve(freq.clone(), vec![spl, 82.0], vec![phase, 0.0])
        })
        .collect();
    let area: ListeningArea<1> = ListeningArea::new(
        positions,
        vec![curves],
        ListeningAreaInterpolatorConfig::default(),
    )
    .expect("ok");
    let evidence = area
        .interpolate_with_evidence([0.5])
        .expect("held-out point is in support");
    let (true_spl, true_phase) = field(0.5);
    let spl_err = (evidence.curves[0].spl[0] - true_spl).abs();
    assert!(spl_err < 1.0, "SPL hold-out error too large: {spl_err}");
    let got_phase = evidence.curves[0].phase.as_ref().unwrap()[0];
    let mut phase_err = (got_phase - true_phase).abs();
    phase_err -= 360.0 * (phase_err / 360.0).round();
    assert!(
        phase_err.abs() < 3.0,
        "phase hold-out error too large: {phase_err}"
    );
    assert!(evidence.confidence[0][0] > 0.9);
    assert!(!evidence.phase_ambiguous[0][0]);
}
