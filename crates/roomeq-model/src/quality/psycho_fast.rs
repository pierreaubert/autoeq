//! Fast psychoacoustic-principle coverage, section C (quality half).
//!
//! Production entry points under test:
//! - [`crate::quality::acceptance::evaluate_multi_seat_acceptance`] (worst-seat
//!   visibility with nonconstant residuals).
//! - [`crate::quality::acceptance::evaluate_correction_acceptance`] (raw evidence
//!   retains output loss that display normalization hides).

use autoeq_core::Curve;
use ndarray::Array1;
use crate::CorrectionAcceptancePolicy;

use crate::quality::acceptance::{evaluate_correction_acceptance, evaluate_multi_seat_acceptance};

fn log_grid(count: usize) -> Array1<f64> {
    Array1::from(
        (0..count)
            .map(|i| 20.0 * 1_000.0_f64.powf(i as f64 / (count - 1) as f64))
            .collect::<Vec<_>>(),
    )
}

fn flat_curve(level_db: f64, count: usize) -> Curve {
    Curve {
        freq: log_grid(count),
        spl: Array1::from(vec![level_db; count]),
        ..Default::default()
    }
}

fn shaped_curve(levels: &[f64]) -> Curve {
    Curve {
        freq: log_grid(levels.len()),
        spl: Array1::from(levels.to_vec()),
        ..Default::default()
    }
}

/// C02: nonconstant residuals whose mean improves while one guarded seat
/// worsens. The gate names the degraded seat and withholds acceptance; the
/// mean improvement must not hide it.
#[test]
fn psycho_fast_c02_worst_seat_named_not_averaged() {
    let target = flat_curve(70.0, 64);
    // Seat 0 improves, seat 1 improves less, seat 2 regresses across the
    // band with a shaped (nonconstant) residual so no normalization can
    // erase the planted regression.
    let pre = vec![
        shaped_curve(&[72.0; 64]),
        shaped_curve(&[71.0; 64]),
        shaped_curve(&{
            let mut levels = vec![70.5; 64];
            for (i, level) in levels.iter_mut().enumerate() {
                *level += 0.4 * ((i as f64) / 8.0).sin();
            }
            levels
        }),
    ];
    let post = vec![
        shaped_curve(&[70.2; 64]),
        shaped_curve(&[70.4; 64]),
        shaped_curve(&{
            let mut levels = vec![71.6; 64];
            for (i, level) in levels.iter_mut().enumerate() {
                *level += 0.6 * ((i as f64) / 6.0).cos();
            }
            levels
        }),
    ];
    let acceptance =
        evaluate_multi_seat_acceptance(&pre, &post, &[], &[], &target).expect("aligned grids");
    assert_eq!(acceptance.training.seats.len(), 3);
    assert_eq!(acceptance.training.worst_seat_index, Some(2));
    let worst = acceptance
        .training
        .worst_position_improvement_db
        .expect("worst improvement reported");
    assert!(worst < 0.0, "degraded seat must read negative, got {worst}");
    let mean: f64 = acceptance
        .training
        .seats
        .iter()
        .map(|seat| seat.improvement_db.unwrap_or(0.0))
        .sum::<f64>()
        / 3.0;
    assert!(
        mean > worst,
        "mean {mean} must not stand in for worst {worst}"
    );
    assert!(
        !acceptance.training.accepted(),
        "a regressed seat withholds partition acceptance"
    );
}

/// C03: a candidate that loses 6 dB of useful output is rejected on raw
/// evidence, while the display-normalized copy looks clean. Normalization
/// must never launder output loss through acceptance.
#[test]
fn psycho_fast_c03_normalization_cannot_hide_output_loss() {
    let target = flat_curve(70.0, 64);
    let pre = flat_curve(70.0, 64);
    let post_raw = flat_curve(64.0, 64);
    let raw = evaluate_correction_acceptance(
        &pre,
        &post_raw,
        &target,
        None,
        CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .expect("aligned grids");
    assert!(!raw.accepted, "6 dB loss must not pass");
    assert!(
        raw.violations
            .iter()
            .any(|violation| violation.contains("regressed")),
        "violation must name the regression: {:?}",
        raw.violations
    );

    let mut display_levels = post_raw.spl.to_vec();
    for level in &mut display_levels {
        *level += 6.0;
    }
    let post_display = Curve {
        freq: log_grid(64),
        spl: Array1::from(display_levels),
        ..Default::default()
    };
    let display = evaluate_correction_acceptance(
        &pre,
        &post_display,
        &target,
        None,
        CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .expect("aligned grids");
    assert!(
        display.accepted,
        "normalized view passes shape checks, proving the raw loss is what the gate caught"
    );
    assert!(
        (raw.metrics.pre_target_weighted_rms_db - display.metrics.pre_target_weighted_rms_db).abs()
            <= 1e-9
    );
    assert!(
        raw.metrics.post_target_weighted_rms_db - display.metrics.post_target_weighted_rms_db > 5.0,
        "raw and display post metrics must diverge by the hidden loss"
    );
}
