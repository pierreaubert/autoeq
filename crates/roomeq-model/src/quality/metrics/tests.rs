
use super::acceptance_report::evaluate_oracle;
use super::acceptance_thresholds::AcceptanceThresholds;
use super::aggregation_order::AggregationOrder;
use super::aggregation_order::aggregate_seat_bin;
use super::consts::ORACLE_FREQUENCY_MEASURE_VERSION;
use super::helpers::bootstrap_mean_ci95;
use super::helpers::percentile;
use super::helpers::same_frequency_grid;
use super::types::SeatScore;
use super::worst::worst_supported_seat;
use crate::quality::CandidateTransfer;
use crate::quality::ImpulseEvidence;
use crate::quality::ProhibitedBehavior;
use num_complex::Complex64;

use crate::quality::{identity_oracle, log_frequency_grid};
use ndarray::Array1;

fn permissive_thresholds() -> AcceptanceThresholds {
    AcceptanceThresholds {
        max_weighted_rms_db: 100.0,
        max_p95_residual_db: 100.0,
        max_worst_residual_db: 100.0,
        max_correction_energy_db2: 10_000.0,
        max_group_delay_residual_rms_ms: 100.0,
    }
}

#[test]
fn weighted_rms_uses_normalized_log_frequency_weights() {
    let oracle = identity_oracle(Array1::from(vec![100.0, 200.0, 400.0, 800.0]));
    let residual_db = [0.0, 1.0, 2.0, 3.0];
    let candidate = residual_db
        .iter()
        .map(|value| Complex64::new(10.0_f64.powf(*value / 20.0), 0.0))
        .collect::<Vec<_>>();
    let report = evaluate_oracle(
        &oracle,
        CandidateTransfer {
            transfer: &candidate,
            impulse: None,
        },
        &permissive_thresholds(),
    )
    .expect("oracle report");
    let expected = (19.0_f64 / 6.0).sqrt();
    assert!((report.metrics.target_weighted_rms_db - expected).abs() < 1e-12);
}

/// Same physical response (1 dB floor, 8 dB narrow band around 1 kHz)
/// sampled on a base log grid and on a grid densified inside the band.
/// Weighted RMS/p95 must be (near-)invariant while the legacy unweighted
/// bin percentile moves: that movement is a grid artifact, not acoustics.
#[test]
fn weighted_metrics_are_invariant_under_narrow_band_densification() {
    fn residual_db(frequency: f64) -> f64 {
        if (950.0..=1050.0).contains(&frequency) {
            8.0
        } else {
            1.0
        }
    }
    fn candidate_for(frequencies: &[f64]) -> Vec<Complex64> {
        frequencies
            .iter()
            .map(|frequency| Complex64::new(10.0_f64.powf(residual_db(*frequency) / 20.0), 0.0))
            .collect()
    }
    // Fine base grid so cell-width edge effects at the band boundary are
    // small; densification then only redistributes the band's own measure.
    let base_grid: Vec<f64> = log_frequency_grid(2000, 20.0, 20_000.0).to_vec();
    let mut dense_grid: Vec<f64> = base_grid
        .iter()
        .copied()
        .filter(|frequency| *frequency < 950.0 || *frequency > 1050.0)
        .collect();
    for index in 0..200 {
        let fraction = index as f64 / 199.0;
        dense_grid.push(950.0 * (1050.0_f64 / 950.0).powf(fraction));
    }
    dense_grid.sort_by(f64::total_cmp);

    let report_for = |grid: Vec<f64>| {
        let oracle = identity_oracle(Array1::from(grid.clone()));
        let candidate = candidate_for(&grid);
        evaluate_oracle(
            &oracle,
            CandidateTransfer {
                transfer: &candidate,
                impulse: None,
            },
            &permissive_thresholds(),
        )
        .expect("oracle report")
    };
    let base = report_for(base_grid.clone());
    let dense = report_for(dense_grid.clone());
    assert_eq!(
        base.metrics.frequency_measure(),
        ORACLE_FREQUENCY_MEASURE_VERSION
    );
    assert!(
        (dense.metrics.target_weighted_rms_db - base.metrics.target_weighted_rms_db).abs() < 0.1,
        "weighted RMS moved under densification: {} -> {}",
        base.metrics.target_weighted_rms_db,
        dense.metrics.target_weighted_rms_db
    );
    assert!(
        (dense.metrics.p95_abs_residual_db - base.metrics.p95_abs_residual_db).abs() < 1e-9,
        "weighted p95 moved under densification: {} -> {}",
        base.metrics.p95_abs_residual_db,
        dense.metrics.p95_abs_residual_db
    );
    assert!(
        (dense.metrics.correction_energy_db2 - base.metrics.correction_energy_db2).abs() < 0.5,
        "weighted correction energy moved under densification"
    );
    // Documented grid artifact: the unweighted bin percentile jumps from
    // the 1 dB floor to the 8 dB band purely because the band now owns
    // more than 5 % of the bins.
    let unweighted = |grid: &[f64]| {
        percentile(
            grid.iter()
                .map(|frequency| residual_db(*frequency))
                .collect(),
            0.95,
        )
    };
    assert!((unweighted(&base_grid) - 1.0).abs() < 1e-12);
    assert!((unweighted(&dense_grid) - 8.0).abs() < 1e-12);
}

/// Flatness bought with a deep narrow cut: lenient residual limits stay
/// quiet but the measure-weighted correction energy fires.
#[test]
fn excessive_attenuation_is_flagged_by_correction_energy() {
    let grid = log_frequency_grid(25, 20.0, 20_000.0);
    let oracle = identity_oracle(grid.clone());
    let candidate = grid
        .iter()
        .map(|frequency| {
            let residual = if (400.0..=600.0).contains(frequency) {
                -18.0
            } else {
                0.1
            };
            Complex64::new(10.0_f64.powf(residual / 20.0), 0.0)
        })
        .collect::<Vec<_>>();
    let thresholds = AcceptanceThresholds {
        max_weighted_rms_db: 100.0,
        max_p95_residual_db: 100.0,
        max_worst_residual_db: 100.0,
        max_correction_energy_db2: 1.0,
        max_group_delay_residual_rms_ms: 100.0,
    };
    let report = evaluate_oracle(
        &oracle,
        CandidateTransfer {
            transfer: &candidate,
            impulse: None,
        },
        &thresholds,
    )
    .expect("oracle report");
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .iter()
            .any(|violation| violation.metric == "correction_energy_db2")
    );
}

/// Adversarial final realization: spectral residual is zero yet the
/// impulse rings before the main peak. Spectral metrics must stay quiet
/// while the pre-ringing prohibition fires.
#[test]
fn low_spectral_error_with_ringing_is_rejected() {
    let grid = log_frequency_grid(17, 20.0, 20_000.0);
    let mut oracle = identity_oracle(grid);
    oracle.prohibited_behaviors = vec![ProhibitedBehavior::PreRinging {
        max_energy_db: -20.0,
    }];
    let candidate = vec![Complex64::new(1.0, 0.0); oracle.frequencies_hz.len()];
    let samples = vec![0.4, 0.4, 0.4, 0.4, 1.0, 0.1, 0.05];
    let report = evaluate_oracle(
        &oracle,
        CandidateTransfer {
            transfer: &candidate,
            impulse: Some(ImpulseEvidence {
                samples: &samples,
                sample_rate: 48_000.0,
            }),
        },
        &permissive_thresholds(),
    )
    .expect("oracle report");
    assert!(!report.accepted);
    assert!(report.metrics.target_weighted_rms_db.abs() < 1e-9);
    assert!(
        report
            .violations
            .iter()
            .any(|violation| violation.metric == "pre_ringing_energy_db")
    );
}

/// Adversarial final realization: magnitude is exactly right but a 2 ms
/// pure delay hides in the phase. Spectral metrics must stay quiet while
/// the group-delay residual fires.
#[test]
fn correct_magnitude_with_wrong_delay_is_rejected() {
    let grid = log_frequency_grid(17, 20.0, 20_000.0);
    let oracle = identity_oracle(grid.clone());
    let delay_seconds = 0.002;
    let candidate = grid
        .iter()
        .map(|frequency| {
            Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * frequency * delay_seconds)
        })
        .collect::<Vec<_>>();
    let thresholds = AcceptanceThresholds {
        max_group_delay_residual_rms_ms: 0.1,
        ..permissive_thresholds()
    };
    let report = evaluate_oracle(
        &oracle,
        CandidateTransfer {
            transfer: &candidate,
            impulse: None,
        },
        &thresholds,
    )
    .expect("oracle report");
    assert!(!report.accepted);
    assert!(report.metrics.target_weighted_rms_db.abs() < 1e-9);
    assert!(report.metrics.p95_abs_residual_db.abs() < 1e-9);
    assert!(
        report
            .violations
            .iter()
            .any(|violation| violation.metric == "group_delay_residual_rms_ms")
    );
}

#[test]
fn aggregation_orders_coincide_for_uniform_weights() {
    // Two seats, three bins, uniform weights: both orders reduce to
    // the grand mean (hand-computed: 40/6 = 20/3).
    let values = [vec![1.0, 2.0, 3.0], vec![4.0, 12.0, 18.0]];
    let weights = [1.0, 1.0, 1.0];
    let bins_first =
        aggregate_seat_bin(&values, &weights, AggregationOrder::BinsThenSeats).unwrap();
    let seats_first =
        aggregate_seat_bin(&values, &weights, AggregationOrder::SeatsThenBins).unwrap();
    assert!((bins_first - 20.0 / 3.0).abs() < 1e-12);
    assert!((seats_first - 20.0 / 3.0).abs() < 1e-12);
}

#[test]
fn aggregation_order_is_recorded_but_mean_is_order_free() {
    // Linear means coincide for any weights — both orders must agree
    // here (hand-computed 5.0). The order is still recorded on every
    // aggregate: it binds the moment a nonlinear reduction (median,
    // worst-bin) is introduced, and it keeps cross-measure
    // comparisons honest.
    let values = [vec![1.0, 2.0, 3.0], vec![4.0, 12.0, 18.0]];
    let weights = [3.0, 1.0, 1.0];
    let bins_first =
        aggregate_seat_bin(&values, &weights, AggregationOrder::BinsThenSeats).unwrap();
    let seats_first =
        aggregate_seat_bin(&values, &weights, AggregationOrder::SeatsThenBins).unwrap();
    // Bins-first: seat means (1*3+2+3)/5=1.6 and (12+12+18)/5=8.4, then (1.6+8.4)/2=5.0.
    assert!((bins_first - 5.0).abs() < 1e-12);
    // Seats-first: per-bin seat means (2.5, 7.0, 10.5), then (2.5*3+7+10.5)/5=5.0.
    assert!((seats_first - 5.0).abs() < 1e-12);
    assert_eq!(
        AggregationOrder::BinsThenSeats.as_str(),
        "bins-then-seats-v1"
    );
    assert_eq!(
        AggregationOrder::SeatsThenBins.as_str(),
        "seats-then-bins-v1"
    );
}

#[test]
fn aggregation_rejects_undefined_support() {
    let values = [vec![1.0, 2.0]];
    assert!(aggregate_seat_bin(&[], &[1.0], AggregationOrder::BinsThenSeats).is_none());
    assert!(aggregate_seat_bin(&values, &[], AggregationOrder::BinsThenSeats).is_none());
    assert!(
        aggregate_seat_bin(&[vec![1.0]], &[1.0, 2.0], AggregationOrder::BinsThenSeats).is_none()
    );
    assert!(
        aggregate_seat_bin(
            &[vec![f64::NAN, 1.0]],
            &[1.0, 1.0],
            AggregationOrder::BinsThenSeats
        )
        .is_none()
    );
    assert!(aggregate_seat_bin(&values, &[0.0, 0.0], AggregationOrder::BinsThenSeats).is_none());
}

#[test]
fn worst_seat_needs_support() {
    let scores = [
        SeatScore {
            seat: String::from("a"),
            value_db: 3.0,
            support_bins: 50,
        },
        SeatScore {
            seat: String::from("b"),
            value_db: 5.0,
            support_bins: 4,
        },
        SeatScore {
            seat: String::from("c"),
            value_db: 4.0,
            support_bins: 60,
        },
    ];
    // "b" is worst but unsupported at min 10: "c" wins.
    assert_eq!(worst_supported_seat(&scores, 10).unwrap().seat, "c");
    // No minimum: "b" wins.
    assert_eq!(worst_supported_seat(&scores, 0).unwrap().seat, "b");
    // Impossible minimum: absent, not zero.
    assert!(worst_supported_seat(&scores, 1000).is_none());
    assert!(worst_supported_seat(&[], 0).is_none());
}

#[test]
fn bootstrap_interval_is_deterministic_and_honest() {
    let values = [1.0, 2.0, 3.0, 4.0, 10.0];
    let first = bootstrap_mean_ci95(&values, 2000, 42).unwrap();
    let second = bootstrap_mean_ci95(&values, 2000, 42).unwrap();
    assert_eq!(first, second);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    assert!(first.0 <= mean && mean <= first.1, "{first:?} vs {mean}");
    assert!(first.0 < first.1);
    assert!(bootstrap_mean_ci95(&[], 100, 1).is_none());
    assert!(bootstrap_mean_ci95(&values, 0, 1).is_none());
}

#[test]
fn shared_grid_predicate_rejects_mismatched_or_short_curves() {
    use ndarray::Array1;

    let curve = |freq: &[f64]| autoeq_core::Curve {
        freq: Array1::from(freq.to_vec()),
        spl: Array1::from_elem(freq.len(), 0.0),
        ..Default::default()
    };
    let reference = curve(&[20.0, 100.0, 1_000.0]);
    assert!(same_frequency_grid(&reference, &reference));
    assert!(!same_frequency_grid(
        &reference,
        &curve(&[20.0, 200.0, 1_000.0])
    ));
    assert!(!same_frequency_grid(&curve(&[20.0]), &curve(&[20.0])));
}

#[test]
fn fixture_group_delay_limit_is_enforced_independently() {
    let frequencies = Array1::from(vec![100.0, 200.0, 300.0, 400.0]);
    let mut oracle = identity_oracle(frequencies.clone());
    oracle.prohibited_behaviors = vec![ProhibitedBehavior::GroupDelayResidual { max_rms_ms: 0.5 }];
    let candidate = frequencies
        .iter()
        .map(|frequency| {
            Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * frequency * 0.001)
        })
        .collect::<Vec<_>>();
    let report = evaluate_oracle(
        &oracle,
        CandidateTransfer {
            transfer: &candidate,
            impulse: None,
        },
        &permissive_thresholds(),
    )
    .expect("oracle report");
    assert!(
        report
            .violations
            .iter()
            .any(|violation| { violation.metric == "fixture_group_delay_residual_rms_ms" })
    );
}
