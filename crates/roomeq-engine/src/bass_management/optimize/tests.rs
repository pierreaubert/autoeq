
use super::consts::constrained_route_loss;
use super::helpers::cancellation_penalty_excess;
use super::helpers::candidate_restores_hard_safety;
use super::helpers::should_accept_route_candidate;


#[test]
fn common_correction_does_not_divide_extrapolated_acoustic_tails() {
    let measured = crate::Curve {
        freq: ndarray::array![20.0, 100.0, 199.0, 200.0],
        spl: ndarray::array![80.0, 80.0, 30.0, 20.0],
        phase: Some(ndarray::Array1::zeros(4)),
        ..Default::default()
    };
    let mut corrected = measured.clone();
    corrected.spl[2] += 2.0;
    corrected.spl[3] += 3.0;
    let driver_sum = crate::Curve {
        freq: ndarray::array![20.0, 200.0, 1000.0, 16000.0],
        spl: ndarray::array![80.0, 20.0, -100.0, -240.0],
        phase: Some(ndarray::Array1::zeros(4)),
        ..Default::default()
    };
    let result = super::apply_common_sub_correction(&driver_sum, &measured, &corrected).unwrap();
    assert!((result.spl[2] + 97.0).abs() < 1e-9);
    assert!((result.spl[3] + 237.0).abs() < 1e-9);
}

#[test]
fn constrained_route_loss_plateaus_beyond_correctable_dip_depth() {
    let evidence = roomeq_model::CrossoverCancellationEvidence {
        source_channel: "L".into(),
        baseline_db: None,
        baseline_worst_frequency_hz: None,
        final_db: 0.0,
        final_worst_frequency_hz: 80.0,
        comparison_band_hz: [40.0, 160.0],
        limit_db: 3.0,
        improvement_db: None,
        accepted: true,
        reason: String::new(),
    };
    let priced = |underfill: f64| constrained_route_loss(0.0, underfill, &evidence);
    assert_eq!(priced(25.0), priced(20.0));
    assert_eq!(priced(25.0), priced(6.0));
    assert!(priced(6.0) > priced(2.0));
    assert_eq!(priced(0.5), 0.0);
}

#[test]
fn actuation_regularization_prices_anchor_deviations_and_wrapped_delays() {
    // Sane routing: trim on its measured anchor, sub-cycle delay.
    let sane = super::route_actuation_regularization_db(4.2, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!((sane - 0.0).abs() < 1e-9, "sane routing overpriced: {sane}");
    // Tolerance keeps crossover interaction free.
    let near = super::route_actuation_regularization_db(5.0, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!(
        (near - 0.0).abs() < 1e-9,
        "in-tolerance trim priced: {near}"
    );
    // Chase deviation past tolerance costs more than RMS crumbs.
    let railed = super::route_actuation_regularization_db(6.0, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!(railed > 15.0, "chase deviation underpriced: {railed}");
    // Opposite-rail cut (measured kef R: -12 dB) is punished hard.
    let cut_rail = super::route_actuation_regularization_db(-12.0, 2.0, 1.0, 2.0, 72.0, 6.0);
    assert!(cut_rail > 100.0);
    // Non-finite anchor prices nothing instead of masking.
    let unanchored = super::route_actuation_regularization_db(6.0, f64::NAN, 1.0, 2.0, 72.0, 6.0);
    assert!((unanchored - 0.0).abs() < 1e-9);
    // Degenerate delay (measured: 17.6 ms at ~72 Hz crossover) exceeds
    // one cycle (13.9 ms) and pays quadratic excess.
    let wrapped = super::route_actuation_regularization_db(1.0, 1.0, 17.6, 0.0, 72.0, 6.0);
    let cycle_ms: f64 = 1000.0 / 72.0;
    let expected = (17.6 - cycle_ms).powi(2);
    assert!((wrapped - expected).abs() < 1e-9);
    assert!(wrapped > 10.0);
    // Sub-cycle delays stay free.
    let aligned = super::route_actuation_regularization_db(1.0, 1.0, 6.0, 2.0, 72.0, 6.0);
    assert!((aligned - 0.0).abs() < 1e-9);
}

#[test]
fn pool_overrun_follows_the_calibrated_weight_and_cuts_stay_free() {
    // Trim at the pool remainder pays nothing beyond anchor pricing.
    let at_pool = super::route_actuation_regularization_db(2.0, 2.0, 1.0, 2.0, 72.0, 2.0);
    assert!(
        (at_pool - 0.0).abs() < 1e-9,
        "at-pool trim priced: {at_pool}"
    );
    // Overrun pays the calibrated quadratic (currently zero: positive
    // weights tip genelec-fir into identity while unknown needs pool
    // dominance to move, so enforcement stays off pending true-headroom
    // pools). The formula stays exact at any weight.
    let overrun = super::route_actuation_regularization_db(6.0, 6.0, 1.0, 2.0, 72.0, 0.0);
    let expected = super::POOL_OVERRUN_WEIGHT * 6.0_f64.powi(2);
    assert!((overrun - expected).abs() < 1e-9);
    assert_eq!(
        super::POOL_OVERRUN_WEIGHT,
        0.0,
        "pool enforcement recalibrated; update the calibration record"
    );
    let cut = super::route_actuation_regularization_db(-4.0, -4.0, 1.0, 2.0, 72.0, 0.0);
    assert!((cut - 0.0).abs() < 1e-9, "cut priced against pool: {cut}");
    // Non-finite pool prices nothing instead of masking.
    let nopool = super::route_actuation_regularization_db(6.0, 6.0, 1.0, 2.0, 72.0, f64::NAN);
    assert!((nopool - 0.0).abs() < 1e-9);
}

#[test]
fn route_acceptance_uses_numeric_baseline_for_every_source() {
    let evidence = |after: f64, before: f64| roomeq_model::CrossoverCancellationEvidence {
        source_channel: "L".into(),
        baseline_db: Some(before),
        baseline_worst_frequency_hz: Some(80.0),
        final_db: after,
        final_worst_frequency_hz: 80.0,
        comparison_band_hz: [40.0, 160.0],
        limit_db: 3.0,
        improvement_db: Some(before - after),
        accepted: roomeq_model::crossover_cancellation_accepted(after, Some(before), 3.0),
        reason: String::new(),
    };
    assert!(should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(4.0, 10.0)]
    ));
    assert!(!should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(10.0, 10.0)]
    ));
    assert!(!should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(4.0, 10.0), evidence(4.0, 3.5)]
    ));
    assert!(should_accept_route_candidate(
        12.0,
        10.0,
        true,
        &[evidence(1.0, 10.0)]
    ));
    assert!(candidate_restores_hard_safety(&[evidence(1.0, 10.0)]));
    assert!(!candidate_restores_hard_safety(&[evidence(4.0, 10.0)]));
    assert_eq!(cancellation_penalty_excess(&evidence(4.0, 10.0)), 0.0);
    assert!(
        constrained_route_loss(1.0, 4.0, &evidence(4.0, 10.0))
            < constrained_route_loss(1.0, 10.0, &evidence(0.0, 10.0)),
        "turning bass down must not beat a useful baseline-improving residual"
    );
    assert!(cancellation_penalty_excess(&evidence(10.0, 10.0)) > 0.0);
    assert!(cancellation_penalty_excess(&evidence(4.0, 3.5)) > 0.0);
    let mut configured = evidence(4.0, 3.5);
    configured.baseline_db = None;
    assert!((cancellation_penalty_excess(&configured) - 1.0).abs() < 1e-12);
    configured.limit_db = 5.0;
    assert_eq!(cancellation_penalty_excess(&configured), 0.0);
    configured.final_db = f64::NAN;
    assert!(cancellation_penalty_excess(&configured).is_infinite());
}

