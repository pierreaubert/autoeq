//! Property-based tests for `autoeq-optim` losses, constraints, ADMM FIR synthesis, and registry.

use autoeq_core::PeqModel;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use autoeq_core::optim_types::OptimizationConfig;
use autoeq_optim::constraints::{
    project_min_spacing, viol_ceiling_from_spl, viol_min_gain_from_xs, viol_spacing_from_xs,
};
use autoeq_optim::loss::{
    AsymmetricLossConfig, CrossoverType, DriverMeasurement, DriversLossData,
    compute_drivers_combined_response, flat_loss, weighted_mse_asymmetric,
};
use autoeq_optim::optim::fir_admm::{
    FirAdmmConfig, fastl_zwicker_backward_mask_amp, solve_fir_admm,
};
use autoeq_optim::optim::params::OptimParams;
use autoeq_optim::optim::registry;
use autoeq_optim::optim::setup::{initial_guess, setup_bounds};
use ndarray::Array1;
use num_complex::Complex64;
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn peq_model_strategy() -> impl Strategy<Value = PeqModel> {
    prop_oneof![
        Just(PeqModel::Pk),
        Just(PeqModel::HpPk),
        Just(PeqModel::HpPkLp),
        Just(PeqModel::LsPk),
        Just(PeqModel::LsPkHs),
        Just(PeqModel::FreePkFree),
        Just(PeqModel::Free),
    ]
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn flat_loss_is_nonnegative_zero_on_zero_and_homogeneous(
        err in prop::collection::vec(-20.0_f64..20.0, 8..=48),
        scale in 0.1_f64..5.0,
    ) {
        let freqs = create_log_frequency_grid(err.len(), 20.0, 20_000.0);
        let zeros = Array1::zeros(err.len());
        let l0 = flat_loss(&freqs, &zeros, 40.0, 10_000.0);
        prop_assert!(l0.abs() < 1e-12, "zero error should yield 0 loss, got {l0}");

        let e = Array1::from_vec(err);
        let l1 = flat_loss(&freqs, &e, 40.0, 10_000.0);
        let l2 = flat_loss(&freqs, &(&e * scale), 40.0, 10_000.0);
        prop_assert!(l1.is_finite() && l1 >= 0.0);
        prop_assert!(
            (l2 - l1 * scale).abs() <= 1e-6 * (l2.abs() + 1.0),
            "RMS flat_loss should scale linearly: l1={l1}, scale={scale}, l2={l2}"
        );
    }

    #[test]
    fn asymmetric_loss_penalizes_peaks_at_least_as_strongly_as_dips_when_peak_weight_higher(
        mag in 0.5_f64..15.0,
        peak_w in 1.5_f64..4.0,
    ) {
        let freqs = create_log_frequency_grid(32, 20.0, 20_000.0);
        let cfg = AsymmetricLossConfig {
            peak_weight: peak_w,
            dip_weight: 1.0,
            ..Default::default()
        };
        let pos = Array1::from_elem(32, mag);
        let neg = Array1::from_elem(32, -mag);
        let lp = weighted_mse_asymmetric(&freqs, &pos, 40.0, 10_000.0, &cfg, None);
        let ln = weighted_mse_asymmetric(&freqs, &neg, 40.0, 10_000.0, &cfg, None);
        prop_assert!(lp.is_finite() && ln.is_finite());
        prop_assert!(lp >= ln - 1e-9, "peak loss {lp} < dip loss {ln}");
    }

    #[test]
    fn constraint_violations_are_nonnegative_and_monotone(
        spl in prop::collection::vec(-15.0_f64..15.0, 8..=32),
        max_db_lo in 0.0_f64..5.0,
        delta_db in 0.5_f64..10.0,
    ) {
        let arr = Array1::from_vec(spl);
        let v_tight = viol_ceiling_from_spl(&arr, max_db_lo, PeqModel::Pk);
        let v_loose = viol_ceiling_from_spl(&arr, max_db_lo + delta_db, PeqModel::Pk);
        prop_assert!(v_tight >= 0.0 && v_loose >= 0.0);
        prop_assert!(v_tight >= v_loose - 1e-12, "tighter ceiling had smaller violation");

        // NaN in SPL must yield non-zero / infinite penalty, never silently pass
        let mut with_nan = arr;
        with_nan[0] = f64::NAN;
        let v_nan = viol_ceiling_from_spl(&with_nan, 100.0, PeqModel::Pk);
        prop_assert!(!v_nan.is_finite() || v_nan > 0.0);
    }

    #[test]
    fn spacing_projection_satisfies_bounds_and_spacing_when_feasible(
        n_filters in 2_usize..=6,
        min_spacing_oct in 0.05_f64..0.5,
        raw_freqs in prop::collection::vec(1.5_f64..4.0, 6),
    ) {
        let mut x = Vec::with_capacity(n_filters * 3);
        let mut lo = Vec::with_capacity(n_filters * 3);
        let mut hi = Vec::with_capacity(n_filters * 3);
        for &f in raw_freqs.iter().take(n_filters) {
            x.extend_from_slice(&[f, 1.5, 2.0]);
            lo.extend_from_slice(&[1.3, 0.5, -12.0]);
            hi.extend_from_slice(&[4.3, 10.0, 12.0]);
        }
        let proj = project_min_spacing(&x, &lo, &hi, PeqModel::Pk, min_spacing_oct)
            .expect("wide [1.3, 4.3] log10 band accommodates up to 6 filters at <=0.5 oct");
        prop_assert_eq!(proj.len(), x.len());
        for i in 0..proj.len() {
            prop_assert!(proj[i] >= lo[i] - 1e-9 && proj[i] <= hi[i] + 1e-9);
        }
        let viol = viol_spacing_from_xs(&proj, PeqModel::Pk, min_spacing_oct);
        prop_assert!(viol <= 1e-6, "projected vector still violates spacing: {viol}");
        let mg = viol_min_gain_from_xs(&proj, PeqModel::Pk, 0.5);
        prop_assert!(mg >= 0.0 && mg.is_finite());
    }

    #[test]
    fn fir_admm_obeys_length_finiteness_and_preringing_envelope(
        num_taps in prop_oneof![Just(32_usize), Just(64_usize), Just(128_usize)],
        target_gain in 0.25_f64..2.0,
        max_gain in 0.5_f64..3.0,
    ) {
        let n_fft = num_taps * 2;
        let half = n_fft / 2 + 1;
        let main_tap = num_taps / 2;
        // Linear-phase delay to main_tap with flat magnitude target_gain
        let target: Vec<Complex64> = (0..half)
            .map(|k| {
                let omega = 2.0 * std::f64::consts::PI * (k as f64) / (n_fft as f64);
                Complex64::from_polar(target_gain, -omega * (main_tap as f64))
            })
            .collect();
        let weights = vec![1.0; half];
        let max_mag = vec![max_gain; half];
        let cfg = FirAdmmConfig {
            num_taps,
            main_tap_index: main_tap,
            sample_rate: 48_000.0,
            rho: 1.0,
            energy_reg: 1e-4,
            max_iter: 20,
        };
        let taps = solve_fir_admm(&target, &weights, &max_mag, &cfg);
        prop_assert_eq!(taps.len(), num_taps);
        prop_assert!(taps.iter().all(|v| v.is_finite()));
        for (i, &h) in taps.iter().enumerate().take(main_tap) {
            let dt_ms = (i as f64 - main_tap as f64) * 1000.0 / cfg.sample_rate;
            let bound = fastl_zwicker_backward_mask_amp(dt_ms);
            prop_assert!(
                h.abs() <= bound + 1e-4,
                "pre-ringing tap {i} ({h}) exceeded mask {bound} at dt={dt_ms}ms"
            );
        }
    }

    #[test]
    fn fastl_zwicker_backward_mask_monotone_in_time(
        t1 in -30.0_f64..-1.0,
        dt in 0.1_f64..10.0,
    ) {
        let t2 = (t1 + dt).min(-1e-6);
        let m1 = fastl_zwicker_backward_mask_amp(t1);
        let m2 = fastl_zwicker_backward_mask_amp(t2);
        prop_assert!(m1 > 0.0 && m2 >= m1 - 1e-12, "mask decreased closer to impulse: {m1} -> {m2}");
    }

    #[test]
    fn linear_phase_two_way_crossover_sums_to_flat_unity(
        xover_hz in 150.0_f64..4_000.0,
        level_db in 70.0_f64..95.0,
    ) {
        let freq = create_log_frequency_grid(48, 20.0, 20_000.0);
        let spl = Array1::from_elem(freq.len(), level_db);
        let d1 = DriverMeasurement::new(freq.clone(), spl.clone(), None);
        let d2 = DriverMeasurement::new(freq.clone(), spl, None);
        let data = DriversLossData::new(vec![d1, d2], CrossoverType::LinearPhase);
        let combined =
            compute_drivers_combined_response(&data, &[0.0, 0.0], &[xover_hz], None, 48_000.0);
        prop_assert_eq!(combined.len(), data.freq_grid.len());
        for &y in &combined {
            prop_assert!((y - level_db).abs() < 1e-4, "LinearPhase sum drifted from {level_db} to {y}");
        }
    }

    #[test]
    fn setup_bounds_and_initial_guess_stay_coherent(
        model in peq_model_strategy(),
        num_filters in 1_usize..=10,
        min_f in 20.0_f64..200.0,
        max_f in 1_000.0_f64..20_000.0,
    ) {
        let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
        params.peq_model = model;
        params.num_filters = num_filters;
        params.min_freq = min_f;
        params.max_freq = max_f;
        let (lo, hi) = setup_bounds(&params);
        let init = initial_guess(&params, &lo, &hi);
        prop_assert_eq!(lo.len(), hi.len());
        prop_assert_eq!(init.len(), lo.len());
        for ((&l, &u), &v) in lo.iter().zip(&hi).zip(&init) {
            prop_assert!(l.is_finite() && u.is_finite() && v.is_finite());
            prop_assert!(l <= u && v >= l && v <= u);
        }
    }
}

#[test]
fn registry_resolves_all_advertised_algorithms() {
    let algos = registry::all_algorithms();
    assert!(!algos.is_empty());
    for algo in algos {
        assert!(
            registry::resolve(algo.name()).is_some(),
            "registered algorithm {} failed to resolve",
            algo.name()
        );
    }
}
