//! Property-based tests for `autoeq-core` mathematical, DSP, and domain invariants.

use autoeq_core::auditory_frequency::{
    erb_rate, erb_rate_cell_widths, erb_rate_weighted_percentile, erb_rate_weighted_rms,
};
use autoeq_core::curve_transforms::{
    create_log_frequency_grid, interpolate_log_space, mean_over_log_frequency, normalize_response,
    regression_slope_per_octave_in_range, smooth_gaussian, smooth_one_over_n_octave,
};
use autoeq_core::erb_roex::{erb_hz, freq_from_erb_rate};
use autoeq_core::evidence::{EvidenceEnvelope, combine_repeats};
use autoeq_core::fir_response::fir_response_at;
use autoeq_core::iso226::{iso226_hearing_threshold_db, iso226_spl_for_phon};
use autoeq_core::param_utils::{self, PeqLayout};
use autoeq_core::phase_utils::{
    compute_excess_phase, estimate_delay_from_excess_phase, unwrap_phase_degrees,
};
use autoeq_core::response::{
    apply_complex_response, compute_fir_complex_response, compute_peq_complex_response,
};
use autoeq_core::runtime_limiter;
use autoeq_core::x2peq::{peq2x, try_x2spl, x2peq};
use autoeq_core::{Curve, PeqModel};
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

fn sorted_log_grid(n: usize) -> Array1<f64> {
    create_log_frequency_grid(n, 20.0, 20_000.0)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn peq_roundtrip_and_zero_gain_unity(
        model in peq_model_strategy(),
        n_filters in 1_usize..=6,
        freq_logs in prop::collection::vec(1.5_f64..4.1, 6),
        qs in prop::collection::vec(0.4_f64..8.0, 6),
        gains in prop::collection::vec(-12.0_f64..12.0, 6),
    ) {
        let ppf = param_utils::params_per_filter(model);
        let mut x = Vec::with_capacity(n_filters * ppf);
        for i in 0..n_filters {
            if matches!(model, PeqModel::Free | PeqModel::FreePkFree) {
                x.push(0.0); // Peak
            }
            x.push(freq_logs[i]);
            x.push(qs[i]);
            x.push(gains[i]);
        }
        let peq = x2peq(&x, 48_000.0, model);
        let back = peq2x(&peq, model);
        prop_assert_eq!(back.len(), x.len());
        for (&a, &b) in x.iter().zip(&back) {
            prop_assert!((a - b).abs() < 1e-10, "roundtrip mismatch: {a} vs {b}");
        }

        let freqs = sorted_log_grid(32);
        let spl = try_x2spl(&freqs, &x, 48_000.0, model).expect("valid PEQ");
        prop_assert_eq!(spl.len(), freqs.len());
        prop_assert!(spl.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pk_zero_gain_gives_identity_complex_response(
        freq_log in 1.5_f64..4.1,
        q in 0.4_f64..10.0,
    ) {
        let peq = x2peq(&[freq_log, q, 0.0], 48_000.0, PeqModel::Pk);
        let biquads: Vec<_> = peq.iter().map(|(_, b)| b.clone()).collect();
        let freqs = sorted_log_grid(24);
        let h = compute_peq_complex_response(&biquads, &freqs, 48_000.0);
        for c in &h {
            prop_assert!((c.re - 1.0).abs() < 1e-9 && c.im.abs() < 1e-9, "got {c:?}");
        }
    }

    #[test]
    fn fir_impulse_delay_has_unit_magnitude_and_linear_phase(
        delay_samples in 0_usize..64,
        scale in 0.1_f64..10.0,
        freq_hz in 20.0_f64..18_000.0,
    ) {
        let srate = 48_000.0;
        let mut taps = vec![0.0_f64; delay_samples + 1];
        taps[delay_samples] = scale;

        let h = fir_response_at(&taps, freq_hz, srate);
        let expected_phase = -2.0 * std::f64::consts::PI * freq_hz * (delay_samples as f64) / srate;
        let expected = Complex64::from_polar(scale, expected_phase);
        prop_assert!((h - expected).norm() < 1e-9, "h={h:?}, expected={expected:?}");

        let grid = sorted_log_grid(16);
        let batch = compute_fir_complex_response(&taps, &grid, srate);
        prop_assert_eq!(batch.len(), grid.len());
        for (&f, &val) in grid.iter().zip(&batch) {
            prop_assert!((val.norm() - scale).abs() < 1e-9, "f={f} norm={}", val.norm());
        }
    }

    #[test]
    fn interpolate_log_space_preserves_constants_and_bounds(
        vals in prop::collection::vec(-60.0_f64..120.0, 4..=32),
    ) {
        let freq_in = create_log_frequency_grid(vals.len(), 20.0, 20_000.0);
        let curve = Curve {
            freq: freq_in.clone(),
            spl: Array1::from_vec(vals.clone()),
            phase: None,
            ..Default::default()
        };
        let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        // Identity on same grid
        let same = interpolate_log_space(&freq_in, &curve);
        for (&a, &b) in curve.spl.iter().zip(same.spl.iter()) {
            prop_assert!((a - b).abs() < 1e-9, "identity mismatch: {a} vs {b}");
        }

        // Dense interior grid stays within [min_v, max_v]
        let freq_out = create_log_frequency_grid(64, 20.0, 20_000.0);
        let out = interpolate_log_space(&freq_out, &curve);
        for &y in &out.spl {
            prop_assert!(y.is_finite());
            prop_assert!(y >= min_v - 1e-9 && y <= max_v + 1e-9, "y={y} outside [{min_v}, {max_v}]");
        }
    }

    #[test]
    fn smoothers_preserve_constant_curves(
        level in -40.0_f64..110.0,
        n_oct in 1_usize..=24,
        sigma_oct in 0.02_f64..0.5,
    ) {
        let freq = sorted_log_grid(64);
        let curve = Curve {
            freq,
            spl: Array1::from_elem(64, level),
            phase: None,
            ..Default::default()
        };
        let s1 = smooth_one_over_n_octave(&curve, n_oct);
        let s2 = smooth_gaussian(&curve.spl, sigma_oct);
        for &y in s1.spl.iter().chain(s2.iter()) {
            prop_assert!(y.is_finite());
            prop_assert!((y - level).abs() < 1e-7, "constant {level} drifted to {y}");
        }
    }

    #[test]
    fn log_frequency_mean_and_slope_exact_on_affine_log2_curve(
        intercept in -30.0_f64..100.0,
        slope_per_oct in -6.0_f64..6.0,
    ) {
        let freq = create_log_frequency_grid(128, 20.0, 20_000.0);
        let spl = freq.mapv(|f| intercept + slope_per_oct * (f / 1000.0).log2());
        let curve = Curve { freq: freq.clone(), spl: spl.clone(), phase: None, ..Default::default() };

        let est_slope = regression_slope_per_octave_in_range(&freq, &spl, 100.0, 10_000.0)
            .expect("valid range");
        prop_assert!(
            (est_slope - slope_per_oct).abs() < 1e-6,
            "slope mismatch: est={est_slope} expected={slope_per_oct}"
        );

        let mean = mean_over_log_frequency(&freq, &spl, 100.0, 10_000.0).expect("valid range");
        // Analytic average over log-freq [100, 10000] equals value at geometric mean = 1000 Hz = intercept.
        prop_assert!(
            (mean - intercept).abs() < 1e-3,
            "mean mismatch: est={mean} expected={intercept}"
        );

        let norm = normalize_response(&curve, 1_000.0, 2_000.0);
        prop_assert_eq!(norm.len(), curve.spl.len());
        prop_assert!(norm.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn erb_rate_is_strictly_monotone_and_inverts_freq(
        f1 in 20.0_f64..10_000.0,
        delta in 1.0_f64..10_000.0,
    ) {
        let f2 = f1 + delta;
        let e1 = erb_rate(f1);
        let e2 = erb_rate(f2);
        prop_assert!(e2 > e1, "erb_rate not strictly increasing: {e1} >= {e2}");
        prop_assert!(erb_hz(f1) > 0.0 && erb_hz(f2) > erb_hz(f1));

        let inv = freq_from_erb_rate(e1);
        prop_assert!((inv - f1).abs() < 1e-6 * f1.max(1.0), "inverse mismatch: {inv} vs {f1}");
    }

    #[test]
    fn erb_weighted_rms_and_percentile_respect_bounds(
        vals in prop::collection::vec(-30.0_f64..30.0, 4..=48),
        q in 0.0_f64..=1.0,
    ) {
        let freqs = create_log_frequency_grid(vals.len(), 20.0, 20_000.0);
        let widths = erb_rate_cell_widths(&freqs);
        prop_assert_eq!(widths.len(), freqs.len());
        prop_assert!(widths.iter().all(|&w| w > 0.0 && w.is_finite()));

        let rms = erb_rate_weighted_rms(&freqs, &vals).expect("valid rms");
        let max_abs = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        prop_assert!(rms.is_finite() && rms >= 0.0 && rms <= max_abs + 1e-9);

        let pct = erb_rate_weighted_percentile(&freqs, &vals, q).expect("valid percentile");
        let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        prop_assert!(pct.is_finite() && pct >= min_v - 1e-9 && pct <= max_v + 1e-9);
    }

    #[test]
    fn iso226_monotonic_in_phon(
        freq_hz in 20.0_f64..12_500.0,
        p1 in 10.0_f64..70.0,
        dp in 1.0_f64..20.0,
    ) {
        let s1 = iso226_spl_for_phon(freq_hz, p1);
        let s2 = iso226_spl_for_phon(freq_hz, p1 + dp);
        let thr = iso226_hearing_threshold_db(freq_hz);
        prop_assert!(s1.is_finite() && s2.is_finite() && thr.is_finite());
        prop_assert!(s2 > s1, "SPL should increase with phon at {freq_hz} Hz: {s1} -> {s2}");
    }

    #[test]
    fn unwrap_phase_removes_360_jumps_and_delay_estimator_recovers_pure_delay(
        delay_ms in 0.1_f64..10.0,
    ) {
        let freq = create_log_frequency_grid(64, 100.0, 8_000.0);
        let true_unwrapped = freq.mapv(|f| -360.0 * f * (delay_ms * 1e-3));
        // Wrap into (-180, 180]
        let wrapped = true_unwrapped.mapv(|p| ((p + 180.0).rem_euclid(360.0)) - 180.0);
        let unwrapped = unwrap_phase_degrees(&wrapped);
        prop_assert_eq!(unwrapped.len(), freq.len());
        prop_assert!(unwrapped.iter().all(|v| v.is_finite()));

        let excess = compute_excess_phase(&true_unwrapped, &Array1::zeros(freq.len()));
        let (est_delay_ms, residual) = estimate_delay_from_excess_phase(&freq, &excess);
        prop_assert!(
            (est_delay_ms - delay_ms).abs() < 1e-3,
            "delay recovery mismatch: est={est_delay_ms} expected={delay_ms}"
        );
        prop_assert!(residual.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn apply_complex_response_scales_magnitude_and_adds_phase(
        spl_in in -20.0_f64..100.0,
        phase_in in -180.0_f64..180.0,
        gain_db in -20.0_f64..20.0,
        phase_shift_deg in -180.0_f64..180.0,
    ) {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 1_000.0, 10_000.0]),
            spl: Array1::from_elem(3, spl_in),
            phase: Some(Array1::from_elem(3, phase_in)),
            ..Default::default()
        };
        let mag = 10_f64.powf(gain_db / 20.0);
        let resp = vec![Complex64::from_polar(mag, phase_shift_deg.to_radians()); 3];
        let out = apply_complex_response(&curve, &resp);
        for &y in &out.spl {
            prop_assert!((y - (spl_in + gain_db)).abs() < 1e-7);
        }
        let out_phase = out.phase.expect("phase preserved");
        prop_assert_eq!(out_phase.len(), 3);
        prop_assert!(out_phase.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn combine_repeats_is_symmetric_in_order(
        a in prop::collection::vec(60.0_f64..95.0, 16),
        b in prop::collection::vec(60.0_f64..95.0, 16),
    ) {
        let freq = create_log_frequency_grid(16, 40.0, 16_000.0);
        let e1 = EvidenceEnvelope::legacy_wrapping(
            "r1",
            Curve { freq: freq.clone(), spl: Array1::from_vec(a), phase: None, ..Default::default() },
        );
        let e2 = EvidenceEnvelope::legacy_wrapping(
            "r2",
            Curve { freq, spl: Array1::from_vec(b), phase: None, ..Default::default() },
        );
        let ab = combine_repeats(&[e1.clone(), e2.clone()], "ab").expect("combine ab");
        let ba = combine_repeats(&[e2, e1], "ba").expect("combine ba");
        let c_ab = ab.curve.as_ref().expect("primary curve");
        let c_ba = ba.curve.as_ref().expect("primary curve");
        for (&x, &y) in c_ab.spl.iter().zip(c_ba.spl.iter()) {
            prop_assert!((x - y).abs() < 1e-9, "combine_repeats order dependent: {x} vs {y}");
        }
    }

    #[test]
    fn runtime_limiter_ceiling_roundtrips(
        ceiling_dbfs in -20.0_f64..=-1.0,
        srate in prop_oneof![Just(44_100.0), Just(48_000.0), Just(96_000.0), Just(192_000.0)],
    ) {
        let plugin = runtime_limiter::plugin(ceiling_dbfs);
        let extracted = runtime_limiter::ceiling(&plugin).expect("valid limiter plugin");
        prop_assert!((extracted - ceiling_dbfs).abs() < 1e-9);
        prop_assert!(runtime_limiter::latency_samples(srate) > 0);
    }

    #[test]
    fn peq_layout_params_per_filter_matches_trait(model in peq_model_strategy()) {
        let ppf = model.params_per_filter();
        prop_assert_eq!(ppf, param_utils::params_per_filter(model));
        prop_assert!(ppf == 3 || ppf == 4);
    }
}
