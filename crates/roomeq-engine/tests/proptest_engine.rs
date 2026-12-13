//! Property-based tests for `roomeq-engine` DSP, delay ledgers, FIR, phase, and binaural kernels.

use autoeq_core::Curve;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use ndarray::Array1;
use num_complex::Complex64;
use proptest::prelude::*;
use roomeq_engine::analysis::crossover_utils::compute_lr24_crossover_responses;
use roomeq_engine::analysis::frequency_grid::{
    is_valid_frequency_grid, room_eq_hybrid_frequency_grid,
};
use roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms_with_transfer;
use roomeq_engine::analysis::spatial_robustness::spatial_std_dev;
use roomeq_engine::analysis::temporal_targets::{q_for_decay_time, temporal_severity};
use roomeq_engine::analysis::virtual_binaural::resample_linear;
use roomeq_engine::mixed_crossover::fir_bulk_delay_ms;
use roomeq_engine::phase_alignment::interpolate_curve_complex;
use roomeq_engine::summation_search::{DelayEntry, DelayLedger};

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn delay_ledger_apply_advance_preserves_pairwise_timing_and_nonnegativity(
        d_l in 0.0_f64..0.02,
        d_r in 0.0_f64..0.02,
        d_sub in 0.0_f64..0.02,
        advance in 0.0_f64..0.03,
    ) {
        let mut ledger = DelayLedger {
            common_latency_s: 0.0,
            entries: vec![
                DelayEntry { label: "L".into(), delay_s: d_l, sample_rate_hz: 48_000.0 },
                DelayEntry { label: "R".into(), delay_s: d_r, sample_rate_hz: 48_000.0 },
                DelayEntry { label: "Sub".into(), delay_s: d_sub, sample_rate_hz: 48_000.0 },
            ],
        };
        let initial_lr_diff = d_l - d_r;
        let initial_l_sub_diff = d_l - d_sub;

        ledger.apply_advance("Sub", advance).expect("valid advance");
        prop_assert!(ledger.validate().is_ok());

        for entry in &ledger.entries {
            prop_assert!(entry.delay_s >= -1e-12, "negative delay in {}: {}", entry.label, entry.delay_s);
        }
        let nl = ledger.entries[0].delay_s;
        let nr = ledger.entries[1].delay_s;
        let ns = ledger.entries[2].delay_s;
        // Pairwise timing between untouched channels is unchanged
        prop_assert!(((nl - nr) - initial_lr_diff).abs() < 1e-11);
        // Sub advanced by `advance` relative to L => (nl - ns) increased by `advance`
        prop_assert!(((nl - ns) - (initial_l_sub_diff + advance)).abs() < 1e-11);
    }

    #[test]
    fn fir_bulk_delay_ms_exact_for_pure_impulse(
        len in 4_usize..=512,
        tap_idx_frac in 0.0_f64..1.0,
        amp in 0.1_f64..10.0,
        srate in prop_oneof![Just(44_100.0), Just(48_000.0), Just(96_000.0)],
    ) {
        let tap_idx = ((len - 1) as f64 * tap_idx_frac).round() as usize;
        let mut coeffs = vec![0.0_f64; len];
        coeffs[tap_idx] = amp;
        let expected_ms = (tap_idx as f64) * 1_000.0 / srate;
        let got_ms = fir_bulk_delay_ms(&coeffs, srate, 1_000.0);
        prop_assert!(
            (got_ms - expected_ms).abs() < 1e-4,
            "impulse at {tap_idx}/{len} ({srate}Hz): got {got_ms}ms vs expected {expected_ms}ms"
        );
    }

    #[test]
    fn resample_linear_conserves_dc_gain_for_hrir(
        src_sr in prop_oneof![Just(44_100.0), Just(48_000.0), Just(96_000.0)],
        dst_sr in prop_oneof![Just(44_100.0), Just(48_000.0), Just(96_000.0)],
        peak in 0.1_f64..2.0,
    ) {
        // Smooth Hann-windowed HRIR impulse so boundary effects are negligible
        let n = 128_usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos());
                peak * w
            })
            .collect();
        let out = resample_linear(&sig, src_sr, dst_sr);
        prop_assert!(!out.is_empty());
        prop_assert!(out.iter().all(|v| v.is_finite()));
        let sum_in: f64 = sig.iter().sum();
        let sum_out: f64 = out.iter().sum();
        prop_assert!(
            (sum_out - sum_in).abs() <= 0.05 * sum_in.abs() + 1e-6,
            "DC gain drift: in={sum_in} out={sum_out} ({src_sr} -> {dst_sr})"
        );
    }

    #[test]
    fn interpolate_curve_complex_is_invariant_to_360_degree_phase_wraps(
        spl in 70.0_f64..90.0,
        phase_base in -180.0_f64..180.0,
        wraps in prop::collection::vec(-3_i32..=3_i32, 16),
    ) {
        let freq = create_log_frequency_grid(16, 40.0, 8_000.0);
        let phase_a = Array1::from_elem(16, phase_base);
        let phase_b = Array1::from_vec(
            wraps
                .iter()
                .map(|&k| phase_base + 360.0 * (k as f64))
                .collect(),
        );
        let ca = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(16, spl),
            phase: Some(phase_a),
            ..Default::default()
        };
        let cb = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(16, spl),
            phase: Some(phase_b),
            ..Default::default()
        };
        let grid = create_log_frequency_grid(32, 40.0, 8_000.0);
        let ra = interpolate_curve_complex(&ca, &grid).expect("interp a");
        let rb = interpolate_curve_complex(&cb, &grid).expect("interp b");
        for (a, b) in ra.iter().zip(&rb) {
            prop_assert!((a - b).norm() < 1e-6 * a.norm().max(1.0), "wrap invariance violated: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn lr24_crossover_responses_sum_to_unit_magnitude(
        xover_hz in 60.0_f64..4_000.0,
    ) {
        let freqs = create_log_frequency_grid(48, 20.0, 18_000.0);
        let (lp, hp) = compute_lr24_crossover_responses(&freqs, xover_hz, 48_000.0);
        prop_assert_eq!(lp.len(), freqs.len());
        prop_assert_eq!(hp.len(), freqs.len());
        for (l, h) in lp.iter().zip(&hp) {
            let sum_mag = (l + h).norm();
            prop_assert!((sum_mag - 1.0).abs() < 1e-3, "LR24 sum mag {sum_mag} != 1 at xover {xover_hz}");
        }
    }

    #[test]
    fn ir_waveform_polarity_inversion_negates_post_samples(
        level_db in 70.0_f64..90.0,
    ) {
        let freq = create_log_frequency_grid(64, 20.0, 20_000.0);
        let curve = Curve {
            freq,
            spl: Array1::from_elem(64, level_db),
            phase: Some(Array1::zeros(64)),
            ..Default::default()
        };
        let (_, post_pos) = compute_channel_ir_waveforms_with_transfer(&curve, 48_000.0, |fs| {
            Some(vec![Complex64::new(1.0, 0.0); fs.len()])
        })
        .expect("positive polarity IR");
        let (_, post_neg) = compute_channel_ir_waveforms_with_transfer(&curve, 48_000.0, |fs| {
            Some(vec![Complex64::new(-1.0, 0.0); fs.len()])
        })
        .expect("inverted polarity IR");
        prop_assert_eq!(post_pos.amplitude.len(), post_neg.amplitude.len());
        for (&p, &n) in post_pos.amplitude.iter().zip(&post_neg.amplitude) {
            prop_assert!((p + n).abs() < 1e-5, "polarity linearity failed: {p} vs {n}");
        }
    }

    #[test]
    fn spatial_std_dev_is_zero_for_identical_curves(
        vals in prop::collection::vec(60.0_f64..100.0, 8..=32),
    ) {
        let freq = create_log_frequency_grid(vals.len(), 20.0, 20_000.0);
        let c = Curve { freq, spl: Array1::from_vec(vals), phase: None, ..Default::default() };
        let sd = spatial_std_dev(&[c.clone(), c.clone(), c]);
        for &v in &sd {
            prop_assert!(v.is_finite() && v.abs() < 1e-10, "identical curves had std {v}");
        }
    }

    #[test]
    fn hybrid_frequency_grid_is_valid_and_temporal_helpers_finite(
        n in 16_usize..=256,
        freq_hz in 25.0_f64..500.0,
        decay_s in 0.05_f64..2.0,
    ) {
        let g = room_eq_hybrid_frequency_grid(n);
        prop_assert!(is_valid_frequency_grid(&g));
        let q = q_for_decay_time(freq_hz, decay_s);
        prop_assert!(q.is_finite() && q > 0.0);
        let sev = temporal_severity(freq_hz, q, true);
        prop_assert!(sev.is_finite() && sev >= 0.0);
    }
}
