//! Property-based tests for `autoeq-measurements`.

use autoeq_core::Curve;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use autoeq_measurements::cea2034::{
    SpinoramaBundleBuilder, bayesian_room_residual, compute_pir_from_lw_er_sp, lfx,
    octave_intervals, score,
};
use autoeq_measurements::mic_phase_calibration::MicPhaseCalibration;
use autoeq_measurements::read::{clamp_positive_only, parse_rew_header, sanitize_dir_name};
use autoeq_measurements::timing::{
    ClockCorrectionMethod, ReferenceMarker, apply_clock_correction, fit_clock_markers,
};
use ndarray::Array1;
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn flat_curve(freq: &Array1<f64>, level_db: f64) -> Curve {
    Curve {
        freq: freq.clone(),
        spl: Array1::from_elem(freq.len(), level_db),
        phase: None,
        ..Default::default()
    }
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn clock_fit_exact_for_affine_drift(
        offset_s in -0.05_f64..0.05,
        drift_ppm in -500.0_f64..500.0,
        n_markers in 2_usize..=12,
    ) {
        let rate_ratio = 1.0 + drift_ppm * 1e-6;
        let markers: Vec<ReferenceMarker> = (0..n_markers)
            .map(|i| {
                let t_ref = (i as f64) * 0.5;
                ReferenceMarker {
                    reference_time_s: t_ref,
                    observed_time_s: offset_s + rate_ratio * t_ref,
                }
            })
            .collect();

        let fit = fit_clock_markers(&markers).expect("valid affine markers");
        prop_assert!((fit.offset_s - offset_s).abs() < 1e-9, "offset {} vs {}", fit.offset_s, offset_s);
        let rate = fit.rate_ppm.expect("2+ markers yield rate_ppm");
        prop_assert!((rate - drift_ppm).abs() < 1e-5, "drift {rate} vs {drift_ppm}");
        prop_assert!(fit.rms_residual_s >= 0.0 && fit.rms_residual_s < 1e-9);
    }

    #[test]
    fn clock_correction_preserves_length_and_dc_signal(
        dc in -1.0_f64..1.0,
        drift_ppm in -200.0_f64..200.0,
        n_samples in 64_usize..=256,
    ) {
        let markers = vec![
            ReferenceMarker { reference_time_s: 0.0, observed_time_s: 0.0 },
            ReferenceMarker {
                reference_time_s: 1.0,
                observed_time_s: 1.0 + drift_ppm * 1e-6,
            },
        ];
        let fit = fit_clock_markers(&markers).expect("valid markers");
        let samples = vec![dc; n_samples];
        let corrected = apply_clock_correction(
            &samples,
            48_000.0,
            &fit,
            ClockCorrectionMethod::LinearResample,
        )
        .expect("correction succeeds");
        prop_assert_eq!(corrected.corrected_samples.len(), samples.len());
        prop_assert!(corrected.corrected_samples.iter().all(|v| v.is_finite()));
        // Interior samples of a constant signal remain equal to DC
        for &v in &corrected.corrected_samples[4..corrected.corrected_samples.len() - 4] {
            prop_assert!((v - dc).abs() < 1e-6, "DC drifted from {dc} to {v}");
        }
    }

    #[test]
    fn spinorama_bundle_enforces_ansi_cta2034_identities(
        on_level in 75.0_f64..95.0,
        lw_offset in -3.0_f64..3.0,
        er_offset in -8.0_f64..0.0,
        sp_offset in -12.0_f64..0.0,
    ) {
        let freq = create_log_frequency_grid(128, 20.0, 20_000.0);
        let on = flat_curve(&freq, on_level);
        let lw = flat_curve(&freq, on_level + lw_offset);
        let er = flat_curve(&freq, on_level + lw_offset + er_offset);
        let sp = flat_curve(&freq, on_level + lw_offset + sp_offset);

        let bundle = SpinoramaBundleBuilder::new()
            .on_axis(on)
            .listening_window(lw.clone())
            .early_reflections(er.clone())
            .sound_power(sp.clone())
            .build()
            .expect("valid spinorama bundle");

        let er_di = &bundle.er_di;
        let sp_di = &bundle.sp_di;
        let pir = &bundle.estimated_in_room;
        let expected_pir = compute_pir_from_lw_er_sp(&lw.spl, &er.spl, &sp.spl);

        for i in 0..freq.len() {
            prop_assert!((er_di.spl[i] - (lw.spl[i] - er.spl[i])).abs() < 1e-9);
            prop_assert!((sp_di.spl[i] - (lw.spl[i] - sp.spl[i])).abs() < 1e-9);
            prop_assert!((pir.spl[i] - expected_pir[i]).abs() < 1e-9);
        }

        let intervals = octave_intervals(2, &freq);
        let metrics = score(&freq, &intervals, &bundle.on_axis.spl, &lw.spl, &sp.spl, &pir.spl);
        prop_assert!(metrics.pref_score.is_finite());
        prop_assert!(metrics.lfx.is_finite());
    }

    #[test]
    fn lfx_stays_within_physical_log10_bounds(
        lw_level in 70.0_f64..95.0,
        sp_shift in -20.0_f64..10.0,
    ) {
        let freq = create_log_frequency_grid(200, 20.0, 20_000.0);
        let lw = Array1::from_elem(freq.len(), lw_level);
        // Smooth bass roll-off in SP
        let sp = freq.mapv(|f| lw_level + sp_shift - 12.0 * (80.0 / f).max(1.0).log2());
        let l = lfx(&freq, &lw, &sp);
        let first_above_300 = freq
            .iter()
            .copied()
            .find(|&f| f > 300.0)
            .unwrap_or(300.0);
        prop_assert!(l.is_finite());
        prop_assert!(
            l >= freq[0].log10() - 1e-6 && l <= first_above_300.log10() + 1e-6,
            "lfx out of [log10(f0), log10(first_above_300)]: {l}"
        );
    }

    #[test]
    fn bayesian_room_residual_weights_stay_in_unit_interval_and_respect_schroeder(
        room_db in 70.0_f64..95.0,
        anechoic_db in 70.0_f64..95.0,
        schroeder_hz in 120.0_f64..400.0,
    ) {
        let freq = create_log_frequency_grid(128, 20.0, 20_000.0);
        let on = flat_curve(&freq, anechoic_db);
        let lw = flat_curve(&freq, anechoic_db - 1.0);
        let er = flat_curve(&freq, anechoic_db - 4.0);
        let sp = flat_curve(&freq, anechoic_db - 7.0);
        let bundle = SpinoramaBundleBuilder::new()
            .on_axis(on)
            .listening_window(lw)
            .early_reflections(er)
            .sound_power(sp)
            .build()
            .expect("valid bundle");
        let room = flat_curve(&freq, room_db);
        let (residual, weights) =
            bayesian_room_residual(&room, &bundle.estimated_in_room, &bundle, schroeder_hz);
        prop_assert_eq!(residual.spl.len(), freq.len());
        prop_assert_eq!(weights.len(), freq.len());
        for (&f, &w) in freq.iter().zip(weights.iter()) {
            prop_assert!(w.is_finite() && (0.0..=1.0).contains(&w), "weight {w} out of [0,1] at {f} Hz");
            if f <= 0.75 * schroeder_hz {
                prop_assert!((w - 1.0).abs() < 1e-6, "below 0.8*fs should have weight 1, got {w}");
            }
        }
    }

    #[test]
    fn mic_phase_calibration_identity_is_noop_and_offset_subtracts(
        spl_in in 50.0_f64..100.0,
        phase_in in -180.0_f64..180.0,
        cal_mag in -5.0_f64..5.0,
        cal_phase in -90.0_f64..90.0,
    ) {
        let freq = create_log_frequency_grid(32, 20.0, 20_000.0);
        let base = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(32, spl_in),
            phase: Some(Array1::from_elem(32, phase_in)),
            ..Default::default()
        };

        let mut id_curve = base.clone();
        MicPhaseCalibration::identity(freq.clone())
            .apply_to_curve(&mut id_curve)
            .expect("identity calibration succeeds");
        for i in 0..32 {
            prop_assert!((id_curve.spl[i] - spl_in).abs() < 1e-9);
            prop_assert!((id_curve.phase.as_ref().unwrap()[i] - phase_in).abs() < 1e-9);
        }

        let cal = MicPhaseCalibration {
            freq: freq.clone(),
            mag_db: Array1::from_elem(32, cal_mag),
            phase_deg: Array1::from_elem(32, cal_phase),
            coherence: Array1::from_elem(32, 1.0),
        };
        let mut cal_curve = base;
        cal.apply_to_curve(&mut cal_curve).expect("cal succeeds");
        for i in 0..32 {
            prop_assert!((cal_curve.spl[i] - (spl_in - cal_mag)).abs() < 1e-9);
            prop_assert!((cal_curve.phase.as_ref().unwrap()[i] - (phase_in - cal_phase)).abs() < 1e-9);
        }
    }

    #[test]
    fn clamp_positive_only_caps_upper_and_keeps_negatives(
        vals in prop::collection::vec(-50.0_f64..50.0, 1..=64),
        max_db in 0.0_f64..24.0,
    ) {
        let arr = Array1::from_vec(vals.clone());
        let clamped = clamp_positive_only(&arr, max_db);
        prop_assert_eq!(clamped.len(), arr.len());
        for (&orig, &out) in vals.iter().zip(clamped.iter()) {
            prop_assert!(out <= max_db + 1e-12);
            if orig <= max_db {
                prop_assert!((out - orig).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn sanitize_dir_name_never_contains_path_separators(raw in ".*") {
        let s = sanitize_dir_name(&raw);
        prop_assert!(!s.contains('/') && !s.contains('\\'));
    }

    #[test]
    fn parse_rew_header_never_panics_on_arbitrary_text(text in "[\\x00-\\x7f]{0,512}") {
        let _ = parse_rew_header(&text);
    }
}
