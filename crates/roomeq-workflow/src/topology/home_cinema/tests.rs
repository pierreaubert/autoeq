#[cfg(test)]
pub(super) mod post_dsp_level_tests {

    use super::super::helpers::average_spl;
    use roomeq_engine::Curve;
    
    
    
    use std::collections::HashMap;

    fn curve(level: f64) -> Curve {
        let frequencies = ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0, 400.0];
        Curve {
            spl: ndarray::Array1::from_elem(frequencies.len(), level),
            phase: Some(ndarray::Array1::zeros(frequencies.len())),
            freq: frequencies,
            ..Curve::default()
        }
    }

    #[test]
    fn common_post_eq_preserves_inherited_crossover_cancellation() {
        let config = roomeq_model::RoomConfig::default();
        let main = curve(0.0);
        let mut bass = main.clone();
        bass.phase.as_mut().unwrap().fill(160.0);
        let before =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .unwrap();
        let filters = [math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            6.0,
        )];
        let transfer =
            roomeq_engine::response::compute_peq_complex_response(&filters, &main.freq, 48_000.0);
        let main_after = roomeq_engine::response::apply_complex_response(&main, &transfer);
        let bass_after = roomeq_engine::response::apply_complex_response(&bass, &transfer);
        let after = super::super::post::post_eq_crossover_cancellation(
            &config,
            "L",
            &main_after,
            &bass_after,
            80.0,
        )
        .unwrap();
        let sum_before = roomeq_engine::topology::complex_sum_mains(&[&main, &bass]);
        let sum_after = roomeq_engine::topology::complex_sum_mains(&[&main_after, &bass_after]);
        assert!((after.final_db - before.final_db).abs() < 1e-9);
        assert!((sum_after.spl[2] - sum_before.spl[2] - 6.0).abs() < 1e-9);
        assert!(!before.accepted && !after.accepted);
    }

    #[test]
    fn post_eq_cancellation_checks_mismatched_grids_and_missing_phase() {
        let config = roomeq_model::RoomConfig::default();
        let main = curve(0.0);
        let mut bass = Curve {
            freq: ndarray::array![20.0, 80.0, 200.0, 400.0],
            spl: ndarray::Array1::from_elem(4, -12.0),
            phase: Some(ndarray::Array1::from_elem(4, 180.0)),
            ..Curve::default()
        };
        let before =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .expect("different grids still provide cancellation evidence");
        assert!(before.accepted);
        // A sub boost brings the opposite-phase branches closer in level.
        // The old Post-EQ screening silently lost this evidence on unequal grids.
        bass.spl.fill(-6.0);
        let after =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .expect("boosted sub must also be assessed");
        assert!(!after.accepted);
        assert!(after.final_db > 6.0);
        bass.phase = None;
        assert!(
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .is_none()
        );
    }

    #[test]
    fn calibration_uses_shared_passband_not_bass_correction_bounds() {
        let mut left = Curve {
            freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
            spl: ndarray::Array1::from_elem(192, 80.0),
            ..Curve::default()
        };
        let mut right = left.clone();
        for ((frequency, left_level), right_level) in left
            .freq
            .iter()
            .zip(left.spl.iter_mut())
            .zip(right.spl.iter_mut())
        {
            // Different room bass must not turn into broadband level trims.
            if *frequency < 200.0 {
                *left_level += 10.0;
                *right_level -= 10.0;
            }
            // A limited-band surround need not extend to 16 or 20 kHz.
            if *frequency > 4_000.0 {
                *right_level -= 50.0;
            }
        }
        let roles = vec!["L".to_string(), "R".to_string()];
        let curves = HashMap::from([("L".into(), left), ("R".into(), right)]);
        let band = super::super::main::main_level_alignment_band(&curves, &roles, 120.0).unwrap();
        assert!(band.0 >= 240.0 && band.1 <= 2_000.0);
        assert!(band.1 >= 2.0 * band.0);
        assert!((average_spl(&curves["L"], band) - average_spl(&curves["R"], band)).abs() < 0.01);
    }

    #[test]
    fn calibration_refuses_disjoint_passbands_instead_of_using_eq_bounds() {
        let mut low = curve(80.0);
        low.freq = ndarray::array![20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
        let mut high = curve(80.0);
        high.freq = ndarray::array![500.0, 800.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];
        let curves = HashMap::from([("L".into(), low), ("R".into(), high)]);
        assert!(
            super::super::main::main_level_alignment_band(&curves, &["L".into(), "R".into()], 80.0)
                .is_err()
        );
    }

    #[test]
    fn calibration_ignores_bass_mode_below_search_range() {
        // Measured 2.2_genelec mains carry a +20 dB room mode near 41 Hz.
        // The mode sits below twice the crossover, so it must not set the
        // passband reference and veto the shared midrange octave.
        let mut left = Curve {
            freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
            spl: ndarray::Array1::from_elem(192, 80.0),
            ..Curve::default()
        };
        for (frequency, level) in left.freq.iter().zip(left.spl.iter_mut()) {
            if *frequency < 60.0 {
                *level += 20.0;
            }
        }
        let right = left.clone();
        let curves = HashMap::from([("L".into(), left), ("R".into(), right)]);
        let band =
            super::super::main::main_level_alignment_band(&curves, &["L".into(), "R".into()], 72.0)
                .unwrap();
        assert!(band.0 >= 144.0 && band.1 <= 2_000.0);
        assert!(band.1 >= 2.0 * band.0);
    }

}


