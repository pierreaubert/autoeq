
/// Expand one optimization band per acoustic band to the physical drivers
/// that comprise each band. Parallel drivers share the same linearization
/// limits; physical driver count is not the crossover-band count.
pub(super) fn expand_acoustic_optimization_bands(
    acoustic_bands: &[Vec<usize>],
    acoustic_ranges: &[(f64, f64)],
    driver_count: usize,
    fallback: (f64, f64),
) -> Vec<(f64, f64)> {
    let mut expanded = vec![fallback; driver_count];
    for (band_index, members) in acoustic_bands.iter().enumerate() {
        let range = acoustic_ranges.get(band_index).copied().unwrap_or(fallback);
        for &driver_index in members {
            if let Some(driver_range) = expanded.get_mut(driver_index) {
                *driver_range = range;
            }
        }
    }
    expanded
}

pub(super) fn initial_crossover_frequencies(
    n_drivers: usize,
    fixed_frequencies: Option<&[f64]>,
    frequency_range: Option<(f64, f64)>,
) -> Vec<f64> {
    if let Some(frequencies) = fixed_frequencies {
        return frequencies.to_vec();
    }
    let (minimum, maximum) = frequency_range.unwrap_or((80.0, 3_000.0));
    (0..n_drivers.saturating_sub(1))
        .map(|_| (minimum * maximum).sqrt())
        .collect()
}

#[cfg(test)]
pub(super) mod tests {

    use super::super::{
        helpers::expand_acoustic_optimization_bands, helpers::initial_crossover_frequencies,
    };
    use crate::eq::optimize_channel_eq_detailed;
    use crate::group::flat_loss_score;
    use math_audio_iir_fir::BiquadFilterType;
    use roomeq_model::{CorrectionBandPolicy, OptimizerConfig};

    #[test]
    fn internal_room_null_does_not_truncate_sub_alignment_band() {
        let curve = crate::Curve {
            freq: ndarray::array![20.0, 30.0, 35.0, 50.0, 80.0, 130.0, 180.0, 200.0],
            spl: ndarray::array![80.0, 85.0, 60.0, 40.0, 82.0, 68.0, 45.0, 20.0],
            ..Default::default()
        };
        let config = roomeq_model::OptimizerConfig {
            min_freq: 20.0,
            max_freq: 16_000.0,
            ..Default::default()
        };
        assert_eq!(
            crate::config_adapter::bounded_sub_eq_max(&curve, &config),
            130.0
        );
    }

    #[test]
    fn parallel_drivers_share_their_acoustic_band_limits() {
        let ranges = vec![(20.0, 240.0), (120.0, 20_000.0)];
        let expanded = expand_acoustic_optimization_bands(
            &[vec![0, 1], vec![2]],
            &ranges,
            3,
            (20.0, 20_000.0),
        );
        assert_eq!(
            expanded,
            vec![(20.0, 240.0), (20.0, 240.0), (120.0, 20_000.0)]
        );
    }

    #[test]
    fn fixed_crossover_frequencies_seed_the_pre_score_model() {
        assert_eq!(
            initial_crossover_frequencies(2, Some(&[120.0]), None),
            vec![120.0]
        );
    }

    #[test]
    fn sub_eq_band_excludes_steep_stopband_tail() {
        use ndarray::Array1;
        // Flat useful bass to ~150 Hz, then a steep roll-off tail to ~250 Hz
        // mimicking the audited 2.2 sub measurements.
        let freq = Array1::from_vec(vec![
            20.0, 30.0, 50.0, 80.0, 100.0, 130.0, 150.0, 180.0, 210.0, 249.0,
        ]);
        let spl = Array1::from_vec(vec![
            80.0, 80.0, 80.0, 80.0, 80.0, 79.0, 78.0, 60.0, 45.0, 30.0,
        ]);
        let combined = crate::Curve {
            freq,
            spl,
            phase: None,
            ..Default::default()
        };
        let config = roomeq_model::OptimizerConfig {
            min_freq: 20.0,
            max_freq: 16_000.0,
            ..Default::default()
        };
        let bounded = crate::config_adapter::bounded_sub_eq_max(&combined, &config);
        assert!(
            bounded < 249.0,
            "shared sub EQ must stop before the measurement tail, got {bounded:.1} Hz"
        );
        assert!(
            bounded >= 100.0,
            "shared sub EQ must keep the useful bass band, got {bounded:.1} Hz"
        );
    }

    #[test]
    fn explicit_correction_band_limits_filters_but_not_observation_score() {
        let curve = crate::Curve {
            freq: ndarray::array![20.0, 40.0, 1000.0, 16_000.0, 20_000.0],
            spl: ndarray::array![10.0, 0.0, 0.0, 0.0, -10.0],
            ..Default::default()
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 20_000.0,
            correction_band: Some(CorrectionBandPolicy {
                min_hz: 40.0,
                max_hz: 16_000.0,
                allow_natural_rolloff: true,
            }),
            num_filters: 1,
            max_iter: 8,
            population: 8,
            seed: Some(7),
            ..Default::default()
        };

        let observation_score = flat_loss_score(&curve, config.min_freq, config.max_freq);
        let active_score = flat_loss_score(&curve, 40.0, 16_000.0);
        assert!(
            observation_score > active_score,
            "out-of-band source response must remain visible to the observation score"
        );

        let result = optimize_channel_eq_detailed(&curve, &config, None, 48_000.0)
            .expect("bounded correction-band optimization should succeed");
        // This deliberately sparse grid cannot warrant any configured peak
        // bandwidth. Retain its uncorrected response and the actual refusal.
        assert!(result.filters.is_empty());
        assert!(result.optimizer_evidence.iter().any(|run| {
            !run.selected_for_output
                && !run.converged
                && !run.best_effort
                && run.status.contains("measurement resolution")
        }));
        assert!(result.filters.iter().all(|filter| {
            (40.0..=16_000.0).contains(&filter.freq)
                && !matches!(
                    filter.filter_type,
                    BiquadFilterType::Highpass
                        | BiquadFilterType::Lowpass
                        | BiquadFilterType::HighpassVariableQ
                )
        }));
    }
}
