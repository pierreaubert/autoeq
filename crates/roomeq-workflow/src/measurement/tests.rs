
use autoeq_core::phase_utils::reconstruct_minimum_phase;
use ndarray::Array1;
use roomeq_model::Curve;
use roomeq_model::MeasurementRef;
use roomeq_model::MeasurementSource;
use std::path::Path;

use super::cap::cap_measurement_curve;
use super::cap::cap_source_curve;
use super::consts::DEFAULT_FREQUENCY_SAMPLES;
use super::load::load_curve_from_csv;
use super::load::load_curve_from_csv_with_frequency_samples;
use super::load::load_measurement;
use super::load::load_source;
use super::load::load_source_individual_with_frequency_samples;
use super::load::load_source_with_frequency_samples;
use super::load::load_source_with_individual_with_frequency_samples;
use super::helpers::interpolate_linear_values;

use super::*;
use roomeq_model::MeasurementSingle;

#[test]
fn conditioning_resolution_records_upper_smoothing_without_erasing_bass_support() {
    let grid = Array1::from_iter((0..=960).map(|index| 20.0 * 2.0_f64.powf(index as f64 / 96.0)));
    let original = Curve {
        spl: Array1::zeros(grid.len()),
        freq: grid,
        ..Default::default()
    };
    let conditioned = cap_measurement_curve(original.clone(), 128);
    let resolution = conditioned.retained_resolution();
    assert_eq!(
        resolution.width_octaves(80.0),
        original.retained_resolution().width_octaves(80.0)
    );
    assert_eq!(resolution.width_octaves(1000.0), Some(0.5));
    assert!(resolution.max_peak_q(80.0, 48000.0, 0.0).unwrap() > 6.0);
}

#[test]
fn curve_only_workflow_load_refuses_disjoint_support() {
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Inline(autoeq_core::InlineMeasurement {
            frequencies: vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
            magnitude_db: vec![80.0; 6],
            phase_deg: None,
            name: None,
            wav_path: None,
            csv_path: None,
        }),
        speaker_name: None,
        provenance: autoeq_core::MeasurementProvenance {
            valid_bands_hz: vec![[100.0, 200.0], [500.0, 600.0]],
            ..Default::default()
        },
    });
    assert!(autoeq_measurements::read::load_source_individual_with_support(&source).is_ok());
    // Single-curve and averaging loaders cannot carry the internal gap:
    // a bare Curve has no validity mask, so they keep refusing.
    for result in [
        load_source_with_frequency_samples(&source, 64).map(|_| ()),
        load_source_individual_with_frequency_samples(&source, 64).map(|_| ()),
    ] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("support-aware correction path")
        );
    }
    // The support-aware conditioning path accepts: each segment is
    // conditioned independently and gap bins are retained as display
    // samples only.
    let (representative, individual) =
        load_source_with_individual_with_frequency_samples(&source, 64).unwrap();
    assert!(!individual.is_empty());
    let gap_bins: Vec<_> = representative
        .freq
        .iter()
        .copied()
        .filter(|f| *f > 200.0 && *f < 500.0)
        .collect();
    assert_eq!(gap_bins, vec![300.0, 400.0]);
    for curve in std::iter::once(&representative).chain(individual.iter()) {
        assert!(curve.freq.iter().any(|f| *f == 100.0));
        assert!(curve.freq.iter().any(|f| *f == 600.0));
    }
}

#[test]
fn roadmap_dense_loading_does_not_smooth_unusable_samples_into_valid_band() {
    let mut loaded = Vec::new();
    for outside in [40.0, 120.0] {
        let frequencies: Vec<_> = (1..=1000).map(|i| i as f64 * 10.0).collect();
        let magnitude_db = frequencies
            .iter()
            .map(|f| {
                if (1000.0..=2000.0).contains(f) {
                    80.0
                } else {
                    outside
                }
            })
            .collect();
        let source = MeasurementSource::Single(MeasurementSingle {
            measurement: MeasurementRef::Inline(autoeq_core::InlineMeasurement {
                frequencies,
                magnitude_db,
                phase_deg: None,
                name: None,
                wav_path: None,
                csv_path: None,
            }),
            speaker_name: None,
            provenance: autoeq_core::MeasurementProvenance {
                valid_band_hz: Some([1000.0, 2000.0]),
                ..Default::default()
            },
        });
        let curve = load_source_with_frequency_samples(&source, 64).unwrap();
        let individuals = load_source_individual_with_frequency_samples(&source, 64).unwrap();
        let (representative, combined_individuals) =
            load_source_with_individual_with_frequency_samples(&source, 64).unwrap();
        assert_eq!(individuals.len(), 1);
        assert_eq!(combined_individuals.len(), 1);
        for other in [&individuals[0], &representative, &combined_individuals[0]] {
            assert_eq!(other.freq, curve.freq);
            assert_eq!(other.spl, curve.spl);
            assert_eq!(other.phase, curve.phase);
        }
        assert!(curve.freq[0] < 1000.0 && *curve.freq.last().unwrap() > 2000.0);
        let usable = curve.select_frequency_band([1000.0, 2000.0]).unwrap();
        loaded.push(usable);
    }
    assert_eq!(loaded[0].freq, loaded[1].freq);
    let worst_difference = loaded[0]
        .spl
        .iter()
        .zip(loaded[1].spl.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        worst_difference < 1e-9,
        "unusable data contaminated dense loading by {worst_difference} dB"
    );
}

#[test]
fn roadmap_dense_loading_preserves_metadata_and_isolates_phase() {
    let mut results = Vec::new();
    for outside in [40.0, 120.0] {
        let freq = Array1::from_iter((1..=1000).map(|i| i as f64 * 10.0));
        let curve = Curve {
            spl: freq.mapv(|f| {
                if (1000.0..=2000.0).contains(&f) {
                    80.0
                } else {
                    outside
                }
            }),
            phase: Some(freq.mapv(|f| -f * 0.36)),
            coherence: Some(freq.mapv(|f| 0.5 + f / 20000.0)),
            noise_floor_db: Some(freq.mapv(|f| -80.0 + f / 1000.0)),
            freq,
            ..Default::default()
        };
        let expected =
            cap_measurement_curve(curve.select_frequency_band([1000.0, 2000.0]).unwrap(), 64);
        let merged = cap_source_curve(curve, 64, Some([1000.0, 2000.0])).unwrap();
        merged.validate("test merged metadata").unwrap();
        assert!(merged.min_phase.is_none());
        assert!(merged.excess_phase.is_none());
        assert!(merged.excess_delay_ms.is_none());
        let usable = merged.select_frequency_band([1000.0, 2000.0]).unwrap();
        assert_eq!(usable.freq, expected.freq);
        assert_eq!(usable.spl, expected.spl);
        assert_eq!(usable.phase, expected.phase);
        assert_eq!(usable.coherence, expected.coherence);
        assert_eq!(usable.noise_floor_db, expected.noise_floor_db);
        results.push(usable);
    }
    assert_eq!(results[0].phase, results[1].phase);
    assert_eq!(results[0].coherence, results[1].coherence);
    assert_eq!(results[0].noise_floor_db, results[1].noise_floor_db);
}

#[test]
fn roadmap_dense_loading_requires_usable_samples_and_preserves_legacy_path() {
    let curve = Curve {
        freq: Array1::from_vec(vec![100.0, 1000.0, 2000.0]),
        spl: Array1::from_vec(vec![70.0, 80.0, 75.0]),
        ..Default::default()
    };
    for band in [[3000.0, 4000.0], [900.0, 1100.0]] {
        assert!(cap_source_curve(curve.clone(), 2, Some(band)).is_err());
    }
    let expected = cap_measurement_curve(curve.clone(), 2);
    let actual = cap_source_curve(curve, 2, None).unwrap();
    assert_eq!(actual.freq, expected.freq);
    assert_eq!(actual.spl, expected.spl);
    assert_eq!(actual.phase, expected.phase);
}

fn write_measurement(directory: &Path) -> std::path::PathBuf {
    let path = directory.join("measurement.csv");
    std::fs::write(&path, "frequency,spl\n20,70\n100,71\n1000,69\n").unwrap();
    path
}

#[test]
fn sub_measurement_keeps_every_native_bin_and_measured_phase() {
    let frequencies = Array1::logspace(10.0, 10.0_f64.log10(), 250.0_f64.log10(), 1000);
    let curve = Curve {
        spl: frequencies.mapv(|frequency| 80.0 + (frequency * 0.7).sin()),
        phase: Some(frequencies.mapv(|frequency| -frequency * 7.2)),
        freq: frequencies,
        ..Default::default()
    };
    let capped = cap_measurement_curve(curve.clone(), 32);
    assert_eq!(capped.freq, curve.freq);
    assert_eq!(capped.spl, curve.spl);
    assert_eq!(capped.phase, curve.phase);
}

#[test]
fn dense_and_sparse_sampling_preserve_narrow_resonance() {
    // F01: the same continuous transfer sampled at 1 Hz and 0.5 Hz must
    // yield comparable loaded maxima. Gaussian peak: 82 Hz, 12 dB, sigma 0.5 Hz.
    let directory = tempfile::tempdir().unwrap();
    let sparse_path = directory.path().join("sparse.csv");
    let dense_path = directory.path().join("dense.csv");
    let mut sparse_csv = String::from("frequency,spl\n");
    for i in 0..=180 {
        let f = 20.0 + i as f64;
        let spl = 80.0 + 12.0 * (-0.5 * ((f - 82.0) / 0.5).powi(2)).exp();
        sparse_csv.push_str(&format!("{f},{spl}\n"));
    }
    let mut dense_csv = String::from("frequency,spl\n");
    for i in 0..=360 {
        let f = 20.0 + i as f64 / 2.0;
        let spl = 80.0 + 12.0 * (-0.5 * ((f - 82.0) / 0.5).powi(2)).exp();
        dense_csv.push_str(&format!("{f},{spl}\n"));
    }
    std::fs::write(&sparse_path, sparse_csv).unwrap();
    std::fs::write(&dense_path, dense_csv).unwrap();

    let sparse = load_curve_from_csv(&sparse_path).unwrap();
    let dense = load_curve_from_csv(&dense_path).unwrap();
    let sparse_max = sparse.spl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dense_max = dense.spl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        sparse_max > 88.0,
        "sparse input should preserve the 12 dB peak, got {sparse_max}"
    );
    assert!(
        dense_max > 88.0,
        "dense input erased the narrow resonance, got {dense_max}"
    );
    assert!(
        (sparse_max - dense_max).abs() < 3.0,
        "density-dependent loss: sparse {sparse_max} vs dense {dense_max}"
    );
}

#[test]
fn workflow_measurement_adapters_load_csv_ref_and_source() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_measurement(directory.path());

    let direct = load_curve_from_csv(&path).unwrap();
    let measurement = MeasurementRef::Path(path);
    let referenced = load_measurement(&measurement).unwrap();
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement,
        speaker_name: Some("left".to_string()),
        provenance: Default::default(),
    });
    let combined = load_source(&source).unwrap();

    assert_eq!(direct.freq, referenced.freq);
    assert_eq!(referenced.spl, combined.spl);
}

#[test]
fn oversized_measurements_are_smoothed_to_room_eq_grid() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dense-measurement.csv");
    let mut csv = String::from("frequency,spl,phase\n");
    for index in 0..=400 {
        let fraction = index as f64 / 400.0;
        let frequency = 20.0 * 1000.0_f64.powf(fraction);
        let spl = 80.0 + 3.0 * (frequency / 1_000.0).log10();
        let phase = 15.0 * fraction;
        csv.push_str(&format!("{frequency},{spl},{phase}\n"));
    }
    std::fs::write(&path, csv).unwrap();

    let curve = load_curve_from_csv(&path).unwrap();

    let expected_len = room_eq_hybrid_frequency_grid(DEFAULT_FREQUENCY_SAMPLES).len();
    assert!(curve.freq.len() >= expected_len);
    assert_eq!(curve.spl.len(), curve.freq.len());
    assert_eq!(curve.phase.as_ref().unwrap().len(), curve.freq.len());
    assert!((curve.freq[0] - ROOM_EQ_RESAMPLE_MIN_FREQ_HZ).abs() < 1e-12);
    assert!((curve.freq.last().copied().unwrap() - ROOM_EQ_RESAMPLE_MAX_FREQ_HZ).abs() < 1e-9);

    assert!(
        curve
            .freq
            .windows(2)
            .into_iter()
            .all(|pair| pair[1] > pair[0])
    );
    for index in 0..=400 {
        let native = 20.0 * 1000.0_f64.powf(index as f64 / 400.0);
        if native <= 500.0 {
            assert!(
                curve
                    .freq
                    .iter()
                    .any(|&frequency| (frequency - native).abs() < 1e-8)
            );
        }
    }
    let high: Vec<_> = curve
        .freq
        .iter()
        .copied()
        .filter(|&frequency| frequency > 2000.0)
        .collect();
    let high_ratio = high[1] / high[0];
    let default_ratio = (ROOM_EQ_RESAMPLE_MAX_FREQ_HZ / ROOM_EQ_RESAMPLE_MIN_FREQ_HZ)
        .powf(1.0 / (DEFAULT_FREQUENCY_SAMPLES - 1) as f64);
    assert!((high_ratio - default_ratio).abs() < 0.002);
}

#[test]
fn oversized_measurements_use_custom_room_eq_grid() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("dense-measurement.csv");
    let mut csv = String::from("frequency,spl\n");
    for index in 0..=400 {
        let fraction = index as f64 / 400.0;
        let frequency = 20.0 * 1000.0_f64.powf(fraction);
        let spl = 80.0 + 3.0 * (frequency / 1_000.0).log10();
        csv.push_str(&format!("{frequency},{spl}\n"));
    }
    std::fs::write(&path, csv).unwrap();

    let curve = load_curve_from_csv_with_frequency_samples(&path, 64).unwrap();

    let expected_len = room_eq_hybrid_frequency_grid(64).len();
    assert!(curve.freq.len() >= expected_len);
    assert_eq!(curve.spl.len(), curve.freq.len());
    assert!((curve.freq[0] - ROOM_EQ_RESAMPLE_MIN_FREQ_HZ).abs() < 1e-12);
    assert!((curve.freq.last().copied().unwrap() - ROOM_EQ_RESAMPLE_MAX_FREQ_HZ).abs() < 1e-9);
}

#[test]
fn small_measurements_keep_their_original_grid() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_measurement(directory.path());

    let curve = load_curve_from_csv(&path).unwrap();

    assert_eq!(curve.freq.to_vec(), vec![20.0, 100.0, 1000.0]);
    assert_eq!(curve.spl.to_vec(), vec![70.0, 71.0, 69.0]);
}

#[test]
fn workflow_measurement_adapters_preserve_operation_context() {
    let missing = Path::new("missing-measurement.csv");
    assert!(
        load_curve_from_csv(missing)
            .unwrap_err()
            .to_string()
            .contains("failed to load measurement curve")
    );
    assert!(
        load_measurement(&MeasurementRef::Path(missing.to_path_buf()))
            .unwrap_err()
            .to_string()
            .contains("failed to load measurement")
    );
}

#[test]
fn phase_reconstruction_preserves_delay_and_excess_phase() {
    let frequencies =
        Array1::from_iter((0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)));
    let delay_ms = 2.5;
    let spl = Array1::from_elem(401, 80.0);
    let minimum_phase = reconstruct_minimum_phase(&frequencies, &spl);
    let base_excess = frequencies.mapv(|frequency| (frequency / 300.0).ln().sin() * 4.0);
    let sum_frequency = frequencies.sum();
    let sum_excess = base_excess.sum();
    let sum_frequency_squared = frequencies.mapv(|frequency| frequency * frequency).sum();
    let sum_frequency_excess = frequencies
        .iter()
        .zip(base_excess.iter())
        .map(|(&frequency, &excess)| frequency * excess)
        .sum::<f64>();
    let count = frequencies.len() as f64;
    let slope = (count * sum_frequency_excess - sum_frequency * sum_excess)
        / (count * sum_frequency_squared - sum_frequency * sum_frequency);
    let intercept = (sum_excess - slope * sum_frequency) / count;
    let excess = Array1::from_iter(
        frequencies
            .iter()
            .zip(base_excess.iter())
            .map(|(&frequency, &value)| value - slope * frequency - intercept),
    );
    let total_phase = &minimum_phase
        + &frequencies.mapv(|frequency| -360.0 * frequency * delay_ms / 1_000.0)
        + &excess;
    let phase = total_phase.mapv(|value| ((value + 180.0).rem_euclid(360.0)) - 180.0);
    let curve = Curve {
        freq: frequencies,
        spl,
        phase: Some(phase),
        ..Default::default()
    };
    let resampled = cap_measurement_curve(curve.clone(), DEFAULT_FREQUENCY_SAMPLES);

    let estimated_delay = resampled.excess_delay_ms.unwrap();
    assert!(
        (estimated_delay - delay_ms).abs() < 0.05,
        "expected {delay_ms} ms, got {estimated_delay} ms"
    );
    let reconstructed_excess = resampled.excess_phase.unwrap();
    let expected_excess = interpolate_linear_values(&resampled.freq, &curve.freq, &excess);
    for (&actual, &expected) in reconstructed_excess.iter().zip(expected_excess.iter()) {
        assert!((actual - expected).abs() < 0.1);
    }
}

#[test]
fn phase_wrapping_is_unwrapped_before_resampling() {
    let frequencies =
        Array1::from_iter((0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)));
    let phase = frequencies.mapv(|frequency| {
        let unwrapped = -360.0 * frequency * 0.001;
        ((unwrapped + 180.0).rem_euclid(360.0)) - 180.0
    });
    let curve = Curve {
        freq: frequencies,
        spl: Array1::from_elem(401, 80.0),
        phase: Some(phase),
        ..Default::default()
    };
    let resampled = cap_measurement_curve(curve, DEFAULT_FREQUENCY_SAMPLES);
    let phase = resampled.phase.unwrap();
    let max_delta = phase
        .as_slice()
        .unwrap()
        .get(..=245)
        .unwrap()
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .fold(0.0, f64::max);
    assert!(max_delta < 20.0, "phase contains a {max_delta} degree jump");
}

#[test]
fn sparse_measurements_are_not_extrapolated() {
    let curve = Curve {
        freq: Array1::from_vec(vec![80.0, 200.0, 1_000.0, 8_000.0]),
        spl: Array1::from_vec(vec![80.0, 81.0, 79.0, 78.0]),
        ..Default::default()
    };
    let capped = cap_measurement_curve(curve, 2);
    assert_eq!(capped.freq[0], 80.0);
    assert_eq!(capped.freq.last().copied(), Some(8_000.0));
    assert!(
        capped
            .freq
            .iter()
            .all(|&frequency| (80.0..=8_000.0).contains(&frequency))
    );
}

#[test]
fn missing_phase_remains_magnitude_only() {
    let curve = Curve {
        freq: Array1::from_iter(
            (0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)),
        ),
        spl: Array1::from_elem(401, 80.0),
        phase: None,
        ..Default::default()
    };
    let capped = cap_measurement_curve(curve, DEFAULT_FREQUENCY_SAMPLES);
    assert!(capped.phase.is_none());
    assert!(capped.min_phase.is_none());
    assert!(capped.excess_phase.is_none());
    assert!(capped.excess_delay_ms.is_none());
}

#[test]
fn phase_reconstruction_preserves_polarity_intercept_and_unwrapped_delay() {
    let frequencies =
        Array1::from_iter((0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)));
    let delay_ms = 3.2;
    let spl = Array1::from_elem(401, 80.0);
    // Polarity-inverted (180°) already-unwrapped phase with 3.2 ms propagation delay
    let unwrapped_inverted =
        frequencies.mapv(|f| 180.0 - 360.0 * f * (delay_ms / 1_000.0));
    let curve = Curve {
        freq: frequencies,
        spl,
        phase: Some(unwrapped_inverted),
        ..Default::default()
    };
    let resampled = cap_measurement_curve(curve, DEFAULT_FREQUENCY_SAMPLES);
    let est_delay = resampled.excess_delay_ms.expect("delay populated");
    assert!(
        (est_delay - delay_ms).abs() < 0.05,
        "expected {delay_ms} ms delay, got {est_delay} ms"
    );
    let phase = resampled.phase.expect("phase populated");
    for (&f, &p) in resampled.freq.iter().zip(phase.iter()) {
        let expected = -180.0 - 360.0 * f * (delay_ms / 1_000.0);
        // Compare modulo 360° so +180° and -180° polarity representations match
        let diff = ((p - expected + 180.0).rem_euclid(360.0)) - 180.0;
        assert!(
            diff.abs() < 1.0,
            "polarity lost at {f} Hz: got {p}°, expected {expected}° (mod-360 diff={diff}°)"
        );
    }
}
