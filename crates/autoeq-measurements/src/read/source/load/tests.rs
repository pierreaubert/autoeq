
use super::coherent_average_contract::CoherentAverageContract;
use super::coherent_average_contract::coherent_average_measurement;
use super::load_measurement;
use super::load_measurement_strict;
use super::load_source;
use super::load_source_detailed;
use super::load_source_individual;
use super::load_source_individual_with_support;
use super::load_source_unaligned;
use super::load_source_with_individual;
use super::helpers::average_curves_power_domain;
use super::snapshot_source;
use super::types::CurveSupport;
use super::types::SeatProvenance;

use super::super::inline_measurement::InlineMeasurement;
use super::super::measurement_ref::MeasurementRef;
use super::super::measurement_single::MeasurementSingle;
use super::super::measurement_source::MeasurementSource;
use super::super::types::MeasurementMultiple;
use super::*;
use ndarray::Array1;

fn sample_inline() -> InlineMeasurement {
    InlineMeasurement {
        frequencies: vec![100.0, 1000.0, 10000.0],
        magnitude_db: vec![80.0, 75.0, 70.0],
        phase_deg: Some(vec![0.0, 45.0, 90.0]),
        name: Some("inline".to_string()),
        wav_path: None,
        csv_path: None,
    }
}

fn sample_curve(spl_offset: f64) -> Curve {
    Curve {
        freq: Array1::from(vec![100.0, 1000.0, 10000.0]),
        spl: Array1::from(vec![
            80.0 + spl_offset,
            75.0 + spl_offset,
            70.0 + spl_offset,
        ]),
        phase: None,
        ..Default::default()
    }
}

#[test]
fn power_average_retains_original_grid_resolution_after_alignment() {
    let coarse = sample_curve(0.0);
    let grid = Array1::linspace(100.0, 10000.0, 2048);
    let aligned = interpolate_log_space(&grid, &coarse);
    let dense = Curve {
        freq: grid,
        spl: Array1::zeros(2048),
        ..Default::default()
    };
    let averaged = average_curves_power_domain(&[aligned, dense]);
    assert_eq!(
        averaged.retained_resolution().width_octaves(1000.0),
        coarse.retained_resolution().width_octaves(1000.0)
    );
}

#[test]
fn snapshot_source_preserves_full_curve_metadata_and_roundtrip_without_reopening() {
    let mut curve = Curve {
        freq: vec![40.0, 80.0, 160.0].into(),
        spl: vec![80.0, 84.0, 80.0].into(),
        phase: Some(vec![0.0, -10.0, -20.0].into()),
        coherence: Some(vec![0.9; 3].into()),
        noise_floor_db: Some(vec![20.0; 3].into()),
        ..Default::default()
    };
    let provenance = autoeq_core::MeasurementProvenance {
        capture_kind: autoeq_core::ProvenanceCaptureKind::StationaryIr,
        calibration_id: Some("declared-cal".into()),
        timing_reference_id: Some("declared-time".into()),
        ..Default::default()
    };
    for multiple in [false, true] {
        let reference = MeasurementRef::Loaded {
            original: Box::new(MeasurementRef::Named {
                path: "/Volumes/home_tmp/tmp/absent-snapshot-source.csv".into(),
                name: Some("seat-label".into()),
            }),
            loaded_response: Box::new(curve.clone()),
        };
        let source = if multiple {
            MeasurementSource::Multiple(MeasurementMultiple {
                measurements: vec![reference],
                speaker_name: Some("speaker".into()),
                provenance: provenance.clone(),
                estimated_position: None,
            })
        } else {
            MeasurementSource::Single(MeasurementSingle {
                measurement: reference,
                speaker_name: Some("speaker".into()),
                provenance: provenance.clone(),
            })
        };
        let frozen = snapshot_source(&source).unwrap();
        let encoded = serde_json::to_value(&frozen).unwrap();
        let decoded: MeasurementSource = serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(decoded.provenance(), provenance);
        assert_eq!(decoded.speaker_name(), Some("speaker"));
        assert_eq!(
            serde_json::to_value(load_source_unaligned(&decoded).unwrap()[0].clone()).unwrap(),
            serde_json::to_value(&curve).unwrap()
        );
        assert_eq!(
            serde_json::to_value(snapshot_source(&decoded).unwrap()).unwrap(),
            encoded
        );
        curve.spl[1] += 1.0;
    }
}

#[test]
fn snapshot_source_refuses_malformed_phase_before_freezing() {
    let mut inline = sample_inline();
    inline.phase_deg = Some(vec![0.0]);
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Inline(inline),
        speaker_name: None,
        provenance: Default::default(),
    });
    assert!(snapshot_source(&source).is_err());
}

#[test]
fn load_measurement_inline_ok() {
    let m = MeasurementRef::Inline(sample_inline());
    let curve = load_measurement(&m).unwrap();
    assert_eq!(curve.freq.len(), 3);
    assert_eq!(curve.spl[0], 80.0);
    assert!(curve.phase.is_some());
}

#[test]
fn load_measurement_inline_ignores_mismatched_phase() {
    let mut inline = sample_inline();
    inline.phase_deg = Some(vec![0.0, 45.0]);
    let curve = load_measurement(&MeasurementRef::Inline(inline)).unwrap();
    assert!(curve.phase.is_none());
}

#[test]
fn load_measurement_inline_rejects_mismatched_lengths() {
    let mut inline = sample_inline();
    inline.magnitude_db.push(65.0);
    let result = load_measurement(&MeasurementRef::Inline(inline));
    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("mismatched lengths")
    );
}

#[test]
fn load_measurement_rejects_single_bin_and_non_finite_inline_data() {
    for (frequencies, magnitude_db) in [
        (vec![100.0], vec![80.0]),
        (vec![100.0, f64::NAN], vec![80.0, 81.0]),
        (vec![100.0, f64::INFINITY], vec![80.0, 81.0]),
        (vec![100.0, 1_000.0], vec![80.0, f64::NEG_INFINITY]),
    ] {
        let inline = InlineMeasurement {
            frequencies,
            magnitude_db,
            phase_deg: None,
            name: Some("invalid".to_string()),
            wav_path: None,
            csv_path: None,
        };
        assert!(load_measurement(&MeasurementRef::Inline(inline)).is_err());
    }
}

#[test]
fn load_source_rejects_invalid_in_memory_curve() {
    let source = MeasurementSource::InMemory(Curve {
        freq: Array1::from_vec(vec![100.0, 1_000.0]),
        spl: Array1::from_vec(vec![80.0]),
        ..Default::default()
    });
    assert!(load_source_individual(&source).is_err());
    assert!(load_source(&source).is_err());
}

#[test]
fn load_measurement_inline_empty_rejects_without_csv_path() {
    let inline = InlineMeasurement {
        frequencies: vec![],
        magnitude_db: vec![],
        phase_deg: None,
        name: Some("empty".to_string()),
        wav_path: None,
        csv_path: None,
    };
    let result = load_measurement(&MeasurementRef::Inline(inline));
    assert!(result.is_err());
}

#[test]
fn load_measurement_named_missing_file_returns_error() {
    let path = std::path::PathBuf::from("/tmp/does_not_exist_abc123.csv");
    let m = MeasurementRef::Named {
        path: path.clone(),
        name: Some("missing".to_string()),
    };
    let error = load_measurement(&m).expect_err("missing measurement must fail");
    assert!(
        error.to_string().contains(&path.display().to_string()),
        "missing path was not preserved in error: {error}"
    );
}

#[test]
fn load_source_single_inline() {
    let source = MeasurementSource::Single(MeasurementSingle {
        measurement: MeasurementRef::Inline(sample_inline()),
        speaker_name: Some("L".to_string()),
        provenance: Default::default(),
    });
    let curve = load_source(&source).unwrap();
    assert_eq!(curve.freq.len(), 3);
    assert_eq!(source.speaker_name(), Some("L"));
}

#[test]
fn load_source_in_memory_returns_clone() {
    let curve = sample_curve(0.0);
    let source = MeasurementSource::InMemory(curve.clone());
    let loaded = load_source(&source).unwrap();
    assert_eq!(loaded.spl[0], curve.spl[0]);
}

#[test]
fn load_source_in_memory_multiple_averages() {
    let c1 = sample_curve(0.0);
    let c2 = sample_curve(3.0);
    let source = MeasurementSource::InMemoryMultiple(vec![c1, c2]);
    let avg = load_source(&source).unwrap();
    assert_eq!(avg.freq.len(), 3);
    // Averaging in power domain: 3 dB difference => average ~81.76 dB at first point
    let expected = 10.0 * ((10.0_f64.powf(80.0 / 10.0) + 10.0_f64.powf(83.0 / 10.0)) / 2.0).log10();
    assert!((avg.spl[0] - expected).abs() < 1e-6);
}

#[test]
fn load_source_with_individual_reuses_aligned_curves() {
    let first = sample_curve(0.0);
    let second = sample_curve(3.0);
    let source = MeasurementSource::InMemoryMultiple(vec![first, second]);

    let (representative, individual) = load_source_with_individual(&source).unwrap();

    assert_eq!(individual.len(), 2);
    assert_eq!(representative.freq, individual[0].freq);
    let expected = 10.0 * ((10.0_f64.powf(80.0 / 10.0) + 10.0_f64.powf(83.0 / 10.0)) / 2.0).log10();
    assert!((representative.spl[0] - expected).abs() < 1e-6);
}

#[test]
fn declared_band_alignment_cannot_interpolate_from_excluded_samples() {
    let mut outputs = Vec::new();
    for outside in [40.0, 120.0] {
        let measurements: Vec<_> = [
            vec![500.0, 1000.0, 1500.0, 2000.0, 2500.0],
            vec![500.0, 990.0, 1100.0, 1600.0, 1900.0, 2010.0, 2500.0],
        ]
        .into_iter()
        .map(|frequencies| {
            let magnitude_db: Vec<_> = frequencies
                .iter()
                .map(|f| {
                    if (1000.0..=2000.0).contains(f) {
                        80.0
                    } else {
                        outside
                    }
                })
                .collect();
            serde_json::json!({"frequencies": frequencies, "magnitude_db": magnitude_db})
        })
        .collect();
        let source: MeasurementSource = serde_json::from_value(serde_json::json!({
            "measurements": measurements,
            "provenance": {"valid_band_hz": [1000.0, 2000.0]}
        }))
        .unwrap();
        let native = load_source_unaligned(&source).unwrap();
        assert_eq!(native[0].freq.len(), 5);
        assert_eq!(native[1].freq.len(), 7);
        let loaded = load_source_detailed(&source, None).unwrap();
        let mut known: std::collections::HashSet<_> = native
            .iter()
            .map(|curve| curve.content_hash().unwrap())
            .collect();
        assert!(
            loaded
                .conditioning
                .iter()
                .any(|entry| entry.operation == "source_overlap_alignment")
        );
        for entry in &loaded.conditioning {
            assert!(entry.input_hashes.iter().all(|hash| known.contains(hash)));
            known.insert(entry.output_hash.clone());
        }
        assert_eq!(
            loaded.conditioning.last().unwrap().output_hash,
            loaded.spatial_rms.content_hash().unwrap()
        );
        let encoded = serde_json::to_value(&loaded.conditioning).unwrap();
        let restored: Vec<crate::LedgerEntry> = serde_json::from_value(encoded).unwrap();
        assert_eq!(restored, loaded.conditioning);
        assert_eq!(
            loaded.conditioning,
            load_source_detailed(&source, None).unwrap().conditioning
        );
        let (representative, individual) = load_source_with_individual(&source).unwrap();
        assert_eq!(representative.freq, loaded.spatial_rms.freq);
        assert_eq!(representative.spl, loaded.spatial_rms.spl);
        assert_eq!(individual.len(), native.len());
        for (actual, expected) in individual.iter().zip(&loaded.individual) {
            assert_eq!(actual.freq, expected.freq);
            assert_eq!(actual.spl, expected.spl);
        }
        assert!(loaded.spatial_rms.freq[0] < 1000.0);
        assert!(*loaded.spatial_rms.freq.last().unwrap() > 2000.0);
        let usable = loaded
            .spatial_rms
            .select_frequency_band([1000.0, 2000.0])
            .unwrap();
        assert!(
            usable.spl.iter().all(|spl| (spl - 80.0).abs() < 1e-9),
            "excluded samples contaminated usable magnitudes: {:?}",
            usable.spl
        );
        assert_eq!(usable.freq[0], 1100.0);
        assert_eq!(*usable.freq.last().unwrap(), 1900.0);
        outputs.push(usable);
    }
    assert_eq!(outputs[0].freq, outputs[1].freq);
    assert_eq!(outputs[0].spl, outputs[1].spl);
}

fn source_with_declared_band(curves: &[Curve], band: [f64; 2]) -> MeasurementSource {
    MeasurementSource::Multiple(MeasurementMultiple {
        measurements: curves
            .iter()
            .enumerate()
            .map(|(index, curve)| MeasurementRef::Loaded {
                original: Box::new(MeasurementRef::Named {
                    path: format!("seat-{index}.csv").into(),
                    name: Some(format!("seat-{index}")),
                }),
                loaded_response: Box::new(curve.clone()),
            })
            .collect(),
        speaker_name: None,
        provenance: autoeq_core::MeasurementProvenance {
            valid_band_hz: Some(band),
            ..Default::default()
        },
        estimated_position: None,
    })
}

#[test]
fn disjoint_declared_support_does_not_interpolate_across_internal_gap() {
    let curves = [
        Curve {
            freq: vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0].into(),
            spl: vec![80.0, 80.0, 120.0, 120.0, 80.0, 80.0].into(),
            ..Default::default()
        },
        Curve {
            freq: vec![100.0, 200.0, 250.0, 350.0, 450.0, 500.0, 600.0].into(),
            spl: vec![80.0, 80.0, 130.0, 130.0, 130.0, 80.0, 80.0].into(),
            ..Default::default()
        },
    ];
    let mut source = source_with_declared_band(&curves, [100.0, 600.0]);
    let MeasurementSource::Multiple(multiple) = &mut source else {
        unreachable!()
    };
    multiple.provenance.valid_band_hz = None;
    multiple.provenance.valid_bands_hz = vec![[100.0, 200.0], [500.0, 600.0]];
    let aligned = load_source_individual_with_support(&source).unwrap();
    let grid = aligned.curves[0].freq.to_vec();
    assert!(grid.contains(&250.0) && grid.contains(&450.0));
    assert_eq!(aligned.curves[0].freq, aligned.curves[1].freq);
    for (index, frequency) in grid.iter().enumerate() {
        let expected = *frequency <= 200.0 || *frequency >= 500.0;
        assert_eq!(aligned.validity_mask[0][index], expected);
        assert_eq!(aligned.validity_mask[1][index], expected);
        if expected {
            assert!((aligned.curves[0].spl[index] - 80.0).abs() < 1e-9);
            assert!((aligned.curves[1].spl[index] - 80.0).abs() < 1e-9);
        }
    }
    let detailed = load_source_detailed(&source, None).unwrap();
    assert_eq!(detailed.validity_mask, aligned.validity_mask[0]);
    assert!(load_source_individual(&source).is_err());
    assert!(load_source(&source).is_err());
    multiple_support_bad_band_rejects(source);
}

fn multiple_support_bad_band_rejects(mut source: MeasurementSource) {
    let MeasurementSource::Multiple(multiple) = &mut source else {
        unreachable!()
    };
    multiple.provenance.valid_bands_hz[1] = [190.0, 600.0];
    assert!(load_source_individual_with_support(&source).is_err());
}

#[test]
fn declared_band_alignment_preserves_measured_fields_and_native_snapshots() {
    let mut outputs = Vec::new();
    for outside in [40.0, 120.0] {
        let curves: Vec<_> = [
            vec![500.0, 1000.0, 1500.0, 2000.0, 2500.0],
            vec![500.0, 990.0, 1100.0, 1600.0, 1900.0, 2010.0, 2500.0],
        ]
        .into_iter()
        .map(|frequencies| {
            let freq = Array1::from_vec(frequencies);
            Curve {
                spl: freq.mapv(|f| {
                    if (1000.0..=2000.0).contains(&f) {
                        80.0
                    } else {
                        outside
                    }
                }),
                phase: Some(freq.mapv(|f| {
                    if (1000.0..=2000.0).contains(&f) {
                        -30.0
                    } else {
                        outside
                    }
                })),
                coherence: Some(freq.mapv(|f| {
                    if (1000.0..=2000.0).contains(&f) {
                        0.9
                    } else {
                        outside / 200.0
                    }
                })),
                noise_floor_db: Some(freq.mapv(|f| {
                    if (1000.0..=2000.0).contains(&f) {
                        -60.0
                    } else {
                        -outside
                    }
                })),
                freq,
                ..Default::default()
            }
        })
        .collect();
        let source = source_with_declared_band(&curves, [1000.0, 2000.0]);
        let before = serde_json::to_value(&source).unwrap();
        let aligned = load_source_individual_with_support(&source).unwrap();
        assert_eq!(serde_json::to_value(&source).unwrap(), before);
        assert_eq!(
            serde_json::to_value(load_source_unaligned(&source).unwrap()).unwrap(),
            serde_json::to_value(&curves).unwrap()
        );
        for (curve, original) in aligned.curves.iter().zip(&curves) {
            curve.validate("piecewise alignment test").unwrap();
            assert_eq!(curve.freq[0], original.freq[0]);
            assert_eq!(curve.spl[0], original.spl[0]);
            assert!(curve.min_phase.is_none() && curve.excess_phase.is_none());
            let usable = curve.select_frequency_band([1000.0, 2000.0]).unwrap();
            assert!(
                usable
                    .phase
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|p| (p + 30.0).abs() < 1e-9)
            );
            assert!(
                usable
                    .coherence
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|c| (c - 0.9).abs() < 1e-9)
            );
            assert!(
                usable
                    .noise_floor_db
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|n| (n + 60.0).abs() < 1e-9)
            );
            outputs.push(usable);
        }
        assert!(
            aligned
                .validity_mask
                .iter()
                .all(|mask| mask.len() == aligned.curves[0].freq.len())
        );
        for mask in &aligned.validity_mask {
            for (&frequency, &valid) in aligned.curves[0].freq.iter().zip(mask) {
                assert_eq!(valid, (1000.0..=2000.0).contains(&frequency));
            }
            assert!(mask.iter().any(|valid| !valid));
            assert!(mask.iter().any(|valid| *valid));
        }
    }
    assert_eq!(outputs[0].phase, outputs[2].phase);
    assert_eq!(outputs[1].phase, outputs[3].phase);
}

#[test]
fn declared_band_alignment_rejects_sparse_or_disjoint_usable_support() {
    let curve = |frequencies: Vec<f64>| Curve {
        spl: Array1::from_elem(frequencies.len(), 80.0),
        freq: Array1::from_vec(frequencies),
        ..Default::default()
    };
    for second in [
        vec![500.0, 1500.0, 2500.0],
        vec![500.0, 1800.0, 1900.0, 2500.0],
    ] {
        let source = source_with_declared_band(
            &[curve(vec![500.0, 1100.0, 1200.0, 2500.0]), curve(second)],
            [1000.0, 2000.0],
        );
        assert!(load_source_unaligned(&source).is_ok());
        assert!(load_source_individual_with_support(&source).is_err());
        assert!(load_source_detailed(&source, None).is_err());
    }
}

#[test]
fn load_source_power_average_invalidates_position_specific_phase() {
    let mut first = sample_curve(0.0);
    first.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    first.min_phase = Some(Array1::from_vec(vec![1.0, 2.0, 3.0]));
    first.excess_phase = Some(Array1::from_vec(vec![9.0, 18.0, 27.0]));
    first.excess_delay_ms = Some(1.0);
    let source = MeasurementSource::InMemoryMultiple(vec![first, sample_curve(3.0)]);

    let average = load_source(&source).unwrap();

    assert!(average.phase.is_none());
    assert!(average.min_phase.is_none());
    assert!(average.excess_phase.is_none());
    assert!(average.excess_delay_ms.is_none());
}

#[test]
fn load_source_spatial_average_never_carries_averaged_angle() {
    let mut first = sample_curve(0.0);
    first.phase = Some(Array1::from_vec(vec![170.0, 20.0, -45.0]));
    let mut second = sample_curve(0.0);
    second.phase = Some(Array1::from_vec(vec![-170.0, 40.0, -15.0]));

    let source = MeasurementSource::InMemoryMultiple(vec![first.clone(), second.clone()]);
    let average = load_source(&source).unwrap();
    // An RMS magnitude must never be paired with an averaged angle:
    // phase presence on the spatial average cannot prove coherence.
    assert!(average.phase.is_none());

    // The same seat pair under an explicit coherent contract yields a
    // genuine complex-mean response with circularly averaged phase.
    let individuals = load_source_individual(&source).unwrap();
    let seats = vec![
        SeatProvenance {
            seat_id: "a".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
        SeatProvenance {
            seat_id: "b".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
    ];
    let contract = CoherentAverageContract {
        seats,
        min_phase_confidence: 0.0,
        require_calibration: true,
    };
    let coherent = coherent_average_measurement(&individuals, &contract).unwrap();
    let phase = coherent.phase.expect("coherent average carries phase");
    assert!((phase[0].abs() - 180.0).abs() < 1e-9);
    assert!((phase[1] - 30.0).abs() < 1e-9);
    assert!((phase[2] + 30.0).abs() < 1e-9);
}

#[test]
fn equal_spl_opposite_phase_keeps_spatial_level_without_angle() {
    // 80 dB at 0° + 80 dB at 180°: the spatial RMS stays 80 dB with NO
    // phase (previously this kept 80 dB with a numerically unstable
    // averaged angle). The coherent mean instead cancels (≈ −238 dB).
    let freq = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
    let first = Curve {
        freq: freq.clone(),
        spl: Array1::from_vec(vec![80.0, 80.0, 80.0]),
        phase: Some(Array1::from_vec(vec![0.0, 0.0, 0.0])),
        ..Default::default()
    };
    let second = Curve {
        freq: freq.clone(),
        spl: Array1::from_vec(vec![80.0, 80.0, 80.0]),
        phase: Some(Array1::from_vec(vec![180.0, 180.0, 180.0])),
        ..Default::default()
    };
    let source = MeasurementSource::InMemoryMultiple(vec![first, second]);
    let average = load_source(&source).unwrap();
    for spl in average.spl.iter() {
        assert!((spl - 80.0).abs() < 1e-9);
    }
    assert!(average.phase.is_none());

    let individuals = load_source_individual(&source).unwrap();
    let seats = (0..2)
        .map(|index| SeatProvenance {
            seat_id: format!("seat-{index}"),
            phase_confidence: Some(1.0),
            ..Default::default()
        })
        .collect();
    let contract = CoherentAverageContract {
        seats,
        min_phase_confidence: 0.0,
        require_calibration: false,
    };
    // The seats cancel: the coherent mean collapses ~300 dB below the
    // spatial RMS instead of inheriting its 80 dB.
    let coherent = coherent_average_measurement(&individuals, &contract).unwrap();
    assert!(coherent.phase.is_some());
    assert!(coherent.spl[0] < -100.0);
}

#[test]
fn coherent_average_rejects_non_finite_magnitude() {
    let freq = Array1::from_vec(vec![100.0, 1000.0]);
    let loud = |phase: f64| Curve {
        freq: freq.clone(),
        spl: Array1::from_vec(vec![1.0e308, 1.0e308]),
        phase: Some(Array1::from_vec(vec![phase, phase])),
        ..Default::default()
    };
    let individuals = vec![loud(0.0), loud(180.0)];
    let contract = CoherentAverageContract {
        seats: vec![
            SeatProvenance {
                seat_id: "a".to_string(),
                ..Default::default()
            },
            SeatProvenance {
                seat_id: "b".to_string(),
                ..Default::default()
            },
        ],
        min_phase_confidence: 0.0,
        require_calibration: false,
    };
    let error = coherent_average_measurement(&individuals, &contract).unwrap_err();
    assert!(
        error.to_string().contains("non-finite magnitude"),
        "unexpected error: {error}"
    );
}

#[test]
fn coherent_average_is_gated_on_calibration_confidence_and_phase() {
    let mut first = sample_curve(0.0);
    first.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    let mut second = sample_curve(0.0);
    second.phase = Some(Array1::from_vec(vec![12.0, 22.0, 32.0]));
    let source = MeasurementSource::InMemoryMultiple(vec![first, second]);
    let individuals = load_source_individual(&source).unwrap();

    // Default contract with no seat provenance: rejected.
    assert!(
        coherent_average_measurement(&individuals, &CoherentAverageContract::default()).is_err()
    );

    // Uncalibrated seats under a calibration-requiring contract: rejected.
    let uncalibrated = vec![
        SeatProvenance {
            seat_id: "a".to_string(),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
        SeatProvenance {
            seat_id: "b".to_string(),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
    ];
    assert!(
        coherent_average_measurement(
            &individuals,
            &CoherentAverageContract {
                seats: uncalibrated,
                min_phase_confidence: 0.0,
                require_calibration: true,
            }
        )
        .is_err()
    );

    // Low-confidence seat: rejected.
    let low_confidence = vec![
        SeatProvenance {
            seat_id: "a".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(0.1),
            ..Default::default()
        },
        SeatProvenance {
            seat_id: "b".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
    ];
    assert!(
        coherent_average_measurement(
            &individuals,
            &CoherentAverageContract {
                seats: low_confidence,
                min_phase_confidence: 0.8,
                require_calibration: true,
            }
        )
        .is_err()
    );

    // Missing phase on one seat: rejected even with a permissive contract.
    let no_phase = vec![sample_curve(0.0), sample_curve(0.0)];
    let permissive = CoherentAverageContract {
        seats: vec![
            SeatProvenance {
                seat_id: "a".to_string(),
                ..Default::default()
            },
            SeatProvenance {
                seat_id: "b".to_string(),
                ..Default::default()
            },
        ],
        min_phase_confidence: 0.0,
        require_calibration: false,
    };
    assert!(coherent_average_measurement(&no_phase, &permissive).is_err());
}

#[test]
fn coherent_average_rejects_malformed_evidence() {
    let mut curve = sample_curve(0.0);
    curve.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    let curves = vec![curve];
    let valid = CoherentAverageContract {
        seats: vec![SeatProvenance {
            seat_id: "primary".into(),
            calibration_id: Some("mic-1".into()),
            phase_confidence: Some(1.0),
            ..Default::default()
        }],
        min_phase_confidence: 0.8,
        require_calibration: true,
    };
    assert!(coherent_average_measurement(&curves, &valid).is_ok());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.1] {
        let mut contract = valid.clone();
        contract.min_phase_confidence = value;
        assert!(coherent_average_measurement(&curves, &contract).is_err());
        let mut contract = valid.clone();
        contract.seats[0].phase_confidence = Some(value);
        assert!(coherent_average_measurement(&curves, &contract).is_err());
    }
    for id in [None, Some("".into()), Some(" \t\n".into())] {
        let mut contract = valid.clone();
        contract.seats[0].calibration_id = id;
        assert!(coherent_average_measurement(&curves, &contract).is_err());
    }
}

#[test]
fn detailed_load_separates_spatial_primary_and_coherent() {
    let mut first = sample_curve(0.0);
    first.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    let mut second = sample_curve(3.0);
    second.phase = Some(Array1::from_vec(vec![12.0, 22.0, 32.0]));
    let source = MeasurementSource::InMemoryMultiple(vec![first.clone(), second.clone()]);

    // Without a contract: spatial RMS (no phase) + identified primary.
    let detailed = load_source_detailed(&source, None).unwrap();
    assert!(detailed.spatial_rms.phase.is_none());
    assert_eq!(detailed.primary_seat.spl.to_vec(), first.spl.to_vec());
    assert!(detailed.primary_seat.phase.is_some());
    assert!(detailed.coherent.is_none());
    assert_eq!(
        detailed
            .seats
            .iter()
            .map(|s| s.seat_id.clone())
            .collect::<Vec<_>>(),
        vec!["seat-0".to_string(), "seat-1".to_string()]
    );
    assert_eq!(detailed.individual.len(), 2);

    // With a satisfied contract: coherent average appears alongside.
    let seats = vec![
        SeatProvenance {
            seat_id: "seat-0".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
        SeatProvenance {
            seat_id: "seat-1".to_string(),
            calibration_id: Some("mic-1".to_string()),
            phase_confidence: Some(1.0),
            ..Default::default()
        },
    ];
    let contract = CoherentAverageContract {
        seats,
        min_phase_confidence: 0.0,
        require_calibration: true,
    };
    let detailed = load_source_detailed(&source, Some(&contract)).unwrap();
    let receipt = detailed.conditioning.last().unwrap();
    assert_eq!(receipt.operation, "source_coherent_pressure_mean");
    assert_eq!(
        receipt.output_hash,
        detailed.coherent.as_ref().unwrap().content_hash().unwrap()
    );
    assert_eq!(receipt.parameters["contract_claims_authenticated"], false);
    let coherent = detailed.coherent.expect("contract satisfied");
    assert!(coherent.phase.is_some());
    // Nearly aligned but distinct seat angles: the coherent magnitude is
    // strictly below the RMS magnitude (triangle inequality).
    assert!(coherent.spl[0] < detailed.spatial_rms.spl[0]);
}

#[test]
fn load_measurement_strict_rejects_mismatched_phase() {
    let mut inline = sample_inline();
    inline.phase_deg = Some(vec![0.0, 45.0]);
    // Lenient default keeps warn-and-drop behavior.
    let lenient = load_measurement(&MeasurementRef::Inline(inline.clone())).unwrap();
    assert!(lenient.phase.is_none());
    // Strict mode errors instead.
    let error = load_measurement_strict(&MeasurementRef::Inline(inline)).unwrap_err();
    assert!(
        error.to_string().contains("strict phase mode"),
        "unexpected error: {error}"
    );
}

#[test]
fn load_source_individual_multiple_uses_overlap_grid() {
    let c1 = sample_curve(0.0);
    let mut c2 = sample_curve(3.0);
    // Different grid to exercise interpolation path
    c2.freq = Array1::from(vec![120.0, 1100.0, 9000.0]);
    let inline = |freq: &Array1<f64>, spl: &Array1<f64>| {
        MeasurementRef::Inline(InlineMeasurement {
            frequencies: freq.to_vec(),
            magnitude_db: spl.to_vec(),
            phase_deg: None,
            name: None,
            wav_path: None,
            csv_path: None,
        })
    };
    let forward = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![inline(&c1.freq, &c1.spl), inline(&c2.freq, &c2.spl)],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    let backward = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![inline(&c2.freq, &c2.spl), inline(&c1.freq, &c1.spl)],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    // Physical intersection is [120, 9000]; the shared grid is the
    // sorted union clipped to it — identical for both curve orders.
    let expected = vec![120.0, 1000.0, 1100.0, 9000.0];
    for source in [forward, backward] {
        let curves = load_source_individual(&source).unwrap();
        assert_eq!(curves.len(), 2);
        assert_eq!(curves[0].freq.to_vec(), expected);
        assert_eq!(curves[1].freq.to_vec(), expected);
    }
}

#[test]
fn load_source_individual_in_memory_multiple_uses_overlap_grid() {
    let first = sample_curve(0.0);
    let second = Curve {
        freq: Array1::from_vec(vec![120.0, 1100.0, 9000.0]),
        spl: Array1::from_vec(vec![83.0, 78.0, 73.0]),
        ..Default::default()
    };
    let expected = vec![120.0, 1000.0, 1100.0, 9000.0];
    for curves in [
        vec![first.clone(), second.clone()],
        vec![second.clone(), first.clone()],
    ] {
        let source = MeasurementSource::InMemoryMultiple(curves);
        let loaded = load_source_individual(&source).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].freq.to_vec(), expected);
        assert_eq!(loaded[1].freq.to_vec(), expected);
    }
}

fn probe_curves() -> (Curve, Curve) {
    // BUG1 repro: probe A spans [20, 200], probe B spans [100, 200].
    let probe_a = Curve {
        freq: Array1::from_vec(vec![20.0, 100.0, 200.0]),
        spl: Array1::from_vec(vec![70.0, 80.0, 90.0]),
        ..Default::default()
    };
    let probe_b = Curve {
        freq: Array1::from_vec(vec![100.0, 200.0]),
        spl: Array1::from_vec(vec![80.0, 86.0]),
        ..Default::default()
    };
    (probe_a, probe_b)
}

#[test]
fn partial_overlap_never_extrapolates_outside_support() {
    let (probe_a, probe_b) = probe_curves();
    for curves in [
        vec![probe_a.clone(), probe_b.clone()],
        vec![probe_b.clone(), probe_a.clone()],
    ] {
        let source = MeasurementSource::InMemoryMultiple(curves);
        let loaded = load_source_individual(&source).unwrap();
        assert_eq!(loaded.len(), 2);
        // Shared grid is exactly the physical intersection [100, 200]:
        // no invented 20 Hz bin for probe B in either order.
        for curve in &loaded {
            assert_eq!(curve.freq.to_vec(), vec![100.0, 200.0]);
        }
        // Probe B keeps its measured values; probe A is interpolated.
        // (Both probes read 80 dB at 100 Hz, so identify B by its
        // full [80, 86] dB signature.)
        let b = loaded
            .iter()
            .find(|curve| (curve.spl[0] - 80.0).abs() < 1e-9 && (curve.spl[1] - 86.0).abs() < 1e-9)
            .expect("probe B must keep its measured [80, 86] dB values");
        assert_eq!(b.freq.to_vec(), vec![100.0, 200.0]);
    }
}

#[test]
fn partial_overlap_representative_stays_on_real_support() {
    let (probe_a, probe_b) = probe_curves();
    for curves in [
        vec![probe_a.clone(), probe_b.clone()],
        vec![probe_b.clone(), probe_a.clone()],
    ] {
        let source = MeasurementSource::InMemoryMultiple(curves);
        let representative = load_source(&source).unwrap();
        assert!(representative.freq[0] >= 100.0 - 1e-9);
        assert!(representative.freq[representative.freq.len() - 1] <= 200.0 + 1e-9);
    }
}

#[test]
fn disjoint_spans_are_rejected_in_both_orders() {
    let low = Curve {
        freq: Array1::from_vec(vec![20.0, 40.0]),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        ..Default::default()
    };
    let high = Curve {
        freq: Array1::from_vec(vec![100.0, 200.0]),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        ..Default::default()
    };
    for curves in [
        vec![low.clone(), high.clone()],
        vec![high.clone(), low.clone()],
    ] {
        let source = MeasurementSource::InMemoryMultiple(curves);
        for error in [
            load_source_individual(&source).unwrap_err(),
            load_source(&source).unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(
                message.contains("no overlapping frequency support"),
                "unexpected error: {message}"
            );
        }
    }
}

#[test]
fn touching_spans_with_one_shared_point_are_rejected() {
    let low = Curve {
        freq: Array1::from_vec(vec![20.0, 100.0]),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        ..Default::default()
    };
    let high = Curve {
        freq: Array1::from_vec(vec![100.0, 200.0]),
        spl: Array1::from_vec(vec![81.0, 82.0]),
        ..Default::default()
    };
    let source = MeasurementSource::InMemoryMultiple(vec![low, high]);
    let error = load_source_individual(&source).unwrap_err();
    assert!(
        error.to_string().contains("overlapping"),
        "unexpected error: {error}"
    );
}

#[test]
fn with_support_reports_overlap_and_original_supports() {
    let (probe_a, probe_b) = probe_curves();
    let source = MeasurementSource::InMemoryMultiple(vec![probe_a, probe_b]);
    let aligned = load_source_individual_with_support(&source).unwrap();
    assert_eq!(aligned.overlap_hz, (100.0, 200.0));
    assert_eq!(
        aligned.support_hz,
        vec![
            CurveSupport {
                min_hz: 20.0,
                max_hz: 200.0
            },
            CurveSupport {
                min_hz: 100.0,
                max_hz: 200.0
            },
        ]
    );
    assert_eq!(aligned.curves.len(), 2);
    for mask in &aligned.validity_mask {
        assert_eq!(mask, &vec![true, true]);
    }
}

fn write_csv(dir: &std::path::Path, name: &str, rows: &[(f64, f64)]) -> PathBuf {
    let path = dir.join(name);
    let mut contents = String::from("frequency,spl\n");
    for (freq, spl) in rows {
        contents.push_str(&format!("{freq},{spl}\n"));
    }
    std::fs::write(&path, contents).unwrap();
    path
}

#[test]
fn file_backed_partial_overlap_matches_in_memory() {
    let dir = std::env::temp_dir().join(format!(
        "autoeq_overlap_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path_a = write_csv(&dir, "a.csv", &[(20.0, 70.0), (100.0, 80.0), (200.0, 90.0)]);
    let path_b = write_csv(&dir, "b.csv", &[(100.0, 80.0), (200.0, 86.0)]);
    let source = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![
            MeasurementRef::Path(path_a.clone()),
            MeasurementRef::Path(path_b.clone()),
        ],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    let reversed = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![MeasurementRef::Path(path_b), MeasurementRef::Path(path_a)],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    for source in [source, reversed] {
        let loaded = load_source_individual(&source).unwrap();
        assert_eq!(loaded[0].freq.to_vec(), vec![100.0, 200.0]);
        assert_eq!(loaded[1].freq.to_vec(), vec![100.0, 200.0]);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn file_backed_disjoint_spans_are_rejected() {
    let dir = std::env::temp_dir().join(format!(
        "autoeq_disjoint_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let low = write_csv(&dir, "low.csv", &[(20.0, 80.0), (40.0, 81.0)]);
    let high = write_csv(&dir, "high.csv", &[(100.0, 80.0), (200.0, 81.0)]);
    let source = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![MeasurementRef::Path(low), MeasurementRef::Path(high)],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    let error = load_source_individual(&source).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no overlapping frequency support"),
        "unexpected error: {error}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn load_source_rejects_invalid_curve_inside_in_memory_multiple() {
    let invalid = Curve {
        freq: Array1::from_vec(vec![100.0, 1000.0]),
        spl: Array1::from_vec(vec![80.0]),
        ..Default::default()
    };
    let source = MeasurementSource::InMemoryMultiple(vec![sample_curve(0.0), invalid]);

    assert!(load_source_individual(&source).is_err());
    assert!(load_source(&source).is_err());
}

#[test]
fn load_source_individual_empty_multiple_errors() {
    let source = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    assert!(load_source_individual(&source).is_err());
}

#[test]
fn load_source_multiple_rejects_partial_measurement_failure() {
    let source = MeasurementSource::Multiple(MeasurementMultiple {
        measurements: vec![
            MeasurementRef::Inline(sample_inline()),
            MeasurementRef::Path(std::path::PathBuf::from("/tmp/missing.csv")),
        ],
        speaker_name: None,
        provenance: Default::default(),
        estimated_position: None,
    });
    for error in [
        load_source(&source).unwrap_err(),
        load_source_individual(&source).unwrap_err(),
    ] {
        let message = error.to_string();
        assert!(message.contains("1 of 2"), "unexpected error: {message}");
        assert!(
            message.contains("missing.csv"),
            "unexpected error: {message}"
        );
    }
}
