
use crate::channel_result::ConvolutionSidecarReference;
use crate::eq::EqResources;
use crate::{Curve, PreparedChannelInput};
use roomeq_model::{OptimizerConfig, ProcessingMode, RoomConfig};

use super::execute::execute_prepared_channel;
use super::helpers::build_clamped_optimizer;
use super::helpers::sub_optimizer_upper_bound;
use super::prepared_channel_execution::prepare_channel_execution;

use ndarray::Array1;
use roomeq_model::{ExcursionProtectionConfig, FirConfig, MixedModeConfig, SubOptimizerConfig};

fn bounded_prepared_measurement() -> PreparedChannelInput {
    let curve = Curve {
        freq: ndarray::array![100.0, 160.0, 300.0, 6000.0],
        spl: Array1::from_elem(4, 80.0),
        ..Curve::default()
    };
    PreparedChannelInput::new(
        crate::PreparedChannelMeasurements::new(curve.clone(), vec![curve], false),
        None,
        crate::PreparedCea2034::default(),
        EqResources::default(),
    )
}

/// One-second 200 Hz decaying tone (τ = 0.2 s): a declared
/// optimization-time IR with a complete 500 ms post-peak window.
fn decaying_tone_impulse() -> crate::eq::PreparedImpulseResponse {
    let rate = 48_000.0;
    let samples = (0..48_000)
        .map(|i| {
            let t = f64::from(i) / rate;
            (2.0 * std::f64::consts::PI * 200.0 * t).cos() as f32 * (-t / 0.2).exp() as f32
        })
        .collect();
    crate::eq::PreparedImpulseResponse {
        samples,
        sample_rate: rate,
    }
}

#[test]
fn declared_ir_populates_measured_room_acoustics() {
    let curve = Curve {
        freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(500.0), 64),
        spl: Array1::from_elem(64, 80.0),
        ..Curve::default()
    };
    let resources = EqResources {
        impulse_response: Some(decaying_tone_impulse()),
        ..EqResources::default()
    };
    let prepared = PreparedChannelInput::new(
        crate::PreparedChannelMeasurements::new(curve.clone(), vec![curve], false),
        None,
        crate::PreparedCea2034::default(),
        resources,
    );
    let mut config = RoomConfig::default();
    config.optimizer.processing_mode = ProcessingMode::LowLatency;
    config.optimizer.min_freq = 50.0;
    config.optimizer.max_freq = 200.0;
    config.optimizer.num_filters = 1;
    config.optimizer.max_iter = 10;
    config.optimizer.population = 6;
    config.optimizer.refine = false;
    config.optimizer.seed = Some(7);
    config.optimizer.parallel_threads = Some(1);
    let execution = prepare_channel_execution("left", &prepared, &config, 48_000.0, None).unwrap();
    let result = execute_prepared_channel(
        "left",
        &prepared,
        &config,
        48_000.0,
        &execution,
        prepared.eq_resources(),
        None,
        None,
    )
    .unwrap();
    assert!(
        result.channel.early_reflections.is_some(),
        "declared IR must report early reflections"
    );
    assert!(
        result.channel.t60_octaves.is_some(),
        "declared IR must report octave T60"
    );
    let waterfall = result
        .channel
        .waterfall
        .as_ref()
        .expect("declared IR must report a waterfall grid");
    assert_eq!(waterfall.method, "hann_stft_waterfall_v1");
    assert_eq!(waterfall.reference, "full_grid_peak");
    let decays = result
        .channel
        .resonance_decays
        .as_ref()
        .expect("declared IR must report resonance decays");
    assert_eq!(decays.slice_ms, 60.0);
    assert!(
        !decays.decays.is_empty(),
        "decaying tone is a 60 ms resonance"
    );
    let wavelet = result
        .channel
        .wavelet
        .as_ref()
        .expect("declared IR must report a wavelet heatmap");
    assert_eq!(wavelet.method, "complex_morlet_three_cycle_v1");
    assert_eq!(wavelet.display_range_db, [-30.0, 0.0]);
}

#[test]
fn declared_band_excludes_unusable_samples_from_channel_level_reference() {
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 50.0;
    config.optimizer.max_freq = 200.0;
    let mut references = Vec::new();
    for unusable_level in [60.0, 100.0] {
        let curve = Curve {
            freq: ndarray::array![
                20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 4000.0
            ],
            spl: ndarray::array![
                unusable_level,
                80.0,
                85.0,
                80.0,
                80.0,
                unusable_level,
                unusable_level,
                unusable_level,
                unusable_level
            ],
            ..Default::default()
        };
        let prepared = PreparedChannelInput::from_measurements(
            crate::PreparedChannelMeasurements::new(curve.clone(), vec![curve], false),
        )
        .with_valid_band_hz([50.0, 300.0])
        .unwrap();
        let execution =
            prepare_channel_execution("left", &prepared, &config, 48_000.0, None).unwrap();
        references.push(execution.target.mean_spl);
    }
    assert!(
        (references[0] - references[1]).abs() < 1e-10,
        "unusable samples changed the reference: {references:?}"
    );
}

#[test]
fn declared_band_keeps_delivered_correction_independent_of_unusable_samples() {
    for mode in [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
    ] {
        for multiple in [false, true] {
            let mut config = RoomConfig::default();
            config.optimizer.processing_mode = mode.clone();
            config.optimizer.min_freq = 50.0;
            config.optimizer.max_freq = 200.0;
            config.optimizer.num_filters = 1;
            config.optimizer.max_iter = 10;
            config.optimizer.population = 6;
            config.optimizer.refine = false;
            config.optimizer.seed = Some(19);
            config.optimizer.parallel_threads = Some(1);
            config.optimizer.fir = Some(roomeq_model::FirConfig {
                taps: 64,
                phase: "linear".into(),
                ..Default::default()
            });
            config.optimizer.target_response = Some(roomeq_model::TargetResponseConfig {
                shape: roomeq_model::TargetShape::Custom,
                slope_db_per_octave: -0.5,
                broadband_precorrection: true,
                ..Default::default()
            });
            if multiple {
                config.optimizer.multi_measurement = Some(Default::default());
            }
            let mut outputs = Vec::new();
            for unusable_level in [60.0, 100.0] {
                let curve = Curve {
                    freq: ndarray::array![
                        20.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 4000.0
                    ],
                    spl: ndarray::array![
                        unusable_level,
                        80.0,
                        83.0,
                        85.0,
                        83.0,
                        80.0,
                        80.0,
                        unusable_level,
                        unusable_level,
                        unusable_level,
                        unusable_level
                    ],
                    ..Default::default()
                };
                let mut second = curve.clone();
                second.spl += 2.0;
                let prepared = PreparedChannelInput::from_measurements(
                    crate::PreparedChannelMeasurements::new(
                        curve.clone(),
                        if multiple {
                            vec![curve, second]
                        } else {
                            vec![curve]
                        },
                        multiple,
                    ),
                )
                .with_valid_band_hz([50.0, 300.0])
                .unwrap();
                let execution =
                    prepare_channel_execution("left", &prepared, &config, 48_000.0, None).unwrap();
                assert_eq!(
                    execution.target.target_tilt_curve.as_ref().unwrap().freq,
                    prepared.measurements().representative().freq
                );
                let result = execute_prepared_channel(
                    "left",
                    &prepared,
                    &config,
                    48_000.0,
                    &execution,
                    prepared.eq_resources(),
                    Some(ConvolutionSidecarReference::new("left.wav").unwrap()),
                    None,
                )
                .unwrap();
                assert_eq!(result.raw_pre_eq_curve.freq.len(), 11);
                assert_eq!(result.raw_post_eq_curve.freq.len(), 11);
                assert_eq!(result.raw_pre_eq_curve.spl[0], unusable_level);
                if mode == ProcessingMode::LowLatency {
                    assert!(
                        !result.filters.is_empty(),
                        "witness must exercise actual PEQ design"
                    );
                } else {
                    assert!(
                        result
                            .fir_coeffs
                            .as_ref()
                            .is_some_and(|taps| taps.len() == 64)
                    );
                }
                outputs.push((
                    serde_json::to_value(&result.channel.plugins).unwrap(),
                    result.fir_coeffs,
                    result.mean_spl,
                ));
            }
            assert_eq!(outputs[0], outputs[1], "{mode:?}, multiple={multiple}");
        }
    }
}

#[test]
fn preparation_intersects_requested_band_with_measurement_before_dispatch() {
    let prepared = bounded_prepared_measurement();
    for mode in [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
    ] {
        let mut config = RoomConfig::default();
        config.optimizer.processing_mode = mode;
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 20_000.0;
        let execution =
            prepare_channel_execution("left", &prepared, &config, 48_000.0, None).unwrap();
        assert_eq!(execution.target.min_freq, 100.0);
        assert_eq!(execution.optimizer.min_freq, 100.0);
        assert_eq!(execution.preprocessed.score_min_freq, 100.0);
        assert_eq!(execution.target.max_freq, 6000.0);
        assert_eq!(execution.optimizer.max_freq, 6000.0);
    }
}

#[test]
fn preparation_rejects_disjoint_measurement_and_correction_bands() {
    let prepared = bounded_prepared_measurement();
    for (low, high) in [(20.0, 80.0), (7000.0, 20_000.0)] {
        let mut config = RoomConfig::default();
        config.optimizer.min_freq = low;
        config.optimizer.max_freq = high;
        let error = prepare_channel_execution("left", &prepared, &config, 48_000.0, None)
            .err()
            .expect("disjoint bands must not synthesize unsupported correction");
        assert!(
            error
                .to_string()
                .contains("does not overlap measurement support")
        );
    }
}

fn curve() -> Curve {
    Curve {
        freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(500.0), 64),
        spl: Array1::from_elem(64, 80.0),
        ..Curve::default()
    }
}

#[test]
fn clamping_clears_prepared_ssir_path() {
    let curve = curve();
    let config = RoomConfig {
        optimizer: OptimizerConfig {
            min_freq: 20.0,
            max_freq: 500.0,
            ssir_wav_path: Some("prepared.wav".into()),
            ..OptimizerConfig::default()
        },
        ..RoomConfig::default()
    };
    let optimizer =
        build_clamped_optimizer("left", &config, &curve, &curve, 20.0, 500.0, None, false);
    assert_eq!(optimizer.max_freq, 500.0);
    assert!(optimizer.ssir_wav_path.is_none());
}

#[test]
fn clamping_limits_sub_and_applies_overrides() {
    let curve = curve();
    let config = RoomConfig {
        optimizer: OptimizerConfig {
            min_freq: 20.0,
            max_freq: 500.0,
            sub_config: Some(SubOptimizerConfig {
                num_filters: 7,
                max_db: 12.0,
                min_db: -15.0,
                min_q: 0.5,
                max_q: 15.0,
            }),
            ..OptimizerConfig::default()
        },
        ..RoomConfig::default()
    };
    let optimizer =
        build_clamped_optimizer("LFE", &config, &curve, &curve, 20.0, 500.0, None, false);
    assert!(optimizer.max_freq < 500.0);
    assert_eq!(optimizer.num_filters, 7);
    assert_eq!(optimizer.max_db, 12.0);
    assert_eq!(optimizer.min_db, -15.0);
}

#[test]
fn sub_execution_does_not_reintroduce_first_peak_passband_clamp() {
    let curve = Curve {
        freq: ndarray::array![20.0, 30.0, 35.0, 50.0, 80.0, 130.0, 180.0, 200.0],
        spl: ndarray::array![80.0, 85.0, 60.0, 40.0, 82.0, 68.0, 45.0, 20.0],
        ..Default::default()
    };
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 16000.0;
    let bounded = build_clamped_optimizer("LFE", &config, &curve, &curve, 20.0, 130.0, None, false);
    assert_eq!(bounded.max_freq, 130.0);
}

#[test]
fn hybrid_mixed_crossover_serializes_and_realizes_excursion_protection() {
    const SAMPLE_RATE: f64 = 48_000.0;
    const IR_FILE: &str = "hybrid_low_band.wav";

    let raw_curve = Curve {
        freq: Array1::logspace(10.0, 20.0_f64.log10(), 1_600.0_f64.log10(), 161),
        spl: Array1::from_elem(161, 80.0),
        phase: Some(Array1::zeros(161)),
        ..Curve::default()
    };
    let prepared = PreparedChannelInput::from_measurements(
        crate::PreparedChannelMeasurements::new(raw_curve.clone(), vec![raw_curve.clone()], false),
    );
    let mut config = RoomConfig::default();
    config.optimizer.processing_mode = ProcessingMode::Hybrid;
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 1_600.0;
    config.optimizer.num_filters = 1;
    config.optimizer.max_iter = 64;
    config.optimizer.population = 6;
    config.optimizer.refine = false;
    config.optimizer.seed = Some(7);
    config.optimizer.parallel_threads = Some(1);
    config.optimizer.fir = Some(FirConfig {
        taps: 64,
        phase: "linear".into(),
        ..FirConfig::default()
    });
    config.optimizer.mixed_config = Some(MixedModeConfig {
        crossover_freq: 500.0,
        fir_band: "low".into(),
        ..MixedModeConfig::default()
    });
    config.optimizer.excursion_protection = Some(ExcursionProtectionConfig {
        enabled: true,
        auto_detect_f3: false,
        manual_f3_hz: Some(60.0),
        ..ExcursionProtectionConfig::default()
    });

    let execution =
        prepare_channel_execution("left", &prepared, &config, SAMPLE_RATE, None).unwrap();
    assert!(
        !execution.preprocessed.excursion_filters.is_empty(),
        "fixture must generate an excursion-protection filter"
    );
    let result = execute_prepared_channel(
        "left",
        &prepared,
        &config,
        SAMPLE_RATE,
        &execution,
        prepared.eq_resources(),
        Some(ConvolutionSidecarReference::new(IR_FILE).unwrap()),
        None,
    )
    .unwrap();
    let taps = result.fir_coeffs.clone().expect("Hybrid emits FIR taps");
    let serialized_chain: roomeq_model::ChannelDspChain = serde_json::from_slice(
        &serde_json::to_vec(&result.channel).expect("serialize public result chain"),
    )
    .expect("deserialize public result chain");
    let protection_index = serialized_chain
        .plugins
        .iter()
        .position(|plugin| {
            plugin.plugin_type == "eq" && plugin.parameters["label"] == "excursion_protection"
        })
        .expect("serialized Hybrid chain includes excursion protection");
    let crossover_index = serialized_chain
        .plugins
        .iter()
        .position(|plugin| plugin.plugin_type == "band_split")
        .expect("serialized Hybrid chain includes its crossover");
    assert!(
        protection_index < crossover_index,
        "excursion protection must precede the crossover and correction branches"
    );

    struct InlineIr(Vec<f64>);
    impl crate::dsp_realization::ConvolutionIrProvider for InlineIr {
        fn taps(&mut self, ir_file: &str, sample_rate: u32) -> autoeq_core::Result<&[f64]> {
            assert_eq!(ir_file, IR_FILE);
            assert_eq!(sample_rate, SAMPLE_RATE as u32);
            Ok(&self.0)
        }
    }

    let frequencies = ndarray::array![20.0, 30.0, 80.0, 300.0, 1_000.0];
    let mut protected_ir = InlineIr(taps.clone());
    let protected_response =
        crate::dsp_realization::RealizedDsp::new(&serialized_chain, SAMPLE_RATE, &mut protected_ir)
            .unwrap()
            .complex_response(&frequencies)
            .unwrap();

    let mut unprotected_chain = serialized_chain.clone();
    unprotected_chain
        .plugins
        .retain(|plugin| plugin.parameters["label"] != "excursion_protection");
    let mut unprotected_ir = InlineIr(taps);
    let unprotected_response = crate::dsp_realization::RealizedDsp::new(
        &unprotected_chain,
        SAMPLE_RATE,
        &mut unprotected_ir,
    )
    .unwrap()
    .complex_response(&frequencies)
    .unwrap();
    let expected_protection = autoeq_core::response::compute_peq_complex_response(
        &execution.preprocessed.excursion_filters,
        &frequencies,
        SAMPLE_RATE,
    );
    for ((protected, unprotected), expected) in protected_response
        .iter()
        .zip(&unprotected_response)
        .zip(&expected_protection)
    {
        let ratio = protected / unprotected;
        assert!(
            (ratio - expected).norm() < 1e-8,
            "serialized full-chain response must include the exact pre-correction filter once"
        );
    }
    assert!(
        (protected_response[0] / unprotected_response[0]).norm() < 0.25,
        "the serialized protection must attenuate the measured 20 Hz transfer"
    );

    let mut replay_ir = InlineIr(result.fir_coeffs.clone().unwrap());
    let replayed_curve =
        crate::dsp_realization::RealizedDsp::new(&serialized_chain, SAMPLE_RATE, &mut replay_ir)
            .unwrap()
            .apply_to_curve(&raw_curve)
            .unwrap();
    assert_eq!(replayed_curve.freq, result.raw_post_eq_curve.freq);
    for (replayed, reported) in replayed_curve.spl.iter().zip(&result.raw_post_eq_curve.spl) {
        assert!(
            (replayed - reported).abs() < 1e-7,
            "Hybrid's reported output must replay from the same raw input and serialized chain"
        );
    }
    assert!(replayed_curve.spl.iter().all(|level| level.is_finite()));
    assert!(
        replayed_curve
            .phase
            .as_ref()
            .unwrap()
            .iter()
            .all(|phase| phase.is_finite())
    );
}

#[test]
fn sub_upper_bound_is_the_tighter_of_measurement_and_crossover() {
    assert_eq!(sub_optimizer_upper_bound(Some(300.0), Some(160.0)), 160.0);
    assert_eq!(sub_optimizer_upper_bound(Some(90.0), Some(200.0)), 90.0);
    assert_eq!(sub_optimizer_upper_bound(Some(120.0), None), 120.0);
    assert_eq!(sub_optimizer_upper_bound(None, Some(180.0)), 180.0);
}
