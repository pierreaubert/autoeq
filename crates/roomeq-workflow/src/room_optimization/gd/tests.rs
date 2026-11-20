use super::misc::{
    apply_gd_opt_result, build_gd_sweep_realisations_with_frequency_samples,
    coherence_average_gd_realisations, corrected_realisation_to_gd_input,
    gd_phase_response_for_curve, interpolate_optional_array_log, source_for_output_channel,
};
use super::{
    effective_optimize_polarity, try_run_gd_opt_with_frequency_samples, try_run_phase_linear_fir_gd,
};
use crate::room_optimization::types::ChannelOptimizationResult;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use ndarray::Array1;
use roomeq_engine::gd_opt::{ChannelGdResult, GroupDelayOptResult};
use roomeq_model::{
    ChannelDspChain, GroupDelayOptimizationConfig, OptimizerConfig, RoomConfig, SpeakerConfig,
};
use roomeq_model::{Curve, MeasurementSource};
use std::collections::HashMap;

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_fractional_gd_matches_exported_response() {
    use num_complex::Complex64;
    use std::io::Write;
    use std::process::{Command, Stdio};
    let binary = std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP backend is required");
    let amplitude = 1_i32 << 28;
    let impulse_offset = 128;
    for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
        for shift_samples in [-0.5, 0.25, 0.5] {
            for original_impulse in [0, 17] {
                let source = tempfile::tempdir().unwrap();
                let destination = tempfile::tempdir().unwrap();
                let mut result = channel_result("left", 0.0);
                let frequencies = Array1::linspace(20.0, 0.46 * sample_rate, 1025);
                result.final_curve.freq = frequencies.clone();
                result.final_curve.spl = Array1::from_elem(frequencies.len(), 80.0);
                result.final_curve.coherence = None;
                result.final_curve.phase =
                    Some(frequencies.mapv(|f| -360.0 * f * original_impulse as f64 / sample_rate));
                let mut coefficients = vec![0.0; 64];
                coefficients[original_impulse] = 1.0;
                result.fir_coeffs = Some(coefficients);
                let mut results = HashMap::from([("left".into(), result)]);
                let mut chains = HashMap::from([("left".into(), dsp_chain("left"))]);
                let applied = super::fir_delay::apply_phase_linear_delay_target(
                    &mut results,
                    &mut chains,
                    &["left".into()],
                    &[shift_samples * 1000.0 / sample_rate],
                    &[false],
                    sample_rate,
                    source.path(),
                )
                .unwrap();
                let effective_samples =
                    original_impulse as f64 + applied[0].1 * sample_rate / 1000.0;
                let mut graph = roomeq_model::DspGraph::new(roomeq_model::default_config_version());
                graph.channels = chains;
                let config_path = destination.path().join("fractional-delay.yml");
                crate::export_dsp_chain_with_convolution_sidecars(
                    &graph,
                    crate::ExportFormat::CamillaDsp,
                    &config_path,
                    sample_rate,
                    source.path(),
                )
                .unwrap();
                // Only the packaged export may be used by playback.
                source.close().unwrap();
                let mut child = Command::new(&binary)
                    .arg(&config_path)
                    .current_dir(destination.path())
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap();
                let mut input = child.stdin.take().unwrap();
                let writer = std::thread::spawn(move || {
                    for index in 0..4096 {
                        let sample = if index == impulse_offset {
                            amplitude
                        } else {
                            0
                        };
                        input.write_all(&sample.to_le_bytes()).unwrap();
                    }
                });
                let output = child.wait_with_output().unwrap();
                writer.join().unwrap();
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(output.stdout.len() % 4, 0);
                let pcm: Vec<_> = output
                    .stdout
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|sample| i32::from_le_bytes(*sample))
                    .collect();
                let report = &results["left"].final_curve;
                let taps = results["left"].fir_coeffs.as_ref().unwrap().len();
                assert!(pcm.len() >= impulse_offset + taps);
                assert!(pcm[..impulse_offset].iter().all(|value| value.abs() <= 16));
                assert!(
                    pcm[impulse_offset + taps..]
                        .iter()
                        .all(|value| value.abs() <= 16)
                );
                for (index, frequency) in frequencies.iter().copied().enumerate() {
                    // DTFT H(f)=sum h[n] exp(-j 2 pi f n/fs), normalized by
                    // the injected S32_LE impulse, not by output DC or peak.
                    let measured: Complex64 = pcm[impulse_offset..impulse_offset + taps]
                        .iter()
                        .enumerate()
                        .map(|(n, value)| {
                            Complex64::from_polar(
                                *value as f64 / amplitude as f64,
                                -std::f64::consts::TAU * frequency * n as f64 / sample_rate,
                            )
                        })
                        .sum();
                    let ideal = Complex64::from_polar(
                        1.0,
                        -std::f64::consts::TAU * frequency * effective_samples / sample_rate,
                    );
                    let reported = Complex64::from_polar(
                        10.0_f64.powf((report.spl[index] - 80.0) / 20.0),
                        report.phase.as_ref().unwrap()[index].to_radians(),
                    );
                    assert!(
                        (20.0 * measured.norm().log10()).abs() <= 0.01,
                        "rate={sample_rate} shift={shift_samples} origin={original_impulse} f={frequency}: magnitude {}",
                        measured.norm()
                    );
                    assert!(
                        (measured - ideal).norm() < 0.002,
                        "delivered fractional-delay phase/magnitude mismatch"
                    );
                    assert!(
                        (measured - reported).norm() < 2e-5,
                        "packaged PCM differs from reported transfer"
                    );
                }
                eprintln!(
                    "fractional GD backend: rate={sample_rate} shift={shift_samples} origin={original_impulse}: 1025 complex bins passed"
                );
            }
        }
    }
}

#[test]
fn fractional_gd_sidecars_match_reported_transfer_and_shared_latency() {
    use num_complex::Complex64;
    for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
        let directory = tempfile::tempdir().unwrap();
        let mut results = HashMap::new();
        let mut chains = HashMap::new();
        for name in ["left", "right", "unknown_phase"] {
            let mut result = channel_result(name, 0.0);
            result.final_curve.freq = Array1::linspace(20.0, 20_000.0, 257);
            result.final_curve.spl = Array1::from_elem(257, 80.0);
            result.final_curve.coherence = None;
            result.final_curve.phase = (name != "unknown_phase").then(|| Array1::zeros(257));
            let mut taps = vec![0.0; 64];
            taps[0] = 1.0;
            result.fir_coeffs = Some(taps);
            results.insert(name.into(), result);
            chains.insert(name.into(), dsp_chain(name));
        }
        let applied = super::fir_delay::apply_phase_linear_delay_target(
            &mut results,
            &mut chains,
            &["left".into(), "right".into()],
            &[0.5 * 1000.0 / sample_rate, 0.0],
            &[true, false],
            sample_rate,
            directory.path(),
        )
        .unwrap();
        assert_eq!(applied.len(), 3);
        for (name, delay, inverted) in applied {
            let chain = &chains[&name];
            let plugin = chain.plugins.last().unwrap();
            let padding = plugin.parameters["gd_common_padding_samples"]
                .as_u64()
                .unwrap();
            assert_eq!(padding, roomeq_engine::fir::GD_DELAY_KERNEL_HALF as u64);
            let samples = padding as f64 + if name == "left" { 0.5 } else { 0.0 };
            assert!((delay - samples * 1000.0 / sample_rate).abs() < 1e-12);
            assert_eq!(plugin.parameters["room_eq_stage"], "pre_route");
            let path = directory
                .path()
                .join(plugin.parameters["ir_file"].as_str().unwrap());
            let decoded = crate::wav::decode_first_channel(&path).unwrap();
            assert_eq!(decoded.sample_rate, sample_rate as u32);
            let report = &results[&name].final_curve;
            for (i, frequency) in report.freq.iter().enumerate() {
                // Independent direct DFT of the emitted f32 WAV, not the
                // production response helper or its in-memory coefficients.
                let actual: Complex64 = decoded
                    .samples
                    .iter()
                    .enumerate()
                    .map(|(n, tap)| {
                        Complex64::from_polar(
                            *tap as f64,
                            -2.0 * std::f64::consts::PI * frequency * n as f64 / sample_rate,
                        )
                    })
                    .sum();
                let expected = Complex64::from_polar(
                    if inverted { -1.0 } else { 1.0 },
                    -2.0 * std::f64::consts::PI * frequency * samples / sample_rate,
                );
                assert!((actual / expected - Complex64::new(1.0, 0.0)).norm() < 0.001);
                assert!((report.spl[i] - 80.0 - 20.0 * actual.norm().log10()).abs() < 1e-5);
                if let Some(phase) = &report.phase {
                    let reported = Complex64::from_polar(
                        10.0_f64.powf((report.spl[i] - 80.0) / 20.0),
                        phase[i].to_radians(),
                    );
                    assert!((reported - actual).norm() < 1e-6);
                }
            }
            assert_eq!(report.phase.is_none(), name == "unknown_phase");
            assert_eq!(
                chain.final_curve.as_ref().unwrap().phase.is_none(),
                name == "unknown_phase"
            );
        }
        let mut room = roomeq_engine::room_result::RoomOptimizationResult {
            finalized_decisions: None,
            channels: chains,
            channel_results: results,
            deployed_source_curves: HashMap::new(),
            combined_pre_score: 0.0,
            combined_post_score: 0.0,
            metadata: crate::test_fixtures::empty_metadata(),
        };
        super::super::refresh_temporal_ir_evidence(
            &mut room,
            &RoomConfig::default(),
            sample_rate,
            directory.path(),
        );
        for chain in room.channels.values() {
            let temporal = chain
                .fir_temporal_masking
                .as_ref()
                .expect("delivered temporal evidence");
            let expected = roomeq_engine::fir::GD_DELAY_KERNEL_HALF as f64 * 1000.0 / sample_rate;
            assert!(
                (temporal.main_time_ms - expected).abs() <= 1000.0 / sample_rate + 1e-12,
                "{} at {sample_rate}: observed {} ms, expected {expected} ms",
                chain.channel,
                temporal.main_time_ms
            );
        }
    }
}

#[test]
fn gd_delay_colliding_channel_names_publish_independent_sidecars() {
    // "A!" and "A?" sanitize to the same artifact stem; the batch prepares
    // every destination before writing, so each channel must own a
    // distinct file carrying its own (here opposite-polarity) kernel.
    let directory = tempfile::tempdir().unwrap();
    let mut results = HashMap::new();
    let mut chains = HashMap::new();
    for name in ["A!", "A?"] {
        results.insert(name.into(), channel_result(name, 0.0));
        chains.insert(name.into(), dsp_chain(name));
    }
    super::fir_delay::apply_phase_linear_delay_target(
        &mut results,
        &mut chains,
        &["A!".into(), "A?".into()],
        &[0.5 / 48.0, 0.5 / 48.0],
        &[false, true],
        48_000.0,
        directory.path(),
    )
    .unwrap();
    let mut files: Vec<(String, Vec<f32>)> = Vec::new();
    for (name, inverted) in [("A!", false), ("A?", true)] {
        let plugin = chains[name].plugins.last().unwrap();
        assert_eq!(plugin.parameters["polarity_inverted"], inverted);
        let file = plugin.parameters["ir_file"].as_str().unwrap().to_string();
        let decoded = crate::wav::decode_first_channel(&directory.path().join(&file)).unwrap();
        files.push((file, decoded.samples));
    }
    assert_ne!(files[0].0, files[1].0, "each channel owns its destination");
    assert_eq!(files[0].1.len(), files[1].1.len());
    for (plain, flipped) in files[0].1.iter().zip(&files[1].1) {
        assert!(
            (plain + flipped).abs() < 1e-7,
            "opposite polarities on disk"
        );
    }
    assert!(files[0].1.iter().any(|sample| sample.abs() > 0.5));
}

#[test]
fn gd_delay_failure_keeps_previous_coefficients_and_reports() {
    let directory = tempfile::tempdir().unwrap();
    let mut original = channel_result("left", 0.0);
    original.fir_coeffs = Some(vec![1.0]);
    let mut results = HashMap::from([("left".into(), original.clone())]);
    let mut chains = HashMap::from([("left".into(), dsp_chain("left"))]);
    // Owned reservations create a missing output directory, so use a path
    // that cannot become one (an existing regular file) to force failure.
    let file_not_directory = directory.path().join("not-a-directory");
    std::fs::write(&file_not_directory, b"file").unwrap();
    let error = super::fir_delay::apply_phase_linear_delay_target(
        &mut results,
        &mut chains,
        &["left".into()],
        &[0.5 / 48.0],
        &[false],
        48_000.0,
        &file_not_directory,
    )
    .unwrap_err();
    assert!(
        error.contains("cannot reserve GD FIR"),
        "unexpected error: {error}"
    );
    assert_eq!(results["left"].fir_coeffs, original.fir_coeffs);
    assert_eq!(results["left"].final_curve.spl, original.final_curve.spl);
    assert_eq!(
        results["left"].final_curve.phase,
        original.final_curve.phase
    );
    assert!(chains["left"].plugins.is_empty());

    results.get_mut("left").unwrap().final_curve.freq = Array1::linspace(20.0, 23_000.0, 32);
    let error = super::fir_delay::apply_phase_linear_delay_target(
        &mut results,
        &mut chains,
        &["left".into()],
        &[0.5 / 48.0],
        &[false],
        48_000.0,
        directory.path(),
    )
    .unwrap_err();
    assert!(error.contains("supported fractional-delay bandwidth"));
    assert!(chains["left"].plugins.is_empty());
}

#[test]
fn gd_delay_keeps_existing_convolution_sidecar_and_applies_each_filter_once() {
    use num_complex::Complex64;
    let directory = tempfile::tempdir().unwrap();
    let coefficients = vec![1.0, -0.25, 0.125];
    let original_path = directory.path().join("existing.wav");
    math_audio_iir_fir::save_fir_to_wav(&coefficients, 48_000, &original_path).unwrap();
    let original_bytes = std::fs::read(&original_path).unwrap();
    let mut result = channel_result("left", 0.0);
    result.final_curve = roomeq_engine::response::apply_complex_response(
        &result.final_curve,
        &roomeq_engine::response::compute_fir_complex_response(
            &coefficients,
            &result.final_curve.freq,
            48_000.0,
        ),
    );
    result.fir_coeffs = Some(coefficients);
    let mut results = HashMap::from([("left".into(), result)]);
    let mut chain = dsp_chain("left");
    chain
        .plugins
        .push(roomeq_engine::output::create_convolution_plugin(
            "existing.wav",
        ));
    let mut chains = HashMap::from([("left".into(), chain)]);
    super::fir_delay::apply_phase_linear_delay_target(
        &mut results,
        &mut chains,
        &["left".into()],
        &[0.5 / 48.0],
        &[false],
        48_000.0,
        directory.path(),
    )
    .unwrap();
    assert_eq!(std::fs::read(original_path).unwrap(), original_bytes);
    assert_eq!(chains["left"].plugins.len(), 2);
    for (i, frequency) in results["left"].final_curve.freq.iter().enumerate() {
        let mut actual = Complex64::new(1.0, 0.0);
        for plugin in &chains["left"].plugins {
            let samples = crate::wav::decode_first_channel(
                &directory
                    .path()
                    .join(plugin.parameters["ir_file"].as_str().unwrap()),
            )
            .unwrap()
            .samples;
            actual *= samples
                .iter()
                .enumerate()
                .map(|(n, tap)| {
                    Complex64::from_polar(
                        *tap as f64,
                        -2.0 * std::f64::consts::PI * frequency * n as f64 / 48_000.0,
                    )
                })
                .sum::<Complex64>();
        }
        let reported = &results["left"].final_curve;
        let response = Complex64::from_polar(
            10.0_f64.powf((reported.spl[i] - 80.0) / 20.0),
            reported.phase.as_ref().unwrap()[i].to_radians(),
        );
        assert!((actual - response).norm() < 1e-6);
    }
}

fn log_freq_grid(start_hz: f64, stop_hz: f64, n: usize) -> Array1<f64> {
    Array1::logspace(10.0, f64::log10(start_hz), f64::log10(stop_hz), n)
}

fn measurement_curve_with_delay(n: usize, delay_ms: f64, phase_offset_deg: f64) -> Curve {
    let freq = log_freq_grid(10.0, 1000.0, n);
    let spl = Array1::from_elem(n, 80.0);
    let phase: Vec<f64> = freq
        .iter()
        .map(|&f| -360.0 * f * delay_ms * 1e-3 + phase_offset_deg)
        .collect();
    Curve {
        freq,
        spl,
        phase: Some(Array1::from(phase)),
        coherence: Some(Array1::from_elem(n, 1.0)),
        ..Default::default()
    }
}

fn flat_curve(n: usize) -> Curve {
    Curve {
        freq: log_freq_grid(10.0, 1000.0, n),
        spl: Array1::from_elem(n, 80.0),
        phase: Some(Array1::from_elem(n, 0.0)),
        coherence: Some(Array1::from_elem(n, 1.0)),
        ..Default::default()
    }
}

fn channel_result(name: &str, delay_ms: f64) -> ChannelOptimizationResult {
    let curve = measurement_curve_with_delay(32, delay_ms, 0.0);
    ChannelOptimizationResult {
        measurement_conditioning: None,
        name: name.to_string(),
        pre_score: 0.0,
        post_score: 0.0,
        initial_curve: curve.clone(),
        final_curve: curve,
        biquads: Vec::new(),
        fir_coeffs: None,
        optimizer_evidence: Vec::new(),
        audibility_veto: Vec::new(),
        veto_adjudication: None,
    }
}

fn dsp_chain(name: &str) -> ChannelDspChain {
    ChannelDspChain {
        physical_correction_target: None,
        channel: name.to_string(),
        plugins: Vec::new(),
        drivers: None,
        initial_curve: None,
        final_curve: None,
        eq_response: None,
        target_curve: None,
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: None,
        early_reflections: None,
        t60_octaves: None,
        speech_transmission: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        early_late_curves: None,
    }
}

fn room_config_with_in_memory_speakers(speakers: HashMap<String, SpeakerConfig>) -> RoomConfig {
    RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn gd_config_with_small_budget() -> GroupDelayOptimizationConfig {
    GroupDelayOptimizationConfig {
        enabled: true,
        max_iter: 20,
        popsize: 4,
        tol: 1e-3,
        min_improvement_db: 0.0,
        ..Default::default()
    }
}

fn optimizer_with_gd(gd: GroupDelayOptimizationConfig) -> OptimizerConfig {
    OptimizerConfig {
        group_delay: Some(gd),
        algorithm: "autoeq:cmaes".to_string(),
        strategy: "lshade".to_string(),
        max_iter: 100,
        population: 10,
        seed: Some(42),
        ..Default::default()
    }
}

#[test]
fn missing_coherence_gates_polarity_off_in_both_gd_paths() {
    // The IIR path gates polarity inline; the FIR path (and any future path)
    // must apply the same rule through the shared helper so the
    // `missing_coherence_delay_only` advisory is honest.
    assert!(effective_optimize_polarity(true, false));
    assert!(!effective_optimize_polarity(true, true));
    assert!(!effective_optimize_polarity(false, false));
    assert!(!effective_optimize_polarity(false, true));
}

#[test]
fn source_for_output_channel_legacy_speaker_map() {
    let curve = flat_curve(8);
    let source = MeasurementSource::InMemory(curve);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source.clone()));
    let config = room_config_with_in_memory_speakers(speakers);
    assert!(source_for_output_channel(&config, "left").is_some());
    assert!(source_for_output_channel(&config, "missing").is_none());
}

#[test]
fn source_for_output_channel_system_role_map() {
    let curve = flat_curve(8);
    let source = MeasurementSource::InMemory(curve);
    let mut speakers = HashMap::new();
    speakers.insert(
        "left_meas".to_string(),
        SpeakerConfig::Single(source.clone()),
    );
    let config = RoomConfig {
        system: Some(roomeq_model::SystemConfig {
            model: roomeq_model::SystemModel::Stereo,
            speakers: HashMap::from([("Left".to_string(), "left_meas".to_string())]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        }),
        ..room_config_with_in_memory_speakers(speakers)
    };
    assert!(source_for_output_channel(&config, "Left").is_some());
    assert!(source_for_output_channel(&config, "left_meas").is_some());
    assert!(source_for_output_channel(&config, "LEFT_MEAS").is_some());
    assert!(source_for_output_channel(&config, "Right").is_none());
}

#[test]
fn source_for_output_channel_group_returns_none() {
    let group = roomeq_model::SpeakerGroup {
        name: "pair".to_string(),
        speaker_name: None,
        measurements: Vec::new(),
        crossover: None,
    };
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Group(group));
    let config = room_config_with_in_memory_speakers(speakers);
    assert!(source_for_output_channel(&config, "left").is_none());
}

#[test]
fn interpolate_optional_array_log_preserves_flat_values() {
    let freq_in = Array1::from_vec(vec![10.0, 100.0, 1000.0]);
    let freq_out = Array1::from_vec(vec![10.0, 100.0, 1000.0]);
    let values = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let out = interpolate_optional_array_log(&freq_out, &freq_in, &values);
    assert_eq!(out.len(), 3);
    assert!((out[0] - 1.0).abs() < 1e-3);
    assert!((out[1] - 2.0).abs() < 1e-3);
    assert!((out[2] - 3.0).abs() < 1e-3);
}

#[test]
fn corrected_realisation_to_gd_input_combines_curves() {
    let raw = measurement_curve_with_delay(16, 1.0, 10.0);
    let initial = flat_curve(16);
    let final_curve = flat_curve(16);
    let input = corrected_realisation_to_gd_input(&raw, &initial, &final_curve).unwrap();
    assert_eq!(input.freq.len(), 16);
    assert_eq!(input.spl.len(), 16);
    assert_eq!(input.phase.len(), 16);
    assert_eq!(input.coherence.len(), 16);
}

#[test]
fn corrected_realisation_to_gd_input_accepts_phase_less_representative() {
    let raw = measurement_curve_with_delay(16, 1.0, 10.0);
    let mut initial = flat_curve(16);
    initial.phase = None;
    let mut final_curve = flat_curve(16);
    final_curve.phase = Some(Array1::from_elem(16, 5.0));

    let input = corrected_realisation_to_gd_input(&raw, &initial, &final_curve)
        .expect("the final phase is the DSP phase when the representative has no phase");
    let expected = (raw.phase.as_ref().unwrap()[0] + 5.0).to_radians();
    assert!((input.phase[0] - expected).abs() < 1e-12);
}

#[test]
fn coherence_average_gd_realisations_uses_circular_phase_mean() {
    let make_input = |phase_deg: f64| roomeq_engine::gd_opt::ChannelMeasurementInput {
        freq: Array1::from_vec(vec![100.0]),
        spl: Array1::from_vec(vec![80.0]),
        phase: Array1::from_vec(vec![phase_deg.to_radians()]),
        coherence: Array1::from_vec(vec![1.0]),
        resolution: None,
    };
    let realisations = vec![vec![make_input(179.0)], vec![make_input(-179.0)]];

    let averaged = coherence_average_gd_realisations(&realisations).unwrap();
    assert_eq!(averaged.len(), 1);
    assert!((averaged[0].spl[0] - 80.0).abs() < 1e-12);
    assert!(
        (averaged[0].phase[0].abs() - std::f64::consts::PI).abs() < 1e-12,
        "wrapped phases should average around ±180°, got {} rad",
        averaged[0].phase[0]
    );
}

#[test]
fn corrected_realisation_to_gd_input_missing_phase_returns_none() {
    let mut raw = measurement_curve_with_delay(16, 1.0, 10.0);
    raw.phase = None;
    let initial = flat_curve(16);
    let final_curve = flat_curve(16);
    assert!(corrected_realisation_to_gd_input(&raw, &initial, &final_curve).is_none());
}

#[test]
fn corrected_realisation_to_gd_input_missing_coherence_returns_none() {
    let mut raw = measurement_curve_with_delay(16, 1.0, 10.0);
    raw.coherence = None;
    let initial = flat_curve(16);
    let final_curve = flat_curve(16);
    assert!(corrected_realisation_to_gd_input(&raw, &initial, &final_curve).is_none());
}

#[test]
fn build_gd_sweep_realisations_requires_at_least_two_sweeps() {
    let curve = flat_curve(8);
    let source = MeasurementSource::InMemory(curve);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source));
    let config = room_config_with_in_memory_speakers(speakers);

    let mut results = HashMap::new();
    results.insert("left".to_string(), channel_result("left", 0.0));

    // Single InMemory source yields one realisation — not enough.
    assert!(
        build_gd_sweep_realisations_with_frequency_samples(
            &config,
            &results,
            &["left".to_string()],
            crate::DEFAULT_FREQUENCY_SAMPLES,
        )
        .is_none()
    );
}

#[test]
fn build_gd_sweep_realisations_with_multiple_sweeps() {
    let sweeps = vec![flat_curve(16), flat_curve(16)];
    let source = MeasurementSource::InMemoryMultiple(sweeps);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source.clone()));
    speakers.insert("right".to_string(), SpeakerConfig::Single(source));
    let config = room_config_with_in_memory_speakers(speakers);

    let mut results = HashMap::new();
    results.insert("left".to_string(), channel_result("left", 0.0));
    results.insert("right".to_string(), channel_result("right", 0.0));

    let realisations = build_gd_sweep_realisations_with_frequency_samples(
        &config,
        &results,
        &["left".to_string(), "right".to_string()],
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert_eq!(realisations.len(), 2);
    for sweep in &realisations {
        assert_eq!(sweep.len(), 2);
    }
}

#[test]
fn build_gd_sweep_realisations_missing_channel_returns_none() {
    let sweeps = vec![flat_curve(16), flat_curve(16)];
    let source = MeasurementSource::InMemoryMultiple(sweeps);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source));
    let config = room_config_with_in_memory_speakers(speakers);

    let mut results = HashMap::new();
    results.insert("left".to_string(), channel_result("left", 0.0));

    assert!(
        build_gd_sweep_realisations_with_frequency_samples(
            &config,
            &results,
            &["left".to_string(), "right".to_string()],
            crate::DEFAULT_FREQUENCY_SAMPLES,
        )
        .is_none()
    );
}

#[test]
fn apply_gd_opt_result_inserts_delay_polarity_and_ap_plugins() {
    let sample_rate = 48000.0;
    let _freqs = log_freq_grid(10.0, 1000.0, 16);
    let ap_filter = Biquad::new(BiquadFilterType::AllPass, 100.0, sample_rate, 1.0, 0.0);
    let result = GroupDelayOptResult {
        band: (20.0, 160.0),
        per_channel: vec![ChannelGdResult {
            delay_ms: 2.5,
            polarity_inverted: true,
            ap_filters: vec![ap_filter],
            channel_gd_pre_rms_ms: 1.0,
            channel_gd_post_rms_ms: 0.1,
        }],
        sum_gd_pre_rms_ms: 1.0,
        sum_gd_post_rms_ms: 0.1,
        mean_coherence: 1.0,
        improvement_db: 20.0,
    };

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));

    let applied = apply_gd_opt_result(
        &result,
        &["left".to_string()],
        &mut channel_results,
        &mut channel_chains,
        sample_rate,
    );
    assert!(applied);

    let chain = channel_chains.get("left").unwrap();
    assert_eq!(chain.plugins.len(), 3);
    assert!(chain.plugins.iter().any(|p| p.plugin_type == "gain"));
    assert!(chain.plugins.iter().any(|p| p.plugin_type == "delay"));
    assert!(chain.plugins.iter().any(|p| p.plugin_type == "eq"));
    assert!(chain.plugins.iter().all(|plugin| {
        plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)
            == Some("pre_route")
    }));
    assert!(
        channel_results
            .get("left")
            .unwrap()
            .final_curve
            .phase
            .is_some()
    );
}

#[test]
fn apply_gd_opt_result_no_changes_when_controls_are_zero() {
    let sample_rate = 48000.0;
    let result = GroupDelayOptResult {
        band: (20.0, 160.0),
        per_channel: vec![ChannelGdResult {
            delay_ms: 0.0,
            polarity_inverted: false,
            ap_filters: Vec::new(),
            channel_gd_pre_rms_ms: 0.0,
            channel_gd_post_rms_ms: 0.0,
        }],
        sum_gd_pre_rms_ms: 0.0,
        sum_gd_post_rms_ms: 0.0,
        mean_coherence: 1.0,
        improvement_db: 0.0,
    };

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));

    let applied = apply_gd_opt_result(
        &result,
        &["left".to_string()],
        &mut channel_results,
        &mut channel_chains,
        sample_rate,
    );
    assert!(!applied);
    assert!(channel_chains.get("left").unwrap().plugins.is_empty());
}

#[test]
fn gd_phase_response_for_curve_delay_only() {
    let freqs = Array1::from_vec(vec![20.0, 50.0, 100.0]);
    let response = gd_phase_response_for_curve(&freqs, 1.0, false, &[], 48000.0);
    assert_eq!(response.len(), 3);
    // Delay of 1 ms gives unit magnitude and non-zero phase at non-zero frequencies.
    for h in &response {
        assert!((h.norm() - 1.0).abs() < 1e-9);
    }
    assert!(response[1].arg().abs() > 0.0);
}

#[test]
fn gd_phase_response_for_curve_polarity_inverts_phase() {
    let freqs = Array1::from_vec(vec![100.0]);
    let response_normal = gd_phase_response_for_curve(&freqs, 0.0, false, &[], 48000.0);
    let response_inverted = gd_phase_response_for_curve(&freqs, 0.0, true, &[], 48000.0);
    assert!((response_normal[0] + response_inverted[0]).norm() < 1e-9);
}

#[test]
fn gd_phase_response_for_curve_with_allpass() {
    let freqs = Array1::from_vec(vec![80.0, 100.0, 120.0]);
    let ap = Biquad::new(BiquadFilterType::AllPass, 100.0, 48000.0, 2.0, 0.0);
    let response = gd_phase_response_for_curve(&freqs, 0.0, false, &[ap], 48000.0);
    assert_eq!(response.len(), 3);
    for h in &response {
        assert!((h.norm() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn try_run_gd_opt_disabled_returns_none() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.group_delay = Some(GroupDelayOptimizationConfig {
        enabled: false,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    assert!(
        try_run_gd_opt_with_frequency_samples(
            &config,
            &mut channel_results,
            &mut channel_chains,
            48000.0,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        )
        .is_none()
    );
}

#[test]
fn try_run_gd_opt_no_phase_data_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());

    let mut channel_results = HashMap::new();
    let mut ch = channel_result("left", 0.0);
    ch.final_curve.phase = None;
    channel_results.insert("left".to_string(), ch);
    let mut ch = channel_result("right", 0.0);
    ch.final_curve.phase = None;
    channel_results.insert("right".to_string(), ch);
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("no_phase_data"));
}

#[test]
fn try_run_gd_opt_single_channel_returns_none() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));

    assert!(
        try_run_gd_opt_with_frequency_samples(
            &config,
            &mut channel_results,
            &mut channel_chains,
            48000.0,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        )
        .is_none()
    );
}

#[test]
fn try_run_gd_opt_frequency_grid_mismatch_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    let mut ch = channel_result("right", 0.0);
    ch.final_curve.freq = log_freq_grid(15.0, 1500.0, 16);
    channel_results.insert("right".to_string(), ch);
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("frequency_grid_mismatch"));
}

#[test]
fn try_run_gd_opt_empty_band_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());
    config.optimizer.min_freq = 200.0; // above the 80 Hz-derived band hi of 160 Hz

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("empty_band"));
}

#[test]
fn try_run_gd_opt_coherence_below_threshold() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.coherence_threshold = 0.99;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    let mut ch = channel_result("left", 0.0);
    ch.final_curve.coherence = Some(Array1::from_elem(32, 0.5));
    channel_results.insert("left".to_string(), ch);
    let mut ch = channel_result("right", 0.0);
    ch.final_curve.coherence = Some(Array1::from_elem(32, 0.5));
    channel_results.insert("right".to_string(), ch);
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("coherence_below_threshold"));
}

#[test]
fn try_run_gd_opt_successful_optimization() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false; // avoid needing sweep realisations
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_phase_linear_fir_gd_disabled_returns_none() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer.group_delay = Some(GroupDelayOptimizationConfig {
        enabled: false,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();

    assert!(
        try_run_phase_linear_fir_gd(
            &config,
            &mut channel_results,
            &mut channel_chains,
            48000.0,
            Some(std::env::temp_dir().as_path())
        )
        .is_none()
    );
}

#[test]
fn try_run_phase_linear_fir_gd_no_phase_data_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(16))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());

    let mut channel_results = HashMap::new();
    let mut ch = channel_result("left", 0.0);
    ch.final_curve.phase = None;
    channel_results.insert("left".to_string(), ch);
    let mut ch = channel_result("right", 0.0);
    ch.final_curve.phase = None;
    channel_results.insert("right".to_string(), ch);
    let mut channel_chains = HashMap::new();

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        Some(std::env::temp_dir().as_path()),
    )
    .unwrap();
    assert!(summary.advisory.contains("no_phase_data"));
}

#[test]
fn try_run_phase_linear_fir_gd_successful_optimization() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 64,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        Some(std::env::temp_dir().as_path()),
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_gd_opt_missing_coherence_runs_delay_only() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    let mut ch = channel_result("left", 2.0);
    ch.final_curve.coherence = None;
    ch.initial_curve.coherence = None;
    channel_results.insert("left".to_string(), ch);
    let mut ch = channel_result("right", 0.0);
    ch.final_curve.coherence = None;
    ch.initial_curve.coherence = None;
    channel_results.insert("right".to_string(), ch);
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("missing_coherence_delay_only"));
}

#[test]
fn try_run_gd_opt_mixed_phase_mode_runs() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::MixedPhase;
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_gd_opt_adaptive_allpass_with_bootstrap_realisations() {
    let sweeps = vec![flat_curve(32), flat_curve(32)];
    let source = MeasurementSource::InMemoryMultiple(sweeps);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source.clone()));
    speakers.insert("right".to_string(), SpeakerConfig::Single(source));
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = true;
    gd.ap_per_channel = 1;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_gd_opt_adaptive_allpass_with_system_role_bootstrap_realisations() {
    let sweeps = vec![flat_curve(32), flat_curve(32)];
    let source = MeasurementSource::InMemoryMultiple(sweeps);
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Single(source.clone()));
    speakers.insert("right".to_string(), SpeakerConfig::Single(source));
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.system = Some(roomeq_model::SystemConfig {
        model: roomeq_model::SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        ..Default::default()
    });
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = true;
    gd.ap_per_channel = 1;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("L".to_string(), channel_result("L", 2.0));
    channel_results.insert("R".to_string(), channel_result("R", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("L".to_string(), dsp_chain("L"));
    channel_chains.insert("R".to_string(), dsp_chain("R"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(
        !summary
            .advisory
            .contains("allpass_disabled_no_bootstrap_realisations"),
        "{summary:?}"
    );
}

#[test]
fn try_run_gd_opt_hybrid_mode_band_exceeds_crossover_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    config.optimizer = optimizer_with_gd(gd);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::Hybrid;
    config.optimizer.mixed_config = Some(roomeq_model::MixedModeConfig {
        crossover_freq: 50.0,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    assert!(
        try_run_gd_opt_with_frequency_samples(
            &config,
            &mut channel_results,
            &mut channel_chains,
            48000.0,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        )
        .is_none()
    );
}

#[test]
fn try_run_phase_linear_fir_gd_skips_missing_fir_without_regeneration() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 64,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        Some(std::env::temp_dir().as_path()),
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
    assert!(channel_results["left"].fir_coeffs.is_none());
    assert!(channel_results["right"].fir_coeffs.is_none());
    assert!(channel_chains.is_empty());
}

#[test]
fn try_run_gd_opt_with_crossover_config_uses_crossover_freq() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    config.optimizer = optimizer_with_gd(gd);
    config.crossovers = Some(HashMap::from([(
        "xo".to_string(),
        roomeq_model::CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: Some(100.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_gd_opt_mixed_phase_mode_ap_limited() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::MixedPhase;
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    gd.ap_per_channel = 2;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_phase_linear_fir_gd_with_existing_fir_coeffs() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 64,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    let mut left = channel_result("left", 2.0);
    left.fir_coeffs = Some(vec![0.0_f64; 64]);
    let mut right = channel_result("right", 0.0);
    right.fir_coeffs = Some(vec![0.0_f64; 64]);
    channel_results.insert("left".to_string(), left);
    channel_results.insert("right".to_string(), right);
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        Some(std::env::temp_dir().as_path()),
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_phase_linear_fir_gd_missing_coherence_delay_only() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    let mut gd = gd_config_with_small_budget();
    gd.optimize_polarity = true;
    config.optimizer = optimizer_with_gd(gd);
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 64,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    let mut left = channel_result("left", 2.0);
    left.final_curve.coherence = None;
    left.initial_curve.coherence = None;
    // Anti-phase right channel: same GD slope as left but shifted 180 degrees,
    // so a polarity flip is the only control that could "align" the sum.
    // With coherence missing, that flip must stay gated off (delay-only),
    // exactly like the IIR GD path.
    let mut right = channel_result("right", 2.0);
    right.final_curve.phase = right.final_curve.phase.map(|p| p + 180.0);
    right.initial_curve.phase = right.initial_curve.phase.map(|p| p + 180.0);
    right.final_curve.coherence = None;
    right.initial_curve.coherence = None;
    channel_results.insert("left".to_string(), left);
    channel_results.insert("right".to_string(), right);
    let mut channel_chains = HashMap::new();

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        Some(std::env::temp_dir().as_path()),
    )
    .unwrap();
    assert!(summary.advisory.contains("missing_coherence_delay_only"));
    assert!(
        summary
            .per_channel_polarity_inverted
            .iter()
            .all(|inverted| !inverted),
        "missing coherence must gate polarity optimization off (delay-only), got {:?}",
        summary.per_channel_polarity_inverted
    );
}

#[test]
fn try_run_gd_opt_phase_linear_mode_maps_to_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    config.optimizer = optimizer_with_gd(gd);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("phase_linear_no_target"));
}

#[test]
fn try_run_gd_opt_adaptive_allpass_without_bootstrap_disables_aps() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = true;
    gd.ap_per_channel = 1;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(
        summary.advisory.contains("success")
            || summary.advisory.contains("minimal")
            || summary.advisory.contains("allpass_disabled")
    );
}

#[test]
fn try_run_gd_opt_empty_ap_range_runs_delay_only() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(48))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(48))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    gd.ap_per_channel = 1;
    config.optimizer = optimizer_with_gd(gd);
    config.optimizer.min_freq = 1.0;
    config.crossovers = Some(HashMap::from([(
        "xo".to_string(),
        roomeq_model::CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: Some(20.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn try_run_gd_opt_minimal_improvement_advisory() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    let mut gd = gd_config_with_small_budget();
    gd.adaptive_allpass = false;
    gd.min_improvement_db = 1000.0;
    config.optimizer = optimizer_with_gd(gd);

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 0.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();
    channel_chains.insert("left".to_string(), dsp_chain("left"));
    channel_chains.insert("right".to_string(), dsp_chain("right"));

    let summary = try_run_gd_opt_with_frequency_samples(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    assert!(summary.advisory.contains("minimal"));
}

#[test]
fn try_run_phase_linear_fir_gd_without_output_dir() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve(32))),
    );
    let mut config = room_config_with_in_memory_speakers(speakers);
    config.optimizer.processing_mode = roomeq_model::ProcessingMode::PhaseLinear;
    config.optimizer = optimizer_with_gd(gd_config_with_small_budget());
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 64,
        ..Default::default()
    });

    let mut channel_results = HashMap::new();
    channel_results.insert("left".to_string(), channel_result("left", 2.0));
    channel_results.insert("right".to_string(), channel_result("right", 0.0));
    let mut channel_chains = HashMap::new();

    let summary = try_run_phase_linear_fir_gd(
        &config,
        &mut channel_results,
        &mut channel_chains,
        48000.0,
        None,
    )
    .unwrap();
    assert!(summary.advisory.contains("success") || summary.advisory.contains("minimal"));
}

#[test]
fn corrected_and_averaged_gd_inputs_keep_original_resolution() {
    let raw = Curve {
        freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 200.0]),
        spl: Array1::from_elem(5, 80.0),
        phase: Some(Array1::zeros(5)),
        coherence: Some(Array1::ones(5)),
        ..Default::default()
    };
    let dense = autoeq_core::interpolate_response(&Array1::linspace(20.0, 200.0, 128), &raw);
    let first = corrected_realisation_to_gd_input(&raw, &dense, &dense).unwrap();
    assert_eq!(
        first.resolution.as_ref().unwrap().width_octaves(80.0),
        Some(2.0)
    );
    let mut second = first.clone();
    second.resolution = first
        .resolution
        .as_ref()
        .unwrap()
        .with_smoothing(vec![(20.0, 4.0), (200.0, 4.0)]);
    let averaged = coherence_average_gd_realisations(&[vec![first], vec![second]]).unwrap();
    assert_eq!(
        averaged[0].resolution.as_ref().unwrap().width_octaves(80.0),
        Some(4.0)
    );
}
