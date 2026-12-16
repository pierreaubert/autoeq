use crate::room_optimization::types::ChannelOptimizationResult;
use ndarray::Array1;
use roomeq_model::{
    ChannelDspChain, GroupDelayOptimizationConfig, OptimizerConfig, RoomConfig, SpeakerConfig,
};
use roomeq_model::Curve;
use std::collections::HashMap;

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
pub(super) fn tool_contract_camilladsp_fractional_gd_matches_exported_response() {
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
                let applied = super::super::fir_delay::apply_phase_linear_delay_target(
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
pub(super) fn fractional_gd_sidecars_match_reported_transfer_and_shared_latency() {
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
        let applied = super::super::fir_delay::apply_phase_linear_delay_target(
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
        super::super::super::refresh_temporal_ir_evidence(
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
pub(super) fn gd_delay_colliding_channel_names_publish_independent_sidecars() {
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
    super::super::fir_delay::apply_phase_linear_delay_target(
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
pub(super) fn gd_delay_failure_keeps_previous_coefficients_and_reports() {
    let directory = tempfile::tempdir().unwrap();
    let mut original = channel_result("left", 0.0);
    original.fir_coeffs = Some(vec![1.0]);
    let mut results = HashMap::from([("left".into(), original.clone())]);
    let mut chains = HashMap::from([("left".into(), dsp_chain("left"))]);
    // Owned reservations create a missing output directory, so use a path
    // that cannot become one (an existing regular file) to force failure.
    let file_not_directory = directory.path().join("not-a-directory");
    std::fs::write(&file_not_directory, b"file").unwrap();
    let error = super::super::fir_delay::apply_phase_linear_delay_target(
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
    let error = super::super::fir_delay::apply_phase_linear_delay_target(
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
pub(super) fn gd_delay_keeps_existing_convolution_sidecar_and_applies_each_filter_once() {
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
    super::super::fir_delay::apply_phase_linear_delay_target(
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

pub(super) fn log_freq_grid(start_hz: f64, stop_hz: f64, n: usize) -> Array1<f64> {
    Array1::logspace(10.0, f64::log10(start_hz), f64::log10(stop_hz), n)
}

pub(super) fn measurement_curve_with_delay(
    n: usize,
    delay_ms: f64,
    phase_offset_deg: f64,
) -> Curve {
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

pub(super) fn flat_curve(n: usize) -> Curve {
    Curve {
        freq: log_freq_grid(10.0, 1000.0, n),
        spl: Array1::from_elem(n, 80.0),
        phase: Some(Array1::from_elem(n, 0.0)),
        coherence: Some(Array1::from_elem(n, 1.0)),
        ..Default::default()
    }
}

pub(super) fn channel_result(name: &str, delay_ms: f64) -> ChannelOptimizationResult {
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

pub(super) fn dsp_chain(name: &str) -> ChannelDspChain {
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

pub(super) fn room_config_with_in_memory_speakers(
    speakers: HashMap<String, SpeakerConfig>,
) -> RoomConfig {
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

pub(super) fn gd_config_with_small_budget() -> GroupDelayOptimizationConfig {
    GroupDelayOptimizationConfig {
        enabled: true,
        max_iter: 20,
        popsize: 4,
        tol: 1e-3,
        min_improvement_db: 0.0,
        ..Default::default()
    }
}

pub(super) fn optimizer_with_gd(gd: GroupDelayOptimizationConfig) -> OptimizerConfig {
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

