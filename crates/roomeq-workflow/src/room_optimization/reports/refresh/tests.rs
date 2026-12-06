
use super::helpers::deployed_fir_coefficients;
use super::refresh_direct_early_late_reports;
use super::refresh_final_reports;
use super::refresh_temporal_ir_evidence;

#[cfg(test)]
pub(super) mod serialized_waveform_tests {
    use super::super::*;
    use super::*;
    use math_audio_iir_fir::KautzFilter;

    #[test]
    fn serial_fir_composition_matches_direct_oracle_and_checks_resources() {
        let dir = tempfile::tempdir().unwrap();
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        for (name, taps) in [("a.wav", vec![1.0, 2.0, 3.0]), ("b.wav", vec![4.0, 5.0])] {
            let mut writer = hound::WavWriter::create(
                dir.path().join(name),
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 48_000,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .unwrap();
            for tap in taps {
                writer.write_sample(tap as f32).unwrap();
            }
            writer.finalize().unwrap();
            chain
                .plugins
                .push(roomeq_engine::output::create_convolution_plugin(name));
        }
        let taps = deployed_fir_coefficients(Some(chain), None, dir.path(), 48_000.0).unwrap();
        // Direct polynomial multiplication, including the last nonzero tail.
        assert_eq!(taps.len(), 4);
        for (actual, expected) in taps.iter().zip([4.0, 13.0, 22.0, 15.0]) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert!(deployed_fir_coefficients(Some(chain), None, dir.path(), 96_000.0).is_none());
        chain.plugins.push(roomeq_model::PluginConfigWrapper {
            plugin_type: "band_split".into(),
            parameters: serde_json::json!({}),
        });
        assert!(deployed_fir_coefficients(Some(chain), None, dir.path(), 48_000.0).is_none());
    }

    #[test]
    fn serial_fir_temporal_evidence_composes_all_resources_and_rejects_partial_sets() {
        let dir = tempfile::tempdir().unwrap();
        for rate in [48_000_u32, 96_000] {
            let mut result = crate::test_fixtures::single_channel_room_result("L");
            let channel = result.channel_results.get_mut("L").unwrap();
            channel.initial_curve.phase =
                Some(ndarray::Array1::zeros(channel.initial_curve.freq.len()));
            // A retained single-stage kernel must not override two emitted resources.
            channel.fir_coeffs = Some(vec![1.0]);
            let delay = rate as usize / 1000;
            let mut taps = vec![0.0; delay + 1];
            taps[delay] = 1.0;
            for name in ["a.wav", "b.wav"] {
                let mut writer = hound::WavWriter::create(
                    dir.path().join(name),
                    hound::WavSpec {
                        channels: 1,
                        sample_rate: rate,
                        bits_per_sample: 32,
                        sample_format: hound::SampleFormat::Float,
                    },
                )
                .unwrap();
                for &value in &taps {
                    writer.write_sample(value as f32).unwrap();
                }
                writer.finalize().unwrap();
            }
            result.channels.get_mut("L").unwrap().plugins = ["a.wav", "b.wav"]
                .into_iter()
                .map(|name| roomeq_model::PluginConfigWrapper {
                    plugin_type: "convolution".into(),
                    parameters: serde_json::json!({"ir_file": name}),
                })
                .collect();
            refresh_temporal_ir_evidence(
                &mut result,
                &RoomConfig::default(),
                f64::from(rate),
                dir.path(),
            );
            let metrics = result.channels["L"].fir_temporal_masking.as_ref().unwrap();
            assert!(
                (metrics.main_time_ms - 2.0).abs() < 0.05,
                "{rate}: {metrics:?}"
            );

            // Resolve every resource: missing later stages cannot leave a partial pass.
            result.channels.get_mut("L").unwrap().plugins[1].parameters["ir_file"] =
                serde_json::json!("missing.wav");
            refresh_temporal_ir_evidence(
                &mut result,
                &RoomConfig::default(),
                f64::from(rate),
                dir.path(),
            );
            assert!(result.channels["L"].fir_temporal_masking.is_none());
            assert!(result.channels["L"].post_ir.is_none());
        }
    }

    #[test]
    fn serialized_kautz_waveform_matches_streamed_bank_gain_and_delay() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let mut result = crate::test_fixtures::single_channel_room_result("L");
            let channel = result.channel_results.get_mut("L").unwrap();
            channel.initial_curve.spl.fill(80.0);
            channel.initial_curve.phase =
                Some(ndarray::Array1::zeros(channel.initial_curve.freq.len()));
            // No PEQ surrogate is necessary to describe this emitted bank.
            channel.biquads.clear();
            let filter = serde_json::json!({
                "topology": "kautz_filter", "filter_type": "peak",
                "freq": 75.0, "q": 2.0, "db_gain": 0.0,
                "kautz_sections": [
                    {"pole_freq": 75.0, "q": 2.0, "gain": -0.025},
                    {"pole_freq": 135.0, "q": 3.0, "gain": 0.018}
                ]
            });
            result.channels.get_mut("L").unwrap().plugins = vec![
                roomeq_engine::output::create_labeled_eq_plugin_from_filter_configs(
                    vec![filter],
                    "kautz_modal",
                ),
                roomeq_engine::output::create_gain_plugin(-6.0),
                roomeq_engine::output::create_delay_plugin(128_000.0 / rate),
            ];
            refresh_temporal_ir_evidence(&mut result, &RoomConfig::default(), rate, Path::new("."));
            let reported = result.channels["L"]
                .post_ir
                .as_ref()
                .expect("phase-supported serialized waveform");
            let mut bank = KautzFilter::from_room_modes(&[(75.0, 2.0), (135.0, 3.0)], rate);
            bank.sections[0].gain = -0.025;
            bank.sections[1].gain = 0.018;
            let mut expected = vec![0.0; reported.amplitude.len()];
            for (sample, value) in expected.iter_mut().enumerate().skip(128) {
                let input = if sample == 128 { 1.0 } else { 0.0 };
                *value = 10.0_f64.powf(-6.0 / 20.0) * (input + bank.process(input));
            }
            let error = reported
                .amplitude
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                error < 1e-9,
                "{rate} Hz: waveform differs from streamed playback by {error}"
            );
        }
    }

    #[test]
    fn serialized_waveform_failure_clears_stale_views_without_peq_fallback() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let initial = &mut result.channel_results.get_mut("L").unwrap().initial_curve;
        initial.phase = Some(ndarray::Array1::zeros(initial.freq.len()));
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_gain_plugin(-3.0)];
        refresh_temporal_ir_evidence(
            &mut result,
            &RoomConfig::default(),
            48_000.0,
            Path::new("."),
        );
        assert!(result.channels["L"].post_ir.is_some());
        result.channels.get_mut("L").unwrap().plugins = vec![
            roomeq_engine::output::create_labeled_eq_plugin_from_filter_configs(
                vec![serde_json::json!({
                    "topology": "kautz_filter",
                    "kautz_sections": [{"pole_freq": 75.0, "q": 2.0, "gain": "invalid"}]
                })],
                "kautz_modal",
            ),
        ];
        refresh_temporal_ir_evidence(
            &mut result,
            &RoomConfig::default(),
            48_000.0,
            Path::new("."),
        );
        assert!(result.channels["L"].pre_ir.is_none());
        assert!(result.channels["L"].post_ir.is_none());
    }
}

use super::*;
use crate::test_fixtures::single_channel_room_result;

#[test]
fn report_refresh_scores_routed_bass_correction_not_composite_programme_energy() {
    let mut result = single_channel_room_result("LFE");
    let initial = result.channel_results["LFE"].initial_curve.clone();
    let chain = result.channels.get_mut("LFE").unwrap();
    chain.plugins = vec![roomeq_engine::topology::mark_route_owned_plugin(
        roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
    )];
    let mut composite =
        crate::chain_realization::routed_baseline_curve(chain, &initial, 48_000.0).unwrap();
    // Redirected inputs can add non-flat programme energy at the physical
    // sub. It is not the LFE input's correction transfer.
    for (f, level) in composite.freq.iter().zip(composite.spl.iter_mut()) {
        *level += 6.0 * (-(f / 80.0).ln().powi(2) / 0.3).exp();
    }
    result.channel_results.get_mut("LFE").unwrap().final_curve = composite;
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 120.0;
    refresh_final_reports(&mut result, &config, 48_000.0, Path::new("."));
    let channel = &result.channel_results["LFE"];
    assert!(
        (channel.pre_score - channel.post_score).abs() < 1e-10,
        "route-only correction must remain identity after report refresh: {} -> {}",
        channel.pre_score,
        channel.post_score
    );
}

#[test]
fn temporal_ir_evidence_populated_for_fir_chain_before_gate() {
    // Regression test: stages that add FIR taps late in the pipeline must
    // have temporal masking evidence available before the final safety
    // gate, otherwise runtime acceptance fails with
    // `pre_ringing_evidence_missing`.
    let mut result = single_channel_room_result("L");
    let ch_result = result.channel_results.get_mut("L").expect("channel result");
    // IR waveforms require phase data on the measurement.
    let n = ch_result.initial_curve.freq.len();
    ch_result.initial_curve.phase = Some(ndarray::Array1::zeros(n));
    ch_result.fir_coeffs = Some(vec![0.0, 1.0, 0.0]);
    result.channels.get_mut("L").unwrap().plugins.push(
        roomeq_engine::output::create_convolution_plugin("retained.wav"),
    );
    assert!(result.channels["L"].fir_temporal_masking.is_none());

    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    );

    let chain = &result.channels["L"];
    assert!(chain.fir_temporal_masking.is_some());
    assert!(chain.pre_ir.is_some());
    assert!(chain.post_ir.is_some());

    result.channel_results.get_mut("L").unwrap().fir_coeffs = None;
    result
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .retain(|plugin| plugin.plugin_type != "convolution");
    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    );
    assert!(
        result.channels["L"].fir_temporal_masking.is_none(),
        "evidence from a removed FIR stage must not survive refresh"
    );
}

#[test]
fn temporal_ir_evidence_loads_deployed_convolution_sidecar() {
    let directory = tempfile::tempdir().unwrap();
    let filename = "L_fir_48000hz.wav";
    let path = directory.path().join(filename);
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for index in 0..4096 {
        writer
            .write_sample::<f32>(if index == 2048 { 1.0 } else { 0.0 })
            .unwrap();
    }
    writer.finalize().unwrap();

    let mut result = single_channel_room_result("L");
    let ch_result = result.channel_results.get_mut("L").unwrap();
    let n = ch_result.initial_curve.freq.len();
    ch_result.initial_curve.phase = Some(ndarray::Array1::zeros(n));
    assert!(ch_result.fir_coeffs.is_none());
    result
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({"ir_file": filename}),
        });

    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        directory.path(),
    );

    let masking = result.channels["L"]
        .fir_temporal_masking
        .as_ref()
        .expect("deployed FIR temporal evidence");
    assert_eq!(masking.main_index, 2048);
    assert!((masking.main_time_ms - 2048.0 / 48.0).abs() < 1e-12);
}

#[test]
fn temporal_ir_evidence_absent_without_fir() {
    let mut result = single_channel_room_result("L");

    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    );

    assert!(result.channels["L"].fir_temporal_masking.is_none());
}

#[test]
fn temporal_ir_refresh_clears_waveforms_when_phase_evidence_is_unavailable() {
    let mut result = single_channel_room_result("L");
    let initial = &mut result.channel_results.get_mut("L").unwrap().initial_curve;
    initial.phase = Some(ndarray::Array1::zeros(initial.freq.len()));
    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    );
    assert!(result.channels["L"].pre_ir.is_some());
    assert!(result.channels["L"].post_ir.is_some());
    result
        .channel_results
        .get_mut("L")
        .unwrap()
        .initial_curve
        .phase = None;
    refresh_temporal_ir_evidence(
        &mut result,
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    );
    assert!(
        result.channels["L"].pre_ir.is_none(),
        "stale measured-phase pre-IR survived"
    );
    assert!(
        result.channels["L"].post_ir.is_none(),
        "stale measured-phase post-IR survived"
    );
}

#[test]
fn temporal_ir_uses_primary_seat_phase_when_spatial_average_has_none() {
    let mut result = single_channel_room_result("L");
    // The spatial average (the channel's initial curve) carries no phase.
    assert!(result.channel_results["L"].initial_curve.phase.is_none());
    let mut primary = result.channel_results["L"].initial_curve.clone();
    primary.phase = Some(ndarray::Array1::zeros(primary.freq.len()));
    let secondary = result.channel_results["L"].initial_curve.clone();
    let mut config = RoomConfig::default();
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(autoeq_measurements::MeasurementSource::InMemoryMultiple(
            vec![primary, secondary],
        )),
    );
    refresh_temporal_ir_evidence(&mut result, &config, 48_000.0, Path::new("."));
    assert!(result.channels["L"].pre_ir.is_some());
    assert!(result.channels["L"].post_ir.is_some());
    let stage = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "waveform_views")
        .unwrap();
    let post = stage
        .checks
        .iter()
        .find(|check| check.id == "post_ir:L")
        .unwrap();
    assert!(post.passed, "{post:?}");
}

#[test]
fn temporal_ir_resolves_waveform_basis_through_system_speaker_mapping() {
    let mut result = single_channel_room_result("L");
    assert!(result.channel_results["L"].initial_curve.phase.is_none());
    let mut primary = result.channel_results["L"].initial_curve.clone();
    primary.phase = Some(ndarray::Array1::zeros(primary.freq.len()));
    let secondary = result.channel_results["L"].initial_curve.clone();
    let mut config = RoomConfig::default();
    // Channel results are keyed by role; the speaker config lives
    // under its speaker key and is reachable only via system mapping.
    config.speakers.insert(
        "left".into(),
        SpeakerConfig::Single(autoeq_measurements::MeasurementSource::InMemoryMultiple(
            vec![primary, secondary],
        )),
    );
    config.system = Some(roomeq_model::SystemConfig {
        model: roomeq_model::SystemModel::Stereo,
        speakers: [("L".into(), "left".into())].into(),
        ..Default::default()
    });
    refresh_temporal_ir_evidence(&mut result, &config, 48_000.0, Path::new("."));
    assert!(result.channels["L"].pre_ir.is_some());
    assert!(result.channels["L"].post_ir.is_some());
}

#[test]
fn direct_early_late_reports_populated_when_enabled_with_irs() {
    let pre_ir = roomeq_model::IrWaveform {
        time_ms: (0..16).map(|i| i as f64 * 0.1).collect(),
        amplitude: (0..16).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect(),
    };
    let mut post_ir = pre_ir.clone();
    post_ir.amplitude[0] = 0.5;
    post_ir.amplitude[10] = 0.25;
    let mut result = single_channel_room_result("L");
    let chain = result.channels.get_mut("L").expect("chain");
    chain.pre_ir = Some(pre_ir);
    chain.post_ir = Some(post_ir);

    let mut config = RoomConfig::default();
    config.optimizer.early_late_correction = Some(roomeq_model::EarlyLateCorrectionConfig {
        enabled: true,
        ..Default::default()
    });

    refresh_direct_early_late_reports(&mut result, &config);

    assert!(result.channels["L"].direct_early_late_correction.is_some());
}

#[test]
fn direct_early_late_reports_absent_without_irs() {
    let mut result = single_channel_room_result("L");

    let mut config = RoomConfig::default();
    config.optimizer.early_late_correction = Some(roomeq_model::EarlyLateCorrectionConfig {
        enabled: true,
        ..Default::default()
    });

    refresh_direct_early_late_reports(&mut result, &config);

    assert!(result.channels["L"].direct_early_late_correction.is_none());
}

#[test]
fn direct_early_late_reports_untouched_when_disabled() {
    let impulse_ir = || roomeq_model::IrWaveform {
        time_ms: (0..16).map(|i| i as f64 * 0.1).collect(),
        amplitude: (0..16).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect(),
    };
    let mut result = single_channel_room_result("L");
    let chain = result.channels.get_mut("L").expect("chain");
    chain.pre_ir = Some(impulse_ir());
    chain.post_ir = Some(impulse_ir());

    refresh_direct_early_late_reports(&mut result, &RoomConfig::default());

    assert!(result.channels["L"].direct_early_late_correction.is_none());
}
