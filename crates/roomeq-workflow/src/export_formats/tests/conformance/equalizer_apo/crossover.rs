//! Verify the gain and signed response of routed Linkwitz–Riley branches.

// Rust guideline compliant 2026-10-09
use super::{
    DspGraph, ExportFormat, FRAMES, PCM16_TOLERANCE, benchmark, case_directory, render_dsp_chain,
    save_and_render, worst_error,
};
use crate::export_formats::tests::make::make_routed_bass_output;
use math_audio_iir_fir::{peq_linkwitzriley_highpass, peq_linkwitzriley_lowpass};
use serde_json::json;
use std::path::Path;

const RATE: u32 = 48_000;
const CROSSOVER_HZ: f64 = 93.75; // 512 samples per cycle at 48 kHz.

fn routed_stereo(family: &str) -> DspGraph {
    let mut graph = make_routed_bass_output();
    graph.channels.remove("LFE");
    for chain in graph.channels.values_mut() {
        chain.plugins.clear();
    }
    let report = graph
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap();
    let routing = report.routing_graph.as_mut().unwrap();
    routing.input_channels = vec!["L".into(), "R".into()];
    routing.output_channels = routing.input_channels.clone();
    routing.physical_sub_output = "L".into();
    routing.physical_sub_outputs = vec!["L".into()];
    report.physical_sub_outputs = routing.physical_sub_outputs.clone();
    routing.matrix = None;
    routing
        .routes
        .retain(|route| route.source_channel == route.destination && route.destination != "LFE");
    for route in &mut routing.routes {
        route.delay_ms = 0.0;
        route.crossover_type = family.into();
        if route.destination == "L" {
            route.route_kind = "redirected_bass_lowpass_to_sub".into();
            route.high_pass_hz = None;
            route.low_pass_hz = Some(CROSSOVER_HZ);
        } else {
            route.high_pass_hz = Some(CROSSOVER_HZ);
        }
    }
    graph
}

#[test]
fn apo_routed_crossovers_have_half_gain_at_the_requested_frequency() {
    for (family, section_count) in [("LR48", 4), ("LR24", 2)] {
        let preset = render_dsp_chain(
            &routed_stereo(family),
            ExportFormat::EqualizerApo,
            f64::from(RATE),
        )
        .unwrap();
        for branch in ["LPQ", "HPQ"] {
            let prefix = format!(" ON {branch} Fc ");
            let settings: Vec<(f64, f64)> = preset
                .lines()
                .filter_map(|line| {
                    let (_, section) = line.split_once(&prefix)?;
                    let (hz, q) = section.split_once(" Hz Q ").unwrap();
                    Some((hz.parse().unwrap(), q.parse().unwrap()))
                })
                .collect();
            assert_eq!(settings.len(), section_count, "{family} {branch} sections");
            // At its corner, a second-order low- or high-pass section has magnitude Q.
            let gain: f64 = settings.iter().map(|(_, q)| *q).product();
            assert!(
                (gain - 0.5).abs() < 1e-8,
                "APO {family} {branch} crossover gain {gain}"
            );
            assert!(
                settings.iter().all(|(hz, _)| *hz == CROSSOVER_HZ),
                "APO {family} {branch} changed the crossover frequency"
            );
        }
    }
}

/// Play both crossover families and retain each branch's measured gain.
pub(super) fn check_benchmark(command: &str, root: &Path) {
    let mut input = vec![[0.0_f32; 2]; FRAMES];
    input[128][0] = 0.25;
    input[256][1] = -0.5;
    for (i, frame) in input[2048..].iter_mut().enumerate() {
        let sine = (std::f64::consts::TAU * (i % 512) as f64 / 512.0).sin() as f32;
        *frame = [0.4 * sine, -0.2 * sine];
    }
    for (family, order) in [("LR48", 8), ("LR24", 4)] {
        let dir = case_directory(root, &format!("{RATE}-routed-{family}"));
        let preset = save_and_render(&dir, &routed_stereo(family), RATE);
        let frames = benchmark(command, &dir, &preset, &input, RATE);
        let native = [
            peq_linkwitzriley_lowpass(order, CROSSOVER_HZ, f64::from(RATE)),
            peq_linkwitzriley_highpass(order, CROSSOVER_HZ, f64::from(RATE)),
        ];
        let errors = native
            .into_iter()
            .enumerate()
            .map(|(ch, sections)| {
                let mut reference: Vec<_> =
                    input.iter().map(|frame| f64::from(frame[ch])).collect();
                for (_, mut section) in sections {
                    section.process_block(&mut reference);
                }
                worst_error(&frames, ch, &reference, 1.0)
            })
            .collect::<Vec<_>>();
        let start = FRAMES - 16 * 512;
        let gains = [0, 1].map(|ch| {
            let emitted: f64 = frames[start..]
                .iter()
                .map(|frame| (f64::from(frame[ch]) / 32768.0).powi(2))
                .sum();
            let original: f64 = input[start..]
                .iter()
                .map(|frame| f64::from(frame[ch]).powi(2))
                .sum();
            10.0 * (emitted / original).log10()
        });
        let expected_db = 20.0 * 0.5_f64.log10();
        let receipt = json!({
            "case": family, "rate_hz": RATE, "stereo_frames": frames.len(), "crossover_hz": CROSSOVER_HZ,
            "branches": ["lowpass", "highpass"], "gain_at_crossover_db": gains,
            "expected_gain_db": expected_db, "gain_tolerance_db": 0.005,
            "expected_to_match_native": true,
            "samples_match_native": errors.iter().all(|error| error.absolute_error <= PCM16_TOLERANCE),
            "signed_pcm16_tolerance": PCM16_TOLERANCE, "worst_errors_against_native": errors,
        });
        std::fs::write(
            dir.join("result.json"),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();
        for ch in 0..2 {
            assert!(
                (gains[ch] - expected_db).abs() < 0.005,
                "APO {family} branch {ch} at {CROSSOVER_HZ} Hz: measured {} dB, expected {expected_db} dB",
                gains[ch]
            );
            assert!(
                errors[ch].absolute_error <= PCM16_TOLERANCE,
                "APO {family} branch {ch}: {:?}",
                errors[ch]
            );
        }
    }
}

fn subwoofer_mix(silent_outputs: bool, invert_right: bool) -> DspGraph {
    let mut graph = make_routed_bass_output();
    for chain in graph.channels.values_mut() {
        chain.plugins.clear();
    }
    let routing = graph
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    routing
        .routes
        .retain(|r| r.destination == "LFE" && matches!(r.source_channel.as_str(), "L" | "R"));
    routing.input_channels = vec!["L".into(), "R".into()];
    routing.output_channels = if silent_outputs {
        vec!["L".into(), "R".into(), "LFE".into()]
    } else {
        vec!["LFE".into()]
    };
    routing.matrix = None;
    for route in &mut routing.routes {
        route.destination_index = routing.output_channels.len() - 1;
        route.pre_chain_channel = Some(route.source_channel.clone());
        route.low_pass_hz = Some(CROSSOVER_HZ);
        route.gain_linear = if route.source_channel == "L" {
            0.5
        } else {
            0.25
        };
        route.gain_db = 20.0 * route.gain_linear.log10();
        route.matrix_gain = route.gain_linear;
        route.delay_ms = 0.0;
        route.polarity_inverted = invert_right && route.source_channel == "R";
    }
    graph
}

#[test]
fn apo_copy_mixes_both_inputs_and_silences_their_consumed_outputs() {
    for (silent_outputs, invert_right) in [(false, true), (true, false)] {
        let graph = subwoofer_mix(silent_outputs, invert_right);
        let preset = render_dsp_chain(&graph, ExportFormat::EqualizerApo, f64::from(RATE)).unwrap();
        let copies: Vec<_> = preset
            .lines()
            .filter_map(|line| line.strip_prefix("Copy: "))
            .collect();
        let [matrix] = copies.as_slice() else {
            panic!("expected a simultaneous APO Copy: {copies:?}")
        };
        // The receiver treats whitespace as the start of a new channel assignment.
        let mut outputs = std::collections::BTreeMap::new();
        for assignment in matrix.split_ascii_whitespace() {
            let (destination, expression) = assignment
                .split_once('=')
                .expect("APO mix split a channel assignment at whitespace");
            let sum: f64 = expression
                .split('+')
                .map(|term| {
                    if let Some((factor, source)) = term.split_once('*') {
                        let input = match source {
                            "L" => 0.5,
                            "R" => -0.25,
                            _ => panic!("unknown source {source}"),
                        };
                        factor.parse::<f64>().unwrap() * input
                    } else {
                        assert!(
                            term.contains('.'),
                            "APO numeric constants require a decimal point"
                        );
                        term.parse::<f64>().unwrap()
                    }
                })
                .sum();
            assert!(outputs.insert(destination, sum).is_none());
        }
        let sub = if invert_right { 0.3125 } else { 0.1875 };
        assert_eq!(
            outputs,
            std::collections::BTreeMap::from([("L", 0.0), ("R", 0.0), ("LFE", sub)])
        );
    }
}

#[test]
#[ignore = "requires Benchmark.exe; run just qa-export-equalizer-apo-wine or just qa-export-equalizer-apo"]
fn equalizer_apo_benchmark_processes_real_pcm_subwoofer_mix() {
    let command =
        std::env::var("ROOMEQ_EQUALIZER_APO_PCM_CMD").expect("configure a Benchmark.exe runner");
    let scratch = tempfile::tempdir().unwrap();
    let root = std::env::var_os("ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| scratch.path().to_owned());
    let mut input = vec![[0.0_f32; 6]; FRAMES];
    input[128][0] = 0.5;
    input[1024][1] = -0.5;
    for (i, frame) in input[2048..].iter_mut().enumerate() {
        let sine = (std::f64::consts::TAU * (i % 512) as f64 / 512.0).sin() as f32;
        *frame = [0.4 * sine, -0.2 * sine, 0.125, 0.25, -0.125, 0.0625];
    }
    for (name, silent_outputs, invert_right) in [
        ("sub-only", false, true),
        ("explicitly-silent-mains", true, false),
    ] {
        let dir = case_directory(&root, name);
        let preset = save_and_render(&dir, &subwoofer_mix(silent_outputs, invert_right), RATE);
        let frames = benchmark(&command, &dir, &preset, &input, RATE);
        let right_gain = if invert_right { -0.25 } else { 0.25 };
        let mut expected_sub: Vec<_> = input
            .iter()
            .map(|v| 0.5 * f64::from(v[0]) + right_gain * f64::from(v[1]))
            .collect();
        for (_, mut section) in peq_linkwitzriley_lowpass(4, CROSSOVER_HZ, f64::from(RATE)) {
            section.process_block(&mut expected_sub);
        }
        let mut worst = [0.0_f64; 6];
        for ((actual, source), sub) in frames.iter().zip(&input).zip(&expected_sub) {
            let expected = [
                0.0,
                0.0,
                f64::from(source[2]),
                *sub,
                f64::from(source[4]),
                f64::from(source[5]),
            ];
            for (ch, v) in expected.into_iter().enumerate() {
                worst[ch] = worst[ch].max((f64::from(actual[ch]) - 32768.0 * v).abs());
            }
        }
        let matched = worst.iter().all(|error| *error <= PCM16_TOLERANCE);
        std::fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&json!({
            "case": name, "rate_hz": RATE, "frames": frames.len(), "channels": 6, "right_send": right_gain,
            "expected_to_match_native": true, "samples_match_native": matched, "worst_pcm16_by_channel": worst,
            "signed_pcm16_tolerance": PCM16_TOLERANCE
        })).unwrap()).unwrap();
        assert!(
            matched,
            "{name} physical output errors {worst:?}; evidence {}",
            dir.display()
        );
    }
}
