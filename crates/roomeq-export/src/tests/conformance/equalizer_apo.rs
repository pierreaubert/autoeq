//! Compare exported presets with signed PCM from Equalizer APO's stock benchmark.

// Rust guideline compliant 2026-10-09
use super::{
    DspGraph, ExportFormat, PluginConfigWrapper, channel, output_with_plugins, render_dsp_chain,
};
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use serde::Serialize;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

mod crossover;
mod timing;

const FRAMES: usize = 18_432;
const RIGHT_TRIM_DB: f64 = 0.01;
const PCM16_TOLERANCE: f64 = 2.0;

fn gain(db: f64) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "gain".into(),
        parameters: json!({"gain_db": db}),
    }
}

#[test]
fn equalizer_apo_preserves_small_channel_trims() {
    for db in [0.01, -0.01, 0.004_321, -0.004_321, 1.25e-10, 0.0] {
        let graph = output_with_plugins(vec![gain(db / 2.0), gain(db / 2.0)]);
        let preset = render_dsp_chain(&graph, ExportFormat::EqualizerApo, 48_000.0).unwrap();
        let preamps: Vec<f64> = preset
            .lines()
            .filter_map(|line| {
                line.strip_prefix("Preamp: ")
                    .map(|setting| setting.strip_suffix(" dB").unwrap().parse().unwrap())
            })
            .collect();
        let expected: Vec<_> = (db != 0.0).then_some(db).into_iter().collect();
        assert_eq!(preamps, expected, "APO channel trim {db} dB");
    }
}

fn stereo_graph() -> DspGraph {
    let mut graph = output_with_plugins(vec![
        PluginConfigWrapper {
            plugin_type: "delay".into(),
            parameters: json!({"delay_ms": 10.0}),
        },
        gain(-3.0),
        PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: json!({"filters": [
                {"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": 6.0}
            ]}),
        },
    ]);
    graph.channels.insert(
        "right".into(),
        channel(
            "right",
            vec![
                PluginConfigWrapper {
                    plugin_type: "delay".into(),
                    parameters: json!({"delay_ms": 20.0}),
                },
                gain(RIGHT_TRIM_DB),
                PluginConfigWrapper {
                    plugin_type: "eq".into(),
                    parameters: json!({"filters": [
                        {"filter_type": "lowshelf", "freq": 240.0, "db_gain": 8.0, "q": 0.35},
                        {"filter_type": "highshelf", "freq": 4500.0, "db_gain": -9.0, "q": 1.7}
                    ]}),
                },
            ],
        ),
    );
    graph
}

fn stimulus(rate: u32) -> Vec<[f32; 2]> {
    let mut input = vec![[0.0; 2]; FRAMES];
    input[128][0] = 0.25;
    input[256][1] = -0.5;
    for (index, frame) in input[2048..].iter_mut().enumerate() {
        let phase = std::f32::consts::TAU * 1000.0 * index as f32 / rate as f32;
        frame[0] = 0.05 * phase.sin();
    }
    input
}

fn native_reference(input: &[[f32; 2]], rate: u32) -> [Vec<f64>; 2] {
    let delayed = |channel: usize, delay: usize, gain_db: f64| {
        let mut samples = vec![0.0; input.len()];
        let scale = 10.0_f64.powf(gain_db / 20.0);
        for (sample, frame) in samples[delay..].iter_mut().zip(input) {
            *sample = f64::from(frame[channel]) * scale;
        }
        samples
    };
    let mut left = delayed(0, (rate / 100) as usize, -3.0);
    let mut right = delayed(1, (rate / 50) as usize, RIGHT_TRIM_DB);
    let hz = f64::from(rate);
    Biquad::new(BiquadFilterType::Peak, 1000.0, hz, 1.0, 6.0).process_block(&mut left);
    Biquad::new(BiquadFilterType::Lowshelf, 240.0, hz, 0.35, 8.0).process_block(&mut right);
    Biquad::new(BiquadFilterType::Highshelf, 4500.0, hz, 1.7, -9.0).process_block(&mut right);
    [left, right]
}

fn benchmark<const CHANNELS: usize>(
    command: &str,
    dir: &Path,
    preset: &str,
    input: &[[f32; CHANNELS]],
    rate: u32,
) -> Vec<[i16; CHANNELS]> {
    let config_path = dir.join("config.txt");
    let input_path = dir.join("input.wav");
    let output_path = dir.join("output.wav");
    std::fs::write(&config_path, preset).unwrap();
    let spec = hound::WavSpec {
        channels: u16::try_from(CHANNELS).unwrap(),
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&input_path, spec).unwrap();
    for frame in input {
        for sample in frame {
            writer.write_sample(*sample).unwrap();
        }
    }
    writer.finalize().unwrap();

    let expanded = command
        .replace("{config}", &config_path.to_string_lossy())
        .replace("{input}", &input_path.to_string_lossy())
        .replace("{output}", &output_path.to_string_lossy());
    #[cfg(windows)]
    let result = Command::new("cmd")
        .args(["/C", &expanded])
        .output()
        .unwrap();
    #[cfg(not(windows))]
    let result = Command::new("sh").args(["-c", &expanded]).output().unwrap();
    std::fs::write(dir.join("benchmark.stdout"), &result.stdout).unwrap();
    std::fs::write(dir.join("benchmark.stderr"), &result.stderr).unwrap();
    assert!(
        result.status.success(),
        "APO benchmark failed in {}\n{}\n{}",
        dir.display(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    let mut reader = hound::WavReader::open(&output_path).expect("APO must return a WAV");
    let expected = hound::WavSpec {
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
        ..spec
    };
    assert_eq!(reader.spec(), expected, "APO output format");
    let samples: Vec<i16> = reader.samples::<i16>().map(Result::unwrap).collect();
    assert_eq!(samples.len(), input.len() * CHANNELS, "APO frame count");
    samples.as_chunks::<CHANNELS>().0.to_vec()
}

#[derive(Debug, Serialize)]
struct SampleError {
    frame: usize,
    actual: i16,
    expected: f64,
    absolute_error: f64,
}

fn worst_error(
    frames: &[[i16; 2]],
    channel: usize,
    reference: &[f64],
    polarity: f64,
) -> SampleError {
    frames
        .iter()
        .zip(reference)
        .enumerate()
        .map(|(frame, (output, sample))| {
            let actual = output[channel];
            let expected = sample * 32768.0 * polarity;
            SampleError {
                frame,
                actual,
                expected,
                absolute_error: (f64::from(actual) - expected).abs(),
            }
        })
        .max_by(|a, b| a.absolute_error.total_cmp(&b.absolute_error))
        .unwrap()
}

fn case_directory(root: &Path, name: &str) -> PathBuf {
    tempfile::Builder::new()
        .prefix(&format!("{name}-"))
        .tempdir_in(root)
        .unwrap()
        .keep()
}

fn save_and_render(dir: &Path, graph: &DspGraph, rate: u32) -> String {
    std::fs::write(
        dir.join("source-graph.json"),
        serde_json::to_vec_pretty(graph).unwrap(),
    )
    .unwrap();
    render_dsp_chain(graph, ExportFormat::EqualizerApo, f64::from(rate)).unwrap()
}

#[test]
#[ignore = "requires Benchmark.exe; run just qa-export-equalizer-apo-wine or just qa-export-equalizer-apo"]
fn tool_contract_equalizer_apo_benchmark_processes_real_pcm() {
    let command =
        std::env::var("ROOMEQ_EQUALIZER_APO_PCM_CMD").expect("configure a Benchmark.exe runner");
    assert!(!command.trim().is_empty(), "empty APO benchmark command");
    let scratch = tempfile::tempdir().unwrap();
    let root = std::env::var_os("ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| scratch.path().to_owned());
    for (rate, invert_left) in [
        (48_000, false),
        (44_100, false),
        (96_000, false),
        (48_000, true),
    ] {
        let case = if invert_left {
            "left-inverted"
        } else {
            "serial"
        };
        let dir = case_directory(&root, &format!("{rate}-{case}"));
        let mut preset = save_and_render(&dir, &stereo_graph(), rate);
        if invert_left {
            preset.push_str("\nChannel: ALL\nCopy: L=-1*L\n");
        }
        let input = stimulus(rate);
        let reference = native_reference(&input, rate);
        let frames = benchmark(&command, &dir, &preset, &input, rate);
        let errors = [0, 1].map(|ch| worst_error(&frames, ch, &reference[ch], 1.0));
        let arrivals = [0, 1].map(|ch| frames.iter().position(|f| f[ch].unsigned_abs() > 2));
        let expected_arrivals = [128 + (rate / 100) as usize, 256 + (rate / 50) as usize];
        let impulses = [0, 1].map(|ch| frames[expected_arrivals[ch]][ch]);
        // Exactly 100 cycles of the settled 1 kHz tone at each operating rate.
        let tone = &frames[frames.len() - (rate / 10) as usize..];
        let mean_square = tone
            .iter()
            .map(|f| (f64::from(f[0]) / 32768.0).powi(2))
            .sum::<f64>()
            / tone.len() as f64;
        let gain_db = 10.0 * (mean_square / (0.05_f64.powi(2) / 2.0)).log10();
        let receipt = json!({
            "case": case, "rate_hz": rate, "stereo_frames": frames.len(),
            "arrival_frames": arrivals, "impulses_pcm16": impulses, "left_tone_gain_db": gain_db,
            "expected_to_match_native": !invert_left,
            "samples_match_native": errors.iter().all(|error| error.absolute_error <= PCM16_TOLERANCE),
            "signed_pcm16_tolerance": PCM16_TOLERANCE, "worst_errors_against_native": errors,
        });
        std::fs::write(
            dir.join("result.json"),
            serde_json::to_vec_pretty(&receipt).unwrap(),
        )
        .unwrap();
        assert_eq!(
            arrivals,
            expected_arrivals.map(Some),
            "APO stereo arrivals at {rate} Hz"
        );
        assert!(
            (gain_db - 3.0).abs() < 0.02,
            "APO left tone at {rate} Hz: {gain_db} dB"
        );
        assert!(
            errors[1].absolute_error <= PCM16_TOLERANCE,
            "APO right at {rate} Hz: {:?}",
            errors[1]
        );
        if invert_left {
            assert!(
                errors[0].absolute_error > PCM16_TOLERANCE,
                "missed the planted left polarity reversal"
            );
            let reversed = worst_error(&frames, 0, &reference[0], -1.0);
            assert!(
                reversed.absolute_error <= PCM16_TOLERANCE,
                "APO left inversion control: {reversed:?}"
            );
        } else {
            assert!(
                errors[0].absolute_error <= PCM16_TOLERANCE,
                "APO left at {rate} Hz: {:?}",
                errors[0]
            );
        }
    }
    crossover::check_benchmark(&command, &root);
}
