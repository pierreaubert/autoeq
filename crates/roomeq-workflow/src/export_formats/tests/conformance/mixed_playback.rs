//! Real-backend mixed-chain playback against a time-domain oracle.

use super::run_optional_pcm_backend_contract;
use super::{ExportFormat, PluginConfigWrapper, output_with_plugins, render_dsp_chain};
use serde_json::json;
use std::path::Path;

fn write_fir(path: &Path, sample_rate: u32, taps: [i32; 2]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for tap in taps {
        writer.write_sample(tap).unwrap();
    }
    writer.finalize().unwrap();
}

fn oracle(input: &[i32], sample_rate: f64) -> Vec<f64> {
    // RBJ peaking EQ coefficients, independently evaluated as a difference
    // equation. The input uses PCM integer units, so no format scaling enters.
    let omega = std::f64::consts::TAU * 1000.0 / sample_rate;
    let a = 10.0_f64.powf(6.0 / 40.0);
    let alpha = omega.sin() / 2.0;
    let a0 = 1.0 + alpha / a;
    let b0 = (1.0 + alpha * a) / a0;
    let b1 = -2.0 * omega.cos() / a0;
    let b2 = (1.0 - alpha * a) / a0;
    let a1 = b1;
    let a2 = (1.0 - alpha / a) / a0;
    let (mut previous_input, mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    input
        .iter()
        .map(|&sample| {
            let current = sample as f64 * 10.0_f64.powf(-6.0 / 20.0);
            let fir = 0.75 * current - 0.25 * previous_input;
            previous_input = current;
            let output = b0 * fir + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = fir;
            y2 = y1;
            y1 = output;
            output
        })
        .collect()
}

fn max_error(samples: &[i32], expected: &[f64]) -> f64 {
    assert!(
        samples.len() >= expected.len(),
        "backend truncated PCM output"
    );
    samples
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (*actual as f64 - expected).abs())
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_fixed_shelves_match_native_pcm() {
    let mut input = vec![0_i32; 8192];
    input[128] = 1 << 26;
    input[775] = -(1 << 24);
    let mut failures = Vec::new();
    for rate in [44_100, 48_000, 96_000] {
        for (kind, hz, db, q) in [
            ("lowshelf", 240.0, 8.0, 0.35),
            ("lowshelf", 240.0, -8.0, 1.7),
            ("highshelf", 4500.0, 9.0, 0.35),
            ("highshelf", 4500.0, -9.0, 1.7),
            ("lowshelf", 149.274912, -7.36714, 0.71),
            ("highshelf", 5104.52318, 7.1459, 0.71),
        ] {
            let graph = output_with_plugins(vec![PluginConfigWrapper {
                plugin_type: "eq".into(),
                parameters: json!({"filters":[{"filter_type":kind, "freq":hz, "db_gain":db, "q":q}]}),
            }]);
            let config =
                render_dsp_chain(&graph, ExportFormat::CamillaDsp, f64::from(rate)).unwrap();
            let samples = run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &config,
                &input,
                |_| {},
            )
            .expect("CamillaDSP is required");
            let mut reference: Vec<_> = input.iter().copied().map(f64::from).collect();
            math_audio_iir_fir::Biquad::new(
                crate::export_formats::parse_biquad_filter_type(kind).unwrap(),
                hz,
                f64::from(rate),
                q,
                db,
            )
            .process_block(&mut reference);
            let error = max_error(&samples, &reference);
            println!("CamillaDSP {rate} Hz {kind} {db:+} dB Q {q}: {error:.3} S32 units");
            if error > 2.0 {
                failures.push((rate, kind, db, q, error));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "CamillaDSP shelf PCM differs from native: {failures:?}"
    );
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_mixed_fir_iir_gain() {
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP backend is required");
    let output = output_with_plugins(vec![
        PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: json!({"gain_db": -6.0}),
        },
        PluginConfigWrapper {
            plugin_type: "convolution".into(),
            parameters: json!({"ir_file": "two-tap.wav"}),
        },
        PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: json!({"filters": [{"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": 6.0}]}),
        },
    ]);
    let mut input = vec![0_i32; 8192];
    input[128] = 1 << 27;
    input[250] = -(1 << 26);
    input[1000] = 1 << 25;
    let taps = [1_610_612_736, -536_870_912]; // 0.75 and -0.25 in signed Q31.
    for rate in [48_000_u32, 96_000] {
        let config = render_dsp_chain(&output, ExportFormat::CamillaDsp, f64::from(rate)).unwrap();
        let expected = oracle(&input, f64::from(rate));
        let render = |coefficients| {
            run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &config,
                &input,
                |dir| write_fir(&dir.join("two-tap.wav"), rate, coefficients),
            )
            .expect("CamillaDSP is required")
        };
        let tolerance = 64.0; // Includes S32 rounding and the backend's numerical error.
        let good_error = max_error(&render(taps), &expected);
        let swapped_error = max_error(&render([taps[1], taps[0]]), &expected);
        let bypass_error = max_error(&render([i32::MAX, 0]), &expected);
        println!(
            "{rate} Hz: max PCM error {good_error:.3}, swapped {swapped_error:.3}, bypass {bypass_error:.3}"
        );
        assert!(
            good_error <= tolerance,
            "{rate} Hz mixed chain error {good_error} PCM units"
        );
        assert!(
            swapped_error > tolerance,
            "{rate} Hz swapped taps escaped detection"
        );
        assert!(
            bypass_error > tolerance,
            "{rate} Hz FIR bypass escaped detection"
        );
    }
}

mod measured_subs {
    use super::{ExportFormat, render_dsp_chain, run_optional_pcm_backend_contract};
    use num_complex::Complex64;
    use roomeq_model::DspGraph;
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;

    // A 0.341 s segment lets the slowest test biquad decay into the S32 floor.
    const FRAMES: usize = 16_384;
    const IMPULSE: i32 = 1 << 29;
    const BINS: usize = 25;
    type Cartesian = [[f64; 2]; BINS];
    type Response = [Complex64; BINS];

    #[derive(Deserialize)]
    struct Fixture {
        sample_rate_hz: f64,
        frequencies_hz: [f64; BINS],
        rooms: [Room; 2],
    }

    #[derive(Deserialize)]
    struct Room {
        name: String,
        target_db: f64,
        microphones: [Microphone; 2],
        layouts: [Layout; 2],
    }

    #[derive(Deserialize)]
    struct Microphone {
        location: String,
        transfers: BTreeMap<String, Cartesian>,
    }

    #[derive(Deserialize)]
    struct Layout {
        partner: String,
        graph: DspGraph,
        expected_electrical: [Cartesian; 2],
        expected_rms_db: [f64; 2],
    }

    fn complex([real, imag]: [f64; 2]) -> Complex64 {
        Complex64::new(real, imag)
    }

    fn record_ports(layout: &Layout, fixture: &Fixture, probes: &[i32]) -> [Response; 2] {
        let yaml = render_dsp_chain(
            &layout.graph,
            ExportFormat::CamillaDsp,
            fixture.sample_rate_hz,
        )
        .expect("render frozen two-sub fixture");
        let pcm = run_optional_pcm_backend_contract(
            "ROOMEQ_CAMILLADSP_BIN",
            "yaml",
            &yaml,
            probes,
            |_| {},
        )
        .expect("CamillaDSP is required");
        assert_eq!(pcm.len(), probes.len(), "stereo CamillaDSP frame count");
        std::array::from_fn(|channel| {
            let (frames, tail) =
                pcm[channel * 2 * FRAMES..(channel + 1) * 2 * FRAMES].as_chunks::<2>();
            assert!(tail.is_empty());
            assert!(
                frames
                    .iter()
                    .all(|frame| frame[1 - channel].unsigned_abs() <= 2),
                "input {channel} leaked onto the other output"
            );
            std::array::from_fn(|bin| {
                let z = Complex64::from_polar(
                    1.0,
                    -TAU * fixture.frequencies_hz[bin] / fixture.sample_rate_hz,
                );
                frames
                    .iter()
                    .rev()
                    .fold(Complex64::default(), |sum, frame| {
                        sum * z + f64::from(frame[channel]) / f64::from(IMPULSE)
                    })
            })
        })
    }

    fn microphone_rms(
        mic: &Microphone,
        layout: &Layout,
        weights: [&Response; 2],
        target_db: f64,
    ) -> f64 {
        let first = &mic.transfers["1"];
        let second = &mic.transfers[&layout.partner];
        let mut squares = 0.0;
        for bin in 0..BINS {
            let response =
                complex(first[bin]) * weights[0][bin] + complex(second[bin]) * weights[1][bin];
            squares += (20.0 * response.norm().log10() - target_db).powi(2);
        }
        (squares / BINS as f64).sqrt()
    }

    #[test]
    #[ignore = "requires ROOMEQ_CAMILLADSP_BIN"]
    fn tool_contract_camilladsp_measured_sub_placement() {
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/export_harness_fixtures/sub_placement_48k.json"
        ))
        .unwrap();
        let mut probes = vec![0_i32; 4 * FRAMES];
        // Excite each output path separately. Both subsequently carry the same mono programme.
        probes[0] = IMPULSE;
        probes[2 * FRAMES + 1] = IMPULSE;

        for room in &fixture.rooms {
            let mut largest_swap_error = 0.0_f64;
            let mut max_pcm_error = 0.0_f64;
            let mut max_seat_error = 0.0_f64;
            for layout in &room.layouts {
                let weights = record_ports(layout, &fixture, &probes);
                for (actual, expected) in weights.iter().zip(&layout.expected_electrical) {
                    for (v, reference) in actual.iter().zip(expected) {
                        let error = (v - complex(*reference)).norm();
                        max_pcm_error = max_pcm_error.max(error);
                        // Worst coherent sum of two integer PCM units of error per captured frame.
                        assert!(
                            error <= 2.0 * FRAMES as f64 / f64::from(IMPULSE),
                            "{} sub {} electrical error {error}",
                            room.name,
                            layout.partner
                        );
                    }
                }
                for (mic, expected) in room.microphones.iter().zip(&layout.expected_rms_db) {
                    let actual =
                        microphone_rms(mic, layout, [&weights[0], &weights[1]], room.target_db);
                    let swapped =
                        microphone_rms(mic, layout, [&weights[1], &weights[0]], room.target_db);
                    largest_swap_error = largest_swap_error.max((swapped - expected).abs());
                    max_seat_error = max_seat_error.max((actual - expected).abs());
                    assert!(
                        (actual - expected).abs() < 0.01,
                        "{} sub {} at {}: expected {expected:.4} dB, got {actual:.4}",
                        room.name,
                        layout.partner,
                        mic.location
                    );
                }
            }
            assert!(
                largest_swap_error > 1.0,
                "{} did not discriminate reversed sub outputs",
                room.name
            );
            println!(
                "{}: largest PCM transfer error {max_pcm_error:.9}, seat RMS error {max_seat_error:.7} dB, reversed-port error {largest_swap_error:.3} dB",
                room.name
            );
        }
    }
}
