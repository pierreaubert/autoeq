//! Fixed-seed routed playback variations with a direct impulse oracle.

use super::{
    ExportFormat, channel, make_routed_bass_output, render_dsp_chain,
    run_optional_pcm_backend_contract,
};
use roomeq_model::{DspGraph, PluginConfigWrapper};
use serde_json::json;
use std::path::Path;

mod protected_sub;

const SEED: u64 = 0x2026_1122;
const FRAMES: usize = 4096;
const AMPLITUDE: i32 = 1 << 25;

#[test]
fn routed_export_identifies_each_input_missing_one_sample_of_shared_sub_delay() {
    let rate = 48_000.0;
    let mut healthy = make_routed_bass_output();
    let report = healthy
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap();
    // Both main sends have 2.5 ms and the discrete LFE send has exactly 2 ms.
    report.sub_outputs = vec![roomeq_model::BassManagementSubOutputReport {
        output_role: "LFE".into(),
        gain_db: 0.0,
        delay_ms: 2.0,
        polarity_inverted: false,
        strategy_source: "single".into(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    for format in [ExportFormat::CamillaDsp, ExportFormat::PipeWire] {
        let valid =
            crate::export_formats::query_export_capability_at_sample_rate(&healthy, format, rate);
        assert!(
            valid.ready_to_export,
            "{format:?} control: {:?}",
            valid.reasons
        );
        for source in ["L", "R", "LFE"] {
            let mut graph = healthy.clone();
            let routes = &mut graph
                .metadata
                .as_mut()
                .unwrap()
                .bass_management
                .as_mut()
                .unwrap()
                .routing_graph
                .as_mut()
                .unwrap()
                .routes;
            let route = routes
                .iter_mut()
                .find(|r| r.source_channel == source && r.destination == "LFE")
                .unwrap();
            route.delay_ms = 2.0 - 1000.0 / rate;

            let message = render_dsp_chain(&graph, format, rate)
                .unwrap_err()
                .to_string();
            assert!(
                message.contains(&format!("'{source}' to 'LFE'")),
                "{format:?}: {message}"
            );
            assert!(
                message.contains("1.979167 ms") && message.contains("2.000000 ms"),
                "{message}"
            );
            let capability =
                crate::export_formats::query_export_capability_at_sample_rate(&graph, format, rate);
            assert!(!capability.supported && !capability.ready_to_export);
            assert!(capability.reasons.iter().any(|reason| reason.code
                == crate::export_formats::ExportCapabilityCode::BackendValidation
                && reason.message == message));
        }
    }
}

fn graph(subs: usize, inverted: bool, branch: bool, shared: bool, neutral: bool) -> DspGraph {
    let mut graph = make_routed_bass_output();
    let report = graph
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap();
    let routing = report.routing_graph.as_mut().unwrap();
    let templates = routing.routes.clone();
    routing.input_channels = vec!["L".into(), "R".into()];
    routing.output_channels = ["L", "R", "LFE", "SUB2"][..2 + subs]
        .iter()
        .map(|s| (*s).into())
        .collect();
    routing.physical_sub_outputs = routing.output_channels[2..].to_vec();
    report.physical_sub_outputs = routing.physical_sub_outputs.clone();
    routing.matrix = None;
    routing.routes.clear();
    graph.channels.clear();
    for name in &routing.output_channels {
        let mut plugins = Vec::new();
        if shared && name == "LFE" {
            plugins.push(PluginConfigWrapper {
                plugin_type: "gain".into(),
                parameters: json!({"gain_db": -6.0, "room_eq_stage": "post_route"}),
            });
        }
        if neutral {
            plugins.push(PluginConfigWrapper {
                plugin_type: "gain".into(),
                parameters: json!({"gain_db": 0.0, "room_eq_stage": "pre_route"}),
            });
            plugins.push(PluginConfigWrapper {
                plugin_type: "delay".into(),
                parameters: json!({"delay_ms": 0.0, "room_eq_stage": "post_route"}),
            });
        }
        graph.channels.insert(name.clone(), channel(name, plugins));
    }
    for input in 0..2 {
        for output in 0..2 + subs {
            if output < 2 && input != output {
                continue;
            }
            let mut route = templates[if output < 2 { 0 } else { 1 }].clone();
            route.source_index = input;
            route.destination_index = output;
            route.source_channel = routing.input_channels[input].clone();
            route.destination = routing.output_channels[output].clone();
            route.pre_chain_channel = Some(route.source_channel.clone());
            route.post_chain_channel = Some(route.destination.clone());
            route.high_pass_hz = None;
            route.low_pass_hz = None;
            route.delay_ms = 0.0;
            route.gain_linear = if output < 2 {
                1.0
            } else if output == 2 {
                0.5
            } else {
                0.25
            };
            if branch && input == 0 && output == 2 {
                route.gain_linear *= 10.0_f64.powf(-6.0 / 20.0);
            }
            route.matrix_gain = route.gain_linear;
            route.gain_db = 20.0 * route.gain_linear.log10();
            route.polarity_inverted = inverted && input == 1 && output >= 2;
            routing.routes.push(route);
        }
    }
    graph
}

fn impulses() -> Vec<i32> {
    let mut data = vec![0; FRAMES * 2];
    data[128 * 2] = AMPLITUDE;
    data[512 * 2 + 1] = AMPLITUDE;
    data
}

fn shared_sub_graph(move_delay_to_bus: bool) -> DspGraph {
    let mut fixture = graph(1, false, false, false, false);
    let routing = fixture
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    routing.input_channels.push("C".into());
    routing.output_channels.push("C".into());
    let mut silent_route = routing
        .routes
        .iter()
        .find(|route| route.source_channel == "L" && route.destination == "L")
        .unwrap()
        .clone();
    silent_route.source_channel = "C".into();
    silent_route.destination = "C".into();
    silent_route.source_index = 2;
    silent_route.destination_index = 3;
    silent_route.pre_chain_channel = Some("C".into());
    silent_route.post_chain_channel = Some("C".into());
    routing.routes.push(silent_route);
    for route in &mut routing.routes {
        if route.destination == "LFE" {
            route.low_pass_hz = Some(if route.source_channel == "L" {
                1000.0
            } else {
                1800.0
            });
            route.delay_ms = if route.source_channel == "L" {
                if move_delay_to_bus { 0.0 } else { 1.0 }
            } else {
                2.0
            };
        }
    }
    fixture.channels.insert("C".into(), channel("C", vec![]));
    if move_delay_to_bus {
        fixture
            .channels
            .get_mut("LFE")
            .unwrap()
            .plugins
            .push(PluginConfigWrapper {
                plugin_type: "delay".into(),
                parameters: json!({"delay_ms": 1.0, "room_eq_stage": "post_route"}),
            });
    }
    fixture
}

fn lr24_impulse(rate: f64, frequency: f64, length: usize) -> Vec<f64> {
    // Two cascaded second-order Butterworth sections evaluated in time domain.
    let omega = std::f64::consts::TAU * frequency / rate;
    let alpha = omega.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = (1.0 - omega.cos()) / (2.0 * a0);
    let b1 = 2.0 * b0;
    let a1 = -2.0 * omega.cos() / a0;
    let a2 = (1.0 - alpha) / a0;
    let mut stages = [[0.0_f64; 4]; 2];
    (0..length)
        .map(|frame| {
            let mut value = if frame == 0 { 1.0 } else { 0.0 };
            for stage in &mut stages {
                let output =
                    b0 * value + b1 * stage[0] + b0 * stage[1] - a1 * stage[2] - a2 * stage[3];
                *stage = [value, stage[0], output, stage[2]];
                value = output;
            }
            value
        })
        .collect()
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_filtered_delayed_shared_sub_branches() {
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP is required");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/qa/shared-sub-branches");
    std::fs::create_dir_all(&root).unwrap();
    let run_dir = tempfile::Builder::new()
        .prefix(&format!("seed-{SEED:x}-"))
        .tempdir_in(root)
        .unwrap()
        .keep();
    let mut input = vec![0_i32; FRAMES * 3];
    input[128 * 3] = 1 << 26;
    input[1024 * 3 + 1] = -(1 << 25);
    for rate in [48_000_u32, 96_000] {
        let left = lr24_impulse(rate as f64, 1000.0, FRAMES);
        let right = lr24_impulse(rate as f64, 1800.0, FRAMES);
        let expected: Vec<f64> = (0..FRAMES)
            .flat_map(|frame| {
                let left_index = frame.checked_sub(128 + rate as usize / 1000);
                let right_index = frame.checked_sub(1024 + 2 * rate as usize / 1000);
                let sub = left_index.map_or(0.0, |index| left[index] * (1 << 25) as f64)
                    - right_index.map_or(0.0, |index| right[index] * (1 << 24) as f64);
                [
                    if frame == 128 { (1 << 26) as f64 } else { 0.0 },
                    if frame == 1024 {
                        -((1 << 25) as f64)
                    } else {
                        0.0
                    },
                    sub,
                    0.0,
                ]
            })
            .collect();
        for (name, fault) in [("branch-delay", false), ("shared-delay-fault", true)] {
            let fixture = shared_sub_graph(fault);
            let config = render_dsp_chain(&fixture, ExportFormat::CamillaDsp, rate as f64).unwrap();
            std::fs::write(
                run_dir.join(format!("{rate}-{name}.json")),
                serde_json::to_vec_pretty(&fixture).unwrap(),
            )
            .unwrap();
            std::fs::write(run_dir.join(format!("{rate}-{name}.yaml")), &config).unwrap();
            let pcm = run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &config,
                &input,
                |_| {},
            )
            .unwrap();
            assert!(pcm.len() >= expected.len(), "truncated backend output");
            let errors: Vec<_> = pcm
                .iter()
                .zip(&expected)
                .map(|(actual, expected)| (*actual as f64 - expected).abs())
                .collect();
            let max_error = errors.iter().copied().fold(0.0, f64::max);
            let first = errors.iter().position(|error| *error > 8.0);
            if !fault {
                if let Some(index) = first {
                    let diagnostic = format!(
                        "seed={SEED:x} rate={rate} frame={} output={} expected={} actual={}",
                        index / 4,
                        ["L", "R", "LFE", "C"][index % 4],
                        expected[index],
                        pcm[index]
                    );
                    std::fs::write(run_dir.join(format!("{rate}-failure.txt")), &diagnostic)
                        .unwrap();
                    panic!("{diagnostic}; artifacts={}", run_dir.display());
                }
                println!(
                    "seed={SEED:x} rate={rate} correct max_error={max_error:.3} PCM units; artifacts={}",
                    run_dir.display()
                );
            } else {
                let index = first.expect("moving delay to shared bus must fail the oracle");
                assert_eq!(index % 4, 2, "fault affected unexpected output");
                assert!(
                    index / 4 >= 1024,
                    "fault affected the delayed L branch first"
                );
                let diagnostic = format!(
                    "seed={SEED:x} rate={rate} frame={} input=R output=LFE expected={:.3} actual={} max_error={max_error:.3}",
                    index / 4,
                    expected[index],
                    pcm[index]
                );
                std::fs::write(
                    run_dir.join(format!("{rate}-planted-fault.txt")),
                    &diagnostic,
                )
                .unwrap();
                println!("{diagnostic}; artifacts={}", run_dir.display());
            }
        }
    }
}

fn check(
    samples: &[i32],
    subs: usize,
    inverted: bool,
    branch: bool,
    shared: bool,
) -> Result<(), String> {
    let outputs = 2 + subs;
    if samples.len() < FRAMES * outputs {
        return Err(format!("truncated: {} samples", samples.len()));
    }
    let gain = 10.0_f64.powf(-6.0 / 20.0);
    for frame in 0..FRAMES {
        for output in 0..outputs {
            let input = match frame {
                128 => Some(0),
                512 => Some(1),
                _ => None,
            };
            let expected = input.map_or(0.0, |input| {
                let route = if output < 2 {
                    if output == input { 1.0 } else { 0.0 }
                } else if output == 2 {
                    0.5
                } else {
                    0.25
                };
                let polarity = if inverted && input == 1 && output >= 2 {
                    -1.0
                } else {
                    1.0
                };
                AMPLITUDE as f64
                    * route
                    * polarity
                    * if branch && input == 0 && output == 2 {
                        gain
                    } else {
                        1.0
                    }
                    * if shared && output == 2 { gain } else { 1.0 }
            });
            let actual = samples[frame * outputs + output] as f64;
            if (actual - expected).abs() > 8.0 {
                return Err(format!(
                    "frame={frame} input={input:?} output={} expected={expected:.3} actual={actual:.3}",
                    ["L", "R", "LFE", "SUB2"][output]
                ));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_fixed_seed_routed_variations() {
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP is required");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/qa/routed-variations");
    std::fs::create_dir_all(&root).unwrap();
    let run_dir = tempfile::Builder::new()
        .prefix(&format!("seed-{SEED:x}-"))
        .tempdir_in(root)
        .unwrap()
        .keep();
    println!("routed variation evidence: {}", run_dir.display());
    let mut state = SEED;
    for case in 0..4 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let subs = 1 + case % 2;
        let rate = if case < 2 { 48_000.0 } else { 96_000.0 };
        let inverted = (state >> 16) & 1 != 0;
        let input = impulses();
        let case_dir = run_dir.join(format!("case-{case}"));
        std::fs::create_dir(&case_dir).unwrap();
        let mut base_pcm = None;
        for (name, branch, shared, neutral, reverse) in [
            ("base", false, false, false, false),
            ("permuted", false, false, false, true),
            ("neutral", false, false, true, false),
            ("branch", true, false, false, false),
            ("shared", false, true, false, false),
        ] {
            let mut fixture = graph(subs, inverted, branch, shared, neutral);
            if reverse {
                fixture
                    .metadata
                    .as_mut()
                    .unwrap()
                    .bass_management
                    .as_mut()
                    .unwrap()
                    .routing_graph
                    .as_mut()
                    .unwrap()
                    .routes
                    .reverse();
            }
            let config = render_dsp_chain(&fixture, ExportFormat::CamillaDsp, rate).unwrap();
            let identity =
                crate::export_formats::canonical_dsp_identity(&fixture, rate, &[]).unwrap();
            std::fs::write(
                case_dir.join(format!("{name}-identity.txt")),
                identity.dsp_identity,
            )
            .unwrap();
            std::fs::write(
                case_dir.join(format!("{name}.json")),
                serde_json::to_vec_pretty(&fixture).unwrap(),
            )
            .unwrap();
            std::fs::write(case_dir.join(format!("{name}.yaml")), &config).unwrap();
            let pcm = run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &config,
                &input,
                |_| {},
            )
            .unwrap();
            if let Err(error) = check(&pcm, subs, inverted, branch, shared) {
                std::fs::write(case_dir.join(format!("{name}-failure.txt")), &error).unwrap();
                panic!(
                    "seed={SEED:x} case={case} rate={rate} preset={name} artifacts={} {error}",
                    case_dir.display()
                );
            }
            if name == "base" {
                base_pcm = Some(pcm.clone());
            } else if matches!(name, "permuted" | "neutral") {
                let base = base_pcm.as_ref().unwrap();
                assert_eq!(base.len(), pcm.len());
                for (index, (actual, expected)) in pcm.iter().zip(base).enumerate() {
                    assert!(
                        (i64::from(*actual) - i64::from(*expected)).abs() <= 2,
                        "seed={SEED:x} case={case} preset={name} index={index} actual={actual} baseline={expected} artifacts={}",
                        case_dir.display()
                    );
                }
            }
            if name == "shared" {
                let error = check(&pcm, subs, inverted, true, false)
                    .expect_err("shared-bus fault must differ from branch gain");
                assert!(
                    error.contains("frame=512") && error.contains("output=LFE"),
                    "unexpected fault: {error}"
                );
                std::fs::write(case_dir.join("planted-fault.txt"), &error).unwrap();
                println!(
                    "seed={SEED:x} case={case} rate={rate} subs={subs} inverted={inverted} artifacts={} caught={error}",
                    case_dir.display()
                );
            }
        }
    }
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN"]
fn tool_contract_camilladsp_duplicate_routes_and_reordered_inputs() {
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP is required");
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for (reverse, old_wire) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut fixture = graph(1, false, false, false, false);
            let routing = fixture
                .metadata
                .as_mut()
                .unwrap()
                .bass_management
                .as_mut()
                .unwrap()
                .routing_graph
                .as_mut()
                .unwrap();
            let duplicate = routing
                .routes
                .iter()
                .find(|route| route.source_channel == "L" && route.destination == "LFE")
                .unwrap()
                .clone();
            routing.routes.push(duplicate);
            if reverse {
                routing.routes.reverse();
                routing.input_channels.reverse();
                for route in &mut routing.routes {
                    route.source_index = 1 - route.source_index;
                }
            }
            let mut wire = serde_json::to_value(&fixture).unwrap();
            if old_wire {
                let routing = wire["metadata"]["bass_management"]["routing_graph"]
                    .as_object_mut()
                    .unwrap();
                routing.remove("physical_sub_outputs");
                routing.insert("physical_sub_output".into(), json!("LFE"));
                for route in routing["routes"].as_array_mut().unwrap() {
                    route.as_object_mut().unwrap().remove("matrix_gain");
                }
            }
            let fixture: DspGraph = serde_json::from_value(wire).unwrap();
            for (frequency, should_pass) in [
                (rate * 0.49, true),
                (rate * 0.5, false),
                (rate * 0.51, false),
            ] {
                let mut changed = fixture.clone();
                let route = changed
                    .metadata
                    .as_mut()
                    .unwrap()
                    .bass_management
                    .as_mut()
                    .unwrap()
                    .routing_graph
                    .as_mut()
                    .unwrap()
                    .routes
                    .iter_mut()
                    .find(|route| route.destination == "LFE")
                    .unwrap();
                route.low_pass_hz = Some(frequency);
                let rendered = render_dsp_chain(&changed, ExportFormat::CamillaDsp, rate);
                assert_eq!(
                    rendered.is_ok(),
                    should_pass,
                    "rate={rate} cutoff={frequency}: {rendered:?}"
                );
            }
            let config = render_dsp_chain(&fixture, ExportFormat::CamillaDsp, rate).unwrap();
            let mut input = vec![0_i32; FRAMES * 2];
            input[128 * 2 + usize::from(reverse)] = AMPLITUDE;
            input[512 * 2 + usize::from(!reverse)] = AMPLITUDE;
            let pcm = run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &config,
                &input,
                |_| {},
            )
            .unwrap();
            assert!(pcm.len() >= FRAMES * 3);
            for frame in 0..FRAMES {
                let expected = match frame {
                    128 => [AMPLITUDE, 0, AMPLITUDE],
                    512 => [0, AMPLITUDE, AMPLITUDE / 2],
                    _ => [0; 3],
                };
                for output in 0..3 {
                    assert!(
                        (i64::from(pcm[frame * 3 + output]) - i64::from(expected[output])).abs()
                            <= 8,
                        "rate={rate} reverse={reverse} old_wire={old_wire} frame={frame} output={output} got={} expected={}",
                        pcm[frame * 3 + output],
                        expected[output]
                    );
                }
            }
        }
    }
}
