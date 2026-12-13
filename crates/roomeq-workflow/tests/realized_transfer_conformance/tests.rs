use super::helpers::SUB_IR_FILE;
use super::helpers::SUB_IR_TAPS;
use super::helpers::analytic_lr_lowpass;
use super::helpers::assert_transfer_matches;
use super::helpers::document_sections;
use super::helpers::impulse;
use super::helpers::log_grid;
use super::helpers::multisub_fixture;
use super::helpers::plugin_response;
use super::helpers::record_backend_row_failure;
use super::helpers::run_optional_pcm_backend_contract;
use super::helpers::sha256_hex;
use super::parse::parse_filters;
use super::parse::realized_transfer;
use super::reference::reference_padding_samples;
use super::reference::reference_transfer;
use super::reference::reference_transfer_with_delay_model;
use super::types::render_routed;
use num_complex::Complex64;
use roomeq_model::{ChannelDspChain, DspGraph, PluginConfigWrapper};
use roomeq_workflow::export_formats::ExportFormat;
use roomeq_workflow::export_formats::render_dsp_graph as render_dsp_chain;
use serde_json::json;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Replay the actual selected optimizer artifacts, not a hand-built export.
/// Explicitly ignored because this requires the completed matrix and backend.
#[test]
#[ignore = "requires ROOMEQ_PARAMETER_MATRIX and ROOMEQ_CAMILLADSP_BIN"]
fn parameter_matrix_backend_complex_transfer() {
    use std::path::Path;
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("backend is required");
    let matrix = std::env::var("ROOMEQ_PARAMETER_MATRIX").expect("matrix is required");
    let backend = std::env::var("ROOMEQ_CAMILLADSP_BIN").unwrap();
    let version = std::process::Command::new(&backend)
        .arg("--version")
        .output()
        .unwrap();
    assert!(version.status.success());
    let rows: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(matrix).unwrap()).unwrap();
    let registry: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../qa/registry/parameter-matrix-pr.json"
    ))
    .expect("checked-in parameter registry");
    let expected_rows = registry["rows"].as_array().expect("registry rows");
    assert_eq!(
        rows.len(),
        expected_rows.len(),
        "only a completed matrix can be replayed"
    );
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["row"].as_u64(), Some(index as u64));
        for (axis, expected) in [
            "topology",
            "mode",
            "sample_rate",
            "filter_count",
            "grid_size",
            "measurement_shape",
            "phase",
            "crossover",
            "fir_duration",
        ]
        .iter()
        .zip(
            expected_rows[index]
                .as_array()
                .expect("registry axis values"),
        ) {
            assert_eq!(
                &row["requested_axes"][*axis], expected,
                "row {index}, axis {axis}"
            );
        }
        let bundle = &row["replay_bundle"];
        let directory = Path::new(bundle["directory"].as_str().unwrap());
        let evidence_path = directory.join("backend-complex-transfer.json");
        let save_evidence = |record: &serde_json::Value| {
            let temporary = tempfile::NamedTempFile::new_in(directory).unwrap();
            std::fs::write(temporary.path(), serde_json::to_vec_pretty(record).unwrap()).unwrap();
            temporary.persist(&evidence_path).unwrap();
        };
        let mut evidence = json!({"status": "running", "row": index,
            "run_id": std::env::var("ROOMEQ_BACKEND_RUN_ID").unwrap_or_else(|_| "manual".into()),
            "scope": "sampled_linear_electrical_complex_transfer_not_acoustic_or_clipping_certification",
            "backend": backend, "backend_version": String::from_utf8_lossy(&version.stdout),
            "requested_axes": row["requested_axes"], "unexecuted_axes": row["unexecuted_axes"]});
        save_evidence(&evidence);
        record_backend_row_failure(&mut evidence, save_evidence, |evidence| {
            evidence["phase"] = json!("load_and_validate_artifacts");
            let graph: DspGraph = serde_json::from_slice(
                &std::fs::read(directory.join(bundle["selected_output"].as_str().unwrap()))
                    .unwrap(),
            )
            .unwrap();
            let rate = row["sample_rate_hz"].as_f64().unwrap();
            let mut irs = HashMap::new();
            for chain in graph.channels.values() {
                assert!(
                    chain
                        .drivers
                        .as_ref()
                        .is_none_or(|drivers| drivers.is_empty()),
                    "driver graphs require a separate physical-output oracle"
                );
                for plugin in &chain.plugins {
                    if plugin.plugin_type == "convolution" {
                        let name = plugin.parameters["ir_file"].as_str().unwrap();
                        let path = directory.join(name).canonicalize().unwrap();
                        assert!(path.starts_with(directory.canonicalize().unwrap()));
                        let mut reader = hound::WavReader::open(path).unwrap();
                        assert_eq!(reader.spec().sample_rate, rate as u32);
                        assert_eq!(reader.spec().channels, 1);
                        let taps: Vec<f64> = reader
                            .samples::<f32>()
                            .map(|sample| sample.unwrap() as f64)
                            .collect();
                        assert!(!taps.is_empty() && taps.iter().all(|tap| tap.is_finite()));
                        irs.insert(name.to_owned(), taps);
                    }
                }
            }
            let frequencies: Vec<f64> = (0..49)
                .map(|bin| 20.0 * 1000.0_f64.powf(bin as f64 / 48.0))
                .collect();
            let routing = graph
                .metadata
                .as_ref()
                .and_then(|m| m.bass_management.as_ref())
                .and_then(|b| b.routing_graph.as_ref())
                .filter(|r| !r.routes.is_empty());
            let (inputs, outputs, expected) = if let Some(routing) = routing {
                (
                    routing.input_channels.clone(),
                    routing.output_channels.clone(),
                    reference_transfer_with_delay_model(&graph, rate, &frequencies, &irs, false),
                )
            } else {
                let mut names: Vec<String> = graph.channels.keys().cloned().collect();
                names.sort();
                let transfer = names
                    .iter()
                    .map(|destination| {
                        let by_source = names
                            .iter()
                            .map(|source| {
                                let response = frequencies
                                    .iter()
                                    .map(|frequency| {
                                        if source == destination {
                                            graph.channels[destination]
                                                .plugins
                                                .iter()
                                                .map(|plugin| {
                                                    plugin_response(plugin, rate, *frequency, &irs)
                                                })
                                                .product()
                                        } else {
                                            Complex64::new(0.0, 0.0)
                                        }
                                    })
                                    .collect::<Vec<_>>();
                                (source.clone(), response)
                            })
                            .collect::<HashMap<_, _>>();
                        (destination.clone(), by_source)
                    })
                    .collect::<HashMap<_, _>>();
                (names.clone(), names, transfer)
            };
            let yaml = render_dsp_chain(&graph, ExportFormat::CamillaDsp, rate).unwrap();
            let common_padding: f64 = yaml
                .lines()
                .find_map(|line| line.strip_prefix("# roomeq_common_delay_padding_samples: "))
                .expect("export must declare its common causal latency")
                .parse()
                .unwrap();
            assert_eq!(common_padding, reference_padding_samples(&graph, rate));
            let padding_to_apply = if routing.is_some() {
                0.0
            } else {
                common_padding
            };
            let mut hashes = serde_json::Map::new();
            for filename in irs.keys().map(String::as_str).chain([
                bundle["selected_output"].as_str().unwrap(),
                bundle["request"].as_str().unwrap(),
            ]) {
                hashes.insert(
                    filename.to_owned(),
                    json!(sha256_hex(
                        &std::fs::read(directory.join(filename)).unwrap()
                    )),
                );
            }
            evidence["artifact_sha256"] = json!(hashes);
            evidence["yaml_sha256"] = json!(sha256_hex(yaml.as_bytes()));
            std::fs::write(directory.join("backend-camilladsp.yaml"), &yaml).unwrap();
            evidence["sample_rate_hz"] = json!(rate);
            evidence["common_padding_samples"] = json!(common_padding);
            evidence["frequencies_hz"] = json!(frequencies);
            evidence["input_channels"] = json!(inputs);
            evidence["output_channels"] = json!(outputs);
            save_evidence(evidence);
            let frames = 131_072;
            let amplitude = 1 << 26;
            evidence["frames_per_input"] = json!(frames);
            evidence["impulse_amplitude_s32"] = json!(amplitude);
            evidence["absolute_error_allowance"] = json!(0.0001);
            evidence["relative_error_allowance"] = json!(0.01);
            let mut max_error = 0.0_f64;
            let mut comparisons = Vec::new();
            for (source_index, source) in inputs.iter().enumerate() {
                evidence["phase"] = json!("render_backend_input");
                evidence["active_comparison"] = json!({"input": source});
                let mut input = vec![0_i32; frames * inputs.len()];
                input[source_index] = amplitude;
                let rendered = run_optional_pcm_backend_contract(
                    "ROOMEQ_CAMILLADSP_BIN",
                    "yaml",
                    &yaml,
                    &input,
                    |dir| {
                        for name in irs.keys() {
                            let destination = dir.join(name);
                            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
                            std::fs::copy(directory.join(name), destination).unwrap();
                        }
                    },
                )
                .expect("required backend did not execute");
                assert!(rendered.len() >= frames * outputs.len());
                for (output_index, destination) in outputs.iter().enumerate() {
                    let mut path_max_error = 0.0_f64;
                    let mut complex_samples = Vec::with_capacity(frequencies.len());
                    for (bin, frequency) in frequencies.iter().enumerate() {
                        evidence["phase"] = json!("compare_complex_transfer");
                        evidence["active_comparison"] = json!({"input": source, "output": destination, "frequency_hz": frequency});
                        let step = Complex64::from_polar(1.0, -TAU * frequency / rate);
                        let mut phase = Complex64::new(1.0, 0.0);
                        let mut actual = Complex64::new(0.0, 0.0);
                        for frame in rendered.chunks_exact(outputs.len()).take(frames) {
                            actual += phase * (frame[output_index] as f64 / amplitude as f64);
                            phase *= step;
                        }
                        let target = expected[destination][source][bin]
                            * Complex64::from_polar(
                                1.0,
                                -TAU * frequency * padding_to_apply / rate,
                            );
                        let error = (actual - target).norm();
                        evidence["active_comparison"]["actual_complex"] =
                            json!([actual.re, actual.im]);
                        evidence["active_comparison"]["expected_complex"] =
                            json!([target.re, target.im]);
                        evidence["active_comparison"]["absolute_complex_error"] = json!(error);
                        max_error = max_error.max(error);
                        path_max_error = path_max_error.max(error);
                        complex_samples.push(json!({"actual": [actual.re, actual.im], "expected": [target.re, target.im]}));
                        assert!(
                            error <= 0.0001 + 0.01 * target.norm(),
                            "row {index} {source}->{destination} at {frequency} Hz: actual {actual}, expected {target}, error {error}"
                        );
                    }
                    comparisons.push(json!({"input": source, "output": destination,
                    "max_absolute_complex_error": path_max_error, "frequency_count": frequencies.len(), "complex_samples": complex_samples}));
                    evidence["comparisons"] = json!(comparisons);
                }
            }
            evidence["status"] = json!("passed");
            evidence["phase"] = json!("complete");
            evidence
                .as_object_mut()
                .unwrap()
                .remove("active_comparison");
            evidence["comparisons"] = json!(comparisons);
            evidence["frames_per_input"] = json!(frames);
            evidence["impulse_amplitude_s32"] = json!(amplitude);
            evidence["absolute_error_allowance"] = json!(0.0001);
            evidence["relative_error_allowance"] = json!(0.01);
            save_evidence(evidence);
            eprintln!(
                "matrix backend row {index}: {} inputs, {} outputs, {rate} Hz, max complex error {max_error}",
                inputs.len(),
                outputs.len()
            );
        });
    }
}

#[test]
fn multisub_routed_transfer_matches_canonical() {
    // Full 2/4/8-sub fixtures, optimization-shaped (staged plugins, routing
    // graph, single-sub report metadata), at both export sample rates:
    // dense-grid complex comparison (primary-seat semantics) of the
    // reconstructed preset against the canonical graph.
    for sub_count in [2, 4, 8] {
        for sample_rate in [44_100.0, 48_000.0] {
            let (graph, registry, yaml, inputs, outputs) = render_routed(sub_count, sample_rate);
            let frequencies = log_grid();
            let reference = reference_transfer(&graph, sample_rate, &frequencies, &registry);
            let realized = realized_transfer(
                &yaml,
                sample_rate,
                &frequencies,
                &inputs,
                &outputs,
                &registry,
            );
            assert_transfer_matches(
                &reference,
                &realized.transfer,
                &frequencies,
                &format!("{sub_count}-sub @{sample_rate}Hz"),
            );
        }
    }
}

#[test]
fn electrical_headroom_matches_independently_reparsed_camilladsp_outputs() {
    use roomeq_workflow::electrical_headroom::{
        SerializedElectricalPath, canonical_electrical_routing, expand_routed_electrical_paths,
        replay_sampled_electrical_headroom,
    };
    use std::collections::BTreeMap;
    for sub_count in [2, 4, 8] {
        for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
            let (graph, irs, yaml, inputs, outputs) = render_routed(sub_count, sample_rate);
            let frequencies = log_grid();
            let document =
                realized_transfer(&yaml, sample_rate, &frequencies, &inputs, &outputs, &irs);
            let routing = canonical_electrical_routing(&graph).unwrap().unwrap();
            let expanded = expand_routed_electrical_paths(&graph.channels, routing).unwrap();
            let stages: Vec<Vec<_>> = expanded.iter().map(|p| p.stages.iter().collect()).collect();
            let paths: Vec<_> = expanded
                .iter()
                .zip(&stages)
                .map(|(p, stages)| SerializedElectricalPath {
                    input: &p.input,
                    output: &p.output,
                    stages,
                })
                .collect();
            let limits: BTreeMap<_, _> = inputs
                .iter()
                .enumerate()
                .map(|(index, name)| (name.clone(), if index == 0 { 0.5 } else { 1.0 }))
                .collect();
            let assessed = replay_sampled_electrical_headroom(
                &paths,
                &frequencies,
                sample_rate,
                &limits,
                std::path::Path::new("."),
                &irs,
            )
            .unwrap();
            assert_eq!(assessed.len(), outputs.len());
            for peak in assessed {
                // Independent oracle: walk the emitted YAML mixer/filter
                // pipeline above, then form the permitted independent-input
                // magnitude sum here. No production headroom reducer is used.
                let transfers = &document.transfer[&peak.output];
                let expected_peak = (0..frequencies.len())
                    .map(|index| {
                        inputs
                            .iter()
                            .map(|input| transfers[input][index].norm() * limits[input])
                            .sum::<f64>()
                    })
                    .fold(0.0_f64, f64::max);
                let expected_db = (20.0 * expected_peak.log10()).max(0.0);
                assert!(
                    (peak.required_attenuation_db - expected_db).abs() < 0.01,
                    "{sub_count} subs at {sample_rate} Hz, {}: assessment {} dB vs emitted document {expected_db} dB",
                    peak.output,
                    peak.required_attenuation_db
                );
                assert!(
                    (peak.peak_amplitude - expected_peak).abs() < 1e-3,
                    "{} electrical amplitude differs from emitted document",
                    peak.output
                );
            }
        }
    }
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_multisub_coherent_peak_at_all_rates() {
    std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP backend is required");
    for sub_count in [2, 4, 8] {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let (_graph, irs, yaml, inputs, outputs) = render_routed(sub_count, rate);
            let frequencies = log_grid();
            let predicted = realized_transfer(&yaml, rate, &frequencies, &inputs, &outputs, &irs);
            let physical_subs: Vec<_> = outputs
                .iter()
                .enumerate()
                .filter(|(_, name)| name.starts_with("SUB"))
                .collect();
            assert_eq!(physical_subs.len(), sub_count);
            for (output_index, target) in physical_subs {
                let (bin, expected) = (0..frequencies.len())
                    .map(|bin| {
                        (
                            bin,
                            inputs
                                .iter()
                                .map(|input| predicted.transfer[target][input][bin].norm())
                                .sum::<f64>(),
                        )
                    })
                    .max_by(|left, right| left.1.total_cmp(&right.1))
                    .unwrap();
                let frequency = frequencies[bin];
                let frames = 65_536;
                let scale = 0.005;
                let mut samples = Vec::with_capacity(frames * inputs.len());
                for frame in 0..frames {
                    for input in &inputs {
                        let phase = predicted.transfer[target][input][bin].arg();
                        let value = scale
                            * (std::f64::consts::TAU * frequency * frame as f64 / rate - phase)
                                .sin();
                        samples.push((value * i32::MAX as f64).round() as i32);
                    }
                }
                let rendered = run_optional_pcm_backend_contract(
                    "ROOMEQ_CAMILLADSP_BIN",
                    "yaml",
                    &yaml,
                    &samples,
                    |dir| {
                        for (name, coefficients) in &irs {
                            let spec = hound::WavSpec {
                                channels: 1,
                                sample_rate: rate as u32,
                                bits_per_sample: 32,
                                sample_format: hound::SampleFormat::Float,
                            };
                            let mut writer =
                                hound::WavWriter::create(dir.join(name), spec).unwrap();
                            for coefficient in coefficients {
                                writer.write_sample(*coefficient as f32).unwrap();
                            }
                            writer.finalize().unwrap();
                        }
                    },
                )
                .expect("explicitly enabled backend must execute");
                assert!(rendered.len() >= frames * outputs.len());
                let peak = rendered
                    .chunks_exact(outputs.len())
                    .skip(frames / 2)
                    .take(frames / 2)
                    .map(|frame| frame[output_index].unsigned_abs() as f64 / i32::MAX as f64)
                    .fold(0.0_f64, f64::max);
                let error_db = 20.0 * (peak / (scale * expected)).log10();
                eprintln!(
                    "CamillaDSP: {sub_count} subs, {rate} Hz, {target}, {frequency} Hz tone: peak error {error_db:.6} dB"
                );
                assert!(
                    error_db.abs() < 0.05,
                    "{sub_count} subs at {rate} Hz, {target}: actual {peak}, predicted {}, error {error_db} dB",
                    scale * expected
                );
            }
        }
    }
}

#[test]
fn driver_owned_low_pass_exports_without_an_extra_redirected_filter() {
    let (mut graph, registry) = multisub_fixture(2);
    let frequencies = log_grid();
    let sample_rate = 48_000.0;
    let original = reference_transfer(&graph, sample_rate, &frequencies, &registry);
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
    for route in &mut routing.routes {
        if route.route_kind == "redirected_bass_lowpass_to_sub" {
            route.low_pass_hz = None;
        }
    }
    let inputs = routing.input_channels.clone();
    let outputs = routing.output_channels.clone();
    for (name, kind, frequency) in [("SUB1", "LR24", 80.0), ("SUB2", "LR48", 60.0)] {
        graph.channels.get_mut(name).unwrap().plugins.push(PluginConfigWrapper {
            plugin_type: "crossover".into(),
            parameters: json!({"type": kind, "frequency": frequency, "output": "low", "room_eq_stage": "post_route"}),
        });
    }
    let yaml = render_dsp_chain(&graph, ExportFormat::CamillaDsp, sample_rate).unwrap();
    let realized = realized_transfer(
        &yaml,
        sample_rate,
        &frequencies,
        &inputs,
        &outputs,
        &registry,
    );
    let mut expected = original;
    let mut actual = realized.transfer;
    // LFE has its independent route cutoff plus the physical driver's LP.
    // Redirected L/R must retain exactly one low-pass transfer per driver.
    for by_source in expected.values_mut().chain(actual.values_mut()) {
        by_source.retain(|source, _| source == "L" || source == "R");
    }
    assert_transfer_matches(&expected, &actual, &frequencies, "driver-owned low-pass");
}

#[test]
fn multisub_crossover_anchor_holds_across_sample_rates() {
    // Bass-crossover SRC angle: each LR branch must reproduce its analytic
    // magnitude at fc/2, fc, and 2fc at every export rate, proving frequency,
    // order, and low/high transcription (not just shape). SUB1 hangs off the
    // LR24 80 Hz branch, SUB2 off the LR48 60 Hz one.
    for sample_rate in [44_100.0, 48_000.0] {
        let (graph, registry, yaml, inputs, outputs) = render_routed(4, sample_rate);
        let probes = [("SUB1", "L", "LR24", 80.0), ("SUB2", "L", "LR48", 60.0)];
        let frequencies: Vec<f64> = probes
            .iter()
            .flat_map(|(_, _, _, fc)| [*fc / 2.0, *fc, *fc * 2.0])
            .collect();
        let realized = realized_transfer(
            &yaml,
            sample_rate,
            &frequencies,
            &inputs,
            &outputs,
            &registry,
        );
        let _ = (graph, registry);
        // Redirected-leg gain from the fixture, recomputed from its dB
        // value so the anchor does not depend on how the route stores it.
        let redirected_gain = 10.0_f64.powf(-6.0206 / 20.0);
        for (destination, source, crossover_type, fc) in probes {
            let dest_index = outputs.iter().position(|name| name == destination).unwrap();
            let source_index = inputs.iter().position(|name| name == source).unwrap();
            let response = &realized.transfer[destination][source];
            for frequency in [fc / 2.0, fc, fc * 2.0] {
                let index = frequencies
                    .iter()
                    .position(|candidate| candidate == &frequency)
                    .unwrap();
                // Divide out the pre/post chains, the redirected-leg gain,
                // and the route delay (|delay| == 1): what remains is the
                // crossover branch magnitude alone.
                let measured = response[index].norm()
                    / (realized.pre[source_index][index].norm()
                        * realized.post[dest_index][index].norm()
                        * redirected_gain);
                let expected = analytic_lr_lowpass(crossover_type, frequency, fc);
                assert!(
                    (measured - expected).abs() < 1e-5,
                    "{destination} {crossover_type} LP at {frequency} Hz @{sample_rate}Hz: \
                     {measured} vs analytic {expected}"
                );
            }
        }
    }
}

#[test]
fn multisub_allpass_is_phase_only() {
    // An exported all-pass section must be magnitude-transparent while moving
    // phase; a dropped or magnitude-coupled all-pass fails here.
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels: HashMap::from([(
            "left".to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: "left".to_string(),
                plugins: vec![PluginConfigWrapper {
                    plugin_type: "eq".to_string(),
                    parameters: json!({"filters": [{
                        "filter_type": "allpass",
                        "freq": 200.0,
                        "q": 1.0,
                        "db_gain": 0.0,
                    }]}),
                }],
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
            },
        )]),
        metadata: None,
        correction_decisions: None,
    };
    let yaml = render_dsp_chain(&output, ExportFormat::CamillaDsp, 48_000.0).unwrap();
    let sections = document_sections(&yaml);
    let filters = parse_filters(&sections["filters"]);
    assert_eq!(filters.len(), 1);
    let filter = filters.values().next().unwrap();
    let frequencies = log_grid();
    let registry = HashMap::new();
    let mut peak_phase = 0.0f64;
    for frequency in &frequencies {
        let response = filter.response(48_000.0, *frequency, &registry);
        assert!(
            (response.norm() - 1.0).abs() < 1e-12,
            "all-pass magnitude at {frequency} Hz: {}",
            response.norm()
        );
        peak_phase = peak_phase.max(response.arg().abs());
    }
    assert!(peak_phase > 0.5, "all-pass must move phase ({peak_phase})");
}

#[test]
fn multisub_relative_phase_and_headroom_through_routing() {
    // Route-matrix transcription: dividing out the pre AND post chains
    // isolates the pure route-bus legs (gain, signed polarity, crossover,
    // delay) per input. At route level SUB1's legs oppose (its R route
    // inverts) while SUB2's legs agree; end to end, SUB1 still sums
    // constructively because its R pre-chain inverts too (double inversion).
    // Dividing out only the pre chains cannot work: it removes the R invert
    // that makes SUB1 coherent, while keeping the pre chains keeps their
    // 1.224 ms delay skew, which alone destroys >0.99 coherence above ~20 Hz.
    let sample_rate = 48_000.0;
    let (_graph, _registry, yaml, inputs, outputs) = render_routed(2, sample_rate);
    let frequencies: Vec<f64> = (0..24)
        .map(|index| 10.0 * 20.0_f64.powf(index as f64 / 23.0))
        .collect();
    let registry = HashMap::from([(SUB_IR_FILE.to_string(), SUB_IR_TAPS.to_vec())]);
    let realized = realized_transfer(
        &yaml,
        sample_rate,
        &frequencies,
        &inputs,
        &outputs,
        &registry,
    );
    // Pure route-bus legs per destination: transfer with both chain stages
    // divided out. Both legs of one sub share the crossover branch and the
    // redirected gain; only signed polarity and the 12 us route-delay skew
    // distinguish them.
    let bus = |destination: &str| {
        let dest_index = outputs.iter().position(|name| name == destination).unwrap();
        frequencies
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let legs = ["L", "R"].map(|source| {
                    let source_index = inputs.iter().position(|name| name == source).unwrap();
                    realized.transfer[destination][source][index]
                        / (realized.pre[source_index][index] * realized.post[dest_index][index])
                });
                (legs[0], legs[1])
            })
            .collect::<Vec<_>>()
    };
    for (index, frequency) in frequencies.iter().enumerate() {
        // SUB1 route legs oppose through signed polarity: the residual is
        // bounded by the 12 us route-delay skew (~0.0075 at 200 Hz).
        let (l, r) = bus("SUB1")[index];
        let residual = (l + r).norm() / (l.norm() + r.norm());
        assert!(
            residual < 0.02,
            "SUB1 route legs must cancel through signed polarity at {frequency} Hz, residual {residual}"
        );
        // SUB2 route legs agree: same bound, constructive.
        let (l, r) = bus("SUB2")[index];
        let coherent = (l + r).norm() / (l.norm() + r.norm());
        assert!(
            coherent > 0.999,
            "SUB2 route legs must sum coherently at {frequency} Hz, ratio {coherent}"
        );
    }
    // Headroom basis on the agreeing SUB2 route legs at 10 Hz: the coherent
    // peak gain equals the algebraic sum of the legs, +6.02 dB over one leg.
    let (l, r) = bus("SUB2")[0];
    let peak = (l + r).norm();
    let leg = l.norm();
    assert!(
        (peak / leg - 2.0).abs() < 1e-6,
        "coherent peak {peak} must equal twice one leg {leg}"
    );
    // End-to-end composition at 10 Hz: SUB1's full-chain legs (pre chains
    // included) sum constructively — the R pre-chain invert composes with
    // the R route invert. Analytic ratio is ~1.9986 (1.212 ms residual
    // skew); anything below ~1.9 would mean a dropped inversion.
    let full_l = realized.transfer["SUB1"]["L"][0];
    let full_r = realized.transfer["SUB1"]["R"][0];
    let ratio = (full_l + full_r).norm() / full_l.norm();
    assert!(
        ratio > 1.9,
        "SUB1 full-chain legs must compose to coherence at 10 Hz, ratio {ratio}"
    );
}

#[test]
fn multisub_impulse_excitation_matches() {
    // Time-domain view of the same contract: excite with an impulse (IDFT of
    // the realized transfer) and require identical responses, including peak
    // position, so delay realization is checked in samples, not just phase.
    for sample_rate in [44_100.0, 48_000.0] {
        let (graph, registry, yaml, inputs, outputs) = render_routed(2, sample_rate);
        let points = 512;
        let frequencies: Vec<f64> = (0..=points / 2)
            .map(|bin| bin as f64 * sample_rate / points as f64)
            .collect();
        let reference = reference_transfer(&graph, sample_rate, &frequencies, &registry);
        let realized = realized_transfer(
            &yaml,
            sample_rate,
            &frequencies,
            &inputs,
            &outputs,
            &registry,
        )
        .transfer;
        for destination in &outputs {
            let expected = impulse(&reference[destination]["L"], points);
            let actual = impulse(&realized[destination]["L"], points);
            let peak = expected
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.norm().partial_cmp(&b.norm()).unwrap())
                .map(|(index, _)| index)
                .unwrap();
            let actual_peak = actual
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.norm().partial_cmp(&b.norm()).unwrap())
                .map(|(index, _)| index)
                .unwrap();
            assert_eq!(
                peak, actual_peak,
                "{destination} impulse peak position @{sample_rate}Hz"
            );
            let scale = expected[peak].norm().max(1e-12);
            for (index, (a, b)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!(
                    (a - b).norm() / scale < 1e-9,
                    "{destination} impulse sample {index} @{sample_rate}Hz"
                );
            }
        }
    }
}

#[test]
fn multisub_spatial_magnitude_semantics() {
    // Spatial checks average magnitudes across sub seats (phase varies by
    // seat), while the primary seat keeps the complex comparison from
    // `multisub_routed_transfer_matches_canonical`.
    let sample_rate = 48_000.0;
    let (graph, registry, yaml, inputs, outputs) = render_routed(8, sample_rate);
    let frequencies = log_grid();
    let reference = reference_transfer(&graph, sample_rate, &frequencies, &registry);
    let realized = realized_transfer(
        &yaml,
        sample_rate,
        &frequencies,
        &inputs,
        &outputs,
        &registry,
    )
    .transfer;
    let subs: Vec<String> = (1..=8).map(|index| format!("SUB{index}")).collect();
    for (index, frequency) in frequencies.iter().enumerate() {
        let reference_mean: f64 = subs
            .iter()
            .map(|sub| reference[sub]["L"][index].norm())
            .sum::<f64>()
            / subs.len() as f64;
        let realized_mean: f64 = subs
            .iter()
            .map(|sub| realized[sub]["L"][index].norm())
            .sum::<f64>()
            / subs.len() as f64;
        assert!(
            (reference_mean - realized_mean).abs() / reference_mean.max(1e-12) < 1e-9,
            "spatial sub mean at {frequency} Hz: {reference_mean} vs {realized_mean}"
        );
    }
    // Mixed polarities make the coherent sum far smaller than the spatial
    // mean; the harness records that distinction instead of conflating it.
    // The L legs share polarity across subs (they sum to ~1.05x the mean),
    // so this probes the R column instead: the R route inverts on
    // even-index subs while the R pre-chain inverts everywhere, leaving
    // full-chain R legs that alternate +, -, +, ... across the eight subs
    // and nearly cancel in the coherent sum (up to the alternating 80/60 Hz
    // crossover branches).
    let coherent: f64 = subs
        .iter()
        .map(|sub| realized[sub]["R"][0])
        .sum::<Complex64>()
        .norm()
        / subs.len() as f64;
    let mean: f64 = subs
        .iter()
        .map(|sub| realized[sub]["R"][0].norm())
        .sum::<f64>()
        / subs.len() as f64;
    assert!(
        mean / coherent.max(1e-12) > 1.5,
        "spatial mean {mean} must exceed coherent sum {coherent}"
    );
}

#[test]
fn multisub_delay_precision_contract() {
    // Delays render with millisecond decimals: 1.23456 ms becomes 1.235 ms.
    // The contract pins the rounding bound and the realized phase slope.
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels: HashMap::from([(
            "left".to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: "left".to_string(),
                plugins: vec![PluginConfigWrapper {
                    plugin_type: "delay".to_string(),
                    parameters: json!({"delay_ms": 1.23456}),
                }],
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
            },
        )]),
        metadata: None,
        correction_decisions: None,
    };
    let yaml = render_dsp_chain(&output, ExportFormat::CamillaDsp, 48_000.0).unwrap();
    assert!(yaml.contains("type: Values"));
    assert!(
        !yaml.contains("delay: 1.235"),
        "must not quantize milliseconds"
    );
    let sections = document_sections(&yaml);
    let filters = parse_filters(&sections["filters"]);
    let registry = HashMap::new();
    let padding = reference_padding_samples(&output, 48_000.0);
    assert_eq!(padding, 5.0);
    for bin in 0..=128 {
        let frequency = 0.46 * 48_000.0 * bin as f64 / 128.0;
        let response = filters["left_delay"].response(48_000.0, frequency, &registry);
        let expected =
            Complex64::from_polar(1.0, -TAU * frequency * (0.001_234_56 + padding / 48_000.0));
        assert!(
            (20.0 * response.norm().log10()).abs() <= 0.01,
            "magnitude contract at {frequency} Hz"
        );
        assert!(
            (response / expected).arg().abs() <= 0.001,
            "phase contract at {frequency} Hz"
        );
    }
}

#[test]
fn tiny_route_delay_survives_export_and_missing_branch_padding_is_detected() {
    let (mut graph, irs) = multisub_fixture(2);
    for chain in graph.channels.values_mut() {
        chain.plugins.retain(|plugin| plugin.plugin_type != "delay");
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
    for route in &mut routing.routes {
        route.delay_ms = 0.0;
    }
    let index = routing
        .routes
        .iter()
        .position(|route| route.source_channel == "L" && route.destination == "SUB1")
        .unwrap();
    // The former route writer silently omitted delays <= 0.001 ms.
    routing.routes[index].delay_ms = 0.0005;
    let inputs = routing.input_channels.clone();
    let outputs = routing.output_channels.clone();
    let rate = 48_000.0;
    let frequencies = [100.0, 1000.0];
    let expected = reference_transfer(&graph, rate, &frequencies, &irs);
    let report =
        roomeq_workflow::export_formats::camilladsp_delay_realization(&graph, rate).unwrap();
    assert_eq!(report.route_padding_samples, 64);
    assert_eq!(report.common_padding_samples, 64);
    let yaml = render_dsp_chain(&graph, ExportFormat::CamillaDsp, rate).unwrap();
    let actual = realized_transfer(&yaml, rate, &frequencies, &inputs, &outputs, &irs);
    assert_transfer_matches(
        &expected,
        &actual.transfer,
        &frequencies,
        "tiny route delay",
    );
    let name = format!("  - route_{index}_L_to_SUB1_delay\n");
    assert_eq!(yaml.matches(&name).count(), 1);
    let omitted = yaml.replace(&name, "");
    let faulty = realized_transfer(&omitted, rate, &frequencies, &inputs, &outputs, &irs);
    let reference = expected["SUB1"]["L"][0];
    let error = (faulty.transfer["SUB1"]["L"][0] - reference).norm() / reference.norm();
    assert!(
        error > 0.1,
        "omitting one branch's support must be detected: {error}"
    );
}

#[test]
fn camilladsp_rejects_shared_global_eq() {
    // Shared/global EQ has no preset stage: it must error, never silently
    // drop, so a partial preset cannot read as complete. The fixture is
    // deliberately non-routed (no bass-management graph): a routed graph
    // reaches the routed-graph gate first, which is a different rejection.
    // Two layers are asserted: the public render entry (generic preserved-
    // DSP error) and the specific global-plugin conformance gate.
    use roomeq_workflow::export_formats::validate_camilladsp_input;
    let graph = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: vec![PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: json!({"filters": [{
                "filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": -1.0,
            }]}),
        }],
        channels: HashMap::from([(
            "left".to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: "left".to_string(),
                plugins: vec![PluginConfigWrapper {
                    plugin_type: "gain".to_string(),
                    parameters: json!({"gain_db": 0.0}),
                }],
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
            },
        )]),
        metadata: None,
        correction_decisions: None,
    };
    let error = render_dsp_chain(&graph, ExportFormat::CamillaDsp, 48_000.0)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("global_plugins"),
        "shared global EQ must fail loudly at the render entry, got: {error}"
    );
    let gate_error = validate_camilladsp_input(&graph, Some(48_000.0))
        .unwrap_err()
        .to_string();
    assert!(
        gate_error.contains("does not support global plugin #0 ('eq')"),
        "unexpected gate error: {gate_error}"
    );
}
