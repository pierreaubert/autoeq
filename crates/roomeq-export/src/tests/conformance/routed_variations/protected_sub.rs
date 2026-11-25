//! Exercise a physical sub trim followed by the finalizer's independent output cut.

// Rust guideline compliant 2026-10-09

use super::*;

const DELAY_SAMPLES: usize = 168;

fn protected_graph(rate: f64, cut_db: f64) -> DspGraph {
    let mut fixture = graph(1, false, false, false, false);
    let bass = fixture
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap();
    let delay_ms = 1000.0 * DELAY_SAMPLES as f64 / rate;
    bass.sub_outputs = vec![roomeq_model::BassManagementSubOutputReport {
        output_role: "LFE".into(),
        gain_db: 6.0,
        delay_ms,
        polarity_inverted: true,
        strategy_source: "single".into(),
        headroom_contribution_db: 6.0,
        selected_low_pass_hz: None,
    }];
    for route in &mut bass.routing_graph.as_mut().unwrap().routes {
        if route.destination == "LFE" {
            // A route describes the total trim, delay and polarity through its physical output.
            route.gain_db += 6.0;
            route.gain_linear = 10.0_f64.powf(route.gain_db / 20.0);
            route.matrix_gain = route.gain_linear;
            route.delay_ms = delay_ms;
            route.polarity_inverted = true;
        }
    }
    if cut_db > 0.0 {
        fixture
            .channels
            .get_mut("LFE")
            .unwrap()
            .plugins
            .push(PluginConfigWrapper {
                plugin_type: "gain".into(),
                parameters: json!({
                    "gain_db": -cut_db, "room_eq_stage": "post_route",
                    "room_eq_safety_gain": true, "room_eq_correction_gain": true,
                    "label": "final_electrical_headroom"
                }),
            });
    }
    fixture
}

#[test]
#[ignore = "requires CamillaDSP; run scripts/run_camilladsp_backend_contracts.py"]
fn tool_contract_camilladsp_physical_sub_trim_and_output_protection() {
    let mut input = vec![0; FRAMES * 2];
    for (frame, left, right) in [
        (128, AMPLITUDE, 0),
        (512, 0, -AMPLITUDE / 2),
        (1024, AMPLITUDE, AMPLITUDE),
        (2048, AMPLITUDE / 2, -AMPLITUDE / 2),
    ] {
        input[2 * frame..2 * frame + 2].copy_from_slice(&[left, right]);
    }
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        // An unequal trim and cut catches an exporter that drops both stages.
        for (cut_db, net_db) in [(6.000_001, -0.000_001), (4.0, 2.0), (0.0, 6.0)] {
            let fixture = protected_graph(rate, cut_db);
            let yaml = render_dsp_chain(&fixture, ExportFormat::CamillaDsp, rate).unwrap();
            let pcm = run_optional_pcm_backend_contract(
                "ROOMEQ_CAMILLADSP_BIN",
                "yaml",
                &yaml,
                &input,
                |_| {},
            )
            .expect("CamillaDSP playback is required");
            let (frames, remainder) = pcm.as_chunks::<3>();
            assert!(frames.len() >= FRAMES && remainder.is_empty());
            let signed_send = -0.5 * 10.0_f64.powf(net_db / 20.0);
            for (frame, outputs) in frames.iter().enumerate() {
                let mains = input.get(2 * frame..2 * frame + 2).unwrap_or(&[0, 0]);
                assert_eq!(
                    &outputs[..2],
                    mains,
                    "main outputs at {rate} Hz, cut {cut_db}, frame {frame}"
                );
                let sum = frame
                    .checked_sub(DELAY_SAMPLES)
                    .and_then(|i| input.get(2 * i..2 * i + 2))
                    .map_or(0, |v| v[0] + v[1]);
                let expected = f64::from(sum) * signed_send;
                assert!(
                    (f64::from(outputs[2]) - expected).abs() <= 2.0,
                    "sub at {rate} Hz, cut {cut_db}, frame {frame}: expected {expected}, got {}",
                    outputs[2]
                );
            }
        }
    }
}
