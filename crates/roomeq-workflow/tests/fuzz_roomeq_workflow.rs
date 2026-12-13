//! Deterministic seeded fuzz tests for `roomeq-workflow`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::Curve;
use ndarray::Array1;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use roomeq_model::{DspGraph, Plugin};
use roomeq_workflow::export_formats::{
    ExportFormat, parse_biquad_filter_type, query_export_capabilities, render_dsp_graph,
};
use roomeq_workflow::topology::power_averaged_stereo_curve;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xA0AF_F005_0000_0008);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adv_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..12) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => f64::INFINITY,
        4 => f64::NEG_INFINITY,
        5 => 1e308,
        6 => -1e308,
        7 => rng.random_range(20.0..20_000.0),
        _ => rng.random_range(-24.0..24.0),
    }
}

fn rand_str(rng: &mut ChaCha8Rng, max_len: usize) -> String {
    let len = rng.random_range(0..=max_len);
    (0..len)
        .map(|_| (rng.random_range(32_u8..127_u8)) as char)
        .collect()
}

#[test]
fn fuzz_export_render_and_capabilities_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let formats = [
        ExportFormat::CamillaDsp,
        ExportFormat::EqualizerApo,
        ExportFormat::EasyEffects,
        ExportFormat::Wavelet,
        ExportFormat::PipeWire,
        ExportFormat::RoonDsp,
        ExportFormat::Rew,
        ExportFormat::BiquadCoefficients,
    ];
    let plugin_types = ["eq", "gain", "delay", "convolution", "limiter", "unknown"];

    for _ in 0..iters {
        let mut graph = DspGraph::new(rand_str(&mut rng, 8));
        let n_ch = rng.random_range(0..=3);
        for c in 0..n_ch {
            let mut plugins = Vec::new();
            let n_p = rng.random_range(0..=3);
            for _ in 0..n_p {
                let pt = plugin_types[rng.random_range(0..plugin_types.len())].to_string();
                let params = match pt.as_str() {
                    "eq" => serde_json::json!({
                        "filters": [{
                            "filter_type": rand_str(&mut rng, 10),
                            "freq": adv_f64(&mut rng),
                            "q": adv_f64(&mut rng),
                            "db_gain": adv_f64(&mut rng),
                        }]
                    }),
                    "gain" => serde_json::json!({ "gain_db": adv_f64(&mut rng) }),
                    "delay" => serde_json::json!({ "delay_ms": adv_f64(&mut rng) }),
                    _ => serde_json::json!({ "raw": rand_str(&mut rng, 16) }),
                };
                plugins.push(Plugin {
                    kind: pt,
                    parameters: params,
                });
            }
            graph.add_channel(format!("ch{c}"), plugins);
        }
        let _ = query_export_capabilities(&graph);
        let fmt = formats[rng.random_range(0..formats.len())];
        let _ = render_dsp_graph(&graph, fmt, adv_f64(&mut rng));
        let _ = parse_biquad_filter_type(&rand_str(&mut rng, 16));
    }
}

#[test]
fn fuzz_power_averaged_stereo_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let n = rng.random_range(2..=24);
        let freq = Array1::from_vec((0..n).map(|i| 20.0 + (i as f64) * 50.0).collect());
        let l = Curve {
            freq: freq.clone(),
            spl: Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect()),
            phase: None,
            ..Default::default()
        };
        let r = Curve {
            freq,
            spl: Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect()),
            phase: None,
            ..Default::default()
        };
        let _ = power_averaged_stereo_curve(&l, &r);
    }
}
