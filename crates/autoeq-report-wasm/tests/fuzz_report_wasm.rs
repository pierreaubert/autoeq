//! Deterministic seeded fuzz tests for `autoeq-report-wasm`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_report_wasm::producer::produce;
use autoeq_report_wasm::schema::{
    AxisSpec, DashOption, Figure, ReportPayload, Section, Series, XScale,
};
use autoeq_report_wasm::target_csv::parse_target_csv;
use autoeq_report_wasm::viewer_smoothing::ViewerSmoothing;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xAEAA_F005_0000_000A);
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
        7 => rng.random_range(10.0..20_000.0),
        _ => rng.random_range(-50.0..50.0),
    }
}

fn rand_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_report_schema_target_csv_and_producer_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let ops = [
        "fir_response",
        "serialized_plugin_chain_response",
        "serialized_filter_response",
        "target_csv_shape",
        "report_provenance",
        "comparison_figure_sections",
        "dashboard_payload",
        "report_assembly",
        "unknown_op",
    ];
    for _ in 0..iters {
        let bytes = rand_bytes(&mut rng, 512);
        let _ = serde_json::from_slice::<ReportPayload>(&bytes);
        let _ = serde_json::from_slice::<Section>(&bytes);
        let text = String::from_utf8_lossy(&bytes);
        let _ = parse_target_csv(&text);

        let op = ops[rng.random_range(0..ops.len())];
        let req = serde_json::json!({
            "operation": op,
            "csv": text.as_ref(),
            "sample_rate": adv_f64(&mut rng),
            "frequencies": [adv_f64(&mut rng), adv_f64(&mut rng)],
            "prepared": {},
        });
        let _ = produce(&req);
    }
}

#[test]
fn fuzz_viewer_smoothing_adversarial_series_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let nx = rng.random_range(0..=32);
        let ny = rng.random_range(0..=32);
        let x: Vec<f64> = (0..nx).map(|_| adv_f64(&mut rng)).collect();
        let y: Vec<Option<f64>> = (0..ny)
            .map(|_| {
                if rng.random_bool(0.2) {
                    None
                } else {
                    Some(adv_f64(&mut rng))
                }
            })
            .collect();
        let fig = Figure {
            title: "fuzz".into(),
            x: AxisSpec {
                label: "x".into(),
                scale: XScale::Log,
                min: None,
                max: None,
            },
            y: AxisSpec {
                label: "y".into(),
                scale: XScale::Linear,
                min: None,
                max: None,
            },
            y2: None,
            series: vec![Series {
                name: "s".into(),
                x,
                y,
                color: None,
                width: 1.0,
                dash: DashOption::Solid,
                visible: true,
                y_axis: 0,
            }],
            hlines: vec![],
            vlines: vec![],
            xranges: vec![],
            yranges: vec![],
            bands: vec![],
            annotations: vec![],
            legend: true,
        };
        for &(mode, _, _) in &ViewerSmoothing::OPTIONS {
            let mut dst = fig.clone();
            mode.apply(&fig, &mut dst);
        }
    }
}
