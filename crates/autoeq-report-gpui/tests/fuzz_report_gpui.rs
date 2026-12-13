//! Deterministic seeded fuzz tests for `autoeq-report-gpui`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_report_gpui::schema::{
    AxisSpec, DashOption, Figure, ReportPayload, Section, Series, XScale,
};
use autoeq_report_gpui::{ExplorerModel, parse_css_color};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x6901_F005_0000_000C);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adv_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..10) {
        0 => 0.0,
        1 => f64::NAN,
        2 => f64::INFINITY,
        3 => f64::NEG_INFINITY,
        4 => 1e308,
        _ => rng.random_range(-100.0..100.0),
    }
}

#[test]
fn fuzz_css_color_and_explorer_model_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let len = rng.random_range(0..=48);
        let raw: String = (0..len)
            .map(|_| (rng.random_range(32_u8..127_u8)) as char)
            .collect();
        let _ = parse_css_color(&raw);

        let mut payload = ReportPayload::new(raw.clone());
        let n = rng.random_range(0..=16);
        let ys: Vec<Option<f64>> = (0..n)
            .map(|_| {
                if rng.random_bool(0.3) {
                    None
                } else {
                    Some(adv_f64(&mut rng))
                }
            })
            .collect();
        payload.sections.push(Section::Figure {
            figure: Figure {
                title: raw.clone(),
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
                    x: (0..n).map(|_| adv_f64(&mut rng)).collect(),
                    y: ys,
                    color: Some(raw),
                    width: 1.0,
                    dash: DashOption::Solid,
                    visible: true,
                    y_axis: rng.random_range(0..=3),
                }],
                hlines: vec![],
                vlines: vec![],
                xranges: vec![],
                yranges: vec![],
                bands: vec![],
                annotations: vec![],
                legend: true,
            },
            tab: if rng.random_bool(0.5) {
                Some("T".into())
            } else {
                None
            },
        });
        let _ = ExplorerModel::from_report(&payload);
    }
}
