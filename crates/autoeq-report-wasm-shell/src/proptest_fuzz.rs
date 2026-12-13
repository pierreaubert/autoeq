//! Property-based and deterministic seeded fuzz tests for `autoeq-report-wasm-shell`.
//!
//! Kept as a `#[cfg(test)]` module inside `src/` because this crate is intentionally
//! `crate-type = ["cdylib"]` only (no `rlib` for `tests/` integration binaries).

use super::*;
use autoeq_report_wasm::schema::{
    AxisSpec, DashOption, Figure, SCHEMA_VERSION, Section, Series, XScale,
};
use proptest::prelude::*;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x5AE1_F005_0000_000D);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn unknown_canvas_queries_always_return_empty_safely(
        canvas_id in "[a-z0-9_-]{1,24}",
        x0 in -1e6_f64..1e6,
        y0 in -1e6_f64..1e6,
        x1 in -1e6_f64..1e6,
        y1 in -1e6_f64..1e6,
        idx in 0_usize..32,
    ) {
        let id = format!("prop-missing-{canvas_id}");
        prop_assert_eq!(schema_version(), SCHEMA_VERSION);
        prop_assert_eq!(legend_json(&id), "[]");
        prop_assert_eq!(toggle_series(&id, idx), 0);
        prop_assert_eq!(selection_domain_json(&id, x0, y0, x1, y1), "");
    }

    #[test]
    fn smooth_section_json_preserves_valid_figure_structure(
        level in -30.0_f64..30.0,
        mode in prop_oneof![Just("none"), Just("12"), Just("6"), Just("3"), Just("erb")],
    ) {
        let section = Section::Figure {
            figure: Figure {
                title: "S".into(),
                x: AxisSpec { label: "Hz".into(), scale: XScale::Log, min: None, max: None },
                y: AxisSpec { label: "dB".into(), scale: XScale::Linear, min: None, max: None },
                y2: None,
                series: vec![Series {
                    name: "s".into(),
                    x: vec![20.0, 100.0, 500.0, 2_000.0, 10_000.0],
                    y: vec![Some(level); 5],
                    color: None,
                    width: 2.0,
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
            },
            tab: None,
        };
        let raw = serde_json::to_string(&section).expect("serialize section");
        let smoothed_json = smooth_section_json(&raw, mode).expect("smooth_section_json ok");
        let parsed: Section = serde_json::from_str(&smoothed_json).expect("valid section json");
        let is_figure = matches!(parsed, Section::Figure { .. });
        prop_assert!(is_figure);
    }
}

#[test]
fn fuzz_wasm_shell_host_exports_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let opts = smoothing_options_json();
    assert!(serde_json::from_str::<serde_json::Value>(&opts).is_ok());

    for _ in 0..iters {
        let len = rng.random_range(0..=128);
        let id: String = (0..rng.random_range(0..=24))
            .map(|_| (rng.random_range(33_u8..126_u8)) as char)
            .collect();
        let raw: String = (0..len)
            .map(|_| (rng.random_range(32_u8..127_u8)) as char)
            .collect();

        let _ = legend_json(&id);
        let _ = toggle_series(&id, rng.random_range(0..=16));
        let _ = selection_domain_json(
            &id,
            if rng.random_bool(0.2) {
                f64::NAN
            } else {
                rng.random_range(-1000.0..1000.0)
            },
            rng.random_range(-1000.0..1000.0),
            rng.random_range(-1000.0..1000.0),
            rng.random_range(-1000.0..1000.0),
        );
        // Note: Error paths returning JsValue::from_str are wasm-only stubs on host, so
        // only invoke JSON-returning host-safe paths on valid JSON or non-JsValue APIs.
        let _ = last_error();
        let _ = schema_version();
        let _ = raw;
    }
}
