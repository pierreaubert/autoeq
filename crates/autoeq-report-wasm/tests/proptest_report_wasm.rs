//! Property-based tests for `autoeq-report-wasm` viewer smoothing, target CSV parsing, and schema round-trips.

use autoeq_report_wasm::schema::{
    AxisSpec, DashOption, Figure, ReportPayload, SCHEMA_VERSION, Section, Series, XScale,
};
use autoeq_report_wasm::target_csv::parse_target_csv;
use autoeq_report_wasm::viewer_smoothing::ViewerSmoothing;
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn smoothing_strategy() -> impl Strategy<Value = ViewerSmoothing> {
    prop_oneof![
        Just(ViewerSmoothing::None),
        Just(ViewerSmoothing::Octave48),
        Just(ViewerSmoothing::Octave24),
        Just(ViewerSmoothing::Octave12),
        Just(ViewerSmoothing::Octave6),
        Just(ViewerSmoothing::Octave3),
        Just(ViewerSmoothing::Octave2),
        Just(ViewerSmoothing::Octave),
        Just(ViewerSmoothing::Variable),
        Just(ViewerSmoothing::Psychoacoustic),
        Just(ViewerSmoothing::Erb),
    ]
}

fn log_figure(ys: Vec<Option<f64>>) -> Figure {
    let n = ys.len();
    let xs: Vec<f64> = (0..n)
        .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / n.saturating_sub(1).max(1) as f64))
        .collect();
    Figure {
        title: "Test".into(),
        x: AxisSpec {
            label: "Hz".into(),
            scale: XScale::Log,
            min: None,
            max: None,
        },
        y: AxisSpec {
            label: "dB".into(),
            scale: XScale::Linear,
            min: None,
            max: None,
        },
        y2: None,
        series: vec![Series {
            name: "s0".into(),
            x: xs,
            y: ys,
            color: Some("rgb(20, 40, 60)".into()),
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
    }
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn viewer_smoothing_preserves_constant_series_and_bounds(
        mode in smoothing_strategy(),
        level in -40.0_f64..100.0,
        n in 8_usize..=64,
    ) {
        let orig = log_figure(vec![Some(level); n]);
        let mut dest = orig.clone();
        mode.apply(&orig, &mut dest);
        prop_assert_eq!(dest.series[0].y.len(), n);
        for val in &dest.series[0].y {
            let v = val.expect("non-gap value preserved");
            prop_assert!(v.is_finite());
            prop_assert!((v - level).abs() < 1e-6, "constant {level} drifted to {v} under {mode:?}");
        }
    }

    #[test]
    fn viewer_smoothing_stays_within_input_min_max_envelope(
        mode in smoothing_strategy(),
        vals in prop::collection::vec(-30.0_f64..30.0, 8..=48),
    ) {
        let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let orig = log_figure(vals.into_iter().map(Some).collect());
        let mut dest = orig.clone();
        mode.apply(&orig, &mut dest);
        for val in &dest.series[0].y {
            let v = val.expect("finite sample");
            prop_assert!(v.is_finite());
            prop_assert!(v >= lo - 1e-6 && v <= hi + 1e-6, "smoothed {v} outside [{lo}, {hi}]");
        }
    }

    #[test]
    fn report_payload_json_roundtrip_preserves_schema_and_section_count(
        title in "[A-Za-z0-9 _-]{0,32}",
        vals in prop::collection::vec(-20.0_f64..20.0, 4..=16),
    ) {
        let mut payload = ReportPayload::new(title.clone());
        payload.sections.push(Section::Figure {
            figure: log_figure(vals.into_iter().map(Some).collect()),
            tab: Some("Overview".into()),
        });
        let json = serde_json::to_string(&payload).expect("serialize payload");
        let parsed: ReportPayload = serde_json::from_str(&json).expect("deserialize payload");
        prop_assert_eq!(parsed.schema, SCHEMA_VERSION);
        prop_assert_eq!(parsed.title, title);
        prop_assert_eq!(parsed.sections.len(), 1);
    }

    #[test]
    fn target_csv_roundtrip_parses_monotone_frequency_spl_pairs(
        spls in prop::collection::vec(-20.0_f64..20.0, 2..=24),
    ) {
        let mut csv = String::from("freq,spl\n");
        for (i, &s) in spls.iter().enumerate() {
            let f = 20.0 * (1000.0_f64).powf(i as f64 / (spls.len() - 1) as f64);
            csv.push_str(&format!("{f:.4},{s:.4}\n"));
        }
        let parsed = parse_target_csv(&csv).expect("valid target CSV");
        let freqs = parsed["freq"].as_array().expect("freq array");
        let parsed_spls = parsed["spl"].as_array().expect("spl array");
        prop_assert_eq!(freqs.len(), spls.len());
        prop_assert_eq!(parsed_spls.len(), spls.len());
        prop_assert!(parsed_spls.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)));
    }
}
