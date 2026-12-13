//! Property-based tests for `autoeq-report-gpui` ExplorerModel and CSS color parsing.

use autoeq_report_gpui::schema::{
    AxisSpec, DashOption, Figure, ReportPayload, Section, Series, XScale,
};
use autoeq_report_gpui::{ExplorerModel, parse_css_color};
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn parse_css_color_rgb_and_rgba_roundtrip_into_unit_range(
        r in 0_u8..=255,
        g in 0_u8..=255,
        b in 0_u8..=255,
        a in 0.0_f32..=1.0,
    ) {
        let rgb = format!("rgb({r}, {g}, {b})");
        let parsed = parse_css_color(&rgb).expect("valid rgb");
        prop_assert!((parsed[0] - f32::from(r) / 255.0).abs() < 1e-5);
        prop_assert!((parsed[1] - f32::from(g) / 255.0).abs() < 1e-5);
        prop_assert!((parsed[2] - f32::from(b) / 255.0).abs() < 1e-5);
        prop_assert!((parsed[3] - 1.0).abs() < 1e-6);

        let rgba = format!("rgba({r}, {g}, {b}, {a:.4})");
        let parsed_a = parse_css_color(&rgba).expect("valid rgba");
        prop_assert!((parsed_a[3] - a).abs() < 1e-3);
    }

    #[test]
    fn explorer_model_series_stats_respect_min_mean_max_ordering(
        ys in prop::collection::vec(-100.0_f64..100.0, 1..=32),
        tab_name in "[A-Za-z]{1,10}",
    ) {
        let mut report = ReportPayload::new("GPUI Test");
        let xs: Vec<f64> = (0..ys.len()).map(|i| 20.0 + i as f64 * 10.0).collect();
        report.sections.push(Section::Figure {
            figure: Figure {
                title: "Resp".into(),
                x: AxisSpec { label: "Hz".into(), scale: XScale::Log, min: None, max: None },
                y: AxisSpec { label: "dB".into(), scale: XScale::Linear, min: None, max: None },
                y2: None,
                series: vec![Series {
                    name: "L".into(),
                    x: xs,
                    y: ys.iter().copied().map(Some).collect(),
                    color: Some("rgb(10, 20, 30)".into()),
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
            tab: Some(tab_name.clone()),
        });

        let model = ExplorerModel::from_report(&report);
        prop_assert_eq!(model.tabs, vec![tab_name]);
        prop_assert_eq!(model.cards.len(), 1);
        let (min, max, mean) = model.cards[0].series[0].range.expect("finite range");
        prop_assert!(min <= mean + 1e-9 && mean <= max + 1e-9);
    }
}
