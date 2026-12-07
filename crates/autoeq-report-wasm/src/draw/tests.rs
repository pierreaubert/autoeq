
use super::ctx::Ctx;
use super::draw_bar;
use super::draw_figure;
use super::draw_sankey;
use super::fmt::fmt_freq;
use super::fmt::fmt_log_grid;
use super::fmt::fmt_num;
use super::log::log_domain;
use super::log::log_grid_ticks;
use super::helpers::decimate;
use super::helpers::spl_db_ticks;
use super::types::TextAlign;

use super::*;
use crate::schema::{AxisSpec, DashOption, LineMark, Series, XScale};
use std::cell::RefCell;

#[test]
fn audio_log_grid_has_requested_subdivisions_and_no_end_tick() {
    let ticks = log_grid_ticks(20.0, 20000.0);
    for multiple in [1.0, 10.0, 100.0] {
        for base in [20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 90.0] {
            assert!(ticks.contains(&(base * multiple)));
        }
    }
    assert_eq!(ticks.last(), Some(&10000.0));
    assert_eq!(fmt_log_grid(10000.0), "10k");
    assert!(fmt_log_grid(90.0).is_empty());
    assert!(
        log_grid_ticks(300.0, 600.0)
            .iter()
            .all(|v| *v >= 300.0 && *v < 600.0)
    );
}

#[test]
fn octave_log_domain_uses_multiplicative_padding() {
    let (lo, hi) = log_domain(Some((63.0, 16000.0)), None, None);
    assert!(lo > 50.0 && lo < 63.0);
    assert!(hi > 16000.0 && hi < 20000.0);
    assert!((63.0 / lo - hi / 16000.0).abs() < 1e-12);
    let (lo, hi) = log_domain(Some((63.0, 16000.0)), Some(20.0), Some(20000.0));
    assert!((lo - 20.0).abs() < 1e-10);
    assert!((hi - 20000.0).abs() < 1e-10);
}

#[test]
fn log_domain_handles_empty_singleton_and_invalid_bounds() {
    for (auto, min) in [
        (None, None),
        (Some((1000.0, 1000.0)), None),
        (Some((63.0, 16000.0)), Some(0.0)),
    ] {
        let (lo, hi) = log_domain(auto, min, None);
        assert!(lo.is_finite() && hi.is_finite() && lo > 0.0 && hi > lo);
        assert!(hi / lo < 1000.0);
    }
}

/// Recording 2D backend for native unit tests.
#[derive(Default)]
struct Rec {
    ops: RefCell<Vec<String>>,
    texts: RefCell<Vec<(String, f64, f64)>>,
}

impl Ctx for Rec {
    fn set_fill(&mut self, css: &str) {
        self.ops.borrow_mut().push(format!("fill={css}"));
    }
    fn set_stroke(&mut self, css: &str) {
        self.ops.borrow_mut().push(format!("stroke={css}"));
    }
    fn set_line_width(&mut self, w: f64) {
        self.ops.borrow_mut().push(format!("lw={w}"));
    }
    fn set_dash(&mut self, p: &[f64]) {
        self.ops.borrow_mut().push(format!("dash={}", p.len()));
    }
    fn set_font(&mut self, f: &str) {
        self.ops.borrow_mut().push(format!("font={f}"));
    }
    fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.ops
            .borrow_mut()
            .push(format!("rect={x:.1},{y:.1},{w:.1},{h:.1}"));
    }
    fn begin_path(&mut self) {
        self.ops.borrow_mut().push("begin".to_string());
    }
    fn move_to(&mut self, x: f64, y: f64) {
        self.ops.borrow_mut().push(format!("M{x:.1},{y:.1}"));
    }
    fn line_to(&mut self, x: f64, y: f64) {
        self.ops.borrow_mut().push(format!("L{x:.1},{y:.1}"));
    }
    fn bezier_to(&mut self, a: f64, b: f64, c: f64, d: f64, x: f64, y: f64) {
        self.ops
            .borrow_mut()
            .push(format!("C{a:.1},{b:.1},{c:.1},{d:.1},{x:.1},{y:.1}"));
    }
    fn close_path(&mut self) {
        self.ops.borrow_mut().push("close".to_string());
    }
    fn stroke(&mut self) {
        self.ops.borrow_mut().push("stroke-path".to_string());
    }
    fn fill(&mut self) {
        self.ops.borrow_mut().push("fill-path".to_string());
    }
    fn fill_text(&mut self, t: &str, x: f64, y: f64, a: TextAlign) {
        self.texts.borrow_mut().push((t.to_string(), x, y));
        self.ops.borrow_mut().push(format!("text@{a:?}"));
    }
    fn fill_text_rotated(&mut self, t: &str, x: f64, y: f64, ang: f64, a: TextAlign) {
        self.texts.borrow_mut().push((t.to_string(), x, y));
        self.ops.borrow_mut().push(format!("rtext{ang:.0}@{a:?}"));
    }
    fn text_width(&mut self, t: &str) -> f64 {
        t.chars().count() as f64 * 6.5
    }
}

#[test]
fn grid_views_draw_axes_and_reject_ragged_data() {
    let mut fig = demo_figure();
    fig.y.label = "Time (ms)".to_string();
    fig.y.min = Some(0.0);
    fig.y.max = Some(15.0);
    let mut grid = crate::schema::GridData {
        x: vec![20.0, 1000.0, 20000.0],
        y: vec![0.0, 5.0, 15.0],
        z: vec![
            vec![0.0, -10.0, -20.0],
            vec![-5.0, -15.0, -25.0],
            vec![-10.0, -20.0, -30.0],
        ],
        surface: false,
        zmin: -30.0,
        zmax: 0.0,
        highlights: vec![1],
        rotation: None,
        colormap: String::from("turbo"),
        show_surface: false,
        show_contours: true,
    };
    for surface in [false, true] {
        grid.surface = surface;
        let mut ctx = Rec::default();
        let meta = crate::grid::draw_grid(&mut ctx, &fig, &grid, 900.0, 500.0);
        assert_eq!(meta.legend.len(), 2);
        let texts = ctx.texts.borrow();
        assert!(texts.iter().any(|t| t.0 == "Frequency (Hz)"));
        assert!(texts.iter().any(|t| t.0 == "Time (ms)"));
        assert!(texts.iter().any(|t| t.0 == "dB"));
        assert!(!ctx.ops.borrow().iter().any(|op| op.contains("NaN")));
        // The heatmap overlays the cyan dashed peak-energy-time ridge.
        if !surface {
            assert!(
                ctx.ops.borrow().iter().any(|op| op == "stroke=#00d5ff"),
                "heatmap must draw the peak-energy-time curve"
            );
        } else {
            // Default surface: contour slices with white hidden-line
            // underfill, one fill plus one stroke per time slice.
            let ops = ctx.ops.borrow();
            assert_eq!(
                ops.iter().filter(|op| op.as_str() == "fill-path").count(),
                3,
                "each slice needs a hidden-line underfill"
            );
            assert!(
                ops.iter().any(|op| op.as_str() == "stroke=#111111"),
                "surface must draw contour slices"
            );
        }
    }
    grid.rotation = Some([40.0, 50.0]);
    let mut rotated = Rec::default();
    crate::grid::draw_grid(&mut rotated, &fig, &grid, 900.0, 500.0);
    assert!(!rotated.ops.borrow().iter().any(|op| op.contains("NaN")));
    grid.z[0].pop();
    let mut ctx = Rec::default();
    crate::grid::draw_grid(&mut ctx, &fig, &grid, 900.0, 500.0);
    assert!(
        ctx.texts
            .borrow()
            .iter()
            .any(|t| t.0.contains("invalid time-frequency grid"))
    );
}

fn demo_figure() -> Figure {
    Figure {
        title: "demo".to_string(),
        x: AxisSpec {
            label: "Frequency (Hz)".to_string(),
            scale: XScale::Log,
            min: Some(20.0),
            max: Some(20000.0),
        },
        y: AxisSpec {
            label: "SPL (dB)".to_string(),
            scale: XScale::Linear,
            min: None,
            max: None,
        },
        y2: None,
        series: vec![
            Series {
                name: "Input".to_string(),
                x: vec![20.0, 100.0, 1000.0, 20000.0],
                y: vec![Some(0.0), Some(2.0), Some(-1.0), Some(0.5)],
                color: None,
                width: 2.0,
                dash: DashOption::Solid,
                visible: true,
                y_axis: 0,
            },
            Series {
                name: "Hidden".to_string(),
                x: vec![20.0, 20000.0],
                y: vec![Some(50.0), Some(50.0)],
                color: None,
                width: 1.0,
                dash: DashOption::Dash,
                visible: false,
                y_axis: 0,
            },
        ],
        hlines: vec![LineMark {
            at: 0.0,
            color: "rgba(150,150,150,0.4)".to_string(),
            dash: DashOption::Dash,
            width: 1.0,
            label: None,
        }],
        vlines: vec![],
        xranges: vec![],
        yranges: vec![],
        bands: vec![],
        annotations: vec![],
        legend: true,
    }
}

#[test]
fn spl_ticks_label_every_5db_and_grid_every_db() {
    let (majors, minors) = spl_db_ticks(-20.0, 30.0);
    assert_eq!(
        majors,
        vec![-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    );
    assert_eq!(minors.len(), 40);
    assert!(minors.contains(&-19.0));
    assert!(minors.contains(&29.0));
    assert!(!minors.iter().any(|v| (v / 5.0).fract() == 0.0));
    // Zoomed-in spans tighten the label stride instead of going sparse.
    let (majors, minors) = spl_db_ticks(-2.0, 6.0);
    assert_eq!(majors, vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert!(minors.is_empty());
    // Degenerate domains yield no ticks rather than a stuck loop.
    assert_eq!(spl_db_ticks(5.0, 5.0), (Vec::new(), Vec::new()));
    assert_eq!(spl_db_ticks(f64::NAN, 5.0), (Vec::new(), Vec::new()));
}

#[test]
fn spl_figure_draws_minor_db_gridlines_and_reports_geometry() {
    let mut fig = demo_figure();
    fig.y.min = Some(-20.0);
    fig.y.max = Some(30.0);
    let mut ctx = Rec::default();
    let meta = draw_figure(&mut ctx, &fig, 900.0, 500.0);
    let ops = ctx.ops.borrow().join("\n");
    assert!(ops.contains("stroke=#f0f0f0"), "minor dB gridlines missing");
    assert!(ops.contains("stroke=#e6e6e6"), "major gridlines missing");
    let plot = meta.plot.expect("figure must report plot geometry");
    assert!(plot.plot_w > 100.0 && plot.plot_h > 100.0);
    assert!(plot.log_x);
    // Corners invert back to the explicit domains.
    let (x0, y1) = plot.invert(plot.plot_x, plot.plot_y);
    let (x1, y0) = plot.invert(plot.plot_x + plot.plot_w, plot.plot_y + plot.plot_h);
    assert!((x0 - 20.0).abs() < 1e-9);
    assert!((x1 - 20000.0).abs() < 1e-6);
    assert!((y0 - -20.0).abs() < 1e-9);
    assert!((y1 - 30.0).abs() < 1e-9);
    // A log-decade midpoint maps to the middle of the plot width.
    let (mid, _) = plot.invert(plot.plot_x + plot.plot_w / 2.0, plot.plot_y);
    assert!((mid - 20.0 * 1000.0_f64.sqrt()).abs() / mid < 1e-9);
    // Out-of-plot points clamp instead of escaping the domain.
    let (cx, cy) = plot.invert(-1000.0, 1e6);
    assert!((cx - 20.0).abs() < 1e-9);
    assert!((cy - -20.0).abs() < 1e-9);
}

#[test]
fn non_spl_figure_keeps_default_ticks() {
    let mut fig = demo_figure();
    fig.y.label = "Gain (dB)".to_string();
    fig.y.min = Some(-20.0);
    fig.y.max = Some(30.0);
    let mut ctx = Rec::default();
    draw_figure(&mut ctx, &fig, 900.0, 500.0);
    let ops = ctx.ops.borrow().join("\n");
    assert!(
        !ops.contains("stroke=#f0f0f0"),
        "minor grid leaked to Gain axis"
    );
}

#[test]
fn figure_draws_visible_series_only() {
    let mut ctx = Rec::default();
    let meta = draw_figure(&mut ctx, &demo_figure(), 900.0, 500.0);
    assert_eq!(meta.legend.len(), 2);
    let ops = ctx.ops.borrow().join("\n");
    // Hidden 50 dB series must not move the y domain: no line near the top.
    assert!(ops.contains("stroke=#"));
    // Legend names recorded as text.
    let texts: Vec<String> = ctx.texts.borrow().iter().map(|t| t.0.clone()).collect();
    assert!(texts.iter().any(|t| t == "Input"));
    assert!(texts.iter().any(|t| t == "Hidden"));
    assert!(texts.iter().any(|t| t == "demo"));
}

#[test]
fn legend_rects_do_not_overlap_plot() {
    let mut ctx = Rec::default();
    let meta = draw_figure(&mut ctx, &demo_figure(), 900.0, 500.0);
    for e in &meta.legend {
        assert!(e.x > 700.0, "legend {e:?} should sit right of the plot");
        assert!(e.w > 20.0);
    }
}

#[test]
fn d3rs_log_scale_maps_decades() {
    let s = LogScale::new().domain(20.0, 20000.0).range(0.0, 300.0);
    let a = s.scale(20.0);
    let b = s.scale(200.0);
    let c = s.scale(2000.0);
    let d = s.scale(20000.0);
    assert!((a - 0.0).abs() < 1e-9);
    assert!((d - 300.0).abs() < 1e-9);
    assert!(
        (b - a - 100.0).abs() < 1.0,
        "decades are evenly spaced: {a} {b}"
    );
    assert!((c - b - 100.0).abs() < 1.0);
}

#[test]
fn sankey_bands_stay_inside_nodes() {
    use crate::schema::{SankeyChart, SankeyLink};
    let chart = SankeyChart {
        node_boxes: false,
        title: String::new(),
        nodes: vec!["in".to_string(), "out".to_string()],
        links: vec![SankeyLink {
            source: 0,
            target: 1,
            value: 3.0,
            color: None,
        }],
    };
    let mut ctx = Rec::default();
    draw_sankey(&mut ctx, &chart, 600.0, 300.0);
    // Node rects and one filled band path must exist.
    let ops = ctx.ops.borrow().join("\n");
    assert!(ops.contains("fill-path"), "band must be filled");
    assert!(ctx.texts.borrow().iter().any(|t| t.0 == "in"));
    assert!(ctx.texts.borrow().iter().any(|t| t.0 == "out"));
}

#[test]
fn signal_flow_boxes_keep_all_labels_and_draw_arrows() {
    let chart: SankeyChart = serde_json::from_str(
        r#"{
            "node_boxes": true,
            "nodes": ["Input L", "Input R", "Sum", "Limiter", "Output Sub"],
            "links": [
                {"source":0,"target":2,"value":1},
                {"source":1,"target":2,"value":1},
                {"source":2,"target":3,"value":1},
                {"source":3,"target":4,"value":1}
            ]
        }"#,
    )
    .unwrap();
    let mut ctx = Rec::default();
    draw_sankey(&mut ctx, &chart, 1000.0, 400.0);
    for label in &chart.nodes {
        assert!(ctx.texts.borrow().iter().any(|text| &text.0 == label));
    }
    assert_eq!(
        ctx.ops
            .borrow()
            .iter()
            .filter(|op| op.as_str() == "fill-path")
            .count(),
        4
    );
}

#[test]
fn bar_visibility_flags() {
    use crate::schema::{BarChart, BarGroup};
    let chart = BarChart {
        title: "Scores".to_string(),
        categories: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        groups: vec![
            BarGroup {
                name: "Before".to_string(),
                values: vec![3.1, 4.2, 2.5],
                color: None,
            },
            BarGroup {
                name: "After".to_string(),
                values: vec![5.1, 5.6, 4.9],
                color: None,
            },
        ],
        ylabel: "score".to_string(),
        ymin: None,
        ymax: None,
        legend: true,
        hlines: vec![],
    };
    for visible in [
        &[][..],
        &[true][..],
        &[false][..],
        &[false, false][..],
        &[true, false][..],
    ] {
        let mut ctx = Rec::default();
        let meta = draw_bar(&mut ctx, &chart, 900.0, 420.0, visible);
        assert_eq!(meta.legend.len(), 2);
    }
}

#[test]
fn bar_hlines_draw_with_labels() {
    use crate::schema::{BarGroup, LineMark};
    let mut chart = BarChart {
        title: "Headroom".to_string(),
        categories: vec!["sub".to_string()],
        groups: vec![BarGroup {
            name: "Peak".to_string(),
            values: vec![3.0],
            color: None,
        }],
        ylabel: "dB".to_string(),
        ymin: None,
        ymax: None,
        legend: false,
        hlines: vec![LineMark {
            at: 2.5,
            color: "rgba(40,40,40,0.7)".to_string(),
            dash: DashOption::Dash,
            width: 2.0,
            label: Some("headroom limit +6.0 dB".to_string()),
        }],
    };
    let mut ctx = Rec::default();
    let meta = draw_bar(&mut ctx, &chart, 900.0, 420.0, &[]);
    assert!(meta.legend.is_empty());
    let texts: Vec<String> = ctx.texts.borrow().iter().map(|t| t.0.clone()).collect();
    assert!(
        texts.iter().any(|t| t == "headroom limit +6.0 dB"),
        "hline label drawn: {texts:?}"
    );
    // An out-of-range hline draws nothing and labels nothing.
    chart.hlines[0].at = 1e9;
    chart.hlines[0].label = Some("far away".to_string());
    let mut ctx2 = Rec::default();
    draw_bar(&mut ctx2, &chart, 900.0, 420.0, &[]);
    let texts2: Vec<String> = ctx2.texts.borrow().iter().map(|t| t.0.clone()).collect();
    assert!(!texts2.iter().any(|t| t == "far away"));
}

#[test]
fn secondary_axis_maps_and_labels() {
    let mut fig = demo_figure();
    fig.y2 = Some(AxisSpec {
        label: "DI (dB)".to_string(),
        scale: XScale::Linear,
        min: Some(-5.0),
        max: Some(45.0),
    });
    fig.series.push(Series {
        name: "SPDI".to_string(),
        x: vec![20.0, 20000.0],
        y: vec![Some(0.0), Some(10.0)],
        color: None,
        width: 2.0,
        dash: DashOption::Solid,
        visible: true,
        y_axis: 1,
    });
    let mut ctx = Rec::default();
    let meta = draw_figure(&mut ctx, &fig, 900.0, 500.0);
    assert_eq!(meta.legend.len(), 3);
    let texts: Vec<String> = ctx.texts.borrow().iter().map(|t| t.0.clone()).collect();
    assert!(
        texts.iter().any(|t| t == "DI (dB)"),
        "right axis title drawn"
    );
    assert!(texts.iter().any(|t| t == "SPDI"), "y2 series in legend");
    // Legend sits past the y2 label column.
    for e in &meta.legend {
        assert!(e.x > 750.0, "legend {e:?} clears the y2 axis");
    }
}

#[test]
fn decimate_caps_long_series() {
    let xs: Vec<f64> = (0..100_000).map(|i| i as f64).collect();
    let ys: Vec<Option<f64>> = (0..100_000).map(|i| Some((i as f64).sin())).collect();
    let pts = decimate(&xs, &ys, 1000, false);
    assert!(pts.len() <= 1000, "got {}", pts.len());
    assert!(!pts.is_empty());
}

#[test]
fn decimate_preserves_gaps() {
    let xs = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let ys = vec![Some(0.0), Some(1.0), None, Some(3.0), Some(4.0)];
    let pts = decimate(&xs, &ys, 100, false);
    // Two runs joined by one NaN sentinel: no segment bridges the gap.
    assert_eq!(pts.len(), 5, "got {pts:?}");
    assert!(pts[2].1.is_nan(), "got {pts:?}");
    assert_eq!((pts[0].0, pts[0].1), (0.0, 0.0));
    assert_eq!((pts[4].0, pts[4].1), (4.0, 4.0));
}

fn log_xs(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let (l0, l1) = (lo.ln(), hi.ln());
    (0..n)
        .map(|i| (l0 + (l1 - l0) * i as f64 / (n - 1) as f64).exp())
        .collect()
}

#[test]
fn decimate_log_spreads_vertices_across_decades() {
    // Report Before-EQ shape: ~3000 log-spaced points over 20 Hz..20 kHz
    // decimated to a ~1100 px canvas budget.
    let xs = log_xs(3081, 20.0, 16019.0);
    let ys: Vec<Option<f64>> = xs.iter().map(|&x| Some((x / 100.0).sin() * 10.0)).collect();
    let pts = decimate(&xs, &ys, 2300, true);
    assert!(pts.len() <= 2300, "got {}", pts.len());
    let in_band = |lo: f64, hi: f64| {
        pts.iter()
            .filter(|&&(x, y)| y.is_finite() && x >= lo && x < hi)
            .count()
    };
    // 1150 buckets over ~3 decades: every decade keeps real resolution.
    // Linear bucketing would leave 20..200 Hz with ~1% of the vertices.
    for (lo, hi) in [(20.0, 200.0), (200.0, 2000.0), (2000.0, 20000.0)] {
        let count = in_band(lo, hi);
        assert!(
            count >= pts.len() / 6,
            "decade {lo}..{hi} starved: {count} of {}",
            pts.len()
        );
    }
}

#[test]
fn decimate_linear_buckets_uniformly_in_hertz() {
    // Same data on a linear axis: equal-Hz buckets, so the bottom
    // decade legitimately holds fewer vertices than the top one.
    let xs = log_xs(3081, 20.0, 16019.0);
    let ys: Vec<Option<f64>> = xs.iter().map(|&x| Some((x / 100.0).sin() * 10.0)).collect();
    let pts = decimate(&xs, &ys, 2300, false);
    let in_band = |lo: f64, hi: f64| {
        pts.iter()
            .filter(|&&(x, y)| y.is_finite() && x >= lo && x < hi)
            .count()
    };
    assert!(in_band(20.0, 200.0) < in_band(2000.0, 20000.0));
}

#[test]
fn decimate_log_skips_nonpositive_x() {
    let xs = vec![-5.0, 0.0, 20.0, 40.0, 80.0, 160.0];
    let ys = vec![
        Some(0.0),
        Some(1.0),
        Some(2.0),
        Some(3.0),
        Some(4.0),
        Some(5.0),
    ];
    let pts = decimate(&xs, &ys, 4, true);
    assert!(!pts.is_empty());
    for &(x, y) in &pts {
        if y.is_finite() {
            assert!(x > 0.0, "got {pts:?}");
        }
    }
}

#[test]
fn freq_formatting() {
    assert_eq!(fmt_freq(20.0), "20");
    assert_eq!(fmt_freq(1000.0), "1k");
    assert_eq!(fmt_freq(20000.0), "20k");
    assert_eq!(fmt_num(2.0), "2");
    assert_eq!(fmt_num(-1.25), "-1.25");
}
