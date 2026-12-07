//! Shared figure-drawing core.
//!
//! Layout math uses gpui-toolkit `d3rs` scales (`LogScale`/`LinearScale`),
//! renderer-independent [`AxisLayout`](d3rs::axis::AxisLayout) geometry, the
//! `d3rs` Sankey layout, and the `d3rs` category10 palette. The [`Ctx`] trait
//! abstracts the 2D backend: a Canvas 2D implementation ships in the
//! `autoeq-report-wasm-shell` crate, a recording implementation drives
//! native unit tests.


use crate::schema::{BarChart, Figure, SankeyChart, XScale};
use d3rs::axis::{AxisConfig, AxisLayout};
use d3rs::sankey::{SankeyLayout, SankeyLinkInput};
use d3rs::scale::{LinearScale, LogScale, Scale};

#[path = "draw/consts.rs"]
mod consts;
#[path = "draw/ctx.rs"]
mod ctx;
#[path = "draw/fmt.rs"]
mod fmt;
#[path = "draw/log.rs"]
mod log;
#[path = "draw/helpers.rs"]
mod helpers;
#[path = "draw/plot_geometry.rs"]
mod plot_geometry;
#[cfg(test)]
#[path = "draw/tests.rs"]
mod tests;
#[path = "draw/types.rs"]
mod types;

pub(crate) use consts::*;
pub use ctx::*;
pub use fmt::*;
pub(crate) use log::*;
pub use helpers::*;
pub use plot_geometry::*;
pub use types::*;

use consts::AXIS;
use consts::FONT;
use consts::FONT_AXIS;
use consts::FONT_SMALL;
use consts::FONT_TITLE;
use consts::GRID;
use consts::GRID_MINOR;
use consts::INK;
use consts::INK_FAINT;
use ctx::truncate_label;
use log::log_domain;
use helpers::domain;
use helpers::extent;
use helpers::extent_opt;
use helpers::mark_dash;
use helpers::on_y2;
use types::Pad;

/// Draw one Cartesian line figure; returns legend geometry.
pub fn draw_figure(ctx: &mut impl Ctx, fig: &Figure, w: f64, h: f64) -> DrawMeta {
    ctx.set_fill("#ffffff");
    ctx.fill_rect(0.0, 0.0, w, h);

    let visible: Vec<bool> = fig.series.iter().map(|s| s.visible).collect();

    // Legend column width from the longest visible name.
    ctx.set_font(FONT);
    let mut legend_w: f64 = 0.0;
    if fig.legend && !fig.series.is_empty() {
        for s in &fig.series {
            legend_w = legend_w.max(ctx.text_width(&s.name));
        }
        legend_w = (legend_w + 30.0).clamp(60.0, 240.0);
    }
    // A secondary y axis needs label room on the right.
    let y2_active = fig.y2.is_some() && fig.series.iter().any(|s| s.visible && s.y_axis == 1);
    let mut right = 14.0;
    if y2_active {
        right += 56.0;
    }
    if fig.legend && !fig.series.is_empty() {
        right += legend_w + 18.0;
    }
    let pad = Pad {
        left: 66.0,
        right,
        top: if fig.title.is_empty() { 12.0 } else { 32.0 },
        bottom: 52.0,
    };
    let plot_x = pad.left;
    let plot_y = pad.top;
    let plot_w = (w - pad.left - pad.right).max(40.0);
    let plot_h = (h - pad.top - pad.bottom).max(40.0);

    // Title.
    if !fig.title.is_empty() {
        ctx.set_fill(INK);
        ctx.set_font(FONT_TITLE);
        ctx.fill_text(&fig.title, plot_x, 20.0, TextAlign::Left);
    }

    // X domain (log axes need strictly positive values).
    let log_x = fig.x.scale == XScale::Log;
    let x_auto = extent(&fig.series, &visible, |s| Some(&s.x[..]));
    let mut x_auto = x_auto;
    if log_x {
        // Restrict the auto extent to positive samples.
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (s, &v) in fig.series.iter().zip(visible.iter()) {
            if !v {
                continue;
            }
            for &x in &s.x {
                if x > 0.0 && x.is_finite() {
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
        }
        x_auto = if lo <= hi { Some((lo, hi)) } else { None };
    }
    let (x_lo, x_hi) = if log_x {
        log_domain(x_auto, fig.x.min, fig.x.max)
    } else {
        domain(x_auto, fig.x.min, fig.x.max)
    };

    let y_auto = extent_opt(&fig.series, &visible, |s| {
        if on_y2(s) && y2_active {
            None
        } else {
            Some(&s.y[..])
        }
    });
    let (y_lo, y_hi) = domain(y_auto, fig.y.min, fig.y.max);
    let y2_dom = if y2_active {
        let spec = fig.y2.as_ref();
        let auto = extent_opt(&fig.series, &visible, |s| {
            if on_y2(s) { Some(&s.y[..]) } else { None }
        });
        Some(domain(
            auto,
            spec.and_then(|s| s.min),
            spec.and_then(|s| s.max),
        ))
    } else {
        None
    };

    // Scales from d3rs.
    enum XMap {
        Log(LogScale),
        Linear(LinearScale),
    }
    let xmap = if log_x {
        XMap::Log(
            LogScale::new()
                .domain(x_lo.max(f64::MIN_POSITIVE), x_hi)
                .range(plot_x, plot_x + plot_w),
        )
    } else {
        XMap::Linear(
            LinearScale::new()
                .domain(x_lo, x_hi)
                .range(plot_x, plot_x + plot_w),
        )
    };
    let x_of = |x: f64| -> f64 {
        match &xmap {
            XMap::Log(s) => s.scale(x.max(f64::MIN_POSITIVE)),
            XMap::Linear(s) => s.scale(x),
        }
    };
    let yscale = LinearScale::new()
        .domain(y_lo, y_hi)
        .range(plot_y + plot_h, plot_y);
    let y_of = |y: f64| yscale.scale(y);
    let y2scale = y2_dom.map(|(lo, hi)| {
        LinearScale::new()
            .domain(lo, hi)
            .range(plot_y + plot_h, plot_y)
    });
    let y2_of = |y: f64| match &y2scale {
        Some(s) => s.scale(y),
        None => y_of(y),
    };

    // Shaded x-ranges under everything.
    for r in &fig.xranges {
        let a = x_of(r.x0).clamp(plot_x, plot_x + plot_w);
        let b = x_of(r.x1).clamp(plot_x, plot_x + plot_w);
        if b > a {
            ctx.set_fill(&r.color);
            ctx.fill_rect(a, plot_y, b - a, plot_h);
        }
    }

    // Shaded y-ranges (e.g. horizontal JND corridors) under the series.
    for r in &fig.yranges {
        let a = y_of(r.y0).clamp(plot_y, plot_y + plot_h);
        let b = y_of(r.y1).clamp(plot_y, plot_y + plot_h);
        let top = a.min(b);
        let height = (a - b).abs();
        if height > 0.0 {
            ctx.set_fill(&r.color);
            ctx.fill_rect(plot_x, top, plot_w, height);
        }
    }

    // Shaded frequency/time envelope ribbons (`BandSeries`) under the series.
    for band in &fig.bands {
        let n = band.x.len().min(band.y_low.len()).min(band.y_high.len());
        if n < 2 {
            continue;
        }
        let map_y = |v: f64| -> f64 {
            let py = if band.y_axis == 1 { y2_of(v) } else { y_of(v) };
            py.clamp(plot_y, plot_y + plot_h)
        };
        let mut seg_start = 0usize;
        while seg_start < n {
            while seg_start < n
                && (band.y_low[seg_start].is_none()
                    || band.y_high[seg_start].is_none()
                    || !band.x[seg_start].is_finite()
                    || (log_x && band.x[seg_start] <= 0.0))
            {
                seg_start += 1;
            }
            let mut seg_end = seg_start;
            while seg_end < n
                && band.y_low[seg_end].is_some()
                && band.y_high[seg_end].is_some()
                && band.x[seg_end].is_finite()
                && (!log_x || band.x[seg_end] > 0.0)
            {
                seg_end += 1;
            }
            if seg_end - seg_start >= 2 {
                ctx.set_fill(&band.fill_color);
                ctx.begin_path();
                let x0 = x_of(band.x[seg_start]).clamp(plot_x, plot_x + plot_w);
                ctx.move_to(x0, map_y(band.y_high[seg_start].unwrap()));
                for idx in (seg_start + 1)..seg_end {
                    let px = x_of(band.x[idx]).clamp(plot_x, plot_x + plot_w);
                    ctx.line_to(px, map_y(band.y_high[idx].unwrap()));
                }
                for idx in (seg_start..seg_end).rev() {
                    let px = x_of(band.x[idx]).clamp(plot_x, plot_x + plot_w);
                    ctx.line_to(px, map_y(band.y_low[idx].unwrap()));
                }
                ctx.close_path();
                ctx.fill();

                if let Some(stroke) = &band.stroke_color {
                    ctx.set_stroke(stroke);
                    ctx.set_line_width(1.0);
                    ctx.set_dash(&[4.0, 3.0]);
                    ctx.begin_path();
                    ctx.move_to(x0, map_y(band.y_high[seg_start].unwrap()));
                    for idx in (seg_start + 1)..seg_end {
                        let px = x_of(band.x[idx]).clamp(plot_x, plot_x + plot_w);
                        ctx.line_to(px, map_y(band.y_high[idx].unwrap()));
                    }
                    ctx.stroke();
                    ctx.begin_path();
                    ctx.move_to(x0, map_y(band.y_low[seg_start].unwrap()));
                    for idx in (seg_start + 1)..seg_end {
                        let px = x_of(band.x[idx]).clamp(plot_x, plot_x + plot_w);
                        ctx.line_to(px, map_y(band.y_low[idx].unwrap()));
                    }
                    ctx.stroke();
                    ctx.set_dash(&[]);
                }
            }
            seg_start = seg_end + 1;
        }
    }

    // Axes via d3rs renderer-independent layout.
    let x_formatter: fn(f64) -> String = if log_x { fmt_log_grid } else { fmt_num };
    let mut x_cfg = AxisConfig::bottom()
        .with_ticks(10)
        .with_tick_size(5.0)
        .with_formatter(x_formatter)
        .with_title(fig.x.label.clone());
    if log_x {
        x_cfg = x_cfg.with_tick_values(log_grid_ticks(x_lo, x_hi));
    }
    let x_layout = match &xmap {
        XMap::Log(s) => AxisLayout::from_scale(s, &x_cfg, plot_w as f32),
        XMap::Linear(s) => AxisLayout::from_scale(s, &x_cfg, plot_w as f32),
    };
    let mut y_cfg = AxisConfig::left()
        .with_ticks(6)
        .with_tick_size(5.0)
        .with_formatter(fmt_num)
        .with_title(fig.y.label.clone());
    if fig.y.label == SPL_DB_LABEL {
        let (majors, minors) = spl_db_ticks(y_lo, y_hi);
        y_cfg = y_cfg
            .with_tick_values(majors)
            .with_minor_tick_values(minors);
    }
    let y_layout = AxisLayout::from_scale(&yscale, &y_cfg, plot_h as f32);
    draw_axis_layout(ctx, &x_layout, plot_y + plot_h, plot_h, true, false);
    draw_axis_layout(ctx, &y_layout, plot_x, plot_w, false, false);
    if let (Some(spec), Some(scale)) = (fig.y2.as_ref(), y2scale.as_ref()) {
        let y2_cfg = AxisConfig::right()
            .with_ticks(5)
            .with_tick_size(5.0)
            .with_formatter(fmt_num)
            .with_title(spec.label.clone());
        let y2_layout = AxisLayout::from_scale(scale, &y2_cfg, plot_h as f32);
        draw_axis_layout(ctx, &y2_layout, plot_x + plot_w, plot_w, false, true);
    }

    // Reference lines.
    ctx.set_font(FONT_SMALL);
    for m in &fig.hlines {
        let y = y_of(m.at);
        if y < plot_y - 1.0 || y > plot_y + plot_h + 1.0 {
            continue;
        }
        ctx.set_stroke(&m.color);
        ctx.set_line_width(m.width as f64);
        ctx.set_dash(mark_dash(m.dash));
        ctx.begin_path();
        ctx.move_to(plot_x, y);
        ctx.line_to(plot_x + plot_w, y);
        ctx.stroke();
        if let Some(label) = m.label.as_ref() {
            ctx.set_fill(INK);
            ctx.fill_text(label, plot_x + plot_w - 4.0, y - 4.0, TextAlign::Right);
        }
    }
    ctx.set_dash(&[]);
    for m in &fig.vlines {
        let x = x_of(m.at);
        if x < plot_x - 1.0 || x > plot_x + plot_w + 1.0 {
            continue;
        }
        ctx.set_stroke(&m.color);
        ctx.set_line_width(m.width as f64);
        ctx.set_dash(mark_dash(m.dash));
        ctx.begin_path();
        ctx.move_to(x, plot_y);
        ctx.line_to(x, plot_y + plot_h);
        ctx.stroke();
    }
    ctx.set_dash(&[]);

    // Series polylines (decimated to ~2 px buckets).
    let max_pts = (plot_w as usize).saturating_mul(2).max(256);
    for (i, s) in fig.series.iter().enumerate() {
        if !visible[i] {
            continue;
        }
        let color = s.color.clone().unwrap_or_else(|| default_color(i));
        let pts = decimate(&s.x, &s.y, max_pts, log_x);
        ctx.set_stroke(&color);
        ctx.set_line_width(s.width as f64);
        ctx.set_dash(s.dash.pattern());
        ctx.begin_path();
        let mut pen = false;
        for (x, y) in pts {
            let xx = if log_x { x.max(f64::MIN_POSITIVE) } else { x };
            if !xx.is_finite() || !y.is_finite() {
                pen = false;
                continue;
            }
            let px = x_of(xx);
            let py = if on_y2(s) && y2scale.is_some() {
                y2_of(y)
            } else {
                y_of(y)
            };
            if !px.is_finite() || !py.is_finite() {
                pen = false;
                continue;
            }
            if pen {
                ctx.line_to(px, py);
            } else {
                ctx.move_to(px, py);
                pen = true;
            }
        }
        ctx.stroke();
    }
    ctx.set_dash(&[]);

    // Annotations.
    ctx.set_fill(INK);
    ctx.set_font(FONT_SMALL);
    for a in &fig.annotations {
        ctx.fill_text(&a.text, x_of(a.x), y_of(a.y) - 4.0, TextAlign::Center);
    }

    // Legend column (right of the plot area, past any y2 labels).
    let mut meta = DrawMeta {
        plot: Some(PlotGeometry {
            plot_x,
            plot_y,
            plot_w,
            plot_h,
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            log_x,
        }),
        secondary_y: y2_dom.map(|(low, high)| [low, high]),
        ..DrawMeta::default()
    };
    if fig.legend && !fig.series.is_empty() {
        let lx = plot_x + plot_w + 10.0 + if y2_active { 56.0 } else { 0.0 };
        let mut ly = plot_y + 2.0;
        ctx.set_font(FONT_SMALL);
        for (i, s) in fig.series.iter().enumerate() {
            let color = s.color.clone().unwrap_or_else(|| default_color(i));
            let row_h = 18.0;
            if ly + row_h > plot_y + plot_h {
                break;
            }
            if visible[i] {
                ctx.set_fill(&color);
            } else {
                ctx.set_fill("#bbbbbb");
            }
            ctx.fill_rect(lx, ly + 4.0, 16.0, 3.0);
            ctx.set_fill(if visible[i] { INK } else { INK_FAINT });
            ctx.fill_text(&s.name, lx + 21.0, ly + 13.0, TextAlign::Left);
            meta.legend.push(LegendEntry {
                series: i,
                x: lx,
                y: ly,
                w: legend_w,
                h: row_h,
            });
            ly += row_h;
        }
    }
    meta
}

/// Draw d3rs axis geometry.
///
/// d3rs axis coordinates are absolute canvas px along the axis (because the
/// scale range is set in canvas px) and relative to the axis line across it.
/// `cross` is the axis-line position (canvas y for a bottom axis, canvas x
/// for a left axis); `plot_len` is the plot-area length along the axis and
/// is only used for gridlines.
pub(crate) fn draw_axis_layout(
    ctx: &mut impl Ctx,
    layout: &AxisLayout,
    cross: f64,
    plot_len: f64,
    horizontal: bool,
    mirror: bool,
) {
    // Gridlines through the major tick positions (primary axes only).
    if !mirror {
        ctx.set_stroke(GRID);
        ctx.set_line_width(1.0);
        ctx.begin_path();
        for t in &layout.major_ticks {
            if horizontal {
                ctx.move_to(t.position, cross);
                ctx.line_to(t.position, cross - plot_len);
            } else {
                ctx.move_to(cross, t.position);
                ctx.line_to(cross + plot_len, t.position);
            }
        }
        ctx.stroke();
        // Minor gridlines (e.g. the 1 dB SPL horizontals) stay lighter so
        // the labeled majors keep the visual hierarchy. Only axes that set
        // explicit minor tick values are affected.
        if !layout.minor_ticks.is_empty() {
            ctx.set_stroke(GRID_MINOR);
            ctx.set_line_width(1.0);
            ctx.begin_path();
            for t in &layout.minor_ticks {
                if horizontal {
                    ctx.move_to(t.position, cross);
                    ctx.line_to(t.position, cross - plot_len);
                } else {
                    ctx.move_to(cross, t.position);
                    ctx.line_to(cross + plot_len, t.position);
                }
            }
            ctx.stroke();
        }
    }
    // Tick marks (relative to the axis line).
    ctx.set_stroke(AXIS);
    ctx.set_line_width(1.0);
    ctx.begin_path();
    for t in layout.all_ticks() {
        if horizontal {
            ctx.move_to(t.position, cross + t.line.start.y as f64);
            ctx.line_to(t.position, cross + t.line.end.y as f64);
        } else {
            ctx.move_to(cross + t.line.start.x as f64, t.position);
            ctx.line_to(cross + t.line.end.x as f64, t.position);
        }
    }
    ctx.stroke();
    // Domain line.
    if let Some(d) = &layout.domain_line {
        ctx.set_stroke(AXIS);
        ctx.set_line_width(1.5);
        ctx.begin_path();
        if horizontal {
            ctx.move_to(d.start.x as f64, cross);
            ctx.line_to(d.end.x as f64, cross);
        } else {
            ctx.move_to(cross, d.start.y as f64);
            ctx.line_to(cross, d.end.y as f64);
        }
        ctx.stroke();
    }
    // Tick labels.
    ctx.set_fill(INK);
    ctx.set_font(FONT_AXIS);
    for t in layout.all_ticks() {
        let Some(label) = t.label.as_ref() else {
            continue;
        };
        if label.is_empty() {
            continue;
        }
        let Some(p) = t.label_position else { continue };
        if t.is_minor {
            continue;
        }
        if horizontal {
            ctx.fill_text(label, p.x as f64, cross + p.y as f64, TextAlign::Center);
        } else if mirror {
            ctx.fill_text(label, cross + p.x as f64, t.position + 5.0, TextAlign::Left);
        } else {
            // Nudge up half a line for optical centering on the tick.
            ctx.fill_text(
                label,
                cross + p.x as f64,
                t.position + 5.0,
                TextAlign::Right,
            );
        }
    }
    // Axis title.
    if let Some(title) = &layout.title {
        ctx.set_fill(INK_FAINT);
        ctx.set_font(FONT_AXIS);
        if horizontal {
            ctx.fill_text(
                &title.text,
                title.position.x as f64,
                cross + title.position.y as f64,
                TextAlign::Center,
            );
        } else {
            ctx.fill_text_rotated(
                &title.text,
                cross + title.position.x as f64,
                title.position.y as f64,
                title.angle_degrees as f64,
                TextAlign::Center,
            );
        }
    }
}

/// Draw one grouped bar chart; returns legend geometry.
pub fn draw_bar(
    ctx: &mut impl Ctx,
    chart: &BarChart,
    w: f64,
    h: f64,
    visible: &[bool],
) -> DrawMeta {
    ctx.set_fill("#ffffff");
    ctx.fill_rect(0.0, 0.0, w, h);

    ctx.set_font(FONT);
    let mut legend_w: f64 = 0.0;
    if chart.legend && !chart.groups.is_empty() {
        for g in &chart.groups {
            legend_w = legend_w.max(ctx.text_width(&g.name));
        }
        legend_w = (legend_w + 30.0).clamp(60.0, 240.0);
    }
    let pad = Pad {
        left: 66.0,
        right: if chart.legend && !chart.groups.is_empty() {
            legend_w + 18.0
        } else {
            14.0
        },
        top: if chart.title.is_empty() { 12.0 } else { 32.0 },
        bottom: 52.0,
    };
    let plot_x = pad.left;
    let plot_y = pad.top;
    let plot_w = (w - pad.left - pad.right).max(40.0);
    let plot_h = (h - pad.top - pad.bottom).max(40.0);

    if !chart.title.is_empty() {
        ctx.set_fill(INK);
        ctx.set_font(FONT_TITLE);
        ctx.fill_text(&chart.title, plot_x, 20.0, TextAlign::Left);
    }

    let n_cat = chart.categories.len().max(1);
    let groups: Vec<(usize, &crate::schema::BarGroup)> = chart
        .groups
        .iter()
        .enumerate()
        .filter(|(i, _)| visible.get(*i).copied().unwrap_or(true))
        .collect();
    let n_g = groups.len().max(1);

    let mut lo = 0.0f64;
    let mut hi = 0.0f64;
    for (_, g) in &groups {
        for &v in &g.values {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if chart.ymin.is_none() {
        lo = lo.min(0.0);
    }
    if chart.ymax.is_none() {
        hi = hi.max(0.0);
    }
    let (y_lo, y_hi) = domain(Some((lo, hi)), chart.ymin, chart.ymax);
    let yscale = LinearScale::new()
        .domain(y_lo, y_hi)
        .range(plot_y + plot_h, plot_y);
    let y_of = |y: f64| yscale.scale(y);

    let y_cfg = AxisConfig::left()
        .with_ticks(6)
        .with_tick_size(5.0)
        .with_formatter(fmt_num)
        .with_title(chart.ylabel.clone());
    let y_layout = AxisLayout::from_scale(&yscale, &y_cfg, plot_h as f32);
    draw_axis_layout(ctx, &y_layout, plot_x, plot_w, false, false);

    // Zero line when inside the domain.
    let yz = y_of(0.0);
    if yz >= plot_y && yz <= plot_y + plot_h {
        ctx.set_stroke(AXIS);
        ctx.set_line_width(1.0);
        ctx.begin_path();
        ctx.move_to(plot_x, yz);
        ctx.line_to(plot_x + plot_w, yz);
        ctx.stroke();
    }

    // Reference lines (e.g. headroom limits).
    ctx.set_font(FONT_SMALL);
    for m in &chart.hlines {
        let y = y_of(m.at);
        if y < plot_y - 1.0 || y > plot_y + plot_h + 1.0 {
            continue;
        }
        ctx.set_stroke(&m.color);
        ctx.set_line_width(m.width as f64);
        ctx.set_dash(mark_dash(m.dash));
        ctx.begin_path();
        ctx.move_to(plot_x, y);
        ctx.line_to(plot_x + plot_w, y);
        ctx.stroke();
        if let Some(label) = m.label.as_ref() {
            ctx.set_fill(INK);
            ctx.fill_text(label, plot_x + plot_w - 4.0, y - 4.0, TextAlign::Right);
        }
    }
    ctx.set_dash(&[]);

    let slot = plot_w / n_cat as f64;
    let bar_w = (slot * 0.72 / n_g as f64).max(2.0);
    for (ci, cat) in chart.categories.iter().enumerate() {
        let cx = plot_x + (ci as f64 + 0.5) * slot;
        let total = bar_w * n_g as f64;
        for (gi, (idx, g)) in groups.iter().enumerate() {
            let v = g.values.get(ci).copied().unwrap_or(0.0);
            if !v.is_finite() {
                continue;
            }
            let color = g.color.clone().unwrap_or_else(|| default_color(*idx));
            let bx = cx - total / 2.0 + gi as f64 * bar_w;
            let top = y_of(v.max(y_lo).min(y_hi));
            let base = y_of(0.0f64.max(y_lo).min(y_hi));
            let (y0, hh) = if top <= base {
                (top, base - top)
            } else {
                (base, top - base)
            };
            ctx.set_fill(&color);
            ctx.fill_rect(bx + 1.0, y0, (bar_w - 2.0).max(1.0), hh.max(1.0));
        }
        // Category label.
        ctx.set_fill(INK);
        ctx.set_font(FONT_AXIS);
        let label = truncate_label(cat, ctx, slot - 6.0);
        ctx.fill_text(&label, cx, plot_y + plot_h + 18.0, TextAlign::Center);
    }

    // Legend column.
    let mut meta = DrawMeta::default();
    if chart.legend && !chart.groups.is_empty() {
        let lx = plot_x + plot_w + 10.0;
        let mut ly = plot_y + 2.0;
        ctx.set_font(FONT_SMALL);
        for (i, g) in chart.groups.iter().enumerate() {
            let row_h = 18.0;
            if ly + row_h > plot_y + plot_h {
                break;
            }
            let on = visible.get(i).copied().unwrap_or(true);
            let color = g.color.clone().unwrap_or_else(|| default_color(i));
            ctx.set_fill(if on { color.as_str() } else { "#bbbbbb" });
            ctx.fill_rect(lx, ly + 4.0, 14.0, 10.0);
            ctx.set_fill(if on { INK } else { INK_FAINT });
            ctx.fill_text(&g.name, lx + 19.0, ly + 13.0, TextAlign::Left);
            meta.legend.push(LegendEntry {
                series: i,
                x: lx,
                y: ly,
                w: legend_w,
                h: row_h,
            });
            ly += row_h;
        }
    }
    meta
}

/// Draw one Sankey flow diagram (no legend; uses the d3rs Sankey layout).
pub fn draw_sankey(ctx: &mut impl Ctx, chart: &SankeyChart, w: f64, h: f64) {
    ctx.set_fill("#ffffff");
    ctx.fill_rect(0.0, 0.0, w, h);

    let top = if chart.title.is_empty() { 8.0 } else { 30.0 };
    if !chart.title.is_empty() {
        ctx.set_fill(INK);
        ctx.set_font(FONT_TITLE);
        ctx.fill_text(&chart.title, 12.0, 20.0, TextAlign::Left);
    }
    let area_w = (w - 24.0).max(60.0);
    let area_h = (h - top - 12.0).max(60.0);

    let inputs: Vec<SankeyLinkInput> = chart
        .links
        .iter()
        .filter_map(|l| {
            let s = chart.nodes.get(l.source)?.clone();
            let t = chart.nodes.get(l.target)?.clone();
            if l.value.is_finite() && l.value > 0.0 {
                Some(SankeyLinkInput {
                    source: s,
                    target: t,
                    value: l.value,
                })
            } else {
                None
            }
        })
        .collect();
    let Ok(layout) = SankeyLayout::new()
        .width(area_w)
        .height(area_h)
        .node_width(if chart.node_boxes { 140.0 } else { 14.0 })
        .node_padding(10.0)
        .try_compute(&chart.nodes, &inputs)
    else {
        ctx.set_fill(INK_FAINT);
        ctx.set_font(FONT);
        ctx.fill_text("no flow data", 12.0, top + 16.0, TextAlign::Left);
        return;
    };

    if chart.node_boxes {
        // Fixed-height boxes show processing, not a conserved flow quantity.
        // d3rs still owns the layered positions and split/sum layout.
        ctx.set_stroke("#4a90d9");
        ctx.set_line_width(2.0);
        ctx.set_dash(&[]);
        for link in &layout.links {
            let source = &layout.nodes[link.source];
            let target = &layout.nodes[link.target];
            let sx = 12.0 + source.x1;
            let tx = 12.0 + target.x0;
            let sy = top + (source.y0 + source.y1) / 2.0;
            let ty = top + (target.y0 + target.y1) / 2.0;
            let midpoint = (sx + tx) / 2.0;
            ctx.begin_path();
            ctx.move_to(sx, sy);
            ctx.bezier_to(midpoint, sy, midpoint, ty, tx, ty);
            ctx.stroke();
            ctx.set_fill("#4a90d9");
            ctx.begin_path();
            ctx.move_to(tx, ty);
            ctx.line_to(tx - 7.0, ty - 4.0);
            ctx.line_to(tx - 7.0, ty + 4.0);
            ctx.close_path();
            ctx.fill();
        }
        ctx.set_font(FONT_SMALL);
        for node in &layout.nodes {
            let x = 12.0 + node.x0;
            let y = top + (node.y0 + node.y1) / 2.0;
            let width = node.x1 - node.x0;
            ctx.set_fill("#4a90d9");
            ctx.fill_rect(x, y - 19.0, width, 38.0);
            ctx.set_fill("#eef5fc");
            ctx.fill_rect(x + 1.0, y - 18.0, width - 2.0, 36.0);
            ctx.set_fill(INK);
            let label = truncate_label(&node.id, ctx, width - 10.0);
            ctx.fill_text(&label, x + width / 2.0, y + 4.0, TextAlign::Center);
        }
        return;
    }

    // Links under the nodes.
    for (li, link) in layout.links.iter().enumerate() {
        let color = chart
            .links
            .get(li)
            .and_then(|l| l.color.clone())
            .unwrap_or_else(|| "rgba(74,144,217,0.45)".to_string());
        let src = &layout.nodes[link.source];
        let dst = &layout.nodes[link.target];
        let sx = 12.0 + src.x1;
        let tx = 12.0 + dst.x0;
        let hw = (link.width / 2.0).max(0.5);
        let y0 = top + link.y0;
        let y1 = top + link.y1;
        let cx = (sx + tx) / 2.0;
        ctx.set_fill(&color);
        ctx.begin_path();
        ctx.move_to(sx, y0 - hw);
        ctx.bezier_to(cx, y0 - hw, cx, y1 - hw, tx, y1 - hw);
        ctx.line_to(tx, y1 + hw);
        ctx.bezier_to(cx, y1 + hw, cx, y0 + hw, sx, y0 + hw);
        ctx.close_path();
        ctx.fill();
    }
    // Nodes over the links.
    ctx.set_font(FONT_SMALL);
    for node in &layout.nodes {
        let nx = 12.0 + node.x0;
        let ny = top + node.y0;
        let nw = (node.x1 - node.x0).max(2.0);
        let nh = (node.y1 - node.y0).max(2.0);
        ctx.set_fill("#4a90d9");
        ctx.fill_rect(nx, ny, nw, nh);
        ctx.set_fill(INK);
        let name = truncate_label(&node.id, ctx, 150.0);
        // Rightmost layer labels go left of the node.
        let dest_right = layout.nodes.iter().any(|o| o.x0 > node.x0 + 1.0);
        if dest_right {
            ctx.fill_text(&name, nx + nw + 5.0, ny + nh / 2.0 + 4.0, TextAlign::Left);
        } else {
            let tw = ctx.text_width(&name);
            ctx.fill_text(&name, nx - 5.0 - tw, ny + nh / 2.0 + 4.0, TextAlign::Left);
        }
    }
}
