
use super::super::paint_chart;
use super::chart::chart_button;
use super::chart::chart_menu_button;
use super::chart_key::ChartKey;
use super::chart_view::ChartView;
use super::metric_tooltip::results_table;
use super::helpers::SURFACE_COLORMAPS;
use super::helpers::evidence_list;
use super::helpers::legend_at;
use super::native_report::NativeReport;
use super::table::epa_table;
use super::table::resonance_table;
use super::table::table_body;
use super::table::table_view;
use super::types::ChartDrag;
use super::types::ChartMenu;
use super::types::Content;
use super::types::DisplaySection;
use super::types::FieldRetakeEvent;
use super::types::SurfaceAction;
use autoeq_report_wasm::{
    field_verification::FieldRetakeRequest,
    report_document::{
        ARRIVAL_PLOT_NOTE, DiagnosticBlock, NoticeTone, ReportDocument, ReportSection,
        SignalFlowStage, verification_status_detail,
    },
    schema::{Section, XScale},
    viewer_smoothing::ViewerSmoothing,
};
use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, ClickEvent, Context, Div, FocusHandle, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render,
    ScrollHandle, ScrollWheelEvent, StatefulInteractiveElement, Styled, Window, canvas, div, px,
    relative, rgb, rgba,
};
use gpui_ui_kit::{Button, ButtonSize, ButtonTheme, ButtonVariant, ThemeExt};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// Displays an immutable report with independent navigation and chart controls.
pub struct ReportView {
    pub(super) document: Arc<ReportDocument>,
    pub(super) sections: Vec<DisplaySection>,
    pub(super) dashboards: Vec<String>,
    pub(super) dashboard: usize,
    pub(super) dark_appearance: Option<bool>,
    pub(super) focus: Option<FocusHandle>,
    pub(super) scroll: ScrollHandle,
    pub(super) charts: HashMap<ChartKey, ChartView>,
    pub(super) filter_origins: HashMap<usize, usize>,
    pub(super) open_filters: HashSet<(usize, usize, usize, usize)>,
    pub(super) open_stages: HashSet<(usize, usize, usize)>,
    pub(super) open_diagnostics: HashSet<ChartKey>,
    pub(super) flow_scope: usize,
    pub(super) retake_requests: Vec<FieldRetakeRequest>,
}

impl gpui::EventEmitter<FieldRetakeEvent> for ReportView {}

impl ReportView {
    /// Builds the native view from a composed report.
    pub fn new(document: Arc<ReportDocument>) -> Self {
        Self::from_prepared(NativeReport::new(document))
    }

    /// Mounts a report whose chart data is ready for display.
    pub fn from_prepared(report: NativeReport) -> Self {
        let NativeReport {
            document,
            sections,
            dashboards,
            retake_requests,
        } = report;
        let dashboard = sections
            .iter()
            .find(|section| {
                matches!(
                    section.content,
                    Content::Table | Content::Chart(_) | Content::Diagnostics(_)
                )
            })
            .or_else(|| {
                sections
                    .iter()
                    .find(|section| matches!(section.content, Content::Text))
            })
            .map_or(0, |section| section.dashboard);
        Self {
            document,
            sections,
            dashboards,
            dashboard,
            dark_appearance: None,
            focus: None,
            scroll: ScrollHandle::new(),
            charts: HashMap::new(),
            filter_origins: HashMap::new(),
            open_filters: HashSet::new(),
            open_stages: HashSet::new(),
            open_diagnostics: HashSet::new(),
            flow_scope: 0,
            retake_requests,
        }
    }

    /// Uses the host application's appearance for the report chrome.
    ///
    /// Without an override, the report follows its window appearance.
    #[must_use]
    pub fn with_dark_appearance(mut self, dark: bool) -> Self {
        self.dark_appearance = Some(dark);
        self
    }

    pub(super) fn render_filters(
        &self,
        index: usize,
        listing: &autoeq_report_wasm::eq_sections::EqFilterListing,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let mut body = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().text_lg().child(listing.title.clone()));
        if let Some(note) = &listing.note {
            body = body.child(div().text_sm().child(note.clone()));
        }
        let active = self.filter_origins.get(&index).copied().unwrap_or(0);
        if listing.origins.len() > 1 {
            let mut controls = div().flex().flex_wrap().gap_2();
            for (origin, listing) in listing.origins.iter().enumerate() {
                controls = controls.child(
                    button(
                        cx,
                        format!("report-filters-{index}-{origin}"),
                        listing.label.clone(),
                        active == origin,
                    )
                    .on_click(cx.listener(
                        move |view, _: &ClickEvent, _, cx| {
                            view.filter_origins.insert(index, origin);
                            cx.notify();
                        },
                    )),
                );
            }
            body = body.child(controls);
        }
        let Some(origin) = listing.origins.get(active) else {
            return body.into_any_element();
        };
        if listing.origins.len() == 1 && !origin.label.is_empty() {
            body = body.child(div().text_sm().child(origin.label.clone()));
        }
        for (pass_index, pass) in origin.passes.iter().enumerate() {
            if let Some((name, _)) = &pass.heading {
                body = body.child(
                    div()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .child(name.clone()),
                );
            }
            for (filter_index, filter) in pass.filters.iter().enumerate() {
                if filter.details.is_empty() {
                    body = body.child(div().text_sm().child(filter.summary.clone()));
                    continue;
                }
                let key = (index, active, pass_index, filter_index);
                let open = self.open_filters.contains(&key);
                body = body.child(
                    button(
                        cx,
                        format!(
                            "report-filter-details-{index}-{active}-{pass_index}-{filter_index}"
                        ),
                        filter.summary.clone(),
                        open,
                    )
                    .on_click(cx.listener(
                        move |view, _: &ClickEvent, _, cx| {
                            if !view.open_filters.insert(key) {
                                view.open_filters.remove(&key);
                            }
                            cx.notify();
                        },
                    )),
                );
                if open {
                    body = body.child(
                        div().pl_3().text_sm().children(
                            filter
                                .details
                                .iter()
                                .map(|detail| div().child(detail.clone())),
                        ),
                    );
                }
            }
        }
        body.into_any_element()
    }

    pub(super) fn toggle(&mut self, index: ChartKey, series: usize) -> bool {
        let Some(chart) = self.charts.get_mut(&index) else {
            return false;
        };
        match Arc::make_mut(&mut chart.section) {
            Section::Figure { figure, .. } | Section::Grid { figure, .. } => {
                let Some(series) = figure.series.get_mut(series) else {
                    return false;
                };
                series.visible = !series.visible;
                true
            }
            Section::Bar { .. } => {
                let Some(visible) = Arc::make_mut(&mut chart.bars).get_mut(series) else {
                    return false;
                };
                *visible = !*visible;
                true
            }
            Section::Sankey { .. } | Section::Html { .. } => false,
        }
    }

    pub(super) fn render_chart(
        &mut self,
        index: ChartKey,
        original: Arc<Section>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let chart = self
            .charts
            .entry(index)
            .or_insert_with(|| ChartView::new(original));
        let section = chart.section.clone();
        let magnification = chart.magnification;
        let bars = chart.bars.clone();
        let paint_geometry = chart.geometry.clone();
        let hit_geometry = chart.geometry.clone();
        let selection = match chart.drag {
            Some(ChartDrag::Selection(selection)) => chart.selection_overlay(selection),
            _ => None,
        };
        let has_viewport = matches!(&*section, Section::Figure { .. } | Section::Grid { .. });
        let surface_chart = matches!(&*section, Section::Grid { grid, .. } if grid.surface);
        let mut controls = div().flex().flex_wrap().gap_2();
        for (series, (name, visible)) in chart.legend().into_iter().enumerate() {
            controls = controls.child(
                button(cx, format!("report-series-{index}-{series}"), name, visible).on_click(
                    cx.listener(move |view, _: &ClickEvent, _, cx| {
                        if view.toggle(index, series) {
                            cx.notify();
                        }
                    }),
                ),
            );
        }
        if has_viewport {
            if !surface_chart {
                controls =
                    controls.child(chart_button(index, "Move", chart.move_mode, cx, |chart| {
                        chart.move_mode = !chart.move_mode;
                    }));
            }
            for (label, factor) in [("Zoom in", 1.0 / 1.5), ("Zoom out", 1.5)] {
                controls = controls.child(chart_button(index, label, false, cx, move |chart| {
                    chart.zoom(factor, None);
                }));
            }
        } else {
            for (label, factor) in [("Zoom in", 1.25), ("Zoom out", 1.0 / 1.25)] {
                controls = controls.child(chart_button(index, label, false, cx, move |chart| {
                    chart.magnification = (chart.magnification * factor).clamp(0.5, 4.0);
                }));
            }
        }
        let frequency_presets = match &*section {
            Section::Figure { figure, .. } => {
                matches!(figure.x.scale, XScale::Log)
                    && figure.x.label == "Frequency (Hz)"
                    && figure.y.label == "SPL (dB)"
            }
            Section::Grid { figure, .. } => figure.x.label == "Frequency (Hz)",
            _ => false,
        };
        if frequency_presets {
            for (label, range) in [
                ("20–200 Hz", [20.0, 200.0]),
                ("20–20k Hz", [20.0, 20_000.0]),
            ] {
                controls = controls.child(chart_button(index, label, false, cx, move |chart| {
                    chart.frequency_range(range);
                }));
            }
            if matches!(&*section, Section::Figure { .. }) {
                for (label, span_db) in [("20 dB span", 20.0), ("50 dB span", 50.0)] {
                    controls =
                        controls.child(chart_button(index, label, false, cx, move |chart| {
                            chart.db_span(span_db);
                        }));
                }
            }
        }
        if matches!(&*section, Section::Figure { figure, .. } if matches!(figure.x.scale, XScale::Log))
        {
            let (_, _, label) = ViewerSmoothing::OPTIONS
                .iter()
                .find(|(mode, _, _)| *mode == chart.smoothing)
                .copied()
                .unwrap_or(ViewerSmoothing::OPTIONS[0]);
            controls = controls.child(chart_menu_button(
                index,
                "Smoothing",
                label,
                ChartMenu::Smoothing,
                chart.menu,
                cx,
            ));
            if chart.menu == Some(ChartMenu::Smoothing) {
                for (mode, _, label) in ViewerSmoothing::OPTIONS {
                    controls = controls.child(chart_button(
                        index,
                        label,
                        chart.smoothing == mode,
                        cx,
                        move |chart| {
                            chart.set_smoothing(mode);
                        },
                    ));
                }
            }
        }
        if let Section::Grid { grid, .. } = &*section
            && grid.surface
        {
            let (_, label) = SURFACE_COLORMAPS
                .iter()
                .find(|(id, _)| *id == grid.colormap)
                .copied()
                .unwrap_or(SURFACE_COLORMAPS[0]);
            controls = controls.child(chart_menu_button(
                index,
                "Colormap",
                label,
                ChartMenu::Colormap,
                chart.menu,
                cx,
            ));
            if chart.menu == Some(ChartMenu::Colormap) {
                for (id, label) in SURFACE_COLORMAPS {
                    controls = controls.child(chart_button(
                        index,
                        label,
                        grid.colormap == id,
                        cx,
                        move |chart| {
                            chart.surface(SurfaceAction::Colormap(id));
                        },
                    ));
                }
            }
            for (label, selected, action) in [
                ("Surface fill", grid.show_surface, SurfaceAction::Fill),
                ("Contours", grid.show_contours, SurfaceAction::Contours),
                ("Rotate left", false, SurfaceAction::Turn(-15.0)),
                ("Rotate right", false, SurfaceAction::Turn(15.0)),
                ("Tilt up", false, SurfaceAction::Tilt(15.0)),
                ("Tilt down", false, SurfaceAction::Tilt(-15.0)),
            ] {
                controls = controls.child(chart_button(index, label, selected, cx, move |chart| {
                    chart.surface(action)
                }));
            }
        }
        controls = controls.child(chart_button(
            index,
            "Reset view",
            false,
            cx,
            ChartView::reset,
        ));
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(controls)
            .child(
                div()
                    .id(format!("report-chart-{index}"))
                    .h(px(340.0))
                    .overflow_hidden()
                    .when(!has_viewport, |element| element.overflow_scroll())
                    .relative()
                    .when(has_viewport, |mut element| {
                        for mouse_button in [MouseButton::Right, MouseButton::Middle] {
                            element = element
                                .on_mouse_down(
                                    mouse_button,
                                    cx.listener(move |view, event: &MouseDownEvent, _, _| {
                                        if let Some(chart) = view.charts.get_mut(&index) {
                                            chart.begin_drag(event.position, true);
                                        }
                                    }),
                                )
                                .on_mouse_up(
                                    mouse_button,
                                    cx.listener(move |view, event: &MouseUpEvent, _, cx| {
                                        if let Some(chart) = view.charts.get_mut(&index)
                                            && chart.drag.is_some()
                                        {
                                            chart.finish_drag(event.position);
                                            cx.notify();
                                        }
                                    }),
                                )
                                .on_mouse_up_out(
                                    mouse_button,
                                    cx.listener(move |view, event: &MouseUpEvent, _, cx| {
                                        if let Some(chart) = view.charts.get_mut(&index)
                                            && chart.drag.is_some()
                                        {
                                            chart.finish_drag(event.position);
                                            cx.notify();
                                        }
                                    }),
                                );
                        }
                        element
                            .on_scroll_wheel(cx.listener(
                                move |view, event: &ScrollWheelEvent, _, cx| {
                                    let delta = event.delta.pixel_delta(px(1.0)).y;
                                    if delta == px(0.0) {
                                        return;
                                    }
                                    let factor = if delta > px(0.0) { 1.0 / 1.2 } else { 1.2 };
                                    if let Some(chart) = view.charts.get_mut(&index)
                                        && chart.zoom(factor, Some(event.position))
                                    {
                                        cx.stop_propagation();
                                        cx.notify();
                                    }
                                },
                            ))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |view, event: &MouseDownEvent, _, cx| {
                                    if let Some(chart) = view.charts.get_mut(&index) {
                                        if event.click_count == 2 && !surface_chart {
                                            chart.reset();
                                            cx.notify();
                                        } else {
                                            chart.begin_drag(event.position, event.modifiers.shift);
                                        }
                                    }
                                }),
                            )
                            .on_mouse_move(cx.listener(
                                move |view, event: &MouseMoveEvent, _, cx| {
                                    if matches!(
                                        event.pressed_button,
                                        Some(
                                            MouseButton::Left
                                                | MouseButton::Right
                                                | MouseButton::Middle
                                        )
                                    ) && let Some(chart) = view.charts.get_mut(&index)
                                        && chart.update_drag(event.position)
                                    {
                                        cx.notify();
                                    }
                                },
                            ))
                            .on_mouse_up_out(
                                MouseButton::Left,
                                cx.listener(move |view, event: &MouseUpEvent, _, cx| {
                                    if let Some(chart) = view.charts.get_mut(&index)
                                        && chart.drag.is_some()
                                    {
                                        chart.finish_drag(event.position);
                                        cx.notify();
                                    }
                                }),
                            )
                    })
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(move |view, event: &gpui::MouseUpEvent, _, cx| {
                            if let Some(chart) = view.charts.get_mut(&index)
                                && chart.drag.is_some()
                            {
                                let applied = chart.finish_drag(event.position);
                                cx.notify();
                                if applied {
                                    return;
                                }
                            }
                            let hit = hit_geometry.borrow().as_ref().and_then(|(bounds, meta)| {
                                legend_at(*bounds, meta, event.position)
                            });
                            if let Some(series) = hit
                                && view.toggle(index, series)
                            {
                                cx.notify();
                            }
                        }),
                    )
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, (), window, cx| {
                                let meta = paint_chart(&section, bounds, &bars, window, cx);
                                paint_geometry.replace(meta.map(|meta| (bounds, meta)));
                            },
                        )
                        .flex_none()
                        .w(relative(magnification))
                        .h(px(340.0 * magnification)),
                    )
                    .when_some(selection, |element, overlay| {
                        element.child(
                            div()
                                .absolute()
                                .left(overlay.origin.x)
                                .top(overlay.origin.y)
                                .w(overlay.size.width)
                                .h(overlay.size.height)
                                .bg(rgba(0x285c9e22))
                                .border_1()
                                .border_color(rgb(0x285c9e)),
                        )
                    }),
            )
            .into_any_element()
    }
}

pub(super) fn button(
    cx: &Context<ReportView>,
    id: String,
    label: String,
    selected: bool,
) -> gpui::Stateful<Div> {
    let theme = ButtonTheme::from(cx.theme().as_ref());
    let focus_color = theme.accent;
    Button::new(
        format!("report-view-{}-{id}", cx.entity_id().as_u64()),
        label.clone(),
    )
    .variant(ButtonVariant::Secondary)
    .size(ButtonSize::Sm)
    .selected(selected)
    .theme(theme)
    .build()
    .border_2()
    .tab_index(0)
    .role(gpui::Role::Button)
    .aria_label(label)
    .focus_visible(move |style| style.border_2().border_color(focus_color))
}

impl ReportView {
    pub(super) fn render_flow_stages(
        &self,
        section: usize,
        position: usize,
        stages: &[SignalFlowStage],
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_2()
            .children(stages.iter().map(|stage| {
                let key = (section, position, stage.number);
                let open = self.open_stages.contains(&key);
                div()
                    .flex()
                    .flex_col()
                    .child(
                        button(
                            cx,
                            format!("report-stage-{section}-{position}-{}", stage.number),
                            format!("{} · {} · {}", stage.number, stage.label, stage.heading),
                            open,
                        )
                        .on_click(cx.listener(
                            move |view, _: &ClickEvent, _, cx| {
                                if !view.open_stages.insert(key) {
                                    view.open_stages.remove(&key);
                                }
                                cx.notify();
                            },
                        )),
                    )
                    .when(open, |row| {
                        row.child(
                            div()
                                .id(format!(
                                    "report-stage-parameters-{section}-{position}-{}",
                                    stage.number
                                ))
                                .overflow_x_scroll()
                                .text_sm()
                                .child(stage.parameters.clone()),
                        )
                    })
            }))
    }
}

impl Render for ReportView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let focus = self.focus.get_or_insert_with(|| cx.focus_handle()).clone();
        if window.focused(cx).is_none() {
            window.focus(&focus, cx);
        }
        let mut tabs = div().flex().flex_wrap().gap_2();
        for (dashboard, label) in self.dashboards.iter().enumerate() {
            tabs = tabs.child(
                button(
                    cx,
                    format!("report-dashboard-{dashboard}"),
                    label.clone(),
                    self.dashboard == dashboard,
                )
                .on_click(cx.listener(move |view, _: &ClickEvent, _, cx| {
                    view.dashboard = dashboard;
                    view.scroll = ScrollHandle::new();
                    cx.notify();
                })),
            );
        }

        let mut contents = div()
            .id("report-sections")
            .track_scroll(&self.scroll)
            .overflow_y_scroll()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .gap_3();
        if !self.retake_requests.is_empty() {
            let mut retakes = div()
                .flex()
                .flex_col()
                .gap_1()
                .child("Review a protected-seat retake");
            for (index, request) in self.retake_requests.iter().cloned().enumerate() {
                let label = format!(
                    "{} · {} · {:?} — {}",
                    request.source_id, request.seat_id, request.role, request.reason
                );
                let register_request = request.clone();
                retakes = retakes.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_2()
                        .child(
                            button(
                                cx,
                                format!("report-retake-{index}"),
                                format!("Use registry · {label}"),
                                false,
                            )
                            .on_click(cx.listener(
                                move |_, _: &ClickEvent, _, cx| {
                                    cx.emit(FieldRetakeEvent {
                                        request: request.clone(),
                                        register: false,
                                    })
                                },
                            )),
                        )
                        .child(
                            button(
                                cx,
                                format!("report-register-retake-{index}"),
                                format!("Register acquisition · {label}"),
                                false,
                            )
                            .on_click(cx.listener(
                                move |_, _: &ClickEvent, _, cx| {
                                    cx.emit(FieldRetakeEvent {
                                        request: register_request.clone(),
                                        register: true,
                                    })
                                },
                            )),
                        ),
                );
            }
            contents = contents.child(retakes);
        }
        let mut flow_scopes = Vec::new();
        for section in &self.sections {
            if section.dashboard == self.dashboard
                && section.heading.as_deref() == Some("DSP signal flow")
                && let Some(scope) = &section.channel
                && !flow_scopes.contains(scope)
            {
                flow_scopes.push(scope.clone());
            }
        }
        let selected_scope = flow_scopes
            .get(self.flow_scope)
            .or_else(|| flow_scopes.first());
        let mut heading = None;
        let mut channel = None;
        let mut omitted = false;
        for i in 0..self.sections.len() {
            let section = &self.sections[i];
            if section.dashboard != self.dashboard {
                continue;
            }
            if matches!(section.content, Content::Browser) {
                omitted = true;
                continue;
            }
            if section.heading != heading {
                heading = section.heading.clone();
                channel = None;
                if let Some(label) = &heading {
                    contents = contents.child(div().text_lg().child(label.clone()));
                    if label == "DSP signal flow" && flow_scopes.len() > 1 {
                        contents = contents.child(div().flex().flex_wrap().gap_2().children(
                            flow_scopes.iter().enumerate().map(|(scope, label)| {
                                button(
                                    cx,
                                    format!("report-flow-scope-{scope}"),
                                    label.clone(),
                                    Some(label) == selected_scope,
                                )
                                .on_click(cx.listener(
                                    move |view, _: &ClickEvent, _, cx| {
                                        view.flow_scope = scope;
                                        cx.notify();
                                    },
                                ))
                            }),
                        ));
                    }
                }
            }
            if section.heading.as_deref() == Some("DSP signal flow")
                && section.channel.is_some()
                && section.channel.as_ref() != selected_scope
            {
                continue;
            }
            let index = section.index;
            if section.channel != channel {
                channel = section.channel.clone();
                let has_heading = matches!(&self.document.sections[index], ReportSection::Text(text) if text.heading.is_some());
                if let Some(label) = &channel
                    && !has_heading
                {
                    contents = contents.child(div().text_sm().child(label.clone()));
                }
            }
            let element = match &section.content {
                Content::Table => match &self.document.sections[index] {
                    ReportSection::Table(table) => {
                        table_view(index.to_string(), &table.table).into_any_element()
                    }
                    ReportSection::Tables(section) => div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(div().text_lg().child(section.group.title.clone()))
                        .children(section.group.tables.iter().enumerate().map(
                            |(table_index, table)| {
                                table_view(format!("{index}-{table_index}"), table)
                            },
                        ))
                        .into_any_element(),
                    ReportSection::CaptureQuality(quality) => {
                        table_view(index.to_string(), &quality.table).into_any_element()
                    }
                    _ => continue,
                },
                Content::Text => match &self.document.sections[index] {
                    ReportSection::Text(text) => div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .when_some(text.heading.as_ref(), |element, heading| {
                            element.child(div().text_lg().child(heading.clone()))
                        })
                        .children(
                            text.paragraphs
                                .iter()
                                .map(|paragraph| div().text_sm().child(paragraph.clone())),
                        )
                        .into_any_element(),
                    _ => continue,
                },
                Content::Notices => match &self.document.sections[index] {
                    ReportSection::PlaybackNotices(notices) => div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .children(notices.iter().map(|notice| {
                            let border = match notice.tone {
                                NoticeTone::Success => rgb(0x2ecc71),
                                NoticeTone::Warning => rgb(0xf1c40f),
                                NoticeTone::Error => rgb(0xe74c3c),
                            };
                            div()
                                .border_1()
                                .border_color(border)
                                .p_3()
                                .flex()
                                .flex_col()
                                .gap_1()
                                .child(
                                    div()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .child(notice.title.clone()),
                                )
                                .children(
                                    notice
                                        .paragraphs
                                        .iter()
                                        .map(|paragraph| div().text_sm().child(paragraph.clone())),
                                )
                        }))
                        .into_any_element(),
                    _ => continue,
                },
                Content::Filters => match &self.document.sections[index] {
                    ReportSection::Filters(section) => {
                        self.render_filters(index, &section.listing, cx)
                    }
                    _ => continue,
                },
                Content::Chart(chart) => self.render_chart(ChartKey(index, 0), chart.clone(), cx),
                Content::Diagnostics(charts) => {
                    let document = self.document.clone();
                    let ReportSection::Diagnostics(section) = &document.sections[index] else {
                        continue;
                    };
                    let blocks = &section.blocks;
                    let charts = charts.clone();
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .when_some(section.introduction.as_ref(), |section, intro| {
                            section
                                .child(div().text_lg().child(intro.title.clone()))
                                .when(!intro.text.is_empty(), |section| {
                                    section.child(div().text_sm().child(intro.text.clone()))
                                })
                        })
                        .children(blocks.iter().zip(charts).enumerate().map(
                            |(position, (block, chart))| {
                                match block {
                                    DiagnosticBlock::MajorHeading(text) => {
                                        div().text_xl().child(text.clone()).into_any_element()
                                    }
                                    DiagnosticBlock::VerificationStatus {
                                        status,
                                        count,
                                        exit_code,
                                    } => div()
                                        .text_sm()
                                        .child(format!(
                                            "Recorded capture verification status: {status}{}",
                                            verification_status_detail(*count, *exit_code)
                                        ))
                                        .into_any_element(),
                                    DiagnosticBlock::PreformattedDisclosure { title, text } => {
                                        let key = ChartKey(index, position);
                                        let open = self.open_diagnostics.contains(&key);
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap_2()
                                            .child(
                                                button(
                                                    cx,
                                                    format!("report-calibration-{key}"),
                                                    title.clone(),
                                                    open,
                                                )
                                                .on_click(cx.listener(
                                                    move |view, _: &ClickEvent, _, cx| {
                                                        if !view.open_diagnostics.insert(key) {
                                                            view.open_diagnostics.remove(&key);
                                                        }
                                                        cx.notify();
                                                    },
                                                )),
                                            )
                                            .when(open, |section| {
                                                section.child(
                                                    div()
                                                        .id(format!(
                                                            "report-calibration-text-{key}"
                                                        ))
                                                        .overflow_x_scroll()
                                                        .text_sm()
                                                        .child(text.clone()),
                                                )
                                            })
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::Heading(text) => {
                                        div().text_lg().child(text.clone()).into_any_element()
                                    }
                                    DiagnosticBlock::Subheading(text) => div()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .child(text.clone())
                                        .into_any_element(),
                                    DiagnosticBlock::Paragraph(text)
                                    | DiagnosticBlock::Caption(text) => {
                                        div().text_sm().child(text.clone()).into_any_element()
                                    }
                                    DiagnosticBlock::Table(table)
                                    | DiagnosticBlock::MixedPhaseTable(table)
                                    | DiagnosticBlock::EvidenceTable(table)
                                    | DiagnosticBlock::Matrix(table) => {
                                        table_view(format!("{index}-{position}"), table)
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::CurveTable { table, .. } => {
                                        table_view(format!("{index}-{position}"), table)
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::EvidencePanel(panel) => div()
                                        .flex()
                                        .flex_col()
                                        .gap_2()
                                        .child(div().text_lg().child(panel.title.clone()))
                                        .children(
                                            panel
                                                .paragraphs
                                                .iter()
                                                .map(|text| div().text_sm().child(text.clone())),
                                        )
                                        .children(panel.groups.iter().enumerate().map(
                                            |(group_index, group)| {
                                                table_view(
                                                    format!("{index}-{position}-{group_index}"),
                                                    group,
                                                )
                                            },
                                        ))
                                        .into_any_element(),
                                    DiagnosticBlock::SignalFlowStages(stages) => self
                                        .render_flow_stages(index, position, stages, cx)
                                        .into_any_element(),
                                    DiagnosticBlock::CaptureArrival { table, .. } => div()
                                        .flex()
                                        .flex_col()
                                        .gap_2()
                                        .child(div().text_lg().child(table.title.clone()))
                                        .when(!table.note.is_empty(), |section| {
                                            section.child(div().text_sm().child(table.note.clone()))
                                        })
                                        .when_some(chart, |section, chart| {
                                            section
                                                .child(self.render_chart(
                                                    ChartKey(index, position),
                                                    chart,
                                                    cx,
                                                ))
                                                .child(div().text_sm().child(ARRIVAL_PLOT_NOTE))
                                        })
                                        .child(table_body(format!("{index}-{position}"), table))
                                        .into_any_element(),
                                    DiagnosticBlock::DecisionTable(table) => {
                                        table_view(format!("{index}-{position}"), table)
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::EvidenceList(items)
                                    | DiagnosticBlock::AcceptanceSets(items) => {
                                        evidence_list(items).into_any_element()
                                    }
                                    DiagnosticBlock::StageHistory { title, note, items } => {
                                        let key = ChartKey(index, position);
                                        let open = self.open_diagnostics.contains(&key);
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap_2()
                                            .child(
                                                button(
                                                    cx,
                                                    format!("report-history-{key}"),
                                                    title.clone(),
                                                    open,
                                                )
                                                .on_click(cx.listener(
                                                    move |view, _: &ClickEvent, _, cx| {
                                                        if !view.open_diagnostics.insert(key) {
                                                            view.open_diagnostics.remove(&key);
                                                        }
                                                        cx.notify();
                                                    },
                                                )),
                                            )
                                            .when(open, |section| {
                                                section
                                                    .child(div().text_sm().child(note.clone()))
                                                    .child(evidence_list(items))
                                            })
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::ResultsSummary(rows) => {
                                        results_table(format!("{index}-{position}"), rows)
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::ResonanceSummary { columns, rows } => {
                                        resonance_table(
                                            format!("{index}-{position}"),
                                            *columns,
                                            rows,
                                        )
                                        .into_any_element()
                                    }
                                    DiagnosticBlock::EpaScores(rows) => {
                                        epa_table(format!("{index}-{position}"), rows)
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::Reference { text, label, url } => {
                                        let url = url.clone();
                                        div()
                                            .text_sm()
                                            .child(text.clone())
                                            .child(
                                                div()
                                                    .id(format!(
                                                        "report-reference-{index}-{position}"
                                                    ))
                                                    .tab_index(0)
                                                    .role(gpui::Role::Link)
                                                    .aria_label(label.clone())
                                                    .border_1()
                                                    .border_color(rgba(0x00000000))
                                                    .focus_visible(|style| {
                                                        style.border_color(rgb(0x438de6))
                                                    })
                                                    .cursor_pointer()
                                                    .underline()
                                                    .child(label.clone())
                                                    .on_click(move |_, _, cx| cx.open_url(&url)),
                                            )
                                            .into_any_element()
                                    }
                                    DiagnosticBlock::Emphasis(text) => div()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .child(text.clone())
                                        .into_any_element(),
                                    DiagnosticBlock::Chart(_)
                                    | DiagnosticBlock::AcceptanceChart(_)
                                    | DiagnosticBlock::CaptureChart(_) => chart
                                        .map(|chart| {
                                            self.render_chart(ChartKey(index, position), chart, cx)
                                        })
                                        .unwrap_or_else(|| div().into_any_element()),
                                }
                            },
                        ))
                        .into_any_element()
                }
                Content::Browser => continue,
            };
            contents = contents.child(div().flex_none().child(element));
        }
        if omitted {
            contents = contents.child(
                div()
                    .text_sm()
                    .child("This dashboard includes sections available in the HTML report."),
            );
        }
        let dark = self.dark_appearance.unwrap_or_else(|| {
            matches!(
                window.appearance(),
                gpui::WindowAppearance::Dark | gpui::WindowAppearance::VibrantDark
            )
        });
        let (background, foreground) = if dark {
            (rgb(0x20242a), rgb(0xe9edf3))
        } else {
            (rgb(0xffffff), rgb(0x172238))
        };
        div()
            .id("native-report")
            .tab_group()
            .track_focus(&focus)
            .on_key_down(|event: &KeyDownEvent, window, cx| {
                let modifiers = event.keystroke.modifiers;
                if event.keystroke.key != "tab"
                    || modifiers.control
                    || modifiers.alt
                    || modifiers.platform
                {
                    return;
                }
                if modifiers.shift {
                    window.focus_prev(cx);
                } else {
                    window.focus_next(cx);
                }
                cx.stop_propagation();
            })
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .bg(background)
            .text_color(foreground)
            .child(div().text_xl().child(self.document.title().to_owned()))
            .child(tabs)
            .child(contents)
    }
}
