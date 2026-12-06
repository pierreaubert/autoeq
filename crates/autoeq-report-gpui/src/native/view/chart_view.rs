
use super::helpers::drag_fraction;
use super::helpers::figure_legend;
use super::helpers::point_coordinates;
use super::types::ChartDrag;
use super::types::ChartGeometry;
use super::types::ChartMenu;
use super::types::PlotSelection;
use super::types::SurfaceAction;
use autoeq_report_wasm::{
    draw::PlotGeometry, grid::DEFAULT_SURFACE_ROTATION, schema::Section,
    viewer_smoothing::ViewerSmoothing,
};
use gpui::{Bounds, Pixels, Point, px};
use std::{rc::Rc, sync::Arc};

pub(super) struct ChartView {
    pub(super) original: Arc<Section>,
    pub(super) section: Arc<Section>,
    pub(super) bars: Arc<Vec<bool>>,
    pub(super) geometry: ChartGeometry,
    pub(super) drag: Option<ChartDrag>,
    pub(super) move_mode: bool,
    pub(super) smoothing: ViewerSmoothing,
    pub(super) menu: Option<ChartMenu>,
    pub(super) magnification: f32,
}

impl ChartView {
    pub(super) fn new(section: Arc<Section>) -> Self {
        let bars = match &*section {
            Section::Bar { chart, .. } => vec![true; chart.groups.len()],
            _ => Vec::new(),
        };
        Self {
            original: section.clone(),
            section,
            bars: Arc::new(bars),
            geometry: Rc::default(),
            drag: None,
            move_mode: false,
            smoothing: ViewerSmoothing::None,
            menu: None,
            magnification: 1.0,
        }
    }

    pub(super) fn set_smoothing(&mut self, mode: ViewerSmoothing) {
        if let (
            Section::Figure {
                figure: original, ..
            },
            Section::Figure { figure, .. },
        ) = (&*self.original, Arc::make_mut(&mut self.section))
        {
            mode.apply(original, figure);
            self.smoothing = mode;
        }
    }

    pub(super) fn begin_drag(&mut self, position: Point<Pixels>, shift: bool) {
        let geometry = self.geometry.borrow();
        let Some((bounds, meta)) = geometry.as_ref() else {
            return;
        };
        if let Section::Grid { grid, .. } = &*self.section
            && grid.surface
        {
            if bounds.contains(&position) {
                self.drag = Some(ChartDrag::Rotate {
                    start: position,
                    rotation: grid.rotation.unwrap_or(DEFAULT_SURFACE_ROTATION),
                    bounds: *bounds,
                });
            }
            return;
        }
        let Some(plot) = meta.plot else { return };
        let [x, y] = point_coordinates(position - bounds.origin);
        if (plot.plot_x..=plot.plot_x + plot.plot_w).contains(&x)
            && (plot.plot_y..=plot.plot_y + plot.plot_h).contains(&y)
        {
            self.drag = Some(if shift || self.move_mode {
                ChartDrag::Pan {
                    start: position,
                    plot,
                    secondary_y: meta.secondary_y,
                    bounds: *bounds,
                }
            } else if matches!(&*self.section, Section::Figure { .. }) {
                ChartDrag::Selection(PlotSelection {
                    start: position,
                    end: position,
                })
            } else {
                return;
            });
        }
    }

    pub(super) fn selection_overlay(&self, selection: PlotSelection) -> Option<Bounds<Pixels>> {
        let geometry = self.geometry.borrow();
        let (bounds, _) = geometry.as_ref()?;
        let a = selection.start - bounds.origin;
        let b = selection.end - bounds.origin;
        let width = (a.x - b.x).abs();
        let height = (a.y - b.y).abs();
        (width > px(0.0) && height > px(0.0)).then(|| Bounds {
            origin: gpui::point(a.x.min(b.x), a.y.min(b.y)),
            size: gpui::size(width, height),
        })
    }

    pub(super) fn update_drag(&mut self, end: Point<Pixels>) -> bool {
        match self.drag {
            Some(ChartDrag::Selection(mut selection)) => {
                selection.end = end;
                self.drag = Some(ChartDrag::Selection(selection));
                true
            }
            Some(ChartDrag::Pan {
                start,
                plot,
                secondary_y,
                bounds,
            }) => {
                let [dx, dy] = drag_fraction(start, end, bounds);
                let Some((x, y)) = plot.panned(dx, dy) else {
                    return false;
                };
                let secondary_y = secondary_y.and_then(|[y_lo, y_hi]| {
                    PlotGeometry { y_lo, y_hi, ..plot }
                        .panned(0.0, dy)
                        .map(|(_, y)| y)
                });
                self.set_domains(x, y, secondary_y);
                true
            }
            Some(ChartDrag::Rotate {
                start,
                rotation,
                bounds,
            }) => {
                let [dx, dy] = drag_fraction(start, end, bounds);
                let Section::Grid { grid, .. } = Arc::make_mut(&mut self.section) else {
                    return false;
                };
                grid.rotation = Some([
                    (rotation[0] + dy * 160.0).clamp(10.0, 170.0),
                    (rotation[1] + dx * 180.0).rem_euclid(360.0),
                ]);
                true
            }
            None => false,
        }
    }

    pub(super) fn finish_drag(&mut self, end: Point<Pixels>) -> bool {
        let Some(drag) = self.drag else { return false };
        let selection = match drag {
            ChartDrag::Selection(selection) => {
                self.drag = None;
                selection
            }
            ChartDrag::Pan { start, .. } | ChartDrag::Rotate { start, .. } => {
                let delta = end - start;
                let moved = delta.x.abs() > px(2.0) || delta.y.abs() > px(2.0);
                if moved {
                    self.update_drag(end);
                }
                self.drag = None;
                return moved;
            }
        };
        let delta = end - selection.start;
        if delta.x.abs() <= px(6.0) || delta.y.abs() <= px(6.0) {
            return false;
        }
        let domains = self.geometry.borrow().as_ref().and_then(|(bounds, meta)| {
            meta.plot?.selection(
                point_coordinates(selection.start - bounds.origin),
                point_coordinates(end - bounds.origin),
            )
        });
        let Some((x, y)) = domains else { return false };
        self.set_domains(x, y, None);
        true
    }

    pub(super) fn frequency_range(&mut self, range: [f64; 2]) {
        if let Section::Figure { figure, .. } | Section::Grid { figure, .. } =
            Arc::make_mut(&mut self.section)
        {
            [figure.x.min, figure.x.max] = range.map(Some);
        }
    }

    pub(super) fn db_span(&mut self, span_db: f64) {
        let center = self
            .geometry
            .borrow()
            .as_ref()
            .and_then(|(_, meta)| meta.plot)
            .map(|plot| plot.y_lo.midpoint(plot.y_hi));
        if let Some(center) = center
            && let Section::Figure { figure, .. } = Arc::make_mut(&mut self.section)
        {
            figure.y.min = Some(center - span_db / 2.0);
            figure.y.max = Some(center + span_db / 2.0);
        }
    }

    pub(super) fn set_domains(&mut self, x: [f64; 2], y: [f64; 2], secondary_y: Option<[f64; 2]>) {
        if let Section::Figure { figure, .. } | Section::Grid { figure, .. } =
            Arc::make_mut(&mut self.section)
        {
            [figure.x.min, figure.x.max] = x.map(Some);
            [figure.y.min, figure.y.max] = y.map(Some);
            if let Some(axis) = &mut figure.y2
                && let Some(domain) = secondary_y
            {
                [axis.min, axis.max] = domain.map(Some);
            }
        }
    }

    pub(super) fn zoom(&mut self, factor: f64, pointer: Option<Point<Pixels>>) -> bool {
        let axes = self.geometry.borrow().as_ref().and_then(|(bounds, meta)| {
            let plot = meta.plot?;
            let anchor = pointer.map_or([0.5, 0.5], |pointer| {
                drag_fraction(bounds.origin, pointer, *bounds)
            });
            let (x, y) = plot.zoomed(factor, anchor)?;
            let secondary_y = meta.secondary_y.and_then(|[y_lo, y_hi]| {
                PlotGeometry { y_lo, y_hi, ..plot }
                    .zoomed(factor, anchor)
                    .map(|(_, y)| y)
            });
            Some((x, y, secondary_y))
        });
        if let Some((x, y, secondary_y)) = axes {
            self.set_domains(x, y, secondary_y);
            true
        } else {
            false
        }
    }

    pub(super) fn reset(&mut self) {
        self.drag = None;
        self.magnification = 1.0;
        let (original, figure) = match (&*self.original, Arc::make_mut(&mut self.section)) {
            (
                Section::Figure {
                    figure: original, ..
                },
                Section::Figure { figure, .. },
            ) => (original, figure),
            (
                Section::Grid {
                    figure: original,
                    grid: original_grid,
                    ..
                },
                Section::Grid { figure, grid, .. },
            ) => {
                grid.colormap.clone_from(&original_grid.colormap);
                grid.rotation = original_grid.rotation;
                grid.show_surface = original_grid.show_surface;
                grid.show_contours = original_grid.show_contours;
                (original, figure)
            }
            _ => return,
        };
        figure.x = original.x.clone();
        figure.y = original.y.clone();
        figure.y2 = original.y2.clone();
    }

    pub(super) fn surface(&mut self, action: SurfaceAction) {
        let Section::Grid { grid, .. } = Arc::make_mut(&mut self.section) else {
            return;
        };
        match action {
            SurfaceAction::Colormap(id) => grid.colormap = id.into(),
            SurfaceAction::Fill => grid.show_surface = !grid.show_surface,
            SurfaceAction::Contours => grid.show_contours = !grid.show_contours,
            SurfaceAction::Turn(delta) => {
                let rotation = grid.rotation.get_or_insert(DEFAULT_SURFACE_ROTATION);
                rotation[1] = (rotation[1] + delta).rem_euclid(360.0);
            }
            SurfaceAction::Tilt(delta) => {
                let rotation = grid.rotation.get_or_insert(DEFAULT_SURFACE_ROTATION);
                rotation[0] = (rotation[0] + delta).clamp(10.0, 170.0);
            }
        }
    }

    pub(super) fn legend(&self) -> Vec<(String, bool)> {
        match &*self.section {
            Section::Figure { figure, .. } | Section::Grid { figure, .. } => figure_legend(figure),
            Section::Bar { chart, .. } if chart.legend => chart
                .groups
                .iter()
                .zip(self.bars.iter())
                .map(|(group, visible)| (group.name.clone(), *visible))
                .collect(),
            _ => Vec::new(),
        }
    }
}
