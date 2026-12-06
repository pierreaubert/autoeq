//! Native GPUI view of an assembled AutoEQ report.


#[path = "view/chart.rs"]
mod chart;
#[path = "view/chart_key.rs"]
mod chart_key;
#[path = "view/chart_view.rs"]
mod chart_view;
#[path = "view/metric_tooltip.rs"]
mod metric_tooltip;
#[path = "view/helpers.rs"]
mod helpers;
#[path = "view/native_report.rs"]
mod native_report;
#[path = "view/report_view.rs"]
mod report_view;
#[path = "view/table.rs"]
mod table;
#[cfg(test)]
#[path = "view/tests.rs"]
mod tests;
#[path = "view/types.rs"]
mod types;

pub use native_report::*;
pub use report_view::*;
pub use types::*;
