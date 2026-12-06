//! Renderer-neutral input and assembly for capture-quality report sections.
//!
//! This module accepts measurements already computed by an upstream capture
//! workflow. It formats evidence for the existing report schema and performs
//! no acoustic analysis. Unknown evidence remains unknown and is never
//! converted into a numeric pass value.


#[path = "capture_quality/append.rs"]
mod append;
#[path = "capture_quality/capture_quality_metric.rs"]
mod capture_quality_metric;
#[path = "capture_quality/capture_quality_report.rs"]
mod capture_quality_report;
#[path = "capture_quality/capture_quality_section.rs"]
mod capture_quality_section;
#[path = "capture_quality/capture_quality_status.rs"]
mod capture_quality_status;
#[path = "capture_quality/capture_threshold_comparison.rs"]
mod capture_threshold_comparison;
#[path = "capture_quality/consts.rs"]
mod consts;
#[path = "capture_quality/error.rs"]
mod error;
#[path = "capture_quality/format.rs"]
mod format;
#[path = "capture_quality/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "capture_quality/tests.rs"]
mod tests;
#[path = "capture_quality/types.rs"]
mod types;
#[path = "capture_quality/validate.rs"]
mod validate;

pub use append::*;
pub use capture_quality_metric::*;
pub use capture_quality_report::*;
pub use capture_quality_section::*;
pub use capture_quality_status::*;
pub use capture_threshold_comparison::*;
pub use consts::*;
pub use error::*;
pub use types::*;
