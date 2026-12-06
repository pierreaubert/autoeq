//! Composes ordered per-channel report blocks from prepared evidence.
//!
//! This module selects already-prepared curves and delegates figures, tables,
//! and filter presentation to their existing owners. It performs no DSP, file
//! access, measurement inference, or report-shell assembly.


#[path = "report_dataset_channel/build.rs"]
mod build;
#[path = "report_dataset_channel/driver.rs"]
mod driver;
#[path = "report_dataset_channel/filter.rs"]
mod filter;
#[path = "report_dataset_channel/helpers.rs"]
mod helpers;
#[path = "report_dataset_channel/select.rs"]
mod select;
#[cfg(test)]
#[path = "report_dataset_channel/tests.rs"]
mod tests;
#[path = "report_dataset_channel/types.rs"]
mod types;

pub use build::*;
