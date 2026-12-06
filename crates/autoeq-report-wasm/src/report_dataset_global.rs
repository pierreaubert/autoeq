//! Composes global dashboard groups from one frozen report dataset.
//!
//! The composer delegates response, acoustic, target, temporal, and evidence
//! calculations to their existing owners. It performs no file access or DSP.


#[path = "report_dataset_global/build.rs"]
mod build;
#[path = "report_dataset_global/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "report_dataset_global/tests.rs"]
mod tests;

pub use build::*;
