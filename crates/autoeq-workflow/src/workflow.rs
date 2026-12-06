//! Shared workflow helpers used by AutoEQ binaries
//!
//! This module centralizes the common pipeline steps for loading input data,
//! building target curves, preparing objective data, and running optimization.

pub use crate::optim::setup::*;

mod atomic_file;
pub mod exact_resume;
pub mod product;
pub mod resume;

mod build;
mod config;
mod load;
mod helpers;
mod optimize;
#[cfg(test)]
mod tests;
mod types;

pub use build::*;
pub use config::*;
pub use load::*;
pub use optimize::*;
pub use product::*;
pub use types::*;
