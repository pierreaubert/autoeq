//! Multi-seat variance optimization for subwoofer systems
//!
//! Optimizes subwoofer delays and gains to minimize response variance
//! across multiple listening positions (MSO - Multi-Subwoofer Optimizer logic).

mod area_evaluator;
mod average;
mod compute;
mod consts;
mod extension;
mod interpolate;
mod mean;
mod helpers;
mod modal;
mod modal_basis;
mod mso;
mod mso_objective_context;
mod mso_search_budget;
mod mso_search_options;
mod multi_seat_measurements;
mod objective;
mod optimize;
mod primary;
mod simple_rng;
#[cfg(test)]
mod tests;
mod types;

pub use compute::*;
pub use interpolate::{DelayRemovedInterpolation, interpolate_curve_to_grid_delay_removed};
pub use mso_search_budget::{MsoSearchBudget, MsoSearchReport};
pub use multi_seat_measurements::*;
pub use optimize::*;
pub use types::*;
