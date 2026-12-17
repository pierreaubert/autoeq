//! AutoEQ - A library for audio equalization and filter optimization
//!
//! Copyright (C) 2025-2026 Pierre Aubert pierre(at)spinorama(dot)org
//!
//! This program is free software: you can redistribute it and/or modify
//! it under the terms of the GNU General Public License as published by
//! the Free Software Foundation, either version 3 of the License, or
//! (at your option) any later version.
//!
//! This program is distributed in the hope that it will be useful,
//! but WITHOUT ANY WARRANTY; without even the implied warranty of
//! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//! GNU General Public License for more details.
//!
//! You should have received a copy of the GNU General Public License
//! along with this program.  If not, see <https://www.gnu.org/licenses/>.

pub use backend::{AlgorithmType, ConstraintCapabilities, FilterOptimizer, FilterOptimizerOutput};
pub mod clamp;
pub mod compute;
/// Named physical components of an objective evaluation.
pub mod evaluation;
/// Hardware discrete coordinate-descent polish for quantized PEQ targets.
pub mod hardware_polish;
pub mod helpers;
/// RME ADI-2 DAC / Pro / 2/4 Pro hardware profiles and Biquad <-> Adi2EqState mapper.
pub mod rme_adi2;
/// RME TotalMix FX Room EQ (UFX+, UFX II/III, UCX II, 802 FS) hardware profile, `.tmreq` XML, and OSC codec.
pub mod rme_totalmix;
/// Strategy-based objective functions.
pub mod loss;
pub mod matched_resolution;
pub mod objective_data;
pub mod objective_data_builder;
pub mod prepared_objective;
pub mod resolution_guard;
/// Hard objective-evaluation budgets and cooperative cancellation.
pub mod run_control;
/// Penalty configuration mode (crate-root module, re-exported here
/// for the historical `optim::penalty_mode` path).
pub mod penalty_mode {
    pub use crate::penalty_mode::*;
}
/// Smoothness regularizer configuration (crate-root module,
/// re-exported here for the historical path).
pub mod smoothness_penalty_config {
    pub use crate::smoothness_penalty_config::*;
}
pub use evaluation::{
    BandResidual, BandRms, FeasibilityAssessment, ObjectiveComponents, ObjectiveEvaluation,
    PenaltyBreakdown, PhysicalResidual, RESIDUAL_WEIGHTING_IDENTITY, SeatResidual,
    physical_residual, physical_residual_with_target, target_samples_sha256,
};

/// Optimizer termination message and objective value, for success or failure.
///
/// Both variants preserve the backend's reason and last reported objective.
pub type OptimizerOutcome = Result<(String, f64), (String, f64)>;

/// Version of the optimizer implementation used in warm-start identities.
pub const OPTIMIZER_IMPLEMENTATION_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Unified optimizer backend trait and capability descriptors.
pub mod backend;
/// Shared callback utilities for optimization
pub mod callback;
/// Pure-Rust CMA-ES backend.
pub mod cmaes;
/// Pure-Rust COBYLA backend (replaces NLopt's COBYLA when nlopt feature is off).
pub mod cobyla;
/// Frequency-dependent constraint envelopes and neutral diagnostics.
pub mod constraint_envelope;
/// Centralised constraint installation (native vs penalty).
pub mod constraints_install;
/// AutoEQ DE-specific optimization code
pub mod de;
pub mod fir_admm;
/// Pure-Rust bounded Levenberg-Marquardt local refinement backend.
pub mod lm;
pub mod mimo_admm;
/// Pure-Rust NSGA-II/III Pareto backends.
pub mod nsga;
/// Testable high-level optimizer seam for EQ pipelines.
pub mod optimizer_backend;
/// Shared optimization parameters (decoupled from CLI args)
pub mod params;
/// Pareto front analysis
pub mod pareto;
/// Algorithm registry — string name → backend.
pub mod registry;
/// Shared bounded scalar-objective optimizer dispatch.
pub mod scalar;
/// Shared optimization setup (bounds, initial guess, objective data)
pub mod setup;
/// Backend progress callbacks and shared objective inputs.
pub mod types;
pub mod varpro;

mod algorithm_info;
mod optimize;
#[cfg(test)]
mod tests;

pub use algorithm_info::*;
pub use clamp::*;
pub use compute::*;
pub use constraint_envelope::{
    BudgetBreach, COMPOSITE_COMPARISON_EPS_DB, CompositeBreach, ConstrainedCandidate,
    ConstraintDiagnostic, ConstraintKind, ConstraintSpec, FinalizedCandidate, GainAdjustment,
    JudgedParetoFront, JudgedParetoMember, OwnedConstraintSpec, ParetoFeasibility,
    ParetoValidationError, QAdjustment, VALIDATED_SUBDIVISIONS_PER_BIN,
    check_composite_gain_envelope, check_pareto_feasibility, constrain_candidate,
    enforce_local_q_at_centers, enforce_local_q_envelope_at_centers, envelope_bound_at,
    finalize_candidate, is_peq_layout_loss, judge_pareto_members, judge_pareto_members_with_stop,
    policy_local_q_knots, project_gains_onto_envelopes, validate_envelope_knots,
    validated_composite_grid, verify_joint_budgets,
};
pub use objective_data::*;
pub use objective_data_builder::*;
pub use optimize::*;
pub use optimizer_backend::*;
pub use penalty_mode::*;
pub use resolution_guard::{PeakResolutionGuard, guarded_parameters};
pub use smoothness_penalty_config::*;
pub use types::*;
pub mod run_descriptor;
