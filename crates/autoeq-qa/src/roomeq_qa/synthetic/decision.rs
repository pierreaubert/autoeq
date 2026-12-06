//! Registry-backed release decision matrix.
//!
//! Closes the release-matrix gap where the strategy match names
//! `ContinuousArea` but the guard list never invokes it (and never invokes
//! `MinimizeVariance` / `ModalBasis` either): every
//! [`DecisionCaseKind`](crate::roomeq_qa::registry::DecisionCaseKind) maps to exactly one
//! invoked test, and each registry claim is validated against the test that
//! exercises it.
//!
//! * NSGA-II/III conflicting-objective decisions and Pareto knee picks run as
//!   deterministic seeded decisions over synthetic fronts (order-invariant,
//!   budget-capped, invalid entries rejected).
//! * Continuous expected / CVaR / worst-case objectives invoke
//!   `optimize_multiseat_continuous_area` with deterministic seeds and
//!   configured quadrature/inner-iteration limits. Worst-case search receives
//!   a cooperative time budget; the separate total-runtime gate remains.
//!   Actual outer-search counts and stop reasons are retained. In-flight
//!   inner evaluations and final verification are not forcibly interrupted.
//! * Regression expectations cover phase permutation (seat/sub order
//!   invariance), measured support (missing-phase rejection), invalid fronts,
//!   and synthetic modal phase. Safety-fallback entries accept a clean
//!   revert; quality entries must meet their thresholds.
//!
//! Perf: the strategy x seed x seat x sub matrix is bounded per tier by
//! [`matrix_caps`]; immutable fixtures are built once and shared via
//! [`canonical_fixture`] / [`modal_fixture`].


#[path = "decision/candidate.rs"]
mod candidate;
#[path = "decision/continuous.rs"]
mod continuous;
#[path = "decision/helpers.rs"]
mod helpers;
#[path = "decision/report.rs"]
mod report;
#[path = "decision/run.rs"]
mod run;
#[cfg(test)]
#[path = "decision/tests.rs"]
mod tests;
#[path = "decision/types.rs"]
mod types;

#[cfg(test)]
use super::consts::SAMPLE_RATE;
#[cfg(test)]
use continuous::continuous_search_budget;
pub use helpers::*;
#[cfg(test)]
use report::{report_continuous_case, report_modal_phase_result};
pub(super) use run::*;
