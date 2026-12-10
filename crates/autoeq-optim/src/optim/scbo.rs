//! AutoEQ Scalable Constrained Bayesian Optimization (`SCBO-lite`) backend.
//!
//! Wraps `math_audio_optimisation::constrained_bayesian_optimization` in the
//! shared [`FilterOptimizer`](super::backend::FilterOptimizer) interface with
//! native nonlinear inequality constraints and trust-region constrained EI.

use super::backend::{
    AlgorithmType, ConstraintCapabilities, ConstraintInstallation, FilterOptimizer,
    NativeConstraint,
};
use super::constraints_install::{build_crossover_monotonicity_constraint, install_constraints};
use super::params::OptimParams;
use super::run_control::OptimizerBudgetProfile;
use super::{ObjectiveData, OptimProgressCallback, PenaltyMode, try_compute_fitness_penalties_ref};
use math_audio_optimisation::{
    BayesOptConstraint, ConstrainedBayesOptCallback, ConstrainedBayesOptConfig,
    ConstrainedBayesOptIntermediate, constrained_bayesian_optimization,
};
use ndarray::Array1;
use std::sync::Arc;

/// Pure-Rust trust-region constrained Bayesian optimization (`SCBO-lite`)
/// `FilterOptimizer` backend.
pub struct AutoeqScboBackend {
    name: &'static str,
}

impl AutoeqScboBackend {
    /// Create a backend with a canonical registry name (e.g. `"autoeq:scbo"`).
    pub fn new(name: &'static str) -> Self {
        Self { name }
    }
}

impl FilterOptimizer for AutoeqScboBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_initial_candidate(&self) -> bool {
        true
    }

    fn library(&self) -> &'static str {
        "AutoEQ"
    }

    fn algorithm_type(&self) -> AlgorithmType {
        AlgorithmType::Global
    }

    fn capabilities(&self) -> ConstraintCapabilities {
        ConstraintCapabilities {
            nonlinear_ineq: true,
            nonlinear_eq: false,
            linear: false,
            iteration_callback: true,
            fallback_penalty_mode: PenaltyMode::Disabled,
        }
    }

    fn evaluation_budget_profile(
        &self,
        lower: &[f64],
        upper: &[f64],
        params: &OptimParams,
    ) -> Option<OptimizerBudgetProfile> {
        if lower.is_empty() || lower.len() != upper.len() {
            return None;
        }
        let initial = lower
            .len()
            .saturating_mul(2)
            .saturating_add(1)
            .min(params.maxeval.max(1));
        Some(OptimizerBudgetProfile::new(
            params.maxeval,
            Some(params.maxeval.max(1)),
            initial,
            initial,
            Some(1),
            None,
            None,
        ))
    }

    fn optimize(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> Result<(String, f64), (String, f64)> {
        if lower.len() != x.len() || upper.len() != x.len() {
            return Err((
                format!(
                    "SCBO bounds dimension mismatch: x={}, lower={}, upper={}",
                    x.len(),
                    lower.len(),
                    upper.len(),
                ),
                f64::INFINITY,
            ));
        }
        let mut objective = objective;
        let installation = install_constraints(self.capabilities(), &mut objective);
        let mut constraints: Vec<BayesOptConstraint> = match installation {
            ConstraintInstallation::Native(native) => {
                native.into_iter().map(native_to_scbo).collect()
            }
            ConstraintInstallation::Penalty => Vec::new(),
        };
        if let Some(constraint) = build_crossover_monotonicity_constraint(&objective) {
            constraints.push(native_to_scbo(constraint));
        }
        let objective = Arc::new(objective);
        let f = {
            let objective = Arc::clone(&objective);
            move |candidate: &Array1<f64>| {
                candidate.as_slice().map_or(f64::INFINITY, |slice| {
                    try_compute_fitness_penalties_ref(slice, &objective).unwrap_or(f64::INFINITY)
                })
            }
        };
        let callback = callback.map(|mut cb| {
            Box::new(move |progress: &ConstrainedBayesOptIntermediate| {
                match cb(progress.iter, progress.fun, None) {
                    crate::de::CallbackAction::Continue => {
                        math_audio_optimisation::CallbackAction::Continue
                    }
                    _ => math_audio_optimisation::CallbackAction::Stop,
                }
            }) as ConstrainedBayesOptCallback
        });
        let config = ConstrainedBayesOptConfig {
            bounds: lower.iter().zip(upper).map(|(&lo, &hi)| (lo, hi)).collect(),
            x0: Some(Array1::from_vec(x.to_vec())),
            maxeval: params.maxeval.max(1),
            seed: params.seed,
            polish_fraction: 0.0,
            callback,
            ..Default::default()
        };
        match constrained_bayesian_optimization(&f, &constraints, config) {
            Ok(report) => {
                if report.x.len() != x.len() || !report.fun.is_finite() || !report.feasible {
                    return Err((
                        format!(
                            "SCBO returned no finite feasible candidate (nfev={})",
                            report.nfev
                        ),
                        report.fun,
                    ));
                }
                match report.x.as_slice() {
                    Some(slice) => x.copy_from_slice(slice),
                    None => {
                        return Err((
                            "SCBO returned a non-contiguous result vector".into(),
                            report.fun,
                        ));
                    }
                }
                let status = if report.success {
                    "converged"
                } else {
                    "not converged"
                };
                Ok((
                    format!(
                        "AutoEQ SCBO: {} ({status}, nfev={})",
                        report.message, report.nfev
                    ),
                    report.fun,
                ))
            }
            Err(error) => Err((format!("SCBO setup failed: {error:?}"), f64::INFINITY)),
        }
    }
}

fn native_to_scbo(constraint: NativeConstraint) -> BayesOptConstraint {
    BayesOptConstraint {
        fun: Arc::new(move |x| {
            x.as_slice()
                .map_or(f64::INFINITY, |slice| (constraint.fun)(slice))
                - constraint.tol
        }),
    }
}
