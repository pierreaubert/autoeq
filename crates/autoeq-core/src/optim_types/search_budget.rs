//! Versioned, explicit search-budget policy.
//!
//! One policy declares, for one scope, how much search work is allowed,
//! how much separate validation work is allowed, what physical plateau
//! would stop polishing, and which seed/latency bound apply. Resolving a
//! policy publishes the effective values after presets so a run can be
//! judged against what was actually granted — the same `maxeval`/
//! tolerance fields otherwise cross backends with different meanings.
//! Resolution never changes legacy values: a policy resolved from
//! today's configuration reproduces today's behavior exactly.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

/// Schema identifier for [`SearchBudgetPolicy`] v1 documents.
pub const SEARCH_BUDGET_SCHEMA: &str = "autoeq.search_budget/v1";

/// Scope a search budget applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchBudgetScope {
    /// The whole run (all channels and passes share the allowance).
    Run,
    /// One channel's optimization.
    Channel,
    /// One pass within a channel (e.g. one filter-count attempt).
    Pass,
}

/// Precision mode for a search budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchPrecision {
    /// Production behavior, including backend tolerance adaptations.
    #[default]
    Standard,
    /// Reference runs: no tolerance relaxation, fully seeded and
    /// validated. Opt-in only; see [`SearchBudgetPolicy::validate`].
    HighPrecisionReference,
}

/// Physical plateau rule: stop polishing when the named metric improves
/// by less than `min_delta` over `window_evaluations` search calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlateauPolicy {
    /// Physical metric identifier (e.g. the ERB-rate residual measure).
    pub metric_id: String,
    /// Minimum meaningful improvement of that metric, in its units
    /// (dB for residual metrics — never scalar fitness units).
    pub min_delta: f64,
    /// Accumulation window in search evaluations.
    pub window_evaluations: usize,
}

/// Explicit search budget for one declared scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchBudgetPolicy {
    /// Schema identifier; must equal [`SEARCH_BUDGET_SCHEMA`].
    pub schema: String,
    pub scope: SearchBudgetScope,
    /// Hard allowance of search objective evaluations.
    pub search_evaluations: NonZeroUsize,
    /// Separate allowance for validation/rescore evaluations. `None`
    /// keeps today's unbounded-separately-counted behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_evaluations: Option<NonZeroUsize>,
    /// Optional physical plateau stopping rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plateau: Option<PlateauPolicy>,
    /// Stochastic seed, when pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Optional wall-clock budget for the scope, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_budget_ms: Option<u64>,
    #[serde(default)]
    pub precision: SearchPrecision,
    /// Relative tolerance as requested (backend interpretation varies;
    /// see [`StopUnits`]).
    pub rel_tolerance: f64,
    /// Absolute tolerance as requested.
    pub abs_tolerance: f64,
}

impl SearchBudgetPolicy {
    /// Policy carrying exactly today's legacy values for `scope`.
    pub fn from_legacy(
        scope: SearchBudgetScope,
        search_evaluations: usize,
        rel_tolerance: f64,
        abs_tolerance: f64,
        seed: Option<u64>,
    ) -> Option<Self> {
        Some(Self {
            schema: SEARCH_BUDGET_SCHEMA.to_string(),
            scope,
            search_evaluations: NonZeroUsize::new(search_evaluations)?,
            validation_evaluations: None,
            plateau: None,
            seed,
            latency_budget_ms: None,
            precision: SearchPrecision::Standard,
            rel_tolerance,
            abs_tolerance,
        })
    }

    /// Reject unknown schemas and meaningless numeric policy values.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SEARCH_BUDGET_SCHEMA {
            return Err(format!(
                "unsupported search budget schema '{}' (expected {SEARCH_BUDGET_SCHEMA})",
                self.schema
            ));
        }
        for (name, value) in [
            ("rel_tolerance", self.rel_tolerance),
            ("abs_tolerance", self.abs_tolerance),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "search budget {name} must be finite and >= 0, got {value}"
                ));
            }
        }
        if let Some(plateau) = &self.plateau {
            if plateau.metric_id.is_empty() {
                return Err("search budget plateau.metric_id must be non-empty".into());
            }
            if !plateau.min_delta.is_finite() || plateau.min_delta < 0.0 {
                return Err(format!(
                    "search budget plateau.min_delta must be finite and >= 0, got {}",
                    plateau.min_delta
                ));
            }
            if plateau.window_evaluations == 0 {
                return Err("search budget plateau.window_evaluations must be positive".into());
            }
        }
        if self.precision == SearchPrecision::HighPrecisionReference {
            if self.seed.is_none() {
                return Err("high-precision reference budgets require an explicit seed".into());
            }
            if self.scope != SearchBudgetScope::Run {
                return Err("high-precision reference budgets require run scope".into());
            }
            if self.validation_evaluations.is_none() {
                return Err(
                    "high-precision reference budgets require a validation allowance".into(),
                );
            }
            if self.plateau.is_none() {
                return Err(
                    "high-precision reference budgets require a physical plateau metric".into(),
                );
            }
        }
        Ok(())
    }
}

/// How a backend interprets the shared tolerance fields. The same
/// `tolerance`/`atolerance` values mean different things per backend;
/// resolved reporting records the interpretation actually used instead
/// of pretending one unit fits all.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum StopUnits {
    /// DE population-spread tolerances, possibly relaxed for adaptive
    /// strategies, with a minimum-convergence-iteration floor.
    PopulationSpread {
        adaptive_relaxed: bool,
        min_convergence_iter: usize,
    },
    /// Absolute fitness tolerance with a stagnation window (CMA-ES).
    FitnessTolAbs { stagnation_window: usize },
    /// Absolute + relative fitness tolerances (COBYLA-style).
    FitnessTolAbsRel,
    /// Budget expressed as derived generations, not evaluations.
    GenerationsDerived {
        population_size: usize,
        max_iter: usize,
    },
}

/// A [`SearchBudgetPolicy`] after presets and defaults are applied:
/// the effective values a run actually used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedSearchBudget {
    pub policy: SearchBudgetPolicy,
    /// Seed in effect, when the executing layer resolved one. The
    /// executing layer owns the default seed; resolution here only
    /// carries an explicitly configured seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_seed: Option<u64>,
    /// Backend stop-unit interpretation, when a backend reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_units: Option<StopUnits>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_policy() -> SearchBudgetPolicy {
        SearchBudgetPolicy::from_legacy(SearchBudgetScope::Run, 50000, 1e-3, 1e-4, Some(42))
            .expect("nonzero budget")
    }

    #[test]
    fn golden_v1_json_round_trips() {
        let policy = sample_policy();
        let json = serde_json::to_string(&policy).unwrap();
        assert!(json.contains("autoeq.search_budget/v1"));
        let decoded: SearchBudgetPolicy = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, policy);
        assert!(decoded.validate().is_ok());
    }

    #[test]
    fn unknown_schema_and_bad_numbers_are_rejected() {
        let mut policy = sample_policy();
        policy.schema = "autoeq.search_budget/v99".into();
        assert!(policy.validate().is_err());
        let mut policy = sample_policy();
        policy.rel_tolerance = f64::NAN;
        assert!(policy.validate().is_err());
        let mut policy = sample_policy();
        policy.plateau = Some(PlateauPolicy {
            metric_id: "erb".into(),
            min_delta: 0.05,
            window_evaluations: 0,
        });
        assert!(policy.validate().is_err());
    }

    #[test]
    fn high_precision_requires_seed_run_validation_and_plateau() {
        let mut policy = sample_policy();
        policy.precision = SearchPrecision::HighPrecisionReference;
        assert!(policy.validate().is_err(), "missing validation + plateau");
        policy.validation_evaluations = NonZeroUsize::new(64);
        policy.plateau = Some(PlateauPolicy {
            metric_id: "glasberg-moore-erb-rate-1990-v1".into(),
            min_delta: 0.05,
            window_evaluations: 256,
        });
        assert!(policy.validate().is_ok());
        policy.seed = None;
        assert!(policy.validate().is_err(), "missing seed");
    }
}
