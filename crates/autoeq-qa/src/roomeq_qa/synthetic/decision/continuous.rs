
use super::super::helpers::make_multiseat_qa_curve;
use crate::roomeq_qa::registry::{DecisionCaseKind, DecisionCaseSpec};
use roomeq_engine::multiseat::MsoSearchBudget;
use roomeq_model::{AreaScalarisationKind, Curve};

/// Expected-value QA needs an asymmetric response: the canonical fixture is
/// deliberately balanced between a low-frequency dip and peak, making the
/// identity gain the true expected optimum. This fixture keeps the same
/// phase-bearing, two-seat shape but gives sub 1 a repeatable modal excess so
/// a shared gain has a measurable, deterministic improvement.
pub(super) fn continuous_expected_fixture() -> Vec<Vec<Curve>> {
    let flat = |_: f64| 90.0;
    let excess = |f: f64| if f < 60.0 { 96.0 } else { 90.0 };
    vec![
        vec![
            make_multiseat_qa_curve(flat, 0.0, true),
            make_multiseat_qa_curve(flat, 12.0, true),
        ],
        vec![
            make_multiseat_qa_curve(excess, 24.0, true),
            make_multiseat_qa_curve(excess, 36.0, true),
        ],
    ]
}

pub(super) fn continuous_scalarisation(
    spec: &DecisionCaseSpec,
) -> Result<AreaScalarisationKind, String> {
    match spec.kind {
        DecisionCaseKind::ContinuousExpected => Ok(AreaScalarisationKind::ExpectedValue),
        DecisionCaseKind::ContinuousCvar => {
            let alpha = spec
                .cvar_alpha
                .ok_or_else(|| "cvar_alpha missing".to_string())?;
            if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
                return Err("cvar_alpha out of (0, 1]".to_string());
            }
            Ok(AreaScalarisationKind::Cvar { alpha })
        }
        DecisionCaseKind::ContinuousWorstCase => Ok(AreaScalarisationKind::WorstCase {
            inner_maxiter: spec.inner_maxiter,
            inner_seed: spec.inner_seed,
        }),
        other => Err(format!("{other:?} is not a continuous-area kind")),
    }
}

pub(super) fn continuous_objective_name(spec: &DecisionCaseSpec) -> &'static str {
    match spec.kind {
        DecisionCaseKind::ContinuousExpected => "expected",
        DecisionCaseKind::ContinuousCvar => "cvar",
        DecisionCaseKind::ContinuousWorstCase => "worst_case",
        _ => "continuous",
    }
}

pub(super) fn continuous_search_budget(spec: &DecisionCaseSpec) -> MsoSearchBudget {
    MsoSearchBudget {
        max_duration: (spec.kind == DecisionCaseKind::ContinuousWorstCase).then(|| {
            // Reserve a small, deterministic margin for the mandatory
            // baseline/final verification that follows the outer search.
            std::time::Duration::from_millis(spec.timeout_ms.saturating_sub(1_000))
        }),
        ..Default::default()
    }
}
