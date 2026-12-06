
use super::helpers::compromise_pick;
use super::helpers::knee_pick;
use super::helpers::shuffled_order;
use super::helpers::validate_front;
use super::types::Candidate;
use crate::roomeq_qa::registry::DecisionCaseSpec;
use autoeq_optim::optim::pareto::{ParetoFilter, extract_non_dominated};

/// Canonical NSGA-II pool: 5 Pareto-optimal points plus 3 dominated decoys.
pub(super) fn nsga2_pool() -> Vec<Candidate> {
    vec![
        Candidate {
            flatness: 3.20,
            count: 3,
            boost: 1.0,
        },
        Candidate {
            flatness: 2.40,
            count: 5,
            boost: 2.0,
        },
        Candidate {
            flatness: 1.90,
            count: 7,
            boost: 3.0,
        },
        Candidate {
            flatness: 1.70,
            count: 9,
            boost: 5.0,
        },
        Candidate {
            flatness: 1.65,
            count: 11,
            boost: 8.0,
        },
        Candidate {
            flatness: 2.60,
            count: 7,
            boost: 4.0,
        },
        Candidate {
            flatness: 2.00,
            count: 9,
            boost: 6.0,
        },
        Candidate {
            flatness: 3.40,
            count: 5,
            boost: 1.5,
        },
    ]
}

pub(super) fn to_pareto_filters(pool: &[Candidate], three_objective: bool) -> Vec<ParetoFilter> {
    pool.iter()
        .map(|candidate| ParetoFilter {
            params: vec![candidate.flatness, candidate.count as f64],
            flatness_loss: candidate.flatness,
            score_loss: three_objective.then_some(candidate.boost),
            num_filters: candidate.count,
            converged: true,
            physical: None,
        })
        .collect()
}

/// Shared NSGA-II/III decision core: budget-capped pool, seeded shuffle,
/// front validation, non-dominated extraction, compromise pick. Returns the
/// picked canonical pool index plus the front size.
pub(super) fn nsga_decision(
    spec: &DecisionCaseSpec,
    three_objective: bool,
) -> Result<(usize, usize), String> {
    let pool = nsga2_pool();
    if pool.len() > spec.maxeval {
        return Err(format!(
            "candidate pool {} exceeds maxeval budget {}",
            pool.len(),
            spec.maxeval
        ));
    }
    let order = shuffled_order(pool.len(), spec.seed);
    let shuffled: Vec<Candidate> = order.iter().map(|&i| pool[i]).collect();
    let filters = to_pareto_filters(&shuffled, three_objective);
    validate_front(&filters)?;
    let front = extract_non_dominated(&filters);
    if front.is_empty() {
        return Err("non-dominated front is empty".to_string());
    }
    if front.len() > spec.population {
        return Err(format!(
            "front size {} exceeds population budget {}",
            front.len(),
            spec.population
        ));
    }
    // Map the picked front member back to its canonical pool index by value.
    let picked = compromise_pick(&front, three_objective);
    let picked_filter = front[picked];
    let canonical = pool
        .iter()
        .position(|candidate| {
            candidate.flatness == picked_filter.flatness_loss
                && candidate.count == picked_filter.num_filters
        })
        .ok_or_else(|| "compromise pick is not a front member".to_string())?;
    Ok((canonical, front.len()))
}

pub(super) fn pareto_knee_decision(spec: &DecisionCaseSpec) -> Result<(usize, usize), String> {
    let pool = nsga2_pool();
    if pool.len() > spec.maxeval {
        return Err(format!(
            "candidate pool {} exceeds maxeval budget {}",
            pool.len(),
            spec.maxeval
        ));
    }
    let order = shuffled_order(pool.len(), spec.seed);
    let shuffled: Vec<Candidate> = order.iter().map(|&i| pool[i]).collect();
    let filters = to_pareto_filters(&shuffled, false);
    validate_front(&filters)?;
    let front = extract_non_dominated(&filters);
    if front.is_empty() {
        return Err("non-dominated front is empty".to_string());
    }
    if front.len() > spec.population {
        return Err(format!(
            "front size {} exceeds population budget {}",
            front.len(),
            spec.population
        ));
    }
    let picked = knee_pick(&front);
    let picked_filter = front[picked];
    let canonical = pool
        .iter()
        .position(|candidate| {
            candidate.flatness == picked_filter.flatness_loss
                && candidate.count == picked_filter.num_filters
        })
        .ok_or_else(|| "knee pick is not a front member".to_string())?;
    Ok((canonical, front.len()))
}
