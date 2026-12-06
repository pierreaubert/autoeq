
use super::super::consts::SAMPLE_RATE;
use super::super::helpers::make_multiseat_qa_curve;
use super::super::types::TestResult;
use crate::roomeq_qa::registry::{QaTier, load_registry};
use autoeq_optim::optim::pareto::ParetoFilter;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use roomeq_model::{Curve, MultiSeatConfig, MultiSeatStrategy};
use std::sync::OnceLock;

/// Canonical shared 2-sub x 2-seat phase-bearing fixture. Built once,
/// immutable, and reused by every engine-backed decision test so the matrix
/// shares one allocation instead of rebuilding curves per row.
pub fn canonical_fixture() -> &'static Vec<Vec<Curve>> {
    static FIXTURE: OnceLock<Vec<Vec<Curve>>> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let flat = |_: f64| 90.0;
        let dipped = |f: f64| if f < 60.0 { 84.0 } else { 90.0 };
        let peaked = |f: f64| if f < 60.0 { 96.0 } else { 90.0 };
        vec![
            vec![
                make_multiseat_qa_curve(flat, 0.0, true),
                make_multiseat_qa_curve(dipped, 12.0, true),
            ],
            vec![
                make_multiseat_qa_curve(peaked, 24.0, true),
                make_multiseat_qa_curve(flat, 36.0, true),
            ],
        ]
    })
}

/// Shared synthetic modal-phase fixture: narrow room-mode bumps whose height
/// varies per seat, with phase. Drives the `ModalBasis` regression cases.
pub fn modal_fixture() -> &'static Vec<Vec<Curve>> {
    static FIXTURE: OnceLock<Vec<Vec<Curve>>> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let modal = |peak_db: f64, center_hz: f64| {
            move |f: f64| {
                let width = 6.0;
                let bump = peak_db * (-((f - center_hz) / width).powi(2)).exp();
                90.0 + bump
            }
        };
        vec![
            vec![
                make_multiseat_qa_curve(modal(9.0, 45.0), 0.0, true),
                make_multiseat_qa_curve(modal(5.0, 45.0), 20.0, true),
            ],
            vec![
                make_multiseat_qa_curve(modal(7.0, 72.0), 150.0, true),
                make_multiseat_qa_curve(modal(4.0, 72.0), -150.0, true),
            ],
        ]
    })
}

/// Deterministic sized fixture for non-canonical seat/sub counts.
pub(super) fn sized_fixture(subs: usize, seats: usize) -> Vec<Vec<Curve>> {
    if subs == 2 && seats == 2 {
        return canonical_fixture().clone();
    }
    let flat = |_: f64| 90.0;
    (0..subs)
        .map(|sub| {
            (0..seats)
                .map(|seat| {
                    let offset = (sub * seats + seat) as f64;
                    let shaped = move |f: f64| {
                        flat(f) + 4.0 * ((f / 25.0 + offset).sin())
                            - 3.0 * ((f / 60.0 + offset * 0.5).cos())
                    };
                    make_multiseat_qa_curve(shaped, 15.0 * offset, true)
                })
                .collect()
        })
        .collect()
}

/// 1-D seat coordinates spread over the unit listening line.
pub(super) fn seat_positions_1d(seats: usize) -> Vec<Vec<f64>> {
    (0..seats)
        .map(|i| {
            vec![if seats > 1 {
                i as f64 / (seats - 1) as f64
            } else {
                0.5
            }]
        })
        .collect()
}

/// Reject empty fronts and non-finite entries before any decision logic.
pub(super) fn validate_front(filters: &[ParetoFilter]) -> Result<(), String> {
    if filters.is_empty() {
        return Err("front is empty".to_string());
    }
    for (index, filter) in filters.iter().enumerate() {
        let score = filter.score_loss.unwrap_or(0.0);
        if !filter.flatness_loss.is_finite() || !score.is_finite() || filter.num_filters == 0 {
            return Err(format!("front entry {index} is invalid"));
        }
    }
    Ok(())
}

/// Deterministic order-invariant shuffle of candidate indices.
pub(super) fn shuffled_order(len: usize, seed: u64) -> Vec<usize> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..len).collect();
    for i in (1..len).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }
    order
}

/// Normalized distance-to-ideal compromise over a non-dominated front.
/// Iterates canonical order with strict improvement so the pick is invariant
/// to input shuffling. `three_objective` selects the NSGA-III (flatness,
/// count, boost) space; otherwise NSGA-II (flatness, count).
pub(super) fn compromise_pick(front: &[&ParetoFilter], three_objective: bool) -> usize {
    let flat = |filter: &&ParetoFilter| filter.flatness_loss;
    let count = |filter: &&ParetoFilter| filter.num_filters as f64;
    let boost = |filter: &&ParetoFilter| filter.score_loss.unwrap_or(0.0);
    let normalize = |value: f64, min: f64, max: f64| {
        if max > min {
            (value - min) / (max - min)
        } else {
            0.0
        }
    };
    let (flat_min, flat_max) = front
        .iter()
        .map(flat)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        });
    let (count_min, count_max) = front
        .iter()
        .map(count)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        });
    let (boost_min, boost_max) = front
        .iter()
        .map(boost)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        });
    // Canonical order first: with strict improvement the pick is then a pure
    // function of front values, invariant to input shuffling.
    let mut order: Vec<usize> = (0..front.len()).collect();
    order.sort_by(|&a, &b| {
        front[a]
            .flatness_loss
            .total_cmp(&front[b].flatness_loss)
            .then(front[a].num_filters.cmp(&front[b].num_filters))
    });
    let mut best = order[0];
    let mut best_distance = f64::INFINITY;
    for &position in &order {
        let filter = front[position];
        let mut distance = normalize(flat(&filter), flat_min, flat_max).powi(2)
            + normalize(count(&filter), count_min, count_max).powi(2);
        if three_objective {
            distance += normalize(boost(&filter), boost_min, boost_max).powi(2);
        }
        if distance < best_distance {
            best_distance = distance;
            best = position;
        }
    }
    best
}

/// Knee pick: front member with max perpendicular distance to the chord
/// between the flatness/count extremes (2-objective space).
pub(super) fn knee_pick(front: &[&ParetoFilter]) -> usize {
    let flat: Vec<f64> = front.iter().map(|filter| filter.flatness_loss).collect();
    let count: Vec<f64> = front
        .iter()
        .map(|filter| filter.num_filters as f64)
        .collect();
    let (flat_min, flat_max) = flat
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &value| {
            (lo.min(value), hi.max(value))
        });
    let (count_min, count_max) = count
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &value| {
            (lo.min(value), hi.max(value))
        });
    let normalize = |value: f64, min: f64, max: f64| {
        if max > min {
            (value - min) / (max - min)
        } else {
            0.0
        }
    };
    // Sort by flatness so the chord endpoints are the objective extremes
    // regardless of input order; the pick is then order-invariant.
    let mut order: Vec<usize> = (0..front.len()).collect();
    order.sort_by(|&a, &b| {
        flat[a]
            .total_cmp(&flat[b])
            .then(count[a].total_cmp(&count[b]))
    });
    let ax = normalize(flat[order[0]], flat_min, flat_max);
    let ay = normalize(count[order[0]], count_min, count_max);
    let bx = normalize(flat[order[front.len() - 1]], flat_min, flat_max);
    let by = normalize(count[order[front.len() - 1]], count_min, count_max);
    let chord = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt().max(1e-12);
    let mut best = order[0];
    let mut best_distance = f64::NEG_INFINITY;
    for &position in &order {
        let px = normalize(flat[position], flat_min, flat_max);
        let py = normalize(count[position], count_min, count_max);
        let distance = ((bx - ax) * (ay - py) - (ax - px) * (by - ay)).abs() / chord;
        if distance > best_distance {
            best_distance = distance;
            best = position;
        }
    }
    best
}

pub(super) fn fail(name: String, reason: String) -> TestResult {
    TestResult {
        name,
        passed: false,
        pre_score: 0.0,
        post_score: 0.0,
        epa_preference: None,
        reason,
    }
}

pub(super) fn discrete_config(strategy: MultiSeatStrategy) -> MultiSeatConfig {
    MultiSeatConfig {
        enabled: true,
        strategy,
        primary_seat: 0,
        max_deviation_db: 6.0,
        ..Default::default()
    }
}

pub(super) fn check_realization(
    name: &str,
    result: &roomeq_engine::multiseat::MultiSeatOptimizationResult,
    subs: usize,
) -> Result<String, String> {
    if result.polarities.len() != subs || result.allpass_filters.len() != subs {
        return Err(format!(
            "final realization has polarities={} allpass_rows={} for {subs} subs",
            result.polarities.len(),
            result.allpass_filters.len(),
        ));
    }
    if result
        .allpass_filters
        .iter()
        .flatten()
        .any(|&(frequency, q)| {
            !frequency.is_finite()
                || frequency <= 0.0
                || frequency >= SAMPLE_RATE / 2.0
                || !q.is_finite()
                || q <= 0.0
        })
    {
        return Err("final realization contains invalid all-pass frequency/Q".into());
    }
    if result.gains.len() != subs || result.delays.len() != subs {
        return Err(format!(
            "final realization has gains={} delays={} for {subs} subs",
            result.gains.len(),
            result.delays.len()
        ));
    }
    if !result
        .gains
        .iter()
        .chain(result.delays.iter())
        .all(|v| v.is_finite())
    {
        return Err("final realization is non-finite".to_string());
    }
    if !result.objective_before.is_finite() || !result.objective_after.is_finite() {
        return Err("objective is non-finite".to_string());
    }
    if result.gains.first() != Some(&0.0) || result.delays.first() != Some(&0.0) {
        return Err(format!(
            "reference sub moved: gains={:?} delays={:?}",
            result.gains, result.delays
        ));
    }
    Ok(format!(
        "{} {:.3} -> {:.3}",
        name, result.objective_before, result.objective_after
    ))
}

/// Number of decision rows for one tier without running anything (keeps the
/// reported guard total in sync with the executed guards).
pub(in super::super) fn release_decision_case_count(tier: QaTier) -> usize {
    load_registry()
        .map(|registry| registry.decision_cases_for(tier).count())
        .unwrap_or(0)
}
