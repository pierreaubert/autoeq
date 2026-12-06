
use super::area_evaluator::AreaEvaluator;
use super::average::average_perceptual_from_responses;
use super::compute::compute_combined_complex_responses;
use super::compute::compute_combined_responses;
use super::consts::MSO_DE_SEED;
use super::consts::spl_from_complex_responses;
use super::interpolate::evidence_response_to_complex;
use super::interpolate::interpolate_all_measurements;
use super::helpers::sobol_quadrature_points;
use super::helpers::weighted_variance_from_responses;
use super::modal::modal_basis_objective_from_responses;
use super::modal_basis::build_modal_basis;
use super::mso::mso_bounds;
use super::mso::mso_objective_breakdown;
use super::mso::mso_objective_regressed;
use super::mso_objective_context::MsoObjectiveContext;
use super::mso_search_budget::{
    MSO_STALL_IMPROVEMENT_TOLERANCE, MsoSearchBudget, MsoSearchReport, is_cancelled, search_started,
};
use super::mso_search_options::MsoSearchOptions;
use super::mso_search_options::decode_mso_params;
use super::multi_seat_measurements::MultiSeatMeasurements;
use super::multi_seat_measurements::create_eval_frequency_grid;
use super::objective::objective_from_responses;
use super::objective::objective_name;
use super::primary::primary_constrained_from_responses;
use super::simple_rng::SimpleRng;
use super::types::ModalBasis;
use super::types::MsoSolution;
use super::types::MultiSeatOptimizationResult;
use super::types::log_mso_regression_breakdown;
use super::types::mso_resource_penalty;
use crate::error::{AutoeqError, Result};
use log::{debug, info, warn};
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::{AreaPriorKind, MultiSeatConfig, MultiSeatStrategy};

#[cfg(test)]
mod expected_grid;

#[path = "optimize/helpers.rs"]
mod helpers;

use helpers::enforce_continuous_area_model_validation;

/// Optimize subwoofer gains and delays for minimum variance across seats
///
/// # Algorithm
/// 1. Load measurements for each sub at each seat position
/// 2. For each delay/gain candidate:
///    - Compute combined response at each seat
///    - Calculate std dev of SPL across seats
/// 3. Minimize variance loss function
///
/// # Arguments
/// * `measurements` - Multi-seat measurements
/// * `config` - Multi-seat optimization configuration
/// * `freq_range` - Frequency range for optimization (min_hz, max_hz)
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Multi-seat optimization result
pub fn optimize_multiseat(
    measurements: &MultiSeatMeasurements,
    config: &MultiSeatConfig,
    freq_range: (f64, f64),
    sample_rate: f64,
) -> Result<MultiSeatOptimizationResult> {
    if let Some(weights) = config.seat_weights.as_ref()
        && weights.len() != measurements.num_seats
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "multi_seat.seat_weights has {} entries, expected {} seats",
                weights.len(),
                measurements.num_seats
            ),
        });
    }
    let (min_freq, max_freq) = freq_range;
    let Some((common_min, common_max)) = crate::analysis::frequency_grid::common_frequency_range(
        measurements.measurements.iter().flat_map(|sub| sub.iter()),
    ) else {
        return Err(AutoeqError::InvalidMeasurement {
            message: "MSO measurements do not share a valid overlapping frequency range"
                .to_string(),
        });
    };
    let eval_min = min_freq.max(common_min);
    let eval_max = max_freq.min(common_max);
    if eval_min >= eval_max {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "MSO frequency range [{:.1}, {:.1}] Hz does not overlap all measurements [{:.1}, {:.1}] Hz",
                min_freq, max_freq, common_min, common_max
            ),
        });
    }

    if config.strategy == MultiSeatStrategy::PrimaryWithConstraints
        && config.primary_seat >= measurements.num_seats
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "primary_seat {} out of range (only {} seats)",
                config.primary_seat, measurements.num_seats
            ),
        });
    }

    if config.strategy == MultiSeatStrategy::ContinuousArea {
        return Err(AutoeqError::InvalidConfiguration {
            message: "MultiSeatStrategy::ContinuousArea must be invoked via \
                      optimize_multiseat_continuous_area; the discrete-seats \
                      entry point cannot integrate over a continuous prior"
                .to_string(),
        });
    }

    // Create common frequency grid
    let freqs = create_eval_frequency_grid(measurements, eval_min, eval_max);

    // Interpolate all measurements to common grid
    let interpolated = interpolate_all_measurements(measurements, &freqs)?;

    // Initial state: no gain adjustment, no delay
    let initial_gains = vec![0.0; measurements.num_subs];
    let initial_delays = vec![0.0; measurements.num_subs];
    let initial_polarities = vec![false; measurements.num_subs];
    let initial_allpass_filters = vec![Vec::new(); measurements.num_subs];

    let initial_complex_responses = compute_combined_complex_responses(
        &interpolated,
        &freqs,
        &initial_gains,
        &initial_delays,
        &initial_polarities,
        &initial_allpass_filters,
        sample_rate,
        eval_min,
        eval_max,
    );
    let initial_responses = spl_from_complex_responses(&initial_complex_responses);
    let mut objective_context =
        MsoObjectiveContext::from_baseline_with_freqs(&initial_responses, Some(&freqs));
    let mut seat_weights = config
        .seat_weights
        .as_ref()
        .filter(|weights| weights.len() == measurements.num_seats)
        .cloned()
        .unwrap_or_else(|| vec![1.0; measurements.num_seats]);
    if config.strategy == MultiSeatStrategy::PrimaryWithConstraints
        && config.primary_seat < seat_weights.len()
    {
        seat_weights[config.primary_seat] *= config.primary_seat_weight.max(0.0);
    }
    for weight in &mut seat_weights {
        if !weight.is_finite() || *weight < 0.0 {
            *weight = 0.0;
        }
    }
    let weight_sum: f64 = seat_weights.iter().sum();
    if weight_sum > f64::EPSILON {
        for weight in &mut seat_weights {
            *weight /= weight_sum;
        }
        objective_context.seat_weights = seat_weights;
    }
    let variance_before =
        weighted_variance_from_responses(&initial_responses, &objective_context.seat_weights);
    let modal_basis = if config.strategy == MultiSeatStrategy::ModalBasis {
        let basis = build_modal_basis(&interpolated, &freqs, eval_min, eval_max);
        if basis.modes.is_empty() {
            return Err(AutoeqError::InvalidMeasurement {
                message: "Modal-basis multi-seat optimization could not extract any non-common complex seat modes from the selected frequency range; check that each sub/seat measurement has valid phase and non-identical complex responses".to_string(),
            });
        }
        info!(
            "  Modal-basis SFM retained {} modes ({:.1}% snapshot energy)",
            basis.modes.len(),
            basis.retained_energy * 100.0
        );
        Some(basis)
    } else {
        None
    };
    let objective_before = if let Some(basis) = modal_basis.as_ref() {
        modal_basis_objective_from_responses(
            &initial_complex_responses,
            &initial_responses,
            basis,
            &objective_context,
        )
    } else {
        objective_from_responses(
            &initial_responses,
            config.strategy.clone(),
            config.primary_seat,
            config.max_deviation_db,
            Some(&objective_context),
        )
    };

    info!(
        "  Initial variance across {} seats: {:.2} dB",
        measurements.num_seats, variance_before
    );

    let options = MsoSearchOptions::from_config(config, eval_min, eval_max)
        .with_measurement_resolution(measurements, sample_rate);
    // Optimize based on strategy
    let (optimal_gains, optimal_delays, optimal_polarities, optimal_allpass_filters) = match config
        .strategy
    {
        MultiSeatStrategy::MinimizeVariance => optimize_minimize_variance(
            &interpolated,
            &freqs,
            measurements.num_subs,
            options,
            sample_rate,
            eval_min,
            eval_max,
            &objective_context,
        ),
        MultiSeatStrategy::Average => optimize_average_response(
            &interpolated,
            &freqs,
            measurements.num_subs,
            options,
            sample_rate,
            eval_min,
            eval_max,
            &objective_context,
        ),
        MultiSeatStrategy::PrimaryWithConstraints => optimize_primary_with_constraints(
            &interpolated,
            &freqs,
            measurements.num_subs,
            options,
            sample_rate,
            config.primary_seat,
            config.max_deviation_db,
            eval_min,
            eval_max,
            &objective_context,
        ),
        MultiSeatStrategy::ModalBasis => {
            let modal_basis =
                modal_basis
                    .as_ref()
                    .ok_or_else(|| AutoeqError::InvalidConfiguration {
                        message: "modal-basis strategy requires a constructed modal basis"
                            .to_string(),
                    })?;
            optimize_modal_basis(
                &interpolated,
                &freqs,
                measurements.num_subs,
                options,
                sample_rate,
                eval_min,
                eval_max,
                modal_basis,
                &objective_context,
            )
        }
        MultiSeatStrategy::ContinuousArea => {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ContinuousArea must be run through optimize_multiseat_continuous_area"
                    .to_string(),
            });
        }
    };

    let final_complex_responses = compute_combined_complex_responses(
        &interpolated,
        &freqs,
        &optimal_gains,
        &optimal_delays,
        &optimal_polarities,
        &optimal_allpass_filters,
        sample_rate,
        eval_min,
        eval_max,
    );
    let final_responses = spl_from_complex_responses(&final_complex_responses);
    let mut variance_after =
        weighted_variance_from_responses(&final_responses, &objective_context.seat_weights);
    let mut objective_after = if let Some(basis) = modal_basis.as_ref() {
        modal_basis_objective_from_responses(
            &final_complex_responses,
            &final_responses,
            basis,
            &objective_context,
        )
    } else {
        objective_from_responses(
            &final_responses,
            config.strategy.clone(),
            config.primary_seat,
            config.max_deviation_db,
            Some(&objective_context),
        )
    };
    let mut final_gains = optimal_gains;
    let mut final_delays = optimal_delays;
    let mut final_polarities = optimal_polarities;
    let mut final_allpass_filters = optimal_allpass_filters;

    if mso_objective_regressed(objective_before, objective_after) {
        let before_breakdown = mso_objective_breakdown(
            &initial_responses,
            Some(&initial_complex_responses),
            modal_basis.as_ref(),
            &objective_context,
            config,
        );
        let after_breakdown = mso_objective_breakdown(
            &final_responses,
            Some(&final_complex_responses),
            modal_basis.as_ref(),
            &objective_context,
            config,
        );
        warn!(
            "  MSO result rejected: {} regressed {:.6} -> {:.6}; keeping identity gain/delay/polarity/all-pass state",
            objective_name(config.strategy.clone()),
            objective_before,
            objective_after
        );
        log_mso_regression_breakdown(before_breakdown, after_breakdown);
        final_gains = initial_gains;
        final_delays = initial_delays;
        final_polarities = initial_polarities;
        final_allpass_filters = initial_allpass_filters;
        objective_after = objective_before;
        variance_after = variance_before;
    }

    let objective_improvement_db = objective_before - objective_after;
    let variance_improvement_db = variance_before - variance_after;
    let objective_name = objective_name(config.strategy.clone()).to_string();

    info!(
        "  Optimized {}: {:.2} -> {:.2} dB (improvement: {:.2} dB); variance: {:.2} -> {:.2} dB ({:.2} dB)",
        objective_name,
        objective_before,
        objective_after,
        objective_improvement_db,
        variance_before,
        variance_after,
        variance_improvement_db
    );

    Ok(MultiSeatOptimizationResult {
        gains: final_gains,
        delays: final_delays,
        polarities: final_polarities,
        allpass_filters: final_allpass_filters,
        strategy: config.strategy.clone(),
        objective_name,
        objective_before,
        objective_after,
        objective_improvement_db,
        variance_before,
        variance_after,
        variance_improvement_db,
        improvement_db: objective_improvement_db,
    })
}

#[allow(
    clippy::type_complexity,
    reason = "extracting a type alias for this dyn Fn requires explicit lifetimes that pollute every call site"
)]
pub(super) fn optimize_continuous_mso(
    num_subs: usize,
    options: MsoSearchOptions,
    eval: &dyn Fn(&[f64], &[f64], &[bool], &[Vec<(f64, f64)>]) -> f64,
) -> MsoSolution {
    optimize_continuous_mso_with_budget(num_subs, options, &MsoSearchBudget::default(), eval).0
}

/// Deterministic parallel continuous MSO differential-evolution search for
/// pure `Sync` discrete-seat objectives.
///
/// Pre-draws each generation's trial vectors deterministically on the calling
/// thread, evaluates candidates in parallel across scoped worker threads, and
/// stops early once the best loss stalls for 40 consecutive generations.
fn optimize_continuous_mso_parallel(
    num_subs: usize,
    options: MsoSearchOptions,
    eval: &(impl Fn(&[f64], &[f64], &[bool], &[Vec<(f64, f64)>]) -> f64 + Sync),
) -> MsoSolution {
    if num_subs <= 1 {
        return (
            vec![0.0; num_subs],
            vec![0.0; num_subs],
            vec![false; num_subs],
            vec![Vec::new(); num_subs],
        );
    }

    let (lower, upper) = mso_bounds(num_subs, options);
    let dims = lower.len();
    let population_size = (dims * 24).max(48);
    let generations = (120 + dims * 30).max(200);
    let mutation = 0.7;
    let crossover = 0.9;
    let stall_limit = 40usize;
    let seed = MSO_DE_SEED ^ (num_subs as u64);
    let mut rng = SimpleRng::new(seed);

    let mut population = vec![vec![0.0_f64; dims]; population_size];
    for dim in 0..dims {
        population[0][dim] = population[0][dim].clamp(lower[dim], upper[dim]);
    }
    for individual in population.iter_mut().skip(1) {
        for dim in 0..dims {
            individual[dim] = rng.range_f64(lower[dim], upper[dim]);
        }
    }

    let score_vec = |vec: &[f64], is_identity: bool| -> f64 {
        let (gains, delays, polarities, mut allpass_filters) =
            decode_mso_params(vec, num_subs, options);
        if is_identity && options.allpass_filters_per_sub > 0 {
            allpass_filters = vec![Vec::new(); num_subs];
        }
        let s = eval(&gains, &delays, &polarities, &allpass_filters);
        if s.is_finite() { s } else { f64::INFINITY }
    };

    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);

    let score_batch = |items: &[Vec<f64>], first_is_identity: bool| -> Vec<f64> {
        let count = items.len();
        let active_workers = workers.min(count).max(1);
        if active_workers <= 1 || count < 16 {
            return items
                .iter()
                .enumerate()
                .map(|(idx, cand)| score_vec(cand, first_is_identity && idx == 0))
                .collect();
        }
        let mut out = vec![f64::INFINITY; count];
        let chunk_size = count.div_ceil(active_workers);
        std::thread::scope(|scope| {
            let mut offset = 0usize;
            for out_chunk in out.chunks_mut(chunk_size) {
                let len = out_chunk.len();
                let in_chunk = &items[offset..offset + len];
                let chunk_start = offset;
                offset += len;
                scope.spawn(move || {
                    for (local_idx, (dst, cand)) in
                        out_chunk.iter_mut().zip(in_chunk.iter()).enumerate()
                    {
                        *dst = score_vec(cand, first_is_identity && chunk_start + local_idx == 0);
                    }
                });
            }
        });
        out
    };

    let mut scores = score_batch(&population, true);
    let mut best_loss = scores
        .iter()
        .fold(f64::INFINITY, |best, &score| best.min(score));
    let mut stall_count = 0usize;
    let mut trials: Vec<Vec<f64>> = Vec::with_capacity(population_size.saturating_sub(1));

    for _ in 0..generations {
        trials.clear();
        for target_idx in 1..population_size {
            let mut a;
            let mut b;
            let mut c;
            loop {
                a = rng.index(population_size);
                if a != target_idx {
                    break;
                }
            }
            loop {
                b = rng.index(population_size);
                if b != target_idx && b != a {
                    break;
                }
            }
            loop {
                c = rng.index(population_size);
                if c != target_idx && c != a && c != b {
                    break;
                }
            }
            let forced_dim = rng.index(dims);
            let mut trial = population[target_idx].clone();
            for dim in 0..dims {
                if dim == forced_dim || rng.next_f64() < crossover {
                    let value =
                        population[a][dim] + mutation * (population[b][dim] - population[c][dim]);
                    trial[dim] = value.clamp(lower[dim], upper[dim]);
                }
            }
            trials.push(trial);
        }

        let trial_scores = score_batch(&trials, false);

        for (offset, (trial, trial_score)) in trials.drain(..).zip(trial_scores).enumerate() {
            let target_idx = offset + 1;
            if trial_score < scores[target_idx] {
                population[target_idx] = trial;
                scores[target_idx] = trial_score;
            }
        }

        let generation_best = scores
            .iter()
            .fold(f64::INFINITY, |best, &score| best.min(score));
        if generation_best + 1e-6 < best_loss {
            best_loss = generation_best;
            stall_count = 0;
        } else {
            stall_count += 1;
            if stall_count >= stall_limit {
                break;
            }
        }
    }

    let (best_idx, _) = scores
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, score)| (idx, *score))
        .unwrap_or((0, f64::INFINITY));

    let (best_gains, best_delays, best_polarities, mut best_allpass_filters) =
        decode_mso_params(&population[best_idx], num_subs, options);
    if best_idx == 0 && options.allpass_filters_per_sub > 0 {
        best_allpass_filters = vec![Vec::new(); num_subs];
    }
    (best_gains, best_delays, best_polarities, best_allpass_filters)
}

/// Budget-aware continuous MSO differential-evolution search.
///
/// With `MsoSearchBudget::default()` this reproduces the historical hardcoded
/// schedule exactly (population `(dims*24).max(48)`, generations
/// `(120+dims*30).max(200)`, mutation 0.7, crossover 0.9, seed
/// `MSO_DE_SEED ^ num_subs`). Set budget fields to cap area-loss evaluations,
/// wall-clock time, or nested worst-case cost; override the seed; stop on
/// convergence stall; or cancel cooperatively. Consumed work is reported in
/// the returned [`MsoSearchReport`].
#[allow(
    clippy::type_complexity,
    reason = "extracting a type alias for this dyn Fn requires explicit lifetimes that pollute every call site"
)]
pub(super) fn optimize_continuous_mso_with_budget(
    num_subs: usize,
    options: MsoSearchOptions,
    budget: &MsoSearchBudget,
    eval: &dyn Fn(&[f64], &[f64], &[bool], &[Vec<(f64, f64)>]) -> f64,
) -> (MsoSolution, MsoSearchReport) {
    let started = search_started();
    let report =
        |evaluations: usize, generations_run: usize, best_loss: f64, stop_reason: &'static str| {
            MsoSearchReport {
                evaluations,
                generations_run,
                best_loss,
                stopped_early: stop_reason != "completed",
                stop_reason,
                elapsed: started.elapsed(),
            }
        };
    if num_subs <= 1 {
        return (
            (
                vec![0.0; num_subs],
                vec![0.0; num_subs],
                vec![false; num_subs],
                vec![Vec::new(); num_subs],
            ),
            report(0, 0, f64::INFINITY, "completed"),
        );
    }

    let (lower, upper) = mso_bounds(num_subs, options);
    let dims = lower.len();
    let population_size = (dims * 24).max(48);
    let generations = (120 + dims * 30).max(200);
    let mutation = 0.7;
    let crossover = 0.9;
    let seed = budget.seed.unwrap_or(MSO_DE_SEED ^ (num_subs as u64));
    let mut rng = SimpleRng::new(seed);

    let evaluations = std::cell::Cell::new(0_usize);
    let eval_limit = budget.max_evaluations.unwrap_or(usize::MAX);
    let requested_stop = || {
        if is_cancelled(budget) {
            Some("cancelled")
        } else if budget
            .max_duration
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            Some("time_budget")
        } else if evaluations.get() >= eval_limit {
            Some("evaluation_budget")
        } else {
            None
        }
    };
    // Score one candidate, counting the evaluation. Exhausted budgets score
    // +infinity without calling the (potentially very expensive, worst-case
    // nesting) area evaluator.
    let score_candidate = |gains: &[f64],
                           delays: &[f64],
                           polarities: &[bool],
                           allpass_filters: &[Vec<(f64, f64)>]|
     -> f64 {
        if evaluations.get() >= eval_limit {
            return f64::INFINITY;
        }
        evaluations.set(evaluations.get() + 1);
        let score = eval(gains, delays, polarities, allpass_filters);
        if score.is_finite() {
            score
        } else {
            f64::INFINITY
        }
    };

    let mut population = vec![vec![0.0_f64; dims]; population_size];
    for dim in 0..dims {
        population[0][dim] = f64::clamp(population[0][dim], lower[dim], upper[dim]);
    }
    for individual in population.iter_mut().skip(1) {
        for dim in 0..dims {
            individual[dim] = rng.range_f64(lower[dim], upper[dim]);
        }
    }

    let mut scores = vec![f64::INFINITY; population_size];
    let mut stop_reason = "completed";
    for (index, params) in population.iter().enumerate() {
        if let Some(reason) = requested_stop() {
            stop_reason = reason;
            break;
        }
        let (gains, delays, polarities, allpass_filters) =
            decode_mso_params(params, num_subs, options);
        // The seeded all-zero vector is the identity anchor.  Its
        // clamped all-pass coordinates are only bounds artefacts; score
        // that candidate with no all-pass filters so regression guards
        // compare against the true unprocessed response.
        let score = if index == 0 && options.allpass_filters_per_sub > 0 {
            score_candidate(&gains, &delays, &polarities, &vec![Vec::new(); num_subs])
        } else {
            score_candidate(&gains, &delays, &polarities, &allpass_filters)
        };
        scores[index] = score;
    }
    let mut best_loss = scores
        .iter()
        .fold(f64::INFINITY, |best, score| best.min(*score));
    let mut stall_count = 0_usize;
    let mut generations_run = 0_usize;

    'generations: for _ in 0..generations {
        if stop_reason != "completed" {
            break;
        }
        if let Some(reason) = requested_stop() {
            stop_reason = reason;
            break;
        }
        // Keep candidate zero pinned as the exact no-processing anchor. Its
        // all-pass coordinates are bounds artefacts decoded as identity only
        // for scoring/reporting, so mutating this slot would lose that
        // correspondence and could discard a valid optimized all-pass result.
        for target_idx in 1..population_size {
            if let Some(reason) = requested_stop() {
                stop_reason = reason;
                break 'generations;
            }
            let mut a;
            let mut b;
            let mut c;
            loop {
                a = rng.index(population_size);
                if a != target_idx {
                    break;
                }
            }
            loop {
                b = rng.index(population_size);
                if b != target_idx && b != a {
                    break;
                }
            }
            loop {
                c = rng.index(population_size);
                if c != target_idx && c != a && c != b {
                    break;
                }
            }

            let forced_dim = rng.index(dims);
            let mut trial = population[target_idx].clone();
            for dim in 0..dims {
                if dim == forced_dim || rng.next_f64() < crossover {
                    let value =
                        population[a][dim] + mutation * (population[b][dim] - population[c][dim]);
                    trial[dim] = value.clamp(lower[dim], upper[dim]);
                }
            }

            let (gains, delays, polarities, allpass_filters) =
                decode_mso_params(&trial, num_subs, options);
            let trial_score = score_candidate(&gains, &delays, &polarities, &allpass_filters);
            if trial_score < scores[target_idx] {
                population[target_idx] = trial;
                scores[target_idx] = trial_score;
            }
            if let Some(reason) = requested_stop() {
                stop_reason = reason;
                break 'generations;
            }
        }
        generations_run += 1;
        let generation_best = scores
            .iter()
            .fold(f64::INFINITY, |best, score| best.min(*score));
        if generation_best + MSO_STALL_IMPROVEMENT_TOLERANCE < best_loss {
            best_loss = generation_best;
            stall_count = 0;
        } else {
            stall_count += 1;
            if budget
                .stall_generations
                .is_some_and(|stall| stall_count >= stall)
            {
                stop_reason = "converged";
                break;
            }
        }
    }

    let (best_idx, final_best) = scores
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, score)| (idx, *score))
        .unwrap_or((0, f64::INFINITY));

    let (best_gains, best_delays, best_polarities, mut best_allpass_filters) =
        decode_mso_params(&population[best_idx], num_subs, options);
    if best_idx == 0 && options.allpass_filters_per_sub > 0 {
        best_allpass_filters = vec![Vec::new(); num_subs];
    }
    debug!(
        "  Continuous MSO result: gains={:?}, delays={:?}, polarities={:?}, allpass={:?}, loss={:.4}",
        best_gains, best_delays, best_polarities, best_allpass_filters, final_best
    );

    (
        (
            best_gains,
            best_delays,
            best_polarities,
            best_allpass_filters,
        ),
        report(evaluations.get(), generations_run, final_best, stop_reason),
    )
}

/// Optimize for minimum variance across seats
///
/// The search objective augments pure seat variance with the shared MSO
/// resource penalty (output preservation, headroom pressure, low-extension
/// preservation). Without it, degenerate solutions that *mute* the combined
/// output (e.g. inverting one of two identical subs so both cancel) win on
/// variance alone: silence has zero seat-to-seat variance. The reported
/// before/after objective stays the pure variance metric.
#[allow(clippy::too_many_arguments)]
pub(super) fn optimize_minimize_variance(
    interpolated: &[Vec<Vec<Complex64>>],
    freqs: &Array1<f64>,
    num_subs: usize,
    options: MsoSearchOptions,
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
    objective_context: &MsoObjectiveContext,
) -> MsoSolution {
    optimize_continuous_mso_parallel(
        num_subs,
        options,
        &|gains, delays, polarities, allpass_filters| {
            let r = compute_combined_responses(
                interpolated,
                freqs,
                gains,
                delays,
                polarities,
                allpass_filters,
                sample_rate,
                min_freq,
                max_freq,
            );
            weighted_variance_from_responses(&r, &objective_context.seat_weights)
                + mso_resource_penalty(&r, objective_context)
        },
    )
}

/// Optimize for flattest average response across seats.
/// Unlike `MinimizeVariance` (which makes all seats match each other),
/// this minimizes spectral deviation of the *mean* response so the
#[allow(clippy::too_many_arguments)]
/// average listener hears a tonally flat result.
fn optimize_average_response(
    interpolated: &[Vec<Vec<Complex64>>],
    freqs: &Array1<f64>,
    num_subs: usize,
    options: MsoSearchOptions,
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
    objective_context: &MsoObjectiveContext,
) -> MsoSolution {
    optimize_continuous_mso_parallel(
        num_subs,
        options,
        &|gains, delays, polarities, allpass_filters| {
            let r = compute_combined_responses(
                interpolated,
                freqs,
                gains,
                delays,
                polarities,
                allpass_filters,
                sample_rate,
                min_freq,
                max_freq,
            );
            average_perceptual_from_responses(&r, objective_context)
        },
    )
}

/// Optimize for primary seat with constraints on other seats.
/// Minimizes spectral flatness at `primary_seat` while penalizing
#[allow(clippy::too_many_arguments)]
/// configurations where any other seat deviates from the primary
/// by more than `max_deviation_db` at any frequency.
fn optimize_primary_with_constraints(
    interpolated: &[Vec<Vec<Complex64>>],
    freqs: &Array1<f64>,
    num_subs: usize,
    options: MsoSearchOptions,
    sample_rate: f64,
    primary_seat: usize,
    max_deviation_db: f64,
    min_freq: f64,
    max_freq: f64,
    objective_context: &MsoObjectiveContext,
) -> MsoSolution {
    optimize_continuous_mso_parallel(
        num_subs,
        options,
        &|gains, delays, polarities, allpass_filters| {
            let r = compute_combined_responses(
                interpolated,
                freqs,
                gains,
                delays,
                polarities,
                allpass_filters,
                sample_rate,
                min_freq,
                max_freq,
            );
            primary_constrained_from_responses(
                &r,
                primary_seat,
                max_deviation_db,
                Some(objective_context),
            )
        },
    )
}

/// Optimize a complex modal-basis SFM objective.
///
/// The modal term suppresses non-common complex seat-pressure components
#[allow(clippy::too_many_arguments)]
/// projected onto the dominant room modes extracted from the per-sub/per-seat
/// transfer matrix. Resource penalties preserve output, extension, and
/// headroom so the optimizer cannot win by simply reducing bass energy.
fn optimize_modal_basis(
    interpolated: &[Vec<Vec<Complex64>>],
    freqs: &Array1<f64>,
    num_subs: usize,
    options: MsoSearchOptions,
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
    basis: &ModalBasis,
    objective_context: &MsoObjectiveContext,
) -> MsoSolution {
    optimize_continuous_mso_parallel(
        num_subs,
        options,
        &|gains, delays, polarities, allpass_filters| {
            let complex = compute_combined_complex_responses(
                interpolated,
                freqs,
                gains,
                delays,
                polarities,
                allpass_filters,
                sample_rate,
                min_freq,
                max_freq,
            );
            let spl = spl_from_complex_responses(&complex);
            modal_basis_objective_from_responses(&complex, &spl, basis, objective_context)
        },
    )
}

/// # Errors
///
/// Returns `InvalidConfiguration` if the strategy/area config don't match,
/// if dimensions ∉ {1, 2, 3}, or if the seat-position array length doesn't
/// match the calibration seats. The full model validator
/// (`multi_seat.continuous_area` rules: Gaussian support, CVaR range,
/// quadrature compatibility) is also enforced so the direct API agrees with
/// the CLI path.
pub fn optimize_multiseat_continuous_area(
    measurements: &MultiSeatMeasurements,
    config: &MultiSeatConfig,
    freq_range: (f64, f64),
    sample_rate: f64,
) -> Result<MultiSeatOptimizationResult> {
    optimize_multiseat_continuous_area_with_budget(
        measurements,
        config,
        freq_range,
        sample_rate,
        &MsoSearchBudget::default(),
    )
    .map(|(result, _)| result)
}

/// Optimize with explicit candidate-search limits and consumed-work evidence.
/// Limits apply to the outer search, not measurement preparation or the
/// mandatory baseline/final acoustic evaluations. An in-flight inner search
/// is not interrupted. The report describes the search candidate, while the
/// returned result retains the final acoustic regression gate/identity fallback.
/// A cancelled search is an error, never a deployable best-effort result.
pub fn optimize_multiseat_continuous_area_with_budget(
    measurements: &MultiSeatMeasurements,
    config: &MultiSeatConfig,
    freq_range: (f64, f64),
    sample_rate: f64,
    budget: &MsoSearchBudget,
) -> Result<(MultiSeatOptimizationResult, MsoSearchReport)> {
    if budget.max_inner_iterations == Some(0) {
        return Err(AutoeqError::InvalidConfiguration {
            message: "continuous_area max_inner_iterations must be positive when set".into(),
        });
    }
    if is_cancelled(budget) {
        return Err(AutoeqError::OptimizationFailed {
            message: "continuous_area search cancelled before measurement preparation".into(),
        });
    }
    let area_cfg =
        config
            .continuous_area
            .as_ref()
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: "optimize_multiseat_continuous_area requires \
                      MultiSeatConfig::continuous_area to be set"
                    .to_string(),
            })?;

    if area_cfg.bounds.len() != area_cfg.dimensions {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "continuous_area: bounds length {} does not match dimensions {}",
                area_cfg.bounds.len(),
                area_cfg.dimensions
            ),
        });
    }
    if area_cfg
        .bounds
        .iter()
        .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: "continuous_area bounds must be finite and strictly increasing".into(),
        });
    }
    if !area_cfg.idw_power.is_finite() || area_cfg.idw_power <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "continuous_area idw_power must be finite and positive".into(),
        });
    }
    if area_cfg.seat_positions.len() != measurements.num_seats {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "continuous_area: seat_positions length {} does not match \
                 measurements.num_seats {}",
                area_cfg.seat_positions.len(),
                measurements.num_seats
            ),
        });
    }
    for (i, row) in area_cfg.seat_positions.iter().enumerate() {
        if row.len() != area_cfg.dimensions {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "continuous_area: seat_positions[{}] has length {}, expected {}",
                    i,
                    row.len(),
                    area_cfg.dimensions
                ),
            });
        }
        if row.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!("continuous_area: seat_positions[{i}] must be finite"),
            });
        }
    }
    if let AreaPriorKind::Gaussian {
        mean,
        cov_diag,
        truncation_sigmas,
    } = &area_cfg.prior
        && (mean.len() != area_cfg.dimensions
            || cov_diag.len() != area_cfg.dimensions
            || mean.iter().any(|value| !value.is_finite())
            || cov_diag
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || !truncation_sigmas.is_finite()
            || *truncation_sigmas <= 0.0)
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: "continuous_area Gaussian prior must have finite means, positive finite variances, and positive finite truncation".into(),
        });
    }

    // Full model policy (Gaussian support == bounds, CVaR range, quadrature
    // compatibility, budgets) runs after the local shape checks so the direct
    // API reports the same rejections as the CLI-validated path.
    enforce_continuous_area_model_validation(config)?;

    if config.strategy != MultiSeatStrategy::ContinuousArea {
        return Err(AutoeqError::InvalidConfiguration {
            message: "optimize_multiseat_continuous_area requires \
                      MultiSeatConfig::strategy = ContinuousArea"
                .to_string(),
        });
    }

    match area_cfg.dimensions {
        1 => optimize_continuous_area_dispatch::<1>(
            measurements,
            config,
            freq_range,
            sample_rate,
            budget,
        ),
        2 => optimize_continuous_area_dispatch::<2>(
            measurements,
            config,
            freq_range,
            sample_rate,
            budget,
        ),
        3 => optimize_continuous_area_dispatch::<3>(
            measurements,
            config,
            freq_range,
            sample_rate,
            budget,
        ),
        d => Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "continuous_area: dimensions = {} unsupported (only 1, 2, 3 are dispatched)",
                d
            ),
        }),
    }
}

fn optimize_continuous_area_dispatch<const D: usize>(
    measurements: &MultiSeatMeasurements,
    config: &MultiSeatConfig,
    freq_range: (f64, f64),
    sample_rate: f64,
    budget: &MsoSearchBudget,
) -> Result<(MultiSeatOptimizationResult, MsoSearchReport)> {
    use math_audio_optimisation::continuous_area::{
        AreaScalarisation, Prior, Quadrature, build_quadrature_points,
    };
    use crate::analysis::listening_area::{ListeningArea, ListeningAreaInterpolatorConfig};
    use roomeq_model::{AreaPriorKind, AreaQuadratureKind, AreaScalarisationKind};

    let area_cfg =
        config
            .continuous_area
            .as_ref()
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: "continuous-area strategy requires continuous_area configuration"
                    .to_string(),
            })?;

    // Convert positions to fixed-size arrays.
    let positions: Vec<[f64; D]> = area_cfg
        .seat_positions
        .iter()
        .map(|row| {
            let mut out = [0.0_f64; D];
            out[..D].copy_from_slice(&row[..D]);
            out
        })
        .collect();

    let area = ListeningArea::<D>::new(
        positions,
        measurements.measurements.clone(),
        ListeningAreaInterpolatorConfig {
            idw_power: area_cfg.idw_power,
            ..Default::default()
        },
    )?;

    // Build prior bounds from config.
    let mut bounds_arr = [(0.0_f64, 0.0_f64); D];
    bounds_arr[..D].copy_from_slice(&area_cfg.bounds[..D]);

    let prior: Prior<D> = match &area_cfg.prior {
        AreaPriorKind::Uniform => Prior::Uniform { bounds: bounds_arr },
        AreaPriorKind::Gaussian {
            mean,
            cov_diag,
            truncation_sigmas,
        } => {
            if mean.len() != D || cov_diag.len() != D {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "continuous_area: Gaussian mean/cov_diag length must equal {}",
                        D
                    ),
                });
            }
            let mut mean_arr = [0.0_f64; D];
            let mut cov_arr = [0.0_f64; D];
            mean_arr[..D].copy_from_slice(&mean[..D]);
            cov_arr[..D].copy_from_slice(&cov_diag[..D]);
            Prior::Gaussian {
                mean: mean_arr,
                cov_diag: cov_arr,
                truncation_sigmas: *truncation_sigmas,
            }
        }
    };

    let quadrature: Quadrature<D> = match &area_cfg.quadrature {
        AreaQuadratureKind::Sobol { num_points, seed } => Quadrature::Sobol {
            num_points: *num_points,
            seed: *seed,
        },
        AreaQuadratureKind::LatinHypercube { num_points, seed } => Quadrature::LatinHypercube {
            num_points: *num_points,
            seed: *seed,
        },
        AreaQuadratureKind::GaussLegendre { points_per_axis } => Quadrature::GaussLegendre {
            points_per_axis: *points_per_axis,
        },
    };

    let scalarisation: AreaScalarisation = match &area_cfg.scalarisation {
        AreaScalarisationKind::ExpectedValue => AreaScalarisation::ExpectedValue,
        AreaScalarisationKind::WorstCase {
            inner_maxiter,
            inner_seed,
        } => AreaScalarisation::WorstCase {
            // Bound the nested inner search per outer evaluation: the outer
            // DE multiplies this cost by every area evaluation it runs.
            inner_maxiter: budget
                .max_inner_iterations
                .map_or(*inner_maxiter, |cap| (*inner_maxiter).min(cap).max(1)),
            inner_seed: *inner_seed,
        },
        AreaScalarisationKind::Cvar { alpha } => {
            // The public boundary enforces the model rule (alpha in (0, 1]);
            // reject here as well so the dispatch can never silently clamp
            // an out-of-range tail fraction into a "successful" result.
            if !alpha.is_finite() || *alpha <= 0.0 || *alpha > 1.0 {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!("continuous_area CVaR alpha must be in (0, 1], got {alpha}"),
                });
            }
            AreaScalarisation::Cvar { alpha: *alpha }
        }
    };

    // Pre-compute the Q quadrature points + weights once. WorstCase is the
    // exception: it requires an inner DE search per outer call, so we won't
    // have static points; we'll fall through to a bespoke evaluator below.
    let static_points: Option<(Vec<[f64; D]>, Vec<f64>)> = match &scalarisation {
        AreaScalarisation::WorstCase { .. } => None,
        _ => {
            let points = match &quadrature {
                Quadrature::Sobol { num_points, seed } => {
                    sobol_quadrature_points(&prior, *num_points, *seed)
                        .map_or_else(|| build_quadrature_points(&prior, &quadrature), Ok)
                }
                _ => build_quadrature_points(&prior, &quadrature),
            }
            .map_err(|error| AutoeqError::InvalidConfiguration {
                message: format!("continuous_area quadrature error: {error}"),
            })?;
            Some(points)
        }
    };

    // Pre-build per-quadrature interpolated complex measurements on a shared
    // frequency grid. This is the hot inner data: gain/delay tweaks then sweep
    // it at every outer iteration.
    let (min_freq, max_freq) = freq_range;
    let Some((common_min, common_max)) = crate::analysis::frequency_grid::common_frequency_range(
        measurements.measurements.iter().flat_map(|sub| sub.iter()),
    ) else {
        return Err(AutoeqError::InvalidMeasurement {
            message: "continuous_area MSO measurements do not share a valid \
                      overlapping frequency range"
                .to_string(),
        });
    };
    let eval_min = min_freq.max(common_min);
    let eval_max = max_freq.min(common_max);
    if eval_min >= eval_max {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "continuous_area MSO frequency range [{:.1}, {:.1}] Hz does not overlap all measurements [{:.1}, {:.1}] Hz",
                min_freq, max_freq, common_min, common_max
            ),
        });
    }
    let freqs = create_eval_frequency_grid(measurements, eval_min, eval_max);

    // Continuous-area interpolation consumes the evidence API (F06): queries
    // outside the calibration support are rejected, and phase-ambiguous bins
    // are downweighted by their phasor resultant instead of contributing a
    // precise-looking full-level transfer the search could exploit.
    let interpolate_at_p = |p: [f64; D]| -> Result<(Vec<Vec<Complex64>>, f64)> {
        let response = area.interpolate_with_evidence(p)?;
        // response.curves[sub_idx] = Curve at p, with per-bin confidence.
        // Convert each to a complex vec on the shared frequency grid.
        evidence_response_to_complex(&response, &freqs)
    };
    let interpolate_complex_at_p = |p: [f64; D]| -> Result<Vec<Vec<Complex64>>> {
        interpolate_at_p(p).map(|(complex, _)| complex)
    };

    // Pre-bake the complex per-sub responses at each static quadrature point.
    let static_complex: Option<Vec<Vec<Vec<Complex64>>>> = match &static_points {
        Some((pts, _)) => {
            let mut all = Vec::with_capacity(pts.len());
            let mut max_ambiguous_fraction: f64 = 0.0;
            for p in pts {
                let (per_sub, ambiguous_fraction) = interpolate_at_p(*p).map_err(|error| {
                    AutoeqError::InvalidMeasurement {
                        message: format!(
                            "continuous_area MSO quadrature point {p:?} is outside the calibration support: {error}"
                        ),
                    }
                })?;
                max_ambiguous_fraction = max_ambiguous_fraction.max(ambiguous_fraction);
                all.push(per_sub);
            }
            if max_ambiguous_fraction > 0.0 {
                info!(
                    "  continuous_area MSO: worst static quadrature point has {:.1}% phase-ambiguous bins (downweighted by phasor resultant)",
                    100.0 * max_ambiguous_fraction
                );
            }
            Some(all)
        }
        None => None,
    };

    let initial_gains = vec![0.0; measurements.num_subs];
    let initial_delays = vec![0.0; measurements.num_subs];
    let initial_polarities = vec![false; measurements.num_subs];
    let initial_allpass: Vec<Vec<(f64, f64)>> = vec![Vec::new(); measurements.num_subs];

    // Buffered area evaluator over the pre-baked static points. Per-sub
    // channel factors are rebuilt once per candidate and the static complex
    // responses are dotted by slice: no per-sub clones into nested one-seat
    // allocations, no per-point all-pass rebuilds. The point loop fans out
    // over the explicit worker budget from `MsoSearchBudget`.
    let (quad_weights, quad_complex) = match (static_points, static_complex) {
        (Some((_, weights)), Some(complex)) => (weights, complex),
        _ => (Vec::new(), Vec::new()),
    };
    let workers = AreaEvaluator::resolve_workers(budget.parallel_workers, quad_complex.len());
    // `Mutex` (not `RefCell`): the worst-case inner search evaluates
    // positions off-thread, so the shared evaluator must be `Sync`. The
    // scratch buffers stay shared under the lock — still zero per-point
    // allocation — and every lock scope is a single call (never nested).
    let evaluator = std::sync::Mutex::new(AreaEvaluator::new(
        measurements.num_subs,
        quad_complex,
        quad_weights,
        freqs.clone(),
        sample_rate,
        eval_min,
        eval_max,
        workers,
    ));

    // Loss closure: returns scalarised flatness loss across the area.
    let evaluate_area =
        |gains: &[f64], delays: &[f64], polarities: &[bool], allpass: &[Vec<(f64, f64)>]| -> f64 {
            let spatial_loss = match &scalarisation {
                AreaScalarisation::ExpectedValue => evaluator
                    .lock()
                    .expect("area evaluator lock")
                    .evaluate_expected(gains, delays, polarities, allpass),
                AreaScalarisation::Cvar { alpha } => {
                    // Validated at the boundary/dispatch: alpha is already in
                    // (0, 1]. Never clamp here; clamping would silently
                    // reinterpret an invalid tail fraction as valid evidence.
                    evaluator
                        .lock()
                        .expect("area evaluator lock")
                        .evaluate_cvar(*alpha, gains, delays, polarities, allpass)
                }
                AreaScalarisation::WorstCase {
                    inner_maxiter,
                    inner_seed,
                } => {
                    // Delegate the adversarial position search to the continuous-
                    // area optimizer so the configured iteration budget and seed
                    // control a genuine inner differential-evolution search.
                    // Channel factors are prepared once per outer candidate;
                    // the inner positions only dot slices through them.
                    evaluator
                        .lock()
                        .expect("area evaluator lock")
                        .prepare_candidate(gains, delays, polarities, allpass);
                    let loss_at_position = |_: &[f64], position: [f64; D]| -> f64 {
                        match interpolate_complex_at_p(position) {
                            Ok(per_sub) => evaluator
                                .lock()
                                .expect("area evaluator lock")
                                .point_flatness_from_per_sub(&per_sub),
                            Err(_) => f64::INFINITY,
                        }
                    };
                    math_audio_optimisation::continuous_area::try_evaluate_area_loss(
                        &loss_at_position,
                        &[],
                        &prior,
                        &quadrature,
                        AreaScalarisation::WorstCase {
                            inner_maxiter: *inner_maxiter,
                            inner_seed: *inner_seed,
                        },
                    )
                    .unwrap_or(f64::INFINITY)
                }
            };
            spatial_loss + 0.01 * gains.iter().map(|gain| gain * gain).sum::<f64>()
        };

    let initial_objective = evaluate_area(
        &initial_gains,
        &initial_delays,
        &initial_polarities,
        &initial_allpass,
    );
    // A non-finite identity evaluation means the area cannot be assessed at
    // all (degenerate interpolation, empty grid, failed quadrature). Report
    // that failure instead of a "successful" identity result with non-finite
    // evidence.
    if !initial_objective.is_finite() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "continuous_area MSO identity evaluation is non-finite ({initial_objective}); \
                 refusing to report successful identity output with non-finite evidence"
            ),
        });
    }

    let options = MsoSearchOptions::from_config(config, eval_min, eval_max)
        .with_measurement_resolution(measurements, sample_rate);
    let ((gains, delays, polarities, allpass_filters), search_report) =
        optimize_continuous_mso_with_budget(measurements.num_subs, options, budget, &evaluate_area);
    if search_report.stop_reason == "cancelled" || is_cancelled(budget) {
        return Err(AutoeqError::OptimizationFailed {
            message: format!(
                "continuous_area search cancelled after {} area evaluations",
                search_report.evaluations
            ),
        });
    }
    info!(
        "  continuous_area MSO search consumed {} area evaluations over {} generations \
         in {:.2}s (stop: {}, best loss {:.6})",
        search_report.evaluations,
        search_report.generations_run,
        search_report.elapsed.as_secs_f64(),
        search_report.stop_reason,
        search_report.best_loss,
    );
    if search_report.stopped_early {
        warn!(
            "  continuous_area MSO search stopped early ({}) after {} evaluations",
            search_report.stop_reason, search_report.evaluations
        );
    }
    let final_objective = evaluate_area(&gains, &delays, &polarities, &allpass_filters);

    let (final_gains, final_delays, final_polarities, final_allpass, accepted_obj) =
        if mso_objective_regressed(initial_objective, final_objective) {
            warn!(
                "  continuous_area MSO result rejected: regressed {:.6} -> {:.6}; \
                 keeping identity gain/delay state",
                initial_objective, final_objective
            );
            (
                initial_gains,
                initial_delays,
                initial_polarities,
                initial_allpass,
                initial_objective,
            )
        } else {
            (gains, delays, polarities, allpass_filters, final_objective)
        };

    // The regression gate above falls back to the identity state, which was
    // verified finite on entry; a non-finite accepted objective here would
    // otherwise be reported as a successful optimization.
    if !accepted_obj.is_finite() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "continuous_area MSO evaluation is non-finite ({accepted_obj}); \
                 refusing to report successful output with non-finite evidence"
            ),
        });
    }
    let improvement = initial_objective - accepted_obj;
    if is_cancelled(budget) {
        return Err(AutoeqError::OptimizationFailed {
            message: "continuous_area search cancelled during final acoustic verification".into(),
        });
    }
    Ok((
        MultiSeatOptimizationResult {
            gains: final_gains,
            delays: final_delays,
            polarities: final_polarities,
            allpass_filters: final_allpass,
            strategy: MultiSeatStrategy::ContinuousArea,
            objective_name: "continuous_area".to_string(),
            objective_before: initial_objective,
            objective_after: accepted_obj,
            objective_improvement_db: improvement,
            // Continuous-area path doesn't compute a discrete seat variance.
            // Report 0/0 so downstream UI knows it isn't applicable; the
            // continuous-area objective is the authoritative quality signal.
            variance_before: 0.0,
            variance_after: 0.0,
            variance_improvement_db: 0.0,
            improvement_db: improvement,
        },
        search_report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Curve;
    use crate::multiseat::MultiSeatMeasurements;
    use ndarray::Array1;
    use roomeq_model::{
        AreaPriorKind, AreaQuadratureKind, AreaScalarisationKind, ContinuousListeningAreaConfig,
        MultiSeatConfig, MultiSeatStrategy,
    };

    /// Build a small log-spaced test curve with constant SPL and optional constant phase.
    fn create_test_curve(spl_offset_db: f64, phase_deg: f64) -> Curve {
        let freqs: Vec<f64> = (0..20)
            .map(|i| 20.0 * (200.0 / 20.0_f64).powf(i as f64 / 19.0))
            .collect();
        let spl: Vec<f64> = freqs.iter().map(|_| 90.0 + spl_offset_db).collect();
        let phase: Vec<f64> = freqs.iter().map(|_| phase_deg).collect();
        Curve {
            freq: Array1::from(freqs),
            spl: Array1::from(spl),
            phase: Some(Array1::from(phase)),
            ..Default::default()
        }
    }

    fn two_sub_two_seat_measurements() -> MultiSeatMeasurements {
        let measurements = vec![
            vec![create_test_curve(0.0, 0.0), create_test_curve(0.0, 90.0)],
            vec![create_test_curve(0.0, 90.0), create_test_curve(0.0, 0.0)],
        ];
        MultiSeatMeasurements::new(measurements).expect("valid two-sub two-seat measurements")
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_rejects_wrong_strategy() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::MinimizeVariance,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0]],
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };

        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0).unwrap_err();

        assert!(
            err.to_string().contains("ContinuousArea"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn optimize_multiseat_rejects_mismatched_seat_weights() {
        let measurements = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::Average,
            seat_weights: Some(vec![1.0]),
            ..MultiSeatConfig::default()
        };

        let error = optimize_multiseat(&measurements, &config, (20.0, 120.0), 48_000.0)
            .expect_err("mismatched seat weights must fail");
        assert!(error.to_string().contains("expected 2 seats"));
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_rejects_mismatched_bounds() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0), (0.0, 1.0)], // should be length 1
                seat_positions: vec![vec![0.0], vec![1.0]],
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };

        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0).unwrap_err();

        assert!(
            err.to_string().contains("bounds"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_rejects_mismatched_seat_count() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0], vec![0.5]], // 3 positions, 2 seats
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };

        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0).unwrap_err();

        assert!(
            err.to_string().contains("seat_positions"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn continuous_area_rejects_nonfinite_geometry_prior_and_idw_parameters() {
        let measurements = two_sub_two_seat_measurements();
        let base = ContinuousListeningAreaConfig {
            dimensions: 1,
            bounds: vec![(0.0, 1.0)],
            seat_positions: vec![vec![0.0], vec![1.0]],
            prior: AreaPriorKind::Uniform,
            quadrature: AreaQuadratureKind::Sobol {
                num_points: 8,
                seed: 0,
            },
            scalarisation: AreaScalarisationKind::ExpectedValue,
            idw_power: 2.0,
        };
        let reject = |area: ContinuousListeningAreaConfig| {
            let config = MultiSeatConfig {
                enabled: true,
                strategy: MultiSeatStrategy::ContinuousArea,
                continuous_area: Some(area),
                ..Default::default()
            };
            optimize_multiseat_continuous_area(&measurements, &config, (20.0, 120.0), 48_000.0)
                .unwrap_err()
                .to_string()
        };

        let mut area = base.clone();
        area.bounds[0].1 = f64::NAN;
        assert!(reject(area).contains("bounds must be finite"));

        let mut area = base.clone();
        area.seat_positions[1][0] = f64::INFINITY;
        assert!(reject(area).contains("seat_positions[1] must be finite"));

        let mut area = base.clone();
        area.idw_power = 0.0;
        assert!(reject(area).contains("idw_power must be finite and positive"));

        for prior in [
            AreaPriorKind::Gaussian {
                mean: vec![f64::NAN],
                cov_diag: vec![1.0],
                truncation_sigmas: 3.0,
            },
            AreaPriorKind::Gaussian {
                mean: vec![0.5],
                cov_diag: vec![0.0],
                truncation_sigmas: 3.0,
            },
            AreaPriorKind::Gaussian {
                mean: vec![0.5],
                cov_diag: vec![1.0],
                truncation_sigmas: f64::NAN,
            },
        ] {
            let mut area = base.clone();
            area.prior = prior;
            assert!(reject(area).contains("Gaussian prior must have finite means"));
        }
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_rejects_mismatched_row_dimension() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0, 0.0], vec![1.0, 0.0]], // rows length 2, expected 1
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };

        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0).unwrap_err();

        assert!(
            err.to_string().contains("seat_positions"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_d1_uniform_prior() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0]],
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };

        let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0)
            .expect("should optimize continuous area");

        assert_eq!(result.strategy, MultiSeatStrategy::ContinuousArea);
        assert_eq!(result.objective_name, "continuous_area");
        assert_eq!(result.gains.len(), 2);
        assert_eq!(result.delays.len(), 2);
        assert!(result.objective_before.is_finite());
        assert!(result.objective_after.is_finite());
    }

    #[test]
    fn test_optimize_multiseat_reverts_when_identity_optimal() {
        // Build measurements where the identity solution already equalises the
        // combined magnitude across seats. Any gain deviation from 0 dB is the
        // unique optimum for the second sub; delay leaves the objective
        // unchanged, so the DE keeps the identity individual it seeds in the
        // first population slot.
        //
        // Complex amplitudes (relative to a 90 dB reference):
        //   seat 0: sub0 = sqrt(2)∠0°,  sub1 = 1∠90°  → |combined|² = 3
        //   seat 1: sub0 = 1∠0°,        sub1 = sqrt(2)∠90° → |combined|² = 3
        const AMP2_DB: f64 = 3.010299956639812; // 20*log10(sqrt(2))
        let measurements = vec![
            vec![
                create_test_curve(AMP2_DB, 0.0),
                create_test_curve(0.0, 90.0),
            ],
            vec![
                create_test_curve(0.0, 90.0),
                create_test_curve(AMP2_DB, 0.0),
            ],
        ];
        let ms = MultiSeatMeasurements::new(measurements).expect("valid measurements");

        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::MinimizeVariance,
            ..Default::default()
        };

        let result =
            optimize_multiseat(&ms, &config, (20.0, 120.0), 48000.0).expect("should optimize");

        assert_eq!(result.gains.len(), 2);
        assert_eq!(result.delays.len(), 2);
        assert_eq!(result.gains[0], 0.0);
        assert_eq!(result.delays[0], 0.0);
        assert!(
            result.gains[1].abs() < 1e-3,
            "gain[1] should revert to near zero, got {}",
            result.gains[1]
        );
        assert!(
            result.delays[1].abs() < 1e-3,
            "delay[1] should revert to near zero, got {}",
            result.delays[1]
        );
    }

    #[test]
    fn test_optimize_multiseat_average_strategy() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::Average,
            ..Default::default()
        };
        let result =
            optimize_multiseat(&ms, &config, (20.0, 120.0), 48000.0).expect("should optimize");
        assert_eq!(result.strategy, MultiSeatStrategy::Average);
        assert_eq!(result.gains.len(), 2);
        assert!(result.objective_before.is_finite());
        assert!(result.objective_after.is_finite());
    }

    #[test]
    fn test_optimize_multiseat_primary_with_constraints() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::PrimaryWithConstraints,
            primary_seat: 0,
            max_deviation_db: 6.0,
            ..Default::default()
        };
        let result =
            optimize_multiseat(&ms, &config, (20.0, 120.0), 48000.0).expect("should optimize");
        assert_eq!(result.strategy, MultiSeatStrategy::PrimaryWithConstraints);
        assert_eq!(result.gains.len(), 2);
    }

    #[test]
    fn test_optimize_multiseat_modal_basis() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ModalBasis,
            ..Default::default()
        };
        let result =
            optimize_multiseat(&ms, &config, (20.0, 120.0), 48000.0).expect("should optimize");
        assert_eq!(result.strategy, MultiSeatStrategy::ModalBasis);
        assert_eq!(result.gains.len(), 2);
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_worst_case() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0]],
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::WorstCase {
                    inner_maxiter: 20,
                    inner_seed: 1,
                },
                idw_power: 2.0,
            }),
            ..Default::default()
        };
        let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0)
            .expect("should optimize continuous area");
        assert_eq!(result.strategy, MultiSeatStrategy::ContinuousArea);
        assert_eq!(result.gains.len(), 2);
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_cvar() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0]],
                prior: AreaPriorKind::Uniform,
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::Cvar { alpha: 0.25 },
                idw_power: 2.0,
            }),
            ..Default::default()
        };
        let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0)
            .expect("should optimize continuous area");
        assert_eq!(result.strategy, MultiSeatStrategy::ContinuousArea);
        assert_eq!(result.gains.len(), 2);
    }

    #[test]
    fn test_optimize_multiseat_continuous_area_gaussian_prior() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(ContinuousListeningAreaConfig {
                dimensions: 1,
                bounds: vec![(0.0, 1.0)],
                seat_positions: vec![vec![0.0], vec![1.0]],
                // Model policy requires bounds == Gaussian truncation support:
                // mean=0.5, var=0.0625 (σ=0.25), k=2 → support exactly (0, 1).
                prior: AreaPriorKind::Gaussian {
                    mean: vec![0.5],
                    cov_diag: vec![0.0625],
                    truncation_sigmas: 2.0,
                },
                quadrature: AreaQuadratureKind::Sobol {
                    num_points: 8,
                    seed: 0,
                },
                scalarisation: AreaScalarisationKind::ExpectedValue,
                idw_power: 2.0,
            }),
            ..Default::default()
        };
        let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48000.0)
            .expect("should optimize continuous area");
        assert_eq!(result.strategy, MultiSeatStrategy::ContinuousArea);
        assert_eq!(result.gains.len(), 2);
    }

    fn continuous_area_config(area: ContinuousListeningAreaConfig) -> MultiSeatConfig {
        MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::ContinuousArea,
            continuous_area: Some(area),
            ..Default::default()
        }
    }

    fn unit_area_base() -> ContinuousListeningAreaConfig {
        ContinuousListeningAreaConfig {
            dimensions: 1,
            bounds: vec![(0.0, 1.0)],
            seat_positions: vec![vec![0.0], vec![1.0]],
            prior: AreaPriorKind::Uniform,
            quadrature: AreaQuadratureKind::Sobol {
                num_points: 8,
                seed: 0,
            },
            scalarisation: AreaScalarisationKind::ExpectedValue,
            idw_power: 2.0,
        }
    }

    /// Direct API must agree with the model validator used by the CLI path.
    fn model_errors_for(area: &ContinuousListeningAreaConfig) -> Vec<String> {
        let config = continuous_area_config(area.clone());
        let mut room = roomeq_model::RoomConfig::default();
        room.optimizer.multi_seat = Some(config);
        roomeq_model::validation_rules::validate_room_config(&room)
            .errors
            .into_iter()
            .filter(|message| message.contains("multi_seat"))
            .collect()
    }

    #[test]
    fn continuous_area_rejects_gaussian_bounds_mismatch_like_cli() {
        let ms = two_sub_two_seat_measurements();
        // Gaussian mean=0.5, var=0.1 (σ≈0.316), k=2 → support ≈ (-0.13, 1.13),
        // which does not equal bounds (0, 1).
        let mut area = unit_area_base();
        area.prior = AreaPriorKind::Gaussian {
            mean: vec![0.5],
            cov_diag: vec![0.1],
            truncation_sigmas: 2.0,
        };
        let config = continuous_area_config(area.clone());

        let model_errors = model_errors_for(&area);
        assert!(
            model_errors.iter().any(|e| e.contains("truncation box")),
            "model validator should flag support mismatch: {model_errors:?}"
        );
        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0).unwrap_err();
        assert!(
            err.to_string().contains("truncation box"),
            "direct API must reject mismatched Gaussian support like the CLI: {err}"
        );
    }

    #[test]
    fn continuous_area_accepts_matching_gaussian_support() {
        let ms = two_sub_two_seat_measurements();
        // mean=0.5, var=0.0625 (σ=0.25), k=2 → support exactly (0, 1).
        let mut area = unit_area_base();
        area.prior = AreaPriorKind::Gaussian {
            mean: vec![0.5],
            cov_diag: vec![0.0625],
            truncation_sigmas: 2.0,
        };
        assert!(
            model_errors_for(&area).is_empty(),
            "matching support must pass model validation"
        );
        let config = continuous_area_config(area);
        let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0)
            .expect("matching Gaussian support must optimize");
        assert!(result.objective_before.is_finite());
        assert!(result.objective_after.is_finite());
    }

    #[test]
    fn continuous_area_rejects_nonpositive_and_out_of_range_cvar_alpha() {
        let ms = two_sub_two_seat_measurements();
        for alpha in [0.0, -0.25, 1.5, f64::NAN, f64::INFINITY] {
            let mut area = unit_area_base();
            area.scalarisation = AreaScalarisationKind::Cvar { alpha };
            let model_errors = model_errors_for(&area);
            assert!(
                model_errors.iter().any(|e| e.contains("cvar")),
                "model validator should flag alpha={alpha}: {model_errors:?}"
            );
            let config = continuous_area_config(area);
            let err = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0)
                .unwrap_err();
            assert!(
                err.to_string().contains("alpha"),
                "alpha={alpha} must be rejected, not clamped: {err}"
            );
        }
    }

    #[test]
    fn continuous_area_accepts_fractional_cvar_alpha() {
        let ms = two_sub_two_seat_measurements();
        for alpha in [0.05, 0.25, 1.0] {
            let mut area = unit_area_base();
            area.scalarisation = AreaScalarisationKind::Cvar { alpha };
            assert!(
                model_errors_for(&area).is_empty(),
                "alpha={alpha} must pass model validation"
            );
            let config = continuous_area_config(area);
            let result = optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0)
                .unwrap_or_else(|e| panic!("alpha={alpha} must optimize: {e}"));
            assert!(result.objective_after.is_finite());
        }
    }

    #[test]
    fn continuous_area_worst_case_preserves_constructive_flat_identity() {
        // Identical calibrated sources at both endpoints imply a spatially
        // constant, constructive field. There is no shape or output deficit
        // at identity, independently of where the inner search samples it.
        let ms = MultiSeatMeasurements::new(vec![
            vec![create_test_curve(0.0, 0.0); 2],
            vec![create_test_curve(0.0, 0.0); 2],
        ])
        .unwrap();
        let mut area = unit_area_base();
        area.scalarisation = AreaScalarisationKind::WorstCase {
            inner_maxiter: 1,
            inner_seed: 42,
        };
        let result = optimize_multiseat_continuous_area(
            &ms,
            &continuous_area_config(area),
            (20.0, 120.0),
            48000.0,
        )
        .expect("worst-case identity must have finite acoustic evidence");
        assert!(
            result.objective_before.abs() < 1e-9,
            "flat constructive identity scored {}",
            result.objective_before
        );
        assert!(
            result.objective_after.abs() < 1e-9,
            "accepted result regressed to {}",
            result.objective_after
        );
    }

    #[test]
    fn continuous_area_explicit_budget_reaches_each_scalarisation() {
        let ms = MultiSeatMeasurements::new(vec![
            vec![create_test_curve(0.0, 0.0); 2],
            vec![create_test_curve(0.0, 0.0); 2],
        ])
        .unwrap();
        for scalarisation in [
            AreaScalarisationKind::ExpectedValue,
            AreaScalarisationKind::Cvar { alpha: 0.25 },
            AreaScalarisationKind::WorstCase {
                inner_maxiter: 1,
                inner_seed: 42,
            },
        ] {
            let mut area = unit_area_base();
            area.scalarisation = scalarisation;
            let budget = MsoSearchBudget {
                max_evaluations: Some(2),
                ..Default::default()
            };
            let (result, report) = optimize_multiseat_continuous_area_with_budget(
                &ms,
                &continuous_area_config(area),
                (20.0, 120.0),
                48000.0,
                &budget,
            )
            .unwrap();
            assert_eq!(report.evaluations, 2);
            assert_eq!(report.stop_reason, "evaluation_budget");
            assert!(report.stopped_early);
            assert!(result.objective_before.abs() < 1e-9);
            assert!(result.objective_after.abs() < 1e-9);
        }
    }

    #[test]
    fn continuous_area_explicit_budget_rejects_precancelled_request() {
        let ms = two_sub_two_seat_measurements();
        let budget = MsoSearchBudget {
            cancelled: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                true,
            ))),
            ..Default::default()
        };
        let error = optimize_multiseat_continuous_area_with_budget(
            &ms,
            &continuous_area_config(unit_area_base()),
            (20.0, 120.0),
            48000.0,
            &budget,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cancelled before measurement preparation")
        );
    }

    #[test]
    fn continuous_expected_corrects_known_relative_arrival_on_analytic_holdouts() {
        let frequencies = Array1::from_iter((0..257).map(|i| 20.0 + 100.0 * i as f64 / 256.0));
        let curve = |level: f64, arrival_s: f64| Curve {
            freq: frequencies.clone(),
            spl: Array1::from_elem(frequencies.len(), level),
            phase: Some(frequencies.mapv(|f| -360.0 * f * arrival_s)),
            ..Default::default()
        };
        // Source 1 arrives 1 ms before the reference, identically at both
        // calibration positions. Adding 1 ms restores a constructive sum.
        let measurements = MultiSeatMeasurements::new(vec![
            vec![curve(90.0, 0.010), curve(86.0, 0.010)],
            vec![curve(90.0, 0.009), curve(86.0, 0.009)],
        ])
        .unwrap();
        let config = continuous_area_config(unit_area_base());
        let (result, report) = optimize_multiseat_continuous_area_with_budget(
            &measurements,
            &config,
            (20.0, 120.0),
            48000.0,
            &MsoSearchBudget {
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(report.stop_reason, "completed");
        assert!(result.objective_before > 0.05);
        assert!(
            result.objective_after < 0.1 * result.objective_before,
            "known correctable arrival: {} -> {}",
            result.objective_before,
            result.objective_after
        );
        assert!(
            (result.delays[1] - 1.0).abs() < 0.03,
            "expected 1 ms compensation, got {:?}",
            result.delays
        );
        assert!(result.allpass_filters.iter().all(Vec::is_empty));
        let mut holdouts = Vec::new();
        // Independently evaluate physical phasors at two unseen synthetic
        // positions and a denser grid. Do not use the production interpolator
        // or its response evaluator as this oracle. Common arrival/level may
        // change; the known relative timing relation remains the same.
        for (level_db, common_arrival_s) in [(88.0_f64, 0.0103), (87.0, 0.0109)] {
            let amplitude = 10.0_f64.powf(level_db / 20.0);
            let mut maximum_error_db = 0.0_f64;
            let mut baseline_max_error_db = 0.0_f64;
            for i in 0..1025 {
                let f = 20.0 + 100.0 * i as f64 / 1024.0;
                let mut before = num_complex::Complex64::new(0.0, 0.0);
                let mut after = before;
                for sub in 0..2 {
                    let arrival = common_arrival_s - sub as f64 * 0.001;
                    let acoustic = num_complex::Complex64::from_polar(
                        amplitude,
                        -std::f64::consts::TAU * f * arrival,
                    );
                    before += acoustic;
                    let polarity = if result.polarities[sub] { -1.0 } else { 1.0 };
                    after += acoustic
                        * polarity
                        * num_complex::Complex64::from_polar(
                            10.0_f64.powf(result.gains[sub] / 20.0),
                            -std::f64::consts::TAU * f * result.delays[sub] / 1000.0,
                        );
                }
                let target = 2.0 * amplitude;
                maximum_error_db =
                    maximum_error_db.max((20.0 * (after.norm() / target).log10()).abs());
                baseline_max_error_db =
                    baseline_max_error_db.max((20.0 * (before.norm() / target).log10()).abs());
            }
            assert!(baseline_max_error_db > 0.5);
            assert!(
                maximum_error_db < 0.03,
                "held-out constructive target error {maximum_error_db} dB"
            );
            holdouts.push(serde_json::json!({
                "level_db": level_db, "common_arrival_s": common_arrival_s,
                "baseline_max_error_db": baseline_max_error_db, "final_max_error_db": maximum_error_db,
            }));
        }
        let directory = crate::qa_evidence_dir();
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("continuous-expected-analytic-arrival.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "scope": "analytic_common_level_delay_holdouts_not_measured_spatial_validation_or_backend_render",
                "before": result.objective_before, "after": result.objective_after,
                "gains_db": result.gains, "delays_ms": result.delays, "holdouts": holdouts,
            })).unwrap()).unwrap();
    }

    #[test]
    fn continuous_area_explicit_budget_rejects_zero_inner_limit() {
        let budget = MsoSearchBudget {
            max_inner_iterations: Some(0),
            ..Default::default()
        };
        let error = optimize_multiseat_continuous_area_with_budget(
            &two_sub_two_seat_measurements(),
            &continuous_area_config(unit_area_base()),
            (20.0, 120.0),
            48000.0,
            &budget,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("max_inner_iterations must be positive")
        );
    }

    #[test]
    fn continuous_area_rejects_degenerate_quadrature_like_cli() {
        let ms = two_sub_two_seat_measurements();
        let mut area = unit_area_base();
        area.quadrature = AreaQuadratureKind::Sobol {
            num_points: 0,
            seed: 0,
        };
        assert!(
            !model_errors_for(&area).is_empty(),
            "model validator should flag empty quadrature"
        );
        let config = continuous_area_config(area);
        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0).unwrap_err();
        assert!(
            err.to_string().contains("num_points"),
            "degenerate quadrature must be rejected: {err}"
        );
    }

    #[test]
    fn continuous_area_rejects_gauss_legendre_with_gaussian_prior() {
        let ms = two_sub_two_seat_measurements();
        let mut area = unit_area_base();
        area.prior = AreaPriorKind::Gaussian {
            mean: vec![0.5],
            cov_diag: vec![0.0625],
            truncation_sigmas: 2.0,
        };
        area.quadrature = AreaQuadratureKind::GaussLegendre { points_per_axis: 4 };
        assert!(
            model_errors_for(&area)
                .iter()
                .any(|e| e.contains("gauss_legendre")),
            "model validator should flag prior/quadrature incompatibility"
        );
        let config = continuous_area_config(area);
        let err =
            optimize_multiseat_continuous_area(&ms, &config, (20.0, 120.0), 48_000.0).unwrap_err();
        assert!(
            err.to_string().contains("gauss_legendre"),
            "incompatible quadrature must be rejected: {err}"
        );
    }

    #[test]
    fn mso_default_budget_reproduces_legacy_schedule() {
        // 2 subs, gain/delay only → dims=2, pop=(2*24).max(48)=48,
        // gens=(120+2*30).max(200)=200 → 48 initial + 200*47 trials (slot 0
        // stays pinned as the identity anchor).
        let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
        let ((gains, _, _, _), report) = super::optimize_continuous_mso_with_budget(
            2,
            options,
            &MsoSearchBudget::default(),
            &|gains, _, _, _| gains[1].powi(2),
        );
        assert_eq!(report.stop_reason, "completed");
        assert!(!report.stopped_early);
        assert_eq!(report.generations_run, 200);
        assert_eq!(report.evaluations, 48 + 200 * 47);
        assert!(report.best_loss.is_finite());
        assert!(
            gains[1].abs() < 0.05,
            "legacy schedule must converge, got {}",
            gains[1]
        );
    }

    #[test]
    fn mso_budget_caps_area_evaluations() {
        let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
        let budget = MsoSearchBudget {
            max_evaluations: Some(100),
            ..MsoSearchBudget::default()
        };
        let ((gains, delays, _, _), report) =
            super::optimize_continuous_mso_with_budget(2, options, &budget, &|gains, _, _, _| {
                gains[1].powi(2)
            });
        assert_eq!(report.stop_reason, "evaluation_budget");
        assert!(report.stopped_early);
        assert!(report.evaluations <= 100, "consumed {}", report.evaluations);
        assert_eq!(gains.len(), 2);
        assert_eq!(delays.len(), 2);
    }

    #[test]
    fn mso_budget_seed_override_is_deterministic() {
        let run = || {
            let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
            let budget = MsoSearchBudget {
                seed: Some(0x1234_5678),
                max_evaluations: Some(500),
                ..MsoSearchBudget::default()
            };
            super::optimize_continuous_mso_with_budget(
                2,
                options,
                &budget,
                &|gains, delays, _, _| (gains[1] - 1.0).powi(2) + delays[1].powi(2),
            )
            .0
        };
        let (gains_a, delays_a, _, _) = run();
        let (gains_b, delays_b, _, _) = run();
        assert_eq!(gains_a, gains_b);
        assert_eq!(delays_a, delays_b);
    }

    #[test]
    fn mso_budget_convergence_stall_stops_early() {
        let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
        let budget = MsoSearchBudget {
            stall_generations: Some(3),
            ..MsoSearchBudget::default()
        };
        let (_, report) =
            super::optimize_continuous_mso_with_budget(2, options, &budget, &|_, _, _, _| 1.0);
        assert_eq!(report.stop_reason, "converged");
        assert!(report.stopped_early);
        assert!(
            report.generations_run < 200,
            "ran {}",
            report.generations_run
        );
    }

    #[test]
    fn mso_budget_cancellation_stops_search() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
        let cancelled = Arc::new(AtomicBool::new(true));
        let budget = MsoSearchBudget {
            cancelled: Some(cancelled),
            ..MsoSearchBudget::default()
        };
        let (_, report) =
            super::optimize_continuous_mso_with_budget(2, options, &budget, &|_, _, _, _| 1.0);
        assert_eq!(report.stop_reason, "cancelled");
        assert_eq!(report.generations_run, 0);
        assert_eq!(
            report.evaluations, 0,
            "pre-cancelled search must not score its population"
        );
    }

    #[test]
    fn mso_budget_cancellation_is_checked_between_candidates() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        for stop_after in [1, 49] {
            let cancelled = Arc::new(AtomicBool::new(false));
            let budget = MsoSearchBudget {
                cancelled: Some(cancelled.clone()),
                ..Default::default()
            };
            let calls = std::cell::Cell::new(0);
            let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
            let (_, report) =
                super::optimize_continuous_mso_with_budget(2, options, &budget, &|_, _, _, _| {
                    calls.set(calls.get() + 1);
                    if calls.get() == stop_after {
                        cancelled.store(true, Ordering::Relaxed);
                    }
                    1.0
                });
            assert_eq!(report.stop_reason, "cancelled");
            assert_eq!(calls.get(), stop_after);
            assert_eq!(report.evaluations, stop_after);
        }
    }

    #[test]
    fn mso_zero_duration_does_not_score_initial_population() {
        let budget = MsoSearchBudget {
            max_duration: Some(std::time::Duration::ZERO),
            ..Default::default()
        };
        let options = MsoSearchOptions::from_config(&MultiSeatConfig::default(), 20.0, 120.0);
        let (_, report) =
            super::optimize_continuous_mso_with_budget(2, options, &budget, &|_, _, _, _| {
                panic!("expired budget evaluated a candidate")
            });
        assert_eq!(report.stop_reason, "time_budget");
        assert_eq!(report.evaluations, 0);
        assert!(
            !report.best_loss.is_finite(),
            "no evaluation cannot establish a valid loss"
        );
    }

    #[test]
    fn test_optimize_multiseat_with_polarity_and_allpass_options() {
        let ms = two_sub_two_seat_measurements();
        let config = MultiSeatConfig {
            enabled: true,
            strategy: MultiSeatStrategy::MinimizeVariance,
            optimize_polarity: true,
            allpass_filters_per_sub: 1,
            ..Default::default()
        };
        let result =
            optimize_multiseat(&ms, &config, (20.0, 120.0), 48000.0).expect("should optimize");
        assert_eq!(result.polarities.len(), 2);
        assert_eq!(result.allpass_filters.len(), 2);
    }
}
