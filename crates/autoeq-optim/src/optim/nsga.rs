//! AutoEQ NSGA-II/III Pareto backends.
//!
//! The shared optimizer trait returns a single parameter vector, so this
//! backend performs a genuine generational Pareto search, logs a compact
//! summary of the rank-0 front, then writes back a normalised compromise point
//! from that front.

use super::backend::{
    AlgorithmType, ConstraintCapabilities, FilterOptimizer, FilterOptimizerOutput,
};
use super::compute::{compute_ceiling_violation_into, compute_penalty_total};
use super::constraint_envelope::{
    ConstraintSpec, OwnedConstraintSpec, ParetoValidationError, judge_pareto_members_with_stop,
};
use super::constraints_install::install_constraints;
use super::params::OptimParams;
use super::run_control::OptimizerBudgetProfile;
use super::{
    ObjectiveData, OptimProgressCallback, PenaltyMode, ValidationScoreRefusal,
    compute_fitness_penalties_ref, compute_pareto_objectives, try_compute_fitness_penalties_ref,
};
use crate::constraints::{viol_min_gain_from_xs, viol_spacing_from_xs};
use math_audio_optimisation::{NsgaConfig, NsgaVariant, ParetoSolution, nsga};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Pure-Rust NSGA-II/III `FilterOptimizer`.
pub struct AutoeqNsgaBackend {
    name: &'static str,
    variant: NsgaVariant,
}

impl AutoeqNsgaBackend {
    pub fn new_nsga2(name: &'static str) -> Self {
        Self {
            name,
            variant: NsgaVariant::Nsga2,
        }
    }

    pub fn new_nsga3(name: &'static str) -> Self {
        Self {
            name,
            variant: NsgaVariant::Nsga3,
        }
    }
}

impl FilterOptimizer for AutoeqNsgaBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_initial_candidate(&self) -> bool {
        true
    }

    fn evaluation_budget_profile(
        &self,
        lower_bounds: &[f64],
        upper_bounds: &[f64],
        params: &OptimParams,
    ) -> Option<OptimizerBudgetProfile> {
        if lower_bounds.len() != upper_bounds.len() {
            return None;
        }
        let population_size = params.population.max(16);
        let solver_limit = params.maxeval.max(population_size);
        Some(OptimizerBudgetProfile::new(
            params.maxeval,
            Some(solver_limit),
            population_size,
            population_size,
            Some(population_size),
            Some(population_size),
            Some(solver_limit / population_size),
        ))
    }

    fn library(&self) -> &'static str {
        "AutoEQ"
    }

    fn algorithm_type(&self) -> AlgorithmType {
        AlgorithmType::Global
    }

    fn capabilities(&self) -> ConstraintCapabilities {
        ConstraintCapabilities {
            nonlinear_ineq: false,
            nonlinear_eq: false,
            linear: false,
            iteration_callback: false,
            fallback_penalty_mode: PenaltyMode::Standard,
        }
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
        self.optimize_with_report(x, lower, upper, objective, params, callback)
            .into_legacy_result()
    }

    fn optimize_with_report(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        _callback: Option<OptimProgressCallback>,
    ) -> FilterOptimizerOutput {
        if lower.len() != x.len() || upper.len() != x.len() {
            return failed_output(format!(
                "bounds dimension mismatch: x={}, lower={}, upper={}",
                x.len(),
                lower.len(),
                upper.len(),
            ));
        }

        let mut objective = objective;
        let _ = install_constraints(self.capabilities(), &mut objective);
        let objective = Arc::new(objective);
        let obj_for_call = objective.clone();
        let f = move |x: &Array1<f64>| -> Vec<f64> {
            compute_pareto_objectives(x.as_slice().unwrap(), &obj_for_call)
        };

        let bounds: Vec<(f64, f64)> = lower
            .iter()
            .zip(upper.iter())
            .map(|(&lo, &hi)| (lo, hi))
            .collect();
        let x0 = Array1::from(
            x.iter()
                .zip(bounds.iter())
                .map(|(&xi, (lo, hi))| xi.clamp(*lo, *hi))
                .collect::<Vec<_>>(),
        );
        let population_size = params.population.max(16);
        let cfg = NsgaConfig {
            bounds,
            x0: Some(x0),
            population_size,
            maxeval: params.maxeval.max(population_size),
            variant: self.variant,
            seed: params.seed,
            ..Default::default()
        };

        match nsga(&f, cfg.clone()) {
            Ok(report) => {
                let front = if report.pareto_front.is_empty() {
                    &report.population
                } else {
                    &report.pareto_front
                };
                if front.is_empty() {
                    return failed_output(format!("{} produced an empty population", self.name));
                }
                let validation_objective = objective.post_search_validation_view();
                // Judge every eligible member through the shared envelopes
                // before selection so an infeasible member can never win the
                // compromise pick on a score its repaired form cannot keep.
                let owned = match OwnedConstraintSpec::from_params(params) {
                    Ok(owned) => owned,
                    Err(reason) => {
                        return failed_output(format!(
                            "{} cannot honor the constraint contract: {}",
                            self.name, reason
                        ));
                    }
                };
                let judged = match judge_front_members(
                    self.name,
                    front,
                    &validation_objective,
                    &owned.as_spec(),
                ) {
                    Ok(judged) => judged,
                    Err(ParetoValidationError::Stopped(reason)) => {
                        return stopped_output(reason);
                    }
                    Err(ParetoValidationError::Invalid(reason)) => {
                        return failed_output(reason);
                    }
                };
                if !objective_vectors_are_finite(&judged.members) {
                    return failed_output(format!(
                        "{} produced non-finite or inconsistent Pareto objectives",
                        self.name
                    ));
                }
                let Some(best) = choose_compromise(&judged.members, &validation_objective) else {
                    return failed_output(format!("{} produced an empty judged front", self.name));
                };

                if best.x.len() == x.len() {
                    x.copy_from_slice(best.x.as_slice().unwrap());
                }
                log_pareto_front(self.name, &judged.members, best);
                let mut scalar_scores = Vec::with_capacity(judged.members.len());
                for member in &judged.members {
                    match try_compute_fitness_penalties_ref(
                        member.x.as_slice().unwrap_or(&[]),
                        &validation_objective,
                    ) {
                        Ok(score) if score.is_finite() => scalar_scores.push(score),
                        Ok(_) => {
                            return failed_output(format!(
                                "{} produced a non-finite validated scalar score",
                                self.name
                            ));
                        }
                        Err(ValidationScoreRefusal::TerminalStop) => {
                            return stopped_output(format!(
                                "{} validation score gate stopped while scoring the front",
                                self.name
                            ));
                        }
                        Err(ValidationScoreRefusal::NonTerminal) => {
                            return failed_output(format!(
                                "{} validation score was refused by a non-terminal gate",
                                self.name
                            ));
                        }
                    }
                }
                if let Some(front_report) = build_nsga_front_report_with_scores(
                    self.name,
                    &cfg,
                    &judged.members,
                    &validation_objective,
                    &scalar_scores,
                    report.nfev,
                    report.nit,
                ) {
                    log::debug!(
                        "{} NSGA front report: {}",
                        self.name,
                        nsga_front_report_json(&front_report)
                    );
                    let Some(selected_index) = judged
                        .members
                        .iter()
                        .position(|member| std::ptr::eq(member, best))
                    else {
                        return failed_output(format!(
                            "{} lost the selected Pareto member identity",
                            self.name
                        ));
                    };
                    let loss = scalar_scores[selected_index];
                    let dispatch_report = match nsga_dispatch_report(
                        self.name,
                        front,
                        &judged,
                        &scalar_scores,
                        &front_report,
                        x,
                        report.nfev,
                        report.nit,
                    ) {
                        Ok(report) => report,
                        Err(reason) => {
                            return failed_output(format!(
                                "{} could not build Pareto dispatch evidence: {reason}",
                                self.name
                            ));
                        }
                    };
                    if let Err(reason) = dispatch_report.validate() {
                        return failed_output(format!(
                            "{} built invalid Pareto dispatch evidence: {reason}",
                            self.name
                        ));
                    }
                    return FilterOptimizerOutput::Completed {
                        result: Ok((
                            format!(
                                "AutoEQ {}: {} feasible Pareto points, selected compromise scalar loss {:.6} \
                                 (compromise #{} of {}, scalar-best #{} by {})",
                                variant_label(self.variant),
                                judged.members.len(),
                                loss,
                                front_report.selection.selected_index + 1,
                                front_report.points.len(),
                                front_report.selection.scalar_best_index + 1,
                                front_report.selection.scalar_baseline_rule,
                            ),
                            loss,
                        )),
                        pareto_report: Some(dispatch_report),
                    };
                }
                failed_output(format!(
                    "{} could not build its validated Pareto report",
                    self.name
                ))
            }
            Err(e) => failed_output(format!("{} setup failed: {e:?}", self.name)),
        }
    }
}

fn objective_vectors_are_finite(front: &[ParetoSolution]) -> bool {
    let Some(first) = front.first() else {
        return false;
    };
    let objective_count = first.objectives.len();
    objective_count > 0
        && front.iter().all(|solution| {
            solution.objectives.len() == objective_count
                && solution.objectives.iter().all(|value| value.is_finite())
        })
}

fn failed_output(message: String) -> FilterOptimizerOutput {
    FilterOptimizerOutput::Completed {
        result: Err((message, f64::INFINITY)),
        pareto_report: None,
    }
}

fn stopped_output(reason: String) -> FilterOptimizerOutput {
    FilterOptimizerOutput::StoppedDuringValidation { reason }
}

/// Normalized frame for compromise selection: per-axis weights plus the
/// ideal/nadir points spanning the front.
struct CompromiseFrame {
    weights: Vec<f64>,
    ideal: Vec<f64>,
    nadir: Vec<f64>,
}

fn compromise_frame(
    front: &[ParetoSolution],
    objective: &ObjectiveData,
    m: usize,
) -> CompromiseFrame {
    let weights = pareto_weights(objective, m);
    let mut ideal = vec![f64::INFINITY; m];
    let mut nadir = vec![f64::NEG_INFINITY; m];
    for sol in front {
        for j in 0..m {
            ideal[j] = ideal[j].min(sol.objectives[j]);
            nadir[j] = nadir[j].max(sol.objectives[j]);
        }
    }
    CompromiseFrame {
        weights,
        ideal,
        nadir,
    }
}

fn compromise_distances(front: &[ParetoSolution], frame: &CompromiseFrame) -> Vec<f64> {
    front
        .iter()
        .map(|sol| {
            super::misc::compromise_distance(
                &sol.objectives,
                &frame.ideal,
                &frame.nadir,
                &frame.weights,
            )
        })
        .collect()
}

/// Judge every front member through the shared envelope choke-point before
/// any selection. Feasible members keep their rank/crowding identity but
/// carry the repaired parameters with per-axis objectives re-evaluated at
/// those parameters, so the reported score describes the projected
/// candidate. Infeasible members are refused (never selected); an empty
/// judged front is an explicit error, not a silent fallback.
///
/// # Errors
///
/// Returns a description when the spec or a member vector is invalid, or
/// when no member survives the envelopes.
#[derive(Debug)]
struct JudgedNsgaFront {
    members: Vec<ParetoSolution>,
    source_indices: Vec<usize>,
    refused_source_indices: Vec<usize>,
    submitted: usize,
}

fn judge_front_members(
    backend_name: &str,
    front: &[ParetoSolution],
    objective: &ObjectiveData,
    spec: &ConstraintSpec<'_>,
) -> Result<JudgedNsgaFront, ParetoValidationError> {
    let xs: Vec<Vec<f64>> = front
        .iter()
        .enumerate()
        .map(|(index, member)| {
            member.x.as_slice().map(<[f64]>::to_vec).ok_or_else(|| {
                ParetoValidationError::Invalid(format!(
                    "{backend_name} front member {index} has no parameter vector"
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let judged = judge_pareto_members_with_stop(backend_name, &xs, objective, spec)?;
    if judged.refused > 0 {
        log::info!(
            "{} judged {} front member(s): {} feasible, {} refused",
            backend_name,
            judged.submitted,
            judged.members.len(),
            judged.refused
        );
    }
    let source_indices = judged.members.iter().map(|member| member.index).collect();
    let members = judged
        .members
        .into_iter()
        .map(|member| {
            let source = &front[member.index];
            ParetoSolution {
                x: Array1::from(member.params),
                objectives: member.objectives,
                rank: source.rank,
                crowding_distance: source.crowding_distance,
            }
        })
        .collect();
    Ok(JudgedNsgaFront {
        members,
        source_indices,
        refused_source_indices: judged.refused_source_indices,
        submitted: judged.submitted,
    })
}

/// Normalised-compromise selection: the front point closest to the ideal
/// point after per-axis ideal/nadir normalisation.
///
/// This is deliberately *not* the configured scalar objective (minimax /
/// variance-penalised / CVaR): the scalar collapses the front to one number
/// before choosing, while the compromise policy picks the balanced tradeoff
/// inside the Pareto geometry. [`build_nsga_front_report`] records both
/// choices side by side so callers can compare their quality.
///
/// Callers must pass the judged (feasible, repaired, re-evaluated) front
/// from [`judge_front_members`], never the raw search front.
fn choose_compromise<'a>(
    front: &'a [ParetoSolution],
    objective: &ObjectiveData,
) -> Option<&'a ParetoSolution> {
    if !objective_vectors_are_finite(front) {
        return None;
    }
    let m = front[0].objectives.len();
    let frame = compromise_frame(front, objective, m);
    let distances = compromise_distances(front, &frame);
    front
        .iter()
        .zip(distances.iter())
        .min_by(|(_, da), (_, db)| da.total_cmp(db))
        .map(|(sol, _)| sol)
}

/// Label for one Pareto objective axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaObjectiveLabel {
    /// Axis index within the objective vector.
    pub index: usize,
    /// Human-readable axis name (`seat_N` for multi-measurement fronts).
    pub label: String,
    /// Loss type backing this axis.
    pub loss_type: String,
    /// Scalarisation weight for this axis (1/m when unweighted).
    pub weight: f64,
}

/// Constraint evidence for one front point: the configured scalar loss plus
/// the individual penalty violations behind it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaConstraintEvidence {
    /// Configured scalar objective (strategy reduction + penalties).
    pub scalar_loss: f64,
    /// Scalar reduction before penalties.
    pub base_scalar: f64,
    /// Summed penalty contribution (`scalar_loss - base_scalar`).
    pub total_penalty: f64,
    /// PEQ ceiling violation (response units).
    pub ceiling_violation: f64,
    /// Adjacent-filter spacing violation (octaves).
    pub spacing_violation: f64,
    /// Minimum-gain violation (dB).
    pub min_gain_violation: f64,
    /// True when every violation is exactly zero.
    pub feasible: bool,
}

/// One serialised rank-0 front point with its per-seat losses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaFrontPoint {
    /// Position within the reported front.
    pub index: usize,
    /// Per-objective (per-seat) losses, all minimised.
    pub objectives: Vec<f64>,
    /// Normalised-compromise distance to the ideal point.
    pub compromise_distance: f64,
    /// Non-dominated rank reported by the NSGA run.
    pub rank: usize,
    /// Crowding distance reported by the NSGA run.
    pub crowding_distance: f64,
    /// Constraint evidence for this point.
    pub constraint: NsgaConstraintEvidence,
}

/// Selection policy record contrasting the compromise pick with the
/// configured scalar baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaSelectionPolicy {
    /// Always `"normalized_compromise"`.
    pub rule: String,
    /// Per-axis weights used for normalisation.
    pub weights: Vec<f64>,
    /// Per-axis minima over the front.
    pub ideal: Vec<f64>,
    /// Per-axis maxima over the front.
    pub nadir: Vec<f64>,
    /// Front index picked by the compromise policy.
    pub selected_index: usize,
    /// Scalar baseline rule, e.g. `"configured_scalar:minimax"`.
    pub scalar_baseline_rule: String,
    /// Front index minimising the configured scalar loss.
    pub scalar_best_index: usize,
}

/// Replayable NSGA invocation parameters (problem bounds included).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaReplayParams {
    /// `"NSGA-II"` or `"NSGA-III"`.
    pub variant: String,
    /// RNG seed (`None` = non-deterministic).
    pub seed: Option<u64>,
    /// Population size.
    pub population_size: usize,
    /// Maximum objective evaluations.
    pub maxeval: usize,
    /// Number of decision parameters.
    pub n_params: usize,
    /// `(lower, upper)` bounds per parameter.
    pub bounds: Vec<[f64; 2]>,
    /// Whether an initial individual was seeded into the population.
    pub seeded_initial: bool,
}

/// Serializable NSGA rank-0 front: objective labels, per-seat losses,
/// constraint evidence, selection rule and replayable parameters.
///
/// Additive contract for other crates (e.g. roomeq-engine/workflow): this
/// struct is built after the run from the final front only, so it never
/// affects optimisation. `schema` is `"autoeq.nsga_front/v1"`. Consumers
/// comparing policies should use `selection.selected_index` (balanced
/// tradeoff) versus `selection.scalar_best_index` (configured scalar
/// minimax/variance optimum) together with each point's
/// `constraint.scalar_loss`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NsgaFrontReport {
    /// Schema marker: `"autoeq.nsga_front/v1"`.
    pub schema: String,
    /// Backend name, e.g. `"autoeq:nsga2"`.
    pub backend: String,
    /// One label per objective axis.
    pub objectives: Vec<NsgaObjectiveLabel>,
    /// Rank-0 front points in run order.
    pub points: Vec<NsgaFrontPoint>,
    /// Compromise-vs-scalar selection record.
    pub selection: NsgaSelectionPolicy,
    /// Parameters needed to replay the run.
    pub replay: NsgaReplayParams,
    /// Objective evaluations consumed.
    pub nfev: usize,
    /// Generations completed.
    pub generations: usize,
}

fn objective_labels(objective: &ObjectiveData, m: usize) -> Vec<NsgaObjectiveLabel> {
    if let Some(ref mo) = objective.multi_objective
        && mo.objectives.len() == m
    {
        return mo
            .objectives
            .iter()
            .enumerate()
            .map(|(i, obj)| NsgaObjectiveLabel {
                index: i,
                label: format!("seat_{i}"),
                loss_type: format!("{:?}", obj.loss_type),
                weight: mo.weights.get(i).copied().unwrap_or(1.0 / m as f64),
            })
            .collect();
    }
    (0..m)
        .map(|i| NsgaObjectiveLabel {
            index: i,
            label: if m == 1 {
                "scalar".to_string()
            } else {
                format!("objective_{i}")
            },
            loss_type: format!("{:?}", objective.loss_type),
            weight: 1.0 / m as f64,
        })
        .collect()
}

fn scalar_baseline_rule(objective: &ObjectiveData) -> String {
    match &objective.multi_objective {
        None => "configured_scalar:single".to_string(),
        Some(mo) => format!("configured_scalar:{:?}", mo.strategy).to_lowercase(),
    }
}

fn constraint_evidence(
    x: &[f64],
    objective: &ObjectiveData,
    scalar_loss: f64,
) -> NsgaConstraintEvidence {
    let total_penalty = compute_penalty_total(x, objective);
    let base_scalar = scalar_loss - total_penalty;
    let ceiling_violation = compute_ceiling_violation_into(
        &objective.freqs,
        x,
        objective.srate,
        objective.peq_model,
        objective.max_db,
    );
    let spacing_violation = viol_spacing_from_xs(x, objective.peq_model, objective.min_spacing_oct);
    let min_gain_violation = viol_min_gain_from_xs(x, objective.peq_model, objective.min_db);
    NsgaConstraintEvidence {
        scalar_loss,
        base_scalar,
        total_penalty,
        ceiling_violation,
        spacing_violation,
        min_gain_violation,
        feasible: ceiling_violation == 0.0 && spacing_violation == 0.0 && min_gain_violation == 0.0,
    }
}

/// Build the serialisable front report for an NSGA run.
///
/// Returns `None` when the front is empty. Per-point scalar losses are
/// re-evaluated once per front point (the front is small; the hot
/// optimisation loop is untouched).
pub fn build_nsga_front_report(
    backend_name: &str,
    cfg: &NsgaConfig,
    front: &[ParetoSolution],
    objective: &ObjectiveData,
    nfev: usize,
    generations: usize,
) -> Option<NsgaFrontReport> {
    if !objective_vectors_are_finite(front) {
        return None;
    }
    let scalar_scores: Vec<f64> = front
        .iter()
        .map(|solution| {
            compute_fitness_penalties_ref(solution.x.as_slice().unwrap_or(&[]), objective)
        })
        .collect();
    build_nsga_front_report_with_scores(
        backend_name,
        cfg,
        front,
        objective,
        &scalar_scores,
        nfev,
        generations,
    )
}

fn build_nsga_front_report_with_scores(
    backend_name: &str,
    cfg: &NsgaConfig,
    front: &[ParetoSolution],
    objective: &ObjectiveData,
    scalar_scores: &[f64],
    nfev: usize,
    generations: usize,
) -> Option<NsgaFrontReport> {
    if !objective_vectors_are_finite(front)
        || scalar_scores.len() != front.len()
        || scalar_scores.iter().any(|score| !score.is_finite())
    {
        return None;
    }
    let m = front[0].objectives.len();
    let frame = compromise_frame(front, objective, m);
    let distances = compromise_distances(front, &frame);
    let mut points = Vec::with_capacity(front.len());
    for (i, sol) in front.iter().enumerate() {
        let x = sol.x.as_slice().unwrap_or(&[]);
        points.push(NsgaFrontPoint {
            index: i,
            objectives: sol.objectives.clone(),
            compromise_distance: distances[i],
            rank: sol.rank,
            crowding_distance: sol.crowding_distance,
            constraint: constraint_evidence(x, objective, scalar_scores[i]),
        });
    }
    let selected_index = points
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.compromise_distance.total_cmp(&b.compromise_distance))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let scalar_best_index = points
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.constraint
                .scalar_loss
                .total_cmp(&b.constraint.scalar_loss)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    Some(NsgaFrontReport {
        schema: "autoeq.nsga_front/v1".to_string(),
        backend: backend_name.to_string(),
        objectives: objective_labels(objective, m),
        points,
        selection: NsgaSelectionPolicy {
            rule: "normalized_compromise".to_string(),
            weights: frame.weights,
            ideal: frame.ideal,
            nadir: frame.nadir,
            selected_index,
            scalar_baseline_rule: scalar_baseline_rule(objective),
            scalar_best_index,
        },
        replay: NsgaReplayParams {
            variant: variant_label(cfg.variant).to_string(),
            seed: cfg.seed,
            population_size: cfg.population_size,
            maxeval: cfg.maxeval,
            n_params: cfg.bounds.len(),
            bounds: cfg.bounds.iter().map(|&(lo, hi)| [lo, hi]).collect(),
            seeded_initial: cfg.x0.is_some(),
        },
        nfev,
        generations,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "binds search, validated-front, and returned-winner evidence from one NSGA invocation"
)]
fn nsga_dispatch_report(
    backend_name: &str,
    search_front: &[ParetoSolution],
    judged: &JudgedNsgaFront,
    scalar_scores: &[f64],
    selection: &NsgaFrontReport,
    returned_parameters: &[f64],
    nfev: usize,
    generations: usize,
) -> Result<autoeq_optim_types::ParetoDispatchReport, String> {
    if judged.members.len() != judged.source_indices.len()
        || judged.members.len() != scalar_scores.len()
        || selection.points.len() != judged.members.len()
    {
        return Err("NSGA report inputs have inconsistent candidate counts".to_string());
    }
    let mut candidates = Vec::with_capacity(judged.members.len());
    for (candidate_index, member) in judged.members.iter().enumerate() {
        let source_index = judged.source_indices[candidate_index];
        let original = search_front
            .get(source_index)
            .ok_or_else(|| "NSGA report source index is out of range".to_string())?;
        let crowding_distance = if original.crowding_distance.is_finite() {
            if original.crowding_distance < 0.0 {
                return Err("NSGA reported a negative crowding distance".to_string());
            }
            Some(autoeq_optim_types::ParetoCrowdingDistance::Finite(
                original.crowding_distance,
            ))
        } else if original.crowding_distance == f64::INFINITY {
            Some(autoeq_optim_types::ParetoCrowdingDistance::Unbounded)
        } else {
            return Err("NSGA reported an invalid crowding distance".to_string());
        };
        candidates.push(autoeq_optim_types::ParetoCandidateEvidence {
            source_index,
            search_parameters: original.x.as_slice().unwrap_or(&[]).to_vec(),
            search_objectives: original.objectives.clone(),
            validated_parameters: member.x.as_slice().unwrap_or(&[]).to_vec(),
            validated_objectives: member.objectives.clone(),
            rank: Some(original.rank),
            crowding_distance,
            scalar_loss: Some(scalar_scores[candidate_index]),
        });
    }
    let selected_candidate_index = selection.selection.selected_index;
    let scalar_best_index = selection.selection.scalar_best_index;
    let selected_source_index = *judged
        .source_indices
        .get(selected_candidate_index)
        .ok_or_else(|| "NSGA selected candidate index is out of range".to_string())?;
    let scalar_best_source_index = *judged
        .source_indices
        .get(scalar_best_index)
        .ok_or_else(|| "NSGA scalar-best candidate index is out of range".to_string())?;
    let scalar_best_loss = *scalar_scores
        .get(scalar_best_index)
        .ok_or_else(|| "NSGA scalar-best score index is out of range".to_string())?;
    let sensitivity = super::misc::selection_sensitivity(
        &judged
            .members
            .iter()
            .map(|member| member.objectives.clone())
            .collect::<Vec<_>>(),
        &selection.selection.ideal,
        &selection.selection.nadir,
        &selection.selection.weights,
        selected_candidate_index,
    )
    .and_then(|(runner_up, margin, flip)| {
        judged.source_indices.get(runner_up).map(|&source| {
            autoeq_optim_types::SelectionSensitivity {
                runner_up_candidate_index: runner_up,
                runner_up_source_index: source,
                margin,
                weight_flip_radius: flip,
            }
        })
    });
    let objective_units: Vec<String> = selection
        .objectives
        .iter()
        .map(|label| {
            if label.loss_type.contains("Flat") {
                "dB (ERB/band RMS blend)".to_string()
            } else if label.loss_type.contains("Score") {
                "scalar score-loss units".to_string()
            } else {
                "scalar loss units".to_string()
            }
        })
        .collect();
    Ok(autoeq_optim_types::ParetoDispatchReport {
        schema: "roomeq.pareto_dispatch/v1".to_string(),
        backend: backend_name.to_string(),
        submitted_count: judged.submitted,
        refused_source_indices: judged.refused_source_indices.clone(),
        candidates,
        selection: autoeq_optim_types::ParetoSelectionEvidence {
            rule: selection.selection.rule.clone(),
            weights: selection.selection.weights.clone(),
            ideal: selection.selection.ideal.clone(),
            nadir: selection.selection.nadir.clone(),
            selected_candidate_index,
            selected_source_index,
            scalar_baseline_rule: Some(selection.selection.scalar_baseline_rule.clone()),
            scalar_best_source_index: Some(scalar_best_source_index),
            scalar_best_loss: Some(scalar_best_loss),
            objective_units,
            sensitivity,
        },
        returned_parameters: returned_parameters.to_vec(),
        search_evaluations: Some(nfev),
        generations: Some(generations),
    })
}

/// Serialise a front report to JSON (compact: fronts can hold dozens of
/// points, so this stays on one log line at debug level).
pub fn nsga_front_report_json(report: &NsgaFrontReport) -> String {
    serde_json::to_string(report).unwrap_or_else(|e| format!(r#"{{"error":{e:?}}}"#))
}

fn pareto_weights(objective: &ObjectiveData, m: usize) -> Vec<f64> {
    if let Some(ref mo) = objective.multi_objective
        && mo.weights.len() == m
    {
        return mo.weights.clone();
    }
    vec![1.0 / m as f64; m]
}

fn log_pareto_front(name: &str, front: &[ParetoSolution], selected: &ParetoSolution) {
    if front.is_empty() {
        return;
    }
    log::info!("{} Pareto front: {} rank-0 points", name, front.len());
    let mut ranked = front.iter().collect::<Vec<_>>();
    ranked.sort_by(|a, b| sum_objectives(&a.objectives).total_cmp(&sum_objectives(&b.objectives)));
    for (i, sol) in ranked.into_iter().take(8).enumerate() {
        log::info!(
            "  Pareto #{:02}: objectives=[{}]{}",
            i + 1,
            format_objectives(&sol.objectives),
            if std::ptr::eq(sol, selected) {
                " selected"
            } else {
                ""
            }
        );
    }
}

fn format_objectives(objectives: &[f64]) -> String {
    objectives
        .iter()
        .map(|v| format!("{:.6}", v))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sum_objectives(objectives: &[f64]) -> f64 {
    objectives.iter().sum::<f64>()
}

fn variant_label(variant: NsgaVariant) -> &'static str {
    match variant {
        NsgaVariant::Nsga2 => "NSGA-II",
        NsgaVariant::Nsga3 => "NSGA-III",
    }
}

#[cfg(test)]
mod nsga_front_report_tests {
    use super::super::backend::{FilterOptimizer, FilterOptimizerOutput};
    use super::super::compute::compute_pareto_objectives;
    use super::super::constraint_envelope::{ConstraintSpec, ParetoValidationError};
    use super::super::loss::{Objective, ObjectiveContext};
    use super::super::params::OptimParams;
    use super::super::run_control::OptimizerRunControl;
    use super::{
        AutoeqNsgaBackend, NsgaConfig, NsgaVariant, ObjectiveData, ParetoSolution,
        build_nsga_front_report, choose_compromise, judge_front_members, nsga_front_report_json,
    };
    use crate::loss::LossType;
    use crate::roomeq::MultiMeasurementStrategy;
    use crate::{MultiObjectiveData, ObjectiveDataBuilder, PeqModel};
    use ndarray::Array1;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    struct GainDistance {
        center_db: f64,
    }

    impl Objective for GainDistance {
        fn compute(&self, parameters: &[f64], _context: &ObjectiveContext<'_>) -> f64 {
            parameters
                .get(2)
                .map_or(f64::INFINITY, |gain| (gain - self.center_db).powi(2))
        }
    }

    struct ScoreCallCounter(std::sync::atomic::AtomicUsize);

    impl Objective for ScoreCallCounter {
        fn compute(&self, _parameters: &[f64], _context: &ObjectiveContext<'_>) -> f64 {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            1.0
        }
    }

    fn base_objective() -> ObjectiveData {
        let freqs = Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0]);
        let n = freqs.len();
        ObjectiveDataBuilder::new(
            freqs,
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .min_spacing_oct(0.5)
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .build()
        .expect("valid base objective")
    }

    fn two_seat_objective(weights: Vec<f64>) -> ObjectiveData {
        let mut obj = base_objective();
        let seat = obj.clone();
        obj.multi_objective = Some(MultiObjectiveData {
            objectives: vec![obj.clone(), seat],
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights,
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        obj
    }

    fn tradeoff_objective() -> ObjectiveData {
        let objective_for = |center_db| {
            let mut objective = base_objective();
            objective.loss_type = LossType::SpeakerScore;
            objective.min_db = -6.0;
            objective.max_db = 6.0;
            objective.objective = Some(Arc::new(GainDistance { center_db }));
            objective
        };
        let left = objective_for(-1.0);
        let right = objective_for(1.0);
        let mut objective = left.clone();
        objective.multi_objective = Some(MultiObjectiveData {
            objectives: vec![left, right],
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        objective
    }

    fn candidate_at_gain(gain_db: f64) -> Vec<f64> {
        vec![500.0_f64.log10(), 1.0, gain_db]
    }

    fn sol(o1: f64, o2: f64) -> ParetoSolution {
        // One neutral peak filter: valid for the single-filter test objective.
        let x = Array1::from(vec![500f64.log10(), 1.0, 0.0]);
        ParetoSolution {
            x,
            objectives: vec![o1, o2],
            rank: 0,
            crowding_distance: 1.0,
        }
    }

    fn cfg() -> NsgaConfig {
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            x0: None,
            population_size: 16,
            maxeval: 64,
            variant: NsgaVariant::Nsga2,
            seed: Some(1),
            ..Default::default()
        }
    }

    #[test]
    fn conflicting_front_selects_balanced_compromise() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0), sol(10.0, 0.0)];
        let best = choose_compromise(&front, &objective).expect("non-empty front");
        assert_eq!(best.objectives, vec![5.0, 5.0]);

        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.schema, "autoeq.nsga_front/v1");
        assert_eq!(report.backend, "autoeq:nsga2");
        assert_eq!(report.selection.rule, "normalized_compromise");
        assert_eq!(report.selection.selected_index, 1);
        assert_eq!(
            report.selection.scalar_baseline_rule,
            "configured_scalar:weightedsum"
        );
        // WeightedSum ties at 5.0 everywhere: scalar-best is the first minimum.
        assert_eq!(report.selection.scalar_best_index, 0);
        assert_eq!(report.objectives.len(), 2);
        assert_eq!(report.objectives[0].label, "seat_0");
        assert_eq!(report.objectives[1].label, "seat_1");
        assert_eq!(report.replay.variant, "NSGA-II");
        assert_eq!(report.replay.seed, Some(1));
        assert_eq!(report.replay.population_size, 16);
        assert_eq!(report.replay.maxeval, 64);
        assert_eq!(report.replay.n_params, 1);
        assert_eq!(report.nfev, 64);
        assert_eq!(report.generations, 4);
        for point in &report.points {
            assert_eq!(point.objectives.len(), 2);
            assert!(point.compromise_distance.is_finite());
            assert!(point.constraint.scalar_loss.is_finite());
        }
    }

    #[test]
    fn report_json_round_trip() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        let json = nsga_front_report_json(&report);
        assert!(json.contains("autoeq.nsga_front/v1"));
        assert!(json.contains("normalized_compromise"));
        let decoded: super::NsgaFrontReport =
            serde_json::from_str(&json).expect("report JSON decodes");
        assert_eq!(decoded, report);
    }

    #[test]
    fn duplicates_select_first_deterministically() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        // Duplicate nondominated points plus a dominated one: both copies are
        // kept, and the tie resolves to the first index every time.
        let front = vec![sol(3.0, 3.0), sol(3.0, 3.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.points.len(), 3);
        assert_eq!(report.selection.selected_index, 0);
        assert!(
            (report.points[0].compromise_distance - report.points[1].compromise_distance).abs()
                < 1e-15
        );
    }

    #[test]
    fn constant_axis_does_not_poison_normalisation() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        // First axis is constant (zero ideal-nadir span): it must contribute
        // 0.0 to the distance, leaving the second axis decisive.
        let front = vec![sol(5.0, 1.0), sol(5.0, 9.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.selection.ideal, vec![5.0, 1.0]);
        assert_eq!(report.selection.nadir, vec![5.0, 9.0]);
        assert_eq!(report.points[0].compromise_distance, 0.0);
        assert!(report.points[1].compromise_distance > 0.0);
        assert_eq!(report.selection.selected_index, 0);
    }

    #[test]
    fn extreme_weights_ignore_zero_weight_axis() {
        let objective = two_seat_objective(vec![1.0, 0.0]);
        let front = vec![sol(0.0, 100.0), sol(1.0, 0.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.selection.weights, vec![1.0, 0.0]);
        assert_eq!(report.points[0].compromise_distance, 0.0);
        assert_eq!(report.selection.selected_index, 0);
    }

    #[test]
    fn empty_front_returns_none() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        assert!(choose_compromise(&[], &objective).is_none());
        assert!(build_nsga_front_report("autoeq:nsga2", &cfg(), &[], &objective, 0, 0).is_none());
    }

    #[test]
    fn exhausted_search_cap_uses_validation_front_for_compromise_ordering() {
        let objective = tradeoff_objective();
        let control = OptimizerRunControl::new(NonZeroUsize::new(1).expect("positive cap"));
        let search = objective.with_run_control(control.clone());

        // Consume the single search slot. Later Pareto calls through this view
        // are deliberately refused as +infinity by the exhausted search gate.
        assert!(
            compute_pareto_objectives(&candidate_at_gain(0.0), &search)
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(control.snapshot().budget_exhausted);

        let raw_front = [-1.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(rank, gain)| ParetoSolution {
                x: Array1::from(candidate_at_gain(gain)),
                objectives: vec![0.0, 0.0],
                rank,
                crowding_distance: 1.0,
            })
            .collect::<Vec<_>>();
        let invalid_search_front = judge_front_members(
            "test-nsga",
            &raw_front,
            &search,
            &ConstraintSpec::unconstrained(),
        )
        .expect_err("an exhausted search view cannot be used for validation scoring");
        assert!(matches!(
            invalid_search_front,
            ParetoValidationError::Invalid(_)
        ));

        let validation = search.post_search_validation_view();
        let finite_front = judge_front_members(
            "test-nsga",
            &raw_front,
            &validation,
            &ConstraintSpec::unconstrained(),
        )
        .expect("validation scores are outside the exhausted search cap");
        assert_eq!(
            finite_front
                .members
                .iter()
                .map(|point| point.objectives.clone())
                .collect::<Vec<_>>(),
            vec![vec![0.0, 4.0], vec![1.0, 1.0], vec![4.0, 0.0]]
        );
        let best =
            choose_compromise(&finite_front.members, &validation).expect("finite tradeoff point");
        assert!((best.x[2] - 0.0).abs() < 1e-12);
        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluations_started, 1);
        assert_eq!(snapshot.validation_evaluations_started, 3);
        assert_eq!(snapshot.validation_evaluations_completed, 3);
    }

    #[test]
    fn fixed_seed_nsga16_cap_allows_finite_post_search_front_scoring() {
        let objective = tradeoff_objective();
        let control = OptimizerRunControl::new(NonZeroUsize::new(16).expect("positive cap"));
        let search = objective.with_run_control(control.clone());
        let args = crate::OptimizationConfig {
            num_filters: 1,
            population: 16,
            maxeval: 16,
            seed: Some(20261003),
            no_parallel: true,
            ..crate::OptimizationConfig::default()
        };
        let params = OptimParams::from(&args);
        let backend = AutoeqNsgaBackend::new_nsga2("autoeq:nsga2");
        let lower = vec![2.0, 0.3, -6.0];
        let upper = vec![3.0, 8.0, 6.0];
        let mut x = vec![500.0_f64.log10(), 1.0, 0.0];
        let profile = backend
            .evaluation_budget_profile(&lower, &upper, &params)
            .expect("NSGA reports its search budget profile");
        assert_eq!(profile.requested_evaluations, 16);
        assert_eq!(profile.solver_evaluation_limit, Some(16));
        assert_eq!(profile.minimum_complete_batch, 16);

        let output = backend.optimize_with_report(&mut x, &lower, &upper, search, &params, None);
        let (status, loss) = match output {
            FilterOptimizerOutput::Completed {
                result: Ok(result),
                pareto_report: Some(report),
            } => {
                report
                    .validate()
                    .expect("dispatch report is internally consistent");
                assert_eq!(report.returned_parameters, x);
                let selected = &report.candidates[report.selection.selected_candidate_index];
                assert_eq!(selected.validated_parameters, x);
                assert_eq!(
                    selected.source_index,
                    report.selection.selected_source_index
                );
                result
            }
            other => panic!("fixed-seed NSGA should return a validated report, got {other:?}"),
        };
        assert!(loss.is_finite(), "status={status}");
        assert!(status.contains("selected compromise scalar loss"));
        assert!(x.iter().all(|value| value.is_finite()));

        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluation_budget, 16);
        assert_eq!(snapshot.evaluations_started, 16);
        assert!(snapshot.budget_exhausted);
        assert!(snapshot.validation_evaluations_started > 0);
        assert_eq!(
            snapshot.validation_evaluations_started,
            snapshot.validation_evaluations_completed
        );
    }

    #[test]
    fn compromise_and_report_refuse_nonfinite_or_mismatched_objectives() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let infinite_front = vec![
            sol(f64::INFINITY, f64::INFINITY),
            sol(f64::INFINITY, f64::INFINITY),
        ];
        // The old normalization treated inf-inf as a non-finite span and set
        // every axis distance to zero, so this front selected its first row.
        assert_eq!(
            super::super::misc::compromise_distance(
                &[f64::INFINITY, f64::INFINITY],
                &[f64::INFINITY, f64::INFINITY],
                &[f64::INFINITY, f64::INFINITY],
                &[0.5, 0.5],
            ),
            0.0
        );
        assert!(choose_compromise(&infinite_front, &objective).is_none());
        assert!(
            build_nsga_front_report("autoeq:nsga2", &cfg(), &infinite_front, &objective, 16, 1)
                .is_none()
        );

        let nan_front = vec![sol(f64::NAN, 1.0), sol(1.0, 1.0)];
        assert!(choose_compromise(&nan_front, &objective).is_none());
        let mismatched_front = vec![sol(0.0, 1.0), {
            let mut point = sol(1.0, 0.0);
            point.objectives.pop();
            point
        }];
        assert!(choose_compromise(&mismatched_front, &objective).is_none());
    }

    #[test]
    fn invalid_report_front_is_rejected_before_scalar_scoring() {
        let counter = Arc::new(ScoreCallCounter(std::sync::atomic::AtomicUsize::new(0)));
        let mut objective = two_seat_objective(vec![0.5, 0.5]);
        let multi = objective
            .multi_objective
            .as_mut()
            .expect("two-seat objective");
        for seat in &mut multi.objectives {
            seat.loss_type = LossType::SpeakerScore;
            seat.objective = Some(counter.clone());
        }
        let invalid_front = vec![sol(f64::NAN, 1.0)];

        assert!(
            build_nsga_front_report("autoeq:nsga2", &cfg(), &invalid_front, &objective, 16, 1)
                .is_none()
        );
        assert_eq!(counter.0.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn per_point_evidence_is_internally_consistent() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        for point in &report.points {
            let ev = &point.constraint;
            assert!((ev.scalar_loss - (ev.base_scalar + ev.total_penalty)).abs() < 1e-9);
            assert!(
                ev.feasible
                    == (ev.ceiling_violation == 0.0
                        && ev.spacing_violation == 0.0
                        && ev.min_gain_violation == 0.0)
            );
            assert!(ev.ceiling_violation >= 0.0);
            assert!(ev.spacing_violation >= 0.0);
            assert!(ev.min_gain_violation >= 0.0);
        }
        // scalar_best_index is the argmin of the reported scalar losses.
        let best = report
            .points
            .iter()
            .min_by(|a, b| {
                a.constraint
                    .scalar_loss
                    .total_cmp(&b.constraint.scalar_loss)
            })
            .expect("points");
        assert_eq!(report.selection.scalar_best_index, best.index);
    }
}
