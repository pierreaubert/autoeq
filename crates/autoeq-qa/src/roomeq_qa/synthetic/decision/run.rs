
use super::super::consts::SAMPLE_RATE;
use super::super::types::TestResult;
use super::candidate::nsga_decision;
use super::candidate::nsga2_pool;
use super::candidate::pareto_knee_decision;
use super::candidate::to_pareto_filters;
use super::continuous::continuous_expected_fixture;
use super::continuous::continuous_objective_name;
use super::continuous::continuous_scalarisation;
use super::continuous::continuous_search_budget;
use super::helpers::canonical_fixture;
use super::helpers::discrete_config;
use super::helpers::fail;
use super::helpers::modal_fixture;
use super::helpers::seat_positions_1d;
use super::helpers::sized_fixture;
use super::helpers::validate_front;
use super::report::report_continuous_case;
use super::report::report_modal_phase_result;
use super::types::MatrixCaps;
use super::types::matrix_caps;
use crate::roomeq_qa::registry::{DecisionCaseKind, DecisionCaseSpec, QaTier, load_registry};
use autoeq_optim::optim::pareto::ParetoFilter;
use roomeq_engine::multiseat::{
    MultiSeatMeasurements, optimize_multiseat, optimize_multiseat_continuous_area_with_budget,
};
use roomeq_model::{
    AreaPriorKind, AreaQuadratureKind, ContinuousListeningAreaConfig, Curve, MultiSeatConfig,
    MultiSeatStrategy,
};
use std::time::Instant;

pub(super) fn run_nsga_case(spec: &DecisionCaseSpec, three_objective: bool) -> TestResult {
    let variant = if three_objective { "nsga3" } else { "nsga2" };
    let name = format!("decision/{}/{}", spec.id, variant);
    match nsga_decision(spec, three_objective) {
        Ok((canonical, front_size)) => TestResult {
            name,
            passed: true,
            pre_score: front_size as f64,
            post_score: canonical as f64,
            epa_preference: None,
            reason: format!(
                "OK: {variant} conflicting-objective decision is deterministic (seed {}, pool {} -> front {front_size} within population {}, pick pool index {canonical})",
                spec.seed,
                nsga2_pool().len(),
                spec.population,
            ),
        },
        Err(reason) => fail(name, reason),
    }
}

pub(super) fn run_pareto_knee_case(spec: &DecisionCaseSpec) -> TestResult {
    let name = format!("decision/{}/pareto_knee", spec.id);
    match pareto_knee_decision(spec) {
        Ok((canonical, front_size)) => TestResult {
            name,
            passed: true,
            pre_score: front_size as f64,
            post_score: canonical as f64,
            epa_preference: None,
            reason: format!(
                "OK: pareto knee pick is deterministic (seed {}, front {front_size}, pick pool index {canonical})",
                spec.seed,
            ),
        },
        Err(reason) => fail(name, reason),
    }
}

pub(super) fn run_invalid_front_case(spec: &DecisionCaseSpec) -> TestResult {
    let name = format!("decision/{}/invalid_front", spec.id);
    let empty: Vec<ParetoFilter> = Vec::new();
    if validate_front(&empty).is_ok() {
        return fail(name, "empty front was accepted".to_string());
    }
    let mut nan_front = to_pareto_filters(&nsga2_pool()[..2], false);
    nan_front[0].flatness_loss = f64::NAN;
    if validate_front(&nan_front).is_ok() {
        return fail(name, "NaN front entry was accepted".to_string());
    }
    let mut inf_front = to_pareto_filters(&nsga2_pool()[..2], false);
    inf_front[1] = ParetoFilter {
        flatness_loss: f64::INFINITY,
        ..inf_front[1].clone()
    };
    if validate_front(&inf_front).is_ok() {
        return fail(name, "infinite front entry was accepted".to_string());
    }
    let mut zero_count = to_pareto_filters(&nsga2_pool()[..2], false);
    zero_count[0].num_filters = 0;
    if validate_front(&zero_count).is_ok() {
        return fail(name, "zero-filter front entry was accepted".to_string());
    }
    TestResult {
        name,
        passed: true,
        pre_score: 0.0,
        post_score: 0.0,
        epa_preference: None,
        reason: "OK: empty/NaN/infinite/zero-count fronts rejected before decision".to_string(),
    }
}

pub(super) fn run_measured_support_case(spec: &DecisionCaseSpec) -> TestResult {
    let name = format!("decision/{}/measured_support", spec.id);
    // Curves without phase must be rejected: MSO needs measured support.
    let phaseless: Vec<Vec<Curve>> = canonical_fixture()
        .iter()
        .map(|sub| {
            sub.iter()
                .map(|curve| Curve {
                    phase: None,
                    ..curve.clone()
                })
                .collect()
        })
        .collect();
    let config = MultiSeatConfig {
        enabled: true,
        strategy: MultiSeatStrategy::Average,
        ..Default::default()
    };
    match MultiSeatMeasurements::new(phaseless) {
        Ok(measurements) => {
            match optimize_multiseat(&measurements, &config, (20.0, 120.0), SAMPLE_RATE) {
                Ok(_) => fail(name, "phaseless measurements were accepted".to_string()),
                Err(_) => TestResult {
                    name,
                    passed: true,
                    pre_score: 0.0,
                    post_score: 0.0,
                    epa_preference: None,
                    reason: "OK: missing phase rejected at optimization".to_string(),
                },
            }
        }
        Err(_) => TestResult {
            name,
            passed: true,
            pre_score: 0.0,
            post_score: 0.0,
            epa_preference: None,
            reason: "OK: missing phase rejected at measurement build".to_string(),
        },
    }
}

pub(super) fn run_phase_permutation_case(spec: &DecisionCaseSpec) -> TestResult {
    let name = format!("decision/{}/phase_permutation", spec.id);
    let base = sized_fixture(spec.subs, spec.seats);
    let config = discrete_config(MultiSeatStrategy::Average);
    let run = |measurements: &MultiSeatMeasurements| {
        optimize_multiseat(measurements, &config, (20.0, 120.0), SAMPLE_RATE)
            .map(|result| result.objective_before)
            .map_err(|error| error.to_string())
    };
    let base_ms = match MultiSeatMeasurements::new(base) {
        Ok(measurements) => measurements,
        Err(error) => return fail(name, format!("failed to build measurements: {error}")),
    };
    let before = match run(&base_ms) {
        Ok(value) => value,
        Err(error) => return fail(name, format!("optimization failed: {error}")),
    };
    // Permute seat order within every sub: the discrete objective must not
    // depend on seat slot order.
    let mut seat_permuted = base_ms.measurements.clone();
    for sub in &mut seat_permuted {
        sub.reverse();
    }
    let seat_ms = match MultiSeatMeasurements::new(seat_permuted) {
        Ok(measurements) => measurements,
        Err(error) => {
            return fail(
                name,
                format!("failed to build permuted measurements: {error}"),
            );
        }
    };
    let seat_before = match run(&seat_ms) {
        Ok(value) => value,
        Err(error) => return fail(name, format!("permuted optimization failed: {error}")),
    };
    if (before - seat_before).abs() > 1e-9 {
        return fail(
            name,
            format!("seat permutation changed objective {before:.6} -> {seat_before:.6}"),
        );
    }
    // Permute sub order: identical reasoning for the sub axis.
    let mut sub_permuted = base_ms.measurements.clone();
    sub_permuted.reverse();
    let sub_ms = match MultiSeatMeasurements::new(sub_permuted) {
        Ok(measurements) => measurements,
        Err(error) => {
            return fail(
                name,
                format!("failed to build permuted measurements: {error}"),
            );
        }
    };
    let sub_before = match run(&sub_ms) {
        Ok(value) => value,
        Err(error) => return fail(name, format!("permuted optimization failed: {error}")),
    };
    if (before - sub_before).abs() > 1e-9 {
        return fail(
            name,
            format!("sub permutation changed objective {before:.6} -> {sub_before:.6}"),
        );
    }
    TestResult {
        name,
        passed: true,
        pre_score: before,
        post_score: seat_before,
        epa_preference: None,
        reason: format!(
            "OK: seat/sub permutation invariant (seed {}, objective {before:.6})",
            spec.seed,
        ),
    }
}

pub(super) fn run_continuous_case(spec: &DecisionCaseSpec, caps: MatrixCaps) -> TestResult {
    let objective = continuous_objective_name(spec);
    let name = format!("decision/{}/continuous_{objective}", spec.id);
    let scalarisation = match continuous_scalarisation(spec) {
        Ok(scalarisation) => scalarisation,
        Err(reason) => return fail(name, reason),
    };
    let outer_points = spec.outer_points.min(caps.points).max(4);
    let fixture =
        if spec.kind == DecisionCaseKind::ContinuousExpected && spec.subs == 2 && spec.seats == 2 {
            continuous_expected_fixture()
        } else {
            sized_fixture(spec.subs, spec.seats)
        };
    let measurements = match MultiSeatMeasurements::new(fixture) {
        Ok(measurements) => measurements,
        Err(error) => return fail(name, format!("failed to build measurements: {error}")),
    };
    let config = MultiSeatConfig {
        enabled: true,
        strategy: MultiSeatStrategy::ContinuousArea,
        continuous_area: Some(ContinuousListeningAreaConfig {
            dimensions: 1,
            bounds: vec![(0.0, 1.0)],
            seat_positions: seat_positions_1d(spec.seats),
            prior: AreaPriorKind::Uniform,
            quadrature: AreaQuadratureKind::Sobol {
                num_points: outer_points,
                seed: spec.seed,
            },
            scalarisation,
            idw_power: 2.0,
        }),
        ..Default::default()
    };
    let start = Instant::now();
    let result = optimize_multiseat_continuous_area_with_budget(
        &measurements,
        &config,
        (20.0, 120.0),
        SAMPLE_RATE,
        &continuous_search_budget(spec),
    );
    let elapsed_ms = start.elapsed().as_millis() as u64;
    let (result, search_report) = match result {
        Ok(result) => result,
        Err(error) => return fail(name, format!("optimization failed: {error}")),
    };
    let mut row = report_continuous_case(spec, name, objective, outer_points, elapsed_ms, &result);
    row.reason.push_str(&format!(
        "; search_outer_evaluations={} search_generations={} search_stop={} search_stopped_early={} search_elapsed_ms={} search_best_loss={} search_counts_exclude_baseline_final_and_inner_positions=true",
        search_report.evaluations, search_report.generations_run,
        search_report.stop_reason, search_report.stopped_early,
        search_report.elapsed.as_millis(), search_report.best_loss,
    ));
    row
}

pub(super) fn run_modal_phase_case(spec: &DecisionCaseSpec) -> TestResult {
    let name = format!("decision/{}/modal_phase", spec.id);
    let fixture: Vec<Vec<Curve>> = if spec.subs == 2 && spec.seats == 2 {
        modal_fixture().clone()
    } else {
        sized_fixture(spec.subs, spec.seats)
    };
    let measurements = match MultiSeatMeasurements::new(fixture) {
        Ok(measurements) => measurements,
        Err(error) => return fail(name, format!("failed to build measurements: {error}")),
    };
    let config = discrete_config(MultiSeatStrategy::ModalBasis);
    let result = match optimize_multiseat(&measurements, &config, (20.0, 120.0), SAMPLE_RATE) {
        Ok(result) => result,
        Err(error) => return fail(name, format!("optimization failed: {error}")),
    };
    report_modal_phase_result(spec, name, &result)
}

/// Dispatch one registry decision case to its invoked test.
pub(in super::super) fn run_decision_case(spec: &DecisionCaseSpec, caps: MatrixCaps) -> TestResult {
    match spec.kind {
        DecisionCaseKind::Nsga2Decision => run_nsga_case(spec, false),
        DecisionCaseKind::Nsga3Decision => run_nsga_case(spec, true),
        DecisionCaseKind::ParetoFront => run_pareto_knee_case(spec),
        DecisionCaseKind::InvalidFront => run_invalid_front_case(spec),
        DecisionCaseKind::MeasuredSupport => run_measured_support_case(spec),
        DecisionCaseKind::PhasePermutation => run_phase_permutation_case(spec),
        DecisionCaseKind::ContinuousExpected
        | DecisionCaseKind::ContinuousCvar
        | DecisionCaseKind::ContinuousWorstCase => run_continuous_case(spec, caps),
        DecisionCaseKind::ModalPhase => run_modal_phase_case(spec),
    }
}

/// Run the registry-backed decision matrix for one tier. An empty selection
/// is a failure, never a silent pass: it means the matrix was filtered away.
pub(in super::super) fn run_release_decision_matrix_for(tier: QaTier) -> Vec<TestResult> {
    let registry = match load_registry() {
        Ok(registry) => registry,
        Err(error) => {
            return vec![fail(
                "decision/registry".to_string(),
                format!("failed to load RoomEQ QA registry: {error:#}"),
            )];
        }
    };
    let caps = matrix_caps(tier);
    let specs: Vec<&DecisionCaseSpec> = registry.decision_cases_for(tier).collect();
    if specs.is_empty() {
        return vec![fail(
            "decision/matrix_empty".to_string(),
            format!("no decision cases selected for tier '{tier:?}'; refusing an empty matrix"),
        )];
    }
    specs
        .iter()
        .map(|spec| run_decision_case(spec, caps))
        .collect()
}

/// PR-tier decision matrix: the subset that runs inside the binary guard
/// phase and the fast unit-test path.
pub(in super::super) fn run_release_decision_matrix() -> Vec<TestResult> {
    run_release_decision_matrix_for(QaTier::Pr)
}
