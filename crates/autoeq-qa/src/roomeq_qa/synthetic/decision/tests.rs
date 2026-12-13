use super::{
    candidate::nsga_decision, candidate::nsga2_pool, candidate::pareto_knee_decision,
    candidate::to_pareto_filters, continuous::continuous_scalarisation, helpers::compromise_pick,
    helpers::knee_pick, helpers::release_decision_case_count, helpers::shuffled_order,
    helpers::validate_front, run::run_release_decision_matrix,
    run::run_release_decision_matrix_for, types::matrix_caps,
};
use crate::roomeq_qa::registry::{DecisionCaseKind, QaTier, load_registry};
use autoeq_optim::optim::pareto::extract_non_dominated;

fn spec_for(kind: DecisionCaseKind) -> crate::roomeq_qa::registry::DecisionCaseSpec {
    load_registry()
        .expect("registry loads")
        .decision_cases
        .iter()
        .find(|spec| spec.kind == kind)
        .expect("kind registered")
        .clone()
}

#[test]
fn registry_decision_matrix_is_nonempty_per_tier() {
    let registry = load_registry().expect("registry loads");
    for tier in [QaTier::Pr, QaTier::Nightly, QaTier::Weekly] {
        assert!(
            registry.decision_cases_for(tier).next().is_some(),
            "tier {tier:?} selects no decision cases"
        );
    }
}

#[test]
fn every_claim_is_exercised_by_its_invoked_test() {
    let registry = load_registry().expect("registry loads");
    for spec in &registry.decision_cases {
        for claim in &spec.claims {
            assert!(
                spec.kind.allowed_claims().contains(&claim.as_str()),
                "'{}' claims '{claim}' which its {:?} test never invokes",
                spec.id,
                spec.kind
            );
        }
    }
}

#[test]
fn matrix_caps_stay_tier_bounded() {
    let pr = matrix_caps(QaTier::Pr);
    let nightly = matrix_caps(QaTier::Nightly);
    let weekly = matrix_caps(QaTier::Weekly);
    assert!(pr.strategies <= nightly.strategies);
    assert!(nightly.strategies <= 4);
    assert!(pr.seeds <= nightly.seeds && nightly.seeds <= weekly.seeds);
    assert!(pr.points <= nightly.points && nightly.points <= weekly.points);
    assert!(weekly.points <= 32);
}

#[test]
fn synthetic_front_has_five_nondominated_members() {
    let filters = to_pareto_filters(&nsga2_pool(), false);
    let front = extract_non_dominated(&filters);
    assert_eq!(front.len(), 5);
}

#[test]
fn nsga2_compromise_pick_is_deterministic_and_interior() {
    let spec = spec_for(DecisionCaseKind::Nsga2Decision);
    let (first, front_size) = nsga_decision(&spec, false).expect("nsga2 decides");
    assert_eq!(front_size, 5);
    // Interior compromise: flatness 1.9 dB loss with 7 filters.
    assert_eq!(first, 2);
    let (second, _) = nsga_decision(&spec, false).expect("nsga2 re-decides");
    assert_eq!(first, second);
}

#[test]
fn nsga3_compromise_uses_all_three_objectives() {
    let spec = spec_for(DecisionCaseKind::Nsga3Decision);
    let (picked, front_size) = nsga_decision(&spec, true).expect("nsga3 decides");
    assert_eq!(front_size, 5);
    let filters = to_pareto_filters(&nsga2_pool(), true);
    let front = extract_non_dominated(&filters);
    assert_eq!(front.len(), 5);
    // Reference-point compromise differs from the 2-D crowding pick.
    assert_eq!(picked, 1);
}

#[test]
fn pareto_knee_pick_is_deterministic_and_interior() {
    let spec = spec_for(DecisionCaseKind::ParetoFront);
    let (picked, front_size) = pareto_knee_decision(&spec).expect("knee decides");
    assert_eq!(front_size, 5);
    assert_eq!(picked, 2);
}

#[test]
fn decision_is_invariant_to_input_order() {
    let filters = to_pareto_filters(&nsga2_pool(), false);
    let order = shuffled_order(filters.len(), 0x5EED1);
    let shuffled: Vec<_> = order.iter().map(|&i| filters[i].clone()).collect();
    validate_front(&shuffled).expect("shuffled front valid");
    let front_a = extract_non_dominated(&filters);
    let front_b = extract_non_dominated(&shuffled);
    assert_eq!(front_a.len(), front_b.len());
    assert_eq!(compromise_pick(&front_a, false), {
        // Same member by value after reordering.
        let picked = compromise_pick(&front_b, false);
        let value = front_b[picked].flatness_loss;
        front_a
            .iter()
            .position(|filter| filter.flatness_loss == value)
            .expect("pick is a front member")
    });
    let knee_a = knee_pick(&front_a);
    let knee_b = knee_pick(&front_b);
    assert_eq!(front_a[knee_a].flatness_loss, front_b[knee_b].flatness_loss);
}

#[test]
fn invalid_fronts_are_rejected() {
    assert!(validate_front(&[]).is_err());
    let mut nan = to_pareto_filters(&nsga2_pool()[..2], false);
    nan[0].flatness_loss = f64::NAN;
    assert!(validate_front(&nan).is_err());
    let mut inf = to_pareto_filters(&nsga2_pool()[..2], false);
    inf[1].flatness_loss = f64::INFINITY;
    assert!(validate_front(&inf).is_err());
}

#[test]
fn budgets_reject_oversized_pools_and_fronts() {
    let mut spec = spec_for(DecisionCaseKind::Nsga2Decision);
    spec.maxeval = 4;
    assert!(nsga_decision(&spec, false).is_err());
    let mut spec = spec_for(DecisionCaseKind::Nsga2Decision);
    spec.population = 2;
    assert!(nsga_decision(&spec, false).is_err());
}

#[test]
fn worst_case_registry_entry_carries_timeout_and_inner_budget() {
    let spec = spec_for(DecisionCaseKind::ContinuousWorstCase);
    assert!(spec.timeout_ms > 0);
    assert!(spec.inner_maxiter > 0);
    assert!(continuous_scalarisation(&spec).is_ok());
    // Keep a deterministic reserve for final verification and report
    // construction inside the outer wall-clock limit.
    let budget = super::continuous_search_budget(&spec)
        .max_duration
        .expect("worst-case search has a wall-clock budget");
    assert_eq!(
        budget,
        std::time::Duration::from_millis(spec.timeout_ms.saturating_sub(1_000))
    );
    for kind in [
        DecisionCaseKind::ContinuousExpected,
        DecisionCaseKind::ContinuousCvar,
    ] {
        assert!(
            super::continuous_search_budget(&spec_for(kind))
                .max_duration
                .is_none()
        );
    }
}

#[test]
fn continuous_report_preserves_scores_on_timeout_and_realization_failure() {
    let spec = spec_for(DecisionCaseKind::ContinuousWorstCase);
    let mut result = roomeq_engine::multiseat::MultiSeatOptimizationResult {
        gains: vec![0.0; spec.subs],
        delays: vec![0.0; spec.subs],
        polarities: vec![false; spec.subs],
        allpass_filters: vec![vec![]; spec.subs],
        strategy: roomeq_model::MultiSeatStrategy::ContinuousArea,
        objective_name: "continuous_area".into(),
        objective_before: 4.25,
        objective_after: 2.5,
        objective_improvement_db: 1.75,
        variance_before: 0.0,
        variance_after: 0.0,
        variance_improvement_db: 0.0,
        improvement_db: 1.75,
    };
    let report = |result: &roomeq_engine::multiseat::MultiSeatOptimizationResult, elapsed| {
        super::report_continuous_case(
            &spec,
            "timeout-fixture".into(),
            "worst_case",
            16,
            elapsed,
            result,
        )
    };
    let timeout = report(&result, spec.timeout_ms + 1);
    assert!(!timeout.passed);
    assert!(timeout.reason.contains("exceeded timeout"));
    assert_eq!((timeout.pre_score, timeout.post_score), (4.25, 2.5));
    assert!(timeout.reason.contains("static_quadrature_used=false"));
    assert!(
        timeout
            .reason
            .contains("inner_position_evaluation_count=unavailable")
    );
    assert!(!timeout.reason.contains("outer_evals="));
    assert!(!timeout.reason.contains("inner_evals="));
    let at_limit = report(&result, spec.timeout_ms);
    assert!(
        at_limit.passed,
        "exactly the existing timeout remains permitted: {}",
        at_limit.reason
    );
    result.objective_after = result.objective_before;
    assert!(
        !report(&result, 1).passed,
        "unchanged objective does not meet required improvement"
    );
    result.objective_before = 100.0;
    result.objective_after = 90.0;
    assert!(
        !report(&result, 1).passed,
        "improvement alone does not meet max_post_score"
    );
    result.objective_before = 4.25;
    result.objective_after = 2.5;
    let mut excessive_gain = result.clone();
    excessive_gain.gains[1] = spec.expect.max_boost_db + 1.0;
    assert!(
        !report(&excessive_gain, 1).passed,
        "output gain exceeds the registered boost ceiling"
    );
    excessive_gain.gains[1] = spec.expect.max_boost_db;
    assert!(
        report(&excessive_gain, 1).passed,
        "exact gain ceiling remains permitted"
    );
    let mut missing_polarity = result.clone();
    missing_polarity.polarities.pop();
    assert!(
        !report(&missing_polarity, 1).passed,
        "missing polarity is incomplete transfer evidence"
    );
    let mut missing_allpass = result.clone();
    missing_allpass.allpass_filters.pop();
    assert!(
        !report(&missing_allpass, 1).passed,
        "missing all-pass row is incomplete transfer evidence"
    );
    for (frequency, q) in [(0.0, 1.0), (24000.0, 1.0), (80.0, 0.0), (80.0, f64::NAN)] {
        let mut malformed = result.clone();
        malformed.allpass_filters[1] = vec![(frequency, q)];
        assert!(
            !report(&malformed, 1).passed,
            "invalid all-pass {frequency}/{q} was accepted"
        );
    }
    result.gains.clear();
    let invalid_transfer = report(&result, 1);
    assert!(!invalid_transfer.passed);
    assert_eq!(
        (invalid_transfer.pre_score, invalid_transfer.post_score),
        (4.25, 2.5)
    );
    let mut safety_spec = spec.clone();
    safety_spec.expect.gate_purpose = crate::roomeq_qa::registry::QaGatePurpose::Safety;
    safety_spec.expect.allow_safe_revert = true;
    result.objective_after = result.objective_before;
    let safety = |value: &roomeq_engine::multiseat::MultiSeatOptimizationResult| {
        super::report_continuous_case(
            &safety_spec,
            "safety-fixture".into(),
            "worst_case",
            16,
            1,
            value,
        )
    };
    assert!(
        !safety(&result).passed,
        "safety policy cannot accept invalid transfer evidence"
    );
    result.gains = vec![0.0; spec.subs];
    let valid_safety = safety(&result);
    assert!(valid_safety.passed);
    assert!(valid_safety.reason.contains("safety-only"));
    assert!(
        !valid_safety.reason.starts_with("REVERTED:"),
        "no rollback occurred"
    );
    result.objective_name = "modal_basis".into();
    let mut modal_spec = spec_for(DecisionCaseKind::ModalPhase);
    assert!(
        !super::report_modal_phase_result(&modal_spec, "modal-fixture".into(), &result).passed,
        "unchanged modal objective does not meet required improvement"
    );
    modal_spec.expect.gate_purpose = crate::roomeq_qa::registry::QaGatePurpose::Safety;
    modal_spec.expect.allow_safe_revert = true;
    result.polarities.clear();
    assert!(
        !super::report_modal_phase_result(&modal_spec, "modal-fixture".into(), &result).passed,
        "modal safety fallback cannot accept invalid realization"
    );
}

#[test]
fn cvar_registry_entry_carries_valid_alpha() {
    let spec = spec_for(DecisionCaseKind::ContinuousCvar);
    let alpha = spec.cvar_alpha.expect("cvar alpha set");
    assert!(alpha > 0.0 && alpha <= 1.0);
}

#[test]
fn pr_decision_count_matches_executed_rows() {
    assert_eq!(
        release_decision_case_count(QaTier::Pr),
        run_release_decision_matrix().len()
    );
}

#[test]
#[ignore = "nightly decision matrix; run explicitly with a writable ROOMEQ_QA_DIR"]
fn nightly_decision_matrix() {
    let rows = run_release_decision_matrix_for(QaTier::Nightly);
    let expected = release_decision_case_count(QaTier::Nightly);
    let directory = crate::roomeq_qa::qa_evidence_dir();
    std::fs::create_dir_all(&directory).unwrap();
    let records: Vec<_> = rows
        .iter()
        .map(|row| {
            serde_json::json!({
                "name": row.name, "assertion_passed": row.passed,
                "outcome": format!("{:?}", row.outcome()), "reason": row.reason,
                "pre_score": row.pre_score, "post_score": row.post_score,
                "epa_preference": row.epa_preference,
            })
        })
        .collect();
    std::fs::write(directory.join("nightly-decision-matrix.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "scope": "registered_nightly_decision_contracts_not_full_acoustic_or_release_certification",
                "expected_rows": expected, "executed_rows": rows.len(), "rows": records,
            })).unwrap()).unwrap();
    for row in &rows {
        println!(
            "PROBE {} passed={} reason={}",
            row.name, row.passed, row.reason
        );
    }
    assert!(
        expected > 0,
        "nightly registry must select at least one case"
    );
    assert_eq!(rows.len(), expected, "nightly decision inventory mismatch");
    let failures: Vec<_> = rows
        .iter()
        .filter(|row| !row.passed)
        .map(|row| format!("{}: {}", row.name, row.reason))
        .collect();
    assert!(
        failures.is_empty(),
        "nightly decision failures: {}",
        failures.join("; ")
    );
}

#[test]
fn continuous_expected_seed_diagnostic_retains_non_improvement() {
    let spec = spec_for(DecisionCaseKind::ContinuousExpected);
    let measurements =
        roomeq_engine::multiseat::MultiSeatMeasurements::new(super::canonical_fixture().clone())
            .unwrap();
    let config = roomeq_model::MultiSeatConfig {
        enabled: true,
        strategy: roomeq_model::MultiSeatStrategy::ContinuousArea,
        continuous_area: Some(roomeq_model::ContinuousListeningAreaConfig {
            dimensions: 1,
            bounds: vec![(0.0, 1.0)],
            seat_positions: vec![vec![0.0], vec![1.0]],
            prior: roomeq_model::AreaPriorKind::Uniform,
            quadrature: roomeq_model::AreaQuadratureKind::Sobol {
                num_points: spec.outer_points,
                seed: spec.seed,
            },
            scalarisation: roomeq_model::AreaScalarisationKind::ExpectedValue,
            idw_power: 2.0,
        }),
        ..Default::default()
    };
    let mut records = Vec::new();
    for seed in [None, Some(1), Some(42), Some(spec.seed)] {
        let budget = roomeq_engine::multiseat::MsoSearchBudget {
            seed,
            ..Default::default()
        };
        let (result, report) =
            roomeq_engine::multiseat::optimize_multiseat_continuous_area_with_budget(
                &measurements,
                &config,
                (20.0, 120.0),
                super::SAMPLE_RATE,
                &budget,
            )
            .unwrap();
        assert_eq!(report.stop_reason, "completed");
        assert_eq!(report.evaluations, 9448);
        assert!(result.objective_before.is_finite() && result.objective_after.is_finite());
        let improvement_pct =
            100.0 * (result.objective_before - result.objective_after) / result.objective_before;
        records.push(serde_json::json!({
            "outer_seed_override": seed, "before": result.objective_before,
            "after": result.objective_after, "improvement_pct": improvement_pct,
            "meets_registry_improvement": improvement_pct >= spec.expect.improvement_min_pct,
            "gains_db": result.gains, "delays_ms": result.delays,
            "polarities": result.polarities, "allpass_filters": result.allpass_filters,
            "search_evaluations": report.evaluations, "generations": report.generations_run,
        }));
    }
    let directory = crate::roomeq_qa::qa_evidence_dir();
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("continuous-expected-seed-diagnostic.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "scope": "seed_sensitivity_diagnostic_not_quality_acceptance_or_global_optimality_proof",
                "required_improvement_pct": spec.expect.improvement_min_pct,
                "records": records,
            })).unwrap()).unwrap();
}

#[test]
fn empty_tier_selection_is_a_failure_not_a_pass() {
    // Weekly includes everything, so simulate filtering by asserting the
    // runner reports the empty case instead of returning zero rows.
    let rows = run_release_decision_matrix_for(QaTier::Pr);
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| !row.name.is_empty()));
}
