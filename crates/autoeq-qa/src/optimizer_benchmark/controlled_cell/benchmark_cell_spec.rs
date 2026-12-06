
use super::super::benchmark_manifest::benchmark_manifest;
use super::super::load::load_case;
use super::super::measurement_objective::pair_metrics;
use super::super::measurement_objective::score_components;
use super::super::helpers::NORMALIZATION_REFERENCE_HZ;
use super::super::helpers::finite_option;
use super::super::helpers::repository_root;
use super::super::helpers::sha256_hex;
use super::super::types::FixtureDeclaration;
use super::super::types::LoadedCase;
use super::super::types::fixture_provenance;
use super::super::types::worst_metric;
use super::super::validate::validate_sample_rate_support;
use super::super::*;
use super::cell_purpose::CellPurpose;
use super::cell_purpose::authoritative_failure_outcome;
use super::cell_purpose::observer_outcome_matches_purpose;
use super::consts::CELL_RESULT_SCHEMA;
use super::consts::CELL_SPEC_SCHEMA;
use super::consts::COOPERATIVE_DEADLINE_MILLIS;
use super::consts::PROCESS_WATCHDOG_MILLIS;
use super::consts::RATE_CANARY_SPEC_SCHEMA;
use super::controlled_cell_outcome::build_invalid_candidate_result;
use super::controlled_cell_outcome::classify_failed_pipeline;
use super::helpers::executable_identity;
use super::types::CellSpecBuildContext;
use super::types::CellSpecFormat;
use super::types::CellSpecPlan;
use super::types::ControlledCellOutcome;
use super::types::ControlledCellResult;
use super::types::InvalidCandidateResultInput;
use super::types::RealizedCandidateRecord;
use super::types::convert_stages;
use autoeq_core::response::try_compute_peq_complex_response;
use autoeq_core::x2peq::peq2x;
use autoeq_optim::optim::{OptimizerDispatchOutcome, OptimizerTermination};
use roomeq_engine::eq::optimize_channel_eq_multi_controlled_detailed;
use roomeq_model::{MultiMeasurementConfig, MultiMeasurementStrategy, OptimizerConfig};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Exact input to the one-cell production controlled-pipeline runner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkCellSpec {
    pub schema: String,
    pub cell_id: String,
    pub manifest_sha256: String,
    pub fixture_sha256: String,
    pub optimizer_version: String,
    pub case_id: String,
    pub backend: String,
    pub seed: u64,
    pub purpose: CellPurpose,
    pub root_search_budget: usize,
    pub stage_search_budget: usize,
    pub cooperative_deadline_millis: u64,
    pub process_watchdog_millis: u64,
    pub filter_count: usize,
    pub population_size: usize,
    pub sample_rate_hz_bits: u64,
    pub frequency_min_hz_bits: u64,
    pub frequency_max_hz_bits: u64,
    pub min_q_bits: u64,
    pub max_q_bits: u64,
    pub min_gain_db_bits: u64,
    pub max_gain_db_bits: u64,
    pub multi_strategy: String,
    pub local_refiner: String,
    pub bo_ehvi: bool,
}

impl BenchmarkCellSpec {
    pub(super) fn new(
        declaration: &FixtureDeclaration,
        fixture_sha256: &str,
        context: &CellSpecBuildContext<'_>,
        backend: &str,
        seed: u64,
        root_search_budget: usize,
        purpose: CellPurpose,
    ) -> Result<Self, String> {
        Self::new_with_format(
            declaration,
            fixture_sha256,
            context,
            backend,
            CellSpecPlan {
                seed,
                root_search_budget,
                purpose,
            },
            CellSpecFormat {
                sample_rate_hz: context.manifest.sample_rate_hz,
                schema: CELL_SPEC_SCHEMA,
                rate_tag_hz: None,
            },
        )
    }

    pub(super) fn new_for_rate_canary(
        declaration: &FixtureDeclaration,
        fixture_sha256: &str,
        context: &CellSpecBuildContext<'_>,
        backend: &str,
        plan: CellSpecPlan,
        sample_rate_hz: u32,
    ) -> Result<Self, String> {
        Self::new_with_format(
            declaration,
            fixture_sha256,
            context,
            backend,
            plan,
            CellSpecFormat {
                sample_rate_hz: f64::from(sample_rate_hz),
                schema: RATE_CANARY_SPEC_SCHEMA,
                rate_tag_hz: Some(sample_rate_hz),
            },
        )
    }

    pub(super) fn new_with_format(
        declaration: &FixtureDeclaration,
        fixture_sha256: &str,
        context: &CellSpecBuildContext<'_>,
        backend: &str,
        plan: CellSpecPlan,
        format: CellSpecFormat,
    ) -> Result<Self, String> {
        let CellSpecPlan {
            seed,
            root_search_budget,
            purpose,
        } = plan;
        let CellSpecFormat {
            sample_rate_hz,
            schema,
            rate_tag_hz,
        } = format;
        validate_sample_rate_support(declaration, sample_rate_hz)?;
        let divisor = match purpose {
            CellPurpose::Adaptive => 4,
            CellPurpose::Refinement => 2,
            _ => 1,
        };
        if !root_search_budget.is_multiple_of(divisor) {
            return Err(format!(
                "root cap {root_search_budget} cannot be divided into {divisor} equal stages"
            ));
        }
        let stage_search_budget = root_search_budget / divisor;
        let cell_id = match rate_tag_hz {
            Some(rate_hz) => format!(
                "rate{rate_hz}hz:{}:{}:{}:seed{}:cap{}",
                purpose.as_str(),
                declaration.id,
                backend,
                seed,
                root_search_budget
            ),
            None => format!(
                "{}:{}:{}:seed{}:cap{}",
                purpose.as_str(),
                declaration.id,
                backend,
                seed,
                root_search_budget
            ),
        };
        Ok(Self {
            schema: schema.to_string(),
            cell_id,
            manifest_sha256: context.manifest_sha256.to_string(),
            fixture_sha256: fixture_sha256.to_string(),
            optimizer_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION.to_string(),
            case_id: declaration.id.clone(),
            backend: backend.to_string(),
            seed,
            purpose,
            root_search_budget,
            stage_search_budget,
            cooperative_deadline_millis: COOPERATIVE_DEADLINE_MILLIS,
            process_watchdog_millis: PROCESS_WATCHDOG_MILLIS,
            filter_count: context.manifest.filter_count,
            population_size: context.manifest.population_size,
            sample_rate_hz_bits: sample_rate_hz.to_bits(),
            frequency_min_hz_bits: declaration.frequency_min_hz.to_bits(),
            frequency_max_hz_bits: declaration.frequency_max_hz.to_bits(),
            min_q_bits: context.manifest.filter_limits.min_q.to_bits(),
            max_q_bits: context.manifest.filter_limits.max_q.to_bits(),
            min_gain_db_bits: context.manifest.filter_limits.min_gain_db.to_bits(),
            max_gain_db_bits: context.manifest.filter_limits.max_gain_db.to_bits(),
            multi_strategy: "weighted_sum_equal_weights".to_string(),
            local_refiner: "autoeq:cobyla".to_string(),
            bo_ehvi: purpose == CellPurpose::ParetoFront && backend == "autoeq:bo",
        })
    }

    pub(super) fn hash(&self) -> Result<String, String> {
        let bytes = serde_json::to_vec(self).map_err(|error| error.to_string())?;
        Ok(sha256_hex(&bytes))
    }

    pub(super) fn sample_rate_hz(&self) -> f64 {
        f64::from_bits(self.sample_rate_hz_bits)
    }

    pub(super) fn frequency_bounds_hz(&self) -> [f64; 2] {
        [
            f64::from_bits(self.frequency_min_hz_bits),
            f64::from_bits(self.frequency_max_hz_bits),
        ]
    }

    pub(super) fn q_bounds(&self) -> [f64; 2] {
        [
            f64::from_bits(self.min_q_bits),
            f64::from_bits(self.max_q_bits),
        ]
    }

    pub(super) fn gain_bounds_db(&self) -> [f64; 2] {
        [
            f64::from_bits(self.min_gain_db_bits),
            f64::from_bits(self.max_gain_db_bits),
        ]
    }
}

pub(super) fn ensure_unique_spec_ids(specs: &[BenchmarkCellSpec]) -> Result<(), String> {
    let ids = specs
        .iter()
        .map(|spec| spec.cell_id.as_str())
        .collect::<BTreeSet<_>>();
    if ids.len() != specs.len() {
        return Err("controlled matrix contains duplicate cell spec IDs".into());
    }
    Ok(())
}

pub(super) fn execute_cell(
    spec: BenchmarkCellSpec,
    spec_inventory_sha256: String,
    expected_cell_count: usize,
) -> Result<ControlledCellResult, String> {
    let started = Instant::now();
    let manifest = benchmark_manifest()?;
    let declaration = manifest
        .cases
        .iter()
        .find(|case| case.id == spec.case_id)
        .ok_or_else(|| format!("unknown case in validated cell spec {}", spec.cell_id))?;
    validate_sample_rate_support(declaration, spec.sample_rate_hz())?;
    let root = repository_root();
    let source_snapshot = snapshot_declared_sources(&root, &declaration.source_paths)?;
    let provenance = fixture_provenance(declaration, &source_snapshot)?;
    let provenance_bytes = serde_json::to_vec(&provenance).map_err(|error| error.to_string())?;
    if sha256_hex(&provenance_bytes) != spec.fixture_sha256 {
        return Err(format!(
            "source inputs changed after spec generation for {}",
            spec.case_id
        ));
    }
    let (executable_path, executable_sha256) = executable_identity()?;
    let sample_rate_hz = spec.sample_rate_hz();
    let case = load_case(declaration, &manifest, &source_snapshot, sample_rate_hz)?;
    let frequency_bounds_hz = spec.frequency_bounds_hz();
    let q_bounds = spec.q_bounds();
    let gain_bounds_db = spec.gain_bounds_db();
    let mut config = OptimizerConfig::default();
    config.algorithm.clone_from(&spec.backend);
    config.seed = Some(spec.seed);
    config.num_filters = spec.filter_count;
    config.population = spec.population_size;
    config.max_iter = spec.root_search_budget;
    config.min_freq = frequency_bounds_hz[0];
    config.max_freq = frequency_bounds_hz[1];
    config.min_q = q_bounds[0];
    config.max_q = q_bounds[1];
    config.min_db = gain_bounds_db[0];
    config.max_db = gain_bounds_db[1];
    config.peq_model = "pk".to_string();
    config.parallel_threads = Some(1);
    config.local_algo.clone_from(&spec.local_refiner);
    config.refine = spec.purpose == CellPurpose::Refinement;
    config.loss_type = if declaration.domain == "headphone" {
        "headphone_flat".to_string()
    } else {
        "flat".to_string()
    };
    if matches!(
        spec.purpose,
        CellPurpose::Ordinary | CellPurpose::Refinement
    ) {
        config.min_filter_improvement = 0.0;
    }
    if spec.purpose == CellPurpose::ParetoFront && spec.backend == "autoeq:bo" {
        config.bo_ehvi = Some(true);
    }
    let multi_config = MultiMeasurementConfig {
        strategy: MultiMeasurementStrategy::WeightedSum,
        weights: Some(vec![1.0 / case.training.len() as f64; case.training.len()]),
        variance_lambda: 0.0,
        ..MultiMeasurementConfig::default()
    };
    let curves = case
        .training
        .iter()
        .map(|measurement| measurement.source_curve.clone())
        .collect::<Vec<_>>();
    let control = OptimizerRunControl::new(
        NonZeroUsize::new(spec.root_search_budget).expect("validated positive fixed budget"),
    );
    let callback_invocations = Arc::new(AtomicUsize::new(0));
    let callback = if matches!(
        spec.purpose,
        CellPurpose::ObserverStop | CellPurpose::ObserverUnsupported
    ) {
        let calls = Arc::clone(&callback_invocations);
        Some(Box::new(move |_, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            autoeq_optim::de::CallbackAction::Stop
        }) as autoeq_optim::optim::OptimProgressCallback)
    } else {
        None
    };
    let (finished_sender, finished_receiver) = mpsc::sync_channel(0);
    let timer_control = control.clone();
    let timer = thread::spawn(move || {
        if matches!(
            finished_receiver.recv_timeout(Duration::from_millis(spec.cooperative_deadline_millis)),
            Err(RecvTimeoutError::Timeout)
        ) {
            timer_control.request_deadline();
        }
    });
    let engine_started = Instant::now();
    let engine_result = optimize_channel_eq_multi_controlled_detailed(
        &curves,
        &config,
        &multi_config,
        None,
        sample_rate_hz,
        callback,
        &control,
        NonZeroUsize::new(spec.stage_search_budget).expect("validated positive stage quota"),
    );
    let engine_elapsed_millis = engine_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    let _ = finished_sender.send(());
    timer
        .join()
        .map_err(|_| "cooperative deadline thread panicked".to_string())?;
    let snapshot = control.snapshot();
    let callback_invocations = callback_invocations.load(Ordering::Relaxed);
    let (outcome, status, refusal, stage_records, candidate) = match engine_result {
        Ok(output) => {
            let stage_records = convert_stages(&output.stages);
            if snapshot.deadline_reached
                || stage_records
                    .iter()
                    .any(|stage| stage.evidence.termination == OptimizerTermination::TimedOut)
            {
                (
                    ControlledCellOutcome::TimedOut,
                    "cooperative deadline reached".to_string(),
                    Some("the shared root search deadline closed scoring".to_string()),
                    stage_records,
                    None,
                )
            } else if spec.purpose == CellPurpose::ParetoFront
                && !stage_records
                    .iter()
                    .any(|stage| stage.evidence.pareto_report.is_some())
            {
                return Err(format!(
                    "Pareto-front cell {} completed without a dispatch-scoped front report",
                    spec.cell_id
                ));
            } else if spec.purpose == CellPurpose::ObserverStop {
                return Err(format!(
                    "observer-stop cell {} completed without a callback stop",
                    spec.cell_id
                ));
            } else {
                (
                    ControlledCellOutcome::Completed,
                    "controlled multi-measurement pipeline completed".to_string(),
                    None,
                    stage_records,
                    Some((output.result.filters, output.result.loss)),
                )
            }
        }
        Err(error) => {
            let stage_records = convert_stages(error.stages());
            let stage_outcomes = stage_records
                .iter()
                .map(|stage| (stage.dispatch, stage.evidence.termination))
                .collect::<Vec<_>>();
            let has_callback_refusal = error.stages().iter().any(|stage| {
                stage.dispatch == OptimizerDispatchOutcome::NotStartedCallbackUnsupported
            });
            let has_budget_refusal = error.stages().iter().any(|stage| {
                matches!(
                    stage.dispatch,
                    OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
                )
            });
            if let Some(outcome) =
                authoritative_failure_outcome(stage_outcomes.iter().copied(), spec.purpose)
            {
                (
                    outcome,
                    error.reason.clone(),
                    Some(error.reason.clone()),
                    stage_records,
                    None,
                )
            } else if spec.purpose == CellPurpose::ObserverUnsupported {
                if !has_callback_refusal
                    || snapshot.evaluations_started != 0
                    || snapshot.validation_evaluations_started != 0
                {
                    return Err(format!(
                        "callback-unsupported cell {} did not refuse before scoring: {}",
                        spec.cell_id, error.reason
                    ));
                }
                (
                    ControlledCellOutcome::CallbackUnsupported,
                    error.reason.clone(),
                    Some(error.reason),
                    stage_records,
                    None,
                )
            } else if spec.purpose == CellPurpose::ObserverStop {
                if callback_invocations == 0 || !snapshot.cancellation_requested {
                    return Err(format!(
                        "observer-stop cell {} returned without an observed callback cancellation: {}",
                        spec.cell_id, error.reason
                    ));
                }
                (
                    ControlledCellOutcome::ObserverStopped,
                    error.reason.clone(),
                    Some("progress observer stopped after its first callback".to_string()),
                    stage_records,
                    None,
                )
            } else {
                let outcome = classify_failed_pipeline(
                    stage_outcomes.iter().map(|(_, termination)| *termination),
                    snapshot.deadline_reached,
                    has_budget_refusal,
                );
                let refusal = if outcome == ControlledCellOutcome::TimedOut {
                    Some("the shared root search deadline closed scoring".to_string())
                } else {
                    Some(error.reason.clone())
                };
                (outcome, error.reason.clone(), refusal, stage_records, None)
            }
        }
    };
    if spec.purpose == CellPurpose::ObserverStop
        && !observer_outcome_matches_purpose(spec.purpose, outcome)
    {
        return Err(format!(
            "observer cell {} did not stop at the first progress callback",
            spec.cell_id
        ));
    }
    if spec.purpose == CellPurpose::ObserverUnsupported
        && !observer_outcome_matches_purpose(spec.purpose, outcome)
    {
        return Err(format!(
            "callback-unsupported cell {} did not produce its required refusal",
            spec.cell_id
        ));
    }
    let report_source_metrics = !matches!(
        spec.purpose,
        CellPurpose::ObserverStop | CellPurpose::ObserverUnsupported
    );
    let (training_baseline, held_out_baseline) = if report_source_metrics {
        let initial_parameters = initial_parameters(&spec)?;
        (
            score_components(&case.training, &initial_parameters),
            score_components(&case.held_out, &initial_parameters),
        )
    } else {
        (
            vec![None; case.training.len()],
            vec![None; case.held_out.len()],
        )
    };
    let baseline_score_calls = if report_source_metrics {
        case.training.len() + case.held_out.len()
    } else {
        0
    };
    let (parameters, realized, training_source_metrics, held_out_source_metrics, optimizer_loss) =
        if let Some((filters, loss)) = candidate {
            match realize_candidate(&case, &spec, &filters) {
                Ok((parameters, realized)) => {
                    let training_final = score_components(&case.training, &parameters);
                    let held_out_final = score_components(&case.held_out, &parameters);
                    (
                        Some(parameters),
                        Some(realized),
                        pair_metrics(&case.training, training_baseline, training_final),
                        pair_metrics(&case.held_out, held_out_baseline, held_out_final),
                        finite_option(loss),
                    )
                }
                Err(reason) => {
                    return build_invalid_candidate_result(InvalidCandidateResultInput {
                        spec,
                        expected_cell_count,
                        spec_inventory_sha256,
                        executable_path,
                        executable_sha256,
                        reason,
                        training: pair_metrics(
                            &case.training,
                            training_baseline,
                            vec![None; case.training.len()],
                        ),
                        held_out: pair_metrics(
                            &case.held_out,
                            held_out_baseline,
                            vec![None; case.held_out.len()],
                        ),
                        stages: stage_records,
                        snapshot,
                        provenance,
                        callback_invocations,
                        started,
                        score_calls: baseline_score_calls,
                        engine_elapsed_millis,
                    });
                }
            }
        } else {
            (
                None,
                None,
                pair_metrics(
                    &case.training,
                    training_baseline,
                    vec![None; case.training.len()],
                ),
                pair_metrics(
                    &case.held_out,
                    held_out_baseline,
                    vec![None; case.held_out.len()],
                ),
                None,
            )
        };
    let metrics_for_comparison = if !held_out_source_metrics.is_empty() {
        &held_out_source_metrics
    } else {
        &training_source_metrics
    };
    let comparison_measurements_expected = metrics_for_comparison.len();
    let comparison_measurements_available = metrics_for_comparison
        .iter()
        .filter(|metric| metric.final_loss.is_some_and(f64::is_finite))
        .count();
    let comparison_loss = (comparison_measurements_expected > 0
        && comparison_measurements_available == comparison_measurements_expected)
        .then(|| worst_metric(metrics_for_comparison, |metric| metric.final_loss))
        .flatten();
    let final_outcome = if realized.is_none() && outcome == ControlledCellOutcome::Completed {
        ControlledCellOutcome::InvalidCandidate
    } else {
        outcome
    };
    let final_status = if final_outcome == ControlledCellOutcome::InvalidCandidate {
        "candidate was not feasible under independent emitted-filter checks".to_string()
    } else {
        status
    };
    let final_refusal = if final_outcome == ControlledCellOutcome::InvalidCandidate {
        Some("emitted PEQ or in-band complex transfer failed finite/bounds validation".to_string())
    } else {
        refusal
    };
    let delivered = super::super::delivered_decision(
        realized.is_some() && final_outcome == ControlledCellOutcome::Completed,
        final_outcome == ControlledCellOutcome::TimedOut || snapshot.deadline_reached,
        final_outcome == ControlledCellOutcome::ObserverStopped,
        final_refusal.is_some(),
        comparison_measurements_expected > 0
            && comparison_measurements_available == comparison_measurements_expected,
        super::super::worst_metric(metrics_for_comparison, |metric| metric.baseline_loss),
        comparison_loss,
    );
    let score_calls = if parameters.is_some() {
        baseline_score_calls.saturating_add(case.training.len() + case.held_out.len())
    } else {
        baseline_score_calls
    };
    Ok(ControlledCellResult {
        schema: CELL_RESULT_SCHEMA,
        matrix_expected_cell_count: expected_cell_count,
        matrix_spec_inventory_sha256: spec_inventory_sha256,
        cell_id: spec.cell_id.clone(),
        spec_sha256: spec.hash()?,
        spec,
        executable_path,
        executable_sha256,
        runtime_os: std::env::consts::OS,
        runtime_arch: std::env::consts::ARCH,
        outcome: final_outcome,
        delivered_decision: delivered,
        status: final_status,
        refusal: final_refusal,
        optimizer_loss_after_engine_normalization: optimizer_loss,
        parameters_log10_hz_q_gain_db: parameters.clone(),
        active_filter_count: realized.as_ref().map(|summary| summary.active_filter_count),
        training_source_metrics,
        held_out_source_metrics,
        comparison_loss,
        comparison_measurements_expected,
        comparison_measurements_available,
        realized,
        stage_evidence: stage_records,
        root_counters: snapshot.into(),
        input_source_hashes: provenance.source_sha256,
        source_normalization_reference_hz: NORMALIZATION_REFERENCE_HZ,
        source_metric_score_calls: score_calls,
        callback_invocations,
        engine_elapsed_millis,
        elapsed_millis: started.elapsed().as_millis().min(u64::MAX as u128) as u64,
    })
}

pub(super) fn initial_parameters(spec: &BenchmarkCellSpec) -> Result<Vec<f64>, String> {
    let mut args = autoeq_optim::OptimizationConfig {
        num_filters: spec.filter_count,
        sample_rate: spec.sample_rate_hz(),
        ..autoeq_optim::OptimizationConfig::default()
    };
    let [min_frequency, max_frequency] = spec.frequency_bounds_hz();
    let [min_q, max_q] = spec.q_bounds();
    let [min_gain, max_gain] = spec.gain_bounds_db();
    args.min_freq = min_frequency;
    args.max_freq = max_frequency;
    args.min_q = min_q;
    args.max_q = max_q;
    args.min_db = min_gain;
    args.max_db = max_gain;
    args.population = spec.population_size;
    args.maxeval = spec.root_search_budget;
    args.seed = Some(spec.seed);
    let params = OptimParams::from(&args);
    let (lower, upper) = setup_bounds(&params);
    Ok(initial_guess(&params, &lower, &upper))
}

pub(super) fn realize_candidate(
    case: &LoadedCase,
    spec: &BenchmarkCellSpec,
    filters: &[autoeq_core::iir::Biquad],
) -> Result<(Vec<f64>, RealizedCandidateRecord), String> {
    if filters.len() > spec.filter_count {
        return Err(format!(
            "emitted {} filters, above configured maximum {}",
            filters.len(),
            spec.filter_count
        ));
    }
    let [min_frequency, max_frequency] = spec.frequency_bounds_hz();
    let [min_q, max_q] = spec.q_bounds();
    let [min_gain, max_gain] = spec.gain_bounds_db();
    let mut maximum_bound_violation: f64 = 0.0;
    let mut filter_rows = Vec::with_capacity(filters.len());
    for filter in filters {
        if !filter.freq.is_finite() || !filter.q.is_finite() || !filter.db_gain.is_finite() {
            return Err("an emitted filter has non-finite parameters".to_string());
        }
        maximum_bound_violation = maximum_bound_violation
            .max((min_frequency - filter.freq).max(0.0))
            .max((filter.freq - max_frequency).max(0.0))
            .max((min_q - filter.q).max(0.0))
            .max((filter.q - max_q).max(0.0))
            .max((min_gain - filter.db_gain).max(0.0))
            .max((filter.db_gain - max_gain).max(0.0));
        filter_rows.push([filter.freq, filter.q, filter.db_gain]);
    }
    if maximum_bound_violation > 1e-9 {
        return Err(format!(
            "emitted filter bounds are violated by {maximum_bound_violation}"
        ));
    }
    let peq = filters
        .iter()
        .cloned()
        .map(|filter| (1.0, filter))
        .collect::<Vec<_>>();
    let parameters = peq2x(&peq, PeqModel::Pk);
    if parameters.len() != filters.len().saturating_mul(3)
        || parameters.iter().any(|value| !value.is_finite())
    {
        return Err("emitted filter parameter vector is invalid".to_string());
    }
    let response = try_compute_peq_complex_response(filters, &case.freqs, spec.sample_rate_hz())
        .map_err(|error| format!("cannot evaluate emitted PEQ transfer: {error}"))?;
    let mut transfer_db = Vec::with_capacity(response.len());
    for value in response {
        let magnitude = value.norm();
        if !value.re.is_finite()
            || !value.im.is_finite()
            || !magnitude.is_finite()
            || magnitude <= 0.0
        {
            return Err("emitted PEQ transfer contains invalid complex response".to_string());
        }
        let decibels = 20.0 * magnitude.log10();
        if !decibels.is_finite() {
            return Err("emitted PEQ transfer contains non-finite dB values".to_string());
        }
        transfer_db.push(decibels);
    }
    let transfer_db_min = transfer_db.iter().copied().fold(f64::INFINITY, f64::min);
    let transfer_db_max = transfer_db
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let transfer_db_rms = (transfer_db.iter().map(|value| value * value).sum::<f64>()
        / transfer_db.len() as f64)
        .sqrt();
    let max_abs_gain_db = filters
        .iter()
        .map(|filter| filter.db_gain.abs())
        .fold(0.0, f64::max);
    let max_q = filters.iter().map(|filter| filter.q).fold(0.0, f64::max);
    Ok((
        parameters,
        RealizedCandidateRecord {
            active_filter_count: filters.len(),
            filter_parameters_hz_q_gain_db: filter_rows,
            max_abs_gain_db,
            max_q,
            transfer_db_min,
            transfer_db_max,
            transfer_db_rms,
            maximum_bound_violation,
        },
    ))
}
