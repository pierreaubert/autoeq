
use super::super::build;
use super::super::consts;
use super::super::consts::ALL_DIFFICULTIES;
use super::super::consts::ALL_LAYOUTS;
use super::super::consts::ALL_MS_DIFFICULTIES;
use super::super::consts::ALL_SUB_TOPOS;
use super::super::consts::KAUTZ_REFERENCE_MODES;
use super::super::consts::MS_OPTIONS;
use super::super::consts::MS_TOPOLOGIES;
use super::super::consts::OPTIONS;
use super::super::consts::SAMPLE_RATE;
use super::super::consts::SEED;
use super::super::consts::sub_topos_for_layout;
use super::super::generate::generate_ms_option_combos;
use super::super::generate::generate_option_combos;
use super::super::helpers::fmt_epa;
use super::super::misc_mod::create_parameter_matrix_bundle;
use super::super::misc_mod::flag_group_output;
use super::super::misc_mod::multichannel_mode_supported;
use super::super::misc_mod::record_result;
use super::super::misc_mod::structural_refusal_requirements;
use super::super::misc_mod::write_parameter_matrix_artifact;
use super::super::parameter::parameter_crossover_execution;
use super::super::parameter::parameter_matrix_request;
use super::super::parameter::parameter_row_failed;
use super::super::qa_run_outcome::QaRunOutcome;
use super::super::qa_run_outcome::finish_parameter_matrix;
use super::super::run::multiseat_api_guard_test_count;
use super::super::run::report_multiseat_api_guard_tests;
use super::super::run::run_multichannel_test;
use super::super::run::run_multiseat_api_guard_tests;
use super::super::run::run_multisub_test;
use super::super::run::run_single_test;
use super::super::types::DifficultyLevel;
use super::super::types::MultiSubDifficulty;
use super::super::types::QaOutcome;
use super::super::types::TestResult;
use super::super::types_mod::MultiSubGroupWork;
use super::super::types_mod::MultichannelWork;
use super::super::types_mod::ParameterRowOutcome;
use super::super::types_mod::SingleGroupWork;
use crate::roomeq_qa::parameter_matrix::generate_pr_matrix;
use crate::roomeq_qa::quality::helpers::default_parallel_jobs;
use anyhow::Result;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use roomeq_model::{Curve, ProcessingMode};
use roomeq_model::synthetic::{
    generate_flat_curve, generate_harman_tilt_curve, generate_multisub_scenario, generate_scenario,
    generate_speaker_rolloff_curve,
};
use std::fmt::Write as _;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc::channel,
};
use std::thread;
use std::time::Instant;

/// Exercise the Stage 3 acceptance policies on synthetic fixtures.
///
/// Not listening evidence: a deterministic plumbing demo showing the four
/// policy modules (inversion support, band splits, chain constraints,
/// final validation) accept/reject the expected synthetic cases.
/// Returns `true` when every demo expectation holds.
pub fn run_stage3_policies() -> Result<QaRunOutcome> {
    use roomeq_model::quality::{
        AggregationOrder, BandSplitPolicy, BassPolicy, BoundedInversionPolicy, ChainConstraints,
        ChainEvidence, FinalReferences, InversionEvidence, InversionVerdict, NullClassification,
        PercentileDomain, SeatMetricDefinition, SubMainSumEvidence, TemporalGate,
        TemporalGateBasis, WindowDiagnostics, assess_inversion, evaluate_chain_constraints,
        evaluate_final_validation,
    };
    let mut checks = 0usize;
    let mut passed = 0usize;
    let mut expect = |label: &str, holds: bool| {
        checks += 1;
        if holds {
            passed += 1;
        } else {
            println!("stage3 demo FAIL: {label}");
        }
    };

    // 1. Inversion support: ideal null boosts, cancellation never does.
    let policy = BoundedInversionPolicy {
        max_boost_db: 9.0,
        min_confidence: 0.8,
        min_depth_scale: 0.5,
        min_support_bins: 8,
        min_seat_agreement: 2,
    };
    let ideal = InversionEvidence {
        null_depth_db: 12.0,
        classification: NullClassification::MinimumPhase,
        classification_confidence: 0.95,
        measurement_depth_scale: 1.0,
        supporting_seats: 4,
        supporting_bins: 24,
        requested_boost_db: 6.0,
    };
    let decision = assess_inversion(&ideal, &policy)
        .map_err(|error| anyhow::anyhow!("inversion demo: {error}"))?;
    expect(
        "ideal null allowed",
        decision.verdict == InversionVerdict::Allowed,
    );
    let cancellation = InversionEvidence {
        classification: NullClassification::NonMinimumPhase,
        ..ideal
    };
    let decision = assess_inversion(&cancellation, &policy)
        .map_err(|error| anyhow::anyhow!("inversion demo: {error}"))?;
    expect(
        "cancellation cuts-only",
        decision.verdict == InversionVerdict::CutsOnly,
    );
    let absent = InversionEvidence {
        supporting_bins: 0,
        ..ideal
    };
    let decision = assess_inversion(&absent, &policy)
        .map_err(|error| anyhow::anyhow!("inversion demo: {error}"))?;
    expect(
        "absent evidence refused",
        decision.verdict == InversionVerdict::Refuse,
    );

    // 2. Band split: opt-in, smooth, cuts-only bass; diagnostics advisory.
    let split = BandSplitPolicy::disabled();
    expect("disabled split validates", split.validate().is_ok());
    let mut cuts_only = BandSplitPolicy {
        enabled: true,
        bass: BassPolicy::CutsOnly,
        ..BandSplitPolicy::disabled()
    };
    expect(
        "cuts-only denies boost",
        cuts_only.authorize_bass_correction(6.0).is_err(),
    );
    expect(
        "cuts-only keeps cuts",
        cuts_only.authorize_bass_correction(-4.0).is_ok(),
    );
    cuts_only.width_octaves = 0.0;
    expect("hard boundary refused", cuts_only.validate().is_err());
    let diagnostics = WindowDiagnostics {
        early_direct_delta_db: Some(18.0),
        late_delta_db: None,
        induced_group_delay_rms_ms: Some(40.0),
        timing_trusted: false,
    };
    expect(
        "diagnostics advisory only",
        diagnostics
            .advisory_notes()
            .iter()
            .all(|note| note.starts_with("advisory:")),
    );

    // 3. Chain constraints + temporal gate with stated basis.
    let constraints = ChainConstraints {
        max_peak_gain_db: 12.0,
        min_headroom_db: -12.0,
        max_latency_ms: 100.0,
        export_sample_rates_hz: vec![44_100, 48_000],
    };
    let evidence = ChainEvidence {
        peak_gain_db: Some(6.0),
        headroom_db: Some(-3.0),
        latency_ms: Some(20.0),
        export_sample_rate_hz: Some(48_000),
    };
    let violations = evaluate_chain_constraints(&evidence, &constraints)
        .map_err(|error| anyhow::anyhow!("chain demo: {error}"))?;
    expect("clean chain passes", violations.is_empty());
    let gate = TemporalGate {
        name: String::from("induced-group-delay-rms"),
        limit: 10.0,
        basis: TemporalGateBasis::EngineeringLimit {
            rationale: String::from("hybrid output-class latency budget"),
        },
        timing_trusted: true,
    };
    expect(
        "trusted excess fails enforced",
        matches!(
            gate.apply(Some(12.0), "ms")
                .map_err(|error| anyhow::anyhow!("gate demo: {error}"))?,
            roomeq_model::quality::GateOutcome::Fail { .. }
        ),
    );
    let untrusted = TemporalGate {
        timing_trusted: false,
        ..gate
    };
    expect(
        "untrusted excess advisory",
        matches!(
            untrusted
                .apply(Some(12.0), "ms")
                .map_err(|error| anyhow::anyhow!("gate demo: {error}"))?,
            roomeq_model::quality::GateOutcome::Advisory { .. }
        ),
    );

    // 4. Final validation: candidate beats the identity baseline.
    let grid: ndarray::Array1<f64> = (0..64)
        .map(|index| 20.0 * (1000.0_f64).powf(index as f64 / 63.0))
        .collect();
    let flat = |offset_db: f64| Curve {
        freq: grid.clone(),
        spl: ndarray::Array1::from_elem(64, offset_db),
        ..Default::default()
    };
    let target = flat(80.0);
    let pre = vec![flat(84.0), flat(84.0)];
    let candidate = vec![flat(82.0), flat(83.0)];
    let definition = SeatMetricDefinition {
        support_band_hz: [50.0, 16_000.0],
        weighting: String::from("erb-rate"),
        measure_version: String::from("auditory-frequency-measure-v1"),
        percentile: 0.95,
        percentile_domain: PercentileDomain::Bins,
        aggregation_order: AggregationOrder::BinsThenSeats,
        uncertainty: String::from("seeded-bootstrap-ci95"),
        uncertainty_resamples: 200,
        uncertainty_seed: 7,
        max_residual_percentile_db: 6.0,
        permitted_degradation_db: 0.5,
        min_aggregate_gain_db: 1.0,
        max_pruning_loss_db: 0.5,
        min_support_bins: 8,
    };
    let references = FinalReferences {
        baseline_post: pre.clone(),
        full_chain_post: None,
    };
    let sub_main = SubMainSumEvidence {
        sub: flat(80.0),
        main: flat(80.0),
        summed: flat(86.0),
        crossover_band_hz: [60.0, 120.0],
        max_cancellation_db: 3.0,
    };
    let report = evaluate_final_validation(
        &definition,
        &pre,
        &candidate,
        &target,
        &references,
        &sub_main,
    )
    .map_err(|error| anyhow::anyhow!("final demo: {error}"))?;
    expect("better candidate accepted", report.accepted());
    expect("worst seat is seat-1", report.worst_seat.seat == "seat-1");
    println!(
        "stage3 policies: {passed}/{checks} demo expectations hold (aggregate gain {:.2} dB, worst {})",
        report.aggregate_gain_db, report.worst_seat.seat
    );
    Ok(QaRunOutcome::from_counts(passed, checks))
}

/// Exercise the Stage 4 rerank pipeline on synthetic fixtures.
///
/// Plumbing demo, not proof of improvement: builds a bounded shortlist
/// (optimizer, Pareto, identity), reranks it with a staged-metric
/// evaluator under budgets and a transform cache, refines the winner
/// without switching losses, and compares against EPA/flat baselines on
/// held-out data. Returns `true` when every demo expectation holds.
pub fn run_stage4_rerank() -> Result<QaRunOutcome> {
    use autoeq_optim::rerank::{
        AuditoryEvaluator, BaselineEntry, BudgetLedger, EvaluatorBasis, GridResolution, LossPin,
        NominationSource, RerankCache, ShortlistCandidate, StageBudgets, build_shortlist,
        check_final_resolution, compare_to_baselines, record_refinement, rerank,
    };
    let mut checks = 0usize;
    let mut passed = 0usize;
    let mut expect = |label: &str, holds: bool| {
        checks += 1;
        if holds {
            passed += 1;
        } else {
            println!("stage4 demo FAIL: {label}");
        }
    };

    let pin = LossPin {
        loss: String::from("speaker-flat"),
        version: String::from("v3"),
    };
    let nominate = |id: &str, value: f64, source: NominationSource| ShortlistCandidate {
        id: String::from(id),
        params: vec![value],
        fast_value: value,
        source,
        loss_pin: pin.clone(),
        seed: Some(11),
        evaluation: None,
    };
    let shortlist = build_shortlist(
        vec![
            nominate("opt-a", 2.0, NominationSource::OptimizerRun),
            nominate("pareto-b", 3.0, NominationSource::ParetoFront),
            nominate("identity", 9.0, NominationSource::Identity),
        ],
        8,
        true,
    )
    .map_err(|error| anyhow::anyhow!("shortlist demo: {error}"))?;
    expect("shortlist holds three", shortlist.candidates.len() == 3);

    let evaluator = AuditoryEvaluator {
        name: String::from("final-validation-metric"),
        model_version: String::from("roomeq-quality-final-v1"),
        basis: EvaluatorBasis::StagedMetric {
            metric: String::from("seat-aggregate-gain"),
        },
    };
    let transform = RerankCache::hash_transforms(b"measurement-v1");
    let mut cache = RerankCache::default();
    let mut ledger = BudgetLedger::default().with_budgets(StageBudgets {
        max_evaluations: 10,
        wall_time_ms: 60_000,
        max_memory_bytes: u64::MAX,
    });
    let report = rerank(
        &shortlist,
        &evaluator,
        &pin,
        &transform,
        &mut cache,
        &mut ledger,
        |candidate| {
            Ok(match candidate.id.as_str() {
                "identity" => 1.0,
                "opt-a" => 2.5,
                _ => 4.0,
            })
        },
    )
    .map_err(|error| anyhow::anyhow!("rerank demo: {error}"))?;
    let winner = &report.ranked[0];
    expect("identity wins the demo rerank", winner.id == "identity");
    expect("three evaluations consumed", ledger.evaluations == 3);

    let refined = record_refinement(&winner.id, &pin, &pin, 5, vec![0.0], 1.0)
        .map_err(|error| anyhow::anyhow!("refine demo: {error}"))?;
    expect("refinement carries the pin", refined.loss_pin == pin);

    expect(
        "validated final grid accepted",
        check_final_resolution(200, 400, GridResolution::Validated, 256).is_ok(),
    );

    let baselines = vec![
        BaselineEntry {
            name: String::from("epa"),
            held_out_value: 3.0,
            held_out_id: String::from("held-out-rooms"),
        },
        BaselineEntry {
            name: String::from("speaker-flat"),
            held_out_value: 4.0,
            held_out_id: String::from("held-out-rooms"),
        },
    ];
    let comparison =
        compare_to_baselines(&winner.id, winner.evaluator_score, &baselines, 0.5, None)
            .map_err(|error| anyhow::anyhow!("baseline demo: {error}"))?;
    // Identity scores 1.0 vs EPA 3.0: adopted on held-out data (demo
    // plumbing — a steering fixture, not proof of improvement).
    expect(
        "demo winner adopted on held-out",
        comparison.verdict == autoeq_optim::rerank::ComparisonVerdict::AdoptCandidate,
    );
    println!(
        "stage4 rerank: {passed}/{checks} demo expectations hold (winner {}, {} evaluations)",
        winner.id, ledger.evaluations
    );
    Ok(QaRunOutcome::from_counts(passed, checks))
}

/// Exercise the Stage 5 release gates on synthetic records.
///
/// Conformance demo, not a release decision: evaluates promotion rules
/// for legacy, advisory, enforcing physical, and perceptual-claim policy
/// records against synthetic gate assessments. Returns `true` when every
/// demo expectation holds.
pub fn run_release_gates() -> Result<QaRunOutcome> {
    use crate::roomeq_qa::release_gates::{
        GateAssessment, PolicyBehavior, PolicyRelease, ReleaseGate, veto_policy_release,
    };
    use roomeq_model::FilterAudibilityConfig;
    let mut checks = 0usize;
    let mut passed = 0usize;
    let mut expect = |label: &str, holds: bool| {
        checks += 1;
        if holds {
            passed += 1;
        } else {
            println!("release-gates demo FAIL: {label}");
        }
    };
    let gate = |gate: ReleaseGate, passed: bool| GateAssessment {
        gate,
        passed,
        evidence: String::from("demo-evidence"),
    };
    let physical_only = vec![
        gate(ReleaseGate::ImplementationCorrectness, true),
        gate(ReleaseGate::PhysicalSafety, true),
    ];
    // Physical safeguard promotes without any Stage 4 evidence.
    let safeguard = PolicyRelease {
        policy_id: String::from("headroom-guard"),
        version: String::from("1.0.0"),
        behavior: PolicyBehavior::Enforcing,
        perceptual_claim: false,
    };
    let promotion = safeguard
        .simulate_promotion(&physical_only, false)
        .map_err(|error| anyhow::anyhow!("gates demo: {error}"))?;
    expect("safeguard promotes on two gates", promotion.promoted());
    // Default veto config is advisory: never promotes, even with full gates.
    let default = FilterAudibilityConfig::default();
    let veto = veto_policy_release(Some(&default), "phase-a-1.0");
    let full = vec![
        gate(ReleaseGate::ImplementationCorrectness, true),
        gate(ReleaseGate::PhysicalSafety, true),
        gate(ReleaseGate::PerceptualValidation, true),
        gate(ReleaseGate::ListeningBenefit, true),
    ];
    let promotion = veto
        .simulate_promotion(&full, false)
        .map_err(|error| anyhow::anyhow!("gates demo: {error}"))?;
    expect("advisory veto never promotes", !promotion.promoted());
    // No selection: legacy promotes unconditionally.
    let legacy = veto_policy_release(None, "phase-a-1.0");
    let promotion = legacy
        .simulate_promotion(&[], true)
        .map_err(|error| anyhow::anyhow!("gates demo: {error}"))?;
    expect("legacy rollback never blocked", promotion.promoted());
    println!("release gates: {passed}/{checks} demo expectations hold");
    Ok(QaRunOutcome::from_counts(passed, checks))
}

pub fn run_parameter_matrix(jobs: usize) -> Result<QaRunOutcome> {
    let refusals = run_parameter_cases(true, jobs)?;
    let processing = run_parameter_cases(false, jobs)?;
    Ok(if refusals.has_failures() || processing.has_failures() {
        QaRunOutcome::Failed
    } else {
        QaRunOutcome::Passed
    })
}

pub(in super::super) fn refusal_seed_diagnostic(
    config: &roomeq_model::RoomConfig,
    mut run: impl FnMut(&roomeq_model::RoomConfig) -> std::result::Result<(), String>,
) -> (String, Vec<serde_json::Value>) {
    let mut attempts = Vec::new();
    let mut errors = Vec::new();
    for seed in crate::roomeq_qa::qa_seed_values(config) {
        let mut seeded = config.clone();
        seeded.optimizer.seed = Some(seed);
        match run(&seeded) {
            Ok(()) => attempts.push(serde_json::json!({"seed": seed, "status": "returned_graph"})),
            Err(error) => {
                errors.push(format!("seed {seed}: {error}"));
                attempts.push(serde_json::json!({"seed": seed, "status": "error", "error": error}));
            }
        }
    }
    (
        format!(
            "{} of {} QA seeds failed; reliability evidence recorded; causes: {}",
            errors.len(),
            attempts.len(),
            errors.join("; ")
        ),
        attempts,
    )
}

/// Run work items on a bounded pool, collecting indexed outputs.
///
/// Mirrors `coverage::run_parallel`: a fixed set of workers pulls item
/// indexes from an atomic counter, so uneven items (seconds vs minutes
/// of optimization) cannot strand a statically partitioned worker.
/// Outputs carry their input index so callers restore deterministic
/// order. Each output flags whether it failed; when `fail_fast` is set,
/// the first failed output stops further pulls, while in-flight items
/// still complete. A panicked worker aborts the run instead of silently
/// dropping rows.
///
/// # Errors
///
/// Returns an error if a worker thread panics.
pub(in super::super) fn run_parallel_indexed<T, R>(
    items: Vec<T>,
    jobs: usize,
    fail_fast: bool,
    execute: impl Fn(&T) -> (R, bool) + Send + Sync + 'static,
) -> Result<Vec<(usize, R)>>
where
    T: Send + Sync + 'static,
    R: Send + 'static,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let worker_count = jobs.max(1).min(items.len());
    let items = Arc::new(items);
    let next = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let execute = Arc::new(execute);
    let (tx, rx) = channel::<(usize, R)>();
    let mut handles = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let items = Arc::clone(&items);
        let next = Arc::clone(&next);
        let stop = Arc::clone(&stop);
        let tx = tx.clone();
        let execute = Arc::clone(&execute);
        handles.push(thread::spawn(move || {
            loop {
                if fail_fast && stop.load(Ordering::Relaxed) {
                    break;
                }
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(index) else {
                    break;
                };
                let (output, failed) = execute(item);
                if fail_fast && failed {
                    stop.store(true, Ordering::Relaxed);
                }
                if tx.send((index, output)).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);
    let mut outputs = Vec::new();
    while let Ok(output) = rx.recv() {
        outputs.push(output);
    }
    for handle in handles {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("synthetic worker thread panicked"))?;
    }
    Ok(outputs)
}

pub(in super::super) fn run_single_group(work: &SingleGroupWork) -> Vec<TestResult> {
    let modes_biquad: Vec<Biquad> = work
        .difficulty
        .modes
        .iter()
        .map(|&(freq, q, gain)| Biquad::new(BiquadFilterType::Peak, freq, SAMPLE_RATE, q, gain))
        .collect();
    let kautz_modes_biquad: Vec<Biquad> = work
        .difficulty
        .modes
        .iter()
        .copied()
        .chain(KAUTZ_REFERENCE_MODES.iter().copied())
        .map(|(freq, q, gain)| Biquad::new(BiquadFilterType::Peak, freq, SAMPLE_RATE, q, gain))
        .collect();
    // Combine target shape with speaker rolloff so that broadband/excursion
    // options see a realistic low-frequency limit in the measurement.
    let speaker_base = Curve {
        freq: work.target.freq.clone(),
        spl: &work.target.spl + &work.speaker_rolloff.spl,
        phase: None,
        ..Default::default()
    };
    let scenario = generate_scenario(
        &format!("{}/{}", work.difficulty.name, work.target_name),
        &speaker_base,
        &modes_biquad,
        work.difficulty.noise_rms * 0.3,
        work.difficulty.noise_rms * 0.7,
        SEED,
        SAMPLE_RATE,
    );
    let kautz_scenario = generate_scenario(
        &format!("{}/{}-kautz", work.difficulty.name, work.target_name),
        &speaker_base,
        &kautz_modes_biquad,
        work.difficulty.noise_rms * 0.3,
        work.difficulty.noise_rms * 0.7,
        SEED,
        SAMPLE_RATE,
    );
    let degraded = if work.mode == ProcessingMode::KautzModal {
        &kautz_scenario.degraded_curve
    } else {
        &scenario.degraded_curve
    };
    let mut baseline_post_score = None;
    let mut results = Vec::with_capacity(work.combos.len());
    for combo in &work.combos {
        let result = run_single_test(
            degraded,
            work.mode.clone(),
            &work.target_name,
            combo,
            &work.difficulty,
            baseline_post_score,
        );
        if combo.is_empty() {
            baseline_post_score = Some(result.post_score);
        }
        results.push(result);
    }
    results
}

pub(in super::super) fn run_multisub_group(work: &MultiSubGroupWork) -> Vec<TestResult> {
    let shared_biquads: Vec<Biquad> = work
        .difficulty
        .shared_modes
        .iter()
        .map(|&(f, q, g)| Biquad::new(BiquadFilterType::Peak, f, SAMPLE_RATE, q, g))
        .collect();
    let per_sub_biquads: Vec<Vec<Biquad>> = work
        .difficulty
        .per_sub_modes
        .iter()
        .map(|modes| {
            modes
                .iter()
                .map(|&(f, q, g)| Biquad::new(BiquadFilterType::Peak, f, SAMPLE_RATE, q, g))
                .collect()
        })
        .collect();
    let scenario = generate_multisub_scenario(
        &format!("multisub/{}", work.difficulty.name),
        work.difficulty.n_subs,
        &shared_biquads,
        &per_sub_biquads,
        work.difficulty.delays_ms,
        work.difficulty.noise_rms,
        SEED,
        SAMPLE_RATE,
    );
    work.combos
        .iter()
        .map(|combo| {
            run_multisub_test(
                &scenario.sub_curves,
                &work.topology,
                combo,
                &work.difficulty,
            )
        })
        .collect()
}

pub(in super::super) fn run_multichannel_item(work: &MultichannelWork) -> Vec<TestResult> {
    vec![run_multichannel_test(
        &work.layout,
        work.sub_topo.as_ref(),
        &work.difficulty,
        &work.base_curve,
        work.mode.clone(),
        SAMPLE_RATE,
    )]
}

/// Execute one parameter-matrix row: configure, optimize, and persist
/// the row-local bundle. Returns the record for the shared artifact.
///
/// # Errors
///
/// Returns an error for fatal row failures (safety-assumption drift,
/// unserializable payloads, bundle writes): the caller aborts the run,
/// as an unrecorded run is not QA evidence.
pub(in super::super) fn run_parameter_row(
    index: usize,
    row: crate::roomeq_qa::parameter_matrix::ParameterRow,
    refusals_only: bool,
) -> Result<ParameterRowOutcome> {
    let scenario = if refusals_only {
        "full_scale_safety_refusal"
    } else {
        "reduced_level_processing"
    };
    let sample_rate = [44_100.0, 48_000.0, 96_000.0][row.sample_rate as usize];
    let point_count = [100, 200, 400][row.grid_size as usize];
    let mode = match row.mode {
        0 => ProcessingMode::LowLatency,
        1 => ProcessingMode::PhaseLinear,
        _ => ProcessingMode::Hybrid,
    };
    let mode_name = format!("{mode:?}");
    let curve = generate_flat_curve(
        20.0,
        (sample_rate / 2.0 - 100.0_f64).max(1_000.0_f64),
        point_count,
    );
    let mut config = super::super::build::build_parameter_config(&curve, &row, mode, sample_rate);
    config.optimizer.num_filters = [3, 7, 11][row.filter_count as usize];
    config.optimizer.max_freq = (sample_rate / 2.0 - 100.0_f64).min(config.optimizer.max_freq);
    config.optimizer.max_iter = 120;
    config.optimizer.seed = Some(SEED + index as u64);
    // Explicit synthetic stimulus bound, not a relaxed safety budget or
    // rescaling of the acoustic measurements. Keep the full-scale cases.
    config.optimizer.finalization.default_input_peak = if refusals_only { 1.0 } else { 0.1 };
    // Subwoofer-only cuts are exempt from the general attenuation cap. Demand
    // explicit main-output reserve to exercise an actual bounded refusal.
    config.optimizer.finalization.output_ceiling_dbfs = if refusals_only { -24.0 } else { 0.0 };
    anyhow::ensure!(
        config.optimizer.finalization.max_attenuation_db == 12.0
            && config.optimizer.finalization.output_ceiling_dbfs
                == if refusals_only { -24.0 } else { 0.0 }
            && config.optimizer.finalization.input_peak_limits.is_empty(),
        "parameter matrix safety assumptions changed"
    );
    // Preserve the selected rerun's sidecars for independent backend replay.
    // Unique directories prevent a later run from overwriting old evidence.
    let bundle = create_parameter_matrix_bundle(
        std::path::Path::new("target/qa/roomeq-parameter-bundles"),
        index,
    )?;
    write_parameter_matrix_artifact(
        &bundle.join("request.json"),
        &serde_json::json!({
            "row": index, "requested_axes": row, "sample_rate_hz": sample_rate,
            "input_scenario": scenario,
            "inputs": parameter_matrix_request(&config)?,
        }),
    )?;
    if refusals_only {
        let (diagnostic, seed_attempts) = refusal_seed_diagnostic(&config, |seeded| {
            let directory = bundle.join(format!("refusal_seed_{}", seeded.optimizer.seed.unwrap()));
            std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
            roomeq_workflow::optimize_room(seeded, sample_rate, None, Some(&directory))
                .map(|_| ())
                .map_err(|error| format!("{error:#}"))
        });
        write_parameter_matrix_artifact(&bundle.join("seed-attempts.json"), &seed_attempts)?;
        if let Some(required) = structural_refusal_requirements(&diagnostic) {
            let record = serde_json::json!({
                "row": index, "requested_axes": row, "sample_rate_hz": sample_rate,
                "input_scenario": scenario, "outcome_scope": "expected_safety_refusal",
                "assertion_status": "passed", "processing_status": "refused",
                "finalization": config.optimizer.finalization,
                "required_attenuation_db_by_seed": required, "error": diagnostic,
                "replay_bundle": {"directory": bundle, "request": "request.json", "refusal": "refusal.json", "seed_attempts": "seed-attempts.json"},
            });
            write_parameter_matrix_artifact(&bundle.join("refusal.json"), &record)?;
            return Ok(ParameterRowOutcome::Completed(record));
        }
        return parameter_row_failed(
            &bundle,
            serde_json::json!({"row": index, "stage": "expected_safety_refusal",
                "input_scenario": scenario, "error": diagnostic, "replay_bundle": bundle}),
        );
    }
    let attempt = crate::roomeq_qa::optimize_room(&config, sample_rate, Some(&bundle));
    let result = match attempt {
        Ok(result) => result,
        Err(error) => {
            return parameter_row_failed(
                &bundle,
                serde_json::json!({
                    "status": "failed", "stage": "optimization",
                    "row": index, "requested_axes": row, "replay_bundle": bundle,
                    "sample_rate_hz": sample_rate, "optimizer": config.optimizer,
                    "error": format!("{error:#}"),
                }),
            );
        }
    };
    if !result.combined_post_score.is_finite() {
        return parameter_row_failed(
            &bundle,
            serde_json::json!({
                "status": "failed", "stage": "finite_output",
                "row": index, "requested_axes": row, "replay_bundle": bundle,
                "sample_rate_hz": sample_rate, "optimizer": config.optimizer,
                "error": "non-finite post score",
                "non_finite_post_score": result.combined_post_score.to_string(),
            }),
        );
    }
    write_parameter_matrix_artifact(
        &bundle.join("selected-output.json"),
        &result.to_dsp_chain_output(),
    )?;
    let crossover_execution = match parameter_crossover_execution(
        row.topology as usize,
        row.crossover as usize,
        row.phase as usize,
        &serde_json::to_value(&result.metadata.bass_management)?,
    ) {
        Ok(status) => status,
        Err(error) => {
            return parameter_row_failed(
                &bundle,
                serde_json::json!({
                    "status": "failed", "stage": "crossover_execution", "row": index,
                    "requested_axes": row, "replay_bundle": bundle,
                    "sample_rate_hz": sample_rate, "error": format!("{error:#}"),
                }),
            );
        }
    };
    Ok(ParameterRowOutcome::Completed(serde_json::json!({
        "row": index,
        "input_scenario": scenario,
        "replay_bundle": {
            "directory": bundle,
            "request": "request.json",
            "selected_output": "selected-output.json",
            "scope": "selected_rerun_dsp_and_sidecars_not_backend_certification",
        },
        "requested_axes": row,
        "crossover_execution": crossover_execution,
        "unexecuted_axes": if crossover_execution == "unsupported_missing_phase" {
            vec!["crossover"]
        } else { Vec::<&str>::new() },
        "not_applicable_axes": if crossover_execution == "not_applicable" {
            vec!["crossover"]
        } else { Vec::<&str>::new() },
        "outcome_scope": "finite_output_smoke",
        "effective_config": {
            "optimizer": config.optimizer,
            "system": config.system,
            "crossovers": config.crossovers,
            "speaker_names": ({
                let mut names: Vec<_> = config.speakers.keys().collect();
                names.sort();
                names
            }),
                "measurement_source": "analytic_parameter_fixture",
            "measurement_profile": "4db_log_gaussian_300hz_sigma_0.7",
                "measurements": config.speakers.iter().filter_map(|(name, speaker)| {
                    build::parameter_fixture_curve(speaker).map(|curve| {
                        (name.clone(), serde_json::json!({
                            "band_hz": [curve.freq[0], curve.freq[curve.freq.len()-1]],
                            "grid_points": curve.freq.len(), "has_phase": curve.phase.is_some(),
                        }))
                    })
                }).collect::<std::collections::BTreeMap<_, _>>(),
        },
        "sample_rate_hz": sample_rate,
        "delivered_biquad_sample_rates_hz": result.channel_results.iter().map(|(name, channel)|
            (name.clone(), channel.biquads.iter().map(|filter| filter.srate).collect::<Vec<_>>())
        ).collect::<std::collections::BTreeMap<_, _>>(),
        "requested_grid_points": point_count,
        "mode": mode_name,
        "filter_count": config.optimizer.num_filters,
        "requested_fir_duration_ms": ([5, 10, 20][row.fir_duration as usize]),
        "fir_duration_applicable": config.optimizer.processing_mode != ProcessingMode::LowLatency,
        "delivered_fir_taps": result.channel_results.iter().map(|(name, channel)|
            (name.clone(), channel.fir_coeffs.as_ref().map(Vec::len))
        ).collect::<std::collections::BTreeMap<_, _>>(),
        "pre_score": result.combined_pre_score,
        "post_score": result.combined_post_score,
        "stage_outcomes": result.metadata.stage_outcomes,
        "selected_acceptance": result.metadata.correction_acceptance,
        "selected_channel_scores": result.channel_results.iter().map(|(name, channel)| {
            (name.clone(), serde_json::json!({"pre": channel.pre_score, "post": channel.post_score}))
        }).collect::<std::collections::BTreeMap<_, _>>(),
        "home_cinema_layout": result.metadata.home_cinema_layout,
        "bass_management": result.metadata.bass_management,
        "seed_distribution": result.metadata.qa_seed_distribution,
    })))
}

pub(in super::super) fn run_parameter_cases(
    refusals_only: bool,
    jobs: usize,
) -> Result<QaRunOutcome> {
    let rows: Vec<_> = generate_pr_matrix()
        .into_iter()
        .enumerate()
        .filter(|(_, row)| !refusals_only || row.topology == 2)
        .collect();
    let scenario = if refusals_only {
        "full_scale_safety_refusal"
    } else {
        "reduced_level_processing"
    };
    let artifact = std::path::Path::new(if refusals_only {
        "target/qa/roomeq-parameter-refusals.json"
    } else {
        "target/qa/roomeq-parameter-matrix.json"
    });
    if let Some(parent) = artifact.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_parameter_matrix_artifact(
        artifact,
        &serde_json::json!({
            "status": "running", "expected_rows": rows.len(), "completed_rows": []
        }),
    )?;
    let mut passed = 0usize;
    let mut records = Vec::with_capacity(rows.len());
    let mut failures = Vec::new();
    let expected_rows = rows.len();
    println!(
        "parameter matrix {scenario}: running {expected_rows} rows on {jobs} job(s) (override with --jobs N)"
    );
    // Rows are independent (unique bundle per row, fixed seed per index);
    // only the progress artifact is shared, and the main thread owns it.
    // A fatal row error stops launching further rows; in-flight rows drain.
    let mut outputs = run_parallel_indexed(
        rows,
        jobs,
        true,
        move |item: &(usize, crate::roomeq_qa::parameter_matrix::ParameterRow)| {
            let (index, row) = *item;
            match run_parameter_row(index, row, refusals_only) {
                Ok(outcome) => (Ok(outcome), false),
                Err(error) => (Err(error), true),
            }
        },
    )?;
    outputs.sort_by_key(|(index, _)| *index);
    for (index, output) in outputs {
        match output? {
            ParameterRowOutcome::Completed(record) => {
                records.push(record);
                passed += 1;
            }
            ParameterRowOutcome::Failed(failure) => {
                if !refusals_only {
                    eprintln!(
                        "parameter matrix row {index} failed: {}",
                        failure
                            .get("error")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("unknown error")
                    );
                }
                failures.push(failure);
            }
        }
        write_parameter_matrix_artifact(
            artifact,
            &serde_json::json!({
                "status": "running", "expected_rows": expected_rows,
                "completed_rows": records, "failed_rows": failures,
            }),
        )?;
    }
    if let Some(parent) = artifact.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let outcome = finish_parameter_matrix(artifact, expected_rows, &records, &failures)?;
    println!(
        "parameter matrix {scenario}: {passed}/{} {} rows passed; {} failed (full axis execution is not yet established)",
        expected_rows,
        if refusals_only {
            "safety-refusal"
        } else {
            "finite-output smoke"
        },
        failures.len()
    );
    Ok(outcome)
}

pub fn run() -> Result<bool> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let registry = crate::roomeq_qa::registry::load_registry()?;
    let suite = registry
        .suite_for_runner("synthetic")
        .ok_or_else(|| anyhow::anyhow!("RoomEQ QA registry has no synthetic suite"))?;
    for required_claim in ["pairwise_options", "topology_mode_cartesian", "multi_seed"] {
        anyhow::ensure!(
            suite.claims.iter().any(|claim| claim == required_claim),
            "synthetic registry suite is missing claim '{required_claim}'"
        );
    }
    let registered_options = suite.cases.iter().map(String::as_str).collect::<Vec<_>>();
    let implemented_options = OPTIONS.iter().map(|option| option.name).collect::<Vec<_>>();
    anyhow::ensure!(
        registered_options == implemented_options,
        "synthetic option axes drifted from the RoomEQ QA registry: registry={registered_options:?}, implemented={implemented_options:?}"
    );

    let args: Vec<String> = std::env::args().collect();
    let help = args.iter().any(|a| a == "--help" || a == "-h");
    let list_only = args.iter().any(|a| a == "--list");
    let multiseat_guards_only = args.iter().any(|a| a == "--multiseat-guards-only");
    let full_matrix = args.iter().any(|a| a == "--full-matrix");
    let pr_matrix = args.iter().any(|a| a == "--pr");
    // Each row runs a full optimization with inner rayon evaluators, so the
    // outer pool defaults to half the CPUs (shared with roomeq-qa-quality);
    // `--jobs 1` restores fully serial execution.
    let jobs: usize = args
        .windows(2)
        .find(|w| w[0] == "--jobs")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or_else(default_parallel_jobs)
        .max(1);
    if args.iter().any(|a| a == "--parameter-matrix") {
        return run_parameter_matrix(jobs).map(QaRunOutcome::has_failures);
    }
    if args.iter().any(|a| a == "--parameter-matrix-refusals") {
        return run_parameter_cases(true, jobs).map(QaRunOutcome::has_failures);
    }
    if args.iter().any(|a| a == "--parameter-matrix-reduced-level") {
        return run_parameter_cases(false, jobs).map(QaRunOutcome::has_failures);
    }
    if args.iter().any(|a| a == "--stage3-policies") {
        return run_stage3_policies().map(QaRunOutcome::has_failures);
    }
    if args.iter().any(|a| a == "--stage4-rerank") {
        return run_stage4_rerank().map(QaRunOutcome::has_failures);
    }
    if args.iter().any(|a| a == "--release-gates") {
        return run_release_gates().map(QaRunOutcome::has_failures);
    }
    let fail_fast = args.iter().any(|a| a == "--fail-fast");
    let difficulty_filter = args
        .windows(2)
        .find(|w| w[0] == "--difficulty")
        .map(|w| w[1].clone());
    let mode_filter = args
        .windows(2)
        .find(|w| w[0] == "--mode")
        .map(|w| w[1].clone());
    let layout_filter = args
        .windows(2)
        .find(|w| w[0] == "--layout")
        .map(|w| w[1].clone());
    let sub_topology_filter = args
        .windows(2)
        .find(|w| w[0] == "--sub-topology")
        .map(|w| w[1].clone());

    if help {
        println!("RoomEQ Synthetic QA");
        println!();
        println!("Usage:");
        println!(
            "  roomeq-qa-synthetic [--jobs N] [--list] [--pr] [--difficulty NAME] [--mode NAME] [--layout NAME] [--sub-topology NAME] [--full-matrix] [--multiseat-guards-only]"
        );
        println!();
        println!("Options:");
        println!("  --list                   Print the synthetic QA matrix and exit");
        println!("  --difficulty NAME        Run only one difficulty: easy, medium, hard");
        println!(
            "  --mode NAME              Run one mode: LowLatency, PhaseLinear, Hybrid, MixedPhase, WarpedIir, KautzModal"
        );
        println!("  --layout NAME            Run one multichannel layout, for example 7.1.4");
        println!("  --sub-topology NAME      Run one sub topology, for example mso_8sub");
        println!("  --multiseat-guards-only  Run only multi-seat API guard tests");
        println!(
            "  --full-matrix            Include WarpedIir/KautzModal and every multichannel processing mode"
        );
        println!("  --pr                     Run the bounded pull-request audibility matrix");
        println!(
            "  --jobs N                 Number of matrix rows to run concurrently (default: half the CPUs)"
        );
        println!(
            "  --parameter-matrix       Run full-scale refusal and reduced-level processing cases"
        );
        println!(
            "  --parameter-matrix-refusals       Check full-scale 5.1 safety refusals at the unchanged 12 dB limit"
        );
        println!(
            "  --parameter-matrix-reduced-level  Run processing matrix with declared -20 dBFS peak inputs"
        );
        println!(
            "  --stage3-policies        Exercise the Stage 3 acceptance policies on synthetic fixtures (plumbing demo, not listening evidence)"
        );
        println!(
            "  --stage4-rerank          Exercise the Stage 4 shortlist/rerank/refine pipeline on synthetic fixtures (plumbing demo, not proof of improvement)"
        );
        println!(
            "  --release-gates          Exercise the Stage 5 release-gate promotion rules on synthetic records (conformance demo, not a release decision)"
        );
        println!("  --help, -h               Print this help");
        return Ok(false);
    }

    if multiseat_guards_only {
        return report_multiseat_api_guard_tests();
    }

    let difficulties: Vec<&DifficultyLevel> = if pr_matrix {
        vec![&consts::EASY]
    } else if let Some(ref filter) = difficulty_filter {
        ALL_DIFFICULTIES
            .iter()
            .filter(|d| d.name == filter.as_str())
            .collect()
    } else {
        ALL_DIFFICULTIES.iter().collect()
    };

    let ms_difficulties: Vec<&MultiSubDifficulty> = if pr_matrix {
        vec![&consts::MS_EASY]
    } else if let Some(ref filter) = difficulty_filter {
        ALL_MS_DIFFICULTIES
            .iter()
            .filter(|d| d.name == filter.as_str())
            .collect()
    } else {
        ALL_MS_DIFFICULTIES.iter().collect()
    };

    let default_modes = [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
        ProcessingMode::MixedPhase,
    ];
    let full_modes = [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
        ProcessingMode::MixedPhase,
        ProcessingMode::WarpedIir,
        ProcessingMode::KautzModal,
    ];
    let pr_modes = [ProcessingMode::LowLatency, ProcessingMode::Hybrid];
    let selected_modes: &[ProcessingMode] = if pr_matrix {
        &pr_modes
    } else if full_matrix {
        &full_modes
    } else {
        &default_modes
    };
    let selected_multichannel_modes: &[ProcessingMode] = if full_matrix {
        &full_modes
    } else {
        &default_modes
    };
    let mode_matches = |mode: &ProcessingMode, filter: &str| {
        let filter = filter.to_ascii_lowercase().replace(['-', '_'], "");
        let name = format!("{mode:?}").to_ascii_lowercase();
        name == filter
    };
    let modes: Vec<ProcessingMode> = selected_modes
        .iter()
        .filter(|mode| {
            mode_filter
                .as_deref()
                .is_none_or(|filter| mode_matches(mode, filter))
        })
        .cloned()
        .collect();
    let multichannel_modes: Vec<ProcessingMode> = selected_multichannel_modes
        .iter()
        .filter(|mode| {
            mode_filter
                .as_deref()
                .is_none_or(|filter| mode_matches(mode, filter))
        })
        .cloned()
        .collect();
    if modes.is_empty() || multichannel_modes.is_empty() {
        anyhow::bail!(
            "mode filter '{}' does not select a mode in this matrix",
            mode_filter.as_deref().unwrap_or_default()
        );
    }

    let flat_target = generate_flat_curve(20.0, 20000.0, 200);
    let harman_target = generate_harman_tilt_curve(20.0, 20000.0, 200);
    let targets: Vec<(&str, &Curve)> = vec![("flat", &flat_target), ("harman", &harman_target)];

    // Speaker rolloff: 0 dB above 80 Hz, -12 dB/oct below (realistic 2nd-order highpass)
    let speaker_rolloff = generate_speaker_rolloff_curve(20.0, 20000.0, 200, 80.0, -12.0);

    let mut option_combos = generate_option_combos();
    let mut ms_option_combos = generate_ms_option_combos();
    if pr_matrix {
        option_combos.truncate(OPTIONS.len() + 1);
        ms_option_combos.truncate(1);
    }
    let layouts: Vec<_> = ALL_LAYOUTS
        .iter()
        .filter(|layout| {
            layout_filter
                .as_ref()
                .is_none_or(|filter| layout.name == filter)
        })
        .filter(|layout| !pr_matrix || matches!(layout.name, "2.0" | "2.1" | "5.1" | "7.1.4"))
        .collect();

    // Count total tests
    let single_total = difficulties.len() * modes.len() * targets.len() * option_combos.len();
    let ms_total = ms_difficulties.len() * MS_TOPOLOGIES.len() * ms_option_combos.len();
    let multiseat_guard_total = multiseat_api_guard_test_count();
    let mc_total: usize = layouts
        .iter()
        .map(|layout| {
            let n_topos = sub_topos_for_layout(layout)
                .iter()
                .filter(|topology| {
                    !pr_matrix
                        || matches!(
                            topology.name,
                            "single_sub" | "mso_2sub" | "cardioid" | "dba"
                        )
                })
                .count();
            let topology_cases = if n_topos == 0 {
                difficulties.len() // no LFE → 1 test per difficulty
            } else {
                n_topos * difficulties.len()
            };
            let supported_modes = multichannel_modes
                .iter()
                .filter(|mode| multichannel_mode_supported(layout, mode))
                .count();
            topology_cases * supported_modes
        })
        .sum();
    let total = single_total + ms_total + multiseat_guard_total + mc_total;

    if list_only {
        println!("Synthetic QA Test Matrix:");
        println!();
        println!("  Single-speaker:");
        println!(
            "    Difficulties: {}",
            difficulties
                .iter()
                .map(|d| d.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Modes: {}",
            modes
                .iter()
                .map(|mode| format!("{mode:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!("    Targets: flat, harman");
        println!(
            "    Option combos: {} (baseline + {} singles + {} pairs + 1 all)",
            option_combos.len(),
            OPTIONS.len(),
            OPTIONS.len() * (OPTIONS.len() - 1) / 2,
        );
        println!("    Subtotal: {}", single_total);
        println!();
        println!("  Multi-sub:");
        println!(
            "    Difficulties: {}",
            ms_difficulties
                .iter()
                .map(|d| d.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Topologies: {}",
            MS_TOPOLOGIES
                .iter()
                .map(|t| t.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Option combos: {} (baseline + {} singles)",
            ms_option_combos.len(),
            MS_OPTIONS.len(),
        );
        println!("    Subtotal: {}", ms_total);
        println!();
        println!("  Multi-seat API guards:");
        println!(
            "    Checks: missing phase rejection, MinimizeVariance/Average/PrimaryWithConstraints/ModalBasis metrics, polarity/all-pass controls, registry release-decision matrix"
        );
        println!("    Subtotal: {}", multiseat_guard_total);
        println!();
        println!("  Multi-channel:");
        println!(
            "    Layouts: {}",
            layouts
                .iter()
                .map(|l| l.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Sub topologies (with LFE): {}",
            ALL_SUB_TOPOS
                .iter()
                .map(|t| t.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Difficulties: {}",
            difficulties
                .iter()
                .map(|d| d.name)
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "    Modes: {}",
            multichannel_modes
                .iter()
                .map(|mode| format!("{mode:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if multichannel_modes.contains(&ProcessingMode::KautzModal) {
            println!("    KautzModal: no-LFE layouts only (routed-bass integration unsupported)");
        }
        println!("    Subtotal: {}", mc_total);
        println!();
        println!("  Total tests: {}", total);
        return Ok(false);
    }

    println!(
        "RoomEQ Synthetic QA -- {} tests ({} single + {} multi-sub + {} multi-seat guards + {} multi-channel)",
        total, single_total, ms_total, multiseat_guard_total, mc_total
    );
    println!("Matrix execution: {jobs} job(s) (override with --jobs N; --jobs 1 is serial)");
    println!("============================================================");

    let start = Instant::now();
    let mut all_results = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;

    // Single-speaker groups run concurrently; combos within a group stay
    // serial because later combos reuse the baseline combo's post score.
    let mut single_items = Vec::with_capacity(single_total);
    for difficulty in &difficulties {
        for &(target_name, target) in &targets {
            for mode in &modes {
                single_items.push(SingleGroupWork {
                    difficulty: **difficulty,
                    target_name: target_name.to_string(),
                    target: target.clone(),
                    speaker_rolloff: speaker_rolloff.clone(),
                    mode: mode.clone(),
                    combos: option_combos.clone(),
                });
            }
        }
    }
    let mut single_outputs = run_parallel_indexed(single_items, jobs, fail_fast, |work| {
        flag_group_output(run_single_group(work))
    })?;
    single_outputs.sort_by_key(|(index, _)| *index);
    for (_, results) in single_outputs {
        for result in results {
            let failed_now = !result.passed;
            record_result(result, &mut passed, &mut failed, &mut all_results);
            if fail_fast && failed_now {
                return Ok(true);
            }
        }
    }

    // ====================================================================
    // Multi-sub tests
    // ====================================================================
    // Multi-sub groups (difficulty/topology) run concurrently; each group
    // rebuilds its analytic scenario from owned inputs on the worker.
    let mut ms_items = Vec::with_capacity(ms_total);
    for ms_diff in &ms_difficulties {
        for topo in MS_TOPOLOGIES {
            ms_items.push(MultiSubGroupWork {
                difficulty: (*ms_diff).clone(),
                topology: *topo,
                combos: ms_option_combos.clone(),
            });
        }
    }
    let mut ms_outputs = run_parallel_indexed(ms_items, jobs, fail_fast, |work| {
        flag_group_output(run_multisub_group(work))
    })?;
    ms_outputs.sort_by_key(|(index, _)| *index);
    for (_, results) in ms_outputs {
        for result in results {
            let failed_now = !result.passed;
            record_result(result, &mut passed, &mut failed, &mut all_results);
            if fail_fast && failed_now {
                return Ok(true);
            }
        }
    }

    // ====================================================================
    // Multi-seat public API guard tests
    // ====================================================================
    for result in run_multiseat_api_guard_tests() {
        if result.passed {
            passed += 1;
        } else {
            failed += 1;
            println!("  FAIL: {} -- {}", result.name, result.reason);
            if fail_fast {
                return Ok(true);
            }
        }
        all_results.push(result);
    }

    // ====================================================================
    // Multi-channel topology tests
    // ====================================================================
    let base_fullrange = generate_speaker_rolloff_curve(20.0, 20000.0, 200, 80.0, -6.0);

    // Multichannel items are fully independent; item order matches the
    // serial nesting (layout/topology/difficulty/mode) so summaries stay
    // deterministic after the indexed outputs are restored to matrix order.
    let mut mc_items = Vec::with_capacity(mc_total);
    for layout in layouts {
        let topos: Vec<_> = sub_topos_for_layout(layout)
            .iter()
            .filter(|topology| {
                sub_topology_filter
                    .as_ref()
                    .is_none_or(|filter| topology.name == filter)
            })
            .filter(|topology| {
                !pr_matrix
                    || matches!(
                        topology.name,
                        "single_sub" | "mso_2sub" | "cardioid" | "dba"
                    )
            })
            .collect();

        if topos.is_empty() {
            // No LFE — test mains only
            for difficulty in &difficulties {
                for mode in multichannel_modes
                    .iter()
                    .filter(|mode| multichannel_mode_supported(layout, mode))
                {
                    mc_items.push(MultichannelWork {
                        layout: *layout,
                        sub_topo: None,
                        difficulty: **difficulty,
                        base_curve: base_fullrange.clone(),
                        mode: mode.clone(),
                    });
                }
            }
        } else {
            // With LFE — test each sub topology
            for sub_topo in topos {
                for difficulty in &difficulties {
                    for mode in multichannel_modes
                        .iter()
                        .filter(|mode| multichannel_mode_supported(layout, mode))
                    {
                        mc_items.push(MultichannelWork {
                            layout: *layout,
                            sub_topo: Some(*sub_topo),
                            difficulty: **difficulty,
                            base_curve: base_fullrange.clone(),
                            mode: mode.clone(),
                        });
                    }
                }
            }
        }
    }
    let mut mc_outputs = run_parallel_indexed(mc_items, jobs, fail_fast, |work| {
        flag_group_output(run_multichannel_item(work))
    })?;
    mc_outputs.sort_by_key(|(index, _)| *index);
    for (_, results) in mc_outputs {
        for result in results {
            let failed_now = !result.passed;
            record_result(result, &mut passed, &mut failed, &mut all_results);
            if fail_fast && failed_now {
                return Ok(true);
            }
        }
    }

    let elapsed = start.elapsed();
    println!();
    println!("============================================================");
    println!(
        "Results: {} passed, {} failed, {} total ({:.1}s)",
        passed,
        failed,
        all_results.len(),
        elapsed.as_secs_f64()
    );

    // Print summary table
    let mut summary = String::new();
    for difficulty in &difficulties {
        let diff_results: Vec<&TestResult> = all_results
            .iter()
            .filter(|r| r.name.starts_with(difficulty.name))
            .collect();
        let diff_pass = diff_results.iter().filter(|r| r.passed).count();
        let diff_total = diff_results.len();
        writeln!(
            &mut summary,
            "  {}: {}/{} passed ({:.1}%)",
            difficulty.name,
            diff_pass,
            diff_total,
            diff_pass as f64 / diff_total as f64 * 100.0
        )
        .ok();
    }
    // Multi-sub summary
    let ms_results: Vec<&TestResult> = all_results
        .iter()
        .filter(|r| r.name.starts_with("multisub/"))
        .collect();
    if !ms_results.is_empty() {
        let ms_pass = ms_results.iter().filter(|r| r.passed).count();
        let ms_total_count = ms_results.len();
        writeln!(
            &mut summary,
            "  multi-sub: {}/{} passed ({:.1}%)",
            ms_pass,
            ms_total_count,
            ms_pass as f64 / ms_total_count as f64 * 100.0
        )
        .ok();
    }

    // Multi-seat API guard summary
    let multiseat_results: Vec<&TestResult> = all_results
        .iter()
        .filter(|r| r.name.starts_with("multiseat/"))
        .collect();
    if !multiseat_results.is_empty() {
        let multiseat_pass = multiseat_results.iter().filter(|r| r.passed).count();
        let multiseat_total_count = multiseat_results.len();
        writeln!(
            &mut summary,
            "  multi-seat API guards: {}/{} passed ({:.1}%)",
            multiseat_pass,
            multiseat_total_count,
            multiseat_pass as f64 / multiseat_total_count as f64 * 100.0
        )
        .ok();
    }

    // Multi-channel summary
    let mc_results: Vec<&TestResult> = all_results
        .iter()
        .filter(|r| r.name.starts_with("multichannel/"))
        .collect();
    if !mc_results.is_empty() {
        let mc_pass = mc_results.iter().filter(|r| r.passed).count();
        let mc_total_count = mc_results.len();
        writeln!(
            &mut summary,
            "  multi-channel: {}/{} passed ({:.1}%)",
            mc_pass,
            mc_total_count,
            mc_pass as f64 / mc_total_count as f64 * 100.0
        )
        .ok();
    }

    println!("\nPer-difficulty summary:");
    print!("{}", summary);

    let passed_outcomes = all_results
        .iter()
        .filter(|result| result.outcome() == QaOutcome::Passed)
        .count();
    let reverted_outcomes = all_results
        .iter()
        .filter(|result| result.outcome() == QaOutcome::Reverted)
        .count();
    let failed_outcomes = all_results
        .iter()
        .filter(|result| result.outcome() == QaOutcome::Failed)
        .count();
    println!(
        "Outcome summary: PASS={passed_outcomes}, REVERTED={reverted_outcomes}, FAIL={failed_outcomes}"
    );

    if failed > 0 {
        println!("\nFailed tests:");
        for r in &all_results {
            if !r.passed {
                println!(
                    "  {} -- {} (epa={})",
                    r.name,
                    r.reason,
                    fmt_epa(r.epa_preference)
                );
            }
        }
    }

    Ok(failed > 0)
}
