use super::super::{ObjectiveData, ObjectiveDataBuilder};
use super::helpers::MIN_DE_GENERATIONS;
use super::types::setup_de_common;
use ndarray::Array1;

use crate::PeqModel;
use ndarray::array;

fn test_objective_data() -> ObjectiveData {
    ObjectiveDataBuilder::speaker_flat(
        array![100.0, 1000.0],
        Array1::zeros(2),
        Array1::zeros(2),
        48_000.0,
        PeqModel::Pk,
    )
    .max_db(6.0)
    .min_db(0.0)
    .freq_range(20.0, 20_000.0)
    .smoothing(false, 2)
    .build()
    .expect("valid test objective data")
}

#[test]
fn seed_pool_reaches_initial_population() {
    let mut config = crate::OptimizationConfig::speaker_defaults();
    config.maxeval = 300;
    config.population = 8;
    config.seed = Some(3);
    let mut params = crate::OptimParams::from(&config);
    params.de_seed_quota = 3;
    params.quiet = true;
    let mut x = vec![2.7, 1.0, 0.0];
    let lower = vec![1.3, 0.3, -6.0];
    let upper = vec![4.3, 10.0, 6.0];
    let (result, completion) = super::optimize::optimize_filters_autoeq_with_completion(
        &mut x,
        &lower,
        &upper,
        test_objective_data(),
        "autoeq:de",
        &params,
    );
    assert!(result.is_ok(), "{result:?}");
    let completion = completion.expect("completion summary");
    assert!(
        completion.initial_seed_count >= 1,
        "seed pool must enter the initial population, got {}",
        completion.initial_seed_count
    );
    assert_ne!(completion.termination, crate::de::DETermination::AllFixed);
}

#[test]
fn lshade_complete_search_respects_small_evaluation_budget() {
    for strategy in ["lshadebin", "lshadeexp"] {
        let mut params = crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
        params.strategy = strategy.into();
        params.maxeval = 40;
        params.population = 6;
        params.seed = Some(1);
        params.quiet = true;
        params.no_parallel = true;
        let mut x = [2.7, 1.0, 0.0];
        let (result, completion) = super::optimize::optimize_filters_autoeq_with_completion(
            &mut x,
            &[1.3, 0.3, -6.0],
            &[4.3, 10.0, 6.0],
            test_objective_data(),
            "autoeq:de",
            &params,
        );
        assert!(result.is_ok(), "{strategy}: {result:?}");
        let completion = completion.expect("native completion report");
        assert!(completion.generations >= 1, "{strategy}: {completion:?}");
        assert!(
            completion.evaluations <= params.maxeval,
            "{strategy}: {} evaluations exceeded budget {}",
            completion.evaluations,
            params.maxeval,
        );
    }
}

#[test]
fn lshade_population_reduction_stays_within_the_evaluation_cap() {
    for strategy in ["lshadebin", "lshadeexp"] {
        for budget in [113, 200, 300] {
            let mut params =
                crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
            params.strategy = strategy.into();
            params.maxeval = budget;
            params.population = 6;
            params.seed = Some(1);
            params.tolerance = 0.0;
            params.atolerance = 0.0;
            params.quiet = true;
            params.no_parallel = true;
            let mut x = [2.7, 1.0, 0.0];
            let (result, completion) = super::optimize::optimize_filters_autoeq_with_completion(
                &mut x,
                &[1.3, 0.3, -6.0],
                &[4.3, 10.0, 6.0],
                test_objective_data(),
                "autoeq:de",
                &params,
            );
            assert!(result.is_ok(), "{strategy}/{budget}: {result:?}");
            let completion = completion.expect("native completion report");
            if budget == 113 {
                // The native population starts at 54: initialization and x0
                // cost 55, then the first generation costs 54. The remaining
                // four calls cannot fund the next generation's 41 members.
                assert_eq!(completion.generations, 1, "{strategy}: {completion:?}");
                assert_eq!(completion.evaluations, 109);
                assert_eq!(
                    completion.termination,
                    crate::de::DETermination::EvaluationLimit
                );
            } else {
                assert!(
                    completion.generations >= 2,
                    "{strategy}/{budget}: {completion:?}"
                );
            }
            assert!(completion.generations <= completion.generation_limit);
            assert!(
                completion.evaluations <= budget,
                "{strategy}/{budget}: {completion:?}"
            );
        }
    }
}

#[test]
fn lshade_minimum_population_is_charged_with_fixed_parameters() {
    for strategy in ["lshadebin", "lshadeexp"] {
        for budget in [20, 21] {
            let mut params =
                crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
            params.strategy = strategy.into();
            params.maxeval = budget;
            params.population = 4;
            params.quiet = true;
            params.no_parallel = true;
            let mut x = [2.7, 1.0, 0.0];
            let (result, completion) = super::optimize::optimize_filters_autoeq_with_completion(
                &mut x,
                &[2.7, 1.0, -6.0],
                &[2.7, 1.0, 6.0],
                test_objective_data(),
                "autoeq:de",
                &params,
            );
            if budget == 20 {
                let error =
                    result.expect_err("cannot afford L-SHADE's complete minimum population");
                assert!(
                    error
                        .0
                        .contains("requires at least 21 objective evaluations")
                );
                assert!(completion.is_none(), "refused before starting the solver");
            } else {
                assert!(result.is_ok(), "{strategy}: {result:?}");
                let completion = completion.expect("native completion report");
                assert_eq!(completion.generations, 1);
                assert_eq!(completion.evaluations, budget);
            }
        }
    }
}

#[test]
fn setup_de_common_clamps_to_maxeval_when_budget_is_small() {
    // B6 — when maxeval is smaller than MIN_DE_GENERATIONS × pop_size,
    // the floor is disabled so user intent is honoured.
    let lower_bounds = vec![-1.0, -1.0];
    let upper_bounds = vec![1.0, 1.0];
    let setup = setup_de_common(
        &lower_bounds,
        &upper_bounds,
        test_objective_data(),
        20,
        55,
        true,
    );

    assert_eq!(setup.population_size, 20);
    assert!(
        setup.max_iter < MIN_DE_GENERATIONS,
        "tiny maxeval must cap max_iter below the floor, got {}",
        setup.max_iter,
    );
    assert!(setup.max_iter >= 1);
    // Review P3: total evals must not drift past 2 × maxeval.
    let total_evals = setup.population_size + setup.max_iter * setup.population_size;
    assert!(
        total_evals <= 2 * 55,
        "total evals {} must not exceed 2 × maxeval (={})",
        total_evals,
        2 * 55
    );
}

#[test]
fn setup_de_common_honours_maxeval_equal_to_popsize() {
    // Review edge case: maxeval == pop_size. Previously `computed.max(1)`
    // ran 1 generation × pop_size evals + pop_size seed = 2 × budget.
    let lower_bounds = vec![-1.0, -1.0];
    let upper_bounds = vec![1.0, 1.0];
    let setup = setup_de_common(
        &lower_bounds,
        &upper_bounds,
        test_objective_data(),
        20,
        20,
        true,
    );
    assert_eq!(setup.max_iter, 1);
}

#[test]
fn setup_de_common_respects_large_maxeval() {
    let lower_bounds = vec![-1.0, -1.0, -1.0];
    let upper_bounds = vec![1.0, 1.0, 1.0];
    let setup = setup_de_common(
        &lower_bounds,
        &upper_bounds,
        test_objective_data(),
        20,
        1_000_000,
        true,
    );

    // With large maxeval, computed generations should exceed MIN_DE_GENERATIONS
    assert!(setup.max_iter >= MIN_DE_GENERATIONS);
    // Check actual generation count: (1_000_000 - pop_size) / pop_size
    let expected = (1_000_000 - setup.population_size) / setup.population_size;
    assert_eq!(setup.max_iter, expected);
}

#[test]
fn explicit_initial_candidate_rejects_invalid_shape_values_and_bounds() {
    let mut args = crate::OptimizationConfig::speaker_defaults();
    args.num_filters = 1;
    let mut params = crate::OptimParams::from(&args);
    params.algo = "autoeq:de".to_string();
    let lower = vec![1.0, 0.5, -6.0];
    let upper = vec![4.0, 8.0, 6.0];
    let objective = test_objective_data();

    for (candidate, expected) in [
        (vec![2.0], "dimensions"),
        (vec![2.0, f64::NAN, 0.0], "not finite"),
        (vec![2.0, 1.0, 7.0], "outside bounds"),
    ] {
        let mut x = vec![2.0, 1.0, 0.0];
        let result = super::optimize_filters_autoeq_with_callback_and_initial(
            &mut x,
            &lower,
            &upper,
            objective.clone(),
            "autoeq:de",
            &params,
            Some(&candidate),
            Box::new(|_| crate::de::CallbackAction::Continue),
        );
        let error = result.expect_err("invalid explicit warm-start candidate must fail");
        assert!(error.0.contains(expected), "unexpected error: {}", error.0);
    }
}

#[test]
fn registered_de_route_returns_report_for_the_final_selected_vector() {
    let mut args = crate::OptimizationConfig::speaker_defaults();
    args.num_filters = 1;
    let mut params = crate::OptimParams::from(&args);
    params.algo = "autoeq:de".to_string();
    params.maxeval = 1_000;
    params.seed = Some(4);
    let lower = [1.0, 0.5, -6.0];
    let upper = [4.0, 8.0, 6.0];
    let mut selected = [2.0, 1.0, 0.0];
    let (result, report) = super::super::optimize_filters_with_de_completion(
        &mut selected,
        &lower,
        &upper,
        test_objective_data(),
        &params,
    );
    let report = report.expect("registered AutoEQ DE must retain its typed report");
    assert!(result.is_ok(), "registered DE route failed: {result:?}");
    assert!(report.generations <= report.generation_limit);
    assert!(report.evaluations > 0 && report.evaluations <= params.maxeval);
    assert!(selected.iter().all(|value| value.is_finite()));
    assert!(
        selected
            .iter()
            .zip(lower)
            .zip(upper)
            .all(|((&value, low), high)| { value >= low && value <= high })
    );
}

use super::optimize::epa_progress_input_spl;
use crate::Curve;

#[test]
fn epa_progress_uses_unmasked_input_curve() {
    let frequencies = array![100.0, 1_000.0];
    let input = Curve {
        freq: frequencies.clone(),
        spl: array![81.0, 73.0],
        ..Curve::default()
    };
    let objective = ObjectiveDataBuilder::speaker_flat(
        frequencies.clone(),
        array![0.0, 0.0],
        array![0.0, 0.0],
        48_000.0,
        PeqModel::Pk,
    )
    .input_curve(input)
    .min_db(-12.0)
    .max_db(12.0)
    .freq_range(20.0, 20_000.0)
    .build()
    .expect("objective");

    assert_eq!(
        epa_progress_input_spl(&objective, &frequencies),
        Some(vec![81.0, 73.0])
    );
}

#[test]
fn epa_progress_skips_when_only_weighted_deviation_is_available() {
    let frequencies = array![100.0, 1_000.0];
    let objective = ObjectiveDataBuilder::speaker_flat(
        frequencies.clone(),
        array![0.0, 0.0],
        array![1.0, -1.0],
        48_000.0,
        PeqModel::Pk,
    )
    .min_db(-12.0)
    .max_db(12.0)
    .freq_range(20.0, 20_000.0)
    .build()
    .expect("objective");

    assert_eq!(epa_progress_input_spl(&objective, &frequencies), None);
}

#[test]
fn with_completion_seeds_exact_optimum_without_starving_smart_init() {
    let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 64);
    let exact_x = [1_000.0_f64.log10(), 2.0, 6.0];
    let deviation = crate::x2peq::x2spl(&freqs, &exact_x, 48_000.0, PeqModel::Pk);
    let objective = ObjectiveDataBuilder::speaker_flat(
        freqs.clone(),
        Array1::zeros(freqs.len()),
        deviation,
        48_000.0,
        PeqModel::Pk,
    )
    .max_db(8.0)
    .min_db(0.0)
    .freq_range(20.0, 20_000.0)
    .smoothing(false, 2)
    .build()
    .expect("valid objective");

    let mut params = crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
    params.num_filters = 1;
    params.maxeval = 40;
    params.population = 4;
    params.de_seed_quota = 1;
    params.seed = Some(7);
    params.quiet = true;
    params.no_parallel = true;
    let lower = [20.0_f64.log10(), 0.5, -8.0];
    let upper = [20_000.0_f64.log10(), 10.0, 8.0];

    let mut x1 = exact_x;
    let (res1, comp1) = super::optimize::optimize_filters_autoeq_with_completion(
        &mut x1,
        &lower,
        &upper,
        objective.clone(),
        "autoeq:de",
        &params,
    );
    let (_, loss1) = res1.expect("with_completion should succeed");
    assert!(
        loss1 < 1e-10,
        "exact optimum must seed x0/population, got {loss1}"
    );
    let comp1 = comp1.expect("completion summary");
    assert!(
        comp1.initial_seed_count >= 1,
        "SmartInit diversity must enter the population alongside x0 when de_seed_quota=1, got {}",
        comp1.initial_seed_count
    );

    let mut x2 = exact_x;
    let seen_initial_best = std::sync::Arc::new(std::sync::Mutex::new(None::<f64>));
    let seen_clone = std::sync::Arc::clone(&seen_initial_best);
    let (res2, comp2) = super::optimize::optimize_filters_autoeq_with_callback_and_completion(
        &mut x2,
        &lower,
        &upper,
        objective,
        "autoeq:de",
        &params,
        Box::new(move |im| {
            let mut slot = seen_clone.lock().unwrap();
            if slot.is_none() {
                *slot = Some(im.fun);
            }
            crate::de::CallbackAction::Continue
        }),
    );
    let (_, loss2) = res2.expect("with_callback_and_completion should succeed");
    assert!(
        loss2 < 1e-10,
        "callback path must seed exact optimum, got {loss2}"
    );
    let first_fun = seen_initial_best.lock().unwrap().expect("callback invoked");
    assert!(
        first_fun < 1e-10,
        "exact optimum should already be best at first callback, got {first_fun}"
    );
    let comp2 = comp2.expect("completion summary");
    assert!(
        comp2.initial_seed_count >= 1,
        "SmartInit diversity must enter the population alongside x0 in callback path, got {}",
        comp2.initial_seed_count
    );
}

#[test]
fn with_completion_falls_back_cleanly_on_composite_envelope_violation() {
    let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 64);
    let n = freqs.len();
    let objective = ObjectiveDataBuilder::speaker_flat(
        freqs,
        Array1::zeros(n),
        Array1::from_elem(n, 2.0),
        48_000.0,
        PeqModel::Pk,
    )
    .max_db(12.0)
    .min_db(0.0)
    .freq_range(20.0, 20_000.0)
    .max_boost_envelope(vec![(20.0, 6.0), (20_000.0, 6.0)])
    .smoothing(false, 2)
    .build()
    .expect("valid objective");

    let mut params = crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
    params.num_filters = 2;
    params.maxeval = 100;
    params.population = 4;
    params.seed = Some(11);
    params.quiet = true;
    params.no_parallel = true;
    let lower = [20.0_f64.log10(), 0.5, -6.0, 20.0_f64.log10(), 0.5, -6.0];
    let upper = [
        20_000.0_f64.log10(),
        10.0,
        6.0,
        20_000.0_f64.log10(),
        10.0,
        6.0,
    ];

    // Two stacked +5 dB filters are each inside [-6, 6] bounds, but their
    // +10 dB composite sum violates the +6 dB composite boost envelope.
    let breaching = [1_000.0_f64.log10(), 1.0, 5.0, 1_000.0_f64.log10(), 1.0, 5.0];
    let mut x1 = breaching;
    let (res1, _) = super::optimize::optimize_filters_autoeq_with_completion(
        &mut x1,
        &lower,
        &upper,
        objective.clone(),
        "autoeq:de",
        &params,
    );
    assert!(
        res1.is_ok(),
        "in-bounds composite breach must fall back to None instead of aborting DE: {res1:?}"
    );

    let mut x2 = breaching;
    let (res2, _) = super::optimize::optimize_filters_autoeq_with_callback_and_completion(
        &mut x2,
        &lower,
        &upper,
        objective,
        "autoeq:de",
        &params,
        Box::new(|_| crate::de::CallbackAction::Continue),
    );
    assert!(
        res2.is_ok(),
        "callback path must also fall back cleanly on composite breach: {res2:?}"
    );
}

#[test]
fn with_completion_falls_back_cleanly_on_nan_and_out_of_bounds_x() {
    let mut params = crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
    params.num_filters = 1;
    params.maxeval = 30;
    params.population = 4;
    params.seed = Some(5);
    params.quiet = true;
    params.no_parallel = true;
    let lower = [1.3, 0.3, -6.0];
    let upper = [4.3, 10.0, 6.0];

    for bad_x in [[2.7, f64::NAN, 0.0], [2.7, 1.0, 99.0]] {
        let mut x1 = bad_x;
        let (res1, _) = super::optimize::optimize_filters_autoeq_with_completion(
            &mut x1,
            &lower,
            &upper,
            test_objective_data(),
            "autoeq:de",
            &params,
        );
        assert!(
            res1.is_ok(),
            "bad x {bad_x:?} must fall back cleanly: {res1:?}"
        );

        let mut x2 = bad_x;
        let (res2, _) = super::optimize::optimize_filters_autoeq_with_callback_and_completion(
            &mut x2,
            &lower,
            &upper,
            test_objective_data(),
            "autoeq:de",
            &params,
            Box::new(|_| crate::de::CallbackAction::Continue),
        );
        assert!(
            res2.is_ok(),
            "callback path bad x {bad_x:?} must fall back cleanly: {res2:?}"
        );
    }
}

#[test]
fn with_completion_rejects_empty_or_mismatched_dimensions_without_panicking() {
    let mut params = crate::OptimParams::from(&crate::OptimizationConfig::speaker_defaults());
    params.num_filters = 1;
    params.maxeval = 30;
    params.population = 4;
    params.seed = Some(5);
    params.quiet = true;
    params.no_parallel = true;
    let lower = [1.3, 0.3, -6.0];
    let upper = [4.3, 10.0, 6.0];

    // x.is_empty(), x.len() < bounds.len(), x.len() > bounds.len(), and mismatched lower/upper
    let cases: Vec<(Vec<f64>, &[f64], &[f64])> = vec![
        (vec![], &lower, &upper),
        (vec![2.7, 1.0], &lower, &upper),
        (vec![2.7, 1.0, 0.0, 3.0], &lower, &upper),
        (vec![2.7, 1.0, 0.0], &lower[..2], &upper),
        (vec![2.7, 1.0, 0.0], &lower, &upper[..2]),
        (vec![], &[], &[]),
    ];

    for (init_x, lo, hi) in cases {
        let mut x1 = init_x.clone();
        let (res1, comp1) = super::optimize::optimize_filters_autoeq_with_completion(
            &mut x1,
            lo,
            hi,
            test_objective_data(),
            "autoeq:de",
            &params,
        );
        let err1 = res1.expect_err("mismatched/empty dimensions must return Err");
        assert!(
            err1.1.is_infinite(),
            "expected +inf error value, got {err1:?}"
        );
        assert!(comp1.is_none());

        let mut x2 = init_x;
        let (res2, comp2) = super::optimize::optimize_filters_autoeq_with_callback_and_completion(
            &mut x2,
            lo,
            hi,
            test_objective_data(),
            "autoeq:de",
            &params,
            Box::new(|_| crate::de::CallbackAction::Continue),
        );
        let err2 = res2.expect_err("callback path mismatched/empty dimensions must return Err");
        assert!(
            err2.1.is_infinite(),
            "expected +inf error value, got {err2:?}"
        );
        assert!(comp2.is_none());
    }
}
