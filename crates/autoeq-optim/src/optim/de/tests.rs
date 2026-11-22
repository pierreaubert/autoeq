use super::super::{ObjectiveData, ObjectiveDataBuilder};
use super::misc::MIN_DE_GENERATIONS;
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
