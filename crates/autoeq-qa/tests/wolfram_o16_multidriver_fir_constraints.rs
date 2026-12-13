//! Wolfram cross-check: 3-way linear-phase FIR latency alignment, temperature-warp
//! quadrature consistency, and non-PEQ / NaN constraint guards (O07).
//!
//! Oracle: `wolfram/o16_multidriver_fir_constraints.wls`.

use autoeq_optim::constraints::{SpacingConstraintData, constraint_spacing, viol_spacing_from_xs};
use autoeq_optim::loss::{
    AsymmetricLossConfig, CrossoverType, DriverMeasurement, DriversLossData,
    compute_drivers_combined_response,
};
use autoeq_optim::optim::constraints_install::{
    build_constraint_set, build_crossover_monotonicity_constraint,
};
use autoeq_optim::optim::{ObjectiveData, compute_detailed_fitness, compute_fitness_penalties_ref};
use autoeq_optim::{LossType, PeqModel};
use std::sync::Arc;
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;

const CASE: &str = "o16_multidriver_fir_constraints";
const CASE_ID: &str = "autoeq-qa.o16-multidriver-fir-constraints.v1";
const TOL_DB: f64 = 1e-2;
const TOL_QUAD: f64 = 1e-9;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_o16_multidriver_fir_constraints() {
    let ref_json = require_reference(CASE, "o16_multidriver_fir_constraints.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let xovers = vec_f64(&ref_json["xover_freqs_hz"]);
    let probe_freqs = vec_f64(&ref_json["probe_freqs_hz"]);
    let driver_spl = ref_json["driver_spl_db"].as_f64().unwrap();
    let expected_sum = vec_f64(&ref_json["expected_3way_sum_db"]);

    // --- (a) 3-way LinearPhase FIR crossover latency alignment ---
    let freqs_arr = Array1::from_vec(probe_freqs.clone());
    let flat_spl = Array1::from_elem(probe_freqs.len(), driver_spl);
    let mk_driver = || DriverMeasurement {
        freq: freqs_arr.clone(),
        spl: flat_spl.clone(),
        phase: None,
    };
    let mut drivers_data = DriversLossData::new_ordered(
        vec![mk_driver(), mk_driver(), mk_driver()],
        CrossoverType::LinearPhase,
    );
    drivers_data.freq_grid = freqs_arr.clone();
    let combined = compute_drivers_combined_response(
        &drivers_data,
        &[0.0, 0.0, 0.0],
        &xovers,
        None,
        sr,
    );
    assert_eq!(combined.len(), expected_sum.len());
    for (i, (&got, &want)) in combined.iter().zip(expected_sum.iter()).enumerate() {
        let err = (got - want).abs();
        assert!(
            err <= TOL_DB,
            "{CASE}: 3-way LinearPhase sum[{i}] at {} Hz: rust={got:.6} dB expected={want:.6} dB err={err:.3e}",
            probe_freqs[i]
        );
        max_err = max_err.max(err);
    }

    // --- (b) temperature_warp_epsilon consistency between scalar and detailed fitness ---
    let gl_freqs = Array1::from_vec(vec_f64(&ref_json["gl_freqs_hz"]));
    let gl_fc = ref_json["gl_fc_hz"].as_f64().unwrap();
    let gl_q = ref_json["gl_q"].as_f64().unwrap();
    let gl_gain = ref_json["gl_gain_db"].as_f64().unwrap();
    let gl_eps = ref_json["gl_eps"].as_f64().unwrap();
    let gl_dev = Array1::from_vec(vec_f64(&ref_json["gl_dev_db"]));
    let x = [gl_fc.log10(), gl_q, gl_gain];
    let mut obj = ObjectiveData {
        prepared: Default::default(),
        freqs: Arc::new(gl_freqs.clone()),
        target: Arc::new(Array1::zeros(gl_freqs.len())),
        deviation: Arc::new(gl_dev),
        srate: sr,
        min_spacing_oct: 0.0,
        spacing_weight: 0.0,
        max_db: 12.0,
        min_db: 0.0,
        min_freq: 20.0,
        max_freq: 20_000.0,
        peq_model: PeqModel::Pk,
        loss_type: LossType::SpeakerFlat,
        objective: None,
        speaker_score_data: None,
        headphone_score_data: None,
        input_curve: None,
        drivers_data: None,
        fixed_crossover_freqs: None,
        penalty_w_ceiling: 0.0,
        penalty_w_spacing: 0.0,
        penalty_w_mingain: 0.0,
        integrality: None,
        multi_objective: None,
        smooth: false,
        smooth_n: 3,
        max_boost_envelope: None,
        min_cut_envelope: None,
        epa_config: None,
        temporal_masking_modes: Vec::new(),
        detected_problems: Vec::new(),
        mode_proximity_evidence: Vec::new(),
        per_bin_weights: None,
        null_suppression: None,
        asymmetric_loss_config: AsymmetricLossConfig::default(),
        smoothness_penalty: None,
        q_rail_penalty: None,
        peak_resolution_guard: None,
        captured_loss_perturbation_bound: None,
        epa_flatness_regression_weight: 0.0,
        audibility_deadband: None,
        seat_regression_hinge: None,
        temperature_warp_epsilon: Some(gl_eps),
    };
    let scalar_fit = compute_fitness_penalties_ref(&x, &obj);
    let detailed = compute_detailed_fitness(&x, &obj);
    assert!(
        scalar_fit > 1e-3,
        "{CASE}: expected non-zero temperature-warp loss, got {scalar_fit}"
    );
    let quad_err = (detailed.scalar_fitness - scalar_fit).abs();
    assert!(
        quad_err <= TOL_QUAD,
        "{CASE}: compute_detailed_fitness ({:.12e}) != compute_fitness_penalties_ref ({:.12e}) with temperature_warp_epsilon={gl_eps}",
        detailed.scalar_fitness,
        scalar_fit
    );
    max_err = max_err.max(quad_err);

    // --- (c) Non-PEQ layout constraint guard + fixed-crossover monotonicity guard ---
    obj.loss_type = LossType::MultiSubFlat;
    obj.max_db = 6.0;
    obj.min_db = 0.5;
    obj.min_spacing_oct = 0.25;
    assert!(
        build_constraint_set(&obj).is_empty(),
        "{CASE}: MultiSubFlat must not install PEQ ceiling/min_gain/spacing constraints"
    );

    obj.loss_type = LossType::DriversFlat;
    obj.drivers_data = Some(drivers_data);
    obj.fixed_crossover_freqs = Some(xovers);
    assert!(
        build_constraint_set(&obj).is_empty(),
        "{CASE}: DriversFlat must not install PEQ constraints"
    );
    assert!(
        build_crossover_monotonicity_constraint(&obj).is_none(),
        "{CASE}: DriversFlat with fixed_crossover_freqs must not install monotonicity constraint"
    );

    // --- (d) NaN filter frequency must be infeasible (+Inf), never 0.0 ---
    let nan_xs = [f64::NAN, 1.0, 3.0, 2.0, 1.0, 3.0];
    let v_nan = viol_spacing_from_xs(&nan_xs, PeqModel::Pk, 0.5);
    assert!(
        v_nan.is_infinite() && v_nan > 0.0,
        "{CASE}: viol_spacing_from_xs on NaN must return +Inf, got {v_nan}"
    );
    let c_nan = constraint_spacing(
        &nan_xs,
        None,
        &SpacingConstraintData {
            min_spacing_oct: 0.5,
            peq_model: PeqModel::Pk,
        },
    );
    assert!(
        c_nan.is_infinite() && c_nan > 0.0,
        "{CASE}: constraint_spacing on NaN must return +Inf, got {c_nan}"
    );

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        max_rel_error: 0.0,
        max_abs_error: max_err,
        tolerance: TOL_DB,
        tolerance_kind: "abs".to_string(),
        provenance: provenance(),
    });
}
