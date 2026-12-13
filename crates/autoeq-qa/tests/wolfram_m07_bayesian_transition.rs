//! Wolfram cross-check: continuous Schroeder-boundary Pass-2 weights in `bayesian_room_residual` (M01).
//!
//! Oracle: `wolfram/m07_bayesian_transition.wls`.
//! Verifies that `bayesian_room_residual` transitions continuously across `[0.8 fs, 1.4 fs]`
//! into `clamp(rho^3 * di_precision, 0, 0.65)` without a step discontinuity at `1.4 * schroeder_hz`.

use autoeq_core::Curve;
use autoeq_measurements::{SpinoramaBundleBuilder, bayesian_room_residual, post_eq_pir_target};
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;

const CASE: &str = "m07_bayesian_transition";
const CASE_ID: &str = "autoeq-qa.m07-bayesian-transition.v1";
const TOL: f64 = 1e-9;

fn arr(v: &serde_json::Value) -> Array1<f64> {
    Array1::from_vec(serde_json::from_value::<Vec<f64>>(v.clone()).unwrap())
}

#[test]
fn wolfram_m07_bayesian_transition() {
    let ref_json = require_reference(CASE, "m07_bayesian_transition.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let fs = ref_json["schroeder_hz"].as_f64().unwrap();
    let freqs = arr(&ref_json["freqs_hz"]);
    let n = freqs.len();

    let mk = |level: f64| Curve {
        freq: freqs.clone(),
        spl: Array1::from_elem(n, level),
        ..Default::default()
    };

    // Case 1: Omnidirectional flat speaker (ON=LW=ER=SP=80 dB -> rho=1, SP_DI=0)
    let omni_bundle = SpinoramaBundleBuilder::new()
        .on_axis(mk(80.0))
        .listening_window(mk(80.0))
        .early_reflections(mk(80.0))
        .sound_power(mk(80.0))
        .build()
        .unwrap();
    let omni_pir = post_eq_pir_target(&omni_bundle, &[]);
    let (_res, omni_w) = bayesian_room_residual(&mk(80.0), &omni_pir, &omni_bundle, fs);
    let want_omni = arr(&ref_json["omni_weights"]);
    for i in 0..n {
        let err = (omni_w[i] - want_omni[i]).abs();
        assert!(
            err <= TOL,
            "{CASE}: omni_weights[{i}] at {} Hz: rust={:.12e} expected={:.12e} abs_err={err:.3e}",
            freqs[i],
            omni_w[i],
            want_omni[i]
        );
        max_err = max_err.max(err);
    }

    // Case 2: Constant-beaming speaker (ON=84, LW=80, ER=77, SP=74 -> rho=1, SP_DI=LW-SP=6 dB)
    let beam_bundle = SpinoramaBundleBuilder::new()
        .on_axis(mk(84.0))
        .listening_window(mk(80.0))
        .early_reflections(mk(77.0))
        .sound_power(mk(74.0))
        .build()
        .unwrap();
    let beam_pir = post_eq_pir_target(&beam_bundle, &[]);
    let (_res2, beam_w) = bayesian_room_residual(&mk(80.0), &beam_pir, &beam_bundle, fs);
    let want_beam = arr(&ref_json["beam_weights"]);
    for i in 0..n {
        let err = (beam_w[i] - want_beam[i]).abs();
        assert!(
            err <= TOL,
            "{CASE}: beam_weights[{i}] at {} Hz: rust={:.12e} expected={:.12e} abs_err={err:.3e}",
            freqs[i],
            beam_w[i],
            want_beam[i]
        );
        max_err = max_err.max(err);
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        max_rel_error: 0.0,
        max_abs_error: max_err,
        tolerance: TOL,
        tolerance_kind: "abs".to_string(),
        provenance: provenance(),
    });
}
