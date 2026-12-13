//! Wolfram cross-check: exact KKT optimality and Parseval scaling of `solve_fir_admm` (O07).
//!
//! Oracle: `wolfram/o15_fir_admm_kkt.wls` (exact normal-equation LinearSolve).
//! Verifies:
//! 1. Non-uniform frequency weights with `num_taps < n_fft` converge to the exact
//!    rho-independent least-squares optimum (proves tail dual variable `u[num_taps..n_fft]`).
//! 2. `energy_reg` uses the Parseval `1 / n_fft` scaling so `mu ||h||_2^2` is not
//!    inflated by `n_fft`.

use autoeq_optim::optim::fir_admm::{FirAdmmConfig, solve_fir_admm};
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use num_complex::Complex64;

const CASE: &str = "o15_fir_admm_kkt";
const CASE_ID: &str = "autoeq-qa.o15-fir-admm-kkt.v1";
const TOL: f64 = 1e-4;

fn parse_complex_vec(v: &serde_json::Value) -> Vec<Complex64> {
    let pairs: Vec<[f64; 2]> = serde_json::from_value(v.clone()).unwrap();
    pairs
        .into_iter()
        .map(|[re, im]| Complex64::new(re, im))
        .collect()
}

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_o15_fir_admm_kkt() {
    let ref_json = require_reference(CASE, "o15_fir_admm_kkt.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    // Case A: L=1, N=4, non-uniform weights w=[100,1,100], mu=0 -> exact h* = [1/101]
    // Test across two distinct rho values to verify rho-independence.
    let target_a = parse_complex_vec(&ref_json["case_a_target_re_im"]);
    let weights_a = vec_f64(&ref_json["case_a_weights"]);
    let h_opt_a = vec_f64(&ref_json["case_a_h_opt"]);
    let max_mag_a = vec![f64::INFINITY; target_a.len()];
    for rho in [1.0, 20.0] {
        let got = solve_fir_admm(
            &target_a,
            &weights_a,
            &max_mag_a,
            &FirAdmmConfig {
                num_taps: 1,
                main_tap_index: 0,
                sample_rate: 48_000.0,
                rho,
                energy_reg: 0.0,
                max_iter: 400,
            },
        );
        let err = (got[0] - h_opt_a[0]).abs();
        assert!(
            err <= TOL,
            "{CASE}: case_a (rho={rho}): rust={:.12e} expected={:.12e} abs_err={err:.3e}",
            got[0],
            h_opt_a[0]
        );
        max_err = max_err.max(err);
    }

    // Case B: L=1, N=4, uniform weights w=[1,1,1], mu=1.0 -> exact h* = [0.8]
    let target_b = parse_complex_vec(&ref_json["case_b_target_re_im"]);
    let weights_b = vec_f64(&ref_json["case_b_weights"]);
    let h_opt_b = vec_f64(&ref_json["case_b_h_opt"]);
    let max_mag_b = vec![f64::INFINITY; target_b.len()];
    let got_b = solve_fir_admm(
        &target_b,
        &weights_b,
        &max_mag_b,
        &FirAdmmConfig {
            num_taps: 1,
            main_tap_index: 0,
            sample_rate: 48_000.0,
            rho: 1.0,
            energy_reg: 1.0,
            max_iter: 400,
        },
    );
    let err_b = (got_b[0] - h_opt_b[0]).abs();
    assert!(
        err_b <= TOL,
        "{CASE}: case_b (Parseval mu=1): rust={:.12e} expected={:.12e} abs_err={err_b:.3e}",
        got_b[0],
        h_opt_b[0]
    );
    max_err = max_err.max(err_b);

    // Case C: Multi-tap L=4, N=16, complex target, non-uniform weights, mu=0.5
    let target_c = parse_complex_vec(&ref_json["case_c_target_re_im"]);
    let weights_c = vec_f64(&ref_json["case_c_weights"]);
    let h_opt_c = vec_f64(&ref_json["case_c_h_opt"]);
    let max_mag_c = vec![f64::INFINITY; target_c.len()];
    let got_c = solve_fir_admm(
        &target_c,
        &weights_c,
        &max_mag_c,
        &FirAdmmConfig {
            num_taps: 4,
            main_tap_index: 0,
            sample_rate: 48_000.0,
            rho: 5.0,
            energy_reg: 0.5,
            max_iter: 600,
        },
    );
    for (i, (&got, &want)) in got_c.iter().zip(h_opt_c.iter()).enumerate() {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: case_c tap[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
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
