//! Wolfram cross-check: exact analytical FIR group delay without phase-wrap aliasing (RE06).
//!
//! Oracle: `wolfram/re26_fir_group_delay_exact.wls`.
//! Verifies `roomeq_engine::mixed_crossover::fir_bulk_delay_ms` matches exact
//! `Re[sum(n h[n] e^{-j w n}) / sum(h[n] e^{-j w n})] * 1000 / fs` on 16384-tap,
//! 8192-tap, and asymmetric multi-tap FIRs without 2*pi phase-wrapping aliasing.

use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use roomeq_engine::mixed_crossover::fir_bulk_delay_ms;

const CASE: &str = "re26_fir_group_delay_exact";
const CASE_ID: &str = "autoeq-qa.re26-fir-group-delay-exact.v1";
const TOL: f64 = 1e-9;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_re26_fir_group_delay_exact() {
    let ref_json = require_reference(CASE, "re26_fir_group_delay_exact.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let fs = ref_json["sample_rate_hz"].as_f64().unwrap();

    // (a) 16384-tap pure delay at 4000 Hz (exact 170.6666666667 ms)
    let len16 = ref_json["delay16384_len"].as_u64().unwrap() as usize;
    let idx16 = ref_json["delay16384_idx"].as_u64().unwrap() as usize;
    let f16 = ref_json["delay16384_freq_hz"].as_f64().unwrap();
    let want16 = ref_json["delay16384_ms"].as_f64().unwrap();
    let mut h16 = vec![0.0; len16];
    h16[idx16] = 1.0;
    let got16 = fir_bulk_delay_ms(&h16, fs, f16);
    let err16 = (got16 - want16).abs();
    assert!(
        err16 <= TOL,
        "{CASE}: 16384-tap delay at {f16} Hz: rust={got16:.12e} ms expected={want16:.12e} ms abs_err={err16:.3e}"
    );
    max_err = max_err.max(err16);

    // (b) 8192-tap pure delay at 8000 Hz (exact 85.3333333333 ms)
    let len8 = ref_json["delay8192_len"].as_u64().unwrap() as usize;
    let idx8 = ref_json["delay8192_idx"].as_u64().unwrap() as usize;
    let f8 = ref_json["delay8192_freq_hz"].as_f64().unwrap();
    let want8 = ref_json["delay8192_ms"].as_f64().unwrap();
    let mut h8 = vec![0.0; len8];
    h8[idx8] = 1.0;
    let got8 = fir_bulk_delay_ms(&h8, fs, f8);
    let err8 = (got8 - want8).abs();
    assert!(
        err8 <= TOL,
        "{CASE}: 8192-tap delay at {f8} Hz: rust={got8:.12e} ms expected={want8:.12e} ms abs_err={err8:.3e}"
    );
    max_err = max_err.max(err8);

    // (c) Asymmetric 4-tap FIR across 3 frequencies
    let asym = vec_f64(&ref_json["asym_coeffs"]);
    let asym_freqs = vec_f64(&ref_json["asym_freqs_hz"]);
    let asym_want = vec_f64(&ref_json["asym_gd_ms"]);
    for (i, (&f, &want)) in asym_freqs.iter().zip(asym_want.iter()).enumerate() {
        let got = fir_bulk_delay_ms(&asym, fs, f);
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: asym[{i}] at {f} Hz: rust={got:.12e} ms expected={want:.12e} ms abs_err={err:.3e}"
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
