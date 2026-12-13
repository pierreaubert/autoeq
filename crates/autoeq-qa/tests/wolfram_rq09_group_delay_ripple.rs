//! Wolfram cross-check: `group_delay_ripple_rms_ms` via `evaluate_acoustic_quality` (RQ05).
//!
//! Oracle: `wolfram/rq09_group_delay_ripple.wls`.
//! Verifies that evaluating group-delay ripple on a pure delay (both wrapped across +/-180 deg
//! and unwrapped) across mismatched pre/post frequency grids yields 0.0 ms ripple (not multi-ms
//! log-frequency / branch-cut interpolation artifacts), while accurately measuring non-zero
//! 1st-order allpass dispersion.

use autoeq_core::Curve;
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;
use roomeq_model::quality::{
    QualityEvaluationConfig, TemporalQualityEvidence, evaluate_acoustic_quality,
};

const CASE: &str = "rq09_group_delay_ripple";
const CASE_ID: &str = "autoeq-qa.rq09-group-delay-ripple.v1";
const TOL: f64 = 1e-9;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

fn curve_with_phase(freqs: Vec<f64>, phase: Vec<f64>) -> Curve {
    let n = freqs.len();
    Curve {
        freq: Array1::from_vec(freqs),
        spl: Array1::from_elem(n, 80.0),
        phase: Some(Array1::from_vec(phase)),
        ..Default::default()
    }
}

#[test]
fn wolfram_rq09_group_delay_ripple() {
    let ref_json = require_reference(CASE, "rq09_group_delay_ripple.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    // --- Case A: Wrapped pure 1.0 ms delay crossing +/-180 deg on mismatched grids ---
    let pre_a_f = vec_f64(&ref_json["case_a_pre_freqs_hz"]);
    let post_a_f = vec_f64(&ref_json["case_a_post_freqs_hz"]);
    let post_a_ph = vec_f64(&ref_json["case_a_post_phase_deg"]);
    let lat_a = ref_json["case_a_bulk_latency_ms"].as_f64().unwrap();
    let want_a = ref_json["case_a_expected_ripple_ms"].as_f64().unwrap();
    let pre_a = curve_with_phase(pre_a_f.clone(), vec![0.0; pre_a_f.len()]);
    let post_a = curve_with_phase(post_a_f, post_a_ph);
    let cfg_a = QualityEvaluationConfig {
        min_freq_hz: 400.0,
        max_freq_hz: 600.0,
        schroeder_hz: None,
        normalize_level: false,
    };
    let temp_a = TemporalQualityEvidence {
        latency_ms: Some(lat_a),
        ..TemporalQualityEvidence::default()
    };
    let sc_a =
        evaluate_acoustic_quality(&[pre_a], &[post_a], &[], &[], None, cfg_a, temp_a).unwrap();
    let got_a = sc_a
        .induced_group_delay_rms_ms
        .expect("{CASE}: case_a must assess induced_group_delay_rms_ms");
    let err_a = (got_a - want_a).abs();
    assert!(
        err_a <= TOL,
        "{CASE}: wrapped 1 ms pure delay ripple: rust={got_a:.12e} ms expected={want_a:.12e} ms"
    );
    max_err = max_err.max(err_a);

    // --- Case B: Unwrapped pure 10.0 ms delay on mismatched grids (no branch cuts) ---
    let pre_b_f = vec_f64(&ref_json["case_b_pre_freqs_hz"]);
    let post_b_f = vec_f64(&ref_json["case_b_post_freqs_hz"]);
    let post_b_ph = vec_f64(&ref_json["case_b_post_phase_deg"]);
    let lat_b = ref_json["case_b_bulk_latency_ms"].as_f64().unwrap();
    let want_b = ref_json["case_b_expected_ripple_ms"].as_f64().unwrap();
    let pre_b = curve_with_phase(pre_b_f.clone(), vec![0.0; pre_b_f.len()]);
    let post_b = curve_with_phase(post_b_f, post_b_ph);
    let cfg_b = QualityEvaluationConfig {
        min_freq_hz: 100.0,
        max_freq_hz: 300.0,
        schroeder_hz: None,
        normalize_level: false,
    };
    let temp_b = TemporalQualityEvidence {
        latency_ms: Some(lat_b),
        ..TemporalQualityEvidence::default()
    };
    let sc_b =
        evaluate_acoustic_quality(&[pre_b], &[post_b], &[], &[], None, cfg_b, temp_b).unwrap();
    let got_b = sc_b
        .induced_group_delay_rms_ms
        .expect("{CASE}: case_b must assess induced_group_delay_rms_ms");
    let err_b = (got_b - want_b).abs();
    assert!(
        err_b <= TOL,
        "{CASE}: unwrapped 10 ms pure delay ripple: rust={got_b:.12e} ms expected={want_b:.12e} ms"
    );
    max_err = max_err.max(err_b);

    // --- Case C: Non-zero 1st-order allpass dispersion ---
    let c_f = vec_f64(&ref_json["case_c_freqs_hz"]);
    let c_ph = vec_f64(&ref_json["case_c_phase_deg"]);
    let want_c = ref_json["case_c_expected_ripple_ms"].as_f64().unwrap();
    let pre_c = curve_with_phase(c_f.clone(), vec![0.0; c_f.len()]);
    let post_c = curve_with_phase(c_f, c_ph);
    let cfg_c = QualityEvaluationConfig {
        min_freq_hz: 200.0,
        max_freq_hz: 1000.0,
        schroeder_hz: None,
        normalize_level: false,
    };
    let temp_c = TemporalQualityEvidence {
        latency_ms: Some(0.0),
        ..TemporalQualityEvidence::default()
    };
    let sc_c =
        evaluate_acoustic_quality(&[pre_c], &[post_c], &[], &[], None, cfg_c, temp_c).unwrap();
    let got_c = sc_c
        .induced_group_delay_rms_ms
        .expect("{CASE}: case_c must assess induced_group_delay_rms_ms");
    let err_c = (got_c - want_c).abs();
    assert!(
        err_c <= TOL,
        "{CASE}: allpass ripple: rust={got_c:.12e} ms expected={want_c:.12e} ms"
    );
    max_err = max_err.max(err_c);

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
