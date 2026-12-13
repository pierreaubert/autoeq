//! Wolfram cross-check: `propose_correction` FIR delay clamp inside `taps` (RA05).
//!
//! Oracle: `wolfram/re27_excess_phase_window.wls`.
//! Verifies that when `max_added_latency_ms * fs / 1000 > max_taps`, `propose_correction`
//! clamps design delay against `taps` (not internal FFT length `m`), producing a causal
//! unit-magnitude impulse inside `[0, taps)` rather than an all-zero truncated FIR.

use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use roomeq_engine::analysis::excess_phase::{
    CorrectionConfig, ExcessPhaseReport, propose_correction,
};

const CASE: &str = "re27_excess_phase_window";
const CASE_ID: &str = "autoeq-qa.re27-excess-phase-window.v1";
const TOL: f64 = 1e-6;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_re27_excess_phase_window() {
    let ref_json = require_reference(CASE, "re27_excess_phase_window.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let fs = ref_json["sample_rate_hz"].as_f64().unwrap();
    let max_taps = ref_json["max_taps"].as_u64().unwrap() as usize;
    let max_latency_ms = ref_json["max_added_latency_ms"].as_f64().unwrap();
    let freqs = vec_f64(&ref_json["freqs_hz"]);
    let n = freqs.len();

    let report = ExcessPhaseReport {
        bulk_delay_s: 0.0,
        bulk_delay_samples: 0.0,
        valid_fraction: 1.0,
        excess_gd_ms: vec![0.0; n],
        residual_excess_deg: vec![0.0; n],
        min_phase_deg: vec![0.0; n],
        window_sensitivity_max_ms: 0.0,
        uncertain_dips: Vec::new(),
        valid: vec![true; n],
        correction_phase_rad: vec![0.0; n],
        gates_passed: true,
    };
    let cfg = CorrectionConfig {
        max_taps,
        max_added_latency_ms: max_latency_ms,
    };

    let proposal = propose_correction(&report, &freqs, fs, &cfg).unwrap();
    let want_delay = ref_json["expected_delay_samples"].as_u64().unwrap() as usize;
    let want_latency_ms = ref_json["expected_added_latency_ms"].as_f64().unwrap();
    let want_mag_dev = ref_json["expected_max_mag_dev_db"].as_f64().unwrap();
    let want_peak = ref_json["expected_peak_amplitude"].as_f64().unwrap();

    assert_eq!(
        proposal.design_delay_samples, want_delay,
        "{CASE}: design_delay_samples={} must be clamped inside taps={max_taps} (expected {want_delay})",
        proposal.design_delay_samples
    );
    assert!(
        proposal.design_delay_samples < proposal.fir_taps.len(),
        "{CASE}: design_delay_samples must be < fir_taps.len()"
    );

    let peak_err = (proposal.fir_taps[want_delay] - want_peak).abs();
    assert!(
        peak_err <= TOL,
        "{CASE}: fir_taps[{want_delay}]={:.12e} expected={want_peak:.12e}",
        proposal.fir_taps[want_delay]
    );
    max_err = max_err.max(peak_err);

    let lat_err = (proposal.added_latency_ms - want_latency_ms).abs();
    assert!(
        lat_err <= TOL,
        "{CASE}: added_latency_ms={:.12e} expected={want_latency_ms:.12e}",
        proposal.added_latency_ms
    );
    max_err = max_err.max(lat_err);

    let mag_err = (proposal.max_magnitude_deviation_db - want_mag_dev).abs();
    assert!(
        mag_err <= TOL,
        "{CASE}: max_magnitude_deviation_db={:.12e} expected={want_mag_dev:.12e}",
        proposal.max_magnitude_deviation_db
    );
    max_err = max_err.max(mag_err);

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
