//! Wolfram cross-check: affine clock-warping pull resample + degenerate-variance RMS residual (M03).
//!
//! Oracle: `wolfram/m05_clock_warp_rms.wls`.
//! Verifies:
//! 1. `apply_clock_correction` pulls from forward device time `t_obs = t_ref*(1+drift) + offset`
//!    (recovering the true signal instead of doubling offset and drift).
//! 2. `fit_clock_markers` computes `sqrt(mean(r_i^2))` even when `var == 0` (coincident reference times).

use autoeq_measurements::{
    ClockCorrectionMethod, ReferenceMarker, apply_clock_correction, fit_clock_markers,
};
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};

const CASE: &str = "m05_clock_warp_rms";
const CASE_ID: &str = "autoeq-qa.m05-clock-warp-rms.v1";
const TOL: f64 = 1e-9;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_m05_clock_warp_rms() {
    let ref_json = require_reference(CASE, "m05_clock_warp_rms.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let fs = ref_json["sample_rate_hz"].as_f64().unwrap();
    let m_ref = vec_f64(&ref_json["markers_ref_s"]);
    let m_obs = vec_f64(&ref_json["markers_obs_s"]);
    let markers: Vec<ReferenceMarker> = m_ref
        .iter()
        .zip(m_obs.iter())
        .map(|(&r, &o)| ReferenceMarker {
            reference_time_s: r,
            observed_time_s: o,
        })
        .collect();
    let fit = fit_clock_markers(&markers).unwrap();

    // (a1) Combined offset + drift pull resampling
    let ramp_obs = vec_f64(&ref_json["ramp_obs"]);
    let ramp_want = vec_f64(&ref_json["ramp_corrected"]);
    let artifact = apply_clock_correction(
        &ramp_obs,
        fs,
        &fit,
        ClockCorrectionMethod::LinearResample,
    )
    .unwrap();
    for (i, (&got, &want)) in artifact
        .corrected_samples
        .iter()
        .zip(ramp_want.iter())
        .enumerate()
    {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: ramp_corrected[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // (a2) Offset-only pull resampling (rate_ppm = 0, offset = +2 ms)
    let off_fit = fit_clock_markers(&[
        ReferenceMarker {
            reference_time_s: 0.0,
            observed_time_s: 0.002,
        },
        ReferenceMarker {
            reference_time_s: 0.010,
            observed_time_s: 0.012,
        },
    ])
    .unwrap();
    let off_obs = vec_f64(&ref_json["offset_only_obs"]);
    let off_want = vec_f64(&ref_json["offset_only_corrected"]);
    let off_artifact = apply_clock_correction(
        &off_obs,
        fs,
        &off_fit,
        ClockCorrectionMethod::LinearResample,
    )
    .unwrap();
    for (i, (&got, &want)) in off_artifact
        .corrected_samples
        .iter()
        .zip(off_want.iter())
        .enumerate()
    {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: offset_only_corrected[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // (b) Coincident reference times (var == 0) must still compute non-zero RMS residual
    let c_ref = vec_f64(&ref_json["coinc_ref_s"]);
    let c_obs = vec_f64(&ref_json["coinc_obs_s"]);
    let c_markers: Vec<ReferenceMarker> = c_ref
        .iter()
        .zip(c_obs.iter())
        .map(|(&r, &o)| ReferenceMarker {
            reference_time_s: r,
            observed_time_s: o,
        })
        .collect();
    let c_fit = fit_clock_markers(&c_markers).unwrap();
    let want_rms = ref_json["coinc_rms_residual_s"].as_f64().unwrap();
    let rms_err = (c_fit.rms_residual_s - want_rms).abs();
    assert!(
        rms_err <= TOL,
        "{CASE}: coinc_rms_residual_s: rust={:.12e} expected={want_rms:.12e} abs_err={rms_err:.3e}",
        c_fit.rms_residual_s
    );
    max_err = max_err.max(rms_err);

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
