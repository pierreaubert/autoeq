//! Wolfram cross-check: ANSI/CTA-2034-A ER_DI/SP_DI definitions and smooth LFX on ISO 1/3-octave grid (M01).
//!
//! Oracle: `wolfram/m06_cea2034_di_lfx.wls`.
//! Verifies:
//! 1. `SpinoramaBundleBuilder::build` computes `er_di = LW - ER` and `sp_di = LW - SP` (not ON - ER / ON - SP)
//!    and returns `Err` (never panics) on mismatched lengths.
//! 2. `lfx_smooth` interpolates up to 300 Hz across the [250, 315] Hz ISO 1/3-octave gap instead of
//!    dropping [250, 300] Hz from the survival integral.

use autoeq_core::Curve;
use autoeq_measurements::{SpinoramaBundleBuilder, cea2034::lfx_smooth};
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;

const CASE: &str = "m06_cea2034_di_lfx";
const CASE_ID: &str = "autoeq-qa.m06-cea2034-di-lfx.v1";
const TOL: f64 = 1e-9;

fn arr(v: &serde_json::Value) -> Array1<f64> {
    Array1::from_vec(serde_json::from_value::<Vec<f64>>(v.clone()).unwrap())
}

#[test]
fn wolfram_m06_cea2034_di_lfx() {
    let ref_json = require_reference(CASE, "m06_cea2034_di_lfx.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    // --- (a) ANSI/CTA-2034-A Directivity Indices (relative to Listening Window) ---
    let di_freqs = arr(&ref_json["di_freqs_hz"]);
    let mk = |spl: Array1<f64>| Curve {
        freq: di_freqs.clone(),
        spl,
        ..Default::default()
    };
    let bundle = SpinoramaBundleBuilder::new()
        .on_axis(mk(arr(&ref_json["on_axis_db"])))
        .listening_window(mk(arr(&ref_json["lw_db"])))
        .early_reflections(mk(arr(&ref_json["er_db"])))
        .sound_power(mk(arr(&ref_json["sp_db"])))
        .build()
        .unwrap();

    let want_er_di = arr(&ref_json["er_di_db"]);
    let want_sp_di = arr(&ref_json["sp_di_db"]);
    for i in 0..di_freqs.len() {
        let e_er = (bundle.er_di.spl[i] - want_er_di[i]).abs();
        let e_sp = (bundle.sp_di.spl[i] - want_sp_di[i]).abs();
        assert!(
            e_er <= TOL,
            "{CASE}: er_di[{i}]: rust={:.12e} expected={:.12e} abs_err={e_er:.3e}",
            bundle.er_di.spl[i],
            want_er_di[i]
        );
        assert!(
            e_sp <= TOL,
            "{CASE}: sp_di[{i}]: rust={:.12e} expected={:.12e} abs_err={e_sp:.3e}",
            bundle.sp_di.spl[i],
            want_sp_di[i]
        );
        max_err = max_err.max(e_er).max(e_sp);
    }

    // Mismatched lengths must return Err rather than panicking in compute_pir_from_lw_er_sp.
    let short_curve = Curve {
        freq: Array1::from_vec(vec![100.0, 1000.0]),
        spl: Array1::from_vec(vec![80.0, 80.0]),
        ..Default::default()
    };
    assert!(
        SpinoramaBundleBuilder::new()
            .on_axis(mk(arr(&ref_json["on_axis_db"])))
            .listening_window(mk(arr(&ref_json["lw_db"])))
            .early_reflections(short_curve)
            .sound_power(mk(arr(&ref_json["sp_db"])))
            .build()
            .is_err(),
        "{CASE}: mismatched lengths must return Err, not panic"
    );

    // --- (b) Smooth LFX on ISO 1/3-octave grid (250 Hz -> 315 Hz bracketing 300 Hz) ---
    let iso_freqs = arr(&ref_json["iso_freqs_hz"]);
    let iso_lw = arr(&ref_json["iso_lw_db"]);
    for (label, sp_key, want_key) in [
        ("lfx_high", "iso_sp_high_db", "lfx_high_log10"),
        ("lfx_flat", "iso_sp_flat_db", "lfx_flat_log10"),
        ("lfx_roll", "iso_sp_roll_db", "lfx_roll_log10"),
    ] {
        let got = lfx_smooth(&iso_freqs, &iso_lw, &arr(&ref_json[sp_key]));
        let want = ref_json[want_key].as_f64().unwrap();
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: {label}: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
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
