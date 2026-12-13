//! Wolfram cross-check: HRIR impulse-response resampling gain, linear-phase route crossover,
//! multi-wrap shortest-arc complex interpolation, and IR DC polarity preservation (RE01).
//!
//! Oracle: `wolfram/re28_hrir_crossover_phase.wls`.

use autoeq_core::Curve;
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms_with_transfer;
use roomeq_engine::analysis::virtual_binaural::resample_linear;
use roomeq_engine::home_cinema::{
    BassManagementRoute, crossover_filters_for_headroom, route_crossover_response,
};
use roomeq_engine::phase_alignment::interpolate_curve_complex;

const CASE: &str = "re28_hrir_crossover_phase";
const CASE_ID: &str = "autoeq-qa.re28-hrir-crossover-phase.v1";
const TOL: f64 = 1e-6;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

#[test]
fn wolfram_re28_hrir_crossover_phase() {
    let ref_json = require_reference(CASE, "re28_hrir_crossover_phase.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let fs = ref_json["sample_rate_hz"].as_f64().unwrap();

    // --- (a) HRIR impulse-response resampling preserves DC gain (src_sr / dst_sr) ---
    let dirac48 = vec_f64(&ref_json["dirac_48k"]);
    let want_48_96 = vec_f64(&ref_json["hrir_48_to_96"]);
    let got_48_96 = resample_linear(&dirac48, 48_000.0, 96_000.0);
    assert_eq!(got_48_96.len(), want_48_96.len());
    for (i, (&got, &want)) in got_48_96.iter().zip(want_48_96.iter()).enumerate() {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: hrir_48_to_96[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
        );
        max_err = max_err.max(err);
    }
    let dc_48_96: f64 = got_48_96.iter().sum();
    let want_dc_48_96 = ref_json["dc_gain_48_to_96"].as_f64().unwrap();
    let dc_err1 = (dc_48_96 - want_dc_48_96).abs();
    assert!(
        dc_err1 <= TOL,
        "{CASE}: dc_gain_48_to_96: rust={dc_48_96:.12e} expected={want_dc_48_96:.12e}"
    );
    max_err = max_err.max(dc_err1);

    let dirac96 = vec_f64(&ref_json["dirac_96k"]);
    let want_96_48 = vec_f64(&ref_json["hrir_96_to_48"]);
    let got_96_48 = resample_linear(&dirac96, 96_000.0, 48_000.0);
    assert_eq!(got_96_48.len(), want_96_48.len());
    for (i, (&got, &want)) in got_96_48.iter().zip(want_96_48.iter()).enumerate() {
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: hrir_96_to_48[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
        );
        max_err = max_err.max(err);
    }

    // --- (b) Linear-phase FIR crossover in route_crossover_response ---
    assert!(
        crossover_filters_for_headroom("linear_phase", 80.0, true, fs).is_empty(),
        "{CASE}: crossover_filters_for_headroom('linear_phase') must return empty Vec so FirCrossover branch runs"
    );
    let route = BassManagementRoute {
        group_id: None,
        source_channel: "L".to_string(),
        source_index: 0,
        destination: "Sub".to_string(),
        destination_index: 1,
        pre_chain_channel: None,
        post_chain_channel: None,
        route_kind: "redirected_bass_lowpass_to_sub".to_string(),
        crossover_type: "linear_phase".to_string(),
        high_pass_hz: None,
        low_pass_hz: Some(80.0),
        gain_db: 0.0,
        gain_linear: 1.0,
        matrix_gain: 1.0,
        delay_ms: 0.0,
        polarity_inverted: false,
    };
    let h_lp = route_crossover_response(&route, 80.0, fs).expect("FIR crossover response");
    let want_phase = ref_json["fir_lp_80hz_phase_rad"].as_f64().unwrap();
    let got_phase = h_lp.arg();
    let ph_err = (got_phase - want_phase).abs();
    assert!(
        ph_err <= TOL,
        "{CASE}: linear_phase route phase at 80 Hz: rust={got_phase:.12e} rad expected={want_phase:.12e} rad"
    );
    max_err = max_err.max(ph_err);

    // --- (c) Multi-wrap shortest-arc complex interpolation (-600 deg step) ---
    let curve = Curve {
        freq: Array1::from_vec(vec![40.0, 160.0]),
        spl: Array1::from_vec(vec![80.0, 80.0]),
        phase: Some(Array1::from_vec(vec![0.0, -600.0])),
        ..Default::default()
    };
    let interp = interpolate_curve_complex(&curve, &Array1::from_vec(vec![80.0])).unwrap();
    let want_z_pair = vec_f64(&ref_json["interp_z_re_im"]);
    let want_z = Complex64::new(want_z_pair[0], want_z_pair[1]);
    let z_err = (interp[0] - want_z).norm() / want_z.norm();
    assert!(
        z_err <= TOL,
        "{CASE}: interpolate_curve_complex(-600 deg): rust={:?} expected={:?} rel_err={z_err:.3e}",
        interp[0],
        want_z
    );
    max_err = max_err.max(z_err);

    // --- (d) Polarity-inverted unit impulse preserves DC sign (no .re.abs()) ---
    let inv_curve = Curve {
        freq: Array1::from_vec(vec![1.0, fs * 0.5]),
        spl: Array1::from_vec(vec![0.0, 0.0]),
        phase: Some(Array1::from_vec(vec![180.0, 180.0])),
        ..Default::default()
    };
    let (pre_ir, _post_ir) =
        compute_channel_ir_waveforms_with_transfer(&inv_curve, fs, |freqs| {
            Some(vec![Complex64::new(1.0, 0.0); freqs.len()])
        })
        .expect("IR waveform");
    let want_ir = vec_f64(&ref_json["inverted_ir_first_four"]);
    for (i, &want) in want_ir.iter().enumerate() {
        let got = pre_ir.amplitude[i];
        let err = (got - want).abs();
        assert!(
            err <= TOL,
            "{CASE}: inverted_ir[{i}]: rust={got:.12e} expected={want:.12e} abs_err={err:.3e}"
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
