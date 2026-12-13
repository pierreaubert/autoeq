//! Wolfram cross-check: repeat-evidence common_bias symmetry + multi-seat high-confidence advisory (C07).
//!
//! Oracle: `wolfram/c09_evidence_quality.wls`.
//! Verifies:
//! 1. `combine_repeats` computes exact combined spread preserving common bias and symmetrically
//!    rejects mismatched `common_bias` (`None` vs `Some(c)` in BOTH orderings).
//! 2. `assess_multiple_measurement_quality` emits `"high_spatial_variance_high_confidence"` when
//!    high-confidence seats exhibit spatial std dev > 6 dB.

use autoeq_core::Curve;
use autoeq_core::evidence::{
    CalibrationStatus, CaptureKind, CommonReferenceScope, EVIDENCE_ENVELOPE_VERSION, EvidenceBand,
    EvidenceEnvelope, Uncertainty, UncertaintyKind, combine_repeats,
};
use autoeq_core::measurement_quality::assess_multiple_measurement_quality;
use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use ndarray::Array1;

const CASE: &str = "c09_evidence_quality";
const CASE_ID: &str = "autoeq-qa.c09-evidence-quality.v1";
const TOL: f64 = 1e-9;

fn vec_f64(v: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

fn make_envelope(id: &str, spread_db: f64, common_bias_db: Option<f64>) -> EvidenceEnvelope {
    EvidenceEnvelope {
        version: EVIDENCE_ENVELOPE_VERSION.to_string(),
        measurement_id: id.to_string(),
        source_id: Some("src-1".to_string()),
        seat_id: Some("seat-1".to_string()),
        capture: CaptureKind::StationaryIr,
        calibration: CalibrationStatus::Calibrated,
        calibration_id: Some("cal-1".to_string()),
        reference_identity: Some("ref-1".to_string()),
        time_origin_s: Some(0.0),
        common_reference_scope: CommonReferenceScope::Shared,
        bands: vec![EvidenceBand {
            id: "band-1".to_string(),
            low_hz: 100.0,
            high_hz: 1000.0,
            snr_db: Some(40.0),
            coherence: Some(0.95),
            spread: Some(Uncertainty {
                kind: UncertaintyKind::RmsEstimate,
                magnitude_db: spread_db,
            }),
            common_bias: common_bias_db.map(|magnitude_db| Uncertainty {
                kind: UncertaintyKind::RmsEstimate,
                magnitude_db,
            }),
            timing_uncertainty_s: None,
            reasons: Vec::new(),
            references: Vec::new(),
        }],
        curve: None,
    }
}

#[test]
fn wolfram_c09_evidence_quality() {
    let ref_json = require_reference(CASE, "c09_evidence_quality.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    // --- (a) Matched common bias combination ---
    let spreads = vec_f64(&ref_json["repeat_spreads_db"]);
    let common_bias = ref_json["common_bias_db"].as_f64().unwrap();
    let want_combined = ref_json["combined_spread_db"].as_f64().unwrap();
    let repeats: Vec<EvidenceEnvelope> = spreads
        .iter()
        .enumerate()
        .map(|(i, &s)| make_envelope(&format!("rep-{i}"), s, Some(common_bias)))
        .collect();
    let combined = combine_repeats(&repeats, "combined").unwrap();
    let got_spread = combined.bands[0].spread.unwrap().magnitude_db;
    let err = (got_spread - want_combined).abs();
    assert!(
        err <= TOL,
        "{CASE}: combined_spread_db: rust={got_spread:.12e} expected={want_combined:.12e} abs_err={err:.3e}"
    );
    max_err = max_err.max(err);

    // Mismatched common_bias (None vs Some) MUST fail in BOTH orders!
    let env_none = make_envelope("rep-none", 1.0, None);
    let env_some = make_envelope("rep-some", 1.0, Some(common_bias));
    assert!(
        combine_repeats(&[env_some.clone(), env_none.clone()], "order-ba").is_err(),
        "{CASE}: [Some, None] common_bias mismatch must error"
    );
    assert!(
        combine_repeats(&[env_none, env_some], "order-ab").is_err(),
        "{CASE}: [None, Some] common_bias mismatch must also error (must be order-independent)"
    );

    // --- (b) High-confidence multi-seat spatial variance advisory ---
    let freqs = Array1::from_vec(vec_f64(&ref_json["quality_freqs_hz"]));
    let n = freqs.len();
    let mk_seat = |spl: Vec<f64>| Curve {
        freq: freqs.clone(),
        spl: Array1::from_vec(spl),
        coherence: Some(Array1::from_elem(n, 0.95)),
        noise_floor_db: Some(Array1::from_elem(n, 40.0)),
        ..Default::default()
    };
    let s1 = mk_seat(vec_f64(&ref_json["seat1_spl_db"]));
    let s2 = mk_seat(vec_f64(&ref_json["seat2_spl_db"]));
    let report = assess_multiple_measurement_quality(&[s1, s2]);
    let want_std = ref_json["max_spatial_std_db"].as_f64().unwrap();
    assert!(want_std > 6.0);
    assert!(
        report
            .advisories
            .iter()
            .any(|a| a == "high_spatial_variance_high_confidence"),
        "{CASE}: expected 'high_spatial_variance_high_confidence' advisory, got {:?}",
        report.advisories
    );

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
