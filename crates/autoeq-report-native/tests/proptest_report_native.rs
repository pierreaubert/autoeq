//! Property-based tests for `autoeq-report-native` field verification diffs and loader contracts.

use autoeq_report_native::{
    FieldSeatRecaptureInput, FieldVerificationVerdict, compute_field_verification_diff,
    load_saved_bundle,
};
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn log_freqs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 20.0 * (400.0_f64).powf(i as f64 / (n - 1).max(1) as f64))
        .collect()
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn identical_prediction_and_recapture_yields_zero_rms_and_pass(
        spls in prop::collection::vec(65.0_f64..95.0, 24..=48),
        const_offset in -10.0_f64..10.0,
    ) {
        let freqs = log_freqs(spls.len());
        // Level-matched RMS ignores a pure constant offset between prediction and recapture.
        let recaptured: Vec<f64> = spls.iter().map(|&v| v + const_offset).collect();
        let seat = FieldSeatRecaptureInput {
            seat_id: "primary".into(),
            is_reserved_seat: false,
            freqs_hz: freqs,
            predicted_post_spl_db: spls,
            recaptured_post_spl_db: recaptured,
            pre_eq_spl_db: None,
            target_spl_db: None,
            pre_modal_t30_s: None,
            predicted_post_modal_t30_s: None,
            recaptured_post_modal_t30_s: None,
        };
        let diff = compute_field_verification_diff(&[seat]);
        prop_assert!(diff.primary_lf_rms_db.is_finite() && diff.primary_lf_rms_db < 1e-6);
        prop_assert!(diff.primary_hf_rms_db.is_finite() && diff.primary_hf_rms_db < 1e-6);
        prop_assert_eq!(diff.verdict, FieldVerificationVerdict::Pass);
    }

    #[test]
    fn field_verification_diff_rms_is_nonnegative_and_symmetric(
        pred in prop::collection::vec(65.0_f64..95.0, 32),
        recap in prop::collection::vec(65.0_f64..95.0, 32),
    ) {
        let freqs = log_freqs(32);
        let mk = |a: Vec<f64>, b: Vec<f64>| FieldSeatRecaptureInput {
            seat_id: "seat-0".into(),
            is_reserved_seat: false,
            freqs_hz: freqs.clone(),
            predicted_post_spl_db: a,
            recaptured_post_spl_db: b,
            pre_eq_spl_db: None,
            target_spl_db: None,
            pre_modal_t30_s: None,
            predicted_post_modal_t30_s: None,
            recaptured_post_modal_t30_s: None,
        };
        let d_ab = compute_field_verification_diff(&[mk(pred.clone(), recap.clone())]);
        let d_ba = compute_field_verification_diff(&[mk(recap, pred)]);
        prop_assert!(d_ab.primary_lf_rms_db >= 0.0 && d_ab.primary_hf_rms_db >= 0.0);
        prop_assert!((d_ab.primary_lf_rms_db - d_ba.primary_lf_rms_db).abs() < 1e-9);
        prop_assert!((d_ab.primary_hf_rms_db - d_ba.primary_hf_rms_db).abs() < 1e-9);
    }

    #[test]
    fn load_saved_bundle_rejects_missing_paths(name in "[a-z0-9_]{1,24}") {
        let missing = std::path::PathBuf::from(format!("/nonexistent_report_bundle/{name}"));
        prop_assert!(load_saved_bundle(&missing).is_err());
    }
}
