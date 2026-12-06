
use super::super::metric_scorecard::compare_scorecards;
use super::super::helpers::level_matched_rms_curve_difference_db;
use super::super::run::{compare_cross_mode_band, expected_parity_main_channels};
use super::super::types::MetricScorecard;
use roomeq_model::{ChannelDspChain, Curve, RoomConfig};
use std::collections::HashMap;

pub(super) fn diagnostic_workspace_root() -> anyhow::Result<std::path::PathBuf> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()?;
    anyhow::ensure!(root.join("Cargo.lock").is_file());
    anyhow::ensure!(
        root.join("data_tests/roomeq/measured/5.1.4_genelec/recordings.json")
            .is_file(),
        "workspace root is missing the measured Genelec IIR input"
    );
    Ok(root)
}

pub(super) fn curve_with_slope(slope_db_per_octave: f64) -> Curve {
    let freq = ndarray::arr1(&[100.0, 200.0, 400.0, 500.0]);
    let spl = freq.mapv(|f: f64| slope_db_per_octave * (f / 100.0).log2());
    Curve {
        freq,
        spl,
        phase: None,
        ..Default::default()
    }
}

pub(super) fn channel_chain_with_slopes(
    initial_slope_db_per_octave: f64,
    final_slope_db_per_octave: f64,
    target_slope_db_per_octave: f64,
) -> ChannelDspChain {
    ChannelDspChain {
        physical_correction_target: None,
        channel: "L".to_string(),
        plugins: Vec::new(),
        drivers: None,
        initial_curve: Some((&curve_with_slope(initial_slope_db_per_octave)).into()),
        final_curve: Some((&curve_with_slope(final_slope_db_per_octave)).into()),
        eq_response: None,
        target_curve: Some((&curve_with_slope(target_slope_db_per_octave)).into()),
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: None,
        early_reflections: None,
        t60_octaves: None,
        speech_transmission: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        early_late_curves: None,
    }
}

pub(super) fn empty_room_config() -> RoomConfig {
    RoomConfig {
        version: "test".to_string(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: Default::default(),
        provenance: Default::default(),
        recording_config: None,
        ctc: None,
        reporting: None,
        cea2034_cache: None,
        measured_impulse_responses: Default::default(),
    }
}

pub(super) fn scorecard_with_epa(
    preference: Option<f64>,
    sharpness: Option<f64>,
    roughness: Option<f64>,
) -> MetricScorecard {
    MetricScorecard {
        flat_loss: 1.0,
        peak_residual_db: 1.0,
        max_boost_db: 0.0,
        max_section_gain_db: 0.0,
        replay_bundle: None,
        electrical: None,
        correction_reverted: false,
        epa_preference: preference,
        epa_sharpness: sharpness,
        epa_roughness: roughness,
        group_delay_std_ms: None,
    }
}

#[test]
pub(super) fn scorecard_rejects_missing_candidate_psychoacoustic_metrics() {
    let baseline = scorecard_with_epa(Some(8.0), Some(1.2), Some(0.3));
    let candidate = scorecard_with_epa(None, None, None);
    let checks = compare_scorecards(&baseline, &candidate);

    for metric in ["epa_preference", "sharpness", "roughness"] {
        let check = checks
            .iter()
            .find(|(name, _, _)| *name == metric)
            .unwrap_or_else(|| panic!("missing {metric} QA check"));
        assert!(!check.1, "{metric} omission passed: {}", check.2);
        assert!(check.2.contains("omitted"), "{}", check.2);
    }
}

#[test]
pub(super) fn scorecard_rejects_large_psychoacoustic_regressions() {
    let baseline = scorecard_with_epa(Some(8.0), Some(1.2), Some(0.3));
    let candidate = scorecard_with_epa(Some(4.0), Some(2.5), Some(1.1));
    let checks = compare_scorecards(&baseline, &candidate);

    for metric in ["epa_preference", "sharpness", "roughness"] {
        let check = checks
            .iter()
            .find(|(name, _, _)| *name == metric)
            .unwrap_or_else(|| panic!("missing {metric} QA check"));
        assert!(!check.1, "{metric} regression passed: {}", check.2);
    }
}

#[test]
pub(super) fn strict_cross_mode_parity_refuses_missing_modes_and_declared_channels() {
    let modes = ["IIR", "FIR", "Hybrid", "MixedPhase"];
    let curve = curve_with_slope(0.0);
    let complete = vec![
        ("L".to_string(), vec![Some(curve.clone()); 4]),
        ("R".to_string(), vec![Some(curve.clone()); 4]),
    ];
    let comparison = compare_cross_mode_band(&complete, &modes, 100.0, 500.0);
    assert_eq!(comparison.expected_comparisons, 12);
    assert_eq!(comparison.available_comparisons, 12);
    assert!(comparison.passes(0.0, Some(0.0)));

    // The remaining zero-difference pairs used to pass after this missing
    // mode was silently skipped.
    let mut missing_mode = complete.clone();
    missing_mode[1].1[2] = None;
    let comparison = compare_cross_mode_band(&missing_mode, &modes, 100.0, 500.0);
    assert_eq!(comparison.expected_comparisons, 12);
    assert_eq!(comparison.available_comparisons, 9);
    assert_eq!(comparison.median_rms, 0.0);
    assert!(!comparison.passes(3.0, Some(4.25)));
    assert!(
        comparison
            .unavailable
            .iter()
            .any(|reason| reason.contains("R IIR vs Hybrid"))
    );

    let mut missing_channel = complete;
    missing_channel[1].1.clear();
    let comparison = compare_cross_mode_band(&missing_channel, &modes, 100.0, 500.0);
    assert_eq!(comparison.expected_comparisons, 12);
    assert_eq!(comparison.available_comparisons, 6);
    assert!(!comparison.passes(3.0, Some(4.25)));
    assert!(!compare_cross_mode_band(&[], &modes, 100.0, 500.0).passes(3.0, None));
    assert!(!compare_cross_mode_band(&missing_channel, &["IIR"], 100.0, 500.0).passes(3.0, None));
}

#[test]
pub(super) fn strict_cross_mode_parity_keeps_shape_limits_with_complete_coverage() {
    let curves = vec![(
        "L".to_string(),
        vec![Some(curve_with_slope(0.0)), Some(curve_with_slope(12.0))],
    )];
    let comparison = compare_cross_mode_band(&curves, &["IIR", "FIR"], 100.0, 500.0);
    assert_eq!(
        comparison.available_comparisons,
        comparison.expected_comparisons
    );
    assert!(comparison.unavailable.is_empty());
    assert!(!comparison.passes(3.0, Some(4.25)));
}

#[test]
pub(super) fn cross_mode_rms_refuses_invalid_or_incomplete_evidence_without_panicking() {
    let reference = curve_with_slope(0.0);
    let mut invalid = Vec::new();
    let mut curve = reference.clone();
    curve.spl = ndarray::arr1(&[0.0]);
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.spl[1] = f64::NAN;
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.freq[1] = curve.freq[0];
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.freq[1] = f64::NAN;
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.freq = ndarray::arr1(&[200.0, 300.0, 400.0, 500.0]);
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.freq = ndarray::arr1(&[100.0, 200.0, 300.0, 400.0]);
    invalid.push(curve);
    let mut curve = reference.clone();
    curve.freq = ndarray::arr1(&[100.0, 500.0]);
    curve.spl = ndarray::arr1(&[0.0, 0.0]);
    invalid.push(curve);
    for curve in invalid {
        assert!(level_matched_rms_curve_difference_db(&reference, &curve, 100.0, 500.0).is_none());
        assert!(level_matched_rms_curve_difference_db(&curve, &reference, 100.0, 500.0).is_none());
        let comparisons = compare_cross_mode_band(
            &[("L".to_string(), vec![Some(reference.clone()), Some(curve)])],
            &["IIR", "FIR"],
            100.0,
            500.0,
        );
        assert!(!comparisons.passes(3.0, Some(4.25)));
    }
    for (fmin, fmax) in [
        (f64::NAN, 500.0),
        (100.0, f64::INFINITY),
        (-1.0, 500.0),
        (500.0, 100.0),
    ] {
        assert!(
            level_matched_rms_curve_difference_db(&reference, &reference, fmin, fmax).is_none()
        );
    }
}

#[test]
pub(super) fn cross_mode_expected_channels_use_declared_logical_topology_roles() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data_tests/roomeq/measured/5.1.4_genelec/recordings.json");
    let config: RoomConfig = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let expected = expected_parity_main_channels(&config);
    assert_eq!(
        expected,
        ["C", "L", "R", "SL", "SR", "TBL", "TBR", "TFL", "TFR"]
            .into_iter()
            .map(String::from)
            .collect()
    );
    assert!(!expected.contains("front_left_large"));
    // Coverage still comes from configuration when an output is missing.
    let channels = expected
        .into_iter()
        .map(|name| (name, vec![Some(curve_with_slope(0.0)); 4]))
        .collect::<Vec<_>>();
    let modes = ["IIR", "FIR", "Hybrid", "MixedPhase"];
    let comparison = compare_cross_mode_band(&channels, &modes, 100.0, 500.0);
    assert_eq!(comparison.expected_comparisons, 54);
    assert!(comparison.passes(0.0, Some(0.0)));
    let mut missing = channels;
    missing
        .iter_mut()
        .find(|(name, _)| name == "L")
        .unwrap()
        .1
        .clear();
    assert!(!compare_cross_mode_band(&missing, &modes, 100.0, 500.0).passes(3.0, Some(4.25)));

    let mut generic = config;
    generic.system = None;
    generic
        .speakers
        .retain(|name, _| name == "front_left_large");
    assert_eq!(
        expected_parity_main_channels(&generic),
        ["front_left_large".to_string()].into_iter().collect()
    );
}

#[test]
#[ignore = "explicit one-mode measured diagnostic; run only after capture review"]
pub(super) fn a09_genelec_iir_finalization_diagnostic() {
    let root = diagnostic_workspace_root().unwrap();
    let evidence_parent = crate::roomeq_qa::qa_evidence_dir();
    std::fs::create_dir_all(&evidence_parent).unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let diagnostic_root = evidence_parent.join(format!(
        "a09-finalization-diagnostic-{}-{nonce}",
        std::process::id()
    ));

    super::super::run::finalization_diagnostic::run_one_iir(&root, &diagnostic_root, 600_000)
        .unwrap();
}

#[test]
pub(super) fn iir_diagnostic_root_resolves_from_workspace_manifest() {
    let root = diagnostic_workspace_root().unwrap();
    assert!(root.join("Cargo.toml").is_file());
    assert!(root.join("Cargo.lock").is_file());
    assert!(root.join("crates/autoeq-qa/Cargo.toml").is_file());
    assert!(
        root.join("data_tests/roomeq/measured/5.1.4_genelec/recordings.json")
            .is_file()
    );
}
