use super::{
    cli::cli_product_identity, helpers::product_renderer_capabilities_json,
    max::max_finite_filter_transfer_delta_db, max::max_finite_response_delta_db,
    validate::validate_checkpoint_mode, validate::validate_product_config_dispatch,
};
use crate::cli::Args;
use clap::Parser;
use ndarray::Array1;
use std::ffi::OsString;
use std::path::PathBuf;

fn checkpoint_test_record() -> autoeq::measurements::MeasurementRecord {
    autoeq::measurements::MeasurementRecord::legacy(autoeq::Curve {
        freq: Array1::from_vec(vec![20.0, 1_000.0, 20_000.0]),
        spl: Array1::zeros(3),
        phase: None,
        ..Default::default()
    })
    .unwrap()
}

fn checkpoint_test_rig() -> autoeq::measurements::MeasurementRigIdentity {
    serde_json::from_value(serde_json::json!({
        "kind": "acoustic_measurement",
        "domain": "test-lab",
        "id": "rig-a"
    }))
    .unwrap()
}

#[test]
fn setup_bounds_hp_pk_mode_overrides_first_triplet() {
    use autoeq::PeqModel;
    let mut args = Args::parse_from(["autoeq-test"]);
    args.num_filters = 2;
    args.min_freq = 30.0;
    args.max_freq = 2000.0;
    args.min_q = 0.3;
    args.max_q = 8.0;
    args.min_db = -9.0;
    args.max_db = 12.0;
    args.peq_model = PeqModel::HpPk;

    let (lb, ub) = autoeq::workflow::setup_bounds(&autoeq::OptimParams::from(&args));
    assert_eq!(lb.len(), args.num_filters * 3);
    assert_eq!(ub.len(), args.num_filters * 3);

    // First triplet should be overridden for HP
    assert!((lb[0] - 20.0_f64.max(args.min_freq).log10()).abs() < 1e-12);
    assert!((ub[0] - 120.0_f64.min(args.min_freq + 20.0).log10()).abs() < 1e-12);
    assert!((lb[1] - 1.0).abs() < 1e-12);
    assert!((ub[1] - 1.5).abs() < 1e-12);
    assert!((lb[2] - 0.0).abs() < 1e-12);
    assert!((ub[2] - 0.0).abs() < 1e-12);

    // Second filter should follow the general pattern
    let q_lower = args.min_q.max(0.1);
    assert!((lb[3] - args.min_freq.log10()).abs() < 1e-12);
    assert!((lb[4] - q_lower).abs() < 1e-12);
    assert!((lb[5] - args.min_db).abs() < 1e-12);
    assert!((ub[3] - args.max_freq.log10()).abs() < 1e-12);
    assert!((ub[4] - args.max_q).abs() < 1e-12);
    assert!((ub[5] - args.max_db).abs() < 1e-12);
}

#[test]
fn product_checkpoint_identity_binds_full_lineage_and_device_profile() {
    use autoeq::workflow::{
        DeviceProfile, DeviceRange, ProductMode, ProductRenderer, ProductRequest, ProductSource,
        ProductTarget, TargetCompatibility, TargetCompatibilityStatus,
    };

    let rig = checkpoint_test_rig();
    let request = ProductRequest {
        mode: ProductMode::Speaker,
        source: ProductSource::Csv {
            path: PathBuf::from("source.csv"),
            measurement_rig: Some(rig.clone()),
        },
        target: ProductTarget::Csv {
            path: PathBuf::from("target.csv"),
            supported_measurement_rigs: vec![rig.clone()],
        },
        device_profile: DeviceProfile {
            id: "studio-chain".into(),
            playback_device_id: "coreaudio:studio".into(),
            renderer: ProductRenderer::EqualizerApo,
            sample_rate_hz: 48_000.0,
            maximum_filter_count: 4,
            supported_peq_models: vec!["pk".into()],
            supported_filter_types: vec!["PK".into()],
            frequency_hz: DeviceRange {
                minimum: 20.0,
                maximum: 20_000.0,
            },
            q: DeviceRange {
                minimum: 0.5,
                maximum: 10.0,
            },
            gain_db: DeviceRange {
                minimum: -12.0,
                maximum: 12.0,
            },
            preamp_db: Some(-3.0),
        },
        reject_declared_target_mismatch: true,
    };
    let source = checkpoint_test_record();
    let target = checkpoint_test_record();
    let compatibility = TargetCompatibility {
        status: TargetCompatibilityStatus::Unknown,
        measurement_rig: None,
        supported_measurement_rigs: vec![rig.clone()],
        explanation: "test compatibility".into(),
    };
    let original = cli_product_identity(&request, &source, &target, &compatibility).unwrap();

    let mut changed_profile = request.clone();
    changed_profile.device_profile.preamp_db = Some(-2.0);
    assert_ne!(
        original,
        cli_product_identity(&changed_profile, &source, &target, &compatibility).unwrap()
    );

    let mut changed_source = source.clone();
    changed_source.provenance.measurement_rig = Some(rig);
    assert_ne!(
        original,
        cli_product_identity(&request, &changed_source, &target, &compatibility).unwrap()
    );

    let mut changed_target = target.clone();
    changed_target.provenance.source_id = Some("custom-target-v2".into());
    assert_ne!(
        original,
        cli_product_identity(&request, &source, &changed_target, &compatibility).unwrap()
    );

    let mut changed_compatibility = compatibility.clone();
    changed_compatibility.status = TargetCompatibilityStatus::DeclaredMismatch;
    assert_ne!(
        original,
        cli_product_identity(&request, &source, &target, &changed_compatibility).unwrap()
    );
}

fn exact_cli_args() -> Args {
    let mut args = Args::speaker_defaults();
    args.algo = "autoeq:de".to_owned();
    args.seed = Some(42);
    args.resume_exact = Some(PathBuf::from("exact-state.json"));
    args
}

#[test]
fn exact_cli_gate_refuses_incompatible_resume_modes() {
    validate_checkpoint_mode(&exact_cli_args())
        .expect("seeded AutoEQ DE exact resume is a supported mode");

    let mut missing_seed = exact_cli_args();
    missing_seed.seed = None;
    assert!(
        validate_checkpoint_mode(&missing_seed)
            .expect_err("exact continuation requires an explicit seed")
            .to_string()
            .contains("explicit --seed")
    );

    let mut local_refine = exact_cli_args();
    local_refine.refine = true;
    assert!(
        validate_checkpoint_mode(&local_refine)
            .expect_err("exact continuation cannot include a refinement pass")
            .to_string()
            .contains("local-refinement")
    );

    let mut other_backend = exact_cli_args();
    other_backend.algo = "autoeq:cmaes".to_owned();
    assert!(
        validate_checkpoint_mode(&other_backend)
            .expect_err("only the AutoEQ DE backend has exact state")
            .to_string()
            .contains("AutoEQ DE")
    );

    let mut warm_candidate = exact_cli_args();
    warm_candidate.resume_state = Some(PathBuf::from("candidate.json"));
    assert!(
        validate_checkpoint_mode(&warm_candidate)
            .expect_err("exact continuation cannot be combined with candidate reuse")
            .to_string()
            .contains("warm-start candidate flags")
    );
}

#[test]
fn product_config_refuses_legacy_early_dispatch_paths() {
    let mut args = Args::parse_from(["autoeq-test"]);
    args.product_config = Some(PathBuf::from("request.json"));
    args.loss = autoeq::LossType::DriversFlat;
    assert!(
        validate_product_config_dispatch(&args)
            .unwrap_err()
            .to_string()
            .contains("multi-driver or multi-sub")
    );

    args.loss = autoeq::LossType::MultiSubFlat;
    assert!(validate_product_config_dispatch(&args).is_err());

    args.loss = autoeq::LossType::SpeakerFlat;
    args.qa = Some(1.0);
    assert!(
        validate_product_config_dispatch(&args)
            .unwrap_err()
            .to_string()
            .contains("--qa")
    );
}

#[test]
fn renderer_capability_query_is_json_only_and_needs_no_product_inputs() {
    let output =
        product_renderer_capabilities_json(&[OsString::from("--product-renderer-capabilities")])
            .expect("capability query should need no measurements or device profile");
    let value: serde_json::Value = serde_json::from_str(&output).unwrap();
    assert_eq!(value["schema_version"], 3);
    assert_eq!(value["renderers"].as_array().unwrap().len(), 3);
    assert_eq!(value["renderers"][0]["renderer"], "equalizer_apo");
    assert_eq!(value["renderers"][0]["product_profile_export"], "verified");
}

#[test]
fn renderer_capability_query_rejects_ignored_work_arguments() {
    for arguments in [
        vec![
            OsString::from("--product-renderer-capabilities"),
            OsString::from("--curve"),
            OsString::from("measurement.csv"),
        ],
        vec![
            OsString::from("--product-renderer-capabilities"),
            OsString::from("--num-filters"),
            OsString::from("5"),
        ],
        vec![
            OsString::from("--product-renderer-capabilities"),
            OsString::from("--product-config"),
            OsString::from("request.json"),
        ],
    ] {
        assert!(product_renderer_capabilities_json(&arguments).is_err());
    }
}

#[test]
fn filter_transfer_delta_rejects_non_finite_points_instead_of_hiding_them() {
    let filter = autoeq::iir::Biquad::new(
        autoeq::iir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        1.0,
        2.0,
    );
    let filters = [filter];
    assert_eq!(
        max_finite_filter_transfer_delta_db(&[100.0, 1_000.0], &filters, &filters).unwrap(),
        0.0
    );
    assert!(
        max_finite_filter_transfer_delta_db(&[100.0, f64::NAN], &filters, &filters)
            .unwrap_err()
            .to_string()
            .contains("invalid frequency")
    );

    assert!(
        max_finite_response_delta_db(&[0.0, f64::NAN], &[0.0, 1.0])
            .unwrap_err()
            .to_string()
            .contains("non-finite")
    );
    assert!(max_finite_response_delta_db(&[0.0], &[f64::NAN]).is_err());
    assert!(max_finite_response_delta_db(&[f64::MAX], &[-f64::MAX]).is_err());
}

#[test]
fn listening_window_target_profile() {
    use autoeq::PeqModel;
    let mut args = Args::parse_from(["autoeq-test"]);
    // Ensure we hit the custom target branch and avoid clamping negatives
    args.curve_name = "Listening Window".to_string();
    args.peq_model = PeqModel::HpPk;

    let freqs = Array1::from_vec(vec![500.0_f64, 1000.0_f64, 20000.0_f64]);
    let spl = Array1::<f64>::zeros(freqs.len());
    let curve = autoeq::Curve {
        freq: freqs.clone(),
        spl,
        phase: None,
        ..Default::default()
    };

    let target_curve = autoeq::workflow::build_target_curve(
        &autoeq::workflow::TargetConfig::from(&args),
        &freqs,
        &curve,
    )
    .expect("build_target_curve should succeed");
    // Since SPL is zero, target_curve.spl == base_target
    assert!((target_curve.spl[0] - 0.0).abs() < 1e-12);
    assert!((target_curve.spl[1] - 0.0).abs() < 1e-12);
    assert!((target_curve.spl[2] - (-0.5)).abs() < 1e-12);
}
