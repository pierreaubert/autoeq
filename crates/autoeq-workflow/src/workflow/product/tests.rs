
use autoeq_core::Curve;
use autoeq_measurements::{MeasurementOrigin, MeasurementRecord, read};
use autoeq_optim::OptimParams;
use std::{fs, io, path::PathBuf};

use super::consts::PRODUCT_RENDERER_CAPABILITIES_SCHEMA_VERSION;
use super::consts::PROFILED_APO_SHELF_SOURCE_REVISION;
use super::device_profile::DeviceProfile;
use super::device_range::DeviceRange;
use super::helpers::ensure_curve_covers_band;
use super::prepared_product::PreparedProduct;
use super::product_bytes_sha256_hex;
use super::product_renderer::ProductRenderer;
use super::product_renderer_capabilities;
use super::product_renderer_refusal_code::ProductRendererRefusalCode;
use super::publish::publish_apo_preset_pair;
use super::publish::publish_apo_preset_pair_with_hook;
use super::target_profile::TargetProfile;
use super::types::ProductMode;
use super::types::ProductProfileExportStatus;
use super::types::ProductRendererLimitation;
use super::types::ProductRendererVerifiedFeature;
use super::types::ProductRequest;
use super::types::ProductSource;
use super::types::ProductSourceAdapters;
use super::types::ProductTarget;
use super::types::TargetCompatibilityStatus;
use super::validate::validate_source_mode;
use super::verify_apo_preset_binding;
use super::write::write_product_output;

use autoeq_measurements::{
    MeasurementRigIdentity, MeasurementRigKind,
    read::{InMemoryMeasurementCache, MockMeasurementBackend},
};
use ndarray::Array1;

#[test]
fn apo_sidecar_binding_verifier_detects_corrupted_and_unbound_presets() {
    let preset = b"GraphicEQ: 100 1\n";
    let sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(preset)
        }
    }))
    .unwrap();

    verify_apo_preset_binding(preset, &sidecar).unwrap();
    assert!(verify_apo_preset_binding(b"GraphicEQ: 100 2\n", &sidecar).is_err());
    assert!(verify_apo_preset_binding(preset, b"{}").is_err());
}

#[test]
fn verified_product_pair_restores_both_files_after_second_publish_failure() {
    let directory = tempfile::tempdir().unwrap();
    let preset_path = directory.path().join("preset.txt");
    let sidecar_path = directory.path().join("preset.provenance.json");
    let old_preset = b"old preset\n";
    let old_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(old_preset)
        }
    }))
    .unwrap();
    fs::write(&preset_path, old_preset).unwrap();
    fs::write(&sidecar_path, &old_sidecar).unwrap();

    let new_preset = b"new preset\n";
    let new_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(new_preset)
        }
    }))
    .unwrap();
    let error = publish_apo_preset_pair_with_hook(
        &preset_path,
        new_preset,
        &sidecar_path,
        &new_sidecar,
        |_| Ok(()),
        |path, bytes| {
            write_product_output(path, bytes)?;
            Err(io::Error::other("injected post-install durability error"))
        },
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("prior APO preset pair was restored")
    );
    assert_eq!(fs::read(&preset_path).unwrap(), old_preset);
    assert_eq!(fs::read(&sidecar_path).unwrap(), old_sidecar);
    verify_apo_preset_binding(
        &fs::read(&preset_path).unwrap(),
        &fs::read(&sidecar_path).unwrap(),
    )
    .unwrap();
}

#[test]
fn product_pair_rollback_does_not_overwrite_concurrent_replacement() {
    let directory = tempfile::tempdir().unwrap();
    let preset_path = directory.path().join("preset.txt");
    let sidecar_path = directory.path().join("preset.provenance.json");
    let old_preset = b"old preset\n";
    let old_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(old_preset)
        }
    }))
    .unwrap();
    fs::write(&preset_path, old_preset).unwrap();
    fs::write(&sidecar_path, &old_sidecar).unwrap();

    let new_preset = b"new preset\n";
    let new_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(new_preset)
        }
    }))
    .unwrap();
    let concurrent_preset = b"concurrent preset\n";
    let error = publish_apo_preset_pair_with_hook(
        &preset_path,
        new_preset,
        &sidecar_path,
        &new_sidecar,
        |_| Ok(()),
        |_, _| {
            fs::write(&preset_path, concurrent_preset)?;
            Err(io::Error::other("injected sidecar write failure"))
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("changed concurrently"));
    assert_eq!(fs::read(&preset_path).unwrap(), concurrent_preset);
    assert_eq!(fs::read(&sidecar_path).unwrap(), old_sidecar);
}

#[test]
fn product_pair_refuses_aliases_and_preserves_prior_outputs_on_verification_error() {
    let directory = tempfile::tempdir().unwrap();
    let preset_path = directory.path().join("preset.txt");
    let old_preset = b"old preset\n";
    fs::write(&preset_path, old_preset).unwrap();
    let old_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(old_preset)
        }
    }))
    .unwrap();
    let sidecar_path = directory.path().join("preset.provenance.json");
    fs::write(&sidecar_path, &old_sidecar).unwrap();

    let new_preset = b"new preset\n";
    let new_sidecar = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(new_preset)
        }
    }))
    .unwrap();
    let error = publish_apo_preset_pair(
        &preset_path,
        new_preset,
        &sidecar_path,
        &new_sidecar,
        |_| Err(io::Error::other("invalid preset")),
    )
    .unwrap_err();
    assert!(error.to_string().contains("invalid preset"));
    assert_eq!(fs::read(&preset_path).unwrap(), old_preset);
    assert_eq!(fs::read(&sidecar_path).unwrap(), old_sidecar);

    let alias = directory.path().join("./preset.txt");
    let error = publish_apo_preset_pair(&preset_path, new_preset, &alias, &new_sidecar, |_| Ok(()))
        .unwrap_err();
    assert!(error.to_string().contains("must be distinct files"));
    assert_eq!(fs::read(&preset_path).unwrap(), old_preset);

    let other_parent = tempfile::tempdir().unwrap();
    let different_parent_sidecar = other_parent.path().join("provenance.json");
    let error = publish_apo_preset_pair(
        &preset_path,
        new_preset,
        &different_parent_sidecar,
        &new_sidecar,
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(error.to_string().contains("must share a directory"));
    assert_eq!(fs::read(&preset_path).unwrap(), old_preset);
    assert!(!different_parent_sidecar.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let symlinked_parent = directory.path().join("same-parent-alias");
        symlink(directory.path(), &symlinked_parent).unwrap();
        let symlink_parent_sidecar = symlinked_parent.join("preset.provenance.json");
        let error = publish_apo_preset_pair(
            &preset_path,
            new_preset,
            &symlink_parent_sidecar,
            &new_sidecar,
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("must share a directory"));
        assert_eq!(fs::read(&preset_path).unwrap(), old_preset);
        assert_eq!(fs::read(&sidecar_path).unwrap(), old_sidecar);
    }
}

#[cfg(unix)]
#[test]
fn product_pair_stages_and_publishes_when_both_paths_use_the_same_symlinked_parent() {
    use std::os::unix::fs::symlink;

    let temporary = tempfile::tempdir().unwrap();
    let real_parent = temporary.path().join("real-output");
    fs::create_dir(&real_parent).unwrap();
    let symlinked_parent = temporary.path().join("output-alias");
    symlink(&real_parent, &symlinked_parent).unwrap();
    let preset_path = symlinked_parent.join("preset.txt");
    let sidecar_path = symlinked_parent.join("provenance.json");
    let preset_bytes = b"preset through symlinked parent\n";
    let sidecar_bytes = serde_json::to_vec(&serde_json::json!({
        "apo_serialization": {
            "preset_sha256": product_bytes_sha256_hex(preset_bytes)
        }
    }))
    .unwrap();

    publish_apo_preset_pair(
        &preset_path,
        preset_bytes,
        &sidecar_path,
        &sidecar_bytes,
        |_| Ok(()),
    )
    .unwrap();

    assert_eq!(
        fs::read(real_parent.join("preset.txt")).unwrap(),
        preset_bytes
    );
    assert_eq!(
        fs::read(real_parent.join("provenance.json")).unwrap(),
        sidecar_bytes
    );
}

fn rig(kind: MeasurementRigKind, domain: &str, id: &str) -> MeasurementRigIdentity {
    MeasurementRigIdentity::new(kind, domain, id).unwrap()
}

fn device_profile(id: &str, sample_rate_hz: f64) -> DeviceProfile {
    DeviceProfile {
        id: id.into(),
        playback_device_id: format!("{id}-playback"),
        renderer: ProductRenderer::EqualizerApo,
        sample_rate_hz,
        maximum_filter_count: 10,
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
        preamp_db: Some(-3.5),
    }
}

fn optimizer_params() -> OptimParams {
    OptimParams::from(&crate::OptimizationConfig::speaker_defaults())
}

fn headphone_optimizer_params() -> OptimParams {
    OptimParams::from(&crate::OptimizationConfig::headphone_defaults())
}

fn curve(spl: Vec<f64>) -> Curve {
    Curve {
        freq: Array1::from_vec(vec![20.0, 100.0, 1_000.0, 20_000.0]),
        spl: Array1::from_vec(spl),
        ..Default::default()
    }
}

#[test]
fn target_compatibility_keeps_match_mismatch_and_unknown_distinct() {
    let acoustic = rig(
        MeasurementRigKind::AcousticMeasurement,
        "lab-chain",
        "mic-a",
    );
    let coupler = rig(
        MeasurementRigKind::HeadphoneCoupler,
        "coupler-db",
        "fixture-x",
    );
    let target = TargetProfile::new(
        MeasurementRecord::legacy(curve(vec![0.0; 4])).unwrap(),
        vec![acoustic.clone()],
    )
    .unwrap();

    let mut matching = MeasurementRecord::legacy(curve(vec![1.0; 4])).unwrap();
    matching.provenance.measurement_rig = Some(acoustic);
    assert_eq!(
        target.assess_compatibility(&matching).status,
        TargetCompatibilityStatus::DeclaredMatch
    );

    let mut mismatch = MeasurementRecord::legacy(curve(vec![1.0; 4])).unwrap();
    mismatch.provenance.measurement_rig = Some(coupler);
    assert_eq!(
        target.assess_compatibility(&mismatch).status,
        TargetCompatibilityStatus::DeclaredMismatch
    );

    let unknown = MeasurementRecord::legacy(curve(vec![1.0; 4])).unwrap();
    assert_eq!(
        target.assess_compatibility(&unknown).status,
        TargetCompatibilityStatus::Unknown
    );
    assert!(
        TargetProfile::new(
            MeasurementRecord::legacy(curve(vec![0.0; 4])).unwrap(),
            vec![],
        )
        .unwrap()
        .assess_compatibility(&matching)
        .status
            == TargetCompatibilityStatus::Unknown
    );
}

#[test]
fn device_profiles_are_explicit_per_machine_and_gate_optimizer_settings() {
    let params = optimizer_params();
    let studio_profile: DeviceProfile = serde_json::from_str(include_str!(
        "../../../tests/fixtures/device_profile_studio_48k.json"
    ))
    .unwrap();
    let portable_profile: DeviceProfile = serde_json::from_str(include_str!(
        "../../../tests/fixtures/device_profile_portable_96k.json"
    ))
    .unwrap();
    assert_ne!(
        studio_profile.playback_device_id,
        portable_profile.playback_device_id
    );
    assert!(studio_profile.validate_for_optimizer(&params).is_ok());
    assert!(portable_profile.validate_for_optimizer(&params).is_err());

    for renderer in [ProductRenderer::RmeTotalMix, ProductRenderer::AppleAu] {
        let mut unverified_renderer = studio_profile.clone();
        unverified_renderer.renderer = renderer;
        let refusal = unverified_renderer
            .validate_for_optimizer(&params)
            .expect_err("legacy serializer has no verified product profile contract");
        let reason = renderer
            .capability()
            .refusal_code
            .expect("unsupported product renderer should have a reason code");
        assert_eq!(
            refusal,
            format!("renderer {:?} {}", renderer, reason.message())
        );
    }

    let mut implicit_preamp = studio_profile;
    implicit_preamp.preamp_db = None;
    assert!(implicit_preamp.validate_for_optimizer(&params).is_err());
}

#[test]
fn renderer_capability_report_is_versioned_and_exposes_loss_reasons() {
    let report = product_renderer_capabilities();
    assert_eq!(
        report.schema_version,
        PRODUCT_RENDERER_CAPABILITIES_SCHEMA_VERSION
    );
    let apo = ProductRenderer::EqualizerApo.capability();
    let shelf_contract = apo
        .profiled_apo_shelf_contract
        .expect("profiled APO capability exposes the checked shelf mapping");
    assert_eq!(shelf_contract.emitted_filter_types, ["LSC", "HSC"]);
    assert_eq!(shelf_contract.slope_db_per_octave, 12);
    assert_eq!(shelf_contract.frequency_convention, "center_frequency_fc");
    assert!(!shelf_contract.q_encoded);
    assert_eq!(
        shelf_contract.equalizer_apo_source_revision,
        PROFILED_APO_SHELF_SOURCE_REVISION
    );
    assert_eq!(shelf_contract.max_scaled_coefficient_delta_epsilon, 16);
    assert_eq!(shelf_contract.max_sampled_transfer_delta_db, 1.0e-10);
    assert!(!shelf_contract.consumer_runtime_checked);
    assert!(apo.verified_features.contains(
        &ProductRendererVerifiedFeature::SourceDerivedApoShelfCoefficientAndTransferCheck
    ));
    assert_eq!(report.renderers.len(), 3);

    let apo = ProductRenderer::EqualizerApo.capability();
    assert_eq!(
        apo.product_profile_export,
        ProductProfileExportStatus::Verified
    );
    assert_eq!(apo.refusal_code, None);
    assert!(apo.legacy_export_available);
    assert!(
        apo.verified_features
            .contains(&ProductRendererVerifiedFeature::SourceTargetAndRigProvenanceSidecar)
    );
    assert!(
        apo.verified_features
            .contains(&ProductRendererVerifiedFeature::QuantizedFilterTransferCheck)
    );
    assert!(
        apo.verified_features
            .contains(&ProductRendererVerifiedFeature::StrictEmittedTextRoundTripCheck)
    );
    assert!(apo.verified_features.contains(
        &ProductRendererVerifiedFeature::SourceDerivedApoShelfCoefficientAndTransferCheck
    ));
    assert!(
        apo.known_limitations
            .contains(&ProductRendererLimitation::RuntimeDeviceAndAudibilityAreNotVerified)
    );
    assert!(apo.known_limitations.contains(
        &ProductRendererLimitation::ProfiledApoRoutingIsInheritedFromIncludingConfiguration
    ));
    let shelf_contract = apo.profiled_apo_shelf_contract.unwrap();
    assert_eq!(shelf_contract.emitted_filter_types, ["LSC", "HSC"]);
    assert!(!shelf_contract.consumer_runtime_checked);

    let rme = ProductRenderer::RmeTotalMix.capability();
    assert_eq!(
        rme.product_profile_export,
        ProductProfileExportStatus::LegacyOnly
    );
    assert_eq!(
        rme.refusal_code,
        Some(ProductRendererRefusalCode::NoVerifiedVersionedDeviceContract)
    );
    assert!(rme.verified_features.is_empty());
    assert!(rme.legacy_export_available);
    assert!(
        rme.known_limitations
            .contains(&ProductRendererLimitation::LegacyRmeWriterCapsAtNineFiltersPerChannel)
    );

    let apple = ProductRenderer::AppleAu.capability();
    assert_eq!(
        apple.product_profile_export,
        ProductProfileExportStatus::LegacyOnly
    );
    assert_eq!(
        apple.refusal_code,
        Some(ProductRendererRefusalCode::NoVerifiedVersionedDeviceContract)
    );
    assert!(apple.verified_features.is_empty());
    assert!(
        apple
            .known_limitations
            .contains(&ProductRendererLimitation::LegacyAppleWriterUsesSinglePrecisionParameters)
    );
    assert!(
        apple
            .known_limitations
            .contains(&ProductRendererLimitation::LegacyAppleWriterHasNoSampleRateBinding)
    );

    let encoded = serde_json::to_value(&report).unwrap();
    assert_eq!(
        encoded["schema_version"],
        PRODUCT_RENDERER_CAPABILITIES_SCHEMA_VERSION
    );
    assert_eq!(encoded["renderers"][0]["renderer"], "equalizer_apo");
    assert_eq!(encoded["renderers"][1]["renderer"], "rme_total_mix");
    assert_eq!(encoded["renderers"][2]["renderer"], "apple_au");
    assert_eq!(
        encoded["renderers"][1]["refusal_code"],
        "no_verified_versioned_device_contract"
    );
}

#[test]
fn device_profile_rejects_invalid_type_declarations_and_nyquist_bounds() {
    let params = optimizer_params();
    let mut duplicate_type = device_profile("studio", 48_000.0);
    duplicate_type.supported_filter_types.push("PK".into());
    assert!(
        duplicate_type
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("repeats filter type")
    );

    let mut unknown_model = device_profile("studio", 48_000.0);
    unknown_model.supported_peq_models.push("pk typo".into());
    assert!(
        unknown_model
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("unknown PEQ model")
    );

    let mut above_nyquist = params;
    above_nyquist.max_freq = 24_000.0;
    assert!(
        device_profile("studio", 48_000.0)
            .validate_for_optimizer(&above_nyquist)
            .unwrap_err()
            .contains("below Nyquist")
    );
}

#[test]
fn apo_quantization_is_checked_against_device_ranges() {
    let profile = device_profile("studio", 48_000.0);
    let filter = crate::iir::Biquad::new(
        crate::iir::BiquadFilterType::Peak,
        1_000.49,
        48_000.0,
        1.234,
        2.345,
    );
    let serialized = profile.apo_serialized_filters(48_000.0, &[filter]).unwrap();
    assert_eq!(serialized[0].freq, 1_000.0);
    assert_eq!(serialized[0].q, 1.23);
    assert_eq!(serialized[0].db_gain, 2.35);
    assert_eq!(profile.apo_serialized_preamp_db().unwrap(), -3.5);

    let mut narrow = profile;
    narrow.frequency_hz.minimum = 1_000.25;
    let edge = crate::iir::Biquad::new(
        crate::iir::BiquadFilterType::Peak,
        1_000.26,
        48_000.0,
        1.0,
        0.0,
    );
    assert!(narrow.apo_serialized_filters(48_000.0, &[edge]).is_err());
}

#[test]
fn free_peq_models_require_every_optimizer_filter_type_in_profile() {
    let mut params = optimizer_params();
    params.peq_model = crate::PeqModel::Free;
    let mut profile = device_profile("studio", 48_000.0);
    profile.supported_peq_models.push("free".into());
    assert!(
        profile
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("filter type")
    );
}

#[test]
fn profiled_apo_refuses_unsupported_types_and_positive_preamp_before_search() {
    let params = optimizer_params();
    let mut positive_preamp = device_profile("studio", 48_000.0);
    positive_preamp.preamp_db = Some(1.0);
    assert!(
        positive_preamp
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("non-positive preamp")
    );

    let mut free_params = params.clone();
    free_params.peq_model = crate::PeqModel::Free;
    let mut free_profile = device_profile("studio", 48_000.0);
    free_profile.supported_peq_models.push("free".into());
    free_profile.supported_filter_types.extend(
        [
            "LPQ", "HP", "HPQ", "LS", "HS", "LSC", "HSC", "BP", "NO", "AP", "LSO", "HSO", "PKM",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    let refusal = free_profile
        .validate_for_optimizer(&free_params)
        .expect_err("free APO profiles must refuse types outside the checked subset");
    assert!(refusal.contains("unverified filter type"), "{refusal}");

    let mut profile = device_profile("studio", 48_000.0);
    profile.supported_filter_types.push("NO".into());
    let notch = crate::iir::Biquad::new(
        crate::iir::BiquadFilterType::Notch,
        1_000.0,
        48_000.0,
        1.0,
        0.0,
    );
    let refusal = profile
        .validate_filters(48_000.0, &[notch])
        .expect_err("declaring a device type cannot expand the verified APO syntax subset");
    assert!(
        refusal.contains("refuses unverified filter type"),
        "{refusal}"
    );
}

#[test]
fn profiled_apo_requires_lsc_hsc_and_validates_fixed_slope_shelves() {
    for model in [crate::PeqModel::LsPk, crate::PeqModel::PkLsHs] {
        let mut params = optimizer_params();
        params.peq_model = model;
        params.num_filters = 3;
        let mut profile = device_profile("studio", 48_000.0);
        profile.supported_peq_models = vec![model.to_string()];
        profile.supported_filter_types = vec!["PK".into(), "LSC".into(), "HSC".into()];

        profile
            .validate_for_optimizer(&params)
            .expect("shelf models pass when the device profile declares LSC/HSC");

        let mut legacy_declaration = profile.clone();
        legacy_declaration.supported_filter_types = vec!["PK".into(), "LS".into(), "HS".into()];
        let refusal = legacy_declaration
            .validate_for_optimizer(&params)
            .expect_err("legacy LS/HS declarations do not attest to LSC/HSC output");
        assert!(refusal.contains("filter type"), "{refusal}");
    }

    let mut profile = device_profile("studio", 48_000.0);
    profile.supported_filter_types = vec!["PK".into(), "LSC".into(), "HSC".into()];
    for shelf in [
        crate::iir::Biquad::new(
            crate::iir::BiquadFilterType::Lowshelf,
            100.0,
            48_000.0,
            0.71,
            3.0,
        ),
        crate::iir::Biquad::new(
            crate::iir::BiquadFilterType::Highshelf,
            10_000.0,
            48_000.0,
            0.71,
            -3.0,
        ),
    ] {
        profile
            .validate_filters(48_000.0, &[shelf])
            .expect("12 dB center shelves are supported by the profiled serializer");
    }
}

#[test]
fn profiled_apo_optimizer_gate_uses_actual_hpq_and_lpq_emission_kinds() {
    let mut params = optimizer_params();
    params.peq_model = crate::PeqModel::HpPk;
    params.num_filters = 2;
    let mut profile = device_profile("studio", 48_000.0);
    profile.supported_peq_models = vec!["hp-pk".into()];
    profile.supported_filter_types = vec!["HPQ".into(), "PK".into()];
    assert!(profile.validate_for_optimizer(&params).is_ok());

    profile.supported_filter_types = vec!["HP".into(), "PK".into()];
    let refusal = profile
        .validate_for_optimizer(&params)
        .expect_err("HPQ output must be declared explicitly");
    assert!(refusal.contains("HPQ"), "{refusal}");

    params.peq_model = crate::PeqModel::HpPkLp;
    params.num_filters = 3;
    profile.supported_peq_models = vec!["hp-pk-lp".into()];
    profile.supported_filter_types = vec!["HPQ".into(), "PK".into(), "LPQ".into()];
    assert!(profile.validate_for_optimizer(&params).is_ok());
    profile.supported_filter_types.retain(|kind| kind != "LPQ");
    assert!(
        profile
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("LPQ")
    );

    params.max_q = crate::iir::DEFAULT_Q_HIGH_LOW_PASS;
    profile.supported_filter_types = vec!["HPQ".into(), "PK".into(), "LPQ".into()];
    assert!(
        profile
            .validate_for_optimizer(&params)
            .unwrap_err()
            .contains("LP' required")
    );
    profile.supported_filter_types.push("LP".into());
    assert!(profile.validate_for_optimizer(&params).is_ok());
}

#[test]
fn room_mode_delegates_even_when_source_is_a_csv() {
    let source = ProductSource::Csv {
        path: PathBuf::from("measurement.csv"),
        measurement_rig: None,
    };
    assert!(
        validate_source_mode(ProductMode::Room, &source)
            .unwrap_err()
            .to_string()
            .contains("RoomEQ CLI/workflow")
    );
}

#[tokio::test]
async fn headphone_api_source_uses_injected_offline_backend_and_cache() {
    let cache_root = tempfile::tempdir().unwrap();
    let backend = MockMeasurementBackend::new("frequency,spl\n20,-2\n100,-1\n1000,0\n20000,-3\n");
    let cache = InMemoryMeasurementCache::new();
    let coupler = rig(
        MeasurementRigKind::HeadphoneCoupler,
        "coupler-db",
        "fixture-x",
    );
    let target = ProductTarget::Named {
        name: "flat".into(),
        supported_measurement_rigs: vec![coupler.clone()],
    };
    let request = ProductRequest {
        mode: ProductMode::Headphone,
        source: ProductSource::HeadphoneApi {
            headphone: "Example Headphone".into(),
            measurement_rig: Some(coupler),
        },
        target,
        device_profile: device_profile("headphone-dac", 48_000.0),
        reject_declared_target_mismatch: true,
    };
    let adapters = ProductSourceAdapters {
        cache_root: cache_root.path(),
        backend: &backend,
        cache: &cache,
    };
    let prepared = PreparedProduct::load(&request, &headphone_optimizer_params(), &adapters)
        .await
        .unwrap();
    assert_eq!(
        prepared.source_record.provenance.origin,
        MeasurementOrigin::Api
    );
    assert_eq!(
        prepared.source_record.provenance.source_id.as_deref(),
        Some("spinorama:headphone:Example Headphone")
    );
    assert_eq!(
        prepared.target_compatibility.status,
        TargetCompatibilityStatus::DeclaredMatch
    );
    assert!(prepared.source_record.provenance.measurement_rig.is_some());
    assert!(
        prepared
            .target_profile
            .record
            .provenance
            .source_artifacts
            .is_empty()
    );
    let headphone_cache =
        read::headphone_cache_dir_for_cache_root(cache_root.path(), "Example Headphone");
    assert!(
        cache
            .get(&headphone_cache.join("frequency_response_raw.csv"))
            .is_some()
    );
}

#[tokio::test]
async fn local_custom_target_keeps_separate_lineage_and_unknown_rig() {
    let directory = tempfile::tempdir().unwrap();
    let source_path = directory.path().join("source.csv");
    let target_path = directory.path().join("target.csv");
    std::fs::write(
        &source_path,
        "frequency,spl\n20,70\n100,71\n1000,75\n20000,72\n",
    )
    .unwrap();
    std::fs::write(
        &target_path,
        "frequency,spl\n20,0\n100,1\n1000,2\n20000,0\n",
    )
    .unwrap();
    let backend = MockMeasurementBackend::new("");
    let cache = InMemoryMeasurementCache::new();
    let request = ProductRequest {
        mode: ProductMode::Speaker,
        source: ProductSource::Csv {
            path: source_path.clone(),
            measurement_rig: None,
        },
        target: ProductTarget::Csv {
            path: target_path.clone(),
            supported_measurement_rigs: vec![],
        },
        device_profile: device_profile("speaker-dac", 48_000.0),
        reject_declared_target_mismatch: false,
    };
    let adapters = ProductSourceAdapters {
        cache_root: directory.path(),
        backend: &backend,
        cache: &cache,
    };
    let prepared = PreparedProduct::load(&request, &optimizer_params(), &adapters)
        .await
        .unwrap();
    assert_ne!(
        prepared.source_record.provenance.content_hash,
        prepared.target_profile.record.provenance.content_hash
    );
    assert_eq!(
        prepared.source_record.provenance.source_artifacts[0]
            .uri
            .as_deref(),
        Some(source_path.to_str().unwrap())
    );
    assert_eq!(
        prepared.target_profile.record.provenance.source_artifacts[0]
            .uri
            .as_deref(),
        Some(target_path.to_str().unwrap())
    );
    assert_eq!(
        prepared.target_compatibility.status,
        TargetCompatibilityStatus::Unknown
    );
    assert!(prepared.target_profile.record.curve.spl[2] > 1.0);
}

#[test]
fn product_json_rejects_unknown_fields_and_defaults_to_strict_mismatch() {
    let mut profile: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/device_profile_studio_48k.json"
    ))
    .unwrap();
    profile["playbak_device_id"] = serde_json::Value::String("typo".into());
    assert!(serde_json::from_value::<DeviceProfile>(profile).is_err());

    let request = serde_json::json!({
        "mode": "speaker",
        "source": {"kind": "csv", "path": "input.csv"},
        "target": {"kind": "csv", "path": "target.csv"},
        "device_profile": serde_json::from_str::<serde_json::Value>(include_str!(
            "../../../tests/fixtures/device_profile_studio_48k.json"
        )).unwrap()
    });
    let parsed: ProductRequest = serde_json::from_value(request.clone()).unwrap();
    assert!(parsed.reject_declared_target_mismatch);

    let mut unknown_request = request;
    unknown_request["playbak_device_id"] = serde_json::Value::String("typo".into());
    assert!(serde_json::from_value::<ProductRequest>(unknown_request).is_err());
}

#[test]
fn product_mode_refuses_to_extrapolate_source_or_target_bands() {
    let short = Curve {
        freq: Array1::from_vec(vec![20.0, 100.0, 1_000.0, 10_000.0]),
        spl: Array1::from_vec(vec![0.0; 4]),
        ..Default::default()
    };
    let error = ensure_curve_covers_band(&short, "target source", 20.0, 20_000.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("refuses frequency extrapolation"));
}
