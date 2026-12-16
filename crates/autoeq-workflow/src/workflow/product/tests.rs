use std::{fs, io};

use super::device_profile::DeviceProfile;
use super::device_range::DeviceRange;
use super::product_bytes_sha256_hex;
use super::product_renderer::ProductRenderer;
use super::publish::publish_apo_preset_pair;
use super::publish::publish_apo_preset_pair_with_hook;
use super::verify_apo_preset_binding;
use super::write::write_product_output;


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

