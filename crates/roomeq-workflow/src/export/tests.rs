
use crate::output_bundle::external_journal::ExternalExportJournalMember;
use crate::output_bundle::external_journal::ExternalExportTransactionJournal;
use crate::output_bundle::external_journal::external_export_journal_path;
use crate::output_bundle::external_journal::mark_external_member_installed;
use crate::output_bundle::external_journal::recover_pending_external_export_transaction;
use crate::export_formats::ExportPackage;
use crate::export_formats::ExportPackageMember;
use std::path::PathBuf;

use super::export_dsp_chain;
use super::export_dsp_chain_with_convolution_sidecars;
use super::helpers::bind_final_convolution_artifacts;
use super::persist::package_convolution_sidecars;
use super::persist::persist_export_package;
use super::persist::persist_export_package_with_hook;
use super::publish::publish_staged_export_package_with;
use super::publish::publish_staged_export_package_with_native_bundle;
use super::types::write_external_export_journal;

use super::*;

fn interrupted_external_transaction_fixture()
-> (tempfile::TempDir, tempfile::TempDir, PathBuf, ExportPackage) {
    let native_dir = tempfile::tempdir().unwrap();
    let external_dir = tempfile::tempdir().unwrap();
    let native_output = native_dir.path().join("dsp.json");
    std::fs::write(&native_output, b"prior native graph").unwrap();
    std::fs::write(external_dir.path().join("room.yml"), b"prior config").unwrap();
    let package = ExportPackage::new(vec![
        ExportPackageMember::new("room.yml", b"new config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse.wav", b"new impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    let previous_native_sha256 = Some(crate::artifacts::sha256_hex(b"prior native graph"));
    let next_native_sha256 = crate::artifacts::sha256_hex(b"new native graph");
    let result = persist_export_package_with_hook(
        &package,
        external_dir.path(),
        Some(Path::new("room.yml")),
        |plan| {
            write_external_export_journal(
                &native_output,
                external_dir.path(),
                &previous_native_sha256,
                &next_native_sha256,
                plan,
            )?;
            anyhow::bail!("simulated interruption after durable intent")
        },
        |_, _| Ok(()),
    );
    assert!(result.is_err());
    (native_dir, external_dir, native_output, package)
}

fn apply_journal_members(native_output: &Path, external_directory: &Path, only_sidecars: bool) {
    let journal_path = external_export_journal_path(native_output).unwrap();
    let journal_bytes = std::fs::read(journal_path).unwrap();
    let journal: ExternalExportTransactionJournal = serde_json::from_slice(&journal_bytes).unwrap();
    let native_parent = native_output.parent().unwrap();
    let transaction = native_parent.join(journal.transaction_directory);
    for member in &journal.members {
        if only_sidecars && member.is_main {
            continue;
        }
        if member.existed_identical || member.installed_by_transaction {
            continue;
        }
        let source = transaction.join(&member.staged_file);
        let destination = external_directory.join(&member.relative_path);
        let bytes = std::fs::read(source).unwrap();
        crate::output_bundle::external_journal::install_external_member(&destination, &bytes)
            .unwrap();
        mark_external_member_installed(
            native_output,
            Path::new(&member.relative_path),
            member.is_main,
        )
        .unwrap();
    }
}

fn mono_fir_bytes(taps: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut bytes = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(
            &mut bytes,
            hound::WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for &tap in taps {
            writer.write_sample(tap).unwrap();
        }
        writer.finalize().unwrap();
    }
    bytes.into_inner()
}

#[test]
fn final_store_fir_binding_checks_rate_length_finiteness_and_float32_identity() {
    use crate::artifacts::{ArtifactStore, MemoryArtifactStore};
    for rate in [44_100, 48_000, 96_000] {
        let source = tempfile::tempdir().unwrap();
        let store = MemoryArtifactStore::default();
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        result.channels = convolution_graph("impulse.wav").channels;
        let taps = vec![0.123456789, -0.234567891];
        result.channel_results.get_mut("left").unwrap().fir_coeffs = Some(taps.clone());
        let rounded: Vec<f32> = taps.iter().map(|&tap| tap as f32).collect();
        for bytes in [
            mono_fir_bytes(&rounded, rate + 1),
            mono_fir_bytes(&rounded[..1], rate),
            mono_fir_bytes(&[f32::NAN, rounded[1]], rate),
            mono_fir_bytes(&[f32::INFINITY, rounded[1]], rate),
            b"not a WAV".to_vec(),
        ] {
            store
                .write(&source.path().join("impulse.wav"), &bytes)
                .unwrap();
            assert!(
                bind_final_convolution_artifacts(&mut result, source.path(), &store, rate as f64)
                    .is_err()
            );
            assert!(result.metadata.final_convolution_sha256.is_none());
        }
        let bytes = mono_fir_bytes(&rounded, rate);
        store
            .write(&source.path().join("impulse.wav"), &bytes)
            .unwrap();
        bind_final_convolution_artifacts(&mut result, source.path(), &store, rate as f64).unwrap();
        let expected = ConvolutionResource {
            reference: "impulse.wav".into(),
            bytes: bytes.into(),
        }
        .sha256();
        assert_eq!(
            result.metadata.final_convolution_sha256.as_ref().unwrap()["impulse.wav"],
            Some(expected)
        );
    }
}

#[test]
fn final_store_binding_rejects_missing_or_invalid_convolution_reference() {
    let source = tempfile::tempdir().unwrap();
    let store = crate::artifacts::MemoryArtifactStore::default();
    for parameters in [
        serde_json::json!({}),
        serde_json::json!({"ir_file": null}),
        serde_json::json!({"ir_file": 42}),
        serde_json::json!({"ir_file": ""}),
        serde_json::json!({"ir_file": "  "}),
    ] {
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        result.channels = convolution_graph("impulse.wav").channels;
        result.channels.get_mut("left").unwrap().plugins[0].parameters = parameters;
        assert!(
            bind_final_convolution_artifacts(&mut result, source.path(), &store, 48_000.0).is_err(),
            "malformed convolution declaration was omitted from final evidence"
        );
        assert!(result.metadata.final_convolution_sha256.is_none());
    }
}

#[test]
fn final_store_binding_validates_resources_without_retained_taps() {
    use crate::artifacts::{ArtifactStore, MemoryArtifactStore};
    let source = tempfile::tempdir().unwrap();
    let store = MemoryArtifactStore::default();
    for rate in [44_100, 48_000, 96_000] {
        for bytes in [
            b"not a WAV".to_vec(),
            mono_fir_bytes(&[0.5], rate + 1),
            mono_fir_bytes(&[], rate),
            mono_fir_bytes(&[f32::NAN], rate),
            mono_fir_bytes(&[f32::INFINITY], rate),
        ] {
            let mut result = crate::test_fixtures::single_channel_room_result("left");
            result.channels = convolution_graph("impulse.wav").channels;
            result.channel_results.get_mut("left").unwrap().fir_coeffs = None;
            store
                .write(&source.path().join("impulse.wav"), &bytes)
                .unwrap();
            assert!(
                bind_final_convolution_artifacts(&mut result, source.path(), &store, rate as f64)
                    .is_err(),
                "invalid unretained resource was bound at {rate} Hz"
            );
            assert!(result.metadata.final_convolution_sha256.is_none());
        }
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        result.channels = convolution_graph("impulse.wav").channels;
        result.channel_results.get_mut("left").unwrap().fir_coeffs = None;
        let bytes = mono_fir_bytes(&[0.5, -0.25], rate);
        store
            .write(&source.path().join("impulse.wav"), &bytes)
            .unwrap();
        bind_final_convolution_artifacts(&mut result, source.path(), &store, rate as f64).unwrap();
        let expected = ConvolutionResource {
            reference: "impulse.wav".into(),
            bytes: bytes.into(),
        }
        .sha256();
        assert_eq!(
            result.metadata.final_convolution_sha256.as_ref().unwrap()["impulse.wav"],
            Some(expected)
        );
    }
}

#[test]
fn final_store_binding_rejects_fir_different_from_retained_acceptance_taps() {
    use crate::artifacts::{ArtifactStore, MemoryArtifactStore};
    let source = tempfile::tempdir().unwrap();
    let store = MemoryArtifactStore::default();
    store
        .write(
            &source.path().join("impulse.wav"),
            &mono_fir_bytes(&[0.5], 48_000),
        )
        .unwrap();
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channels = convolution_graph("impulse.wav").channels;
    result.channel_results.get_mut("left").unwrap().fir_coeffs = Some(vec![0.123456789]);
    let error =
        bind_final_convolution_artifacts(&mut result, source.path(), &store, 48_000.0).unwrap_err();
    assert!(error.to_string().contains("retained FIR"), "{error}");
    assert!(result.metadata.final_convolution_sha256.is_none());
}

#[test]
fn final_store_binding_rejects_replaced_source_and_survives_packaging() {
    use crate::artifacts::{ArtifactStore, MemoryArtifactStore};
    let store = MemoryArtifactStore::default();
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    let reference = "impulse.wav";
    let original = mono_fir_bytes(&[0.5], 48_000);
    store
        .write(&source.path().join(reference), &original)
        .unwrap();
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channels = convolution_graph(reference).channels;
    bind_final_convolution_artifacts(&mut result, source.path(), &store, 48_000.0).unwrap();
    let graph: DspGraph =
        serde_json::from_slice(&serde_json::to_vec(&result.to_dsp_chain_output()).unwrap())
            .unwrap();
    std::fs::write(source.path().join(reference), b"replacement").unwrap();
    let target = destination.path().join("room.yml");
    let error = export_dsp_chain_with_convolution_sidecars(
        &graph,
        ExportFormat::CamillaDsp,
        &target,
        48_000.0,
        source.path(),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("changed since workflow completion"),
        "{error}"
    );
    assert!(!target.exists());
    std::fs::write(source.path().join(reference), original).unwrap();
    std::fs::write(destination.path().join(reference), b"occupied").unwrap();
    let packaged = package_convolution_sidecars(&graph, source.path(), destination.path()).unwrap();
    assert_eq!(convolution_reference(&packaged), "impulse_002.wav");
    assert!(
        packaged
            .metadata
            .as_ref()
            .unwrap()
            .final_convolution_sha256
            .as_ref()
            .unwrap()
            .contains_key("impulse_002.wav")
    );
    export_dsp_chain_with_convolution_sidecars(
        &packaged,
        ExportFormat::CamillaDsp,
        &target,
        48_000.0,
        destination.path(),
    )
    .unwrap();
    assert!(export_dsp_chain(&graph, ExportFormat::CamillaDsp, &target, 48_000.0).is_err());
}

#[test]
fn missing_final_store_resource_cannot_be_bound_later_by_export() {
    let store = crate::artifacts::MemoryArtifactStore::default();
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channels = convolution_graph("missing.wav").channels;
    bind_final_convolution_artifacts(&mut result, source.path(), &store, 48_000.0).unwrap();
    assert_eq!(
        result.metadata.final_convolution_sha256.as_ref().unwrap()["missing.wav"],
        None
    );
    std::fs::write(source.path().join("missing.wav"), b"newly appeared").unwrap();
    let error = export_dsp_chain_with_convolution_sidecars(
        &result.to_dsp_chain_output(),
        ExportFormat::CamillaDsp,
        &destination.path().join("room.yml"),
        48_000.0,
        source.path(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("unbound"), "{error}");
}

#[test]
fn stale_package_hash_cannot_overwrite_existing_output() {
    use crate::export_formats::ExportPackageMember;
    let destination = tempfile::tempdir().unwrap();
    let output = destination.path().join("config.json");
    std::fs::write(&output, b"existing accepted config").unwrap();
    let mut package = ExportPackage::new(vec![
        ExportPackageMember::new("config.json", b"replacement config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse.wav", b"accepted impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    // Keep the recorded identity, but replace a later member's actual bytes.
    package.members[1].bytes = b"stale or replaced impulse".to_vec().into();
    let error = persist_export_package(&package, destination.path(), None).unwrap_err();
    assert!(
        error.to_string().contains("content hash mismatch"),
        "{error}"
    );
    assert_eq!(std::fs::read(&output).unwrap(), b"existing accepted config");
    assert!(!destination.path().join("impulse.wav").exists());
}

#[test]
fn mutated_package_paths_are_rejected_before_creating_destination() {
    use crate::export_formats::ExportPackageMember;
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("not_created");
    let mut member = ExportPackageMember::new("impulse.wav", vec![0_u8]).unwrap();
    member.relative_path = "../escaped.wav".into();
    let package = ExportPackage {
        members: vec![member],
    };
    assert!(persist_export_package(&package, &destination, None).is_err());
    assert!(!destination.exists());
    assert!(!directory.path().join("escaped.wav").exists());
}

#[test]
fn staged_export_is_rolled_back_when_native_publication_fails() {
    use crate::export_formats::ExportPackageMember;

    let parent = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir_in(parent.path()).unwrap();
    let destination = parent.path().join("deployed");
    std::fs::create_dir_all(&destination).unwrap();
    let staged_main = staging.path().join("room.yml");
    let staged_package = ExportPackage::new(vec![
        ExportPackageMember::new("room.yml", b"new config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse_002.wav", b"new impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    let _stage_rollback =
        persist_export_package(&staged_package, staging.path(), Some(Path::new("room.yml")))
            .unwrap();
    let destination_main = destination.join("room.yml");
    std::fs::write(&destination_main, b"prior config").unwrap();

    let error = publish_staged_export_package_with(&staged_main, &destination_main, || {
        anyhow::bail!("native bundle commit failed")
    })
    .unwrap_err();

    assert!(
        error.to_string().contains("external export was restored"),
        "{error:#}"
    );
    assert_eq!(std::fs::read(destination_main).unwrap(), b"prior config");
    assert!(!destination.join("impulse_002.wav").exists());
}

#[test]
fn external_transaction_recovers_old_root_at_each_publication_boundary() {
    for installed_stage in [0, 1, 2] {
        let (_native_dir, external_dir, native_output, _package) =
            interrupted_external_transaction_fixture();
        if installed_stage >= 1 {
            apply_journal_members(&native_output, external_dir.path(), true);
        }
        if installed_stage >= 2 {
            apply_journal_members(&native_output, external_dir.path(), false);
        }

        recover_pending_external_export_transaction(&native_output).unwrap();

        assert_eq!(
            std::fs::read(external_dir.path().join("room.yml")).unwrap(),
            b"prior config"
        );
        assert!(!external_dir.path().join("impulse.wav").exists());
        assert!(
            !external_export_journal_path(&native_output)
                .unwrap()
                .exists()
        );
    }
}

#[test]
fn native_bundle_export_publication_commits_or_restores_as_one_recoverable_unit() {
    use crate::export_formats::ExportPackageMember;

    let native_directory = tempfile::tempdir().unwrap();
    let external_directory = tempfile::tempdir().unwrap();
    let staging_directory = tempfile::tempdir().unwrap();
    let native_output = native_directory.path().join("dsp.json");
    let native_source = native_directory.path().join("candidate.json");
    let destination_main = external_directory.path().join("room.yml");
    let staged_main = staging_directory.path().join("room.yml");
    std::fs::write(&native_output, b"prior native graph").unwrap();
    std::fs::write(&native_source, b"next native graph").unwrap();
    std::fs::write(&destination_main, b"prior config").unwrap();
    let package = ExportPackage::new(vec![
        ExportPackageMember::new("room.yml", b"next config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse.wav", b"next impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    let _stage_rollback = persist_export_package(
        &package,
        staging_directory.path(),
        Some(Path::new("room.yml")),
    )
    .unwrap();

    let error = publish_staged_export_package_with_native_bundle(
        &staged_main,
        &destination_main,
        &native_output,
        &native_source,
        || anyhow::bail!("simulated native publication failure"),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("recovered against the resulting native root"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(&native_output).unwrap(),
        b"prior native graph"
    );
    assert_eq!(std::fs::read(&destination_main).unwrap(), b"prior config");
    assert!(!external_directory.path().join("impulse.wav").exists());

    publish_staged_export_package_with_native_bundle(
        &staged_main,
        &destination_main,
        &native_output,
        &native_source,
        || {
            crate::artifacts::write_file_atomically(&native_output, b"next native graph")?;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(std::fs::read(&destination_main).unwrap(), b"next config");
    assert_eq!(
        std::fs::read(external_directory.path().join("impulse.wav")).unwrap(),
        b"next impulse"
    );
    assert_eq!(std::fs::read(&native_output).unwrap(), b"next native graph");
    assert!(
        !external_export_journal_path(&native_output)
            .unwrap()
            .exists()
    );
}

#[test]
fn coupled_native_publication_rejects_a_changed_staged_graph() {
    let native_directory = tempfile::tempdir().unwrap();
    let external_directory = tempfile::tempdir().unwrap();
    let staging_directory = tempfile::tempdir().unwrap();
    let native_output = native_directory.path().join("dsp.json");
    let native_source = native_directory.path().join("candidate.json");
    let destination_main = external_directory.path().join("room.yml");
    let staged_main = staging_directory.path().join("room.yml");
    std::fs::write(&native_output, b"prior native graph").unwrap();
    std::fs::write(&native_source, b"next native graph").unwrap();
    std::fs::write(&destination_main, b"prior config").unwrap();
    let package = ExportPackage::new(vec![
        ExportPackageMember::new("room.yml", b"next config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse.wav", b"next impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    let _stage_rollback = persist_export_package(
        &package,
        staging_directory.path(),
        Some(Path::new("room.yml")),
    )
    .unwrap();

    let error = publish_staged_export_package_with_native_bundle(
            &staged_main,
            &destination_main,
            &native_output,
            &native_source,
            || {
                std::fs::write(&native_source, b"changed after external intent")?;
                crate::output_bundle::publish_output_bundle_from_during_external_transaction_with_source_recovery(
                    &native_source,
                    &native_output,
                )
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
                Ok(())
            },
        )
        .unwrap_err();

    assert!(
        format!("{error:#}").contains("does not match the external transaction journal"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(&native_output).unwrap(),
        b"prior native graph"
    );
    assert_eq!(std::fs::read(&destination_main).unwrap(), b"prior config");
    assert!(!external_directory.path().join("impulse.wav").exists());
    assert!(
        !external_export_journal_path(&native_output)
            .unwrap()
            .exists()
    );
}

#[test]
fn external_transaction_finishes_when_new_native_root_was_committed() {
    let (native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    apply_journal_members(&native_output, external_dir.path(), false);
    std::fs::write(&native_output, b"new native graph").unwrap();

    recover_pending_external_export_transaction(&native_output).unwrap();

    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"new config"
    );
    assert_eq!(
        std::fs::read(external_dir.path().join("impulse.wav")).unwrap(),
        b"new impulse"
    );
    assert!(
        !external_export_journal_path(&native_output)
            .unwrap()
            .exists()
    );
    drop(native_dir);
}

#[test]
fn external_transaction_fails_closed_on_unknown_root_or_external_bytes() {
    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    std::fs::write(&native_output, b"concurrent native graph").unwrap();
    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();
    assert!(
        error.to_string().contains("changed independently"),
        "{error:#}"
    );
    assert!(
        external_export_journal_path(&native_output)
            .unwrap()
            .exists()
    );
    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"prior config"
    );

    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    apply_journal_members(&native_output, external_dir.path(), false);
    std::fs::write(external_dir.path().join("room.yml"), b"concurrent export").unwrap();
    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();
    assert!(
        error.to_string().contains("changed independently"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"concurrent export"
    );
}

#[test]
fn equal_previous_and_next_native_hashes_still_reject_an_independent_root() {
    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    let journal_path = external_export_journal_path(&native_output).unwrap();
    let bytes = std::fs::read(&journal_path).unwrap();
    let mut journal: ExternalExportTransactionJournal = serde_json::from_slice(&bytes).unwrap();
    journal.native_previous_sha256 = Some(journal.native_next_sha256.clone());
    std::fs::write(&journal_path, serde_json::to_vec(&journal).unwrap()).unwrap();
    std::fs::write(&native_output, b"independent native root").unwrap();

    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();

    assert!(
        error.to_string().contains("changed independently"),
        "{error:#}"
    );
    assert!(journal_path.exists());
    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"prior config"
    );
}

#[test]
fn external_transaction_journal_rejects_unknown_fields() {
    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    let journal_path = external_export_journal_path(&native_output).unwrap();
    let bytes = std::fs::read(&journal_path).unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("future_field".to_string(), serde_json::json!(true));
    std::fs::write(&journal_path, serde_json::to_vec(&value).unwrap()).unwrap();

    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();

    assert!(
        error.to_string().contains("journal is invalid"),
        "{error:#}"
    );
    assert!(journal_path.exists());
    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"prior config"
    );

    let member = serde_json::json!({
        "relative_path": "impulse.wav",
        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "size_bytes": 0,
        "staged_file": "next/00001.member",
        "is_main": false,
        "existed_identical": false,
        "installed_by_transaction": false,
        "future_member_field": true
    });
    assert!(
        serde_json::from_value::<ExternalExportJournalMember>(member).is_err(),
        "unknown member metadata must be rejected"
    );
}

#[test]
fn external_transaction_validates_previous_main_backup_before_restoring() {
    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    apply_journal_members(&native_output, external_dir.path(), false);
    let journal_bytes =
        std::fs::read(external_export_journal_path(&native_output).unwrap()).unwrap();
    let journal: ExternalExportTransactionJournal = serde_json::from_slice(&journal_bytes).unwrap();
    let backup = native_output
        .parent()
        .unwrap()
        .join(journal.transaction_directory)
        .join(journal.previous_main_file.unwrap());
    std::fs::write(&backup, b"corrupted prior config").unwrap();

    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("backup failed integrity validation"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(external_dir.path().join("room.yml")).unwrap(),
        b"new config"
    );
    assert!(
        external_export_journal_path(&native_output)
            .unwrap()
            .exists()
    );
}

#[test]
fn external_transaction_preserves_member_when_install_marker_is_ambiguous() {
    let (_native_dir, external_dir, native_output, _package) =
        interrupted_external_transaction_fixture();
    let journal_path = external_export_journal_path(&native_output).unwrap();
    let journal_bytes = std::fs::read(&journal_path).unwrap();
    let journal: ExternalExportTransactionJournal = serde_json::from_slice(&journal_bytes).unwrap();
    let member = journal
        .members
        .iter()
        .find(|member| !member.is_main)
        .unwrap();
    let transaction = native_output
        .parent()
        .unwrap()
        .join(&journal.transaction_directory);
    let staged = std::fs::read(transaction.join(&member.staged_file)).unwrap();
    crate::output_bundle::external_journal::install_external_member(
        &external_dir.path().join(&member.relative_path),
        &staged,
    )
    .unwrap();

    let error = recover_pending_external_export_transaction(&native_output).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("ambiguous installation ownership"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read(external_dir.path().join("impulse.wav")).unwrap(),
        b"new impulse"
    );
    assert!(journal_path.exists());
}

#[test]
fn external_export_sidecar_conflict_preserves_prior_main() {
    use crate::export_formats::ExportPackageMember;

    let parent = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir_in(parent.path()).unwrap();
    let destination = parent.path().join("deployed");
    std::fs::create_dir_all(&destination).unwrap();
    let package = ExportPackage::new(vec![
        ExportPackageMember::new("room.yml", b"new config".to_vec()).unwrap(),
        ExportPackageMember::new("impulse.wav", b"new impulse".to_vec()).unwrap(),
    ])
    .unwrap();
    let _stage_rollback =
        persist_export_package(&package, staging.path(), Some(Path::new("room.yml"))).unwrap();
    let destination_main = destination.join("room.yml");
    std::fs::write(&destination_main, b"prior config").unwrap();
    std::fs::write(destination.join("impulse.wav"), b"unrelated bytes").unwrap();

    let error = publish_staged_export_package_with(
        &staging.path().join("room.yml"),
        &destination_main,
        || panic!("native commit must not run after sidecar preflight fails"),
    )
    .unwrap_err();

    assert!(error.to_string().contains("different bytes"), "{error:#}");
    assert_eq!(std::fs::read(destination_main).unwrap(), b"prior config");
    assert_eq!(
        std::fs::read(destination.join("impulse.wav")).unwrap(),
        b"unrelated bytes"
    );
}
use roomeq_model::{ChannelDspChain, PluginConfigWrapper, default_config_version};
use serde_json::json;
use std::collections::HashMap;

fn graph_with_plugins(plugins: Vec<PluginConfigWrapper>) -> DspGraph {
    DspGraph {
        version: default_config_version(),
        artifact_bundle_schema_version: None,
        deployed_source_curves: Default::default(),
        global_plugins: Vec::new(),
        channels: HashMap::from([(
            "left".to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: "left".to_string(),
                plugins,
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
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
            },
        )]),
        metadata: None,
        correction_decisions: None,
    }
}

fn convolution_graph(reference: &str) -> DspGraph {
    graph_with_plugins(vec![PluginConfigWrapper {
        plugin_type: "convolution".to_string(),
        parameters: json!({"ir_file": reference}),
    }])
}

fn convolution_reference(graph: &DspGraph) -> &str {
    graph.channels["left"].plugins[0].parameters["ir_file"]
        .as_str()
        .unwrap()
}

#[test]
fn export_dsp_chain_persists_rendered_content() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("room.yml");
    let graph = graph_with_plugins(vec![PluginConfigWrapper {
        plugin_type: "gain".to_string(),
        parameters: json!({"gain_db": -1.5}),
    }]);

    export_dsp_chain(&graph, ExportFormat::CamillaDsp, &path, 48_000.0).unwrap();

    let rendered = std::fs::read_to_string(path).unwrap();
    assert!(rendered.contains("samplerate: 48000"));
}

#[test]
fn package_convolution_sidecars_loads_rewrites_and_persists_resource() {
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    std::fs::write(source.path().join("impulse.wav"), b"new impulse").unwrap();
    std::fs::write(destination.path().join("impulse.wav"), b"occupied").unwrap();

    let packaged = package_convolution_sidecars(
        &convolution_graph("impulse.wav"),
        source.path(),
        destination.path(),
    )
    .unwrap();

    assert_eq!(convolution_reference(&packaged), "impulse_002.wav");
    assert_eq!(
        std::fs::read(destination.path().join("impulse_002.wav")).unwrap(),
        b"new impulse"
    );
}

#[test]
fn export_with_convolution_sidecars_persists_complete_package() {
    let source = tempfile::tempdir().unwrap();
    let destination = tempfile::tempdir().unwrap();
    std::fs::write(source.path().join("impulse.wav"), b"impulse").unwrap();
    let path = destination.path().join("room.yml");

    export_dsp_chain_with_convolution_sidecars(
        &convolution_graph("impulse.wav"),
        ExportFormat::CamillaDsp,
        &path,
        48_000.0,
        source.path(),
    )
    .unwrap();

    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("impulse.wav")
    );
    assert_eq!(
        std::fs::read(destination.path().join("impulse.wav")).unwrap(),
        b"impulse"
    );

    export_dsp_chain_with_convolution_sidecars(
        &convolution_graph("impulse.wav"),
        ExportFormat::CamillaDsp,
        &path,
        48_000.0,
        source.path(),
    )
    .unwrap();

    let mut names = std::fs::read_dir(destination.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect::<Vec<_>>();
    names.sort();
    assert_eq!(names, ["impulse.wav", "room.yml"]);
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("impulse.wav")
    );
}
