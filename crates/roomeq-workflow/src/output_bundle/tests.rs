
use crate::artifacts::ArtifactBundleStaging;
use crate::artifacts::sha256_hex;
use crate::artifacts::write_file_atomically;
use roomeq_model::DspGraph;
use roomeq_model::IrWaveform;
use std::io;
use std::path::Path;
use std::path::PathBuf;

use super::capture::capture_bundle_content_identity;
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::BUNDLE_DIRECTORY_LOCK_FILE_NAME;
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::IR_F64_MAGIC;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MAX_IR_DISPLAY_POINTS;
use super::consts::MEASUREMENTS_INDEX_FILENAME;
use super::consts::RUN_LOG_FILENAME;
use super::consts::RUN_MANIFEST_FILENAME;
use super::consts::bundle_transaction_path;
use super::consts::canonical_output_path_for_lock;
use super::consts::manifest_path_for;
use super::consts::run_log_path_for;
use super::copy::copy_existing_asset_tree;
use super::copy::copy_manifested_member;
use super::extract::extract_measurements_to_assets_with_index_writer;
use super::frozen_output_bundle::FrozenOutputBundle;
use super::load::load_manifest;
use super::load::load_output_bundle;
use super::load::load_output_bundle_frozen;
use super::load::load_output_bundle_frozen_with_hooks;
#[cfg(test)]
use super::load::load_output_bundle_with_hook;
use super::helpers::assets_dir_for;
use super::helpers::io_invalid;
use super::helpers::resolve_convolution_path;
use super::helpers::slim_graph_identity_and_validate_ledger;
use super::helpers::transaction_directory;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::publish::publish_output_bundle_from;
use super::publish::publish_output_bundle_from_if_previous;
use super::publish::publish_output_bundle_from_with_expectation;
use super::read::read_bounded_file;
use super::read::read_convolution_bytes;
use super::read::read_ir_csv_bytes;
use super::recover::recover_output_bundle_transactions;
use super::recover::recover_pending_bundle;
use super::save::save_output_bundle;
use super::save::save_output_bundle_using;
use super::save::save_output_bundle_using_hooks;
use super::save::save_output_bundle_using_hooks_and_assets;
use super::save::save_output_bundle_with_resources;
use super::save::save_output_bundle_with_resources_and_prepare;
#[cfg(not(unix))]
use super::sync::sync_directory;
#[cfg(unix)]
use super::sync::sync_directory;
use super::types::BundleDestinationExpectation;
use super::types::BundleFileRecord;
use super::types::BundleHooks;
use super::types::BundleManifest;
use super::types::BundleTransactionJournal;
use super::types::OutputBundleVerification;
use super::validate::validate_extraction_complete;
use super::write::write_bundle_manifest;
use super::write::write_ir_csv;
use super::write::write_json_file;

#[cfg(test)]
pub(super) fn publish_output_bundle_from_with_hook(
    source_output_path: &Path,
    destination_output_path: &Path,
    after_source_validation: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> Result<(), Box<dyn std::error::Error>> {
    publish_output_bundle_from_with_expectation(
        source_output_path,
        destination_output_path,
        after_source_validation,
        BundleDestinationExpectation::Any,
    )
}

#[test]
fn output_lock_releases_before_a_duplicate_descriptor_closes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("room.json");
    let owner = lock_output_bundle_paths(&[&path]).unwrap();
    let inherited = owner.0[0].try_clone().unwrap();
    assert_eq!(
        lock_output_bundle_paths(&[&path]).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    drop(owner);
    let next = lock_output_bundle_paths(&[&path])
        .expect("a descriptor inherited during spawn must not extend the owner's lock");
    drop(inherited);
    assert_eq!(
        lock_output_bundle_paths(&[&path]).unwrap_err().kind(),
        io::ErrorKind::WouldBlock,
        "closing the old descriptor cannot release the new owner's lock"
    );
    drop(next);
}

#[test]
fn canonical_output_lock_serializes_relative_aliases_and_keeps_lock_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let canonical = dir.path().join("room.json");
    let relative_alias = dir.path().join("unused/../room.json");
    let first = lock_output_bundle_paths(&[&canonical]).expect("first path lock");
    let contention = lock_output_bundle_paths(&[&relative_alias])
        .expect_err("relative aliases share one canonical destination lock");
    assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
    drop(first);

    let reopened = lock_output_bundle_paths(&[&relative_alias])
        .expect("lock is reusable after the first owner exits");
    assert_eq!(reopened.0.len(), 1);
    drop(reopened);
    assert!(
        std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| entry.file_name() == BUNDLE_DIRECTORY_LOCK_FILE_NAME)
    );
}

#[cfg(unix)]
#[test]
fn output_lock_resolves_parent_symlinks_before_dotdot() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    std::fs::create_dir_all(&a).unwrap();
    std::fs::create_dir_all(b.join("c")).unwrap();
    symlink(b.join("c"), a.join("link")).expect("create parent symlink");

    // OS path traversal follows the symlink and then applies `..`, so
    // this alias names b/dsp.json rather than a/dsp.json.
    let symlink_parent_alias = a.join("link/../dsp.json");
    let actual_destination = b.join("dsp.json");
    let first = lock_output_bundle_paths(&[&symlink_parent_alias])
        .expect("lock symlink-parent destination");
    let contention = lock_output_bundle_paths(&[&actual_destination])
        .expect_err("symlink-parent alias resolves to the same output directory");
    assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
    drop(first);
}

#[test]
fn output_lock_serializes_distinct_and_case_variant_names_in_one_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let first_path = dir.path().join("DSP.json");
    let case_variant = dir.path().join("dsp.json");
    let first = lock_output_bundle_paths(&[&first_path]).expect("first directory lock");
    let contention = lock_output_bundle_paths(&[&case_variant])
        .expect_err("one directory lock also covers case aliases and absent roots");
    assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
    drop(first);
}

#[test]
fn output_lock_deduplicates_case_aliased_parent_directories() {
    let dir = tempfile::tempdir().expect("tempdir");
    let upper_parent = dir.path().join("Parent");
    std::fs::create_dir_all(&upper_parent).expect("create parent");
    let lower_parent = dir.path().join("parent");
    let upper_probe = upper_parent.join("identity-probe");
    let lower_probe = lower_parent.join("identity-probe");
    std::fs::write(&upper_probe, b"same directory probe").expect("write probe");
    if std::fs::metadata(&lower_parent).is_err()
        || !same_file::is_same_file(&upper_probe, &lower_probe).unwrap_or(false)
    {
        // Case-sensitive filesystems treat these as separate directories.
        return;
    }

    let upper_output = upper_parent.join("first.json");
    let lower_output = lower_parent.join("second.json");
    let both_aliases = lock_output_bundle_paths(&[&upper_output, &lower_output])
        .expect("one operation should deduplicate aliases of one directory");
    assert_eq!(both_aliases.0.len(), 1);
    drop(both_aliases);

    let first = lock_output_bundle_paths(&[&upper_output]).expect("first alias lock");
    let contention = lock_output_bundle_paths(&[&lower_output])
        .expect_err("case-aliased parent must contend on one fixed sibling lock");
    assert_eq!(contention.kind(), io::ErrorKind::WouldBlock);
    drop(first);
}

#[test]
fn bundle_directory_lock_name_is_reserved_from_output_roots() {
    let dir = tempfile::tempdir().expect("tempdir");
    let reserved = dir.path().join(BUNDLE_DIRECTORY_LOCK_FILE_NAME);
    let error = canonical_output_path_for_lock(&reserved)
        .expect_err("output cannot replace the persistent lock inode");
    assert!(error.to_string().contains("reserved"));
}

#[test]
fn output_lock_rejects_case_alias_of_reserved_lock_when_supported() {
    let dir = tempfile::tempdir().expect("tempdir");
    let room = dir.path().join("room.json");
    let first = lock_output_bundle_paths(&[&room]).expect("create directory lock");
    drop(first);

    let reserved = dir.path().join(BUNDLE_DIRECTORY_LOCK_FILE_NAME);
    let case_alias = dir
        .path()
        .join(BUNDLE_DIRECTORY_LOCK_FILE_NAME.to_ascii_uppercase());
    if !same_file::is_same_file(&reserved, &case_alias).unwrap_or(false) {
        // Case-sensitive filesystems do not treat this name as an alias.
        return;
    }

    let error = lock_output_bundle_paths(&[&case_alias])
        .expect_err("case alias cannot replace the persistent lock inode");
    assert!(error.to_string().contains("reserved bundle directory lock"));
}

#[cfg(unix)]
#[test]
fn output_lock_rejects_hard_link_alias_of_reserved_lock() {
    let dir = tempfile::tempdir().expect("tempdir");
    let room = dir.path().join("room.json");
    let first = lock_output_bundle_paths(&[&room]).expect("create directory lock");
    drop(first);

    let reserved = dir.path().join(BUNDLE_DIRECTORY_LOCK_FILE_NAME);
    let hard_link = dir.path().join("hard-linked-room.json");
    std::fs::hard_link(&reserved, &hard_link).expect("hard-link reserved lock");
    let error = lock_output_bundle_paths(&[&hard_link])
        .expect_err("hard link cannot alias the persistent lock inode");
    assert!(error.to_string().contains("reserved bundle directory lock"));
}

#[cfg(unix)]
#[test]
fn output_lock_refuses_a_symlink_lock_file() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("tempdir");
    let lock_target = dir.path().join("lock-target");
    std::fs::write(&lock_target, b"not a lock").unwrap();
    symlink(
        &lock_target,
        dir.path().join(BUNDLE_DIRECTORY_LOCK_FILE_NAME),
    )
    .expect("create lock symlink");
    let output = dir.path().join("room.json");
    let error = lock_output_bundle_paths(&[&output])
        .expect_err("a symlink must not redirect the advisory lock");
    assert!(error.to_string().contains("regular file"));
}

#[test]
fn long_ir_bundle_has_bounded_display_and_bit_exact_full_rate_evidence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output_path = dir.path().join("dsp.json");
    let count = 131_072;
    let mut ir = IrWaveform {
        time_ms: (0..count)
            .map(|index| -0.123_456_789_012_3 + index as f64 / 48.0)
            .collect(),
        amplitude: vec![-1.234_567_890_123_456e-120; count],
    };
    ir.amplitude[117] = -0.1;
    ir.amplitude[48_123] = 1.0;
    ir.amplitude[count - 1] = -0.0;
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").unwrap().pre_ir = Some(ir.clone());
    let files = save_output_bundle(&mut output, &output_path).expect("save long IR bundle");
    let assets = assets_dir_for(&output_path);
    let display_path = assets.join("L__pre_ir_display.csv");
    let source_path = assets.join("L__pre_ir.ir64");
    assert!(files.contains(&"L__pre_ir_display.csv".to_string()));
    assert!(files.contains(&"L__pre_ir.ir64".to_string()));
    let display_bytes = std::fs::read(display_path).unwrap();
    let display = read_ir_csv_bytes(&display_bytes, "display").unwrap();
    assert!(display.time_ms.len() <= MAX_IR_DISPLAY_POINTS);
    for index in [117, 48_123] {
        assert!(
            display
                .time_ms
                .iter()
                .zip(&display.amplitude)
                .any(|(&time, &value)| {
                    time == ir.time_ms[index] && value == ir.amplitude[index]
                })
        );
    }
    assert_eq!(
        std::fs::metadata(source_path).unwrap().len(),
        (16 + 16 * count) as u64
    );
    let restored = load_output_bundle(&output_path).expect("load lossless full-rate evidence");
    let restored = restored.channels["L"].pre_ir.as_ref().unwrap();
    assert_eq!(restored.time_ms.len(), count);
    for (actual, expected) in restored
        .time_ms
        .iter()
        .chain(&restored.amplitude)
        .zip(ir.time_ms.iter().chain(&ir.amplitude))
    {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn ir64_reader_refuses_truncation_overflow_and_nonfinite_evidence() {
    let mut invalid = IR_F64_MAGIC.to_vec();
    assert!(read_ir_csv_bytes(&invalid, "truncated header").is_err());
    invalid.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(read_ir_csv_bytes(&invalid, "overflow count").is_err());
    invalid.truncate(8);
    invalid.extend_from_slice(&1_u64.to_le_bytes());
    invalid.extend_from_slice(&0.0_f64.to_le_bytes());
    assert!(read_ir_csv_bytes(&invalid, "truncated sample").is_err());
    invalid.extend_from_slice(&f64::NAN.to_le_bytes());
    assert!(read_ir_csv_bytes(&invalid, "nonfinite sample").is_err());
}

#[test]
fn native_ir_sidecar_preserves_tails_and_time_origin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("native.csv");
    let ir = IrWaveform {
        time_ms: vec![-0.1234567890123, 0.2098765443210333],
        amplitude: vec![0.1234567890123456, -1.234567890123456e-12],
    };
    write_ir_csv(&path, &ir).expect("save native IR");
    let bytes = read_bounded_file(&path, MAX_BUNDLE_MEMBER_BYTES, "IR CSV").expect("read saved IR");
    let restored = read_ir_csv_bytes(&bytes, "native.csv").expect("reload native IR");
    assert_eq!(restored.time_ms, ir.time_ms);
    assert_eq!(restored.amplitude, ir.amplitude);
}
use roomeq_model::CurveData;

fn curve(freq: Vec<f64>, spl: Vec<f64>) -> CurveData {
    CurveData {
        freq,
        spl,
        phase: None,
        norm_range: None,
        noise_floor_db: None,
        coherence: None,
    }
}

#[test]
fn assets_dir_uses_stem_files() {
    assert_eq!(
        assets_dir_for(Path::new("/tmp/out/dsp.json")),
        PathBuf::from("/tmp/out/dsp_files")
    );
    assert_eq!(
        assets_dir_for(Path::new("dsp.json")),
        PathBuf::from("./dsp_files")
    );
    assert_eq!(
        manifest_path_for(Path::new("/tmp/out/dsp.json")),
        PathBuf::from("/tmp/out/dsp_files/manifest.json")
    );
    assert_eq!(
        run_log_path_for(Path::new("/tmp/out/dsp.json")),
        PathBuf::from("/tmp/out/dsp_files/roomeq.log")
    );
}

#[test]
fn conditional_publish_refuses_a_destination_changed_after_identity_capture() {
    let dir = tempfile::tempdir().expect("tempdir");
    let staged = dir.path().join("staged/room.json");
    let destination = dir.path().join("canonical/room.json");
    let mut candidate = DspGraph::new("1");
    candidate.add_channel("front_left", Vec::new());
    save_output_bundle(&mut candidate, &staged).expect("save candidate bundle");

    let mut prior = DspGraph::new("1");
    prior.add_channel("front_left", Vec::new());
    save_output_bundle(&mut prior, &destination).expect("save prior bundle");
    let expected_prior = capture_bundle_content_identity(&destination, true)
        .expect("capture prior identity")
        .expect("prior bundle exists");

    let mut changed = DspGraph::new("1");
    changed.add_channel("front_right", Vec::new());
    save_output_bundle(&mut changed, &destination).expect("replace prior output");
    let changed_graph = std::fs::read(&destination).expect("changed canonical graph");
    let changed_manifest_path =
        assets_dir_for(&destination).join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
    let changed_manifest =
        std::fs::read(&changed_manifest_path).expect("changed canonical manifest");

    let error = publish_output_bundle_from_if_previous(&staged, &destination, Some(expected_prior))
        .expect_err("conditional A11 publication must refuse a stale recovery intent");
    assert!(error.to_string().contains("changed since"));
    assert_eq!(
        std::fs::read(&destination).expect("canonical graph remains changed"),
        changed_graph
    );
    assert_eq!(
        std::fs::read(&changed_manifest_path).expect("canonical manifest remains changed"),
        changed_manifest
    );
    assert!(!bundle_transaction_path(&destination).exists());
}

#[test]
fn bundle_extracts_curves_and_keeps_plugins() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    let chain = output.channels.get_mut("L").expect("channel");
    chain.initial_curve = Some(curve(vec![100.0, 1000.0], vec![80.0, 81.0]));
    chain.final_curve = Some(curve(vec![100.0, 1000.0], vec![79.0, 80.0]));
    chain.pre_ir = Some(IrWaveform {
        time_ms: vec![0.0, 0.1],
        amplitude: vec![1.0, 0.5],
    });
    output.deployed_source_curves.insert(
        "L".to_string(),
        curve(vec![100.0, 1000.0], vec![79.5, 80.5]),
    );

    let files = save_output_bundle(&mut output, &output_path).expect("save bundle");

    assert!(output_path.is_file(), "slim JSON must exist");
    assert!(
        output.channels["L"].initial_curve.is_none(),
        "curves must be stripped from JSON"
    );
    assert!(
        output.channels["L"].pre_ir.is_none(),
        "IRs must be stripped from JSON"
    );
    assert!(
        output.deployed_source_curves.is_empty(),
        "deployed curves must be stripped from JSON"
    );
    assert!(
        output.channels["L"].plugins.is_empty(),
        "plugins stay in JSON (empty fixture)"
    );
    let assets = assets_dir_for(&output_path);
    assert!(assets.join("L__initial.csv").is_file());
    assert!(assets.join("L__final.csv").is_file());
    assert!(assets.join("L__pre_ir.csv").is_file());
    assert!(assets.join("deployed__L.csv").is_file());
    assert!(files.contains(&"L__initial.csv".to_string()));
    let slim = std::fs::read(&output_path).expect("read slim JSON");
    let full_csv = std::fs::read(assets.join("L__initial.csv")).expect("read csv");
    assert!(
        slim.len() < full_csv.len() + 500,
        "slim JSON should stay small, got {} bytes",
        slim.len()
    );
}

#[test]
fn bundle_roundtrip_restores_curves_and_ir() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    let chain = output.channels.get_mut("L").expect("channel");
    let source_curve = CurveData {
        freq: vec![123.45678901234567, 2345.678901234567],
        spl: vec![80.12345678901235, 81.23456789012345],
        phase: Some(vec![12.3456789012345, -23.456789012345]),
        norm_range: Some((100.1234567890123, 19000.98765432109)),
        noise_floor_db: Some(vec![20.12345678901235, 21.23456789012345]),
        coherence: Some(vec![0.9123456789012345, 0.9876543210987654]),
    };
    chain.initial_curve = Some(source_curve.clone());
    chain.post_ir = Some(IrWaveform {
        time_ms: vec![0.0, 0.1],
        amplitude: vec![1.0, 0.5],
    });
    output
        .deployed_source_curves
        .insert("L".to_string(), source_curve.clone());

    save_output_bundle(&mut output, &output_path).expect("save bundle");
    assert!(output.channels["L"].initial_curve.is_none());
    let assets = assets_dir_for(&output_path);

    let restored = load_output_bundle(&output_path).expect("load bundle");
    let initial = restored.channels["L"]
        .initial_curve
        .as_ref()
        .expect("initial curve restored");
    assert_eq!(initial.freq, source_curve.freq);
    assert_eq!(initial.spl, source_curve.spl);
    assert_eq!(
        initial.phase.as_ref().expect("phase restored"),
        source_curve.phase.as_ref().expect("phase source")
    );
    assert_eq!(
        initial.norm_range,
        source_curve.norm_range,
        "curve sidecar was {}",
        std::fs::read_to_string(assets.join("L__initial.csv.json")).unwrap()
    );
    assert_eq!(initial.noise_floor_db, source_curve.noise_floor_db);
    assert_eq!(initial.coherence, source_curve.coherence);
    let post_ir = restored.channels["L"]
        .post_ir
        .as_ref()
        .expect("post IR restored");
    assert_eq!(post_ir.amplitude, vec![1.0, 0.5]);
    assert_eq!(restored.deployed_source_curves["L"].freq, source_curve.freq);
    assert_eq!(restored.deployed_source_curves["L"].spl, source_curve.spl);
    assert_eq!(
        restored.deployed_source_curves["L"].norm_range,
        source_curve.norm_range
    );
    assert_eq!(
        restored.deployed_source_curves["L"].noise_floor_db,
        source_curve.noise_floor_db
    );
    assert_eq!(
        restored.deployed_source_curves["L"].coherence,
        source_curve.coherence
    );
}

#[test]
fn legacy_embedded_output_loads_without_index() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("legacy.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").expect("channel").initial_curve =
        Some(curve(vec![100.0], vec![80.0]));
    crate::output::save_dsp_chain(&output, &output_path).expect("save legacy");

    let restored = load_output_bundle(&output_path).expect("load legacy");
    assert_eq!(
        restored.channels["L"]
            .initial_curve
            .as_ref()
            .expect("embedded curve kept")
            .spl,
        vec![80.0]
    );
}

#[test]
fn failed_index_write_rejects_extraction_instead_of_publishing_partial_bundle() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").expect("channel").initial_curve =
        Some(curve(vec![100.0, 1000.0], vec![80.0, 81.0]));

    let extracted = extract_measurements_to_assets_with_index_writer(
        &mut output,
        dir.path(),
        &mut |path, value| {
            if path
                .file_name()
                .is_some_and(|name| name == MEASUREMENTS_INDEX_FILENAME)
            {
                return Err(io::Error::other("simulated index write failure"));
            }
            write_json_file(path, value)
        },
    );

    assert!(output.channels["L"].initial_curve.is_none());
    assert!(
        validate_extraction_complete(&output, &extracted).is_err(),
        "a missing index must stop publication even if member files were written"
    );
}

fn existing_bundle_fixture(output_path: &Path) -> (Vec<u8>, PathBuf) {
    let mut prior = DspGraph::new("prior");
    prior.add_channel("L", Vec::new());
    crate::output::save_dsp_chain(&prior, output_path).expect("write prior graph");
    let assets = assets_dir_for(output_path);
    std::fs::create_dir_all(&assets).expect("create prior support");
    std::fs::write(assets.join("preserved.wav"), b"prior support").expect("write support sentinel");
    (
        std::fs::read(output_path).expect("read prior graph"),
        assets,
    )
}

#[test]
fn malformed_measurements_leave_the_previous_bundle_unchanged() {
    let malformed = [
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0],
            phase: None,
            norm_range: None,
            noise_floor_db: None,
            coherence: None,
        },
        CurveData {
            freq: vec![100.0, 90.0],
            spl: vec![80.0, 81.0],
            phase: None,
            norm_range: None,
            noise_floor_db: None,
            coherence: None,
        },
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0, 81.0],
            phase: Some(vec![0.0]),
            norm_range: None,
            noise_floor_db: None,
            coherence: None,
        },
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0, f64::NAN],
            phase: None,
            norm_range: None,
            noise_floor_db: None,
            coherence: None,
        },
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0, 81.0],
            phase: None,
            norm_range: None,
            noise_floor_db: None,
            coherence: Some(vec![0.9]),
        },
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0, 81.0],
            phase: None,
            norm_range: None,
            noise_floor_db: None,
            coherence: Some(vec![0.9, 1.1]),
        },
        CurveData {
            freq: vec![100.0, 200.0],
            spl: vec![80.0, 81.0],
            phase: None,
            norm_range: Some((1000.0, 500.0)),
            noise_floor_db: None,
            coherence: None,
        },
    ];
    for curve_data in malformed {
        let dir = tempfile::tempdir().expect("temp dir");
        let output_path = dir.path().join("dsp.json");
        let (old_root, assets) = existing_bundle_fixture(&output_path);
        let mut replacement = DspGraph::new("replacement");
        replacement.add_channel("L", Vec::new());
        replacement.channels.get_mut("L").unwrap().initial_curve = Some(curve_data);

        assert!(save_output_bundle(&mut replacement, &output_path).is_err());
        assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
        assert_eq!(
            std::fs::read(assets.join("preserved.wav")).unwrap(),
            b"prior support"
        );
        assert!(
            replacement.channels["L"].initial_curve.is_some(),
            "failed save must retain malformed in-memory data for diagnosis"
        );
    }
}

#[test]
fn malformed_ir_leaves_the_previous_bundle_unchanged() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut replacement = DspGraph::new("replacement");
    replacement.add_channel("L", Vec::new());
    replacement.channels.get_mut("L").unwrap().pre_ir = Some(IrWaveform {
        time_ms: vec![0.0, 0.1],
        amplitude: vec![1.0],
    });

    assert!(save_output_bundle(&mut replacement, &output_path).is_err());
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert!(replacement.channels["L"].pre_ir.is_some());
}

#[test]
fn failed_publication_boundaries_preserve_the_previous_root_and_support() {
    for failing_boundary in 1..=3 {
        let dir = tempfile::tempdir().expect("temp dir");
        let output_path = dir.path().join("dsp.json");
        let (old_root, assets) = existing_bundle_fixture(&output_path);
        let mut replacement = DspGraph::new("replacement");
        replacement.add_channel("L", Vec::new());
        replacement
            .channels
            .get_mut("L")
            .expect("channel")
            .initial_curve = Some(curve(vec![100.0], vec![75.0]));

        let mut rename_count = 0;
        let result = save_output_bundle_using(
            &mut replacement,
            &output_path,
            &mut |from, to| {
                rename_count += 1;
                if rename_count == failing_boundary {
                    Err(io::Error::other("simulated rename failure"))
                } else {
                    std::fs::rename(from, to)
                }
            },
            &mut |path, bytes| {
                if failing_boundary == 3 {
                    Err(io::Error::other("simulated root replacement failure"))
                } else {
                    write_file_atomically(path, bytes)
                }
            },
        );

        assert!(result.is_err(), "boundary {failing_boundary} should fail");
        assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
        assert_eq!(
            std::fs::read(assets.join("preserved.wav")).unwrap(),
            b"prior support"
        );
        assert!(!bundle_transaction_path(&output_path).exists());
        assert!(
            replacement.channels["L"].initial_curve.is_some(),
            "failed save must not mutate the caller's graph"
        );
    }
}

#[test]
fn journal_parent_sync_failure_keeps_recovery_data_until_recovery() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut replacement = DspGraph::new("replacement");
    replacement.add_channel("L", Vec::new());
    let mut sync_calls = 0;
    let result = save_output_bundle_using_hooks(
        &mut replacement,
        &output_path,
        &mut |from, to| std::fs::rename(from, to),
        &mut |path, bytes| write_file_atomically(path, bytes),
        &mut |path, bytes| write_file_atomically(path, bytes),
        &mut |path| {
            sync_calls += 1;
            if sync_calls == 1 {
                Err(io::Error::other("simulated parent directory sync failure"))
            } else {
                sync_directory(path)
            }
        },
    );

    assert!(result.is_err());
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    let journal_path = bundle_transaction_path(&output_path);
    let journal: BundleTransactionJournal =
        serde_json::from_slice(&std::fs::read(&journal_path).unwrap()).unwrap();
    let transaction_root = transaction_directory(dir.path(), &journal.transaction_directory)
        .expect("retained recovery directory");
    assert!(transaction_root.join("previous_output.json").is_file());

    recover_pending_bundle(&output_path).expect("recover after failed journal sync");
    assert!(!journal_path.exists());
    assert!(!transaction_root.exists());
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

#[test]
fn journal_write_failure_cleans_unpublished_transaction_data() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut replacement = DspGraph::new("replacement");
    replacement.add_channel("L", Vec::new());
    let result = save_output_bundle_using_hooks(
        &mut replacement,
        &output_path,
        &mut |from, to| std::fs::rename(from, to),
        &mut |path, bytes| write_file_atomically(path, bytes),
        &mut |_path, _bytes| Err(io::Error::other("simulated journal write failure")),
        &mut |path: &Path| sync_directory(path),
    );

    assert!(result.is_err());
    assert!(!bundle_transaction_path(&output_path).exists());
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert!(std::fs::read_dir(dir.path()).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".autoeq-bundle-")
    }));
}

#[test]
fn recovery_rejects_corrupted_previous_output_backup_before_mutating_bundle() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut next = DspGraph::new("next");
    next.add_channel("L", Vec::new());
    let next_root = serde_json::to_vec_pretty(&next).unwrap();
    std::fs::write(&output_path, &next_root).unwrap();

    let staging = ArtifactBundleStaging::new(dir.path()).expect("transaction staging");
    let transaction_root = staging.root().to_path_buf();
    std::fs::write(
        transaction_root.join("previous_output.json"),
        b"corrupt backup",
    )
    .unwrap();
    let generation = transaction_root
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let transaction_root = staging.keep();
    let journal = BundleTransactionJournal {
        schema_version: BUNDLE_MANIFEST_SCHEMA_VERSION,
        transaction_directory: generation.clone(),
        generation,
        had_assets: true,
        had_output: true,
        old_output_sha256: Some(sha256_hex(&old_root)),
        new_output_sha256: sha256_hex(&next_root),
    };
    write_file_atomically(
        &bundle_transaction_path(&output_path),
        &serde_json::to_vec(&journal).unwrap(),
    )
    .unwrap();

    let error = recover_pending_bundle(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("prior output backup failed integrity")
    );
    assert_eq!(std::fs::read(&output_path).unwrap(), next_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert!(bundle_transaction_path(&output_path).exists());
    assert!(transaction_root.exists());
}

#[test]
fn invalid_graph_does_not_replace_the_previous_bundle() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut invalid = DspGraph::new("1");

    assert!(save_output_bundle(&mut invalid, &output_path).is_err());
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

fn convolution_graph(reference: &str, expected_sha256: &str) -> DspGraph {
    let mut output = DspGraph::new("1");
    output.add_channel(
        "L",
        vec![roomeq_model::Plugin {
            kind: "convolution".to_string(),
            parameters: serde_json::json!({"ir_file": reference}),
        }],
    );
    output.metadata = Some(
        serde_json::from_value(serde_json::json!({
            "pre_score": 0.0,
            "post_score": 0.0,
            "algorithm": "fixture",
            "iterations": 0,
            "timestamp": "fixture",
            "final_convolution_sha256": serde_json::Map::from_iter([(
                reference.to_owned(),
                serde_json::Value::String(expected_sha256.to_owned()),
            )]),
        }))
        .expect("optimization metadata"),
    );
    output
}

const PUBLICATION_CHILD_ENV: &str = "ROOMEQ_BUNDLE_CRASH_TEST_CHILD";
const PUBLICATION_PHASE_ENV: &str = "ROOMEQ_BUNDLE_CRASH_TEST_PHASE";
const PUBLICATION_READY_ENV: &str = "ROOMEQ_BUNDLE_CRASH_TEST_READY_FILE";
const PUBLICATION_SOURCE_ENV: &str = "ROOMEQ_BUNDLE_CRASH_TEST_SOURCE_FILE";
const PUBLICATION_DESTINATION_ENV: &str = "ROOMEQ_BUNDLE_CRASH_TEST_DESTINATION_FILE";
const PUBLICATION_PHASES: &[&str] = &[
    "previous_output_backup_synced",
    "stage_assets_synced",
    "transaction_root_synced",
    "journal_written",
    "journal_parent_synced",
    "previous_assets_renamed",
    "candidate_assets_installed",
    "assets_parent_synced",
    "root_written",
    "root_parent_synced",
    "transaction_directory_removed",
    "journal_removed",
    "cleanup_parent_synced",
];

struct ChildProcessGuard(Option<std::process::Child>);

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn test_float_pcm_wav(samples: &[f32]) -> Vec<u8> {
    let data_len =
        u32::try_from(std::mem::size_of_val(samples)).expect("fixture PCM length fits a WAV chunk");
    let sample_rate = 48_000_u32;
    let data_capacity =
        usize::try_from(data_len).expect("fixture PCM length fits this host's address space");
    let mut bytes = Vec::with_capacity(44 + data_capacity);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36_u32 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&3_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4_u16.to_le_bytes());
    bytes.extend_from_slice(&32_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn save_process_recovery_fixture(
    output_path: &Path,
    version: &str,
    frequencies_hz: [f64; 2],
    levels_db: [f64; 2],
    pcm_samples: &[f32],
) -> (FrozenOutputBundle, BundleManifest) {
    let source_assets = output_path.with_file_name(format!(
        "{}-source-assets",
        output_path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("fixture output has a UTF-8 file stem")
    ));
    std::fs::create_dir_all(&source_assets).expect("create fixture source assets");
    let pcm = test_float_pcm_wav(pcm_samples);
    std::fs::write(source_assets.join("impulse.wav"), &pcm).expect("write fixture convolution PCM");
    let pcm_sha256 = sha256_hex(&pcm);
    let mut graph = convolution_graph("impulse.wav", &pcm_sha256);
    graph.version = version.to_string();
    graph
        .channels
        .get_mut("L")
        .expect("fixture channel")
        .initial_curve = Some(curve(frequencies_hz.to_vec(), levels_db.to_vec()));
    save_output_bundle_with_resources(&mut graph, output_path, &source_assets)
        .expect("save manifested fixture bundle");

    let frozen = load_output_bundle_frozen(output_path).expect("load fixture bundle");
    let resource_path = frozen.output().channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("bound fixture resource path");
    let resource = frozen
        .resource(resource_path)
        .expect("fixture resource is captured");
    assert_eq!(resource.bytes(), pcm);
    assert_eq!(resource.sha256(), pcm_sha256);
    let manifest = load_manifest(&assets_dir_for(output_path))
        .expect("read fixture manifest")
        .expect("fixture manifest exists");
    (frozen, manifest)
}

fn assert_recovered_generation(
    output_path: &Path,
    expected: &FrozenOutputBundle,
    expected_manifest: &BundleManifest,
) {
    let recovered = load_output_bundle_frozen(output_path).expect("recover native bundle");
    assert_eq!(
        recovered.verification(),
        OutputBundleVerification::ManifestVerified
    );
    assert_eq!(recovered.slim_graph_bytes(), expected.slim_graph_bytes());
    assert_eq!(recovered.raw_graph_sha256(), expected.raw_graph_sha256());
    assert_eq!(
        sha256_hex(recovered.slim_graph_bytes()),
        recovered.raw_graph_sha256()
    );
    assert_eq!(recovered.output().version, expected.output().version);
    let recovered_curve = recovered.output().channels["L"]
        .initial_curve
        .as_ref()
        .expect("recovered curve");
    let expected_curve = expected.output().channels["L"]
        .initial_curve
        .as_ref()
        .expect("expected curve");
    assert_eq!(recovered_curve.freq, expected_curve.freq);
    assert_eq!(recovered_curve.spl, expected_curve.spl);

    let recovered_reference = recovered.output().channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("recovered convolution reference");
    let expected_reference = expected.output().channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("expected convolution reference");
    assert_eq!(recovered_reference, expected_reference);
    let recovered_resource = recovered
        .resource(recovered_reference)
        .expect("recovered convolution PCM");
    let expected_resource = expected
        .resource(expected_reference)
        .expect("expected convolution PCM");
    assert_eq!(recovered_resource.sha256(), expected_resource.sha256());
    assert_eq!(recovered_resource.bytes(), expected_resource.bytes());

    let recovered_manifest = load_manifest(&assets_dir_for(output_path))
        .expect("read recovered manifest")
        .expect("recovered manifest exists");
    assert_eq!(recovered_manifest.graph_sha256, expected.raw_graph_sha256());
    assert_eq!(recovered_manifest.files, expected_manifest.files);
}

fn kill_child_at_publication_phase(
    phase: &str,
    source_path: &Path,
    destination_path: &Path,
    ready_path: &Path,
) {
    let executable = std::env::current_exe().expect("current test executable");
    let child = std::process::Command::new(executable)
        .arg("--exact")
        .arg("output_bundle::tests::publication_child_process_pause_helper")
        .arg("--nocapture")
        .arg("--test-threads=1")
        .env(PUBLICATION_CHILD_ENV, "1")
        .env(PUBLICATION_PHASE_ENV, phase)
        .env(PUBLICATION_READY_ENV, ready_path)
        .env(PUBLICATION_SOURCE_ENV, source_path)
        .env(PUBLICATION_DESTINATION_ENV, destination_path)
        .spawn()
        .expect("start child publication process");
    let mut child = ChildProcessGuard(Some(child));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        if ready_path.is_file() {
            let marker =
                std::fs::read_to_string(ready_path).expect("read child publication barrier marker");
            assert_eq!(
                marker.trim_end(),
                phase,
                "child reached a different publication phase"
            );
            let process = child.0.as_mut().expect("child process remains owned");
            process.kill().expect("kill child at publication barrier");
            let status = process.wait().expect("wait for killed child");
            assert!(
                !status.success(),
                "child should have been killed at {phase}"
            );
            child.0.take();
            return;
        }
        if let Some(status) = child
            .0
            .as_mut()
            .expect("child process remains owned")
            .try_wait()
            .expect("check child process")
        {
            panic!("child exited before publication barrier {phase}: {status}");
        }
        if std::time::Instant::now() >= deadline {
            let process = child.0.as_mut().expect("child process remains owned");
            let _ = process.kill();
            let _ = process.wait();
            child.0.take();
            panic!("child did not reach publication barrier {phase}");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn publication_child_process_pause_helper() {
    if std::env::var(PUBLICATION_CHILD_ENV).as_deref() != Ok("1") {
        return;
    }
    let source_path = PathBuf::from(
        std::env::var_os(PUBLICATION_SOURCE_ENV).expect("candidate source path is provided"),
    );
    let destination_path = PathBuf::from(
        std::env::var_os(PUBLICATION_DESTINATION_ENV)
            .expect("publication destination path is provided"),
    );
    let mut candidate = load_output_bundle(&source_path).expect("load candidate bundle");
    let source_assets = assets_dir_for(&source_path);
    let mut prepare = |_: &mut DspGraph, _: &Path| Ok(());
    let mut rename = |from: &Path, to: &Path| std::fs::rename(from, to);
    let mut write_root = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut write_journal = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut sync_parent = |path: &Path| sync_directory(path);
    let mut hooks = BundleHooks {
        prepare: &mut prepare,
        rename: &mut rename,
        write_root: &mut write_root,
        write_journal: &mut write_journal,
        sync_parent: &mut sync_parent,
    };
    save_output_bundle_using_hooks_and_assets(
        &mut candidate,
        &destination_path,
        Some(&source_assets),
        true,
        &mut hooks,
    )
    .expect("child publication should pause before returning");
    panic!("child publication returned without reaching its requested barrier");
}

#[test]
fn process_death_at_each_publication_boundary_recovers_one_complete_generation() {
    for phase in PUBLICATION_PHASES {
        let directory = tempfile::tempdir().expect("temporary fixture root");
        let destination_dir = directory.path().join("destination");
        let candidate_dir = directory.path().join("candidate");
        std::fs::create_dir_all(&destination_dir).expect("create destination directory");
        std::fs::create_dir_all(&candidate_dir).expect("create candidate directory");
        let destination_path = destination_dir.join("dsp.json");
        let candidate_path = candidate_dir.join("dsp.json");
        let ready_path = directory.path().join(format!("{phase}.ready"));
        let (previous, previous_manifest) = save_process_recovery_fixture(
            &destination_path,
            "previous-generation",
            [90.0, 180.0],
            [78.0, 81.0],
            &[0.25, -0.5, 0.125],
        );
        let (candidate, candidate_manifest) = save_process_recovery_fixture(
            &candidate_path,
            "candidate-generation",
            [125.0, 250.0],
            [83.0, 79.0],
            &[-0.75, 0.33, 0.11],
        );

        kill_child_at_publication_phase(phase, &candidate_path, &destination_path, &ready_path);

        let journal_path = bundle_transaction_path(&destination_path);
        let before_journal = matches!(
            *phase,
            "previous_output_backup_synced" | "stage_assets_synced" | "transaction_root_synced"
        );
        let journal_removed = matches!(*phase, "journal_removed" | "cleanup_parent_synced");
        assert_eq!(
            journal_path.is_file(),
            !before_journal && !journal_removed,
            "unexpected journal state after child death at {phase}"
        );
        let journal_transaction_root = if journal_path.is_file() {
            let journal: BundleTransactionJournal = serde_json::from_slice(
                &std::fs::read(&journal_path).expect("read interrupted journal"),
            )
            .expect("parse interrupted journal");
            Some(
                transaction_directory(&destination_dir, &journal.transaction_directory)
                    .expect("validate interrupted transaction path"),
            )
        } else {
            None
        };

        let committed = matches!(
            *phase,
            "root_written"
                | "root_parent_synced"
                | "transaction_directory_removed"
                | "journal_removed"
                | "cleanup_parent_synced"
        );
        let (expected, expected_manifest) = if committed {
            (&candidate, &candidate_manifest)
        } else {
            (&previous, &previous_manifest)
        };
        assert_recovered_generation(&destination_path, expected, expected_manifest);
        recover_output_bundle_transactions(&destination_path)
            .expect("second recovery is idempotent");
        let recovered_again =
            load_output_bundle_frozen(&destination_path).expect("load after second recovery");
        assert_recovered_generation(&destination_path, expected, expected_manifest);
        assert_eq!(
            recovered_again.slim_graph_bytes(),
            expected.slim_graph_bytes(),
            "second load changed the selected generation at {phase}"
        );
        assert!(
            !journal_path.exists(),
            "journal remains after recovery at {phase}"
        );

        let transaction_directories = std::fs::read_dir(&destination_dir)
            .expect("list destination directory")
            .collect::<std::io::Result<Vec<_>>>()
            .expect("read every destination directory entry")
            .into_iter()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".autoeq-bundle-")
                    && entry.file_type().is_ok_and(|kind| kind.is_dir())
            })
            .map(|entry| entry.path())
            .collect::<Vec<_>>();
        if before_journal {
            assert!(
                transaction_directories.iter().any(|path| path.is_dir()),
                "a killed pre-journal staging directory should remain unowned at {phase}"
            );
        } else {
            assert!(
                transaction_directories.is_empty(),
                "recovery left a transaction directory at {phase}"
            );
        }
        if let Some(transaction_root) = journal_transaction_root {
            assert!(
                !transaction_root.exists(),
                "recovery left the journal-owned directory at {phase}"
            );
        }

        let relocated_path = directory.path().join("relocated/dsp.json");
        publish_output_bundle_from(&destination_path, &relocated_path)
            .expect("relocate recovered generation");
        assert_recovered_generation(&relocated_path, expected, expected_manifest);
        let relocated =
            load_output_bundle_frozen(&relocated_path).expect("load relocated generation");
        assert_eq!(
            relocated.slim_graph_bytes(),
            expected.slim_graph_bytes(),
            "relocation changed the selected root at {phase}"
        );
    }
}

#[test]
fn resource_save_rewrites_references_and_load_verifies_resource_hashes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let source_assets = dir.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let bytes = b"fixture FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), bytes).expect("write FIR");
    let hash = sha256_hex(bytes);
    let mut output = convolution_graph("impulse.wav", &hash);

    save_output_bundle_with_resources(&mut output, &output_path, &source_assets)
        .expect("save resource bundle");

    let reference = format!("resources/{hash}.wav");
    assert_eq!(
        output.channels["L"].plugins[0].parameters["ir_file"],
        reference
    );
    assert_eq!(
        &output
            .metadata
            .as_ref()
            .unwrap()
            .final_convolution_sha256
            .as_ref()
            .unwrap()[&reference],
        &Some(hash.clone())
    );
    let bundle_assets = assets_dir_for(&output_path);
    assert_eq!(
        std::fs::read(bundle_assets.join(&reference)).expect("bundled FIR"),
        bytes
    );
    let restored = load_output_bundle(&output_path).expect("load resource bundle");
    assert_eq!(
        restored.channels["L"].plugins[0].parameters["ir_file"],
        reference
    );

    std::fs::write(bundle_assets.join(&reference), b"tampered").expect("tamper FIR");
    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(
        error.to_string().contains("integrity validation"),
        "{error}"
    );
}

#[test]
fn frozen_bundle_exposes_manifest_bound_graph_identity_and_resource_bytes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let source_assets = dir.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let fir_bytes = b"frozen FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), fir_bytes).expect("write FIR");
    let fir_hash = sha256_hex(fir_bytes);
    let mut output = convolution_graph("impulse.wav", &fir_hash);
    output.channels.get_mut("L").unwrap().initial_curve =
        Some(curve(vec![30.25, 50.5, 100.75], vec![80.0, 81.0, 79.0]));
    save_output_bundle_with_resources(&mut output, &output_path, &source_assets)
        .expect("save resource bundle");
    let reference = output.channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("rewritten resource reference")
        .to_owned();

    let frozen = load_output_bundle_frozen(&output_path).expect("load frozen bundle");
    assert_eq!(
        frozen.verification(),
        OutputBundleVerification::ManifestVerified
    );
    assert_eq!(
        frozen.raw_graph_sha256(),
        sha256_hex(frozen.slim_graph_bytes())
    );
    let slim_graph: DspGraph =
        serde_json::from_slice(frozen.slim_graph_bytes()).expect("parse captured slim graph");
    assert_eq!(
        frozen.slim_graph_identity(),
        &slim_graph_identity_and_validate_ledger(&slim_graph).expect("slim identity")
    );
    let restored_curve = frozen.output().channels["L"]
        .initial_curve
        .as_ref()
        .expect("hydrated curve");
    assert_eq!(restored_curve.freq, vec![30.25, 50.5, 100.75]);
    assert_eq!(restored_curve.spl, vec![80.0, 81.0, 79.0]);
    let resource = frozen.resource(&reference).expect("frozen FIR resource");
    assert_eq!(resource.relative_path(), reference);
    assert_eq!(resource.sha256(), fir_hash);
    assert_eq!(resource.bytes(), fir_bytes);
}

#[test]
fn frozen_loader_parses_the_exact_bytes_captured_before_path_replacement() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let source_assets = dir.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let fir_bytes = b"captured FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), fir_bytes).expect("write FIR");
    let fir_hash = sha256_hex(fir_bytes);
    let expected_curve = curve(vec![30.25, 50.5, 100.75], vec![80.0, 81.0, 79.0]);
    let mut output = convolution_graph("impulse.wav", &fir_hash);
    output.channels.get_mut("L").unwrap().initial_curve = Some(expected_curve.clone());
    save_output_bundle_with_resources(&mut output, &output_path, &source_assets)
        .expect("save resource bundle");

    let assets = assets_dir_for(&output_path);
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(assets.join(MEASUREMENTS_INDEX_FILENAME)).expect("read index"),
    )
    .expect("parse index");
    let metadata_name = index["channels"]["L"]["initial_curve_metadata"]
        .as_str()
        .expect("curve metadata path")
        .to_owned();
    let fir_name = output.channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("rewritten resource reference")
        .to_owned();

    let frozen = load_output_bundle_frozen_with_hooks(
        &output_path,
        |_| Ok(()),
        |assets| {
            std::fs::write(assets.join(MEASUREMENTS_INDEX_FILENAME), b"{}")
                .expect("replace measurement index");
            std::fs::write(assets.join(&metadata_name), b"{}").expect("replace metadata");
            std::fs::write(assets.join("L__initial.csv"), b"changed CSV").expect("replace CSV");
            std::fs::write(assets.join(&fir_name), b"changed FIR").expect("replace FIR");
            Ok(())
        },
    )
    .expect("parse the captured bundle snapshot");

    let restored_curve = frozen.output().channels["L"]
        .initial_curve
        .as_ref()
        .expect("hydrated curve");
    assert_eq!(restored_curve.freq, expected_curve.freq);
    assert_eq!(restored_curve.spl, expected_curve.spl);
    assert_eq!(
        frozen.resource(&fir_name).expect("captured FIR").bytes(),
        fir_bytes
    );
    assert_eq!(
        std::fs::read(assets.join(&fir_name)).unwrap(),
        b"changed FIR"
    );
}

#[test]
fn frozen_slim_identity_rejects_stale_ledger_payload_and_evidence() {
    let mut graph = DspGraph::new("1");
    graph.artifact_bundle_schema_version = Some(BUNDLE_MANIFEST_SCHEMA_VERSION);
    graph.add_channel("L", Vec::new());
    crate::final_ledger::finalize_output_ledger(
        &mut graph,
        &[],
        &crate::final_ledger::ReconciliationEvents::default(),
    )
    .expect("finalize ledger");
    let identity = slim_graph_identity_and_validate_ledger(&graph).expect("valid ledger");
    graph
        .correction_decisions
        .as_mut()
        .unwrap()
        .acceptance_evidence = Some(roomeq_model::acceptance_evidence::AcceptanceEvidence::new(
        serde_json::json!({"diagnostic": "bound to the slim graph"}),
        &identity.fingerprint,
    ));
    assert_eq!(
        slim_graph_identity_and_validate_ledger(&graph).expect("valid evidence"),
        identity
    );

    let mut bad_payload = graph.clone();
    bad_payload
        .correction_decisions
        .as_mut()
        .unwrap()
        .payload_binding
        .as_mut()
        .unwrap()
        .sha256 = "0".repeat(64);
    let error = slim_graph_identity_and_validate_ledger(&bad_payload).unwrap_err();
    assert!(error.to_string().contains("payload binding"), "{error}");

    let mut bad_evidence = graph;
    let ledger = bad_evidence.correction_decisions.as_mut().unwrap();
    ledger.payload_binding = None;
    ledger.acceptance_evidence = Some(roomeq_model::acceptance_evidence::AcceptanceEvidence::new(
        serde_json::json!({"diagnostic": "bound to another graph"}),
        "different-graph",
    ));
    let error = slim_graph_identity_and_validate_ledger(&bad_evidence).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("acceptance evidence does not match the canonical slim graph"),
        "identity was {}: {error}",
        identity.fingerprint
    );
}

#[test]
fn frozen_loader_marks_unmanifested_legacy_graph_unverified() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("legacy.json");
    let mut graph = DspGraph::new("legacy");
    graph.add_channel("L", Vec::new());
    std::fs::write(
        &output_path,
        serde_json::to_vec_pretty(&graph).expect("serialize graph"),
    )
    .expect("write legacy output");

    let frozen = load_output_bundle_frozen(&output_path).expect("load legacy output");

    assert_eq!(
        frozen.verification(),
        OutputBundleVerification::LegacyUnverified
    );
    assert!(frozen.resources().next().is_none());
}

#[test]
fn resource_save_failures_leave_the_previous_bundle_unchanged() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let source_assets = dir.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    std::fs::write(source_assets.join("impulse.wav"), b"actual FIR").expect("write FIR");
    let mut output = convolution_graph("impulse.wav", "incorrect-final-hash");

    let error =
        save_output_bundle_with_resources(&mut output, &output_path, &source_assets).unwrap_err();

    assert!(error.to_string().contains("SHA-256 validation"), "{error}");
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert_eq!(
        output.channels["L"].plugins[0].parameters["ir_file"], "impulse.wav",
        "the input graph is unchanged when resource binding fails"
    );
}

#[test]
fn basic_bundle_save_refuses_unowned_convolution_resources() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let mut output = convolution_graph("missing.wav", "unused");

    let error = save_output_bundle(&mut output, &output_path).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("save_output_bundle_with_resources")
    );
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

#[test]
fn resource_prepare_callback_runs_after_refs_are_bound_and_can_abort_commit() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let source_assets = dir.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let bytes = b"fixture FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), bytes).expect("write FIR");
    let hash = sha256_hex(bytes);
    let mut output = convolution_graph("impulse.wav", &hash);
    let mut saw_bound_candidate = false;

    let error = save_output_bundle_with_resources_and_prepare(
        &mut output,
        &output_path,
        &source_assets,
        &mut |candidate, staged_assets| {
            let reference = candidate.channels["L"].plugins[0].parameters["ir_file"]
                .as_str()
                .expect("rewritten reference");
            assert_eq!(reference, format!("resources/{hash}.wav"));
            assert_eq!(std::fs::read(staged_assets.join(reference)).unwrap(), bytes);
            saw_bound_candidate = true;
            Err(io_invalid("test preparation failure").into())
        },
    )
    .unwrap_err();

    assert!(saw_bound_candidate);
    assert!(error.to_string().contains("test preparation failure"));
    assert_eq!(std::fs::read(&output_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert_eq!(
        output.channels["L"].plugins[0].parameters["ir_file"], "impulse.wav",
        "the source graph is only replaced after commit"
    );
}

#[test]
fn bundle_copy_publish_preserves_exact_graph_bytes_and_resource_bindings() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let source_path = source.path().join("dsp.json");
    let destination_path = destination.path().join("dsp.json");
    let source_assets = source.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let bytes = b"fixture FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), bytes).expect("write FIR");
    let mut output = convolution_graph("impulse.wav", &sha256_hex(bytes));
    save_output_bundle_with_resources(&mut output, &source_path, &source_assets)
        .expect("save source bundle");
    let expected_root = std::fs::read(&source_path).expect("source root");

    publish_output_bundle_from(&source_path, &destination_path).expect("publish exact bundle");

    assert_eq!(std::fs::read(&destination_path).unwrap(), expected_root);
    let restored = load_output_bundle(&destination_path).expect("load published bundle");
    assert_eq!(
        restored.channels["L"].plugins[0].parameters["ir_file"],
        output.channels["L"].plugins[0].parameters["ir_file"]
    );
}

#[test]
fn publishing_bundle_to_same_path_validates_without_relocking() {
    let dir = tempfile::tempdir().expect("output dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("same-path publication");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    let before = std::fs::read(&output_path).expect("read saved bundle");

    publish_output_bundle_from(&output_path, &output_path)
        .expect("same-path publication validates as a no-op");

    assert_eq!(std::fs::read(&output_path).unwrap(), before);
    assert!(load_output_bundle_frozen(&output_path).is_ok());
}

#[test]
fn same_path_conditional_publish_still_checks_recorded_identity() {
    let dir = tempfile::tempdir().expect("output dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("same-path conditional publication");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    let before = std::fs::read(&output_path).expect("read saved bundle");
    let mut wrong_identity = capture_bundle_content_identity(&output_path, true)
        .expect("capture bundle identity")
        .expect("bundle exists");
    wrong_identity.graph_sha256 = "0".repeat(64);

    let error =
        publish_output_bundle_from_if_previous(&output_path, &output_path, Some(wrong_identity))
            .expect_err("same-path conditional publish must validate its expected identity");

    assert!(error.to_string().contains("changed since"), "{error}");
    assert_eq!(std::fs::read(&output_path).unwrap(), before);
}

#[test]
fn bundle_copy_publish_rejects_source_root_mutation_before_replacing_destination() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let source_path = source.path().join("dsp.json");
    let destination_path = destination.path().join("dsp.json");
    let mut source_graph = DspGraph::new("source");
    source_graph.add_channel("L", Vec::new());
    save_output_bundle(&mut source_graph, &source_path).expect("save source bundle");
    let (old_root, old_assets) = existing_bundle_fixture(&destination_path);

    let error =
        publish_output_bundle_from_with_hook(&source_path, &destination_path, |source_root, _| {
            std::fs::write(source_root, b"changed source graph")
        })
        .unwrap_err();

    assert!(
        error.to_string().contains("source graph changed"),
        "{error}"
    );
    assert_eq!(std::fs::read(&destination_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(old_assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

#[test]
fn bundle_copy_publish_rejects_resource_mutation_before_replacing_destination() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let source_path = source.path().join("dsp.json");
    let destination_path = destination.path().join("dsp.json");
    let source_assets = source.path().join("run-assets");
    std::fs::create_dir_all(&source_assets).expect("source assets");
    let fir_bytes = b"fixture FIR bytes";
    std::fs::write(source_assets.join("impulse.wav"), fir_bytes).expect("write FIR");
    let mut source_graph = convolution_graph("impulse.wav", &sha256_hex(fir_bytes));
    save_output_bundle_with_resources(&mut source_graph, &source_path, &source_assets)
        .expect("save source bundle");
    let resource = source_graph.channels["L"].plugins[0].parameters["ir_file"]
        .as_str()
        .expect("rewritten resource reference")
        .to_owned();
    let (old_root, old_assets) = existing_bundle_fixture(&destination_path);

    let error =
        publish_output_bundle_from_with_hook(&source_path, &destination_path, |_, assets| {
            std::fs::write(assets.join(resource), b"changed FIR")
        })
        .unwrap_err();

    assert!(
        error.to_string().contains("copied source support files"),
        "{error}"
    );
    assert_eq!(std::fs::read(&destination_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(old_assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

#[test]
fn manifested_member_copy_never_stages_past_the_declared_size() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let expected_bytes = b"old";
    std::fs::write(source.path().join("resource.wav"), b"new resource grew").unwrap();
    let record = BundleFileRecord {
        size_bytes: expected_bytes.len() as u64,
        sha256: sha256_hex(expected_bytes),
    };

    let error = copy_manifested_member(
        source.path(),
        destination.path(),
        Path::new("resource.wav"),
        &record,
    )
    .unwrap_err();

    assert!(error.to_string().contains("changed during copy"));
    assert!(
        std::fs::metadata(destination.path().join("resource.wav"))
            .unwrap()
            .len()
            <= record.size_bytes
    );
}

#[test]
fn bundle_copy_publish_rejects_unlisted_source_files_before_commit() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let source_path = source.path().join("dsp.json");
    let destination_path = destination.path().join("dsp.json");
    let mut source_graph = DspGraph::new("source");
    source_graph.add_channel("L", Vec::new());
    save_output_bundle(&mut source_graph, &source_path).expect("save source bundle");
    let (old_root, old_assets) = existing_bundle_fixture(&destination_path);

    let error =
        publish_output_bundle_from_with_hook(&source_path, &destination_path, |_, assets| {
            std::fs::write(assets.join("unlisted.bin"), vec![0_u8; 1024])
        })
        .unwrap_err();

    assert!(
        error.to_string().contains("copied source support files"),
        "{error}"
    );
    assert_eq!(std::fs::read(&destination_path).unwrap(), old_root);
    assert_eq!(
        std::fs::read(old_assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
}

#[test]
fn legacy_scratch_copy_refuses_oversized_members_before_copying_them() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    let path = source.path().join("large.bin");
    let file = std::fs::File::create(&path).expect("create sparse file");
    file.set_len(MAX_BUNDLE_MEMBER_BYTES + 1)
        .expect("set sparse file size");

    let error =
        copy_existing_asset_tree(source.path(), destination.path(), false, None).unwrap_err();

    assert!(error.to_string().contains("member exceeds"), "{error}");
    assert!(!destination.path().join("large.bin").exists());
}

#[test]
fn marked_graph_cannot_copy_support_without_its_manifest() {
    let source = tempfile::tempdir().expect("source dir");
    let destination = tempfile::tempdir().expect("destination dir");
    std::fs::write(source.path().join("response.csv"), b"1,2\n").unwrap();

    let error =
        copy_existing_asset_tree(source.path(), destination.path(), true, None).unwrap_err();

    assert!(
        error.to_string().contains("missing its integrity manifest"),
        "{error}"
    );
    assert!(!destination.path().join("response.csv").exists());
}

#[test]
fn load_recovers_a_crash_after_support_swap_before_root_replace() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let (old_root, assets) = existing_bundle_fixture(&output_path);
    let old_hash = sha256_hex(&old_root);
    let mut next = DspGraph::new("next");
    next.add_channel("L", Vec::new());
    let next_bytes = serde_json::to_vec_pretty(&serde_json::to_value(&next).unwrap()).unwrap();
    let next_hash = sha256_hex(&next_bytes);

    let transaction = ArtifactBundleStaging::new(dir.path()).expect("transaction staging");
    let transaction_root = transaction.root().to_path_buf();
    let generation = transaction_root
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let next_assets = transaction_root.join("next_assets");
    std::fs::create_dir(&next_assets).unwrap();
    std::fs::write(next_assets.join("new.wav"), b"new support").unwrap();
    write_bundle_manifest(&next_assets, &generation, &next.version, &next_hash).unwrap();
    std::fs::rename(&assets, transaction_root.join("previous_assets")).unwrap();
    std::fs::rename(&next_assets, &assets).unwrap();
    let transaction_root = transaction.keep();
    let journal = BundleTransactionJournal {
        schema_version: BUNDLE_MANIFEST_SCHEMA_VERSION,
        transaction_directory: generation.clone(),
        generation,
        had_assets: true,
        had_output: true,
        old_output_sha256: Some(old_hash),
        new_output_sha256: next_hash,
    };
    write_file_atomically(
        &bundle_transaction_path(&output_path),
        &serde_json::to_vec(&journal).unwrap(),
    )
    .unwrap();

    let recovered = load_output_bundle(&output_path).expect("recover prior bundle");
    assert_eq!(recovered.version, "prior");
    assert_eq!(
        std::fs::read(assets.join("preserved.wav")).unwrap(),
        b"prior support"
    );
    assert!(!bundle_transaction_path(&output_path).exists());
    assert!(!transaction_root.exists());
}

#[test]
fn manifest_rejects_changed_graph_or_member_but_ignores_mutable_run_files() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").expect("channel").initial_curve =
        Some(curve(vec![100.0], vec![80.0]));
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    let assets = assets_dir_for(&output_path);
    std::fs::write(assets.join(RUN_LOG_FILENAME), "later run log").unwrap();
    std::fs::write(assets.join(RUN_MANIFEST_FILENAME), "later run manifest").unwrap();
    assert!(load_output_bundle(&output_path).is_ok());

    std::fs::write(assets.join("L__initial.csv"), b"freq,spl\\n100,0\\n").unwrap();
    assert!(
        load_output_bundle(&output_path).is_err(),
        "changed support bytes must be rejected before overlays are restored"
    );
}

#[test]
fn manifested_loader_rechecks_the_bytes_after_manifest_verification() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").expect("channel").initial_curve =
        Some(curve(vec![100.0], vec![80.0]));
    save_output_bundle(&mut output, &output_path).expect("save bundle");

    let error = load_output_bundle_with_hook(&output_path, |assets| {
        std::fs::write(assets.join(MEASUREMENTS_INDEX_FILENAME), b"{}")
    })
    .expect_err("index mutation after manifest validation must fail closed");
    assert!(
        error
            .to_string()
            .contains("measurement index failed artifact bundle integrity"),
        "{error}"
    );
}

#[test]
fn manifested_curve_parser_uses_rechecked_sidecar_bytes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    output.channels.get_mut("L").expect("channel").initial_curve =
        Some(curve(vec![100.0], vec![80.0]));
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    let assets = assets_dir_for(&output_path);
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(assets.join(MEASUREMENTS_INDEX_FILENAME)).expect("read index"),
    )
    .expect("parse index");
    let metadata_name = index["channels"]["L"]["initial_curve_metadata"]
        .as_str()
        .expect("metadata sidecar name")
        .to_owned();

    let error = load_output_bundle_with_hook(&output_path, |assets| {
        std::fs::write(assets.join(metadata_name), b"{}")
    })
    .expect_err("metadata mutation after manifest validation must fail closed");
    assert!(
        error
            .to_string()
            .contains("curve metadata sidecar failed artifact bundle integrity"),
        "{error}"
    );
}

#[test]
fn new_bundle_marker_requires_manifest_and_unknown_marker_fails_closed() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    assert_eq!(output.artifact_bundle_schema_version, Some(1));

    std::fs::remove_file(assets_dir_for(&output_path).join(ARTIFACT_BUNDLE_MANIFEST_FILENAME))
        .expect("remove required manifest");
    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires a missing artifact bundle manifest")
    );

    let mut root: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&output_path).unwrap()).unwrap();
    root["artifact_bundle_schema_version"] = serde_json::json!(2);
    std::fs::write(&output_path, serde_json::to_vec(&root).unwrap()).unwrap();
    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported artifact bundle schema marker")
    );
}

#[test]
fn manifested_graph_without_marker_still_runs_native_graph_validation() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");

    let mut root: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&output_path).expect("read root"))
            .expect("parse root");
    root["artifact_bundle_schema_version"] = serde_json::Value::Null;
    root["channels"] = serde_json::json!({});
    let root_bytes = serde_json::to_vec(&root).expect("serialize malformed graph");
    std::fs::write(&output_path, &root_bytes).expect("replace root");
    let assets = assets_dir_for(&output_path);
    let manifest: BundleManifest = serde_json::from_slice(
        &std::fs::read(assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME)).expect("read manifest"),
    )
    .expect("parse manifest");
    write_bundle_manifest(
        &assets,
        &manifest.generation,
        &manifest.graph_schema_version,
        &sha256_hex(&root_bytes),
    )
    .expect("rebind malformed root to manifest");

    let error = load_output_bundle_frozen(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("DSP graph requires at least one channel"),
        "{error}"
    );
}

#[test]
fn manifest_rejects_casefold_duplicate_and_oversized_metadata() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    let assets = assets_dir_for(&output_path);
    let manifest_path = assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
    let mut manifest: BundleManifest =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let member_bytes = b"collision fixture";
    std::fs::write(assets.join("A"), member_bytes).unwrap();
    let record = BundleFileRecord {
        size_bytes: member_bytes.len() as u64,
        sha256: sha256_hex(member_bytes),
    };
    manifest.files.insert("A".to_owned(), record.clone());
    manifest.files.insert("a".to_owned(), record);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid or duplicate file entry")
    );

    std::fs::write(
        &manifest_path,
        vec![b' '; MAX_BUNDLE_MANIFEST_BYTES as usize + 1],
    )
    .unwrap();
    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("manifest exceeds its size limit")
    );
}

#[test]
fn manifested_curve_metadata_is_validated_after_hash_verification() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    let mut native_curve = curve(vec![100.0, 1000.0], vec![80.0, 81.0]);
    native_curve.coherence = Some(vec![0.9, 0.95]);
    output.channels.get_mut("L").unwrap().initial_curve = Some(native_curve);
    save_output_bundle(&mut output, &output_path).expect("save bundle");

    let assets = assets_dir_for(&output_path);
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(assets.join(MEASUREMENTS_INDEX_FILENAME)).unwrap())
            .unwrap();
    let metadata_file = index["channels"]["L"]["initial_curve_metadata"]
        .as_str()
        .unwrap();
    let metadata_path = assets.join(metadata_file);
    let mut curve_value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    curve_value["coherence"] = serde_json::json!([0.9, 1.1]);
    std::fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&curve_value).unwrap(),
    )
    .unwrap();
    let manifest: BundleManifest = serde_json::from_slice(
        &std::fs::read(assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME)).unwrap(),
    )
    .unwrap();
    write_bundle_manifest(
        &assets,
        &manifest.generation,
        &manifest.graph_schema_version,
        &manifest.graph_sha256,
    )
    .unwrap();

    let error = load_output_bundle(&output_path).unwrap_err();
    assert!(error.to_string().contains("coherence"), "{error}");
}

#[test]
fn manifest_rejects_root_json_changes() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let mut output = DspGraph::new("1");
    output.add_channel("L", Vec::new());
    save_output_bundle(&mut output, &output_path).expect("save bundle");
    std::fs::write(&output_path, br#"{"version":"mutated"}"#).unwrap();

    assert!(load_output_bundle(&output_path).is_err());
}

#[test]
fn convolution_lookup_prefers_parent_then_assets_dir() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output_path = dir.path().join("dsp.json");
    let assets = assets_dir_for(&output_path);
    std::fs::create_dir_all(&assets).expect("assets dir");
    std::fs::write(assets.join("L_fir_48000hz.wav"), b"waves").expect("write wav");
    let resolved = resolve_convolution_path("L_fir_48000hz.wav", &output_path);
    assert_eq!(resolved, assets.join("L_fir_48000hz.wav"));
    let bytes = read_convolution_bytes("L_fir_48000hz.wav", &output_path).expect("read");
    assert_eq!(bytes, b"waves");
}
