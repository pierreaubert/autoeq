
use super::capture::capture_bundle_content_identity_locked;
use super::collect::collect_bundle_files;
use super::load::load_manifest;
use super::helpers::io_invalid;
use super::types::BundleDestinationExpectation;
use super::types::BundleManifest;
use std::collections::BTreeMap;
use std::io::{self};
use std::path::Path;

pub(super) fn verify_bundle_tree_matches_manifest(
    assets: &Path,
    expected: &BundleManifest,
) -> io::Result<()> {
    let mut copied_files = BTreeMap::new();
    collect_bundle_files(assets, assets, &mut copied_files)?;
    if copied_files != expected.files {
        return Err(io_invalid(
            "copied source support files do not match the source bundle manifest",
        ));
    }
    let copied_manifest = load_manifest(assets)?
        .ok_or_else(|| io_invalid("copied source bundle is missing its integrity manifest"))?;
    if copied_manifest != *expected {
        return Err(io_invalid(
            "copied source bundle manifest differs from the validated source manifest",
        ));
    }
    Ok(())
}

pub(super) fn verify_destination_expectation(
    output_path: &Path,
    expectation: &BundleDestinationExpectation,
) -> io::Result<()> {
    let BundleDestinationExpectation::Matches(expected) = expectation else {
        return Ok(());
    };
    let current = capture_bundle_content_identity_locked(output_path, false)?;
    if current != *expected {
        return Err(io_invalid(
            "native output changed since the recovery publication identity was recorded",
        ));
    }
    Ok(())
}
