//! Separately permissioned derivative bundles with per-comparison invalidation.
//!
//! A session's raw evidence stays under its original identity; a derivative
//! bundle is the permissioned copy handed to a second operator or a public
//! report. The manifest binds every member by digest and records which
//! members each named comparison depends on, so replacing one take
//! invalidates precisely its dependent comparisons — never the whole
//! bundle, and never silently none of them.

use super::{ArtifactStore, safe_artifact_path, sha256_hex, validate_relative_artifact_path};
use autoeq_core::AutoeqError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Manifest file name inside a derivative bundle root.
pub const DERIVATIVE_MANIFEST_NAME: &str = "derivative-manifest.json";

/// Version tag for the derivative manifest contract.
pub const DERIVATIVE_MANIFEST_VERSION: &str = "autoeq.derivative-bundle/v1";

/// One member of a derivative bundle, bound by digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivativeMember {
    /// Portable relative path inside the bundle root.
    pub path: String,
    /// SHA-256 of the member bytes at publication time.
    pub sha256: String,
}

/// One named comparison and the members its result depends on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparisonDependency {
    pub comparison_id: String,
    pub member_paths: Vec<String>,
}

/// Published derivative bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivativeManifest {
    pub version: String,
    /// Why this derivative may be shared (permission note recorded by
    /// the publisher; empty is refused so a derivative never travels
    /// without its sharing basis).
    pub permission_note: String,
    pub members: Vec<DerivativeMember>,
    pub comparisons: Vec<ComparisonDependency>,
}

/// Outcome of verifying a derivative bundle against its manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivativeVerification {
    /// Comparisons whose every dependency is present and digest-current.
    pub current_comparisons: Vec<String>,
    /// Comparisons invalidated by changed or missing members, each with
    /// exactly the member paths that no longer match the manifest.
    pub invalidated: Vec<(String, Vec<String>)>,
}

fn invalid(message: String) -> AutoeqError {
    AutoeqError::FileOperation {
        path: DERIVATIVE_MANIFEST_NAME.to_string(),
        message,
    }
}

/// Write member bytes plus manifest into `root` through `store`.
///
/// Members are validated as safe portable relative paths, de-duplicated,
/// and digest-bound in the manifest. Every comparison must name at
/// least one member and may only reference published members.
///
/// # Errors
/// Unsafe paths, duplicate members/comparisons, unknown member
/// references, an empty permission note, or store I/O failures.
pub fn write_derivative_bundle(
    store: &dyn ArtifactStore,
    root: &Path,
    permission_note: &str,
    members: &[(&Path, &[u8])],
    comparisons: Vec<ComparisonDependency>,
) -> Result<DerivativeManifest, AutoeqError> {
    if permission_note.trim().is_empty() {
        return Err(invalid(
            "derivative bundle requires a permission note".into(),
        ));
    }
    let mut manifest_members = Vec::with_capacity(members.len());
    let mut seen = BTreeSet::new();
    for (path, bytes) in members {
        validate_relative_artifact_path(path).map_err(|error| invalid(error.to_string()))?;
        let key = path.display().to_string();
        if !seen.insert(key.clone()) {
            return Err(invalid(format!("duplicate derivative member '{key}'")));
        }
        let destination = safe_artifact_path(root, path).map_err(|e| invalid(e.to_string()))?;
        if let Some(parent) = destination.parent() {
            store.create_dir_all(parent)?;
        }
        store.write(&destination, bytes)?;
        manifest_members.push(DerivativeMember {
            path: key,
            sha256: sha256_hex(bytes),
        });
    }
    let mut comparison_ids = BTreeSet::new();
    for comparison in &comparisons {
        if comparison.comparison_id.trim().is_empty()
            || !comparison_ids.insert(comparison.comparison_id.clone())
        {
            return Err(invalid("duplicate or empty comparison identity".into()));
        }
        if comparison.member_paths.is_empty() {
            return Err(invalid(format!(
                "comparison '{}' depends on no members",
                comparison.comparison_id
            )));
        }
        for member in &comparison.member_paths {
            if !seen.contains(member) {
                return Err(invalid(format!(
                    "comparison '{}' references unpublished member '{member}'",
                    comparison.comparison_id
                )));
            }
        }
    }
    let manifest = DerivativeManifest {
        version: DERIVATIVE_MANIFEST_VERSION.into(),
        permission_note: permission_note.to_string(),
        members: manifest_members,
        comparisons,
    };
    let bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| invalid(e.to_string()))?;
    store.create_dir_all(root)?;
    store.write(&root.join(DERIVATIVE_MANIFEST_NAME), &bytes)?;
    Ok(manifest)
}

/// Load a derivative manifest from `root` and verify every member digest.
///
/// Relocation preserves identities: only member bytes are checked, never
/// absolute paths. A comparison is current iff every member it depends
/// on is present with its manifest digest.
///
/// # Errors
/// Missing/unparseable manifest, wrong manifest version, or store I/O.
pub fn verify_derivative_bundle(
    store: &dyn ArtifactStore,
    root: &Path,
) -> Result<DerivativeVerification, AutoeqError> {
    let bytes = store
        .read(&root.join(DERIVATIVE_MANIFEST_NAME))?
        .ok_or_else(|| invalid("derivative manifest is missing".into()))?;
    let manifest: DerivativeManifest =
        serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
    if manifest.version != DERIVATIVE_MANIFEST_VERSION {
        return Err(invalid(format!(
            "unsupported derivative manifest version {:?}",
            manifest.version
        )));
    }
    let mut current: BTreeMap<String, bool> = BTreeMap::new();
    for member in &manifest.members {
        let path = PathBuf::from(&member.path);
        let present = store.read(&root.join(&path))?;
        let matches = present
            .as_deref()
            .is_some_and(|bytes| sha256_hex(bytes) == member.sha256);
        current.insert(member.path.clone(), matches);
    }
    let mut verification = DerivativeVerification {
        current_comparisons: Vec::new(),
        invalidated: Vec::new(),
    };
    for comparison in &manifest.comparisons {
        let changed: Vec<String> = comparison
            .member_paths
            .iter()
            .filter(|path| !current.get(*path).copied().unwrap_or(false))
            .cloned()
            .collect();
        if changed.is_empty() {
            verification
                .current_comparisons
                .push(comparison.comparison_id.clone());
        } else {
            verification
                .invalidated
                .push((comparison.comparison_id.clone(), changed));
        }
    }
    Ok(verification)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifacts::FsArtifactStore;

    fn publish(store: &FsArtifactStore, root: &Path) -> DerivativeManifest {
        write_derivative_bundle(
            store,
            root,
            "operator granted public use on 2026-11-25",
            &[
                (Path::new("takes/left-base.wav"), b"left base".as_slice()),
                (Path::new("takes/left-cand.wav"), b"left cand".as_slice()),
                (Path::new("takes/right-base.wav"), b"right base".as_slice()),
                (Path::new("takes/right-cand.wav"), b"right cand".as_slice()),
            ],
            vec![
                ComparisonDependency {
                    comparison_id: "left".into(),
                    member_paths: vec!["takes/left-base.wav".into(), "takes/left-cand.wav".into()],
                },
                ComparisonDependency {
                    comparison_id: "right".into(),
                    member_paths: vec![
                        "takes/right-base.wav".into(),
                        "takes/right-cand.wav".into(),
                    ],
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn replacing_one_take_invalidates_only_its_dependent_comparison() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = FsArtifactStore::new();
        let root = tmp.path().join("bundle");
        publish(&store, &root);
        let clean = verify_derivative_bundle(&store, &root).unwrap();
        assert_eq!(clean.current_comparisons, ["left", "right"]);
        assert!(clean.invalidated.is_empty());

        // Relocation preserves identities.
        let moved = tmp.path().join("elsewhere/bundle");
        std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
        std::fs::rename(&root, &moved).unwrap();
        let relocated = verify_derivative_bundle(&store, &moved).unwrap();
        assert_eq!(relocated.current_comparisons, ["left", "right"]);

        store
            .write(&moved.join("takes/left-cand.wav"), b"replaced take")
            .unwrap();
        let after = verify_derivative_bundle(&store, &moved).unwrap();
        assert_eq!(after.current_comparisons, ["right"]);
        assert_eq!(
            after.invalidated,
            [("left".to_string(), vec!["takes/left-cand.wav".to_string()])]
        );

        std::fs::remove_file(moved.join("takes/right-base.wav")).unwrap();
        let after = verify_derivative_bundle(&store, &moved).unwrap();
        assert!(after.current_comparisons.is_empty());
        assert_eq!(after.invalidated.len(), 2);
    }

    #[test]
    fn derivative_publication_refuses_unsafe_or_unbound_inputs() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = FsArtifactStore::new();
        let root = tmp.path().join("bundle");
        assert!(
            write_derivative_bundle(&store, &root, "", &[], Vec::new()).is_err(),
            "empty permission note must be refused"
        );
        assert!(
            write_derivative_bundle(
                &store,
                &root,
                "granted",
                &[(Path::new("../escape.txt"), b"x".as_slice())],
                Vec::new()
            )
            .is_err()
        );
        assert!(
            write_derivative_bundle(
                &store,
                &root,
                "granted",
                &[(Path::new("a.txt"), b"x".as_slice())],
                vec![ComparisonDependency {
                    comparison_id: "c".into(),
                    member_paths: vec!["missing.txt".into()],
                }]
            )
            .is_err()
        );
    }
}
