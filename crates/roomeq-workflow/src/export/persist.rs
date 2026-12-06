
use super::consts::MAX_EXPORT_MEMBER_BYTES;
use super::consts::MAX_EXPORT_MEMBER_PATH_BYTES;
use super::consts::MAX_EXPORT_PACKAGE_BYTES;
use super::consts::MAX_EXPORT_PACKAGE_FILES;
use super::export_package_rollback::ExportPackageRollback;
use super::export_package_rollback::abort_export_publication;
use super::helpers::log_backend_delay;
use super::helpers::occupied_member_names;
use super::helpers::reusable_member_names;
use super::types::ExportPublicationPlan;
use super::types::PlannedExportSidecar;
pub use crate::output_bundle::external_journal::load_convolution_resources;
use crate::output_bundle::external_journal::{
    ensure_no_symlink_parent, read_regular_file_bounded, sync_external_parent,
    write_file_noclobber_atomically,
};
use anyhow::Context;
use crate::export_formats::{
    ConvolutionResource, ExportFormat, ExportPackage, ExportPackageMember, build_export_package,
};
use roomeq_model::DspGraph;
use std::path::{Path, PathBuf};

pub(super) fn stage_export_with_resources(
    graph: &DspGraph,
    format: ExportFormat,
    staging_path: &Path,
    sample_rate: f64,
    resources: &[ConvolutionResource],
    destination_path: &Path,
) -> anyhow::Result<()> {
    let destination_dir = staging_path.parent().unwrap_or_else(|| Path::new("."));
    let naming_dir = destination_path.parent().unwrap_or_else(|| Path::new("."));
    let main_file_name = destination_path
        .file_name()
        .map(PathBuf::from)
        .context("external export path must include a file name")?;
    anyhow::ensure!(
        staging_path.file_name() == Some(main_file_name.as_os_str()),
        "staged and destination export paths must use the same file name"
    );
    let occupied_names = occupied_member_names(naming_dir)?;
    let reusable_names = reusable_member_names(naming_dir, resources, &occupied_names)?;
    let package = build_export_package(
        graph,
        format,
        &main_file_name,
        sample_rate,
        resources,
        &occupied_names,
        &reusable_names,
    )?;
    let _rollback = persist_export_package(&package, destination_dir, Some(&main_file_name))?;
    Ok(())
}

/// Compatibility adapter for callers that only want convolution sidecars and
/// a graph rewritten to package-local references.
pub fn package_convolution_sidecars(
    graph: &DspGraph,
    source_dir: &Path,
    destination_dir: &Path,
) -> anyhow::Result<DspGraph> {
    let resources = load_convolution_resources(graph, source_dir)?;
    let occupied_names = occupied_member_names(destination_dir)?;
    let reusable_names = reusable_member_names(destination_dir, &resources, &occupied_names)?;
    let (graph, members) = crate::export_formats::package_convolution_sidecars(
        graph,
        &resources,
        &occupied_names,
        &reusable_names,
    )?;
    let _rollback = persist_export_package(&ExportPackage::new(members)?, destination_dir, None)?;
    Ok(graph)
}

pub(super) fn persist_export_package(
    package: &ExportPackage,
    destination_dir: &Path,
    main_member_name: Option<&Path>,
) -> anyhow::Result<ExportPackageRollback> {
    persist_export_package_with_hook(
        package,
        destination_dir,
        main_member_name,
        |_| Ok(()),
        |_, _| Ok(()),
    )
}

pub(super) fn persist_export_package_with_hook(
    package: &ExportPackage,
    destination_dir: &Path,
    main_member_name: Option<&Path>,
    before_write: impl FnOnce(&ExportPublicationPlan<'_>) -> anyhow::Result<()>,
    mut after_write: impl FnMut(&ExportPackageMember, bool) -> anyhow::Result<()>,
) -> anyhow::Result<ExportPackageRollback> {
    // Validate the entire set before opening even its first destination file.
    package.validate_integrity()?;
    if let Some(report) = package.camilladsp_delay_realization()? {
        log_backend_delay(&report);
    }
    std::fs::create_dir_all(destination_dir).with_context(|| {
        format!(
            "failed to create export directory '{}'",
            destination_dir.display()
        )
    })?;
    let mut main_member = None;
    let mut sidecars = Vec::new();
    let mut total_bytes = 0_u64;
    anyhow::ensure!(
        package.members.len() <= MAX_EXPORT_PACKAGE_FILES,
        "export package contains too many files"
    );
    for member in &package.members {
        let relative = Path::new(&member.relative_path);
        anyhow::ensure!(
            member.relative_path.to_string_lossy().len() <= MAX_EXPORT_MEMBER_PATH_BYTES,
            "export package member path exceeds the size limit"
        );
        let path = crate::artifacts::safe_artifact_path(destination_dir, relative)?;
        ensure_no_symlink_parent(destination_dir, relative)?;
        anyhow::ensure!(
            member.bytes.len() as u64 <= MAX_EXPORT_MEMBER_BYTES,
            "export package member '{}' exceeds the size limit",
            member.relative_path.display()
        );
        total_bytes = total_bytes
            .checked_add(member.bytes.len() as u64)
            .context("export package size overflow")?;
        anyhow::ensure!(
            total_bytes <= MAX_EXPORT_PACKAGE_BYTES,
            "export package exceeds the total size limit"
        );
        if main_member_name == Some(relative) {
            main_member = Some((member, path));
        } else {
            sidecars.push((member, path));
        }
    }
    if let Some(main_name) = main_member_name {
        anyhow::ensure!(
            main_member.is_some(),
            "export package is missing main member '{}'",
            main_name.display()
        );
    }

    let previous_main = if let Some((_, path)) = &main_member {
        read_regular_file_bounded(path, MAX_EXPORT_MEMBER_BYTES)?
    } else {
        None
    };
    let mut planned_sidecars = Vec::with_capacity(sidecars.len());
    for (member, path) in sidecars {
        match read_regular_file_bounded(&path, MAX_EXPORT_MEMBER_BYTES)? {
            Some(existing) if existing == member.bytes.as_ref() => {
                planned_sidecars.push(PlannedExportSidecar {
                    member,
                    path,
                    existed_identical: true,
                });
            }
            Some(_) => anyhow::bail!(
                "export package sidecar '{}' already exists with different bytes",
                path.display()
            ),
            None => planned_sidecars.push(PlannedExportSidecar {
                member,
                path,
                existed_identical: false,
            }),
        }
    }
    for sidecar in &planned_sidecars {
        let member = sidecar.member;
        let path = &sidecar.path;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create export package directory for '{}'",
                    member.relative_path.display()
                )
            })?;
        }
    }
    if let Some((member, path)) = &main_member
        && let Some(parent) = path.parent()
    {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create export package directory for '{}'",
                member.relative_path.display()
            )
        })?;
    }

    let plan = ExportPublicationPlan {
        main_member: main_member
            .as_ref()
            .map(|(member, path)| (*member, path.clone(), previous_main.clone())),
        sidecars: planned_sidecars,
    };
    before_write(&plan)?;

    let mut rollback = ExportPackageRollback {
        main_path: main_member.as_ref().map(|(_, path)| path.clone()),
        previous_main: previous_main.clone(),
        published_main: None,
        created_sidecars: Vec::new(),
    };
    for sidecar in plan.sidecars {
        let member = sidecar.member;
        let path = sidecar.path;
        let current = match read_regular_file_bounded(&path, MAX_EXPORT_MEMBER_BYTES) {
            Ok(current) => current,
            Err(error) => {
                return abort_export_publication(
                    rollback,
                    error,
                    "failed to recheck export sidecar before publication",
                );
            }
        };
        if sidecar.existed_identical {
            if current.as_deref() != Some(member.bytes.as_ref()) {
                return abort_export_publication(
                    rollback,
                    anyhow::anyhow!(
                        "pre-existing export sidecar '{}' changed before publication",
                        path.display()
                    ),
                    "export sidecar preflight failed",
                );
            }
            continue;
        }
        if current.is_some() {
            return abort_export_publication(
                rollback,
                anyhow::anyhow!(
                    "export sidecar '{}' appeared before publication",
                    path.display()
                ),
                "export sidecar preflight failed",
            );
        }
        if let Err(error) = write_file_noclobber_atomically(&path, &member.bytes) {
            return match rollback.restore() {
                Ok(()) => Err(error).with_context(|| {
                    format!("failed to persist export sidecar '{}'", path.display())
                }),
                Err(rollback_error) => anyhow::bail!(
                    "failed to persist export sidecar '{}' ({error}); rollback failed ({rollback_error})",
                    path.display()
                ),
            };
        }
        rollback
            .created_sidecars
            .push((path.clone(), member.bytes.to_vec()));
        if let Err(error) = sync_external_parent(&path) {
            return match rollback.restore() {
                Ok(()) => Err(error).context("failed to flush external export sidecar directory"),
                Err(rollback_error) => anyhow::bail!(
                    "failed to flush external export sidecar directory ({error}); rollback failed ({rollback_error:#})"
                ),
            };
        }
        if let Err(error) = after_write(member, false) {
            return abort_export_publication(
                rollback,
                error,
                "failed to record external export sidecar installation",
            );
        }
    }
    if let Some((member, path)) = main_member {
        let current = match read_regular_file_bounded(&path, MAX_EXPORT_MEMBER_BYTES) {
            Ok(current) => current,
            Err(error) => {
                return abort_export_publication(
                    rollback,
                    error,
                    "failed to recheck external export main before publication",
                );
            }
        };
        if current != previous_main {
            return abort_export_publication(
                rollback,
                anyhow::anyhow!(
                    "external export main '{}' changed before publication",
                    path.display()
                ),
                "external export main preflight failed",
            );
        }
        if let Err(error) = crate::artifacts::write_file_atomically(&path, &member.bytes) {
            return match rollback.restore() {
                Ok(()) => Err(error)
                    .with_context(|| format!("failed to persist export main '{}'", path.display())),
                Err(rollback_error) => anyhow::bail!(
                    "failed to persist export main '{}' ({error}); rollback failed ({rollback_error})",
                    path.display()
                ),
            };
        }
        rollback.published_main = Some(member.bytes.to_vec());
        if let Err(error) = sync_external_parent(&path) {
            return match rollback.restore() {
                Ok(()) => Err(error).context("failed to flush external export main directory"),
                Err(rollback_error) => anyhow::bail!(
                    "failed to flush external export main directory ({error}); rollback failed ({rollback_error:#})"
                ),
            };
        }
        if let Err(error) = after_write(member, true) {
            return abort_export_publication(
                rollback,
                error,
                "failed to record external export main installation",
            );
        }
    }
    Ok(rollback)
}
