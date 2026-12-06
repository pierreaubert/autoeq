//! External-export transaction journal: the coupled half of native bundle
//! publication. The bundle owns the joint recovery protocol, so the journal
//! format, its validation, and crash recovery live here; `crate::export`
//! builds packages and writes the journal through this module's types.

use anyhow::Context;
use crate::export_formats::{ConvolutionResource, checked_convolution_resource_references};
use roomeq_model::DspGraph;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) const MAX_EXTERNAL_EXPORT_JOURNAL_BYTES: u64 = 16 * 1024 * 1024;
pub(crate) const EXTERNAL_EXPORT_JOURNAL_SCHEMA_VERSION: u32 = 1;
const MAX_EXPORT_MEMBER_BYTES: u64 = 256 * 1024 * 1024;
const MAX_EXPORT_PACKAGE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_EXPORT_PACKAGE_FILES: usize = 50_000;
const MAX_EXPORT_MEMBER_PATH_BYTES: usize = 1_024;
const MAX_EXTERNAL_DIRECTORY_PATH_BYTES: usize = 16 * 1024;

pub(crate) fn recover_pending_external_export_transaction(
    native_output_path: &Path,
) -> anyhow::Result<()> {
    recover_external_export_transaction(native_output_path)
}

pub(crate) fn validate_pending_external_export_source(
    native_output_path: &Path,
    native_source_path: &Path,
) -> anyhow::Result<()> {
    let journal_path = external_export_journal_path(native_output_path)?;
    let bytes = read_regular_file_bounded(&journal_path, MAX_EXTERNAL_EXPORT_JOURNAL_BYTES)?
        .context("native publication requires a durable external export journal")?;
    let journal: ExternalExportTransactionJournal =
        serde_json::from_slice(&bytes).context("external export transaction journal is invalid")?;
    validate_external_export_journal(native_output_path, &journal)?;
    let expected_previous = super::native_output_sha256(native_output_path)?;
    anyhow::ensure!(
        expected_previous == journal.native_previous_sha256,
        "native output changed before its coupled publication began"
    );
    let source_sha256 = super::native_output_sha256(native_source_path)?
        .context("staged native output does not exist")?;
    anyhow::ensure!(
        source_sha256 == journal.native_next_sha256,
        "staged native output does not match the external transaction journal"
    );
    Ok(())
}

pub fn load_convolution_resources(
    graph: &DspGraph,
    source_dir: &Path,
) -> anyhow::Result<Vec<ConvolutionResource>> {
    load_convolution_resources_with(graph, |reference| source_dir.join(reference))
}

pub(crate) fn load_convolution_resources_with(
    graph: &DspGraph,
    resolve: impl Fn(&Path) -> PathBuf,
) -> anyhow::Result<Vec<ConvolutionResource>> {
    const MAX_RESOURCE_BYTES: u64 = 256 * 1024 * 1024;
    const MAX_RESOURCE_SET_BYTES: u64 = 512 * 1024 * 1024;

    let mut resources = Vec::new();
    let mut total_bytes = 0_u64;
    for reference in checked_convolution_resource_references(graph)? {
        let path = resolve(Path::new(&reference));
        let metadata = std::fs::symlink_metadata(&path).with_context(|| {
            format!(
                "convolution resource '{}' was not found at '{}'",
                reference,
                path.display()
            )
        })?;
        anyhow::ensure!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "convolution resource '{}' is not a regular file",
            path.display()
        );
        anyhow::ensure!(
            metadata.len() <= MAX_RESOURCE_BYTES,
            "convolution resource '{}' exceeds the size limit",
            path.display()
        );
        let file = std::fs::File::open(&path)?;
        let opened_metadata = file.metadata()?;
        anyhow::ensure!(
            opened_metadata.is_file() && opened_metadata.len() == metadata.len(),
            "convolution resource '{}' changed while being opened",
            path.display()
        );
        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        file.take(MAX_RESOURCE_BYTES + 1).read_to_end(&mut bytes)?;
        anyhow::ensure!(
            bytes.len() as u64 == metadata.len() && bytes.len() as u64 <= MAX_RESOURCE_BYTES,
            "convolution resource '{}' changed size while being read",
            path.display()
        );
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        anyhow::ensure!(
            total_bytes <= MAX_RESOURCE_SET_BYTES,
            "convolution resource set exceeds the total size limit"
        );
        resources.push(ConvolutionResource {
            reference,
            bytes: Arc::from(bytes),
        });
    }
    crate::export_formats::validate_final_convolution_identity(graph, &resources)?;
    Ok(resources)
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExternalExportTransactionJournal {
    pub(crate) schema_version: u32,
    pub(crate) native_output_name: String,
    pub(crate) native_previous_sha256: Option<String>,
    pub(crate) native_next_sha256: String,
    pub(crate) transaction_directory: String,
    pub(crate) path_platform: String,
    pub(crate) external_directory: Vec<u8>,
    pub(crate) main_member_path: String,
    pub(crate) previous_main_sha256: Option<String>,
    pub(crate) previous_main_file: Option<String>,
    pub(crate) members: Vec<ExternalExportJournalMember>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExternalExportJournalMember {
    pub(crate) relative_path: String,
    pub(crate) sha256: String,
    pub(crate) size_bytes: u64,
    pub(crate) staged_file: String,
    pub(crate) is_main: bool,
    pub(crate) existed_identical: bool,
    pub(crate) installed_by_transaction: bool,
}

pub(crate) fn external_export_journal_path(native_output_path: &Path) -> anyhow::Result<PathBuf> {
    let name = native_output_path
        .file_name()
        .context("native output path must include a file name")?;
    let mut journal_name = std::ffi::OsString::from(".");
    journal_name.push(name);
    journal_name.push(".external-export-journal.json");
    Ok(native_output_path.with_file_name(journal_name))
}

pub(crate) fn recover_external_export_transaction(native_output_path: &Path) -> anyhow::Result<()> {
    let journal_path = external_export_journal_path(native_output_path)?;
    let bytes = match read_regular_file_bounded(&journal_path, MAX_EXTERNAL_EXPORT_JOURNAL_BYTES)? {
        Some(bytes) => bytes,
        None => return Ok(()),
    };
    let journal: ExternalExportTransactionJournal =
        serde_json::from_slice(&bytes).context("external export transaction journal is invalid")?;
    validate_external_export_journal(native_output_path, &journal)?;
    let current_native = super::native_output_sha256(native_output_path)?;
    anyhow::ensure!(
        current_native == journal.native_previous_sha256
            || current_native.as_deref() == Some(journal.native_next_sha256.as_str()),
        "native output changed independently of its external export transaction"
    );
    let forward =
        if journal.native_previous_sha256.as_deref() == Some(journal.native_next_sha256.as_str()) {
            journal
                .members
                .iter()
                .all(|member| member.existed_identical || member.installed_by_transaction)
        } else {
            current_native.as_deref() == Some(journal.native_next_sha256.as_str())
        };
    let native_parent = native_output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let transaction_path = native_parent.join(&journal.transaction_directory);
    let transaction_metadata = std::fs::symlink_metadata(&transaction_path)
        .context("external export transaction staging directory is missing")?;
    anyhow::ensure!(
        transaction_metadata.is_dir() && !transaction_metadata.file_type().is_symlink(),
        "external export transaction staging path is not a real directory"
    );
    let external_directory = decode_native_path(&journal.external_directory)?;
    let canonical_external_directory = std::fs::canonicalize(&external_directory)
        .context("external export destination directory is unavailable")?;
    anyhow::ensure!(
        canonical_external_directory == external_directory,
        "external export destination directory changed since publication"
    );

    let previous_main = match (&journal.previous_main_file, &journal.previous_main_sha256) {
        (Some(name), Some(expected)) => {
            let relative = validate_journal_relative_path(name)?;
            let backup_path = crate::artifacts::safe_artifact_path(&transaction_path, &relative)?;
            let bytes = read_regular_file_bounded(&backup_path, MAX_EXPORT_MEMBER_BYTES)?
                .context("external export main backup is missing")?;
            anyhow::ensure!(
                crate::artifacts::sha256_hex(&bytes) == *expected,
                "external export main backup failed integrity validation"
            );
            Some(bytes)
        }
        (None, None) => None,
        _ => anyhow::bail!("external export journal has inconsistent main backup metadata"),
    };
    let mut seen = BTreeSet::new();
    let mut seen_staged = BTreeSet::new();
    let mut main_count = 0;
    let mut total_bytes = 0_u64;
    let mut pending = Vec::with_capacity(journal.members.len());
    for member in &journal.members {
        validate_external_member_record(member, &mut seen)?;
        anyhow::ensure!(
            seen_staged.insert(member.staged_file.clone()),
            "external export journal reuses a staged member path"
        );
        total_bytes = total_bytes
            .checked_add(member.size_bytes)
            .context("external export journal size overflow")?;
        anyhow::ensure!(
            total_bytes <= MAX_EXPORT_PACKAGE_BYTES,
            "external export journal exceeds the total member size limit"
        );
        if member.is_main {
            main_count += 1;
            anyhow::ensure!(
                member.relative_path == journal.main_member_path,
                "external export journal main path does not match its member list"
            );
        }
        let staged_relative = validate_journal_relative_path(&member.staged_file)?;
        let staged_path =
            crate::artifacts::safe_artifact_path(&transaction_path, &staged_relative)?;
        let staged = read_regular_file_bounded(&staged_path, MAX_EXPORT_MEMBER_BYTES)?
            .context("external export staged member is missing")?;
        anyhow::ensure!(
            staged.len() as u64 == member.size_bytes
                && crate::artifacts::sha256_hex(&staged) == member.sha256,
            "external export staged member failed integrity validation"
        );
        let destination_relative = validate_journal_relative_path(&member.relative_path)?;
        let destination =
            crate::artifacts::safe_artifact_path(&external_directory, &destination_relative)?;
        ensure_no_symlink_parent(&external_directory, &destination_relative)?;
        pending.push((member, staged, destination));
    }
    anyhow::ensure!(
        main_count == 1,
        "external export journal must contain exactly one main member"
    );
    for (member, staged, destination) in pending {
        recover_external_member(
            &destination,
            &staged,
            member,
            previous_main.as_deref(),
            journal.previous_main_sha256.as_deref(),
            member.installed_by_transaction,
            forward,
        )?;
    }
    remove_external_export_journal_after_recovery(&journal_path, &transaction_path, native_parent)
}

pub(crate) fn mark_external_member_installed(
    native_output_path: &Path,
    relative_path: &Path,
    is_main: bool,
) -> anyhow::Result<()> {
    let journal_path = external_export_journal_path(native_output_path)?;
    let bytes = read_regular_file_bounded(&journal_path, MAX_EXTERNAL_EXPORT_JOURNAL_BYTES)?
        .context("external export journal disappeared before installation was recorded")?;
    let mut journal: ExternalExportTransactionJournal =
        serde_json::from_slice(&bytes).context("external export transaction journal is invalid")?;
    validate_external_export_journal(native_output_path, &journal)?;
    let relative = relative_path.to_string_lossy().into_owned();
    let matching = journal
        .members
        .iter_mut()
        .filter(|member| member.relative_path == relative && member.is_main == is_main)
        .collect::<Vec<_>>();
    anyhow::ensure!(
        matching.len() == 1,
        "external export journal does not contain exactly one matching member"
    );
    let member = matching
        .into_iter()
        .next()
        .expect("checked one matching member");
    anyhow::ensure!(
        !member.existed_identical && !member.installed_by_transaction,
        "external export member installation state is inconsistent"
    );
    member.installed_by_transaction = true;
    let updated = serde_json::to_vec(&journal)?;
    anyhow::ensure!(
        updated.len() as u64 <= MAX_EXTERNAL_EXPORT_JOURNAL_BYTES,
        "external export journal exceeds its size limit"
    );
    crate::artifacts::write_file_atomically(&journal_path, &updated)?;
    let native_parent = native_output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    sync_directory(native_parent)?;
    Ok(())
}

pub(crate) fn validate_external_export_journal(
    native_output_path: &Path,
    journal: &ExternalExportTransactionJournal,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        journal.schema_version == EXTERNAL_EXPORT_JOURNAL_SCHEMA_VERSION,
        "unsupported external export journal schema {}",
        journal.schema_version
    );
    anyhow::ensure!(
        journal.path_platform == current_path_platform(),
        "external export journal was created on an incompatible path platform"
    );
    let expected_name = native_output_path
        .file_name()
        .and_then(|name| name.to_str())
        .context("native output file name is not valid UTF-8")?;
    anyhow::ensure!(
        journal.native_output_name == expected_name,
        "external export journal belongs to a different native output"
    );
    anyhow::ensure!(
        is_sha256_hex(&journal.native_next_sha256)
            && journal
                .native_previous_sha256
                .as_deref()
                .is_none_or(is_sha256_hex),
        "external export journal has invalid native identities"
    );
    validate_single_component(&journal.transaction_directory)?;
    anyhow::ensure!(
        journal
            .transaction_directory
            .starts_with(".roomeq-external-export-"),
        "external export transaction directory name is invalid"
    );
    anyhow::ensure!(
        journal.members.len() <= MAX_EXPORT_PACKAGE_FILES,
        "external export journal contains too many members"
    );
    anyhow::ensure!(
        !journal.main_member_path.is_empty(),
        "external export journal is missing its main member path"
    );
    let main_path = validate_journal_relative_path(&journal.main_member_path)?;
    anyhow::ensure!(
        main_path.components().count() == 1,
        "external export main member must be a file name"
    );
    match (
        journal.previous_main_file.as_deref(),
        journal.previous_main_sha256.as_deref(),
    ) {
        (Some(name), Some(digest)) => {
            let backup = validate_journal_relative_path(name)?;
            anyhow::ensure!(
                backup.components().count() == 1 && name == "previous-main.bin",
                "external export main backup path is invalid"
            );
            anyhow::ensure!(
                is_sha256_hex(digest),
                "external export main backup digest is invalid"
            );
        }
        (None, None) => {}
        _ => anyhow::bail!("external export journal has inconsistent main backup metadata"),
    }
    Ok(())
}

pub(crate) fn validate_external_member_record(
    member: &ExternalExportJournalMember,
    seen: &mut BTreeSet<String>,
) -> anyhow::Result<()> {
    let relative = validate_journal_relative_path(&member.relative_path)?;
    anyhow::ensure!(
        is_sha256_hex(&member.sha256) && member.size_bytes <= MAX_EXPORT_MEMBER_BYTES,
        "external export journal member has invalid content metadata"
    );
    let staged = validate_journal_relative_path(&member.staged_file)?;
    anyhow::ensure!(
        staged.components().count() == 2
            && staged.parent() == Some(Path::new("next"))
            && staged
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".member")),
        "external export journal staged path is invalid"
    );
    anyhow::ensure!(
        !member.existed_identical || !member.installed_by_transaction,
        "pre-existing export sidecar cannot be marked transaction-installed"
    );
    anyhow::ensure!(
        !member.is_main || !member.existed_identical,
        "external export main has invalid prior-member state"
    );
    let folded = relative.to_string_lossy().to_lowercase();
    anyhow::ensure!(
        seen.insert(folded),
        "external export journal has duplicate paths"
    );
    Ok(())
}

pub(crate) fn validate_journal_relative_path(path: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !path.is_empty() && path.len() <= MAX_EXPORT_MEMBER_PATH_BYTES,
        "external export journal path has an invalid length"
    );
    let relative = PathBuf::from(path);
    crate::artifacts::validate_relative_artifact_path(&relative)?;
    Ok(relative)
}

pub(crate) fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(crate) fn validate_single_component(path: &str) -> anyhow::Result<()> {
    let relative = validate_journal_relative_path(path)?;
    anyhow::ensure!(
        relative.components().count() == 1,
        "external export transaction directory must be one path component"
    );
    Ok(())
}

#[cfg(unix)]
pub(crate) fn current_path_platform() -> &'static str {
    "unix"
}

#[cfg(windows)]
pub(crate) fn current_path_platform() -> &'static str {
    "windows"
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn current_path_platform() -> &'static str {
    "utf8"
}

#[cfg(unix)]
pub(crate) fn encode_native_path(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(windows)]
pub(crate) fn encode_native_path(path: &Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str()
        .encode_wide()
        .flat_map(u16::to_le_bytes)
        .collect()
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn encode_native_path(path: &Path) -> Vec<u8> {
    path.to_string_lossy().as_bytes().to_vec()
}

#[cfg(unix)]
pub(crate) fn decode_native_path(bytes: &[u8]) -> anyhow::Result<PathBuf> {
    use std::os::unix::ffi::OsStringExt;
    anyhow::ensure!(
        bytes.len() <= MAX_EXTERNAL_DIRECTORY_PATH_BYTES,
        "external export directory path exceeds the size limit"
    );
    Ok(PathBuf::from(std::ffi::OsString::from_vec(bytes.to_vec())))
}

#[cfg(windows)]
pub(crate) fn decode_native_path(bytes: &[u8]) -> anyhow::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    anyhow::ensure!(
        bytes.len() <= MAX_EXTERNAL_DIRECTORY_PATH_BYTES && bytes.len() % 2 == 0,
        "external export directory path has an invalid size"
    );
    let wide = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect::<Vec<_>>();
    Ok(PathBuf::from(std::ffi::OsString::from_wide(&wide)))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn decode_native_path(bytes: &[u8]) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        bytes.len() <= MAX_EXTERNAL_DIRECTORY_PATH_BYTES,
        "external export directory path exceeds the size limit"
    );
    let path = String::from_utf8(bytes.to_vec())
        .context("external export directory path is not valid UTF-8")?;
    Ok(PathBuf::from(path))
}

pub(crate) fn recover_external_member(
    destination: &Path,
    staged: &[u8],
    member: &ExternalExportJournalMember,
    previous_main: Option<&[u8]>,
    previous_main_sha256: Option<&str>,
    installed_by_transaction: bool,
    forward: bool,
) -> anyhow::Result<()> {
    let current = read_regular_file_bounded(destination, MAX_EXPORT_MEMBER_BYTES)?;
    let current_digest = current.as_deref().map(crate::artifacts::sha256_hex);
    let current_is_new = current_digest.as_deref() == Some(member.sha256.as_str())
        && current
            .as_ref()
            .is_some_and(|bytes| bytes.len() as u64 == member.size_bytes);
    if forward {
        if member.is_main {
            anyhow::ensure!(
                installed_by_transaction,
                "external main installation ownership is ambiguous"
            );
            if current_is_new {
                return Ok(());
            }
            anyhow::ensure!(
                current_digest.as_deref() == previous_main_sha256
                    || (current.is_none() && previous_main_sha256.is_none()),
                "external main changed independently during forward recovery"
            );
            if current.is_none() {
                install_external_member_noclobber(destination, staged)
            } else {
                install_external_member(destination, staged)
            }
        } else if member.existed_identical {
            anyhow::ensure!(
                current_is_new,
                "pre-existing external sidecar changed during forward recovery"
            );
            Ok(())
        } else {
            anyhow::ensure!(
                installed_by_transaction,
                "external sidecar installation ownership is ambiguous"
            );
            if current_is_new {
                return Ok(());
            }
            anyhow::ensure!(
                current.is_none(),
                "external sidecar changed independently during forward recovery"
            );
            install_external_member_noclobber(destination, staged)
        }
    } else if member.is_main {
        if current_digest.as_deref() == previous_main_sha256
            && current.is_some() == previous_main.is_some()
        {
            return Ok(());
        }
        anyhow::ensure!(
            installed_by_transaction && current_is_new,
            "external main changed independently or has ambiguous installation ownership during rollback"
        );
        match previous_main {
            Some(bytes) => install_external_member(destination, bytes),
            None => {
                std::fs::remove_file(destination)?;
                sync_external_parent(destination)
            }
        }
    } else if member.existed_identical {
        anyhow::ensure!(
            current_is_new,
            "pre-existing external sidecar changed independently during rollback"
        );
        Ok(())
    } else if current.is_none() {
        Ok(())
    } else {
        anyhow::ensure!(
            installed_by_transaction && current_is_new,
            "new external sidecar changed independently or has ambiguous installation ownership during rollback"
        );
        std::fs::remove_file(destination)?;
        sync_external_parent(destination)
    }
}

pub(crate) fn install_external_member(destination: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }
    crate::artifacts::write_file_atomically(destination, bytes)?;
    sync_external_parent(destination)
}

pub(crate) fn install_external_member_noclobber(
    destination: &Path,
    bytes: &[u8],
) -> anyhow::Result<()> {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }
    write_file_noclobber_atomically(destination, bytes)?;
    sync_external_parent(destination)
}

pub(crate) fn sync_external_parent(path: &Path) -> anyhow::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    sync_directory(parent)?;
    Ok(())
}

pub(crate) fn remove_external_export_journal_after_recovery(
    journal_path: &Path,
    transaction_path: &Path,
    native_parent: &Path,
) -> anyhow::Result<()> {
    std::fs::remove_file(journal_path)?;
    sync_directory(native_parent)?;
    std::fs::remove_dir_all(transaction_path)?;
    sync_directory(native_parent)?;
    Ok(())
}

#[cfg(unix)]
pub(crate) fn sync_directory(path: &Path) -> std::io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}

// std does not expose a portable directory sync handle on Windows. The
// journal and member contents are still flushed; directory-entry durability
// remains best-effort on non-Unix platforms.
#[cfg(not(unix))]
pub(crate) fn sync_directory(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

pub(crate) fn read_regular_file_bounded(
    path: &Path,
    maximum_bytes: u64,
) -> anyhow::Result<Option<Vec<u8>>> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(
        metadata.file_type().is_file(),
        "export destination '{}' is not a regular file",
        path.display()
    );
    anyhow::ensure!(
        metadata.len() <= maximum_bytes,
        "export destination '{}' exceeds the size limit",
        path.display()
    );
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(maximum_bytes + 1).read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() as u64 == metadata.len() && bytes.len() as u64 <= maximum_bytes,
        "export destination '{}' changed size while being read",
        path.display()
    );
    Ok(Some(bytes))
}

pub(crate) fn ensure_no_symlink_parent(root: &Path, relative: &Path) -> anyhow::Result<()> {
    let Some(parent) = relative.parent() else {
        return Ok(());
    };
    let mut current = root.to_path_buf();
    for component in parent.components() {
        current.push(component.as_os_str());
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) => anyhow::ensure!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "export package parent '{}' is not a real directory",
                current.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

pub(crate) fn write_file_noclobber_atomically(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(contents)?;
    temporary.as_file().sync_all()?;
    temporary
        .persist_noclobber(path)
        .map(|_| ())
        .map_err(|error| error.error)
}
