
use super::consts::BUNDLE_DIRECTORY_LOCK_FILE_NAME;
use super::consts::canonical_output_path_for_lock;
use super::helpers::io_invalid;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

#[derive(Debug)]
pub(super) struct OutputBundleLocks(pub(super) Vec<File>);

impl Drop for OutputBundleLocks {
    fn drop(&mut self) {
        for lock in &self.0 {
            // Closing only this descriptor can leave the lock held by a
            // duplicate inherited during another thread's process spawn.
            let _ = lock.unlock();
        }
    }
}

/// Lock all parent directories used by the requested native output paths.
///
/// Lock files are persistent and must not be removed while held: unlinking a
/// lock file could let another process lock a different inode for the same
/// directory. Parent-level locking intentionally serializes different bundle
/// roots in one directory. It also makes case-insensitive basename aliases
/// and concurrent creation of a not-yet-existing destination share a lock.
/// The kernel releases every advisory lock if its process exits.
pub(super) fn lock_output_bundle_paths(paths: &[&Path]) -> io::Result<OutputBundleLocks> {
    let mut canonical_outputs = Vec::with_capacity(paths.len());
    let mut directories = Vec::new();
    for output_path in paths {
        let canonical_output = canonical_output_path_for_lock(output_path)?;
        let parent = canonical_output
            .parent()
            .ok_or_else(|| io_invalid("canonical native output has no parent"))?;
        directories.push(parent.to_path_buf());
        canonical_outputs.push(canonical_output);
    }
    directories.sort();
    directories.dedup();

    let mut locks = OutputBundleLocks(Vec::with_capacity(directories.len()));
    let mut lock_identities = Vec::<same_file::Handle>::with_capacity(directories.len());
    for parent in directories {
        let lock_path = parent.join(BUNDLE_DIRECTORY_LOCK_FILE_NAME);
        match std::fs::symlink_metadata(&lock_path) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                return Err(io_invalid("native bundle lock must be a regular file"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        if !lock.metadata()?.is_file() {
            return Err(io_invalid("native bundle lock must be a regular file"));
        }
        let identity = same_file::Handle::from_file(lock.try_clone()?)?;
        for output_path in &canonical_outputs {
            match same_file::Handle::from_path(output_path) {
                Ok(output_identity) if output_identity == identity => {
                    return Err(io_invalid(
                        "native output path aliases the reserved bundle directory lock",
                    ));
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        if lock_identities.iter().any(|existing| existing == &identity) {
            continue;
        }
        lock.try_lock().map_err(|error| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "native output bundle is already being read, recovered, or published ({}): {error}",
                    lock_path.display()
                ),
            )
        })?;
        lock_identities.push(identity);
        locks.0.push(lock);
    }
    Ok(locks)
}
