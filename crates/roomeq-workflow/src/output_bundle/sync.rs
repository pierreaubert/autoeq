
use super::helpers::io_invalid;
use std::fs::OpenOptions;
use std::io;
use std::path::Path;

#[cfg(unix)]
pub(super) fn sync_directory(path: &Path) -> io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}

#[cfg(not(unix))]
pub(super) fn sync_directory(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Sync a regular file by path. FlushFileBuffers on Windows requires a
/// write-capable handle, so a read-only File::open cannot be reused here.
pub(super) fn sync_file(path: &Path) -> io::Result<()> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)?
        .sync_all()
}

pub(super) fn sync_tree(path: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            return Err(io_invalid(format!(
                "artifact bundle contains a symlink: {}",
                entry.path().display()
            )));
        }
        if file_type.is_dir() {
            sync_tree(&entry.path())?;
        } else if file_type.is_file() {
            sync_file(&entry.path())?;
        } else {
            return Err(io_invalid(format!(
                "artifact bundle contains a non-file entry: {}",
                entry.path().display()
            )));
        }
    }
    sync_directory(path)
}
