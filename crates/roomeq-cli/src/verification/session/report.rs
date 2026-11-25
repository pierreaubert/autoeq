//! Durable report publication and safe session-relative destinations.

use super::super::sha256_bytes_hex;
use super::{Artifact, artifact, root};
use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::{Path, PathBuf};

// A crash may leave a published report on disk before the session indexes it.
// Only the bytes reproduced from the current evidence can finish that transaction.
pub(super) fn persist_session_report(
    root: &Path,
    path: &Path,
    bytes: &[u8],
    known: Option<&Artifact>,
) -> Result<Artifact> {
    let digest = sha256_bytes_hex(bytes);
    if known.is_some_and(|old| old.sha256 != digest) {
        bail!("Report destination has a recorded comparison with different evidence");
    }
    if !path.exists() {
        let mut temp = tempfile::NamedTempFile::new_in(root)?;
        temp.write_all(bytes)?;
        temp.as_file().sync_all()?;
        temp.persist_noclobber(path).map_err(|err| err.error)?;
        #[cfg(unix)]
        std::fs::File::open(root)?.sync_all()?;
    }
    let item = artifact(root, path)?;
    if item.sha256 != digest {
        bail!("Report destination already exists with different or stale evidence");
    }
    Ok(item)
}

pub(super) fn report_member(base: &Path, destination: &Path) -> Result<PathBuf> {
    if root(destination)? != base {
        bail!("Report must be in the session directory");
    }
    let full = if destination.exists() {
        destination.canonicalize()?
    } else {
        base.join(destination.file_name().context("Missing report filename")?)
    };
    if full.parent() != Some(base) {
        bail!("Report must be in the session directory");
    }
    Ok(full.strip_prefix(base)?.to_owned())
}
