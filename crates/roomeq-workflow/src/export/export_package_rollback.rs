
use super::helpers::file_matches;
use anyhow::Context;
use std::path::PathBuf;

#[derive(Debug)]
pub(super) struct ExportPackageRollback {
    pub(super) main_path: Option<PathBuf>,
    pub(super) previous_main: Option<Vec<u8>>,
    pub(super) published_main: Option<Vec<u8>>,
    pub(super) created_sidecars: Vec<(PathBuf, Vec<u8>)>,
}

impl ExportPackageRollback {
    pub(super) fn restore(self) -> anyhow::Result<()> {
        let mut errors = Vec::new();
        if let Some(main_path) = self.main_path {
            match (self.previous_main, self.published_main) {
                (Some(previous), Some(published)) => match file_matches(&main_path, &published) {
                    Ok(true) => {
                        if let Err(error) =
                            crate::artifacts::write_file_atomically(&main_path, &previous)
                        {
                            errors.push(format!(
                                "could not restore '{}': {error}",
                                main_path.display()
                            ));
                        }
                    }
                    Ok(false) => errors.push(format!(
                        "external export '{}' changed before rollback",
                        main_path.display()
                    )),
                    Err(error) => errors.push(error.to_string()),
                },
                (None, Some(published)) => match file_matches(&main_path, &published) {
                    Ok(true) => {
                        if let Err(error) = std::fs::remove_file(&main_path) {
                            errors.push(format!(
                                "could not remove new export '{}': {error}",
                                main_path.display()
                            ));
                        }
                    }
                    Ok(false) => errors.push(format!(
                        "new external export '{}' changed before rollback",
                        main_path.display()
                    )),
                    Err(error) => errors.push(error.to_string()),
                },
                _ => {}
            }
        }
        for (path, bytes) in self.created_sidecars.into_iter().rev() {
            match file_matches(&path, &bytes) {
                Ok(true) => {
                    if let Err(error) = std::fs::remove_file(&path) {
                        errors.push(format!(
                            "could not remove new export sidecar '{}': {error}",
                            path.display()
                        ));
                    }
                }
                Ok(false) => errors.push(format!(
                    "new export sidecar '{}' changed before rollback",
                    path.display()
                )),
                Err(error) => errors.push(error.to_string()),
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            anyhow::bail!("{}", errors.join("; "))
        }
    }
}

pub(super) fn abort_export_publication<T>(
    rollback: ExportPackageRollback,
    error: anyhow::Error,
    context: &str,
) -> anyhow::Result<T> {
    match rollback.restore() {
        Ok(()) => Err(error).context(context.to_string()),
        Err(rollback_error) => Err(anyhow::anyhow!(
            "{context} ({error:#}); rollback also failed ({rollback_error:#})"
        )),
    }
}
