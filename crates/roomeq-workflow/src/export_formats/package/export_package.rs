
use super::super::hash::sha256_hex;
use super::export_package_member::ExportPackageMember;
use super::helpers::portable_member_key;
use super::validate::validate_member_path;
use anyhow::Context;
use std::collections::BTreeSet;
use std::path::Path;

/// Complete in-memory export package. Persistence belongs to workflow or
/// artifact-store adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPackage {
    pub members: Vec<ExportPackageMember>,
}

impl ExportPackage {
    /// Revalidate public members before persistence. The package may have been
    /// modified since construction; a filename/hash pair is not proof of bytes.
    pub fn validate_integrity(&self) -> anyhow::Result<()> {
        let mut paths = BTreeSet::new();
        for member in &self.members {
            validate_member_path(&member.relative_path)?;
            anyhow::ensure!(
                paths.insert(portable_member_key(&member.relative_path)?),
                "duplicate or case-insensitive export package member collision"
            );
            anyhow::ensure!(
                sha256_hex(&member.bytes) == member.sha256,
                "export package content hash mismatch for '{}'",
                member.relative_path.display()
            );
        }
        Ok(())
    }
    /// Read the typed delay contract from the exact packaged CamillaDSP
    /// artifact, including its backend-only additional latency. Other formats
    /// return None. Malformed or ambiguous declarations fail explicitly.
    pub fn camilladsp_delay_realization(
        &self,
    ) -> anyhow::Result<Option<crate::export_formats::CamillaDspDelayRealization>> {
        let mut report = None;
        for member in &self.members {
            let Ok(text) = std::str::from_utf8(&member.bytes) else {
                continue;
            };
            for line in text.lines() {
                if let Some(json) = line.strip_prefix("# roomeq_delay_realization: ") {
                    anyhow::ensure!(
                        report.is_none(),
                        "multiple CamillaDSP delay reports in one package"
                    );
                    report = Some(
                        serde_json::from_str(json)
                            .context("invalid packaged CamillaDSP delay report")?,
                    );
                }
            }
        }
        Ok(report)
    }

    pub fn new(mut members: Vec<ExportPackageMember>) -> anyhow::Result<Self> {
        members.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));
        let mut paths = BTreeSet::new();
        for member in &members {
            validate_member_path(&member.relative_path)?;
            anyhow::ensure!(
                paths.insert(portable_member_key(&member.relative_path)?),
                "export package contains duplicate or case-insensitive member '{}'",
                member.relative_path.display()
            );
        }
        Ok(Self { members })
    }

    pub fn member(&self, relative_path: &Path) -> Option<&ExportPackageMember> {
        self.members
            .iter()
            .find(|member| member.relative_path == relative_path)
    }
}
