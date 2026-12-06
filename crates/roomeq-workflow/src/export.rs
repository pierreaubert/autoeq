//! Filesystem adapter for crate-owned external export package generation.


pub use crate::output_bundle::external_journal::load_convolution_resources;
use anyhow::Context;
use crate::export_formats::{ConvolutionResource, ExportFormat, render_dsp_graph};
use roomeq_model::DspGraph;
use std::path::Path;

#[path = "export/consts.rs"]
mod consts;
#[path = "export/export_package_rollback.rs"]
mod export_package_rollback;
#[path = "export/helpers.rs"]
mod helpers;
#[path = "export/persist.rs"]
mod persist;
#[path = "export/publish.rs"]
mod publish;
#[cfg(test)]
#[path = "export/tests.rs"]
mod tests;
#[path = "export/types.rs"]
mod types;

pub(crate) use helpers::*;
pub use persist::*;
pub use publish::*;

use helpers::log_backend_delay;
use persist::stage_export_with_resources;

/// Render and persist one external artifact without packaging sidecars.
pub fn export_dsp_chain(
    graph: &DspGraph,
    format: ExportFormat,
    path: &Path,
    sample_rate: f64,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !graph
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.final_convolution_sha256.as_ref())
            .is_some_and(|inventory| !inventory.is_empty()),
        "bound convolution artifacts require export with verified sidecars"
    );
    let content = render_dsp_graph(graph, format, sample_rate)?;
    if format == ExportFormat::CamillaDsp {
        log_backend_delay(&crate::export_formats::camilladsp_delay_realization(
            graph,
            sample_rate,
        )?);
    }
    std::fs::write(path, content)
        .with_context(|| format!("failed to write external export '{}'", path.display()))?;
    Ok(())
}

/// Load exactly the graph-declared convolution resources, build an explicit
/// package in `roomeq-export`, then persist every returned member.
pub fn export_dsp_chain_with_convolution_sidecars(
    graph: &DspGraph,
    format: ExportFormat,
    path: &Path,
    sample_rate: f64,
    source_dir: &Path,
) -> anyhow::Result<()> {
    let resources = load_convolution_resources(graph, source_dir)?;
    export_dsp_chain_with_resources(graph, format, path, sample_rate, &resources)
}

/// Publish an external preset from the supplied immutable filter bytes.
///
/// # Errors
/// Returns an error if rendering, resource validation, or package publication fails.
pub fn export_dsp_chain_with_resources(
    graph: &DspGraph,
    format: ExportFormat,
    path: &Path,
    sample_rate: f64,
    resources: &[ConvolutionResource],
) -> anyhow::Result<()> {
    let file_name = path
        .file_name()
        .context("external export path must include a file name")?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staging = tempfile::Builder::new()
        .prefix(".roomeq-export-")
        .tempdir_in(parent)
        .with_context(|| {
            format!(
                "failed to stage external export beside '{}'",
                path.display()
            )
        })?;
    let staged_path = staging.path().join(file_name);
    stage_export_with_resources(graph, format, &staged_path, sample_rate, resources, path)?;
    publish_staged_export_package_with(&staged_path, path, || Ok(()))
}

/// Render an export into a staging directory using the final directory's names.
///
/// This lets callers prepare every package member without changing a prior
/// external export. `staging_path` and `destination_path` must use the same
/// file name so relative package references remain valid after publication.
///
/// # Errors
/// Returns an error when graph rendering, resource loading, or staging fails.
pub fn export_dsp_chain_with_convolution_sidecars_to_staging(
    graph: &DspGraph,
    format: ExportFormat,
    staging_path: &Path,
    sample_rate: f64,
    source_dir: &Path,
    destination_path: &Path,
) -> anyhow::Result<()> {
    let resources = load_convolution_resources(graph, source_dir)?;
    stage_export_with_resources(
        graph,
        format,
        staging_path,
        sample_rate,
        &resources,
        destination_path,
    )
}
