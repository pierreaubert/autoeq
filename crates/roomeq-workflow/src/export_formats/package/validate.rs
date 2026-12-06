
use super::super::extract::checked_convolution_resource_references;
use super::super::hash::sha256_hex;
use super::convolution_resource::ConvolutionResource;
use super::convolution_resource::resource_map;
use super::helpers::is_reserved_windows_device_name;
use anyhow::Context;
use roomeq_model::DspGraph;
use std::collections::BTreeSet;
use std::path::{Component, Path};

/// Check workflow-bound filter bytes against the graph's final FIR inventory.
///
/// Legacy graphs may omit the inventory.
///
/// # Errors
/// Rejects missing, unbound, extra, or changed references in a final inventory.
pub fn validate_final_convolution_identity(
    graph: &DspGraph,
    resources: &[ConvolutionResource],
) -> anyhow::Result<()> {
    let references = checked_convolution_resource_references(graph)?;
    let Some(inventory) = graph
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.final_convolution_sha256.as_ref())
    else {
        return Ok(()); // Legacy/manual graphs have no final-workflow binding.
    };
    anyhow::ensure!(
        references.iter().collect::<BTreeSet<_>>() == inventory.keys().collect::<BTreeSet<_>>(),
        "final convolution inventory does not match graph references"
    );
    let supplied = resource_map(resources)?;
    for reference in references {
        let expected = inventory[&reference]
            .as_ref()
            .with_context(|| format!("final convolution artifact '{reference}' is unbound"))?;
        let bytes = supplied
            .get(reference.as_str())
            .with_context(|| format!("missing final convolution artifact '{reference}'"))?;
        anyhow::ensure!(
            sha256_hex(bytes) == *expected,
            "final convolution artifact '{reference}' changed since workflow completion"
        );
    }
    Ok(())
}

/// Repackaging can rename resources, but cannot validate a stale source claim.
pub(crate) fn validate_source_ledger(graph: &DspGraph) -> anyhow::Result<()> {
    use roomeq_model::decision_ledger::{DecisionStage, canonical_value_identity};
    let Some(ledger) = &graph.correction_decisions else {
        return Ok(());
    };
    ledger.validate().map_err(anyhow::Error::msg)?;
    let mut value = serde_json::to_value(graph)?;
    value
        .as_object_mut()
        .expect("graph is a JSON object")
        .remove("correction_decisions");
    let identity = canonical_value_identity(&value);
    if let Some(evidence) = &ledger.acceptance_evidence {
        anyhow::ensure!(
            evidence.matches(&identity.fingerprint),
            "stale source acceptance evidence cannot be rebound by packaging"
        );
    }
    for record in &ledger.decisions {
        anyhow::ensure!(
            record.stage != DecisionStage::Final
                || record.final_graph_identity.as_deref() == Some(identity.fingerprint.as_str()),
            "stale source decision '{}' cannot be rebound by packaging",
            record.decision_id
        );
    }
    if let Some(binding) = &ledger.payload_binding {
        anyhow::ensure!(
            binding.matches(&value, &identity.fingerprint),
            "stale source payload binding cannot be refreshed by packaging"
        );
    }
    Ok(())
}

pub(super) fn validate_member_path(path: &Path) -> anyhow::Result<()> {
    let path_text = path
        .to_str()
        .context("export package member path is not valid UTF-8")?;
    let portable_components = path_text.split('/').all(|component| {
        !component.is_empty()
            && component != "."
            && component != ".."
            && !component.ends_with([' ', '.'])
            && !component.chars().any(|character| {
                character.is_control()
                    || matches!(
                        character,
                        '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*'
                    )
            })
            && !is_reserved_windows_device_name(component)
    });
    if path_text.is_empty()
        || path_text.starts_with('/')
        || !portable_components
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        anyhow::bail!(
            "export package member '{}' must be a safe portable relative path",
            path.display()
        );
    }
    Ok(())
}
