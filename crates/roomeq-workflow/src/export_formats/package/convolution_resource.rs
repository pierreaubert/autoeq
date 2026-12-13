use super::super::extract::checked_convolution_resource_references;
use super::super::hash::sha256_hex;
use super::export_package_member::ExportPackageMember;
use super::helpers::contains_member_name;
use super::helpers::rebind_ledger_to_packaged_graph;
use super::helpers::unique_member_name;
use super::rewrite::rewrite_final_phase_references;
use super::rewrite::rewrite_plugins;
use super::validate::validate_final_convolution_identity;
use super::validate::validate_member_path;
use super::validate::validate_source_ledger;
use roomeq_model::DspGraph;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

/// Explicit resource supplied by a workflow adapter for a convolution path in
/// the canonical graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvolutionResource {
    pub reference: String,
    pub bytes: Arc<[u8]>,
}

impl ConvolutionResource {
    pub fn sha256(&self) -> String {
        sha256_hex(&self.bytes)
    }
}

/// Rewrite convolution references to package-local member names and return
/// the sidecar members without touching the filesystem.
pub fn package_convolution_sidecars(
    graph: &DspGraph,
    resources: &[ConvolutionResource],
    occupied_names: &BTreeSet<String>,
    reusable_names: &HashMap<String, String>,
) -> anyhow::Result<(DspGraph, Vec<ExportPackageMember>)> {
    validate_source_ledger(graph)?;
    validate_final_convolution_identity(graph, resources)?;
    let resources = resource_map(resources)?;
    let mut packaged_by_reference = HashMap::new();
    let mut assigned = occupied_names.clone();
    let mut members = BTreeMap::<String, ExportPackageMember>::new();

    // Group references by content hash so each unique asset is streamed,
    // hashed, and copied once no matter how many plugins reference it. The
    // byte comparison inside a hash bucket only guards against collisions.
    let mut content_groups = Vec::<(String, Arc<[u8]>, Vec<String>)>::new();
    let mut group_by_hash = HashMap::<String, usize>::new();
    for reference in checked_convolution_resource_references(graph)? {
        let bytes = resources.get(reference.as_str()).copied().ok_or_else(|| {
            anyhow::anyhow!("missing explicit convolution resource '{reference}'")
        })?;
        let hash = sha256_hex(bytes);
        let group = group_by_hash.get(&hash).copied().filter(|index| {
            content_groups
                .get(*index)
                .is_some_and(|(_, packaged, _)| packaged.as_ref() == bytes.as_ref())
        });
        let group = match group {
            Some(index) => index,
            None => {
                let index = content_groups.len();
                group_by_hash.insert(hash.clone(), index);
                content_groups.push((hash, Arc::clone(bytes), Vec::new()));
                index
            }
        };
        content_groups[group].2.push(reference);
    }
    for (hash, bytes, references) in content_groups {
        let reusable = references
            .iter()
            .filter_map(|reference| reusable_names.get(reference))
            .min()
            .cloned();
        let packaged_name = if let Some(existing) = reusable {
            validate_member_path(Path::new(&existing))?;
            if !contains_member_name(&assigned, &existing) {
                anyhow::bail!(
                    "reusable convolution member '{existing}' is not an occupied destination"
                );
            }
            existing
        } else {
            let preferred = Path::new(&references[0])
                .file_name()
                .and_then(|name| name.to_str())
                .filter(|name| !name.is_empty())
                .unwrap_or("room_eq_ir.wav");
            let packaged_name = unique_member_name(preferred, &assigned);
            assigned.insert(packaged_name.clone());
            // Reuse the grouping hash: the sidecar bytes are hashed once per
            // unique asset instead of once per reference plus once per member.
            validate_member_path(Path::new(&packaged_name))?;
            members.insert(
                packaged_name.clone(),
                ExportPackageMember {
                    relative_path: packaged_name.clone().into(),
                    bytes: Arc::clone(&bytes),
                    sha256: hash,
                },
            );
            packaged_name
        };
        for reference in references {
            packaged_by_reference.insert(reference, packaged_name.clone());
        }
    }

    let mut graph = graph.clone();

    rewrite_plugins(&mut graph.global_plugins, &packaged_by_reference)?;
    for chain in graph.channels.values_mut() {
        rewrite_plugins(&mut chain.plugins, &packaged_by_reference)?;
        if let Some(drivers) = chain.drivers.as_mut() {
            for driver in drivers {
                rewrite_plugins(&mut driver.plugins, &packaged_by_reference)?;
            }
        }
    }
    if let Some(mimo) = graph
        .metadata
        .as_mut()
        .and_then(|metadata| metadata.mimo_active_damping.as_mut())
        .filter(|mimo| mimo.enabled)
    {
        for route in &mut mimo.routes {
            if let Some(ref reference) = route.fir_wav_path {
                let packaged_name =
                    packaged_by_reference
                        .get(reference)
                        .cloned()
                        .ok_or_else(|| {
                            anyhow::anyhow!("missing explicit convolution resource '{reference}'")
                        })?;
                route.fir_wav_path = Some(packaged_name);
            }
        }
    }

    if let Some(inventory) = graph
        .metadata
        .as_mut()
        .and_then(|metadata| metadata.final_convolution_sha256.as_mut())
    {
        *inventory = inventory
            .iter()
            .map(|(reference, hash)| (packaged_by_reference[reference].clone(), hash.clone()))
            .collect();
    }
    rewrite_final_phase_references(&mut graph, &packaged_by_reference);
    rebind_ledger_to_packaged_graph(&mut graph)?;
    Ok((graph, members.into_values().collect()))
}

pub(crate) fn resource_map(
    resources: &[ConvolutionResource],
) -> anyhow::Result<HashMap<&str, &Arc<[u8]>>> {
    let mut by_reference = HashMap::new();
    for resource in resources {
        if resource.reference.trim().is_empty() {
            anyhow::bail!("convolution resource reference must not be empty");
        }
        if let Some(previous) = by_reference.insert(resource.reference.as_str(), &resource.bytes)
            && previous.as_ref() != resource.bytes.as_ref()
        {
            anyhow::bail!(
                "convolution resource '{}' was supplied with conflicting bytes",
                resource.reference
            );
        }
    }
    Ok(by_reference)
}
