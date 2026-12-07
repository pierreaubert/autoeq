
use super::super::benchmark_manifest::benchmark_manifest;
use super::super::helpers::FIXED_MANIFEST;
use super::super::helpers::repository_root;
use super::super::helpers::sha256_hex;
use super::super::types::fixture_provenance;
use super::super::*;
use super::benchmark_cell_spec::BenchmarkCellSpec;
use super::benchmark_cell_spec::ensure_unique_spec_ids;
use super::cell_purpose::CellPurpose;
use super::consts::EXPECTED_CELL_COUNT;
use super::consts::ROOT_CAPS;
use super::types::CellSpecBuildContext;
use super::types::CellSpecInventory;
use std::collections::BTreeSet;

/// Generate the immutable 841-cell matrix from the pinned manifest and registry.
pub fn benchmark_cell_specs() -> Result<Vec<BenchmarkCellSpec>, String> {
    let manifest = benchmark_manifest()?;
    if !manifest.seed_set.contains(&42) {
        return Err("the fixed controlled matrix requires seed 42".to_string());
    }
    let root = repository_root();
    let manifest_sha = sha256_hex(FIXED_MANIFEST.as_bytes());
    let fixture_ids = manifest
        .cases
        .iter()
        .map(|case| {
            let sources = snapshot_declared_sources(&root, &case.source_paths)?;
            let provenance = fixture_provenance(case, &sources)?;
            let bytes = serde_json::to_vec(&provenance).map_err(|error| error.to_string())?;
            Ok((case.id.as_str(), sha256_hex(&bytes)))
        })
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    let mut backends = autoeq_optim::optim::registry::all_algorithms()
        .into_iter()
        .map(|backend| {
            let name = backend.name().to_string();
            let callback = backend.capabilities().iteration_callback;
            (name, callback)
        })
        .collect::<Vec<_>>();
    backends.sort_by(|left, right| left.0.cmp(&right.0));
    if backends.len() != 16 {
        return Err(format!(
            "controlled matrix expects 16 registered backends, found {}",
            backends.len()
        ));
    }
    let callback_count = backends.iter().filter(|(_, callback)| *callback).count();
    if callback_count != 12 {
        return Err(format!(
            "controlled matrix expects 12 callback-capable backends, found {callback_count}"
        ));
    }
    let analytic_case = manifest
        .cases
        .iter()
        .find(|case| case.kind == "analytic_peq" && case.domain == "headphone")
        .ok_or_else(|| "fixed manifest has no analytic headphone case".to_string())?;

    let mut specs = Vec::with_capacity(EXPECTED_CELL_COUNT);
    let context = CellSpecBuildContext {
        manifest: &manifest,
        manifest_sha256: &manifest_sha,
    };
    for case in &manifest.cases {
        let fixture_hash = fixture_ids
            .get(case.id.as_str())
            .ok_or_else(|| format!("missing source identity for {}", case.id))?;
        for (backend, _) in &backends {
            for &seed in &manifest.seed_set {
                for cap in ROOT_CAPS {
                    specs.push(BenchmarkCellSpec::new(
                        case,
                        fixture_hash,
                        &context,
                        backend,
                        seed,
                        cap,
                        CellPurpose::Ordinary,
                    )?);
                }
            }
            for (purpose, cap) in [
                (CellPurpose::Adaptive, 128),
                (CellPurpose::Adaptive, 512),
                (CellPurpose::Adaptive, 2048),
                (CellPurpose::Refinement, 128),
                (CellPurpose::Refinement, 512),
                (CellPurpose::Refinement, 2048),
            ] {
                specs.push(BenchmarkCellSpec::new(
                    case,
                    fixture_hash,
                    &context,
                    backend,
                    42,
                    cap,
                    purpose,
                )?);
            }
        }
        for backend in ["autoeq:nsga2", "autoeq:nsga3", "autoeq:bo"] {
            specs.push(BenchmarkCellSpec::new(
                case,
                fixture_hash,
                &context,
                backend,
                42,
                512,
                CellPurpose::ParetoFront,
            )?);
        }
    }
    let analytic_hash = fixture_ids
        .get(analytic_case.id.as_str())
        .ok_or_else(|| "missing analytic fixture source identity".to_string())?;
    for (backend, supports_callback) in &backends {
        let purpose = if *supports_callback {
            CellPurpose::ObserverStop
        } else {
            CellPurpose::ObserverUnsupported
        };
        specs.push(BenchmarkCellSpec::new(
            analytic_case,
            analytic_hash,
            &context,
            backend,
            42,
            128,
            purpose,
        )?);
    }
    let ids = specs
        .iter()
        .map(|spec| spec.cell_id.as_str())
        .collect::<BTreeSet<_>>();
    ensure_unique_spec_ids(&specs)?;
    if specs.len() != EXPECTED_CELL_COUNT || ids.len() != EXPECTED_CELL_COUNT {
        return Err(format!(
            "controlled matrix generation produced {} rows and {} unique IDs, expected {EXPECTED_CELL_COUNT}",
            specs.len(),
            ids.len()
        ));
    }
    Ok(specs)
}

/// Return the planned matrix and its canonical SHA-256 inventory identity.
pub fn benchmark_cell_spec_inventory() -> Result<CellSpecInventory, String> {
    let cells = benchmark_cell_specs()?;
    let bytes = serde_json::to_vec(&cells).map_err(|error| error.to_string())?;
    Ok(CellSpecInventory {
        schema: "autoeq.optimizer_benchmark_cell_inventory/v1",
        expected_cell_count: cells.len(),
        spec_inventory_sha256: sha256_hex(&bytes),
        cells,
    })
}
