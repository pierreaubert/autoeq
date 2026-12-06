
use super::super::benchmark_manifest::benchmark_manifest;
use super::super::ensure::ensure_unique_case_ids;
use super::super::helpers::FIXED_MANIFEST;
use super::super::helpers::repository_root;
use super::super::helpers::sha256_hex;
use super::super::types::fixture_provenance;
use super::super::*;
use super::benchmark_cell_spec::BenchmarkCellSpec;
use super::benchmark_cell_spec::ensure_unique_spec_ids;
use super::cell_purpose::CellPurpose;
use super::consts::RATE_CANARY_BACKEND_NAMES;
use super::consts::RATE_CANARY_CASE_IDS;
use super::consts::RATE_CANARY_CELL_COUNT;
use super::consts::RATE_CANARY_INVENTORY_SCHEMA;
use super::consts::RATE_CANARY_SAMPLE_RATES_HZ;
use super::types::CellSpecBuildContext;
use super::types::CellSpecPlan;
use super::types::RateCanaryCellSpecInventory;

/// Generate the bounded 44.1/96 kHz filter-realization canary inventory.
///
/// The rates in this inventory describe digital filter synthesis and numerical
/// realization only; fixture acquisition rates remain unknown where unrecorded.
///
/// # Errors
/// Returns an error if the fixed manifest, registry, fixture provenance, or
/// sample-rate support does not match the declared 112-cell matrix.
pub fn rate_canary_cell_spec_inventory() -> Result<RateCanaryCellSpecInventory, String> {
    let cells = rate_canary_cell_specs()?;
    let bytes = serde_json::to_vec(&cells).map_err(|error| error.to_string())?;
    Ok(RateCanaryCellSpecInventory {
        schema: RATE_CANARY_INVENTORY_SCHEMA,
        expected_cell_count: cells.len(),
        spec_inventory_sha256: sha256_hex(&bytes),
        sample_rate_scope: "digital_filter_realization_hz; measurement_capture_rate_not_asserted",
        sample_rates_hz: RATE_CANARY_SAMPLE_RATES_HZ.to_vec(),
        cells,
    })
}

/// Generate all declared ordinary, adaptive, refinement, Pareto, and observer rate cells.
///
/// # Errors
/// Returns an error if registry cardinality, fixture identity, or rate/band
/// validation differs from the fixed canary contract.
pub fn rate_canary_cell_specs() -> Result<Vec<BenchmarkCellSpec>, String> {
    let manifest = benchmark_manifest()?;
    if !manifest.seed_set.contains(&42) {
        return Err("the rate canary requires seed 42".to_string());
    }
    ensure_unique_case_ids(&manifest.cases)?;
    let mut case_ids = manifest
        .cases
        .iter()
        .map(|case| case.id.as_str())
        .collect::<Vec<_>>();
    case_ids.sort_unstable();
    let mut expected_case_ids = RATE_CANARY_CASE_IDS.to_vec();
    expected_case_ids.sort_unstable();
    if case_ids != expected_case_ids {
        return Err(format!(
            "rate canary manifest cases differ from the fixed three-case plan: {case_ids:?}"
        ));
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
            let supports_callback = backend.capabilities().iteration_callback;
            (name, supports_callback)
        })
        .collect::<Vec<_>>();
    backends.sort_by(|left, right| left.0.cmp(&right.0));
    let backend_names = backends
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    let mut expected_backends = RATE_CANARY_BACKEND_NAMES.to_vec();
    expected_backends.sort_unstable();
    if backend_names != expected_backends {
        return Err(format!(
            "registered backend set differs from fixed rate-canary plan: {backend_names:?}"
        ));
    }
    let analytic_case = manifest
        .cases
        .iter()
        .find(|case| case.kind == "analytic_peq" && case.domain == "headphone")
        .ok_or_else(|| "fixed manifest has no analytic headphone case".to_string())?;
    let context = CellSpecBuildContext {
        manifest: &manifest,
        manifest_sha256: &manifest_sha,
    };
    let mut specs = Vec::with_capacity(RATE_CANARY_CELL_COUNT);

    for sample_rate_hz in RATE_CANARY_SAMPLE_RATES_HZ {
        for case in &manifest.cases {
            let fixture_hash = fixture_ids
                .get(case.id.as_str())
                .ok_or_else(|| format!("missing source identity for {}", case.id))?;
            for (backend, _) in &backends {
                specs.push(BenchmarkCellSpec::new_for_rate_canary(
                    case,
                    fixture_hash,
                    &context,
                    backend,
                    CellSpecPlan {
                        seed: 42,
                        root_search_budget: 128,
                        purpose: CellPurpose::Ordinary,
                    },
                    sample_rate_hz,
                )?);
            }

            if !backends.iter().any(|(name, _)| name == "autoeq:de") {
                return Err("rate canary requires registered autoeq:de".to_string());
            }
            for (purpose, cap) in [(CellPurpose::Adaptive, 512), (CellPurpose::Refinement, 512)] {
                specs.push(BenchmarkCellSpec::new_for_rate_canary(
                    case,
                    fixture_hash,
                    &context,
                    "autoeq:de",
                    CellSpecPlan {
                        seed: 42,
                        root_search_budget: cap,
                        purpose,
                    },
                    sample_rate_hz,
                )?);
            }

            for backend in ["autoeq:nsga2", "autoeq:nsga3", "autoeq:bo"] {
                if !backends.iter().any(|(name, _)| name == backend) {
                    return Err(format!("rate canary requires registered {backend}"));
                }
                specs.push(BenchmarkCellSpec::new_for_rate_canary(
                    case,
                    fixture_hash,
                    &context,
                    backend,
                    CellSpecPlan {
                        seed: 42,
                        root_search_budget: 512,
                        purpose: CellPurpose::ParetoFront,
                    },
                    sample_rate_hz,
                )?);
            }
        }

        let fixture_hash = fixture_ids
            .get(analytic_case.id.as_str())
            .ok_or_else(|| "missing analytic fixture source identity".to_string())?;
        for (backend, purpose) in [
            ("autoeq:cobra", CellPurpose::ObserverStop),
            ("autoeq:cobyla", CellPurpose::ObserverUnsupported),
        ] {
            let supports_callback = backends
                .iter()
                .find(|(name, _)| name == backend)
                .map(|(_, supports)| *supports)
                .ok_or_else(|| format!("rate canary requires registered {backend}"))?;
            let expected_support = purpose == CellPurpose::ObserverStop;
            if supports_callback != expected_support {
                return Err(format!(
                    "rate canary callback expectation for {backend} changed"
                ));
            }
            specs.push(BenchmarkCellSpec::new_for_rate_canary(
                analytic_case,
                fixture_hash,
                &context,
                backend,
                CellSpecPlan {
                    seed: 42,
                    root_search_budget: 128,
                    purpose,
                },
                sample_rate_hz,
            )?);
        }
    }

    ensure_unique_spec_ids(&specs)?;
    if specs.len() != RATE_CANARY_CELL_COUNT {
        return Err(format!(
            "rate canary produced {} cells, expected {RATE_CANARY_CELL_COUNT}",
            specs.len()
        ));
    }
    Ok(specs)
}
