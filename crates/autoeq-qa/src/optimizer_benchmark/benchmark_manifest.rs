
use super::ensure::ensure_unique_case_ids;
use super::ensure::ensure_unique_seeds;
use super::helpers::FIXED_MANIFEST;
use super::types::FilterLimits;
use super::types::FixtureDeclaration;
use super::types::MeasurementObjective;
use super::validate::validate_sample_rate_support;
use autoeq_optim::optim::ObjectiveDataBuilder;
use autoeq_optim::{LossType, PeqModel};
use ndarray::Array1;
use roomeq_engine::Curve;
use serde::{Deserialize, Serialize};

/// Input declaration for a fixed benchmark fixture.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BenchmarkManifest {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Default hard cap on candidate evaluations per backend invocation.
    pub default_evaluation_budget: usize,
    /// Default cooperative per-cell wall-clock cutoff in milliseconds.
    pub default_time_budget_millis: u64,
    /// Population size supplied where supported by each backend.
    pub population_size: usize,
    /// Number of PEQ filters optimized for every case.
    pub filter_count: usize,
    /// Optional budget sweep axis: when non-empty, every case/backend/
    /// seed cell runs at each listed evaluation budget (filter count
    /// fixed), so budget response is comparable without confounding.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evaluation_budgets: Vec<usize>,
    /// Optional filter-count sweep axis: when non-empty, every cell
    /// also runs at each listed filter count.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub filter_counts: Vec<usize>,
    /// Fixed seed set used for distribution summaries.
    pub seed_set: Vec<u64>,
    /// Digital realization rate used for all cases.
    pub sample_rate_hz: f64,
    /// Shared PEQ frequency, Q, and gain bounds.
    pub filter_limits: FilterLimits,
    /// Fixed cases with source and rights declarations.
    pub cases: Vec<FixtureDeclaration>,
    /// Optional explicit search-budget policy. When absent, the legacy
    /// fields resolve to the same effective per-cell budget; the
    /// checked-in fixture intentionally omits it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_budget: Option<autoeq_core::optim_types::SearchBudgetPolicy>,
}

impl BenchmarkManifest {
    /// Effective per-cell search budget: the explicit policy when set,
    /// otherwise the legacy manifest fields resolved verbatim.
    pub fn resolved_search_budget(
        &self,
        seed: u64,
    ) -> Option<autoeq_core::optim_types::ResolvedSearchBudget> {
        let policy = match &self.search_budget {
            Some(policy) => policy.clone(),
            None => {
                let mut policy = autoeq_core::optim_types::SearchBudgetPolicy::from_legacy(
                    autoeq_core::optim_types::SearchBudgetScope::Pass,
                    self.default_evaluation_budget,
                    0.0,
                    0.0,
                    Some(seed),
                )?;
                policy.latency_budget_ms = Some(self.default_time_budget_millis);
                policy
            }
        };
        Some(autoeq_core::optim_types::ResolvedSearchBudget {
            resolved_seed: policy.seed.or(Some(seed)),
            policy,
            stop_units: None,
        })
    }
}

/// Parse and validate the immutable checked-in fixture manifest.
pub fn benchmark_manifest() -> Result<BenchmarkManifest, String> {
    let manifest: BenchmarkManifest =
        serde_json::from_str(FIXED_MANIFEST).map_err(|error| error.to_string())?;
    if manifest.schema_version != 1
        || manifest.default_evaluation_budget == 0
        || manifest.default_time_budget_millis == 0
        || manifest.population_size == 0
        || manifest.filter_count == 0
        || manifest.seed_set.is_empty()
        || manifest.cases.is_empty()
    {
        return Err("optimizer benchmark manifest has an invalid schema or empty matrix".into());
    }
    ensure_unique_case_ids(&manifest.cases)?;
    ensure_unique_seeds(&manifest.seed_set)?;
    for (name, axis) in [
        ("evaluation_budgets", &manifest.evaluation_budgets),
        ("filter_counts", &manifest.filter_counts),
    ] {
        if axis.contains(&0) {
            return Err(format!(
                "optimizer benchmark manifest {name} must be positive"
            ));
        }
        let unique = axis
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if unique.len() != axis.len() {
            return Err(format!(
                "optimizer benchmark manifest {name} has duplicates"
            ));
        }
    }
    if let Some(policy) = &manifest.search_budget {
        policy
            .validate()
            .map_err(|error| format!("optimizer benchmark manifest search_budget: {error}"))?;
    }
    Ok(manifest)
}

pub(super) fn objective_for_curve(
    id: &str,
    freqs: Array1<f64>,
    response_db: Vec<f64>,
    declaration: &FixtureDeclaration,
    manifest: &BenchmarkManifest,
    sample_rate_hz: f64,
) -> Result<MeasurementObjective, String> {
    validate_sample_rate_support(declaration, sample_rate_hz)?;
    if response_db.len() != freqs.len() || response_db.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "{}:{id} has invalid measurement dimensions or values",
            declaration.id
        ));
    }
    let source_curve = Curve {
        freq: freqs.clone(),
        spl: Array1::from_vec(response_db.clone()),
        phase: None,
        ..Default::default()
    };
    let deviation = response_db.iter().map(|value| -value).collect::<Vec<_>>();
    let data = ObjectiveDataBuilder::new(
        freqs.clone(),
        Array1::zeros(freqs.len()),
        Array1::from(deviation),
        sample_rate_hz,
        PeqModel::Pk,
        if declaration.domain == "headphone" {
            LossType::HeadphoneFlat
        } else {
            LossType::SpeakerFlat
        },
    )
    .min_db(manifest.filter_limits.min_gain_db)
    .max_db(manifest.filter_limits.max_gain_db)
    .freq_range(declaration.frequency_min_hz, declaration.frequency_max_hz)
    .build()
    .map_err(|error| format!("{}:{id}: {error}", declaration.id))?;
    Ok(MeasurementObjective {
        id: id.to_string(),
        data,
        source_curve,
    })
}
