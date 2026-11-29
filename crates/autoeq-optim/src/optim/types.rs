//! Backend execution callbacks and shared objective inputs.

pub use autoeq_objective::optim::types::MultiObjectiveData;

/// Progress callback: (iteration, best_loss, epa_preference) -> continue/stop
///
/// Used to thread per-iteration optimizer progress through the room EQ call chain.
/// `epa_preference` is `Some` when EPA is computed (every N iterations), `None` otherwise.
pub type OptimProgressCallback =
    Box<dyn FnMut(usize, f64, Option<f64>) -> crate::de::CallbackAction + Send>;

use autoeq_objective::optim::PhysicalResidual;

/// Pareto-optimal filter solution
#[derive(Debug, Clone)]
pub struct ParetoFilter {
    /// Optimized parameters
    pub params: Vec<f64>,
    /// Flatness loss value
    pub flatness_loss: f64,
    /// Score loss value (if computed)
    pub score_loss: Option<f64>,
    /// Number of filters used
    pub num_filters: usize,
    /// Convergence status
    pub converged: bool,
    /// Physical residual re-scored on the named objective after the run,
    /// in dB against the recorded target. The scalar losses keep their
    /// own loss-type units; this is the comparable physical quantity.
    /// `None` for objectives without a single deviation curve or when
    /// the entry was constructed without re-scoring.
    pub physical: Option<PhysicalResidual>,
}

/// Whether a front entry is usable for dominance ranking.
///
/// Only finite-loss entries participate: a failed optimisation may still
/// leave a finite best-effort loss (kept, with `converged == false`), but a
/// non-finite loss (`NaN`/`±inf`) carries no ordering information — every
/// `NaN` comparison is false, so such an entry would otherwise survive
/// alongside a valid converged candidate.
fn is_rankable(filter: &ParetoFilter) -> bool {
    filter.flatness_loss.is_finite()
}

/// Extract non-dominated solutions from Pareto front
///
/// Entries with non-finite loss are filtered out before ranking (see
/// [`is_rankable`]). Finite best-effort entries from failed runs are kept and
/// ranked on equal footing with converged ones, except for exact ties in
/// both objectives, where a converged entry dominates a non-converged one so
/// callers can distinguish convergence from best-effort.
pub fn extract_non_dominated(filters: &[ParetoFilter]) -> Vec<&ParetoFilter> {
    let mut non_dominated = Vec::new();

    for candidate in filters {
        if !is_rankable(candidate) {
            continue;
        }
        let mut is_dominated = false;
        for other in filters {
            if std::ptr::eq(other, candidate) {
                continue;
            }
            if !is_rankable(other) {
                continue;
            }
            // other dominates candidate if:
            // - other has less or equal loss in all objectives
            // - and strictly less in at least one
            let other_flat_le = other.flatness_loss <= candidate.flatness_loss;
            let other_flat_lt = other.flatness_loss < candidate.flatness_loss;
            let other_filters_le = other.num_filters <= candidate.num_filters;
            let other_filters_lt = other.num_filters < candidate.num_filters;

            // Physical RMS participates only when both entries were
            // re-scored against the same target identity: residuals
            // against different targets are not comparable quantities.
            let (other_phys_le, other_phys_lt) = match (&other.physical, &candidate.physical) {
                (Some(a), Some(b))
                    if a.target_samples_sha256 == b.target_samples_sha256
                        && a.weighting == b.weighting
                        && a.band_hz == b.band_hz =>
                {
                    (
                        a.target_weighted_rms_db <= b.target_weighted_rms_db,
                        a.target_weighted_rms_db < b.target_weighted_rms_db,
                    )
                }
                _ => (true, false),
            };

            // Exact tie on both objectives: prefer the converged entry so a
            // finite best-effort result never masks a genuine convergence.
            let convergence_wins = other.converged
                && !candidate.converged
                && other_flat_le
                && other_filters_le
                && !other_flat_lt
                && !other_filters_lt;

            if (other_flat_le
                && other_filters_le
                && other_phys_le
                && (other_flat_lt || other_filters_lt || other_phys_lt))
                || convergence_wins
            {
                is_dominated = true;
                break;
            }
        }

        if !is_dominated {
            non_dominated.push(candidate);
        }
    }

    non_dominated
}

/// Print Pareto front for user selection
pub fn print_pareto_front(filters: &[ParetoFilter]) {
    log::info!("\nPareto-Optimal Filter Configurations:");
    log::info!("=====================================");
    log::info!("# | Filters | Flatness Loss | Physical RMS (dB) | Converged");
    log::info!("--+---------+---------------+-------------------+-----------");

    for (i, f) in filters.iter().enumerate() {
        let physical = f.physical.as_ref().map_or_else(
            || "-".to_string(),
            |p| format!("{:.3}", p.target_weighted_rms_db),
        );
        log::info!(
            "{} | {:3}     | {:12.6}   | {:17} | {}",
            i + 1,
            f.num_filters,
            f.flatness_loss,
            physical,
            if f.converged { "Yes" } else { "No" }
        );
    }

    log::info!("\nRecommendation: Choose the configuration with the fewest");
    log::info!("filters that meets your loss tolerance threshold.");
}
