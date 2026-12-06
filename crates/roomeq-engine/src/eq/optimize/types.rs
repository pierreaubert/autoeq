
use super::super::search_checkpoint::SearchCheckpoint;
use super::helpers::SCALED_MICRO_GAIN_DB;
use math_audio_iir_fir::Biquad;

pub(super) struct AdaptiveSelection {
    pub(super) filters: Vec<Biquad>,
    pub(super) loss: f64,
    pub(super) optimizer_evidence: Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    /// Per-pass observation record for would-stop replay. Recorded only:
    /// the stall decision still uses the existing scalar threshold.
    pub(super) search_checkpoints: Vec<SearchCheckpoint>,
}

/// Report for an applied total-boost scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct TotalBoostScaling {
    pub(super) original_sum_db: f64,
    pub(super) scaled_sum_db: f64,
    pub(super) alpha: f64,
    pub(super) filters_scaled: usize,
}

/// Scale down positive PEQ gains when their sum exceeds `budget_db`.
///
/// Cuts are never touched; only positive `db_gain` values scale, so the
/// correction keeps its direction while shedding unaffordable boost.
/// Coefficients are recomputed via `update_params`, and scaled filters that
/// fall below [`SCALED_MICRO_GAIN_DB`] are dropped. Returns `None` when the
/// stack already fits the budget (the common case: no change at all).
/// Non-finite gain sums are left untouched for downstream fail-closed
/// validation instead of being silently zeroed.
pub(super) fn scale_filters_to_boost_budget(
    filters: &mut Vec<Biquad>,
    budget_db: f64,
) -> Option<TotalBoostScaling> {
    let original_sum_db: f64 = filters.iter().map(|filter| filter.db_gain.max(0.0)).sum();
    if !original_sum_db.is_finite() || original_sum_db <= budget_db {
        return None;
    }
    let alpha = budget_db / original_sum_db;
    let mut filters_scaled = 0usize;
    for filter in filters.iter_mut() {
        if filter.db_gain > 0.0 {
            filter.update_params(
                filter.filter_type,
                filter.freq,
                filter.srate,
                filter.q,
                filter.db_gain * alpha,
            );
            filters_scaled += 1;
        }
    }
    filters.retain(|filter| !(filter.db_gain > 0.0 && filter.db_gain < SCALED_MICRO_GAIN_DB));
    Some(TotalBoostScaling {
        original_sum_db,
        scaled_sum_db: original_sum_db * alpha,
        alpha,
        filters_scaled,
    })
}

#[cfg(test)]
pub(super) mod total_boost_budget_tests {
    use super::super::*;
    use super::*;

    fn peak(freq: f64, gain_db: f64) -> Biquad {
        Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            freq,
            48_000.0,
            2.0,
            gain_db,
        )
    }

    fn positive_sum(filters: &[Biquad]) -> f64 {
        filters.iter().map(|filter| filter.db_gain.max(0.0)).sum()
    }

    #[test]
    fn stack_within_budget_passes_through_untouched() {
        let mut filters = vec![peak(100.0, 4.0), peak(1000.0, 3.0), peak(200.0, -6.0)];
        let before: Vec<f64> = filters.iter().map(|filter| filter.db_gain).collect();
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
        let after: Vec<f64> = filters.iter().map(|filter| filter.db_gain).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn over_budget_stack_scales_positive_gains_only() {
        let mut filters = vec![
            peak(85.0, 6.0),
            peak(95.0, 6.0),
            peak(110.0, 6.0),
            peak(1000.0, -4.0),
        ];
        let scaling =
            scale_filters_to_boost_budget(&mut filters, 9.0).expect("18 dB stack must scale");
        assert_eq!(scaling.filters_scaled, 3);
        assert!((scaling.alpha - 0.5).abs() < 1e-12);
        assert!((positive_sum(&filters) - 9.0).abs() < 1e-9);
        assert_eq!(filters.len(), 4, "audible filters must survive");
        assert!((filters[0].db_gain - 3.0).abs() < 1e-12);
        assert_eq!(filters[3].db_gain, -4.0, "cuts must never scale");
        // Coefficients must follow the scaled gain, not the original.
        let response_db = 20.0 * filters[0].complex_response(85.0).norm().max(1e-12).log10();
        assert!(
            (response_db - 3.0).abs() < 0.15,
            "peak response {response_db:.3} dB must track scaled gain 3.0 dB"
        );
    }

    #[test]
    fn scaled_micro_filters_are_dropped() {
        let mut filters = vec![peak(85.0, 6.0), peak(95.0, 6.0), peak(200.0, 0.08)];
        let scaling =
            scale_filters_to_boost_budget(&mut filters, 6.0).expect("12.08 dB stack must scale");
        assert_eq!(scaling.filters_scaled, 3);
        assert_eq!(filters.len(), 2, "0.04 dB remnant must go");
        assert!(positive_sum(&filters) <= 6.0 + 1e-9);
    }

    #[test]
    fn nonfinite_gain_sum_is_left_untouched() {
        // Bypass the constructor's gain coercion to simulate corrupt state.
        let mut corrupt = peak(100.0, 1.0);
        corrupt.db_gain = f64::INFINITY;
        let mut filters = vec![corrupt];
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
        assert!(filters[0].db_gain.is_infinite());
    }

    #[test]
    fn empty_stack_fits_any_budget() {
        let mut filters = Vec::new();
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
    }
}
