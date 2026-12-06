
use super::adjudicate::adjudicate_veto_removals;
use super::adjudicate::adjudicate_veto_removals_for_conditions;
use super::conditions::{VetoCondition, VetoConditionSet};
use super::consts::approximate_level_matched_loudness_sones;
use super::consts::level_matched_loudness_delta_sones;
use super::erb::backward_eliminate_veto_units;
use super::erb::erb_positions;
use super::erb::erb_weights;
use super::erb::evaluate_audibility_veto;
use super::helpers::affected_erb_width;
use super::helpers::filter_db_response;
use super::types::VetoEvaluation;
use super::types::apply_audibility_veto;
use math_audio_iir_fir::Biquad;
use ndarray::Array1;
use roomeq_model::{
    AssessmentConfidence, EnforcementState, FilterAudibilityConfig, FilterVetoVerdict,
    ReportOutcome, VetoDecision, VetoReason,
};

#[cfg(test)]
pub(super) mod audibility_veto_tests {
    use super::super::*;
    use super::*;
    use math_audio_iir_fir::BiquadFilterType;

    const SAMPLE_RATE: f64 = 48_000.0;

    fn grid() -> Array1<f64> {
        Array1::from(
            (0..200)
                .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 199.0))
                .collect::<Vec<_>>(),
        )
    }

    fn config() -> FilterAudibilityConfig {
        FilterAudibilityConfig {
            report_only: true,
            ..FilterAudibilityConfig::default()
        }
    }

    fn evaluate(filters: &[Biquad]) -> Vec<FilterVetoVerdict> {
        let freqs = grid();
        let evaluation = VetoEvaluation {
            filters,
            freqs: &freqs,
            listening_phon: 75.0,
            config: config(),
            hf_guard_start_hz: 1600.0,
            mode_proximity_evidence: &[],
        };
        evaluate_audibility_veto(&evaluation)
    }

    fn peak(db_gain: f64, freq: f64, q: f64) -> Biquad {
        Biquad::new(BiquadFilterType::Peak, freq, SAMPLE_RATE, q, db_gain)
    }

    #[test]
    fn sub_jnd_ripple_is_vetoed() {
        // 0.2 dB ripple at 500 Hz: far below the 1 dB JND floor.
        let verdicts = evaluate(&[peak(0.2, 500.0, 1.0)]);
        assert_eq!(verdicts.len(), 1);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        assert_eq!(verdicts[0].reason, VetoReason::SubJnd);
        assert!(verdicts[0].peak_delta_db < 1.0);
    }

    #[test]
    fn audible_midrange_peak_is_kept() {
        // 3 dB correction at 500 Hz, Q 1: clearly audible, wide enough.
        let verdicts = evaluate(&[peak(3.0, 500.0, 1.0)]);
        assert_eq!(verdicts[0].decision, VetoDecision::Keep);
        assert_eq!(verdicts[0].reason, VetoReason::Audible);
        assert!(verdicts[0].peak_delta_db > 1.0);
        assert!(verdicts[0].loudness_delta_sones > 0.0);
    }

    #[test]
    fn measured_mode_proximity_bans_audible_boost_but_not_cut() {
        let freqs = grid();
        let modes = [autoeq_optim::roomeq::ModeProximityEvidence {
            frequency_hz: 500.0,
            q: 8.0,
            prominence_db: 8.0,
            temporal_severity_db: None,
        }];
        let evaluation = VetoEvaluation {
            filters: &[peak(3.0, 500.0, 1.0)],
            freqs: &freqs,
            listening_phon: 75.0,
            config: config(),
            hf_guard_start_hz: 1600.0,
            mode_proximity_evidence: &modes,
        };
        let verdict = evaluate_audibility_veto(&evaluation);
        assert_eq!(verdict[0].decision, VetoDecision::Remove);
        assert_eq!(verdict[0].reason, VetoReason::ModeProximityBan);

        let evaluation = VetoEvaluation {
            filters: &[peak(-6.0, 500.0, 1.0)],
            ..evaluation
        };
        let verdict = evaluate_audibility_veto(&evaluation);
        assert_eq!(verdict[0].decision, VetoDecision::Keep);
    }

    #[test]
    fn sub_erb_notch_is_vetoed() {
        // Deep but ultra-narrow notch (-6 dB, Q25 spans ~0.3 ERB at 1 kHz):
        // peak clears JND, ERB width does not.
        let verdicts = evaluate(&[peak(-6.0, 1000.0, 25.0)]);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        assert_eq!(verdicts[0].reason, VetoReason::SubErbWidth);
        assert!(verdicts[0].peak_delta_db >= 1.0);
        assert!(verdicts[0].affected_erb_width < 0.5);
    }

    #[test]
    fn borderline_width_notch_is_kept() {
        // Same depth at Q12 spans ~0.63 ERB: above the 0.5 floor, so kept.
        let verdicts = evaluate(&[peak(-6.0, 1000.0, 12.0)]);
        assert_eq!(verdicts[0].decision, VetoDecision::Keep);
    }

    #[test]
    fn hf_high_q_is_vetoed() {
        // Narrow HF correction above the guard start.
        let verdicts = evaluate(&[peak(2.0, 8000.0, 6.0)]);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        assert_eq!(verdicts[0].reason, VetoReason::HighQAboveGuard);
    }

    #[test]
    fn broad_hf_shelf_is_kept() {
        // Broad HF shelf: above guard start but low Q, wide effect.
        let verdicts = evaluate(&[Biquad::new(
            BiquadFilterType::Highshelf,
            8000.0,
            SAMPLE_RATE,
            0.7,
            -2.0,
        )]);
        assert_eq!(verdicts[0].decision, VetoDecision::Keep);
        assert_eq!(verdicts[0].reason, VetoReason::Audible);
    }

    fn apply(
        filters: Vec<Biquad>,
        report_only: bool,
        experimental_ack: bool,
    ) -> (Vec<Biquad>, Vec<FilterVetoVerdict>) {
        let freqs = grid();
        let evaluation = VetoEvaluation {
            filters: &filters,
            freqs: &freqs,
            listening_phon: 75.0,
            config: FilterAudibilityConfig {
                report_only,
                allow_enforcement_with_experimental_proxy: experimental_ack,
                ..FilterAudibilityConfig::default()
            },
            hf_guard_start_hz: 1600.0,
            mode_proximity_evidence: &[],
        };
        apply_audibility_veto(filters.clone(), &evaluation)
    }

    #[test]
    fn report_only_records_without_removing() {
        let filters = vec![peak(0.2, 500.0, 1.0), peak(3.0, 500.0, 1.0)];
        let (kept, verdicts) = apply(filters, true, false);
        assert_eq!(kept.len(), 2, "report-only must not remove");
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        assert!(!verdicts[0].enforced);
    }

    #[test]
    fn enforcement_removes_with_reason_code() {
        let filters = vec![peak(0.2, 500.0, 1.0), peak(3.0, 500.0, 1.0)];
        let (kept, verdicts) = apply(filters, false, true);
        assert_eq!(kept.len(), 1);
        assert!(verdicts[0].enforced);
        assert_eq!(verdicts[0].reason, VetoReason::SubJnd);
        assert!(!verdicts[1].enforced);
    }

    #[test]
    fn enforcement_without_experimental_ack_stays_advisory() {
        // F12: the loudness proxy is unvalidated, so `report_only: false`
        // alone must not remove filters.
        let filters = vec![peak(0.2, 500.0, 1.0), peak(3.0, 500.0, 1.0)];
        let (kept, verdicts) = apply(filters, false, false);
        assert_eq!(
            kept.len(),
            2,
            "unacknowledged enforcement must stay advisory"
        );
        assert!(verdicts.iter().all(|verdict| !verdict.enforced));
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
    }

    #[test]
    fn disabled_config_passes_through_untouched() {
        let filters = vec![peak(0.2, 500.0, 1.0)];
        let freqs = grid();
        let evaluation = VetoEvaluation {
            filters: &filters,
            freqs: &freqs,
            listening_phon: 75.0,
            config: FilterAudibilityConfig {
                enabled: false,
                ..FilterAudibilityConfig::default()
            },
            hf_guard_start_hz: 1600.0,
            mode_proximity_evidence: &[],
        };
        // The clone is consumed while `evaluation` borrows the original;
        // the disabled path must return the set untouched with no verdicts.
        let (kept, verdicts) = apply_audibility_veto(filters.clone(), &evaluation);
        assert_eq!(kept.len(), 1);
        assert!(verdicts.is_empty());
    }

    #[test]
    fn veto_units_elimination_drops_inaudible_first() {
        let filters = vec![peak(0.1, 400.0, 1.0), peak(4.0, 400.0, 1.0)];
        let freqs = grid();
        let kept = backward_eliminate_veto_units(filters, &freqs, 75.0, 0.05);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].db_gain - 4.0).abs() < 1e-9);
    }

    #[test]
    fn float_dust_duplicate_endpoint_keeps_finite_width() {
        // Production clipped grids can start with float-dust duplicates
        // (measurement `exp(ln(20))` vs canonical `20.0`) mapping to one
        // ERB coordinate. Widths must stay finite, not collapse to infinity.
        let mut freqs = grid();
        freqs[0] = 19.999999999999996;
        freqs[1] = 20.0;
        let filter = peak(-6.0, 1000.0, 25.0);
        let response = filter_db_response(&filter, &freqs);
        let peak_db = response.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let erb = erb_positions(&freqs);
        assert_eq!(erb[0], erb[1], "test needs a dust-duplicate ERB step");
        let width = affected_erb_width(&response, &erb, (peak_db / 2.0).max(0.5));
        assert!(
            width.is_finite() && width < 0.5,
            "dust duplicates must not poison the width, got {width}"
        );
    }

    #[test]
    fn flat_background_loudness_is_order_of_magnitude_sones() {
        // Grounding check: a flat shape at 75 phons must yield ~11 sones.
        let freqs = grid();
        let shape = Array1::<f64>::zeros(freqs.len());
        let erb = erb_positions(&freqs);
        let weights = erb_weights(&freqs);
        let loudness =
            approximate_level_matched_loudness_sones(&shape, &erb, weights.as_ref(), 75.0);
        assert!(
            (loudness - 11.3).abs() < 3.0,
            "flat-75phon loudness should be ~11 sones, got {loudness:.2}"
        );
    }

    #[test]
    fn linear_intensity_loudness_scales_convexly_across_listening_levels() {
        // B11 regression: +10 dB must grow by ~1.7x (Stevens/Zwicker on linear
        // intensity) and +40 dB by > 6x, never the concave dB^0.23 (~1.21x).
        let freqs = grid();
        let shape = Array1::<f64>::zeros(freqs.len());
        let erb = erb_positions(&freqs);
        let weights = erb_weights(&freqs);
        let l40 = approximate_level_matched_loudness_sones(&shape, &erb, weights.as_ref(), 40.0);
        let l50 = approximate_level_matched_loudness_sones(&shape, &erb, weights.as_ref(), 50.0);
        let l80 = approximate_level_matched_loudness_sones(&shape, &erb, weights.as_ref(), 80.0);
        let ratio_10db = l50 / l40;
        let ratio_40db = l80 / l40;
        assert!(
            (1.5..=2.3).contains(&ratio_10db),
            "+10 dB loudness growth should be ~1.7-2.0x, got {ratio_10db:.3}x"
        );
        assert!(
            ratio_40db > 6.0,
            "+40 dB loudness growth should exceed 6x (not 1.21x), got {ratio_40db:.3}x"
        );
    }

    #[test]
    fn loudness_proxy_is_level_matched_shape_only() {
        // The proxy re-anchors each shape to its own mean: a pure
        // broadband gain cancels by construction (this is the labelled
        // semantics, not absolute loudness), while a localized peak
        // changes the shape and registers.
        let freqs = grid();
        let erb = erb_positions(&freqs);
        let weights = erb_weights(&freqs);
        let zeros = Array1::<f64>::zeros(freqs.len());
        let flat_gain = Array1::<f64>::from_elem(freqs.len(), 6.0);
        let gain_delta = level_matched_loudness_delta_sones(
            &[zeros.clone(), flat_gain],
            1,
            &erb,
            weights.as_ref(),
            75.0,
        );
        assert!(
            gain_delta < 1e-9,
            "broadband gain must cancel in a level-matched shape proxy, got {gain_delta}"
        );
        let mut peak_shape = zeros.clone();
        let mid = freqs.len() / 2;
        peak_shape[mid] = 12.0;
        let peak_delta = level_matched_loudness_delta_sones(
            &[zeros, peak_shape],
            1,
            &erb,
            weights.as_ref(),
            75.0,
        );
        assert!(
            peak_delta > 0.0,
            "localized peak must register, got {peak_delta}"
        );
    }

    fn adjudicate_config(enforce: bool) -> AdjudicationConfig {
        AdjudicationConfig {
            listening_phon: 75.0,
            per_step_quantum_sones: 0.35,
            cumulative_cap_sones: None,
            local_deviation_cap_db: 1.0,
            enforce,
            model_version: String::from("test"),
        }
    }

    fn nominate(filters: &[Biquad]) -> (Array1<f64>, Vec<FilterVetoVerdict>) {
        let freqs = grid();
        let evaluation = VetoEvaluation {
            filters,
            freqs: &freqs,
            listening_phon: 75.0,
            config: config(),
            hf_guard_start_hz: 1600.0,
            mode_proximity_evidence: &[],
        };
        let verdicts = evaluate_audibility_veto(&evaluation);
        (freqs, verdicts)
    }

    fn composite_of(filters: &[Biquad], freqs: &Array1<f64>) -> Array1<f64> {
        filters
            .iter()
            .map(|filter| filter_db_response(filter, freqs))
            .fold(Array1::zeros(freqs.len()), |mut sum, response| {
                sum += &response;
                sum
            })
    }

    #[test]
    fn sub_jnd_ripple_accepts_identity_with_stable_f0() {
        // Single 0.2 dB ripple: nominated, then accepted down to the
        // identity solution. Twin report-only run shares the F0 id and
        // keeps the filter as a mere candidate.
        let filters = vec![peak(0.2, 500.0, 1.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        let adjudication = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert!(adjudication.kept.is_empty(), "identity must be reachable");
        assert_eq!(adjudication.removed.len(), 1);
        assert_eq!(adjudication.removed[0].index, 0);
        assert!(verdicts[0].enforced);
        let record = &verdicts[0].acceptance;
        assert_eq!(record.outcome, ReportOutcome::AcceptedRemoval);
        assert_eq!(record.enforcement, EnforcementState::Enforced);
        // F12: the proxy has no listener validation; accepted removals stay
        // Low confidence even when enforced.
        assert_eq!(record.confidence, AssessmentConfidence::Low);
        assert_eq!(record.provenance.reference, adjudication.f0_reference_id);
        assert_eq!(record.provenance.model, "heuristic-erb-proxy");
        assert!(
            adjudication.cumulative_loudness_delta_sones <= 0.35 + 1e-9,
            "cumulative {} exceeds one quantum",
            adjudication.cumulative_loudness_delta_sones
        );
        assert!(
            adjudication.max_local_deviation_db <= 1.0 + 1e-9,
            "local {} exceeds JND",
            adjudication.max_local_deviation_db
        );

        let (_, mut verdicts_ro) = nominate(&filters);
        let ro = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts_ro,
            &freqs,
            &adjudicate_config(false),
        );
        assert_eq!(ro.kept.len(), 1, "report-only removes nothing");
        assert!(ro.removed.is_empty());
        assert_eq!(ro.f0_reference_id, adjudication.f0_reference_id);
        assert_eq!(
            verdicts_ro[0].acceptance.outcome,
            ReportOutcome::CandidateRemoval
        );
        assert_eq!(
            verdicts_ro[0].acceptance.enforcement,
            EnforcementState::Advisory
        );
    }

    #[test]
    fn audible_narrow_resonance_survives_erb_nomination() {
        // Deep narrow notch: the width heuristic nominates it, but removing
        // it would move one region by 6 dB, so adjudication keeps it. Width
        // alone never authorizes removal.
        let filters = vec![peak(-6.0, 1000.0, 25.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        assert_eq!(verdicts[0].reason, VetoReason::SubErbWidth);
        let adjudication =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &adjudicate_config(true));
        assert_eq!(adjudication.kept.len(), 1, "resonance must be retained");
        assert!(adjudication.removed.is_empty());
        assert!(!verdicts[0].enforced);
        assert_eq!(verdicts[0].acceptance.outcome, ReportOutcome::Keep);
        assert!(
            verdicts[0].acceptance.reason.contains("local deviation"),
            "rejection must name the guard, got: {}",
            verdicts[0].acceptance.reason
        );
    }

    #[test]
    fn cancelling_pair_is_retained() {
        // +3 dB and -3 dB at the same center cancel out, but removing either
        // one alone shifts the response by 3 dB: one-at-a-time evaluation
        // keeps both. Joint removal is future work, not assumed safe.
        let filters = vec![peak(3.0, 500.0, 2.0), peak(-3.0, 500.0, 2.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        let adjudication = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert_eq!(adjudication.kept.len(), 2);
        assert!(adjudication.removed.is_empty());
        for verdict in &verdicts {
            assert_eq!(verdict.acceptance.outcome, ReportOutcome::Keep);
        }
    }

    #[test]
    fn overlapping_redundant_pair_simplifies_within_bounds() {
        // Two identical 0.4 dB cuts at one center: each removal is locally
        // sub-JND and cumulatively bounded, so both go and the chain ends
        // 0.8 dB from F0 at worst.
        let filters = vec![peak(-0.4, 500.0, 1.0), peak(-0.4, 500.0, 1.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        let adjudication =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &adjudicate_config(true));
        assert!(adjudication.kept.is_empty());
        assert_eq!(adjudication.removed.len(), 2);
        assert!(adjudication.max_local_deviation_db <= 1.0 + 1e-9);
        assert!(adjudication.cumulative_loudness_delta_sones <= 0.35 + 1e-9);
    }

    #[test]
    fn accumulated_skirt_overlap_stops_at_the_local_cap() {
        // Four overlapping 0.8 dB ripples: each is individually negligible,
        // but their skirts stack — after the first removal the next would
        // move one region by ~1.5 dB, so the local guard stops the walk
        // with the rest unevaluated rather than assumed safe.
        let cluster = [400.0, 500.0, 630.0, 800.0];
        let filters: Vec<Biquad> = cluster.iter().map(|&f| peak(0.8, f, 1.0)).collect();
        let (freqs, mut verdicts) = nominate(&filters);
        assert!(
            verdicts.iter().all(|v| v.decision == VetoDecision::Remove),
            "test needs four nominated ripples"
        );
        let adjudication = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert!(
            (1..=2).contains(&adjudication.removed.len()),
            "walk should stop after one or two removals, removed {}",
            adjudication.removed.len()
        );
        assert!(
            adjudication.max_local_deviation_db <= 1.0 + 1e-9,
            "local drift unbounded: {}",
            adjudication.max_local_deviation_db
        );
        assert!(
            verdicts
                .iter()
                .any(|v| v.acceptance.reason.contains("local deviation")),
            "rejection must name the local guard"
        );
    }

    #[test]
    fn declared_tight_budget_binds_before_default() {
        // The default quantum accepts these ripples. At a fixed F0 level,
        // even the first removal exceeds the declared 1e-5 cap. Previously
        // re-normalizing each candidate hid broadband drift and let some pass.
        let freqs_spread = [100.0, 300.0, 700.0, 1500.0, 3000.0, 6000.0];
        let filters: Vec<Biquad> = freqs_spread.iter().map(|&f| peak(0.8, f, 2.0)).collect();
        let (freqs, mut verdicts) = nominate(&filters);
        let all = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert_eq!(all.removed.len(), filters.len());

        let (_, mut verdicts) = nominate(&filters);
        let mut budgeted = adjudicate_config(true);
        budgeted.cumulative_cap_sones = Some(0.00001);
        let adjudication =
            adjudicate_veto_removals(filters.clone(), &mut verdicts, &freqs, &budgeted);
        assert!(
            adjudication.removed.is_empty(),
            "tight budget must retain all filters at the frozen level, removed {}",
            adjudication.removed.len()
        );
        assert!(
            verdicts
                .iter()
                .any(|v| v.acceptance.reason.contains("cumulative")),
            "rejection must name the cumulative guard"
        );
        assert!(
            verdicts.iter().any(|v| v
                .acceptance
                .thresholds
                .iter()
                .any(|t| t.name == "pruning_budget_max_cumulative_delta")),
            "budget threshold must be recorded"
        );
    }

    #[test]
    fn rollback_reproduces_f0() {
        // Re-inserting removed filters at their stable indices must
        // reproduce the frozen composite bit-for-bit (up to float order).
        let filters = vec![
            peak(0.2, 400.0, 1.0),
            peak(3.0, 900.0, 1.0),
            peak(-0.3, 2500.0, 1.5),
        ];
        let (freqs, mut verdicts) = nominate(&filters);
        let adjudication = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert!(!adjudication.removed.is_empty());
        // Kept filters preserve original relative order, so they fill the
        // non-removed slots left to right.
        let mut restored: Vec<Option<Biquad>> = vec![None; filters.len()];
        let mut kept_iter = adjudication.kept.iter();
        for (index, slot) in restored.iter_mut().enumerate() {
            if adjudication.removed.iter().any(|r| r.index == index) {
                continue;
            }
            *slot = kept_iter.next().cloned();
        }
        for removed in &adjudication.removed {
            restored[removed.index] = Some(removed.filter.clone());
        }
        let restored_filters: Vec<Biquad> = restored
            .into_iter()
            .map(|slot| slot.expect("every slot filled"))
            .collect();
        let f0 = composite_of(&filters, &freqs);
        let back = composite_of(&restored_filters, &freqs);
        let drift = f0
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(drift < 1e-9, "rollback drifted by {drift}");
        let (_, mut restored_verdicts) = nominate(&restored_filters);
        let restored = adjudicate_veto_removals(
            restored_filters,
            &mut restored_verdicts,
            &freqs,
            &adjudicate_config(false),
        );
        assert_eq!(restored.f0_reference_id, adjudication.f0_reference_id);
    }

    #[test]
    fn verdict_filter_mismatch_never_removes() {
        let filters = vec![peak(0.2, 500.0, 1.0), peak(0.2, 700.0, 1.0)];
        let (_, mut verdicts) = nominate(&filters[..1]);
        let freqs = grid();
        let adjudication = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert_eq!(adjudication.kept.len(), 2, "ambiguous input keeps all");
        assert!(!adjudication.enforced);
        assert_eq!(
            verdicts[0].acceptance.enforcement,
            EnforcementState::NotEvaluated
        );
    }

    #[test]
    fn empty_set_adjudicates_cleanly() {
        let freqs = grid();
        let mut verdicts = Vec::new();
        let adjudication =
            adjudicate_veto_removals(Vec::new(), &mut verdicts, &freqs, &adjudicate_config(true));
        assert!(adjudication.kept.is_empty());
        assert!(adjudication.removed.is_empty());
        assert!(adjudication.f0_reference_id.starts_with("F0:"));
        assert!(adjudication.enforced);
    }

    #[test]
    fn veto_units_elimination_retains_finalist_for_adjudication() {
        // Loudness-only elimination never empties the set on its own: the
        // last filter survives even when negligible, because total
        // loudness alone cannot certify inaudibility. Identity is reached
        // only through post-pass adjudication with its local-deviation
        // guard (see sub_jnd_ripple_accepts_identity_with_stable_f0).
        let filters = vec![peak(0.1, 400.0, 1.0)];
        let freqs = grid();
        let kept = backward_eliminate_veto_units(filters, &freqs, 75.0, 0.05);
        assert_eq!(kept.len(), 1);
    }

    fn tight_config(local_cap_db: f64, quantum_sones: f64) -> AdjudicationConfig {
        AdjudicationConfig {
            listening_phon: 75.0,
            per_step_quantum_sones: quantum_sones,
            cumulative_cap_sones: None,
            local_deviation_cap_db: local_cap_db,
            enforce: true,
            model_version: String::from("psycho-fast"),
        }
    }

    /// B02: two compensating corrections with nearly matched proxy totals
    /// but distinct local envelopes. A small total-loudness difference must
    /// not bypass the local spectral guard or certify equivalence.
    #[test]
    fn psycho_fast_b02_local_guard_binds_despite_matched_totals() {
        let filters = vec![peak(0.9, 300.0, 1.0), peak(-0.9, 3_000.0, 1.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        for verdict in &verdicts {
            assert_eq!(
                verdict.decision,
                VetoDecision::Remove,
                "0.9 dB ripples must be nominated before adjudication"
            );
        }
        let held = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &tight_config(0.5, 0.35),
        );
        assert_eq!(held.kept.len(), 2, "local 0.9 dB moves exceed the 0.5 cap");
        assert!(held.removed.is_empty());
        let (freqs, mut verdicts) = nominate(&filters);
        let freed =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &tight_config(1.0, 0.35));
        assert_eq!(freed.removed.len(), 2, "control: 1.0 cap accepts");
        assert!(freed.max_local_deviation_db <= 1.0 + 1e-9);
    }

    /// B03: the cumulative walk is anchored to the frozen full chain.
    /// Re-inserting removed filters at their stable indices reproduces F0
    /// exactly, so rollback restores coefficients and history.
    #[test]
    fn psycho_fast_b03_cumulative_walk_anchored_to_frozen_f0() {
        let filters = vec![
            peak(-0.5, 500.0, 1.0),
            peak(-0.5, 500.0, 1.0),
            peak(-0.5, 500.0, 1.0),
            peak(-0.5, 500.0, 1.0),
        ];
        let (freqs, mut verdicts) = nominate(&filters);
        let f0 = composite_of(&filters, &freqs);
        let adjudication =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &adjudicate_config(true));
        assert!(
            !adjudication.removed.is_empty(),
            "small overlapping cuts must simplify within bounds"
        );
        assert!(
            adjudication.max_local_deviation_db <= 1.0 + 1e-9,
            "walk must stop at the local cap"
        );
        let mut restored = adjudication.kept.clone();
        let mut removed = adjudication.removed.clone();
        removed.sort_by_key(|entry| entry.index);
        for entry in removed {
            restored.insert(entry.index, entry.filter);
        }
        let rebuilt = composite_of(&restored, &freqs);
        let worst = rebuilt
            .iter()
            .zip(f0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(worst <= 1e-9, "rollback must reproduce F0, drift {worst}");
        let mut indices: Vec<usize> = adjudication
            .removed
            .iter()
            .map(|entry| entry.index)
            .collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(
            indices.len(),
            adjudication.removed.len(),
            "stable unique indices"
        );
    }

    fn condition_set<'a>(
        declared: &'a [String],
        conditions: &'a [VetoCondition],
    ) -> VetoConditionSet<'a> {
        VetoConditionSet {
            declared_ids: declared,
            conditions,
            aggregation: roomeq_model::BudgetAggregation::Max,
        }
    }

    /// B05/B06: every declared condition participates. A declared condition
    /// without evidence retains all filters; the same removal accepted on
    /// complete evidence is blocked, and the reference identity proves which
    /// evidence set decided.
    #[test]
    fn psycho_fast_b05_missing_condition_retains_all() {
        let filters = vec![peak(0.2, 500.0, 1.0)];
        let freqs = grid();
        let flat = VetoCondition {
            id: String::from("flat-background"),
            background_db: Array1::zeros(freqs.len()),
            listening_phon: 75.0,
        };
        let declared_complete = [String::from("flat-background")];
        let (_, mut verdicts) = nominate(&filters);
        let complete = adjudicate_veto_removals_for_conditions(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
            &condition_set(&declared_complete, std::slice::from_ref(&flat)),
        );
        assert_eq!(complete.removed.len(), 1, "complete evidence accepts");

        let declared_gap = [String::from("flat-background"), String::from("seat-2")];
        let (_, mut verdicts) = nominate(&filters);
        let gapped = adjudicate_veto_removals_for_conditions(
            filters,
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
            &condition_set(&declared_gap, std::slice::from_ref(&flat)),
        );
        assert_eq!(gapped.kept.len(), 1, "missing condition retains");
        assert!(gapped.removed.is_empty());
        assert_ne!(
            complete.f0_reference_id, gapped.f0_reference_id,
            "reference must bind the evidence actually consumed"
        );
    }

    /// B06: report-only walks the same greedy order hypothetically and keeps
    /// everything as advisory; enforcement on the identical input removes.
    /// Both modes share the frozen reference.
    #[test]
    fn psycho_fast_b06_report_only_never_removes() {
        let filters = vec![peak(-0.4, 500.0, 1.0), peak(-0.4, 500.0, 1.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        let enforced = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &adjudicate_config(true),
        );
        assert_eq!(enforced.removed.len(), 2);
        assert!(enforced.enforced);

        let (_, mut verdicts) = nominate(&filters);
        let advisory =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &adjudicate_config(false));
        assert_eq!(advisory.kept.len(), 2, "report-only keeps everything");
        assert!(advisory.removed.is_empty());
        assert!(!advisory.enforced);
        for verdict in &verdicts {
            assert_eq!(verdict.acceptance.outcome, ReportOutcome::CandidateRemoval);
            assert!(!verdict.enforced);
        }
        assert_eq!(enforced.f0_reference_id, advisory.f0_reference_id);
    }

    /// B07: the per-step quantum is a sharp documented boundary. Measuring
    /// the full-removal impact, then testing just below and just above it,
    /// flips the outcome with epsilon above numerical noise.
    #[test]
    fn psycho_fast_b07_quantum_boundary_epsilon() {
        let filters = vec![peak(-0.4, 500.0, 1.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        let open = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &tight_config(1.0, f64::MAX),
        );
        assert_eq!(open.removed.len(), 1);
        let impact = open.cumulative_loudness_delta_sones;
        assert!(impact > 1e-12, "impact must be resolvable, got {impact}");

        let (_, mut verdicts) = nominate(&filters);
        let below = adjudicate_veto_removals(
            filters.clone(),
            &mut verdicts,
            &freqs,
            &tight_config(1.0, impact * (1.0 - 1e-6)),
        );
        assert!(below.removed.is_empty(), "below-quantum retains");

        let (_, mut verdicts) = nominate(&filters);
        let above = adjudicate_veto_removals(
            filters,
            &mut verdicts,
            &freqs,
            &tight_config(1.0, impact * (1.0 + 1e-6)),
        );
        assert_eq!(above.removed.len(), 1, "above-quantum removes");
    }

    /// C01: one common EQ applied to two seats leaves their relative
    /// response difference unchanged, through the production filter
    /// renderer. Shared EQ is a common correction, never a reduction of
    /// seat-to-seat variation.
    #[test]
    fn psycho_fast_c01_common_eq_preserves_seat_difference() {
        let freqs = grid();
        let seat_a = Array1::from(
            freqs
                .iter()
                .map(|f| 3.0 * (f.ln() / 1_000.0_f64.ln()).sin())
                .collect::<Vec<_>>(),
        );
        let seat_b = Array1::from(
            freqs
                .iter()
                .map(|f| 2.0 * (f.ln() / 500.0_f64.ln()).cos())
                .collect::<Vec<_>>(),
        );
        let common = filter_db_response(&peak(-4.0, 120.0, 1.5), &freqs);
        let drift = (&seat_a + &common) - (&seat_b + &common) - (&seat_a - &seat_b);
        let worst = drift
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(worst <= 1e-12, "common EQ moved relative seats by {worst}");
    }

    /// W1 (narrow-resonance witness): the B01 correction survives through
    /// the actual adjudication path into emitted DSP. The kept composite
    /// still carries the -6 dB correction at 1 kHz; nothing silently
    /// dropped it downstream of the nomination.
    #[test]
    fn psycho_fast_w1_narrow_resonance_emitted_dsp() {
        let filters = vec![peak(-6.0, 1_000.0, 25.0)];
        let (freqs, mut verdicts) = nominate(&filters);
        assert_eq!(verdicts[0].decision, VetoDecision::Remove);
        let adjudication =
            adjudicate_veto_removals(filters, &mut verdicts, &freqs, &adjudicate_config(true));
        assert_eq!(adjudication.kept.len(), 1);
        let emitted = composite_of(&adjudication.kept, &freqs);
        let (center, _) = freqs
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - 1_000.0)
                    .abs()
                    .partial_cmp(&(*b - 1_000.0).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("nonempty grid");
        assert!(
            emitted[center] <= -3.0,
            "emitted DSP lost the narrow correction: {}",
            emitted[center]
        );
    }
}
