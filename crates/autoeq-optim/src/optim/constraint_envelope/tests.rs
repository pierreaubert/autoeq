
use super::super::ObjectiveData;
use super::check::check_composite_gain_envelope;
use super::constrained_candidate::constrain_candidate;
use super::constraint_spec::finalize_candidate;
use super::enforce::enforce_local_q_at_centers;
use super::enforce::enforce_local_q_envelope_at_centers;
use super::gain_adjustment::project_gains_onto_envelopes;
use super::judge::judge_pareto_members_with_stop;
use super::helpers::VALIDATED_SUBDIVISIONS_PER_BIN;
use super::helpers::envelope_bound_at;
use super::helpers::policy_local_q_knots;
use crate::LossType;
use crate::PeqModel;

#[cfg(test)]
pub(super) mod constraint_envelope_tests {
    use super::super::super::OptimizerBackendCompletion;
    use super::super::super::optimize::{
        OptimizationOutcomeKind, OptimizerRunEvidence, classify_outcome,
    };
    use super::super::*;
    use super::*;
    use crate::optim::ObjectiveDataBuilder;
    use ndarray::Array1;

    struct CancelOnFirstScore {
        control: super::super::super::run_control::OptimizerRunControl,
        scores: std::sync::atomic::AtomicUsize,
    }

    impl super::super::super::loss::Objective for CancelOnFirstScore {
        fn compute(
            &self,
            _parameters: &[f64],
            _context: &super::super::super::loss::ObjectiveContext<'_>,
        ) -> f64 {
            if self
                .scores
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                == 0
            {
                self.control.request_cancel();
            }
            1.0
        }
    }

    fn flat_objective(freqs: Vec<f64>) -> ObjectiveData {
        let freqs = Array1::from_vec(freqs);
        let n = freqs.len();
        ObjectiveDataBuilder::new(
            freqs,
            Array1::zeros(n),
            Array1::from_elem(n, 5.0),
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20_000.0)
        .build()
        .expect("valid test objective")
    }

    fn log_grid() -> Vec<f64> {
        Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200).to_vec()
    }

    fn evidence_for(
        result: Result<(String, f64), (String, f64)>,
        x: &[f64],
    ) -> OptimizerRunEvidence {
        // Wide matching bounds: the termination under test comes from the
        // status text, never from a bound violation.
        let lower = vec![-1.0e300; x.len()];
        let upper = vec![1.0e300; x.len()];
        OptimizerRunEvidence::from_backend_result(
            "autoeq:cobyla",
            result,
            x,
            &lower,
            &upper,
            50,
            Some(3),
        )
    }

    #[test]
    fn pareto_front_validation_propagates_its_own_mid_pass_stop_without_partial_members() {
        use std::num::NonZeroUsize;

        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(8).expect("positive score budget"),
        );
        let mut data = flat_objective(log_grid());
        // SpeakerScore takes the custom Objective path in compute_base_fitness_single;
        // SpeakerFlat uses the prepared flat scorer and would never request cancellation.
        data.loss_type = LossType::SpeakerScore;
        data.objective = Some(std::sync::Arc::new(CancelOnFirstScore {
            control: control.clone(),
            scores: std::sync::atomic::AtomicUsize::new(0),
        }));
        let validation = data.with_validation_tracking(control.clone());
        let candidate = vec![500.0_f64.log10(), 1.0, 0.0];
        let result = judge_pareto_members_with_stop(
            "cancel-during-pareto",
            &[candidate.clone(), candidate],
            &validation,
            &ConstraintSpec::unconstrained(),
        );

        assert!(matches!(result, Err(ParetoValidationError::Stopped(_))));
        let snapshot = control.snapshot();
        assert!(snapshot.cancellation_requested);
        assert_eq!(snapshot.validation_evaluations_started, 1);
        assert_eq!(snapshot.validation_evaluations_completed, 1);
        assert_eq!(snapshot.validation_evaluations_refused, 0);
    }

    #[test]
    fn terminal_stop_does_not_mask_malformed_or_infeasible_front_errors() {
        use std::num::NonZeroUsize;

        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(8).expect("positive score budget"),
        );
        control.request_cancel();
        let data = flat_objective(log_grid()).with_validation_tracking(control.clone());
        let spec = ConstraintSpec::unconstrained();

        let malformed = judge_pareto_members_with_stop(
            "cancelled-malformed-front",
            &[vec![f64::NAN]],
            &data,
            &spec,
        );
        assert!(matches!(malformed, Err(ParetoValidationError::Invalid(_))));

        let empty = judge_pareto_members_with_stop("cancelled-empty-front", &[], &data, &spec);
        assert!(matches!(empty, Err(ParetoValidationError::Invalid(_))));

        let zero_boost = [(20.0, 0.0), (20_000.0, 0.0)];
        let restrictive = ConstraintSpec {
            boost_knots: Some(&zero_boost),
            ..ConstraintSpec::unconstrained()
        };
        let infeasible_front = vec![
            vec![500.0_f64.log10(), 1.0, 6.0],
            vec![1_000.0_f64.log10(), 1.0, 6.0],
        ];
        let infeasible = judge_pareto_members_with_stop(
            "cancelled-infeasible-front",
            &infeasible_front,
            &data,
            &restrictive,
        );
        assert!(matches!(infeasible, Err(ParetoValidationError::Invalid(_))));
        assert!(infeasible.unwrap_err().to_string().contains("refused all"));

        let snapshot = control.snapshot();
        assert!(snapshot.cancellation_requested);
        assert_eq!(snapshot.validation_evaluations_started, 0);
    }

    #[test]
    fn all_candidate_layouts_reject_nonfinite_parameters_without_envelopes() {
        for loss_type in [
            LossType::SpeakerFlat,
            LossType::DriversFlat,
            LossType::MultiSubFlat,
        ] {
            let mut data = flat_objective(log_grid());
            data.loss_type = loss_type;
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let error = constrain_candidate(
                    "invalid",
                    &[3.0, 1.0, value],
                    &data,
                    &ConstraintSpec::unconstrained(),
                )
                .unwrap_err();
                assert!(error.contains("nonfinite parameter at index 2"), "{error}");
            }
        }
    }

    #[test]
    fn optim_local_q_preserves_bass_and_caps_treble() {
        // Explicit two-cap fixture at an arbitrary 100/1000 Hz hinge: not a
        // production Schroeder crossover, so the test pins the mechanism
        // rather than a hard-coded band split.
        let knots = vec![(100.0, 10.0), (1000.0, 1.0)];
        // Log-frequency interpolation is exact at the geometric mid-hinge.
        assert!((envelope_bound_at(&knots, 316.227_766_016_837_9) - 5.5).abs() < 1e-9);
        let x = vec![60.0_f64.log10(), 8.0, -6.0, 6000.0_f64.log10(), 8.0, -6.0];
        let (out, adjustments) =
            enforce_local_q_at_centers(&x, PeqModel::Pk, LossType::SpeakerFlat, 12.0, Some(&knots))
                .expect("valid knots");
        // Bass filter keeps its high Q: the treble guard must not leak down.
        assert_eq!(out[1], 8.0);
        // Treble filter is capped at the local bound 1.0.
        assert_eq!(out[4], 1.0);
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].filter_index, 1);
        assert!((adjustments[0].local_cap - 1.0).abs() < 1e-12);
        assert!(!adjustments[0].bound_by_global());

        // A stricter global cap binds everywhere, including bass.
        let (out, adjustments) =
            enforce_local_q_at_centers(&x, PeqModel::Pk, LossType::SpeakerFlat, 0.5, Some(&knots))
                .expect("valid knots");
        assert_eq!(out[1], 0.5);
        assert_eq!(out[4], 0.5);
        assert!(adjustments.iter().all(|a| a.bound_by_global()));
    }

    #[test]
    fn optim_local_q_skips_shelf_filters() {
        // LsPk shelf Q is pinned and unused by the DSP core; a treble cap
        // must not rewrite it, while the peak still enforces.
        let knots = vec![(20.0, 0.5), (20_000.0, 0.5)];
        let x = vec![60.0_f64.log10(), 1.0, -3.0, 3000.0_f64.log10(), 4.0, -3.0];
        let (out, adjustments) = enforce_local_q_at_centers(
            &x,
            PeqModel::LsPk,
            LossType::SpeakerFlat,
            12.0,
            Some(&knots),
        )
        .expect("valid knots");
        assert_eq!(out[1], 1.0, "shelf Q must stay pinned");
        assert_eq!(out[4], 0.5, "peak Q enforces the local cap");
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].filter_index, 1);
    }

    #[test]
    fn optim_k3_envelope_adapter_matches_knot_slices() {
        // The frozen G1 K3 value type and the legacy knot slices share one
        // contract (log-frequency interpolation, endpoint hold,
        // stricter-of-global/local): both entry points must agree exactly.
        use crate::core::constraint_envelope::{LocalQEnvelope, LocalQKnot};
        let envelope = LocalQEnvelope::new(vec![
            LocalQKnot {
                freq_hz: 100.0,
                max_q: 10.0,
            },
            LocalQKnot {
                freq_hz: 1000.0,
                max_q: 1.0,
            },
        ])
        .expect("valid K3 envelope");
        let knots = vec![(100.0, 10.0), (1000.0, 1.0)];
        let x = vec![60.0_f64.log10(), 8.0, -6.0, 6000.0_f64.log10(), 8.0, -6.0];
        let (via_k3, k3_adjustments) = enforce_local_q_envelope_at_centers(
            &x,
            PeqModel::Pk,
            LossType::SpeakerFlat,
            12.0,
            Some(&envelope),
        )
        .expect("valid K3 envelope");
        let (via_slices, slice_adjustments) =
            enforce_local_q_at_centers(&x, PeqModel::Pk, LossType::SpeakerFlat, 12.0, Some(&knots))
                .expect("valid knots");
        assert_eq!(via_k3, via_slices);
        assert_eq!(k3_adjustments, slice_adjustments);
        assert_eq!(via_k3[1], 8.0, "bass Q preserved through the K3 object");
        assert_eq!(via_k3[4], 1.0, "treble Q capped through the K3 object");
    }

    fn stacked_boosts() -> (Vec<f64>, Vec<(f64, f64)>) {
        let x = vec![1000.0_f64.log10(), 1.0, 5.0, 1000.0_f64.log10(), 1.0, 5.0];
        (x, vec![(20.0, 6.0), (20_000.0, 6.0)])
    }

    #[test]
    fn optim_composite_gain_envelope_catches_stacked_filters() {
        let (x, envelope) = stacked_boosts();
        let mut data = flat_objective(log_grid());
        data.max_boost_envelope = Some(envelope);
        let candidate = constrain_candidate("stacked", &x, &data, &ConstraintSpec::unconstrained())
            .expect("valid candidate");
        // Each filter alone respects the 6 dB per-filter bound, so nothing
        // is projected; the summed +10 dB composite still breaches.
        assert!(candidate.gain_adjustments.is_empty());
        assert!(!candidate.feasible);
        assert!(!candidate.composite_breaches.is_empty());
        assert!(
            candidate
                .composite_breaches
                .iter()
                .all(|breach| breach.boost)
        );
        let peak = candidate
            .composite_breaches
            .iter()
            .map(|breach| breach.observed_db)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(peak > 9.0, "stacked peak must approach +10 dB, got {peak}");
    }

    #[test]
    fn optim_constraint_extremum_between_grid_bins() {
        // One narrow filter centered on the geometric midpoint of a coarse
        // interval: the coarse bins see only skirts.
        let coarse = vec![100.0, 200.0, 400.0];
        let x = vec![141.421_356_237_309_5_f64.log10(), 4.0, 6.0];
        let coarse_response = crate::x2peq::x2spl(
            &Array1::from_vec(coarse.clone()),
            &x,
            48_000.0,
            PeqModel::Pk,
        );
        let coarse_max = coarse_response
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        assert!(
            coarse_max < 3.0,
            "coarse bins must miss the peak, got {coarse_max}"
        );
        let envelope = vec![(20.0, 3.0), (20_000.0, 3.0)];
        let breaches = check_composite_gain_envelope(
            &x,
            &coarse,
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
            20.0,
            20_000.0,
            Some(&envelope),
            None,
            VALIDATED_SUBDIVISIONS_PER_BIN,
        )
        .expect("valid grid");
        assert!(!breaches.is_empty());
        assert!(
            breaches.iter().any(|breach| breach.frequency_hz > 100.0
                && breach.frequency_hz < 200.0
                && breach.observed_db > 5.0),
            "dense grid must catch the inter-bin extremum: {breaches:?}"
        );
    }

    #[test]
    fn optim_refinement_cannot_escape_envelope() {
        let mut data = flat_objective(log_grid());
        data.max_boost_envelope = Some(vec![(20.0, 6.0), (20_000.0, 6.0)]);
        let spec = ConstraintSpec {
            global_max_q: 12.0,
            local_q_knots: Some(&[(20.0, 1.0), (20_000.0, 1.0)]),
            boost_knots: None,
            cut_knots: None,
            subdivisions_per_bin: VALIDATED_SUBDIVISIONS_PER_BIN,
        };
        let escaped = vec![1000.0_f64.log10(), 9.0, 20.0];
        let first = constrain_candidate("refine-0", &escaped, &data, &spec).expect("valid");
        assert_eq!(first.params[2], 6.0, "gain projects onto the envelope");
        assert_eq!(first.params[1], 1.0, "Q projects onto the local cap");
        assert!(first.feasible);

        // Re-running the choke-point (what every refinement pass ends with)
        // is idempotent.
        let second = constrain_candidate("refine-1", &first.params, &data, &spec).expect("valid");
        assert_eq!(second.params, first.params);
        assert!(second.feasible);

        // A local step that tries to escape is pulled back onto the envelope.
        let mut tried_escape = first.params.clone();
        tried_escape[2] = 11.0;
        tried_escape[1] = 5.0;
        let third = constrain_candidate("refine-2", &tried_escape, &data, &spec).expect("valid");
        assert_eq!(third.params, first.params);
    }

    #[test]
    fn optim_absent_envelope_legacy_regression() {
        // Absent envelopes are bit-identical no-ops everywhere.
        let x = vec![60.0_f64.log10(), 8.0, 20.0, 6000.0_f64.log10(), 9.0, -20.0];
        let (projected, gains) =
            project_gains_onto_envelopes(&x, PeqModel::Pk, LossType::SpeakerFlat, None, None);
        assert_eq!(projected, x);
        assert!(gains.is_empty());
        let (projected, adjustments) = enforce_local_q_at_centers(
            &x,
            PeqModel::Pk,
            LossType::SpeakerFlat,
            f64::INFINITY,
            None,
        )
        .expect("absent envelope is valid");
        assert_eq!(projected, x);
        assert!(adjustments.is_empty());
        let breaches = check_composite_gain_envelope(
            &x,
            &log_grid(),
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
            20.0,
            20_000.0,
            None,
            None,
            VALIDATED_SUBDIVISIONS_PER_BIN,
        )
        .expect("absent envelope is valid");
        assert!(breaches.is_empty());
        let data = flat_objective(log_grid());
        let candidate = constrain_candidate("legacy", &x, &data, &ConstraintSpec::unconstrained())
            .expect("valid");
        assert_eq!(candidate.params, x);
        assert!(candidate.feasible);
        assert!(candidate.diagnostics().is_empty());

        // Pinned legacy loss for a fixed tiny fixture guards the evaluation
        // path against silent retuning. The fixture grid matches the probe
        // the pin was recorded from; the evaluation code is untouched by
        // this lane.
        let tiny = flat_objective(vec![100.0, 200.0, 400.0, 800.0, 1600.0]);
        let loss = super::super::super::compute_base_fitness(&[500.0_f64.log10(), 1.0, 3.0], &tiny);
        assert!(
            (loss - 3.931_713_552_896_190_4).abs() < 1e-12,
            "legacy loss moved: {loss}"
        );

        // Pinned seeded guesses guard RNG consumption of the seed path.
        let target = Array1::from_vec(vec![0.0, 3.0, 0.0, -2.0, 0.0]);
        let fgrid = Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0]);
        let log_bounds = (100.0_f64.log10(), 1600.0_f64.log10());
        let bounds = vec![
            log_bounds,
            (0.5, 3.0),
            (-6.0, 6.0),
            log_bounds,
            (0.5, 3.0),
            (-6.0, 6.0),
        ];
        let config = crate::initial_guess::SmartInitConfig {
            num_guesses: 1,
            seed: Some(7),
            ..Default::default()
        };
        let guesses = crate::initial_guess::create_smart_initial_guesses(
            &target,
            &fgrid,
            2,
            &bounds,
            &config,
            PeqModel::Pk,
        );
        let expected = [
            2.258_188_617_898_136_3,
            0.549_909_705_814_324_4,
            2.422_440_597_542_952_4,
            2.906_767_369_759_104_5,
            1.270_678_781_681_284_3,
            -1.590_748_094_006_693_4,
        ];
        assert_eq!(guesses.len(), 1);
        for (actual, wanted) in guesses[0].iter().zip(expected.iter()) {
            assert!(
                (actual - wanted).abs() < 1e-12,
                "seeded guess moved: {actual} versus {wanted}"
            );
        }
    }

    fn feasible_candidate() -> ConstrainedCandidate {
        ConstrainedCandidate {
            candidate_id: String::from("flat"),
            params: vec![500.0_f64.log10(), 1.0, 0.0],
            gain_adjustments: Vec::new(),
            q_adjustments: Vec::new(),
            composite_breaches: Vec::new(),
            feasible: true,
        }
    }

    fn infeasible_candidate() -> ConstrainedCandidate {
        let (x, envelope) = stacked_boosts();
        let mut data = flat_objective(log_grid());
        data.max_boost_envelope = Some(envelope);
        let mut candidate =
            constrain_candidate("stacked", &x, &data, &ConstraintSpec::unconstrained())
                .expect("valid");
        candidate.candidate_id = String::from("stacked");
        assert!(!candidate.feasible);
        candidate
    }

    #[test]
    fn optim_infeasible_and_budget_exhausted_distinct() {
        let flat = feasible_candidate();
        let stacked = infeasible_candidate();
        let mut converged = evidence_for(Ok(("converged".to_string(), 0.5)), &flat.params);
        converged.apply_backend_completion(OptimizerBackendCompletion::Converged);
        let exhausted = evidence_for(
            Ok(("maximum evaluations reached (nfev=50)".to_string(), 1.0)),
            &flat.params,
        );
        let failed = evidence_for(Err(("line search failed".to_string(), 2.0)), &flat.params);

        let success = classify_outcome(&converged, &flat);
        let budget = classify_outcome(&exhausted, &flat);
        let convergence = classify_outcome(&failed, &flat);
        // Converged status cannot bless an envelope breach: infeasible wins.
        let infeasible = classify_outcome(&converged, &stacked);

        assert_eq!(success.kind, OptimizationOutcomeKind::BoundedSuccess);
        assert_eq!(budget.kind, OptimizationOutcomeKind::BudgetExhausted);
        assert_eq!(
            convergence.kind,
            OptimizationOutcomeKind::ConvergenceFailure
        );
        assert_eq!(
            infeasible.kind,
            OptimizationOutcomeKind::NoFeasibleCandidate
        );
        let kinds = [success.kind, budget.kind, convergence.kind, infeasible.kind];
        for (i, left) in kinds.iter().enumerate() {
            for right in &kinds[i + 1..] {
                assert_ne!(left, right);
            }
        }
    }

    #[test]
    fn optim_diagnostic_reports_binding_bound() {
        let stacked = infeasible_candidate();
        let diagnostics = stacked.diagnostics();
        assert!(!diagnostics.is_empty());
        // The binding diagnostic is the composite peak: widest excess over
        // the bound, localized at the stacked center.
        let breach = diagnostics
            .iter()
            .filter(|d| d.kind == ConstraintKind::CompositeBoost)
            .max_by(|left, right| {
                left.excess()
                    .partial_cmp(&right.excess())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("composite boost diagnostic");
        assert_eq!(breach.candidate_id, "stacked");
        assert!(
            (breach.bound - 6.0).abs() < 1e-12,
            "diagnostic must report the binding 6 dB bound, got {}",
            breach.bound
        );
        assert!(
            breach.observed > breach.bound,
            "observed {} must exceed the bound",
            breach.observed
        );
        assert!(
            breach
                .frequency_hz
                .is_some_and(|f| (f - 1000.0).abs() < 200.0),
            "peak breach must localize near the stacked center: {breach:?}"
        );
        assert!(breach.is_binding(1e-9));
        assert!(breach.excess() > 3.0);
    }

    #[test]
    fn optim_no_candidate_is_not_physical_impossibility() {
        let flat = feasible_candidate();
        let stacked = infeasible_candidate();
        let converged = evidence_for(Ok(("converged".to_string(), 0.5)), &flat.params);
        let exhausted = evidence_for(
            Ok(("maximum evaluations reached (nfev=50)".to_string(), 1.0)),
            &flat.params,
        );
        let failed = evidence_for(Err(("line search failed".to_string(), 2.0)), &flat.params);
        for outcome in [
            classify_outcome(&converged, &flat),
            classify_outcome(&exhausted, &flat),
            classify_outcome(&failed, &flat),
            classify_outcome(&converged, &stacked),
        ] {
            assert!(
                !outcome.implies_physical_impossibility(),
                "optimizer failure must never read as physical impossibility: {outcome:?}"
            );
        }
        // The infeasible outcome carries constraint evidence instead of a
        // physics verdict: diagnostics are present and non-empty.
        let infeasible = classify_outcome(&converged, &stacked);
        assert!(!infeasible.diagnostics.is_empty());
        assert!(!infeasible.detail.is_empty());
    }

    fn breaching_objective() -> ObjectiveData {
        // Tight composite boost envelope: a +6 dB peak at 1 kHz breaches.
        ObjectiveDataBuilder::new(
            Array1::from_vec(log_grid()),
            Array1::zeros(200),
            Array1::from_elem(200, 5.0),
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20_000.0)
        .max_boost_envelope(vec![(20.0, 1.0), (20_000.0, 1.0)])
        .build()
        .expect("valid test objective")
    }

    /// A3 regression: a candidate breaching its composite envelope must be
    /// refused at finalization, never emitted with the stale winner loss.
    #[test]
    fn roadmap_correction_finalize_refuses_composite_breach() {
        let data = breaching_objective();
        // Two stacked +6 dB peaks at 1 kHz: per-filter repair clamps each to
        // +1 dB, but the summed composite still breaches the +1 dB envelope.
        let x = vec![1000.0_f64.log10(), 2.0, 6.0, 1000.0_f64.log10(), 2.0, 6.0];
        let spec = ConstraintSpec::unconstrained();
        let error = finalize_candidate("breach", &x, &data, &spec).expect_err("breach refused");
        assert!(error.contains("composite"), "{error}");
    }

    /// Repair projects gains onto envelopes and re-verifies the loss at the
    /// repaired parameters; compliant candidates pass through untouched.
    #[test]
    fn roadmap_correction_finalize_repairs_and_reverifies() {
        let data = breaching_objective();
        // Small boost inside the envelope: no repair, loss re-verified.
        let x = vec![1000.0_f64.log10(), 2.0, 0.5];
        let finalized =
            finalize_candidate("compliant", &x, &data, &ConstraintSpec::unconstrained())
                .expect("compliant candidate finalizes");
        assert_eq!(finalized.params, x);
        let expected = super::super::super::compute::compute_fitness_penalties_ref(&x, &data);
        assert!(
            (finalized.loss - expected).abs() < 1e-12,
            "loss re-verified"
        );
        // Over-boost repaired onto the envelope with a fresh loss.
        let tight = ObjectiveDataBuilder::new(
            Array1::from_vec(log_grid()),
            Array1::zeros(200),
            Array1::from_elem(200, 5.0),
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20_000.0)
        .max_boost_envelope(vec![(20.0, 1.0), (20_000.0, 1.0)])
        .min_cut_envelope(vec![(20.0, -12.0), (20_000.0, -12.0)])
        .build()
        .expect("valid test objective");
        // Per-filter repair clamps the peak to the envelope; the composite
        // of one clamped +6 dB peak still breaches +1 dB, so this refuses.
        // Use a barely-over peak instead: +1.5 dB clamps to +1 dB and the
        // composite passes, proving repair-then-accept.
        let barely = vec![1000.0_f64.log10(), 2.0, 1.5];
        let finalized = finalize_candidate(
            "repaired",
            &barely,
            &tight,
            &ConstraintSpec::unconstrained(),
        )
        .expect("repaired candidate finalizes");
        assert!(
            finalized.constrained.gain_adjustments.len() == 1,
            "one gain repair recorded"
        );
        let expected =
            super::super::super::compute::compute_fitness_penalties_ref(&finalized.params, &tight);
        assert!(
            (finalized.loss - expected).abs() < 1e-12,
            "loss matches repaired params"
        );
    }

    /// Local-Q policy knots mirror bound-time conservatism at centers.
    #[test]
    fn roadmap_correction_policy_knots_mirror_bounds() {
        use super::super::super::params::FrequencyQPolicy;
        // Both sides declared: below-Schroeder caps low, guard band caps high.
        let policy = FrequencyQPolicy {
            schroeder_hz: Some(200.0),
            low_max_q: Some(8.0),
            high_start_hz: Some(1000.0),
            high_max_q: Some(2.0),
        };
        let knots = policy_local_q_knots(&policy, 12.0)
            .expect("valid policy knots")
            .expect("policy declares knots");
        assert!((envelope_bound_at(&knots, 100.0) - 8.0).abs() < 1e-9);
        assert!((envelope_bound_at(&knots, 500.0) - 2.0).abs() < 1e-9);
        assert!((envelope_bound_at(&knots, 5000.0) - 2.0).abs() < 1e-9);
        // Overlapping declarations step at the lower hinge: centers that can
        // reach the guard still cap high.
        let overlap = policy_local_q_knots(
            &FrequencyQPolicy {
                schroeder_hz: Some(1000.0),
                low_max_q: Some(8.0),
                high_start_hz: Some(200.0),
                high_max_q: Some(2.0),
            },
            12.0,
        )
        .expect("overlapping policy still encodes")
        .expect("overlap declares knots");
        assert!((envelope_bound_at(&overlap, 100.0) - 8.0).abs() < 1e-9);
        assert!((envelope_bound_at(&overlap, 500.0) - 2.0).abs() < 1e-9);
        // Single-sided policies step against the finite global cap.
        let low_only = policy_local_q_knots(
            &FrequencyQPolicy {
                schroeder_hz: Some(200.0),
                low_max_q: Some(8.0),
                high_start_hz: None,
                high_max_q: None,
            },
            12.0,
        )
        .expect("low-only policy encodes")
        .expect("low-only declares knots");
        assert!((envelope_bound_at(&low_only, 100.0) - 8.0).abs() < 1e-9);
        assert!((envelope_bound_at(&low_only, 5000.0) - 12.0).abs() < 1e-9);
        // No policy: no local knots, global cap only.
        assert!(
            policy_local_q_knots(
                &FrequencyQPolicy {
                    schroeder_hz: None,
                    low_max_q: None,
                    high_start_hz: None,
                    high_max_q: None,
                },
                12.0
            )
            .expect("empty policy is valid")
            .is_none()
        );
        // A single-sided policy under an infinite global cap cannot encode:
        // refuse instead of silently dropping the declared cap.
        assert!(
            policy_local_q_knots(
                &FrequencyQPolicy {
                    schroeder_hz: Some(200.0),
                    low_max_q: Some(8.0),
                    high_start_hz: None,
                    high_max_q: None,
                },
                f64::INFINITY
            )
            .is_err()
        );
    }

    // Resolution-guard x envelope integration tests (moved with the
    // guard to autoeq-objective in Phase 3c; they exercise
    // constrain_candidate, which stays in this crate).

    use super::super::super::resolution_guard::guarded_parameters;
    use super::super::super::{PeakResolutionGuard, compute_fitness_penalties_ref};
    use autoeq_core::resolution::MeasurementResolution;
    use std::borrow::Cow;
    use std::sync::Arc;

    fn resolution_guard_objective() -> ObjectiveData {
        let grid = Array1::linspace(20.0, 160.0, 512);
        let mut data = ObjectiveDataBuilder::speaker_flat(
            grid.clone(),
            Array1::zeros(512),
            Array1::from_elem(512, -3.0),
            48000.0,
            PeqModel::Pk,
        )
        .freq_range(20.0, 160.0)
        .smoothing(false, 0)
        .build()
        .unwrap();
        data.peak_resolution_guard = Some(PeakResolutionGuard {
            support: Arc::new(
                MeasurementResolution::from_grid(&[20.0, 40.0, 80.0, 160.0]).unwrap(),
            ),
            minimum_q: 0.1,
            maximum_q: 6.0,
            boost_max_q: None,
            smoothing_octaves: 0.0,
        });
        data
    }

    #[test]
    fn every_seat_scores_one_common_bandwidth_in_scalar_and_pareto_paths() {
        let coarse = resolution_guard_objective();
        let mut fine = coarse.clone();
        fine.peak_resolution_guard.as_mut().unwrap().support =
            Arc::new(MeasurementResolution::from_grid(fine.freqs.as_slice().unwrap()).unwrap());
        fine.deviation = Arc::new(Array1::from_elem(fine.freqs.len(), -1.0));
        let mut multi = coarse.clone();
        multi.peak_resolution_guard = None;
        multi.multi_objective = Some(crate::optim::MultiObjectiveData {
            objectives: vec![fine.clone(), coarse.clone()],
            strategy: crate::roomeq::MultiMeasurementStrategy::WeightedSum,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        let x = [60.0_f64.log10(), 6.0, -3.0];
        let emitted = constrain_candidate(
            "all-seats",
            &x,
            &multi,
            &ConstraintSpec {
                global_max_q: 6.0,
                subdivisions_per_bin: 1,
                ..Default::default()
            },
        )
        .unwrap();
        fine.peak_resolution_guard = None;
        let mut plain_coarse = coarse;
        plain_coarse.peak_resolution_guard = None;
        let losses = [
            compute_fitness_penalties_ref(&emitted.params, &fine),
            compute_fitness_penalties_ref(&emitted.params, &plain_coarse),
        ];
        assert_eq!(
            crate::optim::compute_pareto_objectives(&x, &multi),
            losses.to_vec()
        );
        assert_eq!(
            compute_fitness_penalties_ref(&x, &multi),
            (losses[0] + losses[1]) / 2.0
        );
        assert!(emitted.params[1] < 0.7);
    }

    #[test]
    fn incompatible_minimum_q_and_extrapolated_centers_are_refused() {
        let mut data = resolution_guard_objective();
        data.peak_resolution_guard.as_mut().unwrap().minimum_q = 1.0;
        let x = [60.0_f64.log10(), 6.0, -3.0];
        assert!(compute_fitness_penalties_ref(&x, &data).is_infinite());
        let refusal = constrain_candidate(
            "incompatible",
            &x,
            &data,
            &ConstraintSpec {
                global_max_q: 6.0,
                subdivisions_per_bin: 1,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(refusal.contains("incompatible with minimum Q"), "{refusal}");
        data.peak_resolution_guard.as_mut().unwrap().minimum_q = 0.1;
        assert!(
            compute_fitness_penalties_ref(&[200.0_f64.log10(), 1.0, -3.0], &data).is_infinite()
        );
        assert!(compute_fitness_penalties_ref(&[60.0_f64.log10(), 6.0, 0.0], &data).is_finite());
    }

    #[test]
    fn matched_peaks_use_actual_extremum_width_in_scoring_and_emission() {
        let mut data = resolution_guard_objective();
        data.peq_model = PeqModel::Free;
        // This is dense ORIGINAL support with an explicit half-octave smoother.
        // Both signs must widen to at least the smoothed half-octave width.
        data.peak_resolution_guard.as_mut().unwrap().support =
            Arc::new(MeasurementResolution::from_grid(data.freqs.as_slice().unwrap()).unwrap());
        data.peak_resolution_guard
            .as_mut()
            .unwrap()
            .smoothing_octaves = 0.5;
        for gain in [-3.0, 3.0] {
            let x = [11.0, 60.0_f64.log10(), 6.0, gain];
            let emitted = constrain_candidate(
                "matched-width",
                &x,
                &data,
                &ConstraintSpec {
                    global_max_q: 6.0,
                    subdivisions_per_bin: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(emitted.feasible);
            assert!(emitted.params[2] < 6.0 && emitted.params[2] >= 0.1);
            let feature = crate::optim::matched_resolution::feature(
                60.0,
                48_000.0,
                emitted.params[2],
                gain,
            )
            .unwrap();
            assert!(feature.width_octaves >= 0.5);
            let mut plain = data.clone();
            plain.peak_resolution_guard = None;
            assert_eq!(
                compute_fitness_penalties_ref(&x, &data),
                compute_fitness_penalties_ref(&emitted.params, &plain)
            );
            assert!(matches!(
                guarded_parameters(&emitted.params, &data, |_| {}).unwrap(),
                Cow::Borrowed(_)
            ));
            // Independently measure half-gain crossings from direct complex
            // transfer samples, bypassing the analytic polynomial assessor.
            let filter = crate::iir::Biquad::new(
                crate::iir::BiquadFilterType::PeakMatched,
                60.0,
                48_000.0,
                emitted.params[2],
                gain,
            );
            let frequencies = Array1::logspace(10.0, 1.0_f64.log10(), 23_999.0_f64.log10(), 32_768);
            let levels: Vec<_> = frequencies
                .iter()
                .map(|frequency| 20.0 * filter.complex_response(*frequency).norm().log10())
                .collect();
            let peak = levels
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap()
                .0;
            assert!((frequencies[peak] / feature.center_hz).log2().abs() < 0.001);
            let half = levels[peak].abs() * 0.5;
            let left = (0..peak)
                .rev()
                .find(|index| levels[*index].abs() < half)
                .unwrap();
            let right = (peak + 1..levels.len())
                .find(|index| levels[*index].abs() < half)
                .unwrap();
            let sampled_width = (frequencies[right] / frequencies[left]).log2();
            assert!(
                (sampled_width - feature.width_octaves).abs() < 0.002,
                "analytic half-gain width must match independent dense transfer: {sampled_width} vs {}",
                feature.width_octaves
            );
        }
    }

    #[test]
    fn search_and_emission_use_the_same_resolution_broadened_response() {
        let data = resolution_guard_objective();
        let x = [60.0_f64.log10(), 6.0, -3.0];
        let candidate = constrain_candidate(
            "resolution",
            &x,
            &data,
            &ConstraintSpec {
                global_max_q: 6.0,
                subdivisions_per_bin: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(candidate.feasible);
        assert_eq!(candidate.q_adjustments.len(), 1);
        assert!(candidate.params[1] < 0.7);
        let mut ordinary = data.clone();
        ordinary.peak_resolution_guard = None;
        assert_eq!(
            compute_fitness_penalties_ref(&x, &data),
            compute_fitness_penalties_ref(&candidate.params, &ordinary)
        );
        assert_ne!(
            compute_fitness_penalties_ref(&x, &ordinary),
            compute_fitness_penalties_ref(&candidate.params, &ordinary)
        );
        assert!(matches!(
            guarded_parameters(&candidate.params, &data, |_| {}).unwrap(),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn zero_gain_pass_notch_and_allpass_topologies_obey_the_same_bandwidth_floor() {
        use crate::iir::BiquadFilterType;
        let mut data = resolution_guard_objective();
        data.peq_model = PeqModel::Free;
        for kind in [
            BiquadFilterType::Lowpass,
            BiquadFilterType::Highpass,
            BiquadFilterType::HighpassVariableQ,
            BiquadFilterType::Bandpass,
            BiquadFilterType::Notch,
            BiquadFilterType::AllPass,
        ] {
            let x = [
                crate::param_utils::encode_filter_type(kind),
                60.0_f64.log10(),
                6.0,
                0.0,
            ];
            let candidate = constrain_candidate(
                "zero-gain-q-controlled",
                &x,
                &data,
                &ConstraintSpec {
                    global_max_q: 6.0,
                    subdivisions_per_bin: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(candidate.feasible);
            assert_eq!(
                candidate.q_adjustments.len(),
                1,
                "{kind:?} must not bypass projection through an unused gain field"
            );
            assert!(candidate.params[2] < 0.7);
            let mut plain = data.clone();
            plain.peak_resolution_guard = None;
            assert_eq!(
                compute_fitness_penalties_ref(&x, &data),
                compute_fitness_penalties_ref(&candidate.params, &plain)
            );
            // Verify the actual complex transfer uses the projected Q, including
            // phase-only all-pass changes invisible to a magnitude objective.
            let guarded = crate::x2peq::x2peq(&candidate.params, data.srate, data.peq_model);
            let raw = crate::x2peq::x2peq(&x, data.srate, data.peq_model);
            assert!(guarded[0].1.q < raw[0].1.q);
            assert!(
                (guarded[0].1.complex_response(40.0) - raw[0].1.complex_response(40.0)).norm()
                    > 0.01
            );
            let mut invalid = x;
            invalid[2] = 0.0;
            assert!(
                guarded_parameters(&invalid, &data, |_| {}).is_err(),
                "do not activate implicit native-Q defaults"
            );
            let mut unsupported = x;
            unsupported[1] = 200.0_f64.log10();
            assert!(guarded_parameters(&unsupported, &data, |_| {}).is_err());
        }
    }
}
