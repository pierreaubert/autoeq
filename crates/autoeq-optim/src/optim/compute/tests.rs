#[cfg(test)]
thread_local! {
    pub(super) static RESPONSE_COMPUTATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) mod smoothness_penalty_edge_tests {
    use super::super::compute_smoothness_penalty;
    use crate::SmoothnessPenaltyConfig;
    use ndarray::Array1;

    #[test]
    fn smoothness_penalty_short_array_returns_zero() {
        let y = Array1::from_vec(vec![1.0, 2.0]);
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        assert_eq!(
            compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg),
            0.0
        );
    }

    #[test]
    fn smoothness_penalty_mismatched_lengths_returns_zero() {
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        assert_eq!(
            compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg),
            0.0
        );
    }

    #[test]
    fn smoothness_penalty_negative_or_zero_freqs_skipped() {
        let freqs = Array1::from_vec(vec![0.0, 100.0, 200.0, 300.0]);
        let y = Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        let p = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg);
        assert!(p.is_finite() && p >= 0.0);
    }

    #[test]
    fn smoothness_penalty_is_invariant_to_log_grid_density() {
        let evaluate = |count| {
            let frequencies = Array1::<f64>::logspace(10.0, 1.0, 4.0, count);
            let response = frequencies.mapv(|frequency| frequency.ln().powi(2));
            compute_smoothness_penalty(
                &response,
                &frequencies,
                10.0,
                10_000.0,
                &SmoothnessPenaltyConfig {
                    tv2_weight: 1.0,
                    exponent: 2.0,
                    ..Default::default()
                },
            )
        };

        let coarse = evaluate(17);
        let dense = evaluate(257);
        assert!(coarse > 0.0 && dense > 0.0);
        assert!(
            (coarse - dense).abs() <= 1e-10 * coarse.max(dense),
            "coarse={coarse}, dense={dense}"
        );
    }

    #[test]
    fn smoothness_penalty_custom_exponent() {
        let n = 50;
        let freqs = Array1::<f64>::logspace(10.0, 1.0, 4.0, n);
        let y = freqs.mapv(|f| 2.0 * (f.log10() * 10.0).sin());
        let cfg1 = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            exponent: 1.5,
            ..Default::default()
        };
        let cfg2 = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            exponent: 2.0,
            ..Default::default()
        };
        let p1 = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg1);
        let p2 = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg2);
        assert!(p1 > 0.0 && p2 > 0.0);
        assert!(
            p2 > p1 * 0.5,
            "exponent=2.0 should produce comparable or larger penalty than 1.5"
        );
    }

    #[test]
    fn smoothness_penalty_nonuniform_dx_skipped() {
        // Non-monotonic log-freq grid (dx_fwd <= 0 or dx_bwd <= 0)
        let freqs = Array1::from_vec(vec![100.0, 200.0, 150.0, 400.0]);
        let y = Array1::from_vec(vec![0.0, 1.0, 0.5, 0.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        let p = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg);
        assert!(p.is_finite() && p >= 0.0);
    }

    #[test]
    fn smoothness_penalty_schroeder_boundary() {
        // Create a curve with a sharp bend at exactly 200 Hz (the Schroeder boundary)
        let n = 100;
        let freqs = Array1::logspace(10.0, 1.0, 4.0, n);
        let y = freqs.mapv(|f: f64| {
            let ratio = f / 200.0_f64;
            if f < 200.0_f64 {
                5.0_f64 * ratio.log10()
            } else {
                -5.0_f64 * ratio.log10()
            }
        });
        let cfg_modal = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            schroeder_hz: Some(200.0),
            modal_weight_scale: 0.0,
            exponent: 1.0,
        };
        let cfg_strict = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            schroeder_hz: None,
            modal_weight_scale: 1.0,
            exponent: 1.0,
        };
        let p_modal = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg_modal);
        let p_strict = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg_strict);
        assert!(
            p_modal <= p_strict,
            "modal exemption at schroeder boundary should reduce or equal penalty: modal={p_modal}, strict={p_strict}"
        );
    }

    #[test]
    fn smoothness_penalty_outside_range_returns_zero() {
        let freqs = Array1::from_vec(vec![100.0, 200.0, 300.0, 400.0]);
        let y = Array1::from_vec(vec![0.0, 1.0, 0.0, 1.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        // min_freq > max_freq in data range → no points evaluated
        let p = compute_smoothness_penalty(&y, &freqs, 500.0, 600.0, &cfg);
        assert_eq!(p, 0.0, "outside range should produce zero penalty");
    }
}

#[cfg(test)]
pub(super) mod multi_objective_and_base_fitness_tests {
    use super::super::{
        EVALUATION_SCRATCH, ObjectiveData, compute_base_fitness, compute_base_fitness_single,
        compute_fitness_penalties, compute_fitness_penalties_ref, compute_multi_objective_fitness,
        compute_pareto_objectives, compute_sorted_freqs_and_adjacent_octave_spacings,
        helpers::variance_penalized_loss, penalty::penalty_terms, tests::RESPONSE_COMPUTATIONS,
    };
    use crate::MultiObjectiveData;
    use crate::ObjectiveDataBuilder;
    use crate::PeqModel;
    use crate::loss::epa::score::EpaConfig;
    use crate::loss::{HeadphoneLossData, LossType, SpeakerLossData};
    use crate::roomeq::MultiMeasurementStrategy;
    use ndarray::Array1;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    fn freqs() -> Array1<f64> {
        Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0])
    }

    #[test]
    fn realized_response_matches_existing_peq_objectives() {
        let parameters = vec![500.0_f64.log10(), 1.0, 3.0];
        for loss in [
            LossType::SpeakerFlat,
            LossType::HeadphoneFlat,
            LossType::SpeakerFlatAsymmetric,
            LossType::Epa,
        ] {
            let data = base_objective(loss);
            let response =
                crate::x2peq::x2spl(&data.freqs, &parameters, data.srate, data.peq_model);
            let actual = super::super::compute_response_fitness(&[response], &data)
                .expect("single-curve objective supports realized magnitude");
            let existing = compute_base_fitness(&parameters, &data);
            assert!(actual.is_finite() && existing.is_finite());
            assert!(
                (actual - existing).abs() < 1e-10,
                "{loss:?}: {actual} versus {existing}"
            );
        }
    }

    #[test]
    fn realized_response_scalarises_actual_seat_losses() {
        let mut first = base_objective(LossType::SpeakerFlat);
        first.deviation = Arc::new(Array1::zeros(5));
        let mut second = base_objective(LossType::SpeakerFlat);
        second.deviation = Arc::new(Array1::from_elem(5, 10.0));
        let responses = [Array1::zeros(5), Array1::zeros(5)];
        for (strategy, expected) in [
            (MultiMeasurementStrategy::Average, 5.0),
            (MultiMeasurementStrategy::WeightedSum, 1.0),
            (MultiMeasurementStrategy::Minimax, 10.0),
            (MultiMeasurementStrategy::VariancePenalized, 10.0),
            (MultiMeasurementStrategy::MinimaxUncertainty, 10.0),
        ] {
            let mut data = first.clone();
            data.multi_objective = Some(MultiObjectiveData {
                objectives: vec![first.clone(), second.clone()],
                strategy,
                weights: vec![0.9, 0.1],
                variance_lambda: 1.0,
                uncertainty_cvar_alpha: None,
            });
            let actual = super::super::compute_response_fitness(&responses, &data).unwrap();
            assert!(
                (actual - expected).abs() < 1e-10,
                "{strategy:?}: {actual} versus {expected}"
            );
            assert_eq!(
                super::super::compute_response_fitness(&responses[..1], &data),
                Some(f64::INFINITY)
            );
            let invalid = [Array1::zeros(5), Array1::from_elem(5, f64::NAN)];
            assert_eq!(
                super::super::compute_response_fitness(&invalid, &data),
                Some(f64::INFINITY)
            );
        }
    }

    #[test]
    fn seat_regression_hinge_penalizes_only_excess_above_baseline_plus_tolerance() {
        let first = base_objective(LossType::SpeakerFlat);
        let mut second = base_objective(LossType::SpeakerFlat);
        second.deviation = Arc::new(Array1::from_elem(second.freqs.len(), 2.0));
        let mut data = first.clone();
        data.multi_objective = Some(MultiObjectiveData {
            objectives: vec![first.clone(), second.clone()],
            strategy: MultiMeasurementStrategy::Average,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        data.seat_regression_hinge = Some(crate::SeatRegressionHinge {
            baselines: vec![5.0, 2.0],
            tolerance: 0.15,
            weight: 25.0,
        });

        // Within tolerance: first=5.0 (<= 5.15), second=2.1 (<= 2.15) -> zero hinge penalty.
        let responses_ok = [
            Array1::zeros(first.freqs.len()),
            Array1::from_elem(second.freqs.len(), -0.1),
        ];
        let loss_ok = super::super::compute_response_fitness(&responses_ok, &data).unwrap();
        assert!(
            (loss_ok - 3.55).abs() < 1e-10,
            "expected 3.55, got {loss_ok}"
        );

        // Seat 1 regresses by 0.65 dB (excess 0.50 above 0.15 tolerance) -> +25 * 0.25 = +6.25.
        let responses_regressed = [
            Array1::zeros(first.freqs.len()),
            Array1::from_elem(second.freqs.len(), -0.65),
        ];
        let loss_regressed =
            super::super::compute_response_fitness(&responses_regressed, &data).unwrap();
        let expected = (5.0 + 2.65) * 0.5 + 25.0 * 0.5 * 0.5;
        assert!(
            (loss_regressed - expected).abs() < 1e-10,
            "expected {expected}, got {loss_regressed}"
        );
    }

    #[test]
    fn detailed_scalar_matches_scalar_entry_points() {
        for loss in [
            LossType::SpeakerFlat,
            LossType::HeadphoneFlat,
            LossType::SpeakerFlatAsymmetric,
            LossType::Epa,
        ] {
            let data = base_objective(loss);
            let detailed = super::super::compute_detailed_fitness(&x(), &data);
            let scalar = super::super::compute_fitness_penalties_ref(&x(), &data);
            assert!(
                (detailed.scalar_fitness - scalar).abs() < 1e-12,
                "{loss:?}: detailed {} vs scalar {scalar}",
                detailed.scalar_fitness
            );
            // Neutral filter: error is the constant -5 dB deviation.
            let physical = detailed.physical.expect("physical residual");
            assert!(
                (physical.target_weighted_rms_db - 5.0).abs() < 1e-9,
                "{loss:?}: rms {}",
                physical.target_weighted_rms_db
            );
            assert!((physical.p95_abs_residual_db - 5.0).abs() < 1e-9);
            assert!((physical.worst_abs_residual_db - 5.0).abs() < 1e-9);
        }
    }

    #[test]
    fn detailed_physical_ignores_deadband() {
        let f = freqs();
        let n = f.len();
        let data = ObjectiveDataBuilder::new(
            f,
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .min_spacing_oct(0.5)
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .audibility_deadband(crate::roomeq::AudibilityDeadbandConfig {
            bass_db: 10.0,
            mid_db: 10.0,
            treble_db: 10.0,
            disable_below_schroeder: false,
            ..Default::default()
        })
        .build()
        .expect("valid deadband objective");
        let detailed = super::super::compute_detailed_fitness(&x(), &data);
        assert!(
            detailed.scalar_fitness < 1e-9,
            "deadbanded scalar should collapse, got {}",
            detailed.scalar_fitness
        );
        let physical = detailed.physical.expect("physical residual");
        assert!(
            (physical.target_weighted_rms_db - 5.0).abs() < 1e-9,
            "physical stays pre-deadband, got {}",
            physical.target_weighted_rms_db
        );
    }

    #[test]
    fn detailed_equal_scalar_seats_report_worst_seat() {
        let seat = |deviation: f64| {
            let mut objective = base_objective(LossType::SpeakerFlat);
            objective.deviation = Arc::new(Array1::from_elem(5, deviation));
            objective
        };
        let mut data = seat(1.0);
        data.multi_objective = Some(MultiObjectiveData {
            objectives: vec![seat(1.0), seat(3.0)],
            strategy: MultiMeasurementStrategy::Average,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.5,
            uncertainty_cvar_alpha: None,
        });
        let unbalanced = super::super::compute_detailed_fitness(&x(), &data);
        data.multi_objective = Some(MultiObjectiveData {
            objectives: vec![seat(2.0), seat(2.0)],
            strategy: MultiMeasurementStrategy::Average,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.5,
            uncertainty_cvar_alpha: None,
        });
        let balanced = super::super::compute_detailed_fitness(&x(), &data);
        assert!(
            (unbalanced.scalar_fitness - balanced.scalar_fitness).abs() < 1e-9,
            "equal averages: {} vs {}",
            unbalanced.scalar_fitness,
            balanced.scalar_fitness
        );
        assert_eq!(unbalanced.seats.len(), 2);
        assert_eq!(unbalanced.worst_seat_index, Some(1));
        assert!(
            (unbalanced
                .physical
                .expect("worst seat")
                .target_weighted_rms_db
                - 3.0)
                .abs()
                < 1e-9
        );
        assert!(
            (balanced
                .physical
                .expect("worst seat")
                .target_weighted_rms_db
                - 2.0)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn detailed_response_matches_scalar_and_reports_physical() {
        let data = base_objective(LossType::SpeakerFlat);
        let response = Array1::zeros(5);
        let responses = [response];
        let detailed =
            super::super::compute_detailed_response_fitness(&responses, &data).expect("supported");
        let scalar = super::super::compute_response_fitness(&responses, &data).expect("supported");
        assert!((detailed.scalar_fitness - scalar).abs() < 1e-12);
        assert!((detailed.physical.expect("physical").target_weighted_rms_db - 5.0).abs() < 1e-9);
        assert_eq!(
            detailed.feasibility,
            super::super::super::evaluation::FeasibilityAssessment::NotAssessed
        );
    }

    #[test]
    fn two_seat_zero_ten_db_risk_prefers_documented_midpoint() {
        let unbalanced = variance_penalized_loss([(0.0, 0.5), (10.0, 0.5)], 1.0);
        let balanced = variance_penalized_loss([(5.0, 0.5), (5.0, 0.5)], 1.0);
        assert!((unbalanced - 30.0).abs() < 1e-12);
        assert!((balanced - 5.0).abs() < 1e-12);
        assert!(balanced < unbalanced);
    }

    #[test]
    fn variance_penalized_risk_honors_seat_weights() {
        let equal = variance_penalized_loss([(0.0, 0.5), (10.0, 0.5)], 0.0);
        let primary_weighted = variance_penalized_loss([(0.0, 0.9), (10.0, 0.1)], 0.0);
        assert!((equal - 5.0).abs() < 1e-12);
        assert!((primary_weighted - 1.0).abs() < 1e-12);
    }

    #[test]
    fn prepared_flat_hot_path_does_not_smooth_signed_error_before_loss() {
        let mut alternating = base_objective(LossType::SpeakerFlat);
        alternating.smooth = true;
        alternating.smooth_n = 2;
        alternating.deviation = Arc::new(Array1::from_vec(vec![6.0, -6.0, 6.0, -6.0, 6.0]));

        let mut constant = base_objective(LossType::SpeakerFlat);
        constant.smooth = true;
        constant.smooth_n = 2;
        constant.deviation = Arc::new(Array1::from_elem(5, 6.0));

        let alternating_loss = compute_base_fitness_single(&x(), &alternating);
        let constant_loss = compute_base_fitness_single(&x(), &constant);
        assert!((alternating_loss - constant_loss).abs() < 1e-12);
    }

    fn x() -> Vec<f64> {
        // one peak filter at 500 Hz, Q=1, gain=0 (neutral)
        vec![500f64.log10(), 1.0, 0.0]
    }

    fn base_objective(loss_type: LossType) -> ObjectiveData {
        let f = freqs();
        let n = f.len();
        ObjectiveDataBuilder::new(
            f,
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            loss_type,
        )
        .min_spacing_oct(0.5)
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .build()
        .expect("valid base objective")
    }

    fn multi_objective(strategy: MultiMeasurementStrategy) -> MultiObjectiveData {
        let obj = base_objective(LossType::SpeakerFlat);
        MultiObjectiveData {
            objectives: vec![obj.clone(), obj.clone()],
            strategy,
            weights: vec![0.4, 0.6],
            variance_lambda: 0.5,
            uncertainty_cvar_alpha: Some(0.5),
        }
    }

    #[test]
    fn multi_objective_strategies() {
        let mo = multi_objective(MultiMeasurementStrategy::Average);
        let avg = compute_multi_objective_fitness(&x(), &mo, None);
        assert!(avg.is_finite());

        let mo = multi_objective(MultiMeasurementStrategy::WeightedSum);
        let ws = compute_multi_objective_fitness(&x(), &mo, None);
        assert!(ws.is_finite());

        let mo = multi_objective(MultiMeasurementStrategy::Minimax);
        let mm = compute_multi_objective_fitness(&x(), &mo, None);
        assert!(mm.is_finite());

        let mo = multi_objective(MultiMeasurementStrategy::VariancePenalized);
        let vp = compute_multi_objective_fitness(&x(), &mo, None);
        assert!(vp.is_finite());

        let mo = multi_objective(MultiMeasurementStrategy::MinimaxUncertainty);
        let mmu = compute_multi_objective_fitness(&x(), &mo, None);
        assert!(mmu.is_finite());
    }

    #[test]
    fn multi_objective_reuses_response_for_shared_frequency_grid() {
        let objective = base_objective(LossType::SpeakerFlat);
        let mo = MultiObjectiveData {
            objectives: vec![objective.clone(), objective.clone(), objective],
            weights: vec![1.0 / 3.0; 3],
            strategy: MultiMeasurementStrategy::WeightedSum,
            variance_lambda: 0.5,
            uncertainty_cvar_alpha: Some(0.5),
        };

        EVALUATION_SCRATCH.with(|slot| {
            let mut scratch = slot.borrow_mut();
            scratch.response_parameters.clear();
            scratch.response_freqs = None;
        });
        RESPONSE_COMPUTATIONS.with(|count| count.set(0));

        let loss = compute_multi_objective_fitness(&x(), &mo, None);

        assert!(loss.is_finite());
        RESPONSE_COMPUTATIONS.with(|count| {
            assert_eq!(
                count.get(),
                1,
                "one candidate response should serve every aligned measurement"
            );
        });
    }

    #[test]
    fn compute_pareto_objectives_scalar_and_multi() {
        let obj = base_objective(LossType::SpeakerFlat);
        let scalar = compute_pareto_objectives(&x(), &obj);
        assert_eq!(scalar.len(), 1);

        let mut multi = obj.clone();
        multi.multi_objective = Some(multi_objective(MultiMeasurementStrategy::WeightedSum));
        let vec = compute_pareto_objectives(&x(), &multi);
        assert_eq!(vec.len(), 2);
    }

    #[test]
    fn base_fitness_speaker_flat_and_asymmetric() {
        let obj = base_objective(LossType::SpeakerFlat);
        assert!(compute_base_fitness_single(&x(), &obj).is_finite());

        let asym = ObjectiveDataBuilder::speaker_flat_asymmetric(
            freqs(),
            Array1::from_elem(freqs().len(), 80.0),
            Array1::from_elem(freqs().len(), 5.0),
            48000.0,
            PeqModel::Pk,
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .null_suppression(Array1::from_elem(freqs().len(), 1.0))
        .build()
        .expect("valid asymmetric objective");
        assert!(compute_base_fitness_single(&x(), &asym).is_finite());
    }

    #[test]
    fn null_boost_cost_preserves_peq_fir_parity_and_cut_preference() {
        for loss_type in [LossType::SpeakerFlat, LossType::SpeakerFlatAsymmetric] {
            let frequencies = freqs();
            let make = |mask| {
                ObjectiveDataBuilder::new(
                    frequencies.clone(),
                    Array1::zeros(frequencies.len()),
                    Array1::from_elem(frequencies.len(), 5.0),
                    48_000.0,
                    PeqModel::Pk,
                    loss_type,
                )
                .freq_range(20.0, 20_000.0)
                .null_suppression(Array1::from_elem(frequencies.len(), mask))
                .build()
                .unwrap()
            };
            let null = make(0.0);
            let broad = make(1.0);
            let identity = x();
            let boost = vec![500_f64.log10(), 1.0, 3.0];
            let cut = vec![500_f64.log10(), 1.0, -3.0];
            assert_eq!(compute_base_fitness_single(&identity, &null), 0.0);
            assert!(compute_base_fitness_single(&boost, &null) > 0.0);
            for candidate in [&identity, &boost, &cut] {
                let response = crate::x2peq::x2spl(&frequencies, candidate, 48_000.0, PeqModel::Pk);
                let peq = compute_base_fitness_single(candidate, &null);
                let fir = super::super::compute_response_fitness(&[response], &null).unwrap();
                assert!((peq - fir).abs() < 1e-12, "{loss_type:?}: {peq} != {fir}");
            }
            let correction = Array1::from_elem(frequencies.len(), -3.0);
            assert_eq!(null.prepared().evaluate_null_boost(&correction), Some(0.0));
            assert_eq!(
                broad
                    .prepared()
                    .evaluate_null_boost(&Array1::from_elem(frequencies.len(), 3.0)),
                Some(0.0)
            );
            assert!(
                compute_base_fitness_single(&boost, &broad)
                    < compute_base_fitness_single(&identity, &broad),
                "broad correctable dips should still reward useful boost"
            );
        }
    }

    #[test]
    fn base_fitness_missing_data_rejected_by_builder() {
        let f = freqs();
        let n = f.len();
        let core = |loss_type| {
            ObjectiveDataBuilder::new(
                f.clone(),
                Array1::from_elem(n, 80.0),
                Array1::from_elem(n, 5.0),
                48000.0,
                PeqModel::Pk,
                loss_type,
            )
            .max_db(12.0)
            .min_db(0.0)
            .freq_range(20.0, 20000.0)
        };

        assert!(core(LossType::DriversFlat).build().is_err());
        assert!(core(LossType::MultiSubFlat).build().is_err());
        assert!(core(LossType::SpeakerScore).build().is_err());
        assert!(core(LossType::HeadphoneScore).build().is_err());
    }

    #[test]
    fn base_fitness_speaker_score_and_headphone_score() {
        let f = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
        let n = f.len();
        let x = vec![2.0, 1.0, 0.0];

        let speaker = ObjectiveDataBuilder::speaker_score(
            f.clone(),
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            SpeakerLossData {
                on: Array1::from_vec(vec![80.0, 85.0, 82.0]),
                lw: Array1::from_vec(vec![81.0, 84.0, 83.0]),
                sp: Array1::from_vec(vec![78.0, 82.0, 80.0]),
                pir: Array1::from_vec(vec![80.5, 84.0, 82.5]),
            },
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .build()
        .expect("valid speaker-score objective");
        assert!(compute_base_fitness_single(&x, &speaker).is_finite());
        let parameters = vec![500.0_f64.log10(), 1.0, 3.0];
        let realized = crate::x2peq::x2spl(
            &speaker.freqs,
            &parameters,
            speaker.srate,
            speaker.peq_model,
        );
        let actual = super::super::compute_response_fitness(&[realized], &speaker).unwrap();
        assert!((actual - compute_base_fitness(&parameters, &speaker)).abs() < 1e-10);

        let headphone = ObjectiveDataBuilder::headphone_score(
            f.clone(),
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            HeadphoneLossData::new(false, 0),
        )
        .input_curve(crate::Curve {
            freq: f.clone(),
            spl: Array1::from_elem(n, 80.0),
            phase: None,
            ..Default::default()
        })
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .build()
        .expect("valid headphone-score objective");
        assert!(compute_base_fitness_single(&x, &headphone).is_finite());
    }

    #[test]
    fn headphone_score_sign_smoothing_and_hf_taper() {
        use crate::optim::loss::{HeadphoneScoreStrategy, Objective, ObjectiveContext};

        let f = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let n = f.len();

        // 1. Sign convention: `peq_spl - ctx.deviation` (same as SpeakerScoreStrategy).
        // Use dip-only null suppression on PreparedFlatLoss so sign is directly observable:
        // negative `peq_spl - deviation` (uncorrected dip) is suppressed, positive (over-boost) is not.
        let mask = Arc::new(Array1::zeros(n));
        let strategy = HeadphoneScoreStrategy {
            data: HeadphoneLossData::new(false, 0),
            flat: Arc::new(crate::loss::PreparedFlatLoss::new_with_null_suppression(
                &f, 20.0, 20_000.0, mask,
            )),
        };
        let target = Array1::zeros(n);
        let deviation = Array1::from_elem(n, 3.0);
        let ctx = ObjectiveContext {
            freqs: &f,
            target: &target,
            deviation: &deviation,
            srate: 48_000.0,
            peq_model: PeqModel::Pk,
            min_freq: 20.0,
            max_freq: 20_000.0,
            smooth: false,
            smooth_n: 0,
            audibility_deadband: None,
            smoothness_penalty: None,
        };
        let zero_peq = Array1::zeros(n);
        let overboost_peq = Array1::from_elem(n, 6.0);
        // zero_peq => error = -3.0 (suppressed dip), overboost_peq => error = +3.0 (full penalty).
        let dip_loss = strategy.compute_response(&zero_peq, &ctx).unwrap();
        let boost_loss = strategy.compute_response(&overboost_peq, &ctx).unwrap();
        assert!(
            dip_loss < boost_loss,
            "expected peq_spl - deviation sign convention (dip_loss={dip_loss} < boost_loss={boost_loss})"
        );

        // 2. Single-pass smoothing from HeadphoneLossData (never double-smoothed with ctx.smooth).
        let jagged_dev = Array1::from_iter((0..n).map(|i| if i % 2 == 0 { 4.0 } else { -4.0 }));
        let unsmoothed_strategy = HeadphoneScoreStrategy {
            data: HeadphoneLossData::new(false, 0),
            flat: Arc::new(crate::loss::PreparedFlatLoss::new(&f, 20.0, 20_000.0)),
        };
        let smoothed_strategy = HeadphoneScoreStrategy {
            data: HeadphoneLossData::new(true, 6),
            flat: Arc::new(crate::loss::PreparedFlatLoss::new(&f, 20.0, 20_000.0)),
        };
        let ctx_no_smooth = ObjectiveContext {
            deviation: &jagged_dev,
            smooth: false,
            smooth_n: 0,
            ..ctx
        };
        let ctx_also_smooth = ObjectiveContext {
            deviation: &jagged_dev,
            smooth: true,
            smooth_n: 6,
            ..ctx
        };
        let raw_fitness = unsmoothed_strategy
            .compute_response(&zero_peq, &ctx_no_smooth)
            .unwrap();
        let data_smoothed_fitness = smoothed_strategy
            .compute_response(&zero_peq, &ctx_no_smooth)
            .unwrap();
        let both_smoothed_fitness = smoothed_strategy
            .compute_response(&zero_peq, &ctx_also_smooth)
            .unwrap();
        assert!(
            data_smoothed_fitness < raw_fitness,
            "HeadphoneLossData smoothing must reduce jagged error loss ({data_smoothed_fitness} < {raw_fitness})"
        );
        assert_eq!(
            data_smoothed_fitness, both_smoothed_fitness,
            "ctx.smooth must not double-smooth when HeadphoneLossData.smooth is enabled"
        );
        assert_eq!(
            smoothed_strategy.preference_score(&zero_peq, &ctx_no_smooth),
            smoothed_strategy.preference_score(&zero_peq, &ctx_also_smooth),
        );

        // 3. HF flat penalty taper above 6-8 kHz reduces penalty for high-frequency coupler resonances.
        let low_band_error = f.mapv(|freq| {
            if (1_000.0..=3_000.0).contains(&freq) {
                4.0
            } else {
                0.0
            }
        });
        let high_band_error = f.mapv(|freq| {
            if (10_000.0..=15_000.0).contains(&freq) {
                4.0
            } else {
                0.0
            }
        });
        let untapered_flat = crate::loss::PreparedFlatLoss::new(&f, 20.0, 20_000.0);
        let tapered_flat =
            crate::loss::PreparedFlatLoss::new_with_hf_taper(&f, 20.0, 20_000.0, 6_000.0, 16_000.0);
        assert!(
            (tapered_flat.evaluate(&low_band_error) - untapered_flat.evaluate(&low_band_error))
                .abs()
                < 1e-12,
            "taper must not alter errors <= 6 kHz"
        );
        assert!(
            tapered_flat.evaluate(&high_band_error) < untapered_flat.evaluate(&high_band_error),
            "HF taper must reduce 10-15 kHz flat penalty"
        );

        let make_hp_obj = |dev: Array1<f64>| {
            ObjectiveDataBuilder::headphone_score(
                f.clone(),
                Array1::zeros(n),
                dev,
                48_000.0,
                PeqModel::Pk,
                HeadphoneLossData::new(false, 0),
            )
            .freq_range(20.0, 20_000.0)
            .smoothing(false, 0)
            .build()
            .expect("valid headphone score objective")
        };
        let hp_low = make_hp_obj(low_band_error);
        let hp_high = make_hp_obj(high_band_error);
        let zero_params = vec![1000.0_f64.log10(), 1.0, 0.0];
        let loss_low = compute_base_fitness_single(&zero_params, &hp_low);
        let loss_high = compute_base_fitness_single(&zero_params, &hp_high);
        assert!(
            loss_high < loss_low,
            "10-15 kHz error fitness ({loss_high}) must be strictly lower than 1-3 kHz ({loss_low})"
        );
    }

    #[test]
    fn base_fitness_epa() {
        let mut epa = base_objective(LossType::Epa);
        epa.epa_config = Some(EpaConfig::default());
        assert!(compute_base_fitness_single(&x(), &epa).is_finite());
    }

    #[test]
    fn base_fitness_multi_objective_delegation() {
        let mut obj = base_objective(LossType::SpeakerFlat);
        obj.multi_objective = Some(multi_objective(MultiMeasurementStrategy::Minimax));
        let loss = compute_base_fitness(&x(), &obj);
        assert!(loss.is_finite());
    }

    #[test]
    fn fitness_penalties_add_penalty_terms() {
        let mut obj = base_objective(LossType::SpeakerFlat);
        obj.penalty_w_ceiling = 1.0;
        obj.penalty_w_spacing = 1.0;
        obj.min_db = 1.0;
        obj.penalty_w_mingain = 1.0;
        let penalized = compute_fitness_penalties_ref(&x(), &obj);
        let base = compute_base_fitness(&x(), &obj);
        assert!(penalized >= base);

        // Drivers loss skips PEQ-specific penalties.
        obj.loss_type = LossType::DriversFlat;
        let drivers_penalized = compute_fitness_penalties_ref(&x(), &obj);
        assert!(
            drivers_penalized.is_infinite()
                || drivers_penalized == compute_base_fitness(&x(), &obj)
        );
    }

    #[test]
    fn q_rail_penalty_preserves_gain_sign_neutral_filters_and_layouts() {
        let mut data = base_objective(LossType::SpeakerFlat);
        data.q_rail_penalty = Some((6.0, 0.02));
        let peak = [500.0_f64.log10(), 6.0, -12.0];
        assert!((penalty_terms(&peak, &data)[3] - 0.24).abs() < 1e-12);
        let broad = [peak[0], 3.0, -12.0];
        assert!((penalty_terms(&broad, &data)[3] - 0.015).abs() < 1e-12);
        assert_eq!(
            penalty_terms(&[peak[0], 6.0, 12.0], &data)[3],
            penalty_terms(&peak, &data)[3]
        );
        let mut with_neutral = peak.to_vec();
        with_neutral.extend([peak[0], 6.0, 0.0]);
        assert_eq!(
            penalty_terms(&with_neutral, &data)[3],
            penalty_terms(&peak, &data)[3]
        );
        data.peq_model = PeqModel::LsPkHs;
        assert_eq!(
            penalty_terms(
                &[peak[0], 6.0, -12.0, peak[0], 6.0, 0.0, peak[0], 6.0, 12.0],
                &data
            )[3],
            0.0
        );
        data.peq_model = PeqModel::Free;
        assert!(
            (penalty_terms(&[11.0, peak[0], 6.0, -12.0], &data)[3] - 0.24).abs() < 1e-12,
            "matched peaks must not bypass the same rail complexity cost"
        );
        assert_eq!(penalty_terms(&[11.0, peak[0], 6.0, 0.0], &data)[3], 0.0);
        data.loss_type = LossType::DriversFlat;
        assert_eq!(penalty_terms(&[], &data)[3], 0.0);
    }

    #[test]
    fn epa_spectral_regression_matches_reference_and_peq_fir_paths() {
        let frequencies = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 401);
        let mut data = ObjectiveDataBuilder::speaker_flat(
            frequencies.clone(),
            Array1::zeros(401),
            Array1::from_elem(401, 2.0),
            48000.0,
            PeqModel::Pk,
        )
        .freq_range(20.0, 20000.0)
        .build()
        .unwrap();
        let x = [1000.0_f64.log10(), 1.0, -6.0];
        let response = crate::x2peq::x2spl(&frequencies, &x, 48000.0, PeqModel::Pk);
        let unpenalized = compute_base_fitness(&x, &data);
        data.epa_flatness_regression_weight = 1.0;
        data.epa_config = Some(EpaConfig {
            flatness_erb_weight: 0.4,
            flatness_band_weight: 0.6,
            ..Default::default()
        });
        data.prepared = Arc::new(std::sync::OnceLock::new());
        let config = data.epa_config.as_ref().unwrap();
        let expected_cost = (crate::loss::epa::score::epa_flatness(
            &frequencies,
            &(&response - &*data.deviation),
            20.0,
            20000.0,
            config,
        ) - crate::loss::epa::score::epa_flatness(
            &frequencies,
            &data.deviation,
            20.0,
            20000.0,
            config,
        ))
        .max(0.0);
        assert!(expected_cost > 0.0);
        let penalized = compute_base_fitness(&x, &data);
        assert!((penalized - unpenalized - expected_cost).abs() < 1e-10);
        assert!(
            (super::super::compute_response_fitness(&[response], &data).unwrap() - penalized).abs()
                < 1e-10
        );
        assert!((compute_base_fitness(&[], &data) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn epa_spectral_regression_cannot_be_hidden_by_null_suppression() {
        let frequencies = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 101);
        let mut data = ObjectiveDataBuilder::speaker_flat(
            frequencies,
            Array1::zeros(101),
            Array1::from_elem(101, 2.0),
            48000.0,
            PeqModel::Pk,
        )
        .freq_range(20.0, 20000.0)
        .build()
        .unwrap();
        data.null_suppression = Some(Arc::new(Array1::zeros(101)));
        data.epa_flatness_regression_weight = 1.0;
        let score = |correction: f64| {
            super::super::compute_response_fitness(&[Array1::from_elem(101, correction)], &data)
                .unwrap()
        };
        assert!(score(0.0).abs() < 1e-10);
        assert!((score(-1.0) - 1.0).abs() < 1e-10);
        // The independent null-boost term still charges positive correction;
        // EPA adds nothing when the target residual is exactly zero.
        assert!((score(2.0) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn epa_spectral_regression_uses_each_seat_baseline_before_aggregation() {
        let mut first = base_objective(LossType::SpeakerFlat);
        first.deviation = Arc::new(Array1::from_elem(5, 2.0));
        first.epa_flatness_regression_weight = 1.0;
        let mut second = base_objective(LossType::SpeakerFlat);
        second.deviation = Arc::new(Array1::from_elem(5, 4.0));
        second.epa_flatness_regression_weight = 1.0;
        let responses = [Array1::from_elem(5, -1.0), Array1::from_elem(5, -3.0)];
        // First seat: raw loss3 plus EPA regression1. Second: loss7 plus3.
        for (strategy, expected) in [
            (MultiMeasurementStrategy::Average, 7.0),
            (MultiMeasurementStrategy::WeightedSum, 8.5),
            (MultiMeasurementStrategy::Minimax, 10.0),
        ] {
            let mut data = first.clone();
            let mut multi = multi_objective(strategy);
            multi.objectives = vec![first.clone(), second.clone()];
            multi.weights = vec![0.25, 0.75];
            data.multi_objective = Some(multi);
            let score = super::super::compute_response_fitness(&responses, &data).unwrap();
            assert!((score - expected).abs() < 1e-10, "{strategy:?}: {score}");
        }
    }

    #[test]
    fn q_rail_shared_penalty_is_added_once_for_scalar_and_pareto_seats() {
        let mut data = base_objective(LossType::SpeakerFlat);
        data.q_rail_penalty = Some((6.0, 0.02));
        let x = [500.0_f64.log10(), 6.0, -12.0];
        data.multi_objective = Some(multi_objective(MultiMeasurementStrategy::Minimax));
        let unpenalized = compute_base_fitness(&x, &data);
        // Other configured penalty terms are kept separate, so the test catches
        // seat replication or scalarization of this shared parameter cost.
        data.penalty_w_ceiling = 0.0;
        data.penalty_w_spacing = 0.0;
        data.penalty_w_mingain = 0.0;
        assert!((compute_fitness_penalties_ref(&x, &data) - unpenalized - 0.24).abs() < 1e-10);
        let pareto = compute_pareto_objectives(&x, &data);
        for (actual, seat) in pareto
            .iter()
            .zip(&data.multi_objective.as_ref().unwrap().objectives)
        {
            assert!((actual - compute_base_fitness_single(&x, seat) - 0.24).abs() < 1e-10);
        }
    }

    #[test]
    fn q_rail_cost_does_not_ban_a_supported_narrow_defect() {
        let frequencies = Array1::logspace(10.0, 20.0_f64.log10(), 2000.0_f64.log10(), 401);
        let narrow = [80.0_f64.log10(), 6.0, -12.0];
        let broad = [narrow[0], 3.0, narrow[2]];
        let deviation = crate::x2peq::x2spl(&frequencies, &narrow, 48000.0, PeqModel::Pk);
        let mut data = ObjectiveDataBuilder::speaker_flat(
            frequencies.clone(),
            Array1::zeros(frequencies.len()),
            deviation,
            48000.0,
            PeqModel::Pk,
        )
        .freq_range(20.0, 2000.0)
        .build()
        .unwrap();
        data.q_rail_penalty = Some((6.0, 0.02));
        assert!(
            compute_fitness_penalties_ref(&narrow, &data)
                < compute_fitness_penalties_ref(&broad, &data)
        );
        assert!(
            compute_fitness_penalties_ref(&narrow, &data)
                < compute_fitness_penalties_ref(&[], &data)
        );
    }

    #[test]
    fn fitness_penalties_wrapper_matches_ref() {
        let mut obj = base_objective(LossType::SpeakerFlat);
        let ref_val = compute_fitness_penalties_ref(&x(), &obj);
        let wrapped_val = compute_fitness_penalties(&x(), None, &mut obj);
        assert_eq!(ref_val, wrapped_val);
    }

    #[test]
    fn controlled_scalar_scoring_enforces_the_candidate_budget() {
        let source = base_objective(LossType::SpeakerFlat);
        let source_prepared = source.prepared();
        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(1).unwrap(),
        );
        let controlled = source.with_run_control(control.clone());

        assert!(compute_fitness_penalties_ref(&x(), &controlled).is_finite());
        assert!(compute_fitness_penalties_ref(&x(), &controlled).is_infinite());
        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluations_started, 1);
        assert_eq!(snapshot.evaluations_completed, 1);
        assert_eq!(snapshot.evaluations_refused, 1);
        assert!(source.prepared().shared_run_control().is_none());
        assert!(std::ptr::eq(source_prepared, source.prepared()));
        assert!(!Arc::ptr_eq(&source.prepared, &controlled.prepared));
    }

    #[test]
    fn controlled_pareto_scoring_counts_one_candidate_and_all_components() {
        let objective = base_objective(LossType::SpeakerFlat);
        let mut source = objective.clone();
        source.multi_objective = Some(MultiObjectiveData {
            objectives: vec![objective.clone(), objective],
            weights: vec![0.5, 0.5],
            strategy: MultiMeasurementStrategy::WeightedSum,
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(1).unwrap(),
        );
        let controlled = source.with_run_control(control.clone());

        let values = compute_pareto_objectives(&x(), &controlled);
        assert_eq!(values.len(), 2);
        assert!(values.iter().all(|value| value.is_finite()));
        let refused = compute_pareto_objectives(&x(), &controlled);
        assert_eq!(refused, vec![f64::INFINITY; 2]);
        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluations_started, 1);
        assert_eq!(snapshot.component_evaluations_started, 2);
        assert_eq!(snapshot.component_evaluations_completed, 2);
        assert_eq!(snapshot.evaluations_refused, 1);
    }

    #[test]
    fn sorted_freqs_and_spacings_one_filter() {
        let (freqs, spacings) =
            compute_sorted_freqs_and_adjacent_octave_spacings(&x(), PeqModel::Pk);
        assert_eq!(freqs.len(), 1);
        assert!(spacings.is_empty());
    }

    #[test]
    fn sorted_freqs_and_spacings_two_filters() {
        // two peak filters at 100 Hz and 400 Hz
        let params = vec![100f64.log10(), 1.0, 0.0, 400f64.log10(), 1.0, 0.0];
        let (freqs, spacings) =
            compute_sorted_freqs_and_adjacent_octave_spacings(&params, PeqModel::Pk);
        assert_eq!(freqs.len(), 2);
        assert_eq!(spacings.len(), 1);
        assert!((spacings[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn pareto_objectives_match_scalarised_plus_shared_penalty() {
        // compute_pareto_objectives must agree with the scalarised base plus
        // the shared penalty, while evaluating each objective only once.
        let mut multi = base_objective(LossType::SpeakerFlat);
        multi.penalty_w_spacing = 1.0;
        multi.multi_objective = Some(multi_objective(MultiMeasurementStrategy::VariancePenalized));
        let objectives = compute_pareto_objectives(&x(), &multi);
        assert_eq!(objectives.len(), 2);
        let mo = multi.multi_objective.as_ref().expect("multi objective");
        let expected_base = compute_multi_objective_fitness(&x(), mo, None);
        let expected_penalized = compute_fitness_penalties_ref(&x(), &multi);
        let shared = (expected_penalized - expected_base).max(0.0);
        for (i, obj) in mo.objectives.iter().enumerate() {
            let base = compute_base_fitness_single(&x(), obj);
            assert!((objectives[i] - (base + shared)).abs() < 1e-12);
        }
    }
}
