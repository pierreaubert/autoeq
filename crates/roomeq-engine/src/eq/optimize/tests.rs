
use super::adaptive::adaptive_filter_search;
use super::adaptive::adaptive_variance_noise_floor;
use super::apply::apply_noise_aware_filter_threshold;
use super::apply::apply_veto_postpass_for_objective;
use super::helpers::bootstrap_uncertainty_depth;
use super::helpers::captured_loss_noise_floor;
use super::helpers::power_average_loss_noise_floor;
use super::helpers::uncertainty_scaled_optimizer_config;
use super::helpers::variance_loss_perturbation_bound;
use super::optimize_channel_eq;
use super::optimize_channel_eq_detailed;
use super::optimize_channel_eq_inner;
use super::optimize_channel_eq_multi;
use super::optimize_channel_eq_multi_detailed;
use super::optimize_channel_eq_multi_inner;
use super::optimize_channel_eq_multi_with_auto_optimizer;
use super::optimize_channel_eq_multi_with_callback;
use super::optimize_channel_eq_with_callback;
#[cfg(test)]
use super::prepare::prepare_multi_measurement_objective;
use super::prepare::prepare_multi_measurement_objective_recorded;
use super::types::AdaptiveSelection;
use crate::PeqModel;
use autoeq_optim::loss::LossType;
use crate::analysis::rir_prototype::build_weighted_prototype_with_capture;
use crate::analysis::spatial_robustness::{self, SpatialRobustnessConfig};

#[cfg(test)]
pub(super) mod spacing_feasibility_preflight_tests {
    use super::super::*;
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
    use ndarray::Array1;
    use std::sync::{Arc, Mutex};

    struct CountingIdentityBackend {
        counts: Arc<Mutex<Vec<usize>>>,
        seeds: Arc<Mutex<Vec<Vec<f64>>>>,
        returned_gain: f64,
    }

    impl CountingIdentityBackend {
        fn run(
            &self,
            x: &mut [f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.seeds.lock().expect("test mutex").push(x.to_vec());
            let mut counts = self.counts.lock().expect("test mutex");
            if counts.last() != Some(&params.num_filters) {
                counts.push(params.num_filters);
            }
            let parameters_per_filter =
                autoeq_core::param_utils::params_per_filter(params.peq_model);
            let gain_offset = if parameters_per_filter == 3 { 2 } else { 3 };
            for filter in 0..params.num_filters {
                let gain_index = filter * parameters_per_filter + gain_offset;
                if gain_index < x.len() {
                    x[gain_index] = self.returned_gain;
                }
            }
            let loss = autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective);
            if loss.is_finite() {
                Ok((String::from("identity-test"), loss))
            } else {
                Err((
                    String::from("identity objective is not finite"),
                    f64::INFINITY,
                ))
            }
        }
    }

    impl OptimizerBackend for CountingIdentityBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.run(x, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }
    }

    /// Fails every pass above one filter with a definite spacing refusal.
    struct SpacingRefusalBackend {
        counts: Arc<Mutex<Vec<usize>>>,
    }

    impl SpacingRefusalBackend {
        fn run(
            &self,
            x: &mut [f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            let mut counts = self.counts.lock().expect("test mutex");
            if counts.last() != Some(&params.num_filters) {
                counts.push(params.num_filters);
            }
            if params.num_filters > 1 {
                return Err((
                    String::from("spacing projection: rounded result is infeasible"),
                    f64::INFINITY,
                ));
            }
            let parameters_per_filter =
                autoeq_core::param_utils::params_per_filter(params.peq_model);
            let gain_offset = if parameters_per_filter == 3 { 2 } else { 3 };
            for filter in 0..params.num_filters {
                let gain_index = filter * parameters_per_filter + gain_offset;
                if gain_index < x.len() {
                    x[gain_index] = 0.0;
                }
            }
            let loss = autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective);
            if loss.is_finite() {
                Ok((String::from("identity-test"), loss))
            } else {
                Err((
                    String::from("identity objective is not finite"),
                    f64::INFINITY,
                ))
            }
        }
    }

    impl OptimizerBackend for SpacingRefusalBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.run(x, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }
    }

    fn run_adaptive_search(
        min_hz: f64,
        max_hz: f64,
        requested: usize,
    ) -> (Vec<usize>, AdaptiveSelection) {
        let frequencies = Array1::logspace(10.0, min_hz.log10(), max_hz.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: requested,
            min_freq: min_hz,
            max_freq: max_hz,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let counts = Arc::new(Mutex::new(Vec::new()));
        let backend = CountingIdentityBackend {
            counts: Arc::clone(&counts),
            seeds: Arc::default(),
            returned_gain: 0.0,
        };
        let selection = adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("spacing-feasible passes should retain a winner");
        let counts = counts.lock().expect("test mutex").clone();
        (counts, selection)
    }

    #[test]
    fn narrowband_adaptive_search_skips_only_impossible_counts() {
        let (counts, selection) = run_adaptive_search(60.0, 72.453_964_233, 4);
        assert_eq!(counts, [1, 2]);
        assert!(selection.loss.is_finite());
    }

    #[test]
    fn wideband_adaptive_search_keeps_the_full_attempt_inventory() {
        let (counts, selection) = run_adaptive_search(60.0, 500.0, 4);
        assert_eq!(counts, [1, 2, 3, 4]);
        assert!(selection.loss.is_finite());
    }

    #[test]
    fn adaptive_search_backs_off_when_spacing_refuses_more_filters() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 4,
            min_freq: 60.0,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let counts = Arc::new(Mutex::new(Vec::new()));
        let backend = SpacingRefusalBackend {
            counts: Arc::clone(&counts),
        };
        let selection = adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("spacing refusal must back off, not fail");
        assert_eq!(*counts.lock().expect("test mutex"), [1, 2]);
        // The mock zeroes gains, so the kept k=1 pass prunes to the
        // identity correction; backoff still applies and loss is finite.
        assert!(selection.filters.is_empty());
        assert!(selection.loss.is_finite());
        assert!(
            selection
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.status.contains("spacing projection")),
            "refusal evidence must be retained"
        );
    }

    #[test]
    fn adaptive_pass_receives_the_previous_backend_solution() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 65);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 3.0 * (-((frequency / 150.0).log2() / 0.5).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            num_filters: 2,
            min_freq: 60.0,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            refine: false,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let seeds = Arc::default();
        let backend = CountingIdentityBackend {
            counts: Arc::default(),
            seeds: Arc::clone(&seeds),
            returned_gain: -0.5,
        };
        adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("warm-started passes");
        let seeds = seeds.lock().expect("test mutex");
        assert_eq!(seeds.len(), 2);
        assert_eq!(&seeds[1][..2], &seeds[0][..2], "retain frequency and Q");
        assert_eq!(seeds[1][2], -0.5, "carry the preceding optimized gain");
        assert_eq!(seeds[1][5], 0.0, "new peak must be neutral");
    }

    #[test]
    fn ordinary_cmaes_and_local_refinement_share_the_pass_evaluation_cap() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 65);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 3.0 * (-((frequency / 150.0).log2() / 0.5).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 1,
            min_freq: 60.0,
            max_freq: 500.0,
            max_iter: 400,
            refine: true,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let (_, loss, parameters, evidence) = run_optimization_pass_with_context(
            &context,
            1,
            config.max_iter,
            &config,
            None,
            &RealOptimizerBackend::new(),
            None,
        )
        .expect("finite budgeted candidate");
        assert!(loss.is_finite());
        assert!(parameters.iter().all(|value| value.is_finite()));
        assert_eq!(evidence.len(), 2, "local search uses the reserved budget");
        let counts: Vec<_> = evidence
            .iter()
            .map(|stage| {
                stage
                    .evaluation_count
                    .expect("typed stage evaluation count")
            })
            .collect();
        assert!(counts.iter().all(|count| *count > 0));
        assert!(
            counts[0] <= 320,
            "global search must reserve local capacity: {counts:?}"
        );
        assert!(
            counts.iter().sum::<usize>() <= config.max_iter,
            "shared cap: {counts:?}"
        );
    }

    #[test]
    fn fixed_count_keeps_the_strict_infeasible_projection_error() {
        let min_hz: f64 = 60.0;
        let max_hz: f64 = 72.453_964_233;
        let frequencies = Array1::logspace(10.0, min_hz.log10(), max_hz.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 3,
            min_freq: min_hz,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let result = run_optimization_pass_with_context(
            &context,
            3,
            100,
            &config,
            None,
            &RealOptimizerBackend::new(),
            None,
        );
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("spacing projection: no ordering satisfies the frequency bounds")
        );
    }

    #[test]
    fn exact_spacing_boundary_is_attempted_and_finalizer_remains_authoritative() {
        let max_hz = 60.0 * 2.0_f64.powf(0.4);
        let (counts, selection) = run_adaptive_search(60.0, max_hz, 3);
        assert_eq!(counts, [1, 2, 3]);
        assert!(selection.loss.is_finite());

        let min_log = 60.0_f64.log10();
        let max_log = max_hz.log10();
        let centers = [min_log, min_log + 0.2 * std::f64::consts::LOG10_2, max_log];
        let parameters = centers
            .into_iter()
            .flat_map(|frequency| [frequency, 1.0, 0.0])
            .collect::<Vec<_>>();
        let lower = (0..3)
            .flat_map(|_| [min_log, 0.5, -6.0])
            .collect::<Vec<_>>();
        let upper = (0..3).flat_map(|_| [max_log, 3.0, 3.0]).collect::<Vec<_>>();
        let projection = autoeq_optim::constraints::project_min_spacing(
            &parameters,
            &lower,
            &upper,
            PeqModel::Pk,
            0.2,
        );
        if let Ok(projected) = projection {
            assert_eq!(
                autoeq_optim::constraints::viol_spacing_from_xs(&projected, PeqModel::Pk, 0.2),
                0.0,
                "the projector may accept only a strictly feasible boundary result"
            );
        }
    }
}

#[cfg(test)]
pub(super) mod adaptive_noise_tests {
    use super::super::*;
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::ObjectiveData;
    use ndarray::Array1;

    fn noise_curve(snr_db: f64, samples: usize) -> Curve {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 2000.0_f64.log10(), samples);
        Curve {
            spl: Array1::from_elem(samples, 80.0),
            noise_floor_db: Some(Array1::from_elem(samples, 80.0 - snr_db)),
            freq,
            ..Curve::default()
        }
    }

    #[test]
    fn adaptive_noise_floor_uses_actual_band_level_and_grid_measure() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            asymmetric_loss: false,
            ..Default::default()
        };
        let expected = -120.0 * 0.99_f64.log10();
        for samples in [32, 4096] {
            let mut curve = noise_curve(40.0, samples);
            let floor = captured_loss_noise_floor(&curve, &config).unwrap();
            assert!((floor - expected).abs() < 1e-12);
            curve.spl += 17.0;
            *curve.noise_floor_db.as_mut().unwrap() += 17.0;
            assert!((captured_loss_noise_floor(&curve, &config).unwrap() - floor).abs() < 1e-12);
        }
        let mut narrowed = config.clone();
        narrowed.correction_band = Some(roomeq_model::CorrectionBandPolicy {
            min_hz: 100.0,
            max_hz: 500.0,
            allow_natural_rolloff: false,
        });
        // Out-of-band poor SNR must not raise a bass-only search floor.
        let mut curve = noise_curve(40.0, 128);
        for (index, &frequency) in curve.freq.iter().enumerate() {
            if !(100.0..=500.0).contains(&frequency) {
                curve.noise_floor_db.as_mut().unwrap()[index] = 79.0;
            }
        }
        assert!((captured_loss_noise_floor(&curve, &narrowed).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn adaptive_noise_floor_keeps_unknown_and_fixed_count_requests_distinct() {
        let base = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let known = noise_curve(20.0, 128);
        let mut missing = known.clone();
        missing.noise_floor_db = None;
        let mut invalid = known.clone();
        invalid.noise_floor_db.as_mut().unwrap()[50] = 80.0;
        for curve in [&missing, &invalid] {
            assert!(captured_loss_noise_floor(curve, &base).is_none());
            let mut config = base.clone();
            apply_noise_aware_filter_threshold(&mut config, std::slice::from_ref(curve), None);
            assert_eq!(config.min_filter_improvement, base.min_filter_improvement);
        }
        let mut fixed = base.clone();
        fixed.min_filter_improvement = 0.0;
        apply_noise_aware_filter_threshold(&mut fixed, std::slice::from_ref(&known), None);
        assert_eq!(fixed.min_filter_improvement, 0.0);
        let mut multi = base.clone();
        apply_noise_aware_filter_threshold(
            &mut multi,
            &[known.clone(), noise_curve(60.0, 128)],
            Some(&MultiMeasurementConfig::default()),
        );
        assert!(multi.min_filter_improvement > 1.0);
        let mut partial = base.clone();
        apply_noise_aware_filter_threshold(
            &mut partial,
            &[known, missing],
            Some(&MultiMeasurementConfig::default()),
        );
        assert_eq!(partial.min_filter_improvement, base.min_filter_improvement);
    }

    #[test]
    fn bootstrap_noise_floor_propagates_disjoint_capture_noise_without_dividing_by_resamples() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let mut first = noise_curve(60.0, 128);
        let mut second = first.clone();
        for index in 0..first.freq.len() {
            first.noise_floor_db.as_mut().unwrap()[index] =
                80.0 - if index < 64 { 20.0 } else { 60.0 };
            second.noise_floor_db.as_mut().unwrap()[index] =
                80.0 - if index >= 64 { 20.0 } else { 60.0 };
        }
        let curves = [first.clone(), second.clone()];
        let floor = power_average_loss_noise_floor(&curves, &config).unwrap();
        let maximum_source = curves
            .iter()
            .map(|curve| captured_loss_noise_floor(curve, &config).unwrap())
            .fold(0.0_f64, f64::max);
        assert!(
            floor > maximum_source,
            "disjoint per-bin envelopes cannot collapse to maximum source RMS"
        );
        let duplicates = [first.clone(), second.clone(), first.clone(), second.clone()];
        assert_eq!(
            floor,
            power_average_loss_noise_floor(&duplicates, &config).unwrap()
        );
        for alpha in [None, Some(0.25), Some(0.75)] {
            let multi = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::MinimaxUncertainty,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 64,
                    scalarisation: if alpha.is_some() {
                        roomeq_model::BootstrapScalarisation::Cvar
                    } else {
                        roomeq_model::BootstrapScalarisation::WorstCase
                    },
                    cvar_alpha: alpha.unwrap_or(1.0),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut effective = config.clone();
            apply_noise_aware_filter_threshold(&mut effective, &curves, Some(&multi));
            assert_eq!(effective.min_filter_improvement, floor);
            let (_, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &curves,
                &config,
                &MultiMeasurementConfig {
                    bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                        num_resamples: 8,
                        ..multi.bootstrap_uncertainty.clone().unwrap()
                    }),
                    ..multi
                },
                None,
                48_000.0,
            )
            .expect("actual bootstrap preparation retains the captured-noise floor");
            assert!(prepared.min_filter_improvement >= floor);
        }
        // Independently propagate adversarial per-capture perturbations through
        // the actual power-average implementation, including duplicate draws.
        let bound = -20.0 * (-0.1_f64).ln_1p() / std::f64::consts::LN_10;
        for indices in [[0, 0], [0, 1], [1, 1]] {
            let originals = [curves[indices[0]].clone(), curves[indices[1]].clone()];
            let mut perturbed = originals.clone();
            for (draw, curve) in perturbed.iter_mut().enumerate() {
                for index in 0..curve.spl.len() {
                    let ratio = 10.0_f64.powf(
                        (curve.noise_floor_db.as_ref().unwrap()[index] - curve.spl[index]) / 20.0,
                    );
                    let delta = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
                    curve.spl[index] += if (index + draw) % 2 == 0 {
                        delta
                    } else {
                        -delta
                    };
                }
            }
            let before = crate::analysis::spatial_robustness::rms_average(&originals);
            let after = crate::analysis::spatial_robustness::rms_average(&perturbed);
            for (before, after) in before.spl.iter().zip(&after.spl) {
                assert!((after - before).abs() <= bound + 1e-12);
            }
        }
        let mut missing = second;
        missing.noise_floor_db = None;
        assert!(power_average_loss_noise_floor(&[first, missing], &config).is_none());
    }

    #[test]
    fn variance_noise_bound_covers_adversarial_weighted_loss_perturbations() {
        let losses = [1.0, 4.0, 10.0];
        let weights = [0.7, 0.2, 0.1];
        let bounds = [0.1, 0.4, 0.8];
        let risk = |values: &[f64], lambda: f64| {
            let mean: f64 = values
                .iter()
                .zip(weights)
                .map(|(value, weight)| value * weight)
                .sum();
            mean + lambda
                * values
                    .iter()
                    .zip(weights)
                    .map(|(value, weight)| weight * (value - mean).powi(2))
                    .sum::<f64>()
        };
        for lambda in [0.0, 1.0, 10.0] {
            let bound =
                variance_loss_perturbation_bound(&losses, &weights, &bounds, lambda).unwrap();
            for signs in 0..8 {
                let perturbed: Vec<_> = losses
                    .iter()
                    .zip(bounds)
                    .enumerate()
                    .map(|(index, (loss, delta))| {
                        loss + if signs & (1 << index) == 0 {
                            delta
                        } else {
                            -delta
                        }
                    })
                    .collect();
                assert!((risk(&perturbed, lambda) - risk(&losses, lambda)).abs() <= bound + 1e-12);
            }
            let shifted: Vec<_> = losses.iter().map(|loss| loss + 1000.0).collect();
            assert!(
                (variance_loss_perturbation_bound(&shifted, &weights, &bounds, lambda).unwrap()
                    - bound)
                    .abs()
                    < 1e-10,
                "shared candidate-only penalties must not inflate seat dispersion"
            );
        }
        assert!(
            variance_loss_perturbation_bound(&losses, &[0.7, -0.2, 0.5], &bounds, 1.0).is_none()
        );
        assert!(variance_loss_perturbation_bound(&losses, &weights, &bounds, f64::NAN).is_none());
        assert!(
            variance_loss_perturbation_bound(&[1.0, f64::INFINITY, 10.0], &weights, &bounds, 1.0)
                .is_none()
        );
    }

    #[test]
    fn prepared_variance_noise_floor_uses_original_capture_bounds_and_actual_candidates() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let first = noise_curve(40.0, 128);
        let mut second = first.clone();
        for (index, &frequency) in second.freq.iter().enumerate() {
            second.spl[index] += 6.0 * (-((frequency / 100.0).log2() / 0.5).powi(2)).exp();
        }
        second.noise_floor_db = Some(&second.spl - 40.0);
        for strategy in [
            MultiMeasurementStrategy::VariancePenalized,
            MultiMeasurementStrategy::SpatialRobustness,
        ] {
            let multi = MultiMeasurementConfig {
                strategy,
                variance_lambda: 2.0,
                ..Default::default()
            };
            let (objective, _, _, _) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), second.clone()],
                &config,
                &multi,
                None,
                48_000.0,
            )
            .unwrap();
            let children = &objective.multi_objective.as_ref().unwrap().objectives;
            assert!(
                children
                    .iter()
                    .all(|child| child.captured_loss_perturbation_bound.is_some())
            );
            let identity = [100.0_f64.log10(), 0.5, 0.0];
            let correction = [100.0_f64.log10(), 0.5, -3.0];
            let floor = adaptive_variance_noise_floor(&objective, &identity, &correction)
                .unwrap()
                .unwrap();
            assert!(
                floor > captured_loss_noise_floor(&first, &config).unwrap(),
                "variance sensitivity increases the scalar comparison bound"
            );
            assert!(
                adaptive_variance_noise_floor(&objective, &identity, &[f64::NAN, 0.5, -3.0])
                    .unwrap()
                    .is_err(),
                "known noise evidence cannot authorize an unassessed candidate"
            );
            let mut missing = objective.clone();
            missing.multi_objective.as_mut().unwrap().objectives[1]
                .captured_loss_perturbation_bound = None;
            assert!(adaptive_variance_noise_floor(&missing, &identity, &correction).is_none());
        }
    }

    #[test]
    fn prototype_noise_bound_survives_collapse_without_fabricated_companions() {
        use roomeq_model::rir_prototype_config::{
            DirectivityModel, DistanceWeightMode, RirPrototypeConfig,
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let first = noise_curve(20.0, 128);
        let mut second = noise_curve(60.0, 128);
        second.spl += 6.0;
        *second.noise_floor_db.as_mut().unwrap() += 6.0;
        let curves = [first.clone(), second.clone()];
        let floor = power_average_loss_noise_floor(&curves, &config).unwrap();
        for strategy in [
            MultiMeasurementStrategy::Average,
            MultiMeasurementStrategy::VariancePenalized,
            MultiMeasurementStrategy::MinimaxUncertainty,
        ] {
            let prototype = RirPrototypeConfig {
                reference_position: [0.0, 0.0, 0.0],
                source_position: [0.0, 2.0, 0.0],
                microphone_positions: vec![[0.0, 0.1, 0.0], [0.4, 0.1, 0.0]],
                distance_mode: DistanceWeightMode::Uniform,
                directivity: DirectivityModel::SphericalHead { radius_m: 0.09 },
                frequency_dependent_directivity: true,
            };
            let multi = MultiMeasurementConfig {
                strategy,
                rir_prototype: Some(prototype.clone()),
                variance_lambda: 100.0,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 8,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (objective, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &curves, &config, &multi, None, 48_000.0,
            )
            .unwrap();
            assert!(prepared.min_filter_improvement >= floor);
            for child in &objective.multi_objective.as_ref().unwrap().objectives {
                assert_eq!(child.captured_loss_perturbation_bound, Some(floor * 0.5));
                let input = child.input_curve.as_ref().unwrap();
                assert!(input.noise_floor_db.is_none() && input.phase.is_none());
            }
            if strategy == MultiMeasurementStrategy::VariancePenalized {
                let identity = [100.0_f64.log10(), 0.5, 0.0];
                assert!(
                    (adaptive_variance_noise_floor(&objective, &identity, &identity)
                        .unwrap()
                        .unwrap()
                        - floor)
                        .abs()
                        < 1e-12,
                    "one active prototype has no seat-variance noise term even at lambda100"
                );
            }
            // Independently perturb the actual geometric/directivity-weighted
            // prototype builder; fixed nonnegative weights preserve the envelope.
            let before = build_weighted_prototype_with_capture(&curves, &prototype, None).unwrap();
            let mut perturbed = curves.clone();
            let maximum = -20.0 * (-0.1_f64).ln_1p() / std::f64::consts::LN_10;
            for (source, curve) in perturbed.iter_mut().enumerate() {
                let ratio = if source == 0 { 0.1_f64 } else { 0.001_f64 };
                let bound = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
                for (index, level) in curve.spl.iter_mut().enumerate() {
                    *level += if (index + source) % 2 == 0 {
                        bound
                    } else {
                        -bound
                    };
                }
            }
            let after =
                build_weighted_prototype_with_capture(&perturbed, &prototype, None).unwrap();
            for (before, after) in before.curve.spl.iter().zip(&after.curve.spl) {
                assert!((after - before).abs() <= maximum + 1e-12);
            }
            let mut missing = second.clone();
            missing.noise_floor_db = None;
            let (unknown, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), missing],
                &config,
                &multi,
                None,
                48_000.0,
            )
            .unwrap();
            assert_eq!(
                prepared.min_filter_improvement,
                config.min_filter_improvement
            );
            assert!(
                unknown
                    .multi_objective
                    .unwrap()
                    .objectives
                    .iter()
                    .all(|child| child.captured_loss_perturbation_bound.is_none())
            );
        }
    }

    #[test]
    fn unsupported_highpass_model_bandwidth_returns_flagged_uncorrected_response() {
        let curve = Curve {
            freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0]),
            spl: Array1::from_vec(vec![80.0, 82.0, 84.0, 86.0]),
            ..Default::default()
        };
        let config = OptimizerConfig {
            algorithm: "autoeq:de".into(),
            peq_model: "hp-pk".into(),
            min_freq: 20.0,
            max_freq: 160.0,
            min_q: 0.5,
            max_q: 6.0,
            num_filters: 1,
            max_iter: 32,
            population: 8,
            seed: Some(17),
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            min_filter_improvement: 0.0,
            ..Default::default()
        };
        let result = optimize_channel_eq_inner(
            &curve, &config, None, 48_000.0, Some(83.0), None, None,
            &RealOptimizerBackend::new(),
        ).expect("unwarranted resonant model keeps a flagged identity rather than an empty-handed failure");
        assert!(result.filters.is_empty());
        assert!(result.loss.is_finite());
        assert!(
            result
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.status.contains("measurement resolution"))
        );
        assert!(
            result
                .optimizer_evidence
                .iter()
                .all(|evidence| !evidence.selected_for_output && !evidence.converged)
        );
    }

    struct ExactPeakCuts;
    impl OptimizerBackend for ExactPeakCuts {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            for (index, parameters) in x.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                parameters.copy_from_slice(&[
                    [60.0_f64, 400.0, 1500.0][index].log10(),
                    2.0,
                    if index < 2 { -1.0 } else { 0.0 },
                ]);
            }
            assert_eq!(params.peq_model, PeqModel::Pk);
            Ok((
                "exact captured peak cuts".into(),
                autoeq_optim::optim::compute_base_fitness(x, &objective),
            ))
        }
        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: autoeq_optim::optim::OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower, upper, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.optimize_filters(x, lower, upper, objective, params)
        }
    }

    #[test]
    fn adaptive_variance_noise_stops_extra_fit_but_keeps_clean_capture_benefit() {
        let mut curve = noise_curve(20.0, 256);
        // Independent per-seat level centering changes the target reference.
        // Four-dB peaks leave useful residual for each one-dB backend cut.
        let cuts = [60.0_f64.log10(), 2.0, -4.0, 400.0_f64.log10(), 2.0, -4.0];
        curve.spl = 80.0 - autoeq_optim::x2peq::x2spl(&curve.freq, &cuts, 48_000.0, PeqModel::Pk);
        curve.coherence = Some(Array1::from_elem(curve.freq.len(), 0.99));
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            ..Default::default()
        };
        let multi = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::VariancePenalized,
            variance_lambda: 2.0,
            ..Default::default()
        };
        let mut counts = Vec::new();
        let mut details = Vec::new();
        for snr in [20.0, 100.0] {
            curve.noise_floor_db = Some(&curve.spl - snr);
            let (objective, params, effective, normalization) =
                prepare_multi_measurement_objective_recorded(
                    &[curve.clone(), curve.clone()],
                    &config,
                    &multi,
                    None,
                    48_000.0,
                )
                .unwrap();
            let context = OptimizationPassContext {
                objective_data: &objective,
                args_template: &params,
                peq_model: params.peq_model,
                sample_rate: 48_000.0,
                normalization: OptimizationPassNormalization::Multi(&normalization),
            };
            let selection =
                adaptive_filter_search(&context, &effective, None, &ExactPeakCuts, None).unwrap();
            counts.push(selection.filters.len());
            details.push((snr, selection.loss, selection.optimizer_evidence));
        }
        assert_eq!(
            counts,
            [1, 2],
            "variance-aware stopping must keep qualified clean-capture benefit: {details:?}"
        );
    }

    #[test]
    fn adaptive_noise_floor_stops_extra_peak_fit_below_capture_noise() {
        let mut curve = noise_curve(20.0, 256);
        let cuts = [60.0_f64.log10(), 2.0, -1.0, 400.0_f64.log10(), 2.0, -1.0];
        curve.spl = 80.0 - autoeq_optim::x2peq::x2spl(&curve.freq, &cuts, 48_000.0, PeqModel::Pk);
        curve.noise_floor_db = Some(&curve.spl - 20.0);
        curve.coherence = Some(Array1::from_elem(curve.freq.len(), 0.99));
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            ..Default::default()
        };
        let noisy = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            Some(80.0),
            None,
            None,
            &ExactPeakCuts,
        )
        .unwrap();
        curve.noise_floor_db = Some(&curve.spl - 100.0);
        let clean = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            Some(80.0),
            None,
            None,
            &ExactPeakCuts,
        )
        .unwrap();
        assert_eq!(noisy.filters.len(), 1);
        assert_eq!(
            clean.filters.len(),
            2,
            "clean loss={} noisy loss={} evidence={:?}",
            clean.loss,
            noisy.loss,
            clean.optimizer_evidence
        );
        assert!(noisy.loss > clean.loss + config.min_filter_improvement);
    }
}

#[cfg(test)]
pub(super) mod pruning_workflow_tests {
    use super::super::*;
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
    use math_audio_iir_fir::BiquadFilterType;
    use ndarray::Array1;

    struct MicroFilters;

    impl OptimizerBackend for MicroFilters {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            let peq: Vec<_> = [40.0, 120.0]
                .into_iter()
                .take(params.num_filters)
                .map(|frequency| {
                    (
                        1.0,
                        Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 1.0, -0.1),
                    )
                })
                .collect();
            x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
            assert!(
                x.iter()
                    .zip(_lower)
                    .zip(_upper)
                    .all(|((&value, &lo), &hi)| value >= lo && value <= hi)
            );
            Ok((
                String::from("converged"),
                autoeq_optim::optim::compute_base_fitness(x, &objective),
            ))
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower, upper, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.optimize_filters(x, lower, upper, objective, params)
        }
    }

    fn curves() -> Vec<Curve> {
        let frequencies = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 101);
        [0.0, 3.0]
            .into_iter()
            .map(|seat_offset| Curve {
                freq: frequencies.clone(),
                spl: frequencies.mapv(|frequency| {
                    seat_offset + 0.5 * (-((frequency / 80.0).log2() / 0.7).powi(2)).exp()
                }),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn routed_training_preparation_preserves_target_loss_and_controls() {
        let mut curves = curves();
        curves.truncate(1);
        let frequencies = curves[0].freq.clone();
        let target = Curve {
            freq: frequencies.clone(),
            spl: frequencies.mapv(|frequency| 2.5 * (frequency / 1000.0).log10()),
            ..Default::default()
        };
        let resources = EqResources {
            target: Some(super::super::super::resources::PreparedEqTarget::Curve(
                Box::new(target),
            )),
            ..Default::default()
        };
        let mut optimizer = config(1, true);
        optimizer.loss_type = String::from("flat");
        optimizer.asymmetric_loss = true;
        optimizer.psychoacoustic = true;
        optimizer.audibility_deadband = Some(roomeq_model::AudibilityDeadbandConfig::default());
        optimizer.smoothness_penalty = Some(
            serde_json::from_value(serde_json::json!({
                "tv2_weight": 0.001,
                "schroeder_hz": 200.0,
                "modal_weight_scale": 0.1,
                "exponent": 1.0
            }))
            .unwrap(),
        );

        let (prepared, params, _, _) = prepare_multi_measurement_objective_recorded(
            &curves,
            &optimizer,
            &MultiMeasurementConfig::default(),
            Some(&resources),
            48_000.0,
        )
        .unwrap();
        let seat = &prepared.multi_objective.as_ref().unwrap().objectives[0];

        let mut without_psychoacoustics = optimizer.clone();
        without_psychoacoustics.psychoacoustic = false;
        let (unprocessed, _, _, _) = prepare_multi_measurement_objective_recorded(
            &curves,
            &without_psychoacoustics,
            &MultiMeasurementConfig::default(),
            Some(&resources),
            48_000.0,
        )
        .unwrap();
        let unprocessed_seat = &unprocessed.multi_objective.as_ref().unwrap().objectives[0];
        let preprocessing_delta = (&*seat.deviation - &*unprocessed_seat.deviation)
            .mapv(|value| value.powi(2))
            .sum()
            .sqrt();

        assert_eq!(seat.loss_type, LossType::SpeakerFlatAsymmetric);
        assert!(seat.target.iter().any(|value| value.abs() > 0.1));
        assert!(preprocessing_delta > 1e-3);
        assert!(seat.audibility_deadband.is_some());
        assert_eq!(seat.smooth, params.smooth);
        assert_eq!(seat.smooth_n, params.smooth_n);
        let configured_penalty = seat.smoothness_penalty.as_ref().unwrap();
        assert_eq!(configured_penalty.tv2_weight, 0.001);
        assert_eq!(configured_penalty.schroeder_hz, Some(200.0));
        assert_eq!(configured_penalty.modal_weight_scale, 0.1);
        assert_eq!(configured_penalty.exponent, 1.0);
    }

    fn config(measurement_count: usize, report_only: bool) -> OptimizerConfig {
        let ids: Vec<_> = (0..measurement_count)
            .map(|index| format!("seat-{index}"))
            .collect();
        let evaluation = serde_json::from_value(serde_json::json!({
            "version": "spectral-v1",
            "measurement_ids": ids,
            "programmes": [
                {"id": "flat", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]},
                {"id": "music", "frequencies_hz": [20, 20000], "spectrum_db": [0, -9]}
            ],
            "listening_levels_phon": [55, 85]
        }))
        .unwrap();
        OptimizerConfig {
            algorithm: String::from("autoeq:de"),
            num_filters: 2,
            max_iter: 25,
            refine: false,
            min_filter_improvement: 0.0,
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only,
                allow_enforcement_with_experimental_proxy: !report_only,
                ..Default::default()
            }),
            pruning_budget: Some(roomeq_model::PruningBudget {
                aggregation: roomeq_model::BudgetAggregation::Max,
                evaluation: Some(evaluation),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_native_optimizer_entry_matrix() {
        let curves = curves();
        // The third row deliberately gives seat 1 zero optimizer weight. It must
        // still appear in every pruning assessment, independently of scalarization.
        let strategies = [
            None,
            Some(MultiMeasurementStrategy::Average),
            Some(MultiMeasurementStrategy::WeightedSum),
        ];
        for strategy in strategies {
            let count = if strategy.is_some() { 2 } else { 1 };
            let mut reference = None;
            for report_only in [true, false] {
                let config = config(count, report_only);
                let result = if let Some(strategy) = strategy {
                    optimize_channel_eq_multi_inner(
                        &curves,
                        &config,
                        &MultiMeasurementConfig {
                            strategy,
                            weights: Some(vec![1.0, 0.0]),
                            ..Default::default()
                        },
                        None,
                        48000.0,
                        None,
                        &MicroFilters,
                    )
                    .unwrap()
                } else {
                    optimize_channel_eq_inner(
                        &curves[0],
                        &config,
                        None,
                        48000.0,
                        Some(0.0),
                        None,
                        None,
                        &MicroFilters,
                    )
                    .unwrap()
                };
                assert_eq!(result.audibility_veto.len(), 2);
                assert_eq!(
                    result.filters.len(),
                    if report_only { 2 } else { 0 },
                    "{strategy:?}: {:?}",
                    result.audibility_veto
                );
                let ids = config
                    .pruning_budget
                    .as_ref()
                    .unwrap()
                    .evaluation
                    .as_ref()
                    .unwrap()
                    .condition_ids()
                    .unwrap();
                for verdict in &result.audibility_veto {
                    for id in &ids {
                        assert!(
                            verdict.acceptance.reason.contains(id),
                            "missing {id} in {:?}",
                            verdict.acceptance
                        );
                        assert!(verdict.acceptance.provenance.calibration.contains(id));
                    }
                    assert_eq!(verdict.enforced, !report_only);
                    assert_eq!(
                        verdict.acceptance.confidence,
                        roomeq_model::AssessmentConfidence::Low
                    );
                }
                let summary = result.veto_adjudication.unwrap();
                if report_only {
                    reference = Some(summary.f0_reference_id);
                } else {
                    assert_eq!(reference.as_ref(), Some(&summary.f0_reference_id));
                }
                assert!(result.loss.is_finite());
            }
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_native_optimizer_retains_unresolved_seat() {
        let curves = curves();
        let config = config(2, false);
        let result = optimize_channel_eq_inner(
            &curves[0],
            &config,
            None,
            48000.0,
            Some(0.0),
            None,
            None,
            &MicroFilters,
        )
        .unwrap();
        assert_eq!(result.filters.len(), 2);
        assert!(result.audibility_veto.iter().all(|verdict| {
            !verdict.enforced
                && verdict.acceptance.outcome == roomeq_model::ReportOutcome::InsufficientEvidence
        }));
        assert!(!result.veto_adjudication.unwrap().enforced);
    }
}

#[cfg(test)]
pub(super) mod processing_mode_tests {
    use super::super::*;
    use super::*;
    use ndarray::Array1;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::mixed_phase::MixedPhaseConfig;
    use roomeq_model::{FirConfig, ProcessingMode};

    fn make_simple_room_curve() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    fn make_room_curve_with_phase() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        // Add minimum phase (negative group delay = phase leading)
        let phase: Vec<f64> = freqs
            .iter()
            .map(|&f| -30.0 * (f / 1000.0).log10())
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: Some(Array1::from_vec(phase)),
            ..Default::default()
        }
    }

    #[derive(Default)]
    struct RefinementAdmissionBackend {
        refinement_calls: AtomicUsize,
    }

    impl OptimizerBackend for RefinementAdmissionBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower_bounds: &[f64],
            _upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            _params: &autoeq_optim::OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            Ok((
                String::from("test optimizer completed"),
                autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective),
            ))
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower_bounds: &[f64],
            upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            params: &autoeq_optim::OptimParams,
            mut callback: autoeq_optim::optim::OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower_bounds, upper_bounds, objective, params);
            if let Ok((_, loss)) = &result
                && matches!(
                    callback(1, *loss, None),
                    autoeq_optim::de::CallbackAction::Stop
                )
                && let Some(first_parameter) = x.first_mut()
            {
                // If emission validation runs before the stop check, this
                // invalid result will mask the requested cancellation.
                *first_parameter = f64::NAN;
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower_bounds: &[f64],
            upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            params: &autoeq_optim::OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.refinement_calls.fetch_add(1, Ordering::Relaxed);
            self.optimize_filters(x, lower_bounds, upper_bounds, objective, params)
        }
    }

    fn observer_test_config(num_filters: usize, min_filter_improvement: f64) -> OptimizerConfig {
        OptimizerConfig {
            algorithm: String::from("autoeq:de"),
            strategy: String::from("lshade"),
            num_filters,
            max_iter: 64,
            population: 8,
            seed: Some(7),
            refine: true,
            min_filter_improvement,
            psychoacoustic: false,
            ..OptimizerConfig::default()
        }
    }

    #[test]
    fn bootstrap_mask_uses_standard_deviation_not_confidence_interval_width() {
        let freq = ndarray::array![100.0, 1_000.0];
        let curve = |levels: ndarray::Array1<f64>| Curve {
            freq: freq.clone(),
            spl: levels,
            ..Curve::default()
        };
        let bootstrap = spatial_robustness::BootstrapBand {
            lower: curve(ndarray::array![-10.0, -10.0]),
            median: curve(ndarray::array![0.0, 0.0]),
            upper: curve(ndarray::array![10.0, 10.0]),
            per_bin_std: ndarray::array![0.0, 0.0],
        };
        let config = SpatialRobustnessConfig {
            transition_width_db: 0.0,
            ..SpatialRobustnessConfig::default()
        };

        let actual = bootstrap_uncertainty_depth(&freq, &bootstrap, &config);
        let expected =
            spatial_robustness::correction_depth_mask(&freq, &bootstrap.per_bin_std, &config);
        let obsolete_ci_width = &bootstrap.upper.spl - &bootstrap.lower.spl;
        let wrong = spatial_robustness::correction_depth_mask(&freq, &obsolete_ci_width, &config);

        assert_eq!(actual, expected);
        assert_ne!(actual, wrong);
        assert!(actual.iter().all(|depth| (*depth - 1.0).abs() <= 1e-12));
    }

    #[test]
    fn zero_filter_config_returns_identity_without_running_backend() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:cmaes".to_string(),
            num_filters: 0,
            refine: true,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_detailed(&curve, &config, None, 48_000.0).unwrap();

        assert!(result.filters.is_empty());
        assert!(result.optimizer_evidence.is_empty());
        assert!(result.loss.is_finite());
    }

    #[test]
    fn measurement_uncertainty_scales_optimizer_gain_bounds() {
        let config = OptimizerConfig {
            min_db: -12.0,
            max_db: 8.0,
            ..OptimizerConfig::default()
        };
        let quality =
            autoeq_optim::measurements::assess_measurement_quality(&make_simple_room_curve());
        assert_eq!(quality.correction_depth_scale, 0.75);

        let scaled = uncertainty_scaled_optimizer_config(&config, &quality);
        assert_eq!(scaled.min_db, -9.0);
        assert_eq!(scaled.max_db, 6.0);
    }

    /// Test LowLatency mode (IIR only) - default processing mode
    #[test]
    fn test_processing_mode_lowlatency_config() {
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::LowLatency);
    }

    /// Tilt stage fits a treble slope with the trailing high shelf.
    #[test]
    fn tilt_stage_fits_treble_slope_with_trailing_high_shelf() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        // Flat bass with a +6 dB treble shelf above 2 kHz against a flat target.
        let mut curve = make_simple_room_curve();
        curve.spl.fill(0.0);
        curve.spl += &Biquad::new(BiquadFilterType::Highshelf, 2000.0, 48000.0, 1.0, 6.0)
            .np_log_result(&curve.freq);
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 0,
            max_iter: 100,
            population: 12,
            seed: Some(7),
            parallel_threads: Some(1),
            min_freq: 20.0,
            max_freq: 20000.0,
            min_q: 0.5,
            max_q: 6.0,
            min_db: -12.0,
            max_db: 8.0,
            refine: false,
            psychoacoustic: false,
            tilt_stage: Some(roomeq_model::TiltStageConfig::default()),
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                elimination_loudness_delta_sones: 1e6,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let result = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48000.0,
            Some(0.0),
            None,
            None,
            &RealOptimizerBackend::new(),
        )
        .unwrap();

        // HS cuts the shelf; the LS may prune away when it optimizes near zero.
        let hs = result
            .filters
            .iter()
            .find(|f| f.filter_type == BiquadFilterType::Highshelf)
            .expect("tilt stage emits a high shelf");
        assert!(
            hs.db_gain < -3.0,
            "HS should cut the +6 dB treble shelf: {hs:?}"
        );
        for ls in result
            .filters
            .iter()
            .filter(|f| f.filter_type == BiquadFilterType::Lowshelf)
        {
            assert!(ls.db_gain.abs() < 2.0, "flat bass needs no LS tilt: {ls:?}");
        }
        // Corrected treble follows the flat target.
        let mut corrected = curve.spl.clone();
        for filter in &result.filters {
            corrected += &filter.np_log_result(&curve.freq);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for (value, freq) in corrected.iter().zip(curve.freq.iter()) {
            if *freq >= 4000.0 {
                sum += value.abs();
                count += 1;
            }
        }
        let treble_mean = sum / f64::from(count);
        assert!(
            treble_mean < 1.5,
            "corrected treble should hug the target, mean |err| = {treble_mean}"
        );
    }

    /// Test LowLatency mode produces valid IIR filters
    #[test]
    fn test_optimize_channel_eq_lowlatency() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 1000,
            population: 10,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(result.is_ok(), "LowLatency optimization should succeed");
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty(), "should produce IIR filters");
        assert!(loss.is_finite(), "loss should be finite, got {}", loss);
    }

    #[test]
    fn fixed_seed_realized_filter_is_invariant_across_materially_different_grids() {
        fn analytic_curve(freqs: Vec<f64>) -> Curve {
            let spl = freqs
                .iter()
                .map(|&frequency| {
                    let octaves = (frequency / 650.0).log2();
                    7.0 * (-0.5 * (octaves / 0.48).powi(2)).exp()
                })
                .collect::<Vec<_>>();
            Curve {
                freq: Array1::from_vec(freqs),
                spl: Array1::from_vec(spl),
                phase: None,
                ..Default::default()
            }
        }

        fn log_grid(count: usize) -> Vec<f64> {
            let lo = 20.0_f64.ln();
            let span = 20_000.0_f64.ln() - lo;
            (0..count)
                .map(|index| (lo + span * index as f64 / (count - 1) as f64).exp())
                .collect()
        }

        let linear_grid = (0..480)
            .map(|index| 20.0 + (20_000.0 - 20.0) * index as f64 / 479.0)
            .collect::<Vec<_>>();
        let warped_log_grid = {
            let lo = 20.0_f64.ln();
            let span = 20_000.0_f64.ln() - lo;
            (0..333)
                .map(|index| {
                    let unit = index as f64 / 332.0;
                    (lo + span * unit.powi(2)).exp()
                })
                .collect::<Vec<_>>()
        };
        let curves = [
            analytic_curve(linear_grid),
            analytic_curve(log_grid(121)),
            analytic_curve(log_grid(901)),
            analytic_curve(warped_log_grid),
        ];
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 1,
            min_freq: 30.0,
            max_freq: 10_000.0,
            max_iter: 2_500,
            population: 20,
            seed: Some(20_260_822),
            parallel_threads: Some(1),
            refine: false,
            ..OptimizerConfig::default()
        };
        let reference_grid = Array1::from_vec(log_grid(401));
        let realized_responses = curves
            .iter()
            .map(|curve| {
                let (filters, loss) = optimize_channel_eq(curve, &config, None, 48_000.0)
                    .expect("fixed-seed optimization should succeed on every valid grid");
                assert_eq!(filters.len(), 1, "the broad analytic peak needs one filter");
                assert!(loss.is_finite());
                autoeq_core::response::compute_peq_complex_response(
                    &filters,
                    &reference_grid,
                    48_000.0,
                )
                .into_iter()
                .map(|value| 20.0 * value.norm().log10())
                .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let reference = &realized_responses[0];
        for (grid_index, response) in realized_responses.iter().enumerate().skip(1) {
            let differences = reference
                .iter()
                .zip(response)
                .map(|(left, right)| left - right)
                .collect::<Vec<_>>();
            let max_abs_db = differences
                .iter()
                .map(|difference| difference.abs())
                .fold(0.0_f64, f64::max);
            let rms_db = (differences
                .iter()
                .map(|difference| difference * difference)
                .sum::<f64>()
                / differences.len() as f64)
                .sqrt();
            assert!(
                max_abs_db <= 0.25 && rms_db <= 0.05,
                "grid {grid_index} changed the realized filter response: max={max_abs_db:.4} dB, rms={rms_db:.4} dB"
            );
        }
    }

    /// Test optimize_channel_eq_with_callback invokes callback
    #[test]
    fn test_optimize_channel_eq_with_callback_invoked() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let callback_called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_called_clone = std::sync::Arc::clone(&callback_called);
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(move |_iter: usize, _loss: f64, _epa: Option<f64>| {
                callback_called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                autoeq_optim::de::CallbackAction::Continue
            });

        let result = optimize_channel_eq_with_callback(&curve, &config, None, 48000.0, callback);
        assert!(
            result.is_ok(),
            "optimization with callback should succeed: {:?}",
            result.err()
        );
        assert!(
            callback_called.load(std::sync::atomic::Ordering::SeqCst),
            "callback should have been invoked"
        );
    }

    #[test]
    fn observer_stop_prevents_single_pass_and_adaptive_refinement_admission() {
        let curve = make_simple_room_curve();
        for (num_filters, min_filter_improvement) in [(1, 0.0), (2, 1e-6)] {
            let config = observer_test_config(num_filters, min_filter_improvement);
            let backend = RefinementAdmissionBackend::default();
            let callback: autoeq_optim::optim::OptimProgressCallback =
                Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop);

            let error = optimize_channel_eq_inner(
                &curve,
                &config,
                None,
                48_000.0,
                None,
                None,
                Some(callback),
                &backend,
            )
            .expect_err("a stopped optimizer must not return a publishable result");

            assert!(
                error
                    .downcast_ref::<super::super::OptimizerStopped>()
                    .is_some(),
                "expected typed observer stop before candidate validation, got {error}"
            );
            assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn observer_stop_prevents_multi_measurement_refinement_admission() {
        let curve = make_simple_room_curve();
        let config = observer_test_config(2, 0.0);
        let backend = RefinementAdmissionBackend::default();
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop);

        let error = optimize_channel_eq_multi_inner(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
            Some(callback),
            &backend,
        )
        .expect_err("a stopped multi-measurement run must not return a result");

        assert!(
            error.downcast_ref::<OptimizerStopped>().is_some(),
            "expected typed observer stop before candidate validation, got {error}"
        );
        assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn observer_continue_preserves_refinement_path() {
        let curve = make_simple_room_curve();
        let config = observer_test_config(1, 0.0);
        let backend = RefinementAdmissionBackend::default();
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Continue);

        let result = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            None,
            None,
            Some(callback),
            &backend,
        )
        .expect("continue should retain the existing global/refinement flow");

        assert!(result.loss.is_finite());
        assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 1);
    }

    /// Test PhaseLinear mode configuration
    #[test]
    fn test_processing_mode_phaselinear_config() {
        let fir_config = FirConfig {
            placement: Default::default(),
            taps: 4096,
            phase: "kirkeby".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 0.167,
            pre_ringing: None,
            max_boost_db: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::PhaseLinear,
            fir: Some(fir_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::PhaseLinear);
        assert!(config.fir.is_some());
    }

    /// Test Hybrid mode configuration
    #[test]
    fn test_processing_mode_hybrid_config() {
        let fir_config = FirConfig {
            placement: Default::default(),
            taps: 4096,
            phase: "kirkeby".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 0.167,
            pre_ringing: None,
            max_boost_db: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::Hybrid,
            fir: Some(fir_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::Hybrid);
    }

    /// Test MixedPhase mode configuration
    #[test]
    fn test_processing_mode_mixedphase_config() {
        use roomeq_model::MixedPhaseSerdeConfig;
        let mixed_phase_config = MixedPhaseSerdeConfig {
            max_fir_length_ms: 10.0,
            pre_ringing_threshold_db: -30.0,
            min_spatial_depth: 0.5,
            phase_smoothing_octaves: 1.0 / 6.0,
            assessment: Default::default(),
            max_correction_latency_ms: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::MixedPhase,
            mixed_phase: Some(mixed_phase_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::MixedPhase);
        assert!(config.mixed_phase.is_some());
    }

    /// Test MixedPhase mode requires phase data
    #[test]
    fn test_mixedphase_requires_phase_data() {
        let curve_without_phase = make_simple_room_curve();
        assert!(curve_without_phase.phase.is_none());

        // MixedPhaseConfig should be used but decompose_phase will fail without phase
        let config = MixedPhaseConfig::default();
        let result = crate::mixed_phase::decompose_phase(&curve_without_phase, &config);
        assert!(result.is_err(), "MixedPhase should fail without phase data");
    }

    /// Test MixedPhase mode with phase data succeeds
    #[test]
    fn test_mixedphase_with_phase_data() {
        let curve_with_phase = make_room_curve_with_phase();
        assert!(curve_with_phase.phase.is_some());

        let config = MixedPhaseConfig::default();
        let result = crate::mixed_phase::decompose_phase(&curve_with_phase, &config);
        assert!(
            result.is_ok(),
            "MixedPhase should succeed with phase data: {:?}",
            result.err()
        );
    }

    /// Test that ProcessingMode enum has expected variants
    #[test]
    fn test_processing_mode_variants() {
        // Verify all variants exist and can be compared
        let modes = [
            ProcessingMode::LowLatency,
            ProcessingMode::PhaseLinear,
            ProcessingMode::Hybrid,
            ProcessingMode::MixedPhase,
        ];

        // Verify each variant is different from others
        assert_ne!(modes[0], modes[1]);
        assert_ne!(modes[0], modes[2]);
        assert_ne!(modes[0], modes[3]);
        assert_ne!(modes[1], modes[2]);
        assert_ne!(modes[1], modes[3]);
        assert_ne!(modes[2], modes[3]);
    }
}

#[cfg(test)]
pub(super) mod multi_eq_tests {
    use super::super::*;
    use super::*;
    use autoeq_optim::optim::{MockOptimizerBackend, OptimizerConfidence, OptimizerTermination};
    use ndarray::Array1;

    fn make_simple_room_curve() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    #[test]
    fn multi_measurement_objective_carries_measured_mode_evidence() {
        let n = 257;
        let log_min = 20.0_f64.ln();
        let log_max = 2_000.0_f64.ln();
        let freq =
            Array1::from_iter((0..n).map(|index| {
                (log_min + (log_max - log_min) * index as f64 / (n - 1) as f64).exp()
            }));
        let spl = freq
            .mapv(|frequency| 8.0 * (-((frequency.log2() - 80.0_f64.log2()) / 0.12).powi(2)).exp());
        let curve = Curve {
            freq,
            spl,
            phase: None,
            ..Default::default()
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2_000.0,
            decomposed_correction: Some(roomeq_model::DecomposedCorrectionSerdeConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("multi-measurement objective");
        assert!(
            objective
                .mode_proximity_evidence
                .iter()
                .any(|mode| (mode.frequency_hz - 80.0).abs() < 8.0
                    && mode.q > 3.0
                    && mode.prominence_db >= 3.0),
            "expected measured modal evidence, got {:?}",
            objective.mode_proximity_evidence
        );
    }

    #[test]
    fn multi_measurement_objective_resamples_mismatched_grids_to_common_span() {
        let first = make_simple_room_curve();
        let second_freq = Array1::<f64>::linspace(30.0, 18_000.0, 73);
        let second = Curve {
            spl: second_freq.mapv(|frequency| {
                2.0 * (-((frequency.log2() - 120.0_f64.log2()) / 0.4).powi(2)).exp()
            }),
            freq: second_freq,
            phase: None,
            ..Default::default()
        };
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[first, second],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("mismatched measured grids should be explicitly aligned");
        let objectives = &objective
            .multi_objective
            .as_ref()
            .expect("multi objective")
            .objectives;
        assert_eq!(objectives.len(), 2);
        assert_eq!(objectives[0].freqs.as_ref(), objectives[1].freqs.as_ref());
        assert!(objectives[0].freqs[0] >= 30.0);
        assert!(objectives[0].freqs[objectives[0].freqs.len() - 1] <= 18_000.0);
    }

    #[test]
    fn multi_measurement_preparation_preserves_headphone_flat_loss() {
        let config = OptimizerConfig {
            loss_type: "headphone_flat".to_string(),
            min_freq: 20.0,
            max_freq: 20_000.0,
            ..OptimizerConfig::default()
        };
        let (objective, params, _) = prepare_multi_measurement_objective(
            &[make_simple_room_curve()],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("headphone flat objective should prepare");

        assert_eq!(params.loss, LossType::HeadphoneFlat);
        let multi = objective.multi_objective.as_ref().expect("multi objective");
        assert_eq!(multi.objectives.len(), 1);
        assert!(
            multi
                .objectives
                .iter()
                .all(|measurement| measurement.loss_type == LossType::HeadphoneFlat)
        );
        let responses: Vec<_> = multi
            .objectives
            .iter()
            .map(|measurement| Array1::zeros(measurement.freqs.len()))
            .collect();
        assert!(matches!(
            autoeq_optim::optim::compute_response_fitness(&responses, &objective),
            Some(fitness) if fitness.is_finite()
        ));
    }

    #[test]
    fn shared_veto_postpass_keeps_multi_measurement_report_only_results() {
        let curve = make_simple_room_curve();
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .unwrap();
        let config = OptimizerConfig {
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only: true,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let filter = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            0.1,
        );
        let (kept, _, verdicts, summary) =
            apply_veto_postpass_for_objective(vec![filter], 1.0, &objective, &config, &[]);
        assert_eq!(kept.len(), 1, "report-only must not remove filters");
        assert_eq!(verdicts.len(), 1);
        assert_eq!(
            verdicts[0].acceptance.outcome,
            roomeq_model::ReportOutcome::CandidateRemoval
        );
        assert!(!verdicts[0].enforced);
        assert!(summary.is_some_and(|summary| !summary.enforced));
    }

    #[test]
    fn shared_veto_postpass_enforces_authorized_multi_measurement_results() {
        let curve = make_simple_room_curve();
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .unwrap();
        let config = OptimizerConfig {
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only: false,
                allow_enforcement_with_experimental_proxy: true,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let filter = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            0.1,
        );
        let (kept, _, verdicts, summary) =
            apply_veto_postpass_for_objective(vec![filter], 1.0, &objective, &config, &[]);
        assert!(
            kept.is_empty(),
            "authorized veto should remove the sub-JND filter"
        );
        assert_eq!(verdicts.len(), 1);
        assert!(verdicts[0].enforced);
        assert!(summary.is_some_and(|summary| summary.enforced));
    }

    #[test]
    fn multi_eq_detailed_reports_ok_non_convergence_as_low_confidence() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            num_filters: 1,
            max_iter: 25,
            refine: false,
            ..OptimizerConfig::default()
        };
        let backend = MockOptimizerBackend::ok(
            "not converged: maximum evaluation budget reached (nfev=25)",
            1.5,
        );

        let result = optimize_channel_eq_multi_inner(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
            None,
            &backend,
        )
        .expect("a finite in-bounds best-effort result remains reportable");

        assert_eq!(result.optimizer_evidence.len(), 1);
        let evidence = &result.optimizer_evidence[0];
        assert_eq!(evidence.termination, OptimizerTermination::EvaluationLimit);
        assert_eq!(evidence.confidence, OptimizerConfidence::Low);
        assert!(!evidence.converged);
        assert!(evidence.best_effort);
        assert_eq!(evidence.evaluation_count, Some(25));
    }

    #[test]
    fn reusable_multi_objective_retains_rate_weights_and_bootstrap_population() {
        let first = make_simple_room_curve();
        let mut second = first.clone();
        second.spl = second.spl.mapv(|value| 0.5 * value + 3.0);
        let config = OptimizerConfig {
            psychoacoustic: false,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let weighted = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                weights: Some(vec![9.0, 1.0]),
                ..MultiMeasurementConfig::default()
            };
            let (objective, params, _) = prepare_multi_measurement_objective(
                &[first.clone(), second.clone()],
                &config,
                &weighted,
                None,
                rate,
            )
            .unwrap();
            let multi = objective.multi_objective.as_ref().unwrap();
            assert_eq!(multi.weights, vec![0.9, 0.1]);
            assert_eq!(multi.objectives.len(), 2);
            assert!(multi.objectives.iter().all(|seat| seat.srate == rate));
            assert_eq!(params.sample_rate, rate);
            let responses: Vec<_> = multi
                .objectives
                .iter()
                .map(|seat| Array1::zeros(seat.freqs.len()))
                .collect();
            assert!(
                autoeq_optim::optim::compute_response_fitness(&responses, &objective)
                    .unwrap()
                    .is_finite()
            );

            let bootstrap = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::MinimaxUncertainty,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 7,
                    seed: 19,
                    scalarisation: roomeq_model::BootstrapScalarisation::Cvar,
                    cvar_alpha: 0.3,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (prepared, _, _, normalization) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), second.clone()],
                &config,
                &bootstrap,
                None,
                rate,
            )
            .unwrap();
            let bank = prepared.multi_objective.as_ref().unwrap();
            assert_eq!(
                normalization.population,
                roomeq_model::NormalizationPopulation::BootstrapResamples
            );
            assert_eq!(normalization.objectives.len(), bank.objectives.len());
            assert!(
                normalization
                    .objectives
                    .iter()
                    .all(|record| record.applied_gain_db.is_finite())
            );
            assert_eq!(
                bank.objectives.len(),
                7,
                "FIR must see bootstrap bank, not two original seats"
            );
            assert_eq!(bank.uncertainty_cvar_alpha, Some(0.3));
            let (repeated, _, _) = prepare_multi_measurement_objective(
                &[first.clone(), second.clone()],
                &config,
                &bootstrap,
                None,
                rate,
            )
            .unwrap();
            for (a, b) in bank
                .objectives
                .iter()
                .zip(&repeated.multi_objective.as_ref().unwrap().objectives)
            {
                assert_eq!(
                    a.deviation, b.deviation,
                    "same bootstrap seed must preserve the objective bank"
                );
            }
        }
    }

    #[test]
    fn optimize_channel_eq_multi_aligns_mismatched_measurement_grids() {
        let first = make_simple_room_curve();
        let mut second = first.clone();
        second.freq[10] *= 1.001;
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            num_filters: 1,
            max_iter: 100,
            population: 4,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi_detailed(
            &[first, second],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("mismatched measured grids should be aligned before optimization");

        assert!(result.loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_basic() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi optimization should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_with_auto_optimizer_runs() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();
        let auto_context = crate::eq::MultiEqAutoOptimizerContext::sub_channel();

        let result = optimize_channel_eq_multi_with_auto_optimizer(
            &[curve1, curve2],
            &config,
            &multi_config,
            None,
            48000.0,
            auto_context,
        );
        assert!(
            result.is_ok(),
            "multi optimization with auto optimizer should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_spatial_robustness() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::SpatialRobustness,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "spatial robustness should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_weighted_sum() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.5);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights: Some(vec![1.0, 2.0]),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "weighted sum should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_minimax() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 3.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Minimax,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(result.is_ok(), "minimax should succeed: {:?}", result.err());
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_variance_penalized() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.5);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::VariancePenalized,
            variance_lambda: 2.0,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "variance penalized should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_empty_curves_returns_error() {
        let config = OptimizerConfig::default();
        let multi_config = MultiMeasurementConfig::default();
        let err = optimize_channel_eq_multi(&[], &config, &multi_config, None, 48000.0)
            .expect_err("empty measurement sets must fail closed");

        assert_eq!(err.to_string(), "no_measurements");
    }

    #[test]
    fn test_optimize_channel_eq_multi_with_callback() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let callback_called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_called_clone = std::sync::Arc::clone(&callback_called);
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(move |_iter: usize, _loss: f64, _epa: Option<f64>| {
                callback_called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                autoeq_optim::de::CallbackAction::Continue
            });

        let result = optimize_channel_eq_multi_with_callback(
            &[curve1, curve2],
            &config,
            &multi_config,
            None,
            48000.0,
            callback,
        );
        assert!(
            result.is_ok(),
            "multi with callback should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_minimax_uncertainty() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::MinimaxUncertainty,
            bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                num_resamples: 4,
                alpha: 0.05,
                seed: 1,
                scalarisation: roomeq_model::BootstrapScalarisation::WorstCase,
                cvar_alpha: 0.25,
                ..roomeq_model::BootstrapUncertaintyConfig::default()
            }),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "minimax uncertainty should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    /// Regression fixture for the Phase A audibility veto: gain bounds of
    /// ±0.5 dB force every emitted filter below the 1 dB JND floor, so the
    /// optimizer's emission is inaudible micro-filters by construction and
    /// the veto must drop them with reason codes when enforced.
    #[test]
    fn veto_drops_previously_emitted_inaudible_filters() {
        use roomeq_model::FilterAudibilityConfig;
        use roomeq_model::{VetoDecision, VetoReason};
        let curve = make_simple_room_curve();
        let run = |report_only: Option<bool>| {
            optimize_channel_eq_detailed(
                &curve,
                &OptimizerConfig {
                    algorithm: "autoeq:de".to_string(),
                    strategy: "lshade".to_string(),
                    num_filters: 2,
                    max_iter: 2000,
                    population: 10,
                    seed: Some(7),
                    min_filter_improvement: 0.0,
                    min_db: -0.5,
                    max_db: 0.5,
                    filter_audibility: report_only.map(|report_only| FilterAudibilityConfig {
                        report_only,
                        // The enforced case below explicitly acknowledges the
                        // experimental proxy (F12); without it enforcement
                        // stays advisory.
                        allow_enforcement_with_experimental_proxy: !report_only,
                        ..FilterAudibilityConfig::default()
                    }),
                    ..OptimizerConfig::default()
                },
                None,
                48000.0,
            )
            .unwrap()
        };

        // Baseline ("previously"): without the veto the micro-filters ship.
        let baseline = run(None);
        assert!(
            !baseline.filters.is_empty(),
            "fixture must emit filters to veto, got none"
        );
        assert!(baseline.audibility_veto.is_empty());
        for filter in &baseline.filters {
            let peak = filter
                .np_log_result(&curve.freq)
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            assert!(
                peak < 1.0,
                "fixture premise broken: emitted an audible filter (peak {peak:.2} dB)"
            );
        }

        // Report-only: verdicts recorded, nothing removed.
        let reported = run(Some(true));
        assert_eq!(reported.filters.len(), baseline.filters.len());
        assert_eq!(reported.audibility_veto.len(), baseline.filters.len());
        for verdict in &reported.audibility_veto {
            assert_eq!(verdict.decision, VetoDecision::Remove);
            assert_eq!(verdict.reason, VetoReason::SubJnd);
            assert!(!verdict.enforced);
        }

        // Enforced: the previously emitted filters drop with reason codes.
        let enforced = run(Some(false));
        assert!(
            enforced.filters.is_empty(),
            "inaudible emission must drop, kept {}: {:?}",
            enforced.filters.len(),
            enforced.audibility_veto
        );
        assert_eq!(enforced.audibility_veto.len(), baseline.filters.len());
        for verdict in &enforced.audibility_veto {
            assert_eq!(verdict.decision, VetoDecision::Remove);
            assert_eq!(verdict.reason, VetoReason::SubJnd);
            assert!(verdict.enforced);
        }
        assert!(enforced.loss.is_finite());
    }

    /// The adaptive path records veto verdicts end to end (report-only).
    #[test]
    fn qa_roomeq_pruning_conditions_adaptive_report_only_preserves_full_chain() {
        use autoeq_optim::OptimParams;
        use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
        use math_audio_iir_fir::BiquadFilterType;

        struct PresetPeaks;
        impl OptimizerBackend for PresetPeaks {
            fn optimize_filters(
                &self,
                x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                objective: ObjectiveData,
                params: &OptimParams,
            ) -> Result<(String, f64), (String, f64)> {
                let peq: Vec<_> = [40.0, 120.0, 800.0]
                    .into_iter()
                    .take(params.num_filters)
                    .map(|frequency| {
                        (
                            1.0,
                            Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 2.0, -3.0),
                        )
                    })
                    .collect();
                x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
                assert!(
                    x.iter()
                        .zip(_lower)
                        .zip(_upper)
                        .all(|((&v, &lo), &hi)| v >= lo && v <= hi),
                    "preset outside bounds: x={x:?}, lower={_lower:?}, upper={_upper:?}"
                );
                Ok((
                    String::from("converged"),
                    autoeq_optim::optim::compute_base_fitness(x, &objective),
                ))
            }

            fn optimize_filters_with_callback(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _callback: OptimProgressCallback,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture has no callback")
            }

            fn optimize_filters_with_algo_override(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _algorithm: Option<&str>,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture disables refinement")
            }
        }
        let mut curve = make_simple_room_curve();
        curve.spl.fill(0.0);
        for frequency in [40.0, 120.0, 800.0] {
            curve.spl += &Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 2.0, 3.0)
                .np_log_result(&curve.freq);
        }
        let run = |elimination_threshold| {
            optimize_channel_eq_inner(
                &curve,
                &OptimizerConfig {
                    algorithm: String::from("autoeq:de"),
                    strategy: String::from("lshade"),
                    num_filters: 3,
                    max_iter: 25,
                    refine: false,
                    psychoacoustic: false,
                    population: 10,
                    seed: Some(7),
                    min_filter_improvement: 1e-9,
                    min_db: -12.0,
                    max_db: 12.0,
                    elimination_threshold,
                    filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                        elimination_loudness_delta_sones: 1e6,
                        ..Default::default()
                    }),
                    ..OptimizerConfig::default()
                },
                None,
                48000.0,
                Some(0.0),
                None,
                None,
                &PresetPeaks,
            )
            .unwrap()
        };
        let full = run(0.0);
        assert!(
            full.filters.len() > 1,
            "fixture must exercise pre-postpass elimination: {:?}",
            full.optimizer_evidence
        );
        let reported = run(0.1);
        assert_eq!(reported.filters.len(), full.filters.len());
        for (actual, expected) in reported.filters.iter().zip(&full.filters) {
            assert_eq!(
                actual.np_log_result(&curve.freq),
                expected.np_log_result(&curve.freq)
            );
        }
        assert_eq!(reported.audibility_veto.len(), full.filters.len());
        assert!(
            reported
                .audibility_veto
                .iter()
                .all(|verdict| !verdict.enforced)
        );
        assert_eq!(
            reported.veto_adjudication.unwrap().f0_reference_id,
            full.veto_adjudication.unwrap().f0_reference_id
        );
    }

    #[test]
    fn roadmap_correction_hf_guard_return_preserves_bass_q() {
        use autoeq_optim::OptimParams;
        use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
        use math_audio_iir_fir::BiquadFilterType;

        // A deterministic backend isolates returned-candidate enforcement from
        // convergence. Both proposed filters intentionally have the same Q.
        struct TwoPeaks;
        impl OptimizerBackend for TwoPeaks {
            fn optimize_filters(
                &self,
                x: &mut [f64],
                lower: &[f64],
                upper: &[f64],
                objective: ObjectiveData,
                params: &OptimParams,
            ) -> Result<(String, f64), (String, f64)> {
                let peq: Vec<_> = [80.0, 4_000.0]
                    .into_iter()
                    .map(|frequency| {
                        (
                            1.0,
                            Biquad::new(
                                BiquadFilterType::Peak,
                                frequency,
                                params.sample_rate,
                                6.0,
                                -3.0,
                            ),
                        )
                    })
                    .collect();
                x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
                for ((value, low), high) in x.iter_mut().zip(lower).zip(upper) {
                    *value = value.clamp(*low, *high);
                }
                Ok((
                    "converged".into(),
                    autoeq_optim::optim::compute_base_fitness(x, &objective),
                ))
            }
            fn optimize_filters_with_callback(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _callback: OptimProgressCallback,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture has no callback")
            }
            fn optimize_filters_with_algo_override(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _algorithm: Option<&str>,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture disables refinement")
            }
        }
        for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
            for global_q in [8.0, 0.5] {
                let mut config = OptimizerConfig {
                    num_filters: 2,
                    max_freq: 8_000.0,
                    max_q: global_q,
                    // Isolate the HF policy with fine objective smoothing:
                    // the default half-octave width independently caps bass Q.
                    smooth_n: 48,
                    refine: false,
                    psychoacoustic: false,
                    min_filter_improvement: 0.0,
                    elimination_threshold: 0.0,
                    high_frequency_correction: Some(roomeq_model::HighFrequencyCorrectionConfig {
                        start_hz: 1_000.0,
                        max_q: 1.0,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                config.apply_high_frequency_correction_defaults(true);
                let mut curve = make_simple_room_curve();
                curve.spl.fill(0.0);
                for (frequency, q) in [(80.0, global_q.min(6.0)), (4_000.0, global_q.min(1.0))] {
                    curve.spl +=
                        &Biquad::new(BiquadFilterType::Peak, frequency, sample_rate, q, 3.0)
                            .np_log_result(&curve.freq);
                }
                let result = optimize_channel_eq_inner(
                    &curve,
                    &config,
                    None,
                    sample_rate,
                    Some(0.0),
                    None,
                    None,
                    &TwoPeaks,
                )
                .unwrap();
                assert_eq!(result.filters.len(), 2);
                for (frequency, expected_q) in
                    [(80.0, global_q.min(6.0)), (4_000.0, global_q.min(1.0))]
                {
                    let filter = result
                        .filters
                        .iter()
                        .find(|filter| (filter.freq - frequency).abs() < 1e-6)
                        .unwrap();
                    assert!(
                        (filter.q - expected_q).abs() < 1e-9,
                        "fs={sample_rate}, global={global_q}, filter={filter:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_adaptive_path_records_verdicts() {
        use roomeq_model::FilterAudibilityConfig;
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(7),
            min_filter_improvement: 1e-9,
            filter_audibility: Some(FilterAudibilityConfig::default()),
            ..OptimizerConfig::default()
        };
        let result = optimize_channel_eq_detailed(&curve, &config, None, 48000.0).unwrap();
        assert!(!result.filters.is_empty());
        // One verdict per evaluated (pre-removal) filter; report-only keeps all.
        assert_eq!(result.audibility_veto.len(), result.filters.len());
        // A removal nomination is allowed in advisory mode; it is not an
        // applied removal. Pin that distinction instead of assuming the
        // optimizer happens to emit only filters the heuristic wants to keep.
        assert!(result.audibility_veto.iter().all(|verdict| {
            verdict.acceptance.outcome != roomeq_model::ReportOutcome::AcceptedRemoval
                && verdict.acceptance.enforcement != roomeq_model::EnforcementState::Enforced
        }));
        assert!(
            result
                .audibility_veto
                .iter()
                .all(|verdict| !verdict.enforced),
            "report-only must not enforce"
        );
    }

    #[test]
    fn optimize_channel_eq_adaptive_filter_selection() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 4,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.001,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(
            result.is_ok(),
            "adaptive filter selection should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_with_target_curve() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let target = Curve {
            freq: curve1.freq.clone(),
            spl: Array1::zeros(curve1.freq.len()),
            phase: None,
            ..Default::default()
        };
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();
        let resources = EqResources {
            target: Some(resources::PreparedEqTarget::Curve(Box::new(target))),
            ..EqResources::default()
        };

        let result = optimize_channel_eq_multi(
            &[curve1, curve2],
            &config,
            &multi_config,
            Some(&resources),
            48000.0,
        );
        assert!(
            result.is_ok(),
            "multi with target curve should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_with_psychoacoustic() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            psychoacoustic: true,
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi with psychoacoustic should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_with_refine() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            refine: true,
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi with refine should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_spatial_robustness_with_bootstrap() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::SpatialRobustness,
            bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                num_resamples: 4,
                alpha: 0.05,
                seed: 1,
                scalarisation: roomeq_model::BootstrapScalarisation::Cvar,
                cvar_alpha: 0.25,
                ..roomeq_model::BootstrapUncertaintyConfig::default()
            }),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "spatial robustness with bootstrap should succeed: {:?}",
            result.err()
        );
    }

    use crate::analysis::rir_prototype::{
        DirectivityModel, DistanceWeightMode, RirPrototypeConfig,
    };

    #[test]
    fn optimize_channel_eq_multi_rir_prototype_runs() {
        let reference = make_simple_room_curve();
        let mut far = reference.clone();
        far.spl = far.spl.mapv(|s| s + 2.0);
        let mut off_axis = reference.clone();
        off_axis.spl = off_axis.spl.mapv(|s| s - 2.0);

        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Average,
            weights: None,
            variance_lambda: 1.0,
            spatial_robustness: None,
            bootstrap_uncertainty: None,
            rir_prototype: Some(RirPrototypeConfig {
                reference_position: [0.0, 0.0, 0.0],
                source_position: [0.0, 2.5, 0.0],
                microphone_positions: vec![[0.0, 0.0, 0.0], [0.5, 0.1, 0.0], [-0.5, 0.1, 0.0]],
                distance_mode: DistanceWeightMode::InverseSquare,
                directivity: DirectivityModel::Omnidirectional,
                frequency_dependent_directivity: false,
            }),
        };

        let config = OptimizerConfig {
            loss_type: "flat".to_string(),
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 500,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi(
            &[reference, far, off_axis],
            &config,
            &multi_config,
            None,
            48000.0,
        );

        assert!(result.is_ok(), "optimization failed: {:?}", result.err());
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite(), "loss should be finite, got {}", loss);
    }

    #[test]
    fn optimize_channel_eq_multi_rir_prototype_none_uses_plain_average_path() {
        let c1 = make_simple_room_curve();
        let mut c2 = c1.clone();
        c2.spl = c2.spl.mapv(|s| s + 1.5);

        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Average,
            weights: None,
            variance_lambda: 1.0,
            spatial_robustness: None,
            bootstrap_uncertainty: None,
            rir_prototype: None,
        };

        let config = OptimizerConfig {
            loss_type: "flat".to_string(),
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 500,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi(&[c1, c2], &config, &multi_config, None, 48000.0);

        assert!(
            result.is_ok(),
            "plain average path failed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }
}
