use super::adaptive::adaptive_filter_search;
use super::types::AdaptiveSelection;
use crate::PeqModel;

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
        assert!(
            seeds.len() >= 2,
            "expected k=1 and warm-started k=2 pass, got {} passes",
            seeds.len()
        );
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

}

#[cfg(test)]
pub(super) mod adaptive_noise_tests {
    use super::super::*;
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::ObjectiveData;
    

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

}

#[cfg(test)]
pub(super) mod pruning_workflow_tests {
    use super::super::*;
    
    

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
}

#[cfg(test)]
pub(super) mod processing_mode_tests {
    use super::super::*;
    
    use ndarray::Array1;
    use std::sync::atomic::{AtomicUsize, Ordering};

    
    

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

}

#[cfg(test)]
pub(super) mod multi_eq_tests {
    use super::super::*;
    
    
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

    

}
