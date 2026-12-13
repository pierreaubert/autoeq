pub(super) fn candidate_within_bounds(candidate: &[f64], lower: &[f64], upper: &[f64]) -> bool {
    !candidate.is_empty()
        && candidate.len() == lower.len()
        && candidate.len() == upper.len()
        && candidate
            .iter()
            .zip(lower.iter().zip(upper))
            .all(|(&value, (&minimum, &maximum))| {
                value.is_finite() && value >= minimum && value <= maximum
            })
}

/// Optimize multi-driver crossover configuration
///
/// This function orchestrates the complete driver optimization workflow:
/// 1. Sets up optimization objective data
/// 2. Computes parameter bounds
/// 3. Generates initial guess
/// 4. Runs optimization
/// 5. Extracts gains and crossover frequencies from results
///
/// # Arguments
/// * `drivers_data` - Driver measurements with crossover type
/// * `min_freq`, `max_freq` - Optimization frequency range (Hz)
/// * `sample_rate` - Sample rate for filter design (Hz)
/// * `algorithm` - Optimization algorithm (e.g., "autoeq:cobyla", "autoeq:de")
/// * `max_iter` - Maximum number of iterations/evaluations
/// * `min_db`, `max_db` - Per-driver gain bounds (dB)
///
/// # Returns
/// * `DriverOptimizationResult` containing optimal gains, crossover frequencies, and scores
///
/// # Example
/// ```ignore
/// let drivers_data = DriversLossData::new(measurements, CrossoverType::LinkwitzRiley4);
/// let result = optimize_drivers_crossover(
///     drivers_data,
///     100.0,    // min_freq
///     10000.0,  // max_freq
///     48000.0,  // sample_rate
///     "autoeq:cobyla",
///     5000,     // max_iter
///     -12.0,    // min_db
///     12.0,     // max_db
///     None,     // fixed_freqs
///     None,     // seed
/// )?;
/// log::info!("Gains: {:?}", result.gains);
/// log::info!("Crossover freqs: {:?}", result.crossover_freqs);
/// ```
pub(super) fn validate_workflow_sample_rate(
    sample_rate: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(format!("sample rate must be finite and positive, got {sample_rate}").into());
    }
    Ok(())
}

pub(super) fn with_driver_smoothness(
    mut params: crate::OptimParams,
    smoothness_penalty: Option<autoeq_optim::SmoothnessPenaltyConfig>,
) -> crate::OptimParams {
    params.smoothness_penalty = smoothness_penalty;
    params
}

/// Split one driver-optimization outcome into independent decisions.
///
/// * `converged` follows only [`crate::optim::OptimizerRunEvidence::converged`],
///   so a usable best-effort `Ok` after budget exhaustion reports `false`.
/// * `usable` follows only the nonregression guard: the candidate parameters
///   are kept when the post objective is finite and does not regress past
///   `pre_objective`, otherwise the caller rolls back to the initial vector.
/// * identity fallback (fixed crossover frequencies) is handled separately by
///   the caller and is unaffected by either flag.
#[cfg(test)]
pub(crate) fn classify_driver_outcome(
    evidence: &crate::optim::OptimizerRunEvidence,
    post_objective: f64,
    pre_objective: f64,
) -> (bool, bool) {
    let converged = evidence.converged;
    let usable = post_objective.is_finite() && post_objective <= pre_objective;
    (converged, usable)
}

#[cfg(test)]
pub(super) mod driver_smoothness_tests {
    use super::super::*;
    use super::*;

    #[test]
    fn driver_workflow_preserves_smoothness_configuration() {
        let penalty = autoeq_optim::SmoothnessPenaltyConfig {
            tv2_weight: 0.25,
            schroeder_hz: Some(180.0),
            modal_weight_scale: 0.2,
            exponent: 1.5,
        };
        let params = with_driver_smoothness(
            create_driver_optimization_args(
                20.0,
                20_000.0,
                48_000.0,
                "autoeq:de",
                100,
                20,
                -12.0,
                12.0,
                Some(7),
            ),
            Some(penalty.clone()),
        );
        let actual = params.smoothness_penalty.expect("smoothness penalty");
        assert_eq!(actual.tv2_weight, penalty.tv2_weight);
        assert_eq!(actual.schroeder_hz, penalty.schroeder_hz);
        assert_eq!(actual.modal_weight_scale, penalty.modal_weight_scale);
        assert_eq!(actual.exponent, penalty.exponent);
    }

    #[test]
    fn finite_best_effort_result_is_usable_but_not_converged() {
        let evidence = crate::optim::OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok((
                "AutoEQ DE: maximum evaluations reached (not converged, nfev=100)".to_string(),
                1.25,
            )),
            &[0.5],
            &[0.0],
            &[1.0],
            100,
            Some(7),
        );
        assert!(evidence.best_effort);
        // Finite improved objective: parameters usable, convergence false.
        let (converged, usable) =
            super::super::helpers::classify_driver_outcome(&evidence, 1.0, 2.0);
        assert!(!converged);
        assert!(usable);
    }

    #[test]
    fn regressed_result_triggers_rollback_without_convergence() {
        let evidence = crate::optim::OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok((
                "AutoEQ DE: maximum evaluations reached (not converged, nfev=100)".to_string(),
                3.0,
            )),
            &[0.5],
            &[0.0],
            &[1.0],
            100,
            Some(7),
        );
        // Regressed objective mirrors the nonregression guard: roll back.
        let (converged, usable) =
            super::super::helpers::classify_driver_outcome(&evidence, 3.0, 2.0);
        assert!(!converged);
        assert!(!usable);
        // Non-finite post objective is never usable either.
        let (_, usable) =
            super::super::helpers::classify_driver_outcome(&evidence, f64::INFINITY, 2.0);
        assert!(!usable);
    }
}
