use super::allpass::compute_combined_with_allpass_complex;
use super::allpass::{allpass_frequency_bounds, allpass_q_bounds};
use super::multisub_allpass_converged;
use super::multisub_allpass_loss;
use super::types::{MultiSubAllPassResult, MultiSubCombinedResponse, MultiSubOptimizationResult};
use crate::Curve;
use autoeq_optim::CrossoverType;
use autoeq_optim::DriverOptimizationResult;
use autoeq_optim::loss::{DriverMeasurement, DriversLossData};
use autoeq_optim::optim::scalar::{ScalarOptimConfig, optimize_bounded_scalar};
use log::{info, warn};
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::OptimizerConfig;
use std::error::Error;

fn ordered_drivers_data(driver_measurements: Vec<DriverMeasurement>) -> DriversLossData {
    DriversLossData::new_ordered(driver_measurements, CrossoverType::None)
}

fn curve_from_complex_sum(
    freq: Array1<f64>,
    combined: Array1<Complex64>,
    preserve_phase: bool,
    measurements: &[Curve],
) -> Curve {
    Curve {
        resolution: autoeq_core::resolution::MeasurementResolution::combine(
            measurements.iter().map(|c| c.retained_resolution()),
        ),
        freq,
        spl: combined.mapv(|z| 20.0 * z.norm().max(1e-12).log10()),
        phase: preserve_phase.then(|| combined.mapv(|z| z.arg().to_degrees())),
        ..Default::default()
    }
}

fn optimize_multisub_gains_only(
    drivers_data: &DriversLossData,
    config: &OptimizerConfig,
    sample_rate: f64,
) -> Result<DriverOptimizationResult, Box<dyn Error>> {
    let [min_freq, max_freq] = config.active_correction_band();
    let n_drivers = drivers_data.drivers.len();
    let delays = vec![0.0; n_drivers];
    let initial = vec![0.0_f64.clamp(config.min_db, config.max_db); n_drivers];
    let pre_objective = autoeq_optim::loss::multisub_flat_loss(
        drivers_data,
        &initial,
        &delays,
        sample_rate,
        min_freq,
        max_freq,
    );
    let bounds = vec![(config.min_db, config.max_db); n_drivers];
    let data = drivers_data.clone();
    let delays_for_loss = delays.clone();
    let report = optimize_bounded_scalar(
        &bounds,
        &initial,
        &ScalarOptimConfig {
            algorithm: config.algorithm.clone(),
            max_iter: config.max_iter,
            population: config.population,
            tolerance: config.tolerance,
            atolerance: config.atolerance,
            strategy: config.strategy.clone(),
            seed: config.seed,
        },
        move |gains| {
            autoeq_optim::loss::multisub_flat_loss(
                &data,
                gains,
                &delays_for_loss,
                sample_rate,
                min_freq,
                max_freq,
            )
        },
    )
    .map_err(|e| format!("gain-only multi-sub optimization failed: {e}"))?;

    let (gains, post_objective) = if report.fun.is_finite() && report.fun <= pre_objective {
        (report.x, report.fun)
    } else {
        (initial, pre_objective)
    };
    // Acceptance-side budget record: the emitted gains must honor the
    // search budgets even when the backend winner is kept verbatim.
    let (lower, upper): (Vec<f64>, Vec<f64>) = bounds.iter().copied().unzip();
    autoeq_optim::optim::verify_joint_budgets("multisub-gains", &gains, &lower, &upper)
        .map_err(|reason| format!("gain-only multi-sub candidate refused at emission: {reason}"))?;
    Ok(DriverOptimizationResult {
        gains,
        delays,
        crossover_freqs: Vec::new(),
        pre_objective,
        post_objective,
        converged: report.success,
    })
}

/// Optimize multi-subwoofer configuration
///
/// # Arguments
/// * `measurements` - Prepared subwoofer measurement curves
/// * `config` - Optimizer configuration
/// * `sample_rate` - Sample rate
///
/// # Returns
/// * Tuple of (DriverOptimizationResult, Combined Curve)
///
/// # Note on Phase Data
/// Delay optimization is enabled only when every measurement has phase data.
/// Otherwise the conservative gain-only path is used.
pub fn optimize_multisub_detailed(
    measurements: &[Curve],
    config: &OptimizerConfig,
    sample_rate: f64,
) -> Result<MultiSubOptimizationResult, Box<dyn Error>> {
    let [min_freq, max_freq] = config.active_correction_band();
    let mut driver_measurements = Vec::new();
    let mut missing_phase_count = 0;

    for curve in measurements {
        if curve.phase.is_none() {
            missing_phase_count += 1;
        }
        driver_measurements.push(DriverMeasurement {
            freq: curve.freq.clone(),
            spl: curve.spl.clone(),
            phase: curve.phase.clone(), // Critical: use phase for accurate summation
        });
    }

    // Phase-dependent controls are unsafe when any sub has unknown phase.
    if missing_phase_count > 0 {
        warn!(
            "Multi-sub optimization: {} of {} measurements are missing phase data. \
            Delay optimization is disabled; running conservative gain-only optimization.",
            missing_phase_count,
            measurements.len()
        );
    }

    // Create drivers data with NO crossover filtering
    // Results are consumed positionally in the original subwoofer order.
    // The sorting constructor can silently swap controls when measurement
    // spans differ, so preserve the caller's semantic order here.
    let drivers_data = ordered_drivers_data(driver_measurements);

    let result = if missing_phase_count == 0 {
        autoeq_optim::optimize_multisub(
            drivers_data.clone(),
            min_freq,
            max_freq,
            sample_rate,
            &config.algorithm,
            config.max_iter,
            config.population,
            config.min_db,
            config.max_db,
            config.seed,
        )?
    } else {
        optimize_multisub_gains_only(&drivers_data, config, sample_rate)?
    };

    // Compute combined response
    let combined_response = autoeq_optim::loss::compute_drivers_combined_response_complex(
        &drivers_data,
        &result.gains,
        &[], // no crossovers
        Some(&result.delays),
        sample_rate,
    );

    let primary_seat_complex = (missing_phase_count == 0).then(|| {
        curve_from_complex_sum(
            drivers_data.freq_grid.clone(),
            combined_response.clone(),
            true,
            measurements,
        )
    });
    let spatial_magnitude = curve_from_complex_sum(
        drivers_data.freq_grid.clone(),
        combined_response,
        false,
        measurements,
    );

    Ok(MultiSubOptimizationResult {
        base: result,
        combined_response: MultiSubCombinedResponse {
            spatial_magnitude,
            primary_seat_complex,
        },
        phase_controls_enabled: missing_phase_count == 0,
        advisories: if missing_phase_count > 0 {
            vec!["missing_phase_gain_only".to_string()]
        } else {
            Vec::new()
        },
    })
}

/// Compatibility adapter returning the historical `(controls, combined curve)` tuple.
pub fn optimize_multisub(
    measurements: &[Curve],
    config: &OptimizerConfig,
    sample_rate: f64,
) -> Result<(DriverOptimizationResult, Curve), Box<dyn Error>> {
    let result = optimize_multisub_detailed(measurements, config, sample_rate)?;
    let combined = result.combined_response.legacy_combined_curve();
    Ok((result.base, combined))
}

/// Optimize multi-subwoofer configuration with per-sub all-pass filters.
///
/// Extends the standard gain+delay optimization with one all-pass biquad filter
/// per subwoofer. The all-pass filter adds phase rotation without changing magnitude,
/// enabling better cancellation of room modes through improved phase alignment.
///
/// Parameter vector layout: [gains(N), delays(N), ap_freq(N), ap_q(N)]
///
/// Inspired by Brännmark, Rosencratz & Andersson.
pub fn optimize_multisub_with_allpass(
    measurements: &[Curve],
    config: &OptimizerConfig,
    sample_rate: f64,
) -> Result<MultiSubAllPassResult, Box<dyn Error>> {
    let [min_freq, max_freq] = config.active_correction_band();
    let mut driver_measurements = Vec::new();
    let mut missing_phase_count = 0;

    for curve in measurements {
        if curve.phase.is_none() {
            missing_phase_count += 1;
        }
        driver_measurements.push(DriverMeasurement {
            freq: curve.freq.clone(),
            spl: curve.spl.clone(),
            phase: curve.phase.clone(),
        });
    }

    if missing_phase_count > 0 {
        warn!(
            "Multi-sub all-pass optimization: {} of {} measurements are missing phase data. Delay and all-pass controls are disabled; running conservative gain-only optimization.",
            missing_phase_count,
            measurements.len()
        );
    }

    let drivers_data = ordered_drivers_data(driver_measurements);
    let n_drivers = drivers_data.drivers.len();

    let allpass_bounds = if missing_phase_count == 0 {
        let frequency = allpass_frequency_bounds(config)?;
        allpass_q_bounds(measurements, config, sample_rate, frequency).map(|q| (frequency, q))
    } else {
        None
    };
    if allpass_bounds.is_none() {
        let advisory = if missing_phase_count > 0 {
            "missing_phase_gain_only"
        } else {
            warn!(
                "Multi-sub all-pass resolution or configured Q bounds are unsupported; retaining gain-only controls"
            );
            "measurement_resolution_gain_only"
        };
        let base = optimize_multisub_gains_only(&drivers_data, config, sample_rate)?;
        let combined = autoeq_optim::loss::compute_drivers_combined_response_complex(
            &drivers_data,
            &base.gains,
            &[],
            Some(&base.delays),
            sample_rate,
        );
        let spatial_magnitude = curve_from_complex_sum(
            drivers_data.freq_grid.clone(),
            combined,
            false,
            measurements,
        );
        return Ok(MultiSubAllPassResult {
            base,
            allpass_filters: Vec::new(),
            combined_curve: spatial_magnitude.clone(),
            combined_response: MultiSubCombinedResponse {
                spatial_magnitude,
                primary_seat_complex: None,
            },
            phase_controls_enabled: false,
            advisories: vec![advisory.to_string()],
        });
    }

    // Parameter vector: [gains(N), delays(N), ap_freq(N), ap_q(N)]
    let n_params = n_drivers * 4;

    let ((allpass_min_freq, allpass_max_freq), (allpass_min_q, allpass_max_q)) =
        allpass_bounds.ok_or("missing supported all-pass bounds")?;

    // Bounds
    let mut lower_bounds = Vec::with_capacity(n_params);
    let mut upper_bounds = Vec::with_capacity(n_params);

    // Gains: preserve the configured asymmetric range.
    for _ in 0..n_drivers {
        lower_bounds.push(config.min_db);
        upper_bounds.push(config.max_db);
    }
    // Delays: [0, 20] ms
    for _ in 0..n_drivers {
        lower_bounds.push(0.0);
        upper_bounds.push(20.0);
    }
    // All-pass frequencies: [min_freq, max_freq]
    for _ in 0..n_drivers {
        lower_bounds.push(allpass_min_freq);
        upper_bounds.push(allpass_max_freq); // sub range
    }
    // Intersect the legacy Q range with configured rails and retained support.
    for _ in 0..n_drivers {
        lower_bounds.push(allpass_min_q);
        upper_bounds.push(allpass_max_q);
    }

    // Initial guess: zeros for gains, zeros for delays, 60 Hz + Q=1 for allpass
    let mut x = vec![0.0; n_params];
    for i in 0..n_drivers {
        x[i] = 0.0_f64.clamp(config.min_db, config.max_db);
        x[2 * n_drivers + i] = 60.0_f64.clamp(allpass_min_freq, allpass_max_freq); // initial AP frequency
        x[3 * n_drivers + i] = 1.0_f64.clamp(allpass_min_q, allpass_max_q);
    }

    // Fix the reference sub's level and delay; shared EQ/level matching owns
    // common gain, while this stage controls relative array alignment.
    lower_bounds[0] = x[0];
    upper_bounds[0] = x[0];
    lower_bounds[n_drivers] = 0.0;
    upper_bounds[n_drivers] = 0.0;
    info!(
        "Multi-sub all-pass numerical Q support: [{allpass_min_q:.4}, {allpass_max_q:.4}] over {allpass_min_freq:.1}-{allpass_max_freq:.1} Hz"
    );
    let initial_x = x.clone();
    // Pre-objective
    let pre_obj = multisub_allpass_loss(&drivers_data, &x, sample_rate, min_freq, max_freq);

    // Seed relative delays analytically via closed-form cross-spectral
    // phase alignment against reference sub 0 when it beats the zero-delay start.
    if n_drivers >= 2 {
        let to_complex = |d: &DriverMeasurement| -> Option<Vec<Complex64>> {
            let phase = d.phase.as_ref()?;
            Some(
                d.spl
                    .iter()
                    .zip(phase.iter())
                    .map(|(&spl, &deg)| {
                        Complex64::from_polar(10.0_f64.powf(spl / 20.0), deg.to_radians())
                    })
                    .collect(),
            )
        };
        if let Some(h_ref) = to_complex(&drivers_data.drivers[0]) {
            let mut seeded = x.clone();
            for i in 1..n_drivers {
                if let Some(h_sub) = to_complex(&drivers_data.drivers[i]) {
                    let lo = lower_bounds[n_drivers + i];
                    let hi = upper_bounds[n_drivers + i];
                    seeded[n_drivers + i] = super::polarity_bnb::cross_spectral_delay_ms(
                        drivers_data.freq_grid.as_slice().unwrap_or(&[]),
                        &h_ref,
                        &h_sub,
                        min_freq,
                        max_freq,
                        lo,
                        hi,
                        false,
                    );
                }
            }
            let seeded_obj =
                multisub_allpass_loss(&drivers_data, &seeded, sample_rate, min_freq, max_freq);
            if seeded_obj.is_finite() && seeded_obj < pre_obj {
                x = seeded;
            }
        }
    }

    // Use DE optimizer (global search needed for all-pass parameters)
    let drivers_data_clone = drivers_data.clone();

    let objective_fn = move |params: &[f64]| -> f64 {
        multisub_allpass_loss(&drivers_data_clone, params, sample_rate, min_freq, max_freq)
    };

    // Build bounds as (lower, upper) pairs
    let bounds: Vec<(f64, f64)> = lower_bounds
        .iter()
        .zip(upper_bounds.iter())
        .map(|(&l, &u)| (l, u))
        .collect();

    let opt_result = optimize_bounded_scalar(
        &bounds,
        &x,
        &ScalarOptimConfig {
            algorithm: config.algorithm.clone(),
            max_iter: config.max_iter,
            population: config.population,
            tolerance: config.tolerance,
            atolerance: config.atolerance,
            strategy: config.strategy.clone(),
            seed: config.seed,
        },
        objective_fn,
    )
    .map_err(|e| format!("all-pass optimization failed: {e}"))?;

    x = opt_result.x;
    let mut post_obj = opt_result.fun;
    if !post_obj.is_finite() || post_obj > pre_obj + 1e-9 {
        warn!("All-pass MSO objective regressed; retaining initial array controls");
        x = initial_x;
        post_obj = pre_obj;
    }
    // Acceptance-side budget record: gains, delays, and all-pass parameters
    // must honor the search budgets on the emitted vector.
    autoeq_optim::optim::verify_joint_budgets("multisub-allpass", &x, &lower_bounds, &upper_bounds)
        .map_err(|reason| format!("all-pass multi-sub candidate refused at emission: {reason}"))?;
    let converged = multisub_allpass_converged(opt_result.success);

    info!(
        "Multi-sub all-pass optimization: pre={:.4}, post={:.4}, improvement={:.2} dB, converged={}",
        pre_obj,
        post_obj,
        pre_obj - post_obj,
        converged
    );
    if !converged {
        warn!(
            "Multi-sub all-pass optimizer did not report convergence ({}): {}",
            opt_result.algorithm, opt_result.message
        );
    }

    // Extract results
    let gains = x[0..n_drivers].to_vec();
    let delays = x[n_drivers..2 * n_drivers].to_vec();
    let mut allpass_filters = Vec::with_capacity(n_drivers);
    for i in 0..n_drivers {
        let freq = x[2 * n_drivers + i];
        let q = x[3 * n_drivers + i];
        allpass_filters.push((freq, q));
        info!(
            "  Sub {}: gain={:.1} dB, delay={:.1} ms, AP: {:.0} Hz Q={:.2}",
            i, gains[i], delays[i], freq, q
        );
    }

    // Compute combined response with all-pass filters applied
    let combined_complex = compute_combined_with_allpass_complex(
        &drivers_data,
        &gains,
        &delays,
        &allpass_filters,
        sample_rate,
    );

    let primary_seat_complex = curve_from_complex_sum(
        drivers_data.freq_grid.clone(),
        combined_complex.clone(),
        true,
        measurements,
    );
    let spatial_magnitude = curve_from_complex_sum(
        drivers_data.freq_grid.clone(),
        combined_complex,
        false,
        measurements,
    );

    Ok(MultiSubAllPassResult {
        base: DriverOptimizationResult {
            gains,
            delays,
            crossover_freqs: vec![],
            pre_objective: pre_obj,
            post_objective: post_obj,
            converged,
        },
        allpass_filters,
        combined_curve: primary_seat_complex.clone(),
        combined_response: MultiSubCombinedResponse {
            spatial_magnitude,
            primary_seat_complex: Some(primary_seat_complex),
        },
        phase_controls_enabled: true,
        advisories: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        optimize_multisub, optimize_multisub_detailed, optimize_multisub_with_allpass,
        ordered_drivers_data,
    };
    use crate::Curve;
    use autoeq_optim::loss::DriverMeasurement;
    use ndarray::Array1;
    use roomeq_model::OptimizerConfig;

    #[test]
    fn unequal_measurement_spans_preserve_positional_sub_identity() {
        let first = DriverMeasurement {
            freq: Array1::from_vec(vec![40.0, 80.0, 160.0]),
            spl: Array1::from_elem(3, 70.0),
            phase: Some(Array1::from_elem(3, 10.0)),
        };
        let second = DriverMeasurement {
            freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 320.0]),
            spl: Array1::from_elem(5, 80.0),
            phase: Some(Array1::from_elem(5, 20.0)),
        };

        let data = ordered_drivers_data(vec![first, second]);
        assert_eq!(
            data.drivers[0].freq.as_slice().unwrap(),
            &[40.0, 80.0, 160.0]
        );
        assert_eq!(data.drivers[0].spl[0], 70.0);
        assert_eq!(data.drivers[1].freq[0], 20.0);
        assert_eq!(data.drivers[1].spl[0], 80.0);
    }

    fn log_freq_grid(n: usize, lo: f64, hi: f64) -> Array1<f64> {
        Array1::from_vec(
            (0..n)
                .map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64))
                .collect(),
        )
    }

    fn flat_sub_curve(phase: Option<Array1<f64>>) -> Curve {
        let n = 16;
        let freq = log_freq_grid(n, 20.0, 200.0);
        let spl = Array1::from_elem(n, 75.0_f64);
        Curve {
            freq,
            spl,
            phase,
            ..Default::default()
        }
    }

    fn tiny_optimizer_config() -> OptimizerConfig {
        OptimizerConfig {
            min_freq: 20.0,
            max_freq: 200.0,
            algorithm: "autoeq:de".to_string(),
            max_iter: 20,
            population: 10,
            seed: Some(1),
            min_db: -12.0,
            max_db: 12.0,
            ..Default::default()
        }
    }

    #[test]
    fn optimize_multisub_happy_path_with_phase() {
        let phase = Some(Array1::from_elem(16, 0.0_f64));
        let c1 = flat_sub_curve(phase.clone());
        let c2 = flat_sub_curve(phase);
        let sources = vec![c1, c2];
        let config = tiny_optimizer_config();

        let result = optimize_multisub(&sources, &config, 48000.0);
        assert!(
            result.is_ok(),
            "optimize_multisub should return Ok for in-memory curves with phase: {:?}",
            result.err()
        );

        let (_, combined) = result.unwrap();
        assert!(
            !combined.freq.is_empty(),
            "combined curve frequency grid must not be empty"
        );
        assert!(
            !combined.spl.is_empty(),
            "combined curve SPL must not be empty"
        );
        assert!(
            combined.spl.iter().all(|v| v.is_finite()),
            "combined SPL must be finite"
        );
        assert_eq!(
            combined.phase.as_ref().map(|p| p.len()),
            Some(combined.freq.len())
        );
    }

    #[test]
    fn optimize_multisub_detailed_separates_spatial_and_primary_responses() {
        let phase = Some(Array1::from_elem(16, 35.0_f64));
        let sources = vec![flat_sub_curve(phase.clone()), flat_sub_curve(phase)];
        let result =
            optimize_multisub_detailed(&sources, &tiny_optimizer_config(), 48_000.0).unwrap();

        assert!(result.phase_controls_enabled);
        assert!(result.advisories.is_empty());
        assert!(result.combined_response.spatial_magnitude.phase.is_none());
        assert!(
            result
                .combined_response
                .primary_seat_complex
                .as_ref()
                .and_then(|curve| curve.phase.as_ref())
                .is_some()
        );
    }

    #[test]
    fn optimize_multisub_missing_phase_returns_ok() {
        let c1 = flat_sub_curve(None);
        let c2 = flat_sub_curve(None);
        let sources = vec![c1, c2];
        let config = tiny_optimizer_config();

        let result = optimize_multisub(&sources, &config, 48000.0);
        assert!(
            result.is_ok(),
            "optimize_multisub should return Ok even when phase is missing: {:?}",
            result.err()
        );

        let (_, combined) = result.unwrap();
        assert!(
            !combined.freq.is_empty(),
            "combined curve frequency grid must not be empty"
        );
        assert!(
            !combined.spl.is_empty(),
            "combined curve SPL must not be empty"
        );
        assert!(
            combined.spl.iter().all(|v| v.is_finite()),
            "combined SPL must be finite"
        );
        assert!(combined.phase.is_none());
    }

    #[test]
    fn optimize_multisub_with_allpass_happy_path() {
        let phase = Some(Array1::from_elem(16, 0.0_f64));
        let c1 = flat_sub_curve(phase.clone());
        let c2 = flat_sub_curve(phase);
        let sources = vec![c1, c2];
        let config = tiny_optimizer_config();

        let result = optimize_multisub_with_allpass(&sources, &config, 48000.0);
        assert!(
            result.is_ok(),
            "optimize_multisub_with_allpass should return Ok: {:?}",
            result.err()
        );

        let res = result.unwrap();
        assert!(
            !res.combined_curve.freq.is_empty(),
            "combined curve frequency grid must not be empty"
        );
        assert!(
            !res.combined_curve.spl.is_empty(),
            "combined curve SPL must not be empty"
        );
        assert!(
            res.combined_curve.spl.iter().all(|v| v.is_finite()),
            "combined SPL must be finite"
        );
        assert_eq!(
            res.allpass_filters.len(),
            2,
            "should have one all-pass filter per sub"
        );
        assert!(res.phase_controls_enabled);
        assert!(res.combined_curve.phase.is_some());
        assert!(res.combined_response.spatial_magnitude.phase.is_none());
        assert!(res.combined_response.primary_seat_complex.is_some());
        assert!(res.advisories.is_empty());
    }

    #[test]
    fn allpass_emission_honors_original_resolution_and_configured_q_rails() {
        let sources = vec![flat_sub_curve(Some(Array1::zeros(16))); 2];
        let mut config = tiny_optimizer_config();
        config.min_q = 0.4;
        config.max_q = 0.8;
        let result = optimize_multisub_with_allpass(&sources, &config, 48_000.0).unwrap();
        assert!(result.phase_controls_enabled);
        let support = autoeq_core::resolution::MeasurementResolution::combine(
            sources.iter().map(|c| c.retained_resolution()),
        )
        .unwrap();
        for &(frequency, q) in &result.allpass_filters {
            assert!((0.4..=0.8).contains(&q));
            let local_cap = support
                .max_peak_q(frequency, 48_000.0, 1.0 / config.smooth_n.max(1) as f64)
                .unwrap();
            assert!(q <= local_cap + 1e-12);
        }
    }

    #[test]
    fn allpass_without_supported_q_retains_gain_only_controls() {
        let sources = vec![flat_sub_curve(Some(Array1::zeros(16))); 2];
        let mut config = tiny_optimizer_config();
        config.min_q = 4.0;
        config.max_q = 5.0;
        let result = optimize_multisub_with_allpass(&sources, &config, 48_000.0).unwrap();
        assert!(!result.phase_controls_enabled);
        assert!(result.allpass_filters.is_empty());
        assert!(result.base.delays.iter().all(|delay| *delay == 0.0));
        assert_eq!(result.advisories, vec!["measurement_resolution_gain_only"]);
    }

    #[test]
    fn optimize_multisub_with_allpass_missing_phase_is_gain_only() {
        let sources = vec![flat_sub_curve(None), flat_sub_curve(None)];
        let result =
            optimize_multisub_with_allpass(&sources, &tiny_optimizer_config(), 48000.0).unwrap();

        assert!(result.base.delays.iter().all(|delay| *delay == 0.0));
        assert!(result.allpass_filters.is_empty());
        assert!(!result.phase_controls_enabled);
        assert!(result.combined_curve.phase.is_none());
        assert!(result.combined_response.spatial_magnitude.phase.is_none());
        assert!(result.combined_response.primary_seat_complex.is_none());
        assert_eq!(result.advisories, vec!["missing_phase_gain_only"]);
    }

    #[test]
    fn optimize_multisub_with_allpass_honors_asymmetric_gain_bounds() {
        let phase = Some(Array1::from_elem(16, 0.0_f64));
        let sources = vec![flat_sub_curve(phase.clone()), flat_sub_curve(phase)];
        let mut config = tiny_optimizer_config();
        config.min_db = 1.0;
        config.max_db = 2.0;

        let result = optimize_multisub_with_allpass(&sources, &config, 48000.0).unwrap();
        assert!(
            result
                .base
                .gains
                .iter()
                .all(|gain| (config.min_db..=config.max_db).contains(gain)),
            "gains {:?} escaped [{}, {}]",
            result.base.gains,
            config.min_db,
            config.max_db
        );
    }

    #[test]
    fn optimize_multisub_with_allpass_zero_width_range_errors() {
        let phase = Some(Array1::from_elem(16, 0.0_f64));
        let c1 = flat_sub_curve(phase.clone());
        let c2 = flat_sub_curve(phase);
        let sources = vec![c1, c2];
        let mut config = tiny_optimizer_config();
        config.min_freq = 200.0;
        config.max_freq = 200.0;

        let result = optimize_multisub_with_allpass(&sources, &config, 48000.0);
        assert!(
            result.is_err(),
            "zero-width allpass frequency range should produce an error"
        );

        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("non-zero frequency range"),
            "error should mention non-zero frequency range: {}",
            err
        );
    }
}
