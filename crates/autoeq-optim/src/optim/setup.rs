//! Shared optimization setup helpers
//!
//! Functions for preparing objective data, computing parameter bounds, building
//! initial guesses, and orchestrating optimization runs. These are used by both
//! the CLI workflows in [`crate::workflow`] and by the room EQ subsystem.

use super::ObjectiveData;
use crate::AutoeqError;
use crate::Curve;
use crate::HeadphoneLossData;
use crate::SpeakerLossData;
use crate::loss::DriversLossData;
use autoeq_core::param_utils::freq_to_log10;
use std::collections::HashMap;

mod drivers;
mod helpers;
mod perform;
mod progress_callback_config;
mod types;

pub use super::params::{initial_guess, q_max_for_frequency_range, setup_bounds};
pub use drivers::*;
pub use helpers::*;
pub use perform::*;
pub use progress_callback_config::*;
pub use types::*;

/// Prepare the ObjectiveData and whether CEA2034-based scoring is active.
///
/// # Errors
///
/// Returns `AutoeqError::MissingCea2034Curve` if spin_data is provided but missing required curves.
/// Returns `AutoeqError::CurveLengthMismatch` if spin_data curves have inconsistent lengths.
pub fn setup_objective_data(
    params: &crate::OptimParams,
    input_curve: &Curve,
    target_curve: &Curve,
    deviation_curve: &Curve,
    spin_data: &Option<HashMap<String, Curve>>,
) -> Result<(ObjectiveData, bool), AutoeqError> {
    // CEA2034 data is available if spin_data was provided.
    // This can happen either via:
    // 1. CLI path: args.measurement=CEA2034 and args.speaker/version are set
    // 2. Library path: spin_data passed directly from API fetch
    // The key requirement is just having spin_data available.
    let use_cea = spin_data.is_some();

    let speaker_score_data_opt = if let Some(spin) = spin_data {
        Some(SpeakerLossData::try_new(spin)?)
    } else {
        None
    };

    // Headphone score data is available when NOT using CEA2034 speaker data
    let headphone_score_data_opt = if !use_cea {
        Some(HeadphoneLossData::new(params.smooth, params.smooth_n))
    } else {
        None
    };

    let mut builder = crate::optim::ObjectiveDataBuilder::new(
        input_curve.freq.clone(),
        target_curve.spl.clone(),
        deviation_curve.spl.clone(), // This is the deviation to be corrected
        params.sample_rate,
        params.peq_model,
        params.loss,
    )
    .min_spacing_oct(params.min_spacing_oct)
    .spacing_weight(params.spacing_weight)
    .max_db(params.max_db)
    .min_db(params.min_db)
    .freq_range(params.min_freq, params.max_freq)
    .smoothing(params.smooth, params.smooth_n)
    .smoothness_penalty_opt(params.smoothness_penalty.clone())
    .audibility_deadband_opt(params.audibility_deadband);

    if let Some(sd) = speaker_score_data_opt {
        builder = builder.speaker_score_data(sd);
    }
    if let Some(hd) = headphone_score_data_opt {
        builder = builder.headphone_score_data(hd);
    }
    if !use_cea {
        builder = builder.input_curve(input_curve.clone());
    }

    let objective_data = builder.build()?;

    Ok((objective_data, use_cea))
}

/// Set up objective data for multi-driver crossover optimization
///
/// # Arguments
/// * `params` - Optimization parameters
/// * `drivers_data` - Multi-driver measurement data
///
/// # Returns
/// * ObjectiveData configured for multi-driver optimization
pub fn setup_drivers_objective_data(
    params: &crate::OptimParams,
    drivers_data: DriversLossData,
) -> ObjectiveData {
    // `drivers_flat` sets target/deviation to zeros(freq_grid.len()) and
    // stores `drivers_data`, and this setup never sets fixed crossover
    // frequencies, so every `build()` validation passes by construction.
    let built = crate::optim::ObjectiveDataBuilder::drivers_flat(
        drivers_data.freq_grid.clone(),
        params.sample_rate,
        params.peq_model,
        drivers_data,
    )
    .max_db(params.max_db)
    .min_db(params.min_db)
    .freq_range(params.min_freq, params.max_freq)
    .smoothness_penalty_opt(params.smoothness_penalty.clone())
    .audibility_deadband_opt(params.audibility_deadband)
    .build();
    debug_assert!(
        built.is_ok(),
        "invariant: drivers_flat builder has all required data: {:?}",
        built.err()
    );
    built.expect("invariant: drivers_flat builder has all required data")
}

/// Build optimization parameter bounds for multi-driver crossover optimization
///
/// # Arguments
/// * `params` - Optimization parameters
/// * `drivers_data` - Multi-driver measurement data
///
/// # Returns
/// * Tuple of (lower_bounds, upper_bounds)
///
/// # Parameter Vector Layout
/// For N drivers: [gain1, gain2, ..., gainN, xover_freq1, xover_freq2, ..., xover_freq(N-1)]
/// - Gains are in dB, bounded by [-max_db, max_db]
/// - Crossover frequencies are in Hz (log10 space), bounded by driver frequency ranges
pub fn setup_drivers_bounds(
    params: &crate::OptimParams,
    drivers_data: &DriversLossData,
) -> (Vec<f64>, Vec<f64>) {
    let n_drivers = drivers_data.drivers.len();
    if n_drivers == 0 {
        return (Vec::new(), Vec::new());
    }
    let n_xovers = n_drivers.saturating_sub(1);
    let n_params = n_drivers * 2 + n_xovers; // N gains + N delays + (N-1) crossovers

    let mut lower_bounds = Vec::with_capacity(n_params);
    let mut upper_bounds = Vec::with_capacity(n_params);

    // Bounds for gains: [-max_db, max_db]
    for _ in 0..n_drivers {
        lower_bounds.push(-params.max_db);
        upper_bounds.push(params.max_db);
    }

    // Bounds for delays: [-20.0, 20.0] ms
    for _ in 0..n_drivers {
        lower_bounds.push(-20.0);
        upper_bounds.push(20.0);
    }

    // Bounds for crossover frequencies
    // Each crossover should be between the mean frequencies of adjacent drivers
    for i in 0..n_xovers {
        let driver_low = &drivers_data.drivers[i];
        let driver_high = &drivers_data.drivers[i + 1];

        // Use geometric mean frequencies as characteristic frequencies of each driver
        let mean_low = driver_low.mean_freq();
        let mean_high = driver_high.mean_freq();

        // Crossover should be between the geometric means with reasonable margin
        // Use log10 space for better optimization
        // Allow range from 0.5x mean_low to 2x mean_high, centered on geometric mean of the two means
        let geometric_center = (mean_low * mean_high).sqrt();
        let xover_min = freq_to_log10((geometric_center * 0.5).max(params.min_freq));
        let xover_max = freq_to_log10((geometric_center * 2.0).min(params.max_freq));

        // Ensure bounds are valid
        let xover_min = xover_min.min(xover_max - 0.1);

        lower_bounds.push(xover_min);
        upper_bounds.push(xover_max);
    }

    (lower_bounds, upper_bounds)
}

/// Build optimization parameter bounds for multi-driver optimization with fixed crossover frequencies
///
/// When crossover frequencies are fixed, we only optimize gains and delays.
///
/// # Arguments
/// * `params` - Optimization parameters
/// * `drivers_data` - Multi-driver measurement data
///
/// # Returns
/// * Tuple of (lower_bounds, upper_bounds)
///
/// # Parameter Vector Layout
/// For N drivers: [gain1, gain2, ..., gainN, delay1, delay2, ..., delayN]
/// - Gains are in dB, bounded by [-max_db, max_db]
/// - Delays are in ms, bounded by [-5, 5]
pub fn setup_drivers_bounds_fixed_freqs(
    params: &crate::OptimParams,
    drivers_data: &DriversLossData,
) -> (Vec<f64>, Vec<f64>) {
    let n_drivers = drivers_data.drivers.len();
    let n_params = n_drivers * 2; // N gains + N delays (no crossovers)

    let mut lower_bounds = Vec::with_capacity(n_params);
    let mut upper_bounds = Vec::with_capacity(n_params);

    // Bounds for gains: [-max_db, max_db]
    for _ in 0..n_drivers {
        lower_bounds.push(-params.max_db);
        upper_bounds.push(params.max_db);
    }

    // Bounds for delays: [-20.0, 20.0] ms
    for _ in 0..n_drivers {
        lower_bounds.push(-20.0);
        upper_bounds.push(20.0);
    }

    (lower_bounds, upper_bounds)
}

/// Set up objective data for multi-subwoofer optimization.
///
/// Creates the objective function configuration for optimizing gain and delay
/// parameters across multiple subwoofers to achieve a flat combined response.
///
/// # Arguments
///
/// * `params` - Optimization parameters with optimization parameters
/// * `drivers_data` - Multi-driver measurement and configuration data
pub fn setup_multisub_objective_data(
    params: &crate::OptimParams,
    drivers_data: DriversLossData,
) -> ObjectiveData {
    let built = crate::optim::ObjectiveDataBuilder::multi_sub_flat(
        drivers_data.freq_grid.clone(),
        params.sample_rate,
        params.peq_model,
        drivers_data,
    )
    .max_db(params.max_db)
    .min_db(params.min_db)
    .freq_range(params.min_freq, params.max_freq)
    .smoothness_penalty_opt(params.smoothness_penalty.clone())
    .audibility_deadband_opt(params.audibility_deadband)
    .build();
    // See `setup_drivers_objective_data`: `multi_sub_flat` sets up the
    // same lengths and payload, so `build()` cannot fail here.
    debug_assert!(
        built.is_ok(),
        "invariant: multi-sub-flat builder has all required data: {:?}",
        built.err()
    );
    built.expect("invariant: multi-sub-flat builder has all required data")
}

/// Set up parameter bounds for multi-subwoofer optimization.
///
/// Creates lower and upper bounds for gain and delay parameters.
/// Gains are bounded by `[-max_db, max_db]` and delays by `[0, 20]` ms.
///
/// # Arguments
///
/// * `params` - Optimization parameters with `max_db` setting
/// * `n_drivers` - Number of subwoofers
///
/// # Returns
///
/// Tuple of (lower_bounds, upper_bounds) vectors.
pub fn setup_multisub_bounds(
    params: &crate::OptimParams,
    n_drivers: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n_params = n_drivers * 2; // gains + delays
    let mut lower_bounds = Vec::with_capacity(n_params);
    let mut upper_bounds = Vec::with_capacity(n_params);

    // Gains
    for _ in 0..n_drivers {
        lower_bounds.push(-params.max_db);
        upper_bounds.push(params.max_db);
    }

    // Delays (0 to 20ms)
    for _ in 0..n_drivers {
        lower_bounds.push(0.0);
        upper_bounds.push(20.0);
    }

    (lower_bounds, upper_bounds)
}
