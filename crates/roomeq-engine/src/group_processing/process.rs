
use super::helpers::expand_acoustic_optimization_bands;
use super::helpers::initial_crossover_frequencies;
use super::types::GroupProcessingResult;
use super::types::MultiSubExecutionContext;
use super::types::PreparedCardioidInput;
use super::types::PreparedSpeakerTopology;
use super::types::SpeakerTopologyProcessingOptions;
use super::types::aggregate_topology_bands;
pub use crate::config_adapter::sub_optimizer_config;
use crate::crossover;
use crate::dba::{self, DbaPreparedInput};
use crate::eq::{self, EqResources};
use crate::error::{AutoeqError, Result};
use crate::group::{
    apply_per_sub_filters, average_power_curve, eq_score_regressed, flat_loss_score,
    identity_multiseat_result, multiseat_peq_config,
};
use crate::multiseat::{self, MultiSeatMeasurements};
use crate::multisub;
pub use crate::multisub::PreparedMultiSubGroup;
use crate::output;
use autoeq_core::{Curve, response};
use autoeq_optim::loss::{CrossoverType, DriverMeasurement, DriversLossData, drivers_flat_loss};
use autoeq_optim::optim::OptimProgressCallback;
use log::{debug, info, warn};
use math_audio_dsp::analysis::compute_average_response;
use crate::analysis::response_metrics::detect_passband_and_mean;
use roomeq_model::{
    CardioidConfig, CurveData, LEGACY_SPEAKER_GROUP_ADVISORY, MultiSubGroup, RoomConfig,
    SpeakerGroup, SpeakerTopology,
};

pub fn process_speaker_group(
    channel_name: &str,
    group: &SpeakerGroup,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedSpeakerTopology,
    eq_resources: &EqResources,
) -> Result<GroupProcessingResult> {
    process_speaker_group_with_callback(
        channel_name,
        group,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        None,
    )
}

pub fn process_speaker_group_with_callback(
    channel_name: &str,
    group: &SpeakerGroup,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedSpeakerTopology,
    eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    warn!("  {LEGACY_SPEAKER_GROUP_ADVISORY}");
    process_speaker_topology_impl(
        channel_name,
        &group.to_legacy_topology(),
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        SpeakerTopologyProcessingOptions {
            legacy_ordering: true,
            callback,
        },
    )
}

pub fn process_speaker_topology(
    channel_name: &str,
    topology: &SpeakerTopology,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedSpeakerTopology,
    eq_resources: &EqResources,
) -> Result<GroupProcessingResult> {
    process_speaker_topology_with_callback(
        channel_name,
        topology,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        None,
    )
}

pub fn process_speaker_topology_with_callback(
    channel_name: &str,
    topology: &SpeakerTopology,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedSpeakerTopology,
    eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    process_speaker_topology_impl(
        channel_name,
        topology,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        SpeakerTopologyProcessingOptions {
            legacy_ordering: false,
            callback,
        },
    )
}

pub(super) fn process_speaker_topology_impl(
    channel_name: &str,
    group: &SpeakerTopology,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedSpeakerTopology,
    eq_resources: &EqResources,
    options: SpeakerTopologyProcessingOptions,
) -> Result<GroupProcessingResult> {
    group
        .validate()
        .map_err(|message| AutoeqError::InvalidConfiguration { message })?;
    // The configured optimizer range is the observation/evaluation band.  An
    // explicit correction-band policy narrows only where filters may be
    // optimized; keep the observation band for scoring and reporting.
    let [active_min_freq, active_max_freq] = room_config.optimizer.active_correction_band();
    if prepared.drivers.len() != group.drivers.len() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "prepared driver count {} does not match topology driver count {} for channel {}",
                prepared.drivers.len(),
                group.drivers.len(),
                channel_name
            ),
        });
    }
    let mut drivers = group
        .drivers
        .iter()
        .cloned()
        .zip(prepared.drivers.iter().cloned())
        .collect::<Vec<_>>();

    debug!("  Loaded {} driver measurements", drivers.len());

    // Legacy inputs retain the old inferred ordering. Explicit topology order is authoritative.
    if options.legacy_ordering {
        drivers.sort_by(|(_, a), (_, b)| {
            let get_mean = |c: &Curve| {
                let (passband, _) = detect_passband_and_mean(c);
                let (min_f, max_f) = passband.unwrap_or_else(|| {
                    let min_f = c.freq.iter().copied().fold(f64::INFINITY, f64::min);
                    let max_f = c.freq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    (min_f, max_f)
                });
                (min_f * max_f).sqrt()
            };
            get_mean(a)
                .partial_cmp(&get_mean(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let driver_ids = drivers
        .iter()
        .map(|(driver, _)| driver.id.clone())
        .collect::<Vec<_>>();
    let driver_bands = drivers
        .iter()
        .map(|(driver, _)| driver.crossover_band)
        .collect::<Vec<_>>();
    let driver_curves = drivers
        .into_iter()
        .map(|(_, curve)| curve)
        .collect::<Vec<_>>();
    let driver_phase_trustworthy = driver_curves
        .iter()
        .map(|curve| curve.phase.is_some())
        .collect::<Vec<_>>();

    let acoustic_bands = group
        .acoustic_bands()
        .map_err(|message| AutoeqError::InvalidConfiguration { message })?;
    let acoustic_band_count = acoustic_bands.len();

    // 3. Get crossover config. A topology containing one acoustic band (for
    // example a parallel woofer array) does not need a crossover.
    let crossover_config = if let Some(crossover_ref) = &group.crossover {
        Some(
            room_config
                .crossovers
                .as_ref()
                .and_then(|xovers| xovers.get(crossover_ref))
                .ok_or_else(|| AutoeqError::InvalidConfiguration {
                    message: format!("Crossover configuration '{}' not found", crossover_ref),
                })?,
        )
    } else if acoustic_band_count > 1 || options.legacy_ordering {
        return Err(AutoeqError::InvalidConfiguration {
            message:
                "Speaker topology with multiple acoustic bands requires crossover configuration"
                    .to_string(),
        });
    } else {
        None
    };

    // 4. Per-Driver Linearization (Pre-Correction)
    info!("  Linearizing {} drivers...", driver_curves.len());
    let mut optimization_bands = crossover_config
        .map(|crossover| {
            let acoustic_ranges = crossover::determine_optimization_bands(
                acoustic_bands.len(),
                room_config,
                crossover,
            );
            expand_acoustic_optimization_bands(
                &acoustic_bands,
                &acoustic_ranges,
                driver_curves.len(),
                (active_min_freq, active_max_freq),
            )
        })
        .unwrap_or_else(|| vec![(active_min_freq, active_max_freq,); driver_curves.len()]);
    for (band, explicit) in optimization_bands.iter_mut().zip(driver_bands) {
        if let Some(explicit) = explicit {
            *band = (
                explicit.min_hz.max(active_min_freq),
                explicit.max_hz.min(active_max_freq),
            );
            if band.0 >= band.1 {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "explicit driver band [{:.1}, {:.1}] Hz does not overlap optimizer range [{:.1}, {:.1}] Hz",
                        explicit.min_hz, explicit.max_hz, active_min_freq, active_max_freq
                    ),
                });
            }
        }
    }
    use ndarray::parallel::prelude::*;
    type DriverResult = Result<(
        Curve,
        Vec<math_audio_iir_fir::Biquad>,
        Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    )>;
    let driver_results: Vec<DriverResult> = driver_curves
            .par_iter()
            .enumerate()
            .map(|(i, curve)| {
                let (min_f, max_f) = optimization_bands[i];
                info!(
                    "    Driver {}: optimizing bandwidth {:.1}-{:.1} Hz",
                    i, min_f, max_f
                );

                let mut driver_opt_config = room_config.optimizer.clone();
                driver_opt_config.min_freq = min_f;
                driver_opt_config.max_freq = max_f;

                let result = eq::optimize_channel_eq_detailed(
                    curve,
                    &driver_opt_config,
                    Some(eq_resources),
                    sample_rate,
                )
                .map_err(|e| AutoeqError::OptimizationFailed {
                    message: format!("Linearization failed for driver {}: {}", i, e),
                })?;
                let filters = result.filters;
                let resp = response::compute_peq_complex_response(&filters, &curve.freq, sample_rate);
                let linear_curve = response::apply_complex_response(curve, &resp);
                Ok((linear_curve, filters, result.optimizer_evidence))
            })
            .collect();

    let mut linearized_drivers = Vec::with_capacity(driver_curves.len());
    let mut per_driver_filters = Vec::with_capacity(driver_curves.len());
    let mut optimizer_evidence = Vec::new();
    for res in driver_results {
        let (linear_curve, filters, ev) = res?;
        linearized_drivers.push(linear_curve);
        per_driver_filters.push(filters);
        optimizer_evidence.extend(ev);
    }

    let topology_bands = aggregate_topology_bands(
        group,
        &linearized_drivers,
        &driver_phase_trustworthy,
        sample_rate,
        &room_config.optimizer,
    )?;
    let acoustic_drivers = topology_bands.curves;
    let driver_band_indices = topology_bands.driver_band_indices;

    // 5. Setup Crossover Optimization
    let crossover_type: CrossoverType = crossover_config
        .map(|crossover| crossover.crossover_type.parse())
        .transpose()
        .map_err(|e: String| AutoeqError::InvalidConfiguration { message: e })?
        .unwrap_or(CrossoverType::None);

    let fixed_freqs: Option<Vec<f64>> = crossover_config.and_then(|crossover| {
        crossover
            .frequencies
            .clone()
            .or_else(|| crossover.frequency.map(|freq| vec![freq]))
    });

    // 6. Compute pre-score (using linearized drivers)
    let n_drivers = acoustic_drivers.len();
    let initial_gains = vec![0.0; n_drivers];
    let initial_xover_freqs = initial_crossover_frequencies(
        n_drivers,
        fixed_freqs.as_deref(),
        crossover_config.and_then(|crossover| crossover.frequency_range),
    );

    let driver_measurements: Vec<DriverMeasurement> = acoustic_drivers
        .iter()
        .map(|curve| DriverMeasurement {
            freq: curve.freq.clone(),
            spl: curve.spl.clone(),
            phase: curve.phase.clone(),
        })
        .collect();

    let initial_delays = vec![0.0; n_drivers];

    let pre_score = if n_drivers == 1 {
        flat_loss_score(
            &acoustic_drivers[0],
            room_config.optimizer.min_freq,
            room_config.optimizer.max_freq,
        )
    } else {
        let drivers_data = DriversLossData::new_ordered(driver_measurements, crossover_type);
        drivers_flat_loss(
            &drivers_data,
            &initial_gains,
            &initial_xover_freqs,
            Some(&initial_delays),
            sample_rate,
            room_config.optimizer.min_freq,
            room_config.optimizer.max_freq,
        )
    };

    // 7. Optimize Crossover (using linearized drivers)
    let level_reference_drivers = acoustic_drivers.clone();
    let (mut gains, mut delays, crossover_freqs, mut combined_curve, inversions) = if n_drivers == 1
    {
        (
            vec![0.0],
            vec![0.0],
            Vec::new(),
            acoustic_drivers[0].clone(),
            vec![false],
        )
    } else {
        crossover::optimize_crossover_ordered(
            acoustic_drivers,
            crossover_type,
            sample_rate,
            &room_config.optimizer,
            fixed_freqs,
            crossover_config.and_then(|crossover| crossover.frequency_range),
        )
        .map_err(|e| AutoeqError::OptimizationFailed {
            message: format!("Crossover optimization failed: {}", e),
        })?
    };

    if let Some(aligned) = crossover::align_two_band_target_levels(
        &level_reference_drivers,
        &mut gains,
        &mut delays,
        &crossover_freqs,
        &inversions,
        crossover_type,
        &room_config.optimizer,
        eq_resources,
        sample_rate,
        None,
    ) {
        combined_curve = aligned;
    }
    info!(
        "  Optimized crossover: freqs={:?}, gains={:?}, delays={:?}, inversions={:?}",
        crossover_freqs, gains, delays, inversions
    );

    let mut driver_gains = driver_band_indices
        .iter()
        .enumerate()
        .map(|(driver_index, &band_index)| {
            topology_bands.relative_gains[driver_index] + gains[band_index]
        })
        .collect::<Vec<_>>();
    let mut driver_delays = driver_band_indices
        .iter()
        .enumerate()
        .map(|(driver_index, &band_index)| {
            topology_bands.relative_delays[driver_index] + delays[band_index]
        })
        .collect::<Vec<_>>();
    let driver_inversions = driver_band_indices
        .iter()
        .enumerate()
        .map(|(driver_index, &band_index)| {
            topology_bands.relative_inversions[driver_index] ^ inversions[band_index]
        })
        .collect::<Vec<_>>();

    // 8. Global EQ (Optional Touch-up)
    // Run global EQ on the combined response to fix any remaining issues
    // but constrain it to be gentle if possible, or normal full optimization.
    // Keep the configured observation band for the before/after score.
    let min_freq = room_config.optimizer.min_freq;
    let max_freq = room_config.optimizer.max_freq;
    let pre_global_eq_score = flat_loss_score(&combined_curve, min_freq, max_freq);

    let global_result = eq::optimize_group_eq_with_upper_reference(
        &combined_curve,
        &room_config.optimizer,
        Some(eq_resources),
        sample_rate,
        options.callback,
    )
    .map_err(|e| AutoeqError::OptimizationFailed {
        message: format!(
            "Global EQ optimization failed for channel {}: {}",
            channel_name, e
        ),
    })?;
    let global_eq_filters = global_result.filters;
    let post_score = global_result.loss;
    let global_evidence_start = optimizer_evidence.len();
    optimizer_evidence.extend(global_result.optimizer_evidence);

    let global_resp = response::compute_peq_complex_response(
        &global_eq_filters,
        &combined_curve.freq,
        sample_rate,
    );
    let candidate_curve = response::apply_complex_response(&combined_curve, &global_resp);
    // Compare both candidates against one target-level reference. Mean-normalized
    // flatness cannot judge a correction of the bass/treble level relationship.
    let (acceptance_pre, acceptance_post) = eq::group_upper_reference_scores(
        &combined_curve,
        &candidate_curve,
        &room_config.optimizer,
        Some(eq_resources),
    )
    .unwrap_or((pre_global_eq_score, post_score));
    let (global_eq_filters, post_score, mut final_curve) =
        if eq_score_regressed(acceptance_pre, acceptance_post) {
            for evidence in &mut optimizer_evidence[global_evidence_start..] {
                evidence.selected_for_output = false;
            }
            warn!(
                "  Global EQ rejected for speaker group {}: target error {:.6} -> {:.6}",
                channel_name, acceptance_pre, acceptance_post
            );
            (Vec::new(), pre_global_eq_score, combined_curve.clone())
        } else {
            info!("  Optimized {} Global EQ filters", global_eq_filters.len());
            info!(
                "  Pre-score: {:.6}, Post-score: {:.6}",
                pre_global_eq_score, post_score
            );
            (global_eq_filters, post_score, candidate_curve)
        };

    // Shape EQ can change the band mean. Finish level calibration using the
    // actual corrected complex sum, without inserting any out-of-band filters.
    if let Some(aligned) = crossover::align_two_band_target_levels(
        &level_reference_drivers,
        &mut gains,
        &mut delays,
        &crossover_freqs,
        &inversions,
        crossover_type,
        &room_config.optimizer,
        eq_resources,
        sample_rate,
        Some(&global_eq_filters),
    ) {
        combined_curve = aligned;
        let response = response::compute_peq_complex_response(
            &global_eq_filters,
            &combined_curve.freq,
            sample_rate,
        );
        final_curve = response::apply_complex_response(&combined_curve, &response);
        for (driver_index, &band_index) in driver_band_indices.iter().enumerate() {
            driver_gains[driver_index] =
                topology_bands.relative_gains[driver_index] + gains[band_index];
            driver_delays[driver_index] =
                topology_bands.relative_delays[driver_index] + delays[band_index];
        }
    }

    // 9. Build Output DSP Chain
    // We now have per-driver filters AND global filters.

    // Prepare display curves (raw drivers extended)
    let driver_curves_for_display: Vec<Curve> = driver_curves
        .iter()
        .map(output::extend_curve_to_full_range)
        .collect();
    // Record each driver's measured span so plots clip the raw measurement
    // where the extension above continues past it for DSP replay.
    let driver_measured_bands: Vec<[f64; 2]> = driver_curves
        .iter()
        .map(|curve| {
            let last = curve.freq.len() - 1;
            [curve.freq[0], curve.freq[last]]
        })
        .collect();

    let mut chain = output::build_topology_dsp_chain_with_curves(
        channel_name,
        &driver_ids,
        &driver_band_indices,
        &driver_gains,
        &driver_delays,
        &driver_inversions,
        &crossover_freqs,
        crossover_type.to_plugin_string(),
        &global_eq_filters,
        &per_driver_filters,
        &driver_curves_for_display,
        Some(&driver_measured_bands),
    );

    // Detect passband
    let (norm_range, _passband_mean) = detect_passband_and_mean(&combined_curve);

    // Extend curves for display
    let display_initial = output::extend_curve_to_full_range(&combined_curve);
    let display_resp = response::compute_peq_complex_response(
        &global_eq_filters,
        &display_initial.freq,
        sample_rate,
    );
    let display_final = response::apply_complex_response(&display_initial, &display_resp);

    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;

    chain.initial_curve = Some(initial_data.clone());
    chain.final_curve = Some(final_data.clone());
    chain.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    chain.target_curve = eq::group_upper_reference_target(
        &combined_curve,
        &room_config.optimizer,
        Some(eq_resources),
    )
    .map(|target| (&target).into());

    // Use the active correction support for level alignment. The score above
    // still covers the configured observation band.
    let min_freq = active_min_freq;
    let max_freq = active_max_freq;
    let freqs_f32: Vec<f32> = combined_curve.freq.iter().map(|&f| f as f32).collect();
    let spl_f32: Vec<f32> = combined_curve.spl.iter().map(|&s| s as f32).collect();
    let mean_spl = compute_average_response(
        &freqs_f32,
        &spl_f32,
        Some((min_freq as f32, max_freq as f32)),
    ) as f64;

    Ok((
        chain,
        pre_score,
        post_score,
        combined_curve.clone(),
        final_curve,
        global_eq_filters,
        mean_spl,
        None, // No single WAV for speaker groups
        None, // IIR-only for speaker groups
        optimizer_evidence,
    ))
}

/// Process multi-subwoofer group
///
/// Returns: (DSP chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms)
pub fn process_multisub_group(
    channel_name: &str,
    group: &MultiSubGroup,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedMultiSubGroup,
    eq_resources: &EqResources,
    flat_eq_resources: &EqResources,
) -> Result<GroupProcessingResult> {
    process_multisub_group_with_callback(
        channel_name,
        group,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        flat_eq_resources,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn process_multisub_group_with_callback(
    channel_name: &str,
    group: &MultiSubGroup,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedMultiSubGroup,
    eq_resources: &EqResources,
    flat_eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    let mut bounded_room_config = room_config.clone();
    let band_curves = prepared
        .seat_measurements
        .as_ref()
        .map(|seats| seats.iter().flatten().cloned().collect::<Vec<_>>())
        .unwrap_or_else(|| prepared.subwoofers.clone());
    bounded_room_config.optimizer = sub_optimizer_config(&band_curves, &room_config.optimizer);
    let room_config = &bounded_room_config;

    if prepared.subwoofers.len() != group.subwoofers.len() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "prepared subwoofer count {} does not match group source count {} for channel {}",
                prepared.subwoofers.len(),
                group.subwoofers.len(),
                channel_name
            ),
        });
    }
    // All-pass fitting is phase-sensitive even when the later dispatch uses
    // the legacy multiseat branch. Admit it before any such branch runs.
    if group.allpass_optimization && !group.joint_optimization {
        let seats = prepared
            .seat_measurements
            .as_ref()
            .and_then(|matrix| matrix.first())
            .map_or(1, Vec::len);
        let trusted = multisub::timing_scopes_are_shared(
            prepared.reference_scope.as_deref(),
            prepared.subwoofers.len(),
            seats,
        );
        if !trusted {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "all-pass multi-sub processing for '{channel_name}' requires a shared timing reference for every source and seat; no alternate optimizer was run"
                ),
            });
        }
    }
    // Joint mode explicitly selects a different array objective. Legacy
    // multi-seat settings must not intercept that selection (or its refusals).
    if let Some(multi_seat_config) = room_config
        .optimizer
        .multi_seat
        .as_ref()
        .filter(|config| config.enabled && !group.joint_optimization)
    {
        match prepared.seat_measurements.clone() {
            Some(seat_measurements) => {
                // Legacy MSO also fits coherent gains and delays. Phase columns
                // without a common capture reference cannot support that search.
                let seat_count = seat_measurements.first().map_or(0, Vec::len);
                let shared_timing = multisub::timing_scopes_are_shared(
                    prepared.reference_scope.as_deref(),
                    prepared.subwoofers.len(),
                    seat_count,
                );
                let phase_available = seat_measurements.len() == prepared.subwoofers.len()
                    && seat_measurements.iter().all(|seats| {
                        seats.len() == seat_count && seats.iter().all(|curve| curve.phase.is_some())
                    });
                if !shared_timing || !phase_available {
                    return Err(AutoeqError::InvalidConfiguration {
                        message: format!(
                            "legacy multi-seat multi-sub processing for '{channel_name}' requires a shared timing reference within every seat and phase on every input; no alternate optimizer was run"
                        ),
                    });
                }
                let context = MultiSubExecutionContext {
                    channel_name,
                    group,
                    room_config,
                    multi_seat_config,
                    sample_rate,
                    prepared,
                    eq_resources,
                    flat_eq_resources,
                };
                return process_multisub_group_multiseat(&context, seat_measurements, callback);
            }
            None => warn!(
                "  Multi-seat optimization is enabled for multi-sub group '{}' but subwoofer sources do not contain at least two seat measurements each; using single-seat multi-sub path",
                group.name
            ),
        }
    }

    // An explicit joint request cannot be satisfied by a different optimizer.
    if group.joint_optimization && prepared.seat_measurements.is_none() {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "joint multi-sub selected for '{}' requires a per-seat matrix; no alternate optimizer was run",
                group.name
            ),
        });
    }
    let joint_scope_ready = group.joint_optimization && prepared.seat_measurements.is_some();
    let (joint_callback, callback) = if joint_scope_ready {
        match callback {
            Some(callback) => {
                let shared = std::sync::Arc::new(std::sync::Mutex::new(callback));
                let wrap = |shared: std::sync::Arc<std::sync::Mutex<OptimProgressCallback>>| -> OptimProgressCallback {
                    Box::new(move |iteration, loss, preference| {
                        let mut callback = shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        callback(iteration, loss, preference)
                    })
                };
                (Some(wrap(shared.clone())), Some(wrap(shared)))
            }
            None => (None, None),
        }
    } else {
        (None, callback)
    };
    let mut joint_details = None;
    let (result, combined_response, allpass_filters) = if joint_scope_ready {
        // Joint coherent optimization over the transfer matrix; the
        // downstream shared residual EQ stage runs unchanged. An
        // unverified timing scope refuses the coherent result before any
        // array search runs, including searches by alternate optimizers.
        info!("  Using joint coherent multi-sub optimization");
        match multisub::process_joint_sub_group_detailed_with_callback(
            channel_name,
            group,
            room_config,
            sample_rate,
            prepared,
            prepared.reference_scope.clone(),
            joint_callback,
        ) {
            Ok((base, combined, details)) => {
                joint_details = Some(details);
                (base, combined, None)
            }
            Err(other) => {
                return Err(other);
            }
        }
    } else if group.allpass_optimization {
        // All-pass enhanced optimization
        info!("  Using all-pass enhanced multi-sub optimization");
        let ap_result = multisub::optimize_multisub_with_allpass(
            &prepared.subwoofers,
            &room_config.optimizer,
            sample_rate,
        )
        .map_err(|e| AutoeqError::OptimizationFailed {
            message: format!("Multi-sub all-pass optimization failed: {}", e),
        })?;

        for (i, (freq, q)) in ap_result.allpass_filters.iter().enumerate() {
            info!(
                "  Sub {}: gain={:.1} dB, delay={:.1} ms, all-pass: {:.0} Hz Q={:.2}",
                i, ap_result.base.gains[i], ap_result.base.delays[i], freq, q
            );
        }

        (
            ap_result.base,
            ap_result.combined_response,
            Some(ap_result.allpass_filters),
        )
    } else {
        // Standard gain + delay optimization
        let detailed = multisub::optimize_multisub_detailed(
            &prepared.subwoofers,
            &room_config.optimizer,
            sample_rate,
        )
        .map_err(|e| AutoeqError::OptimizationFailed {
            message: format!("Multi-sub optimization failed: {}", e),
        })?;
        (detailed.base, detailed.combined_response, None)
    };
    let combined_curve = combined_response.spatial_magnitude;
    let primary_curve = combined_response.primary_seat_complex;

    info!(
        "  Multi-sub optimization: gains={:?}, delays={:?} ms",
        result.gains, result.delays
    );

    // Bound the shared sub EQ to the trustworthy acoustic passband so the
    // steep measurement roll-off above it cannot join the normalization
    // reference or the flatness fit (which otherwise trades useful bass for
    // stopband boost).
    let mut sub_eq_config = room_config.optimizer.clone();
    let bounded_max =
        crate::config_adapter::bounded_sub_eq_max(&combined_curve, &room_config.optimizer);
    if bounded_max < sub_eq_config.max_freq {
        info!(
            "  Multi-sub shared EQ: bounding optimizer band [{:.1}, {:.1}] Hz to final useful sub response at {:.1} Hz",
            sub_eq_config.min_freq, sub_eq_config.max_freq, bounded_max
        );
        sub_eq_config.max_freq = bounded_max;
    }
    let multisub_eq_optimizer = eq::resolve_multi_measurement_auto_optimizer_config(
        std::slice::from_ref(&combined_curve),
        &sub_eq_config,
        eq::MultiEqAutoOptimizerContext::sub_channel(),
    );
    let pre_score = flat_loss_score(
        &combined_curve,
        sub_eq_config.min_freq,
        sub_eq_config.max_freq,
    );
    let mut eq_result = match callback {
        Some(callback) => eq::optimize_channel_eq_with_callback_detailed(
            &combined_curve,
            &multisub_eq_optimizer,
            Some(eq_resources),
            sample_rate,
            callback,
        ),
        None => eq::optimize_channel_eq_detailed(
            &combined_curve,
            &multisub_eq_optimizer,
            Some(eq_resources),
            sample_rate,
        ),
    }
    .map_err(|e| AutoeqError::OptimizationFailed {
        message: format!("EQ optimization failed for multi-sub sum: {}", e),
    })?;
    let shared_eq_rejection_reason = if let Some(details) = &joint_details {
        eq::protect_shared_eq_seats(
            &mut eq_result,
            &combined_curve,
            &details.per_seat_post,
            &multisub_eq_optimizer,
            eq_resources,
            sample_rate,
        )
        .map_err(|error| AutoeqError::OptimizationFailed {
            message: format!("shared multi-sub EQ acceptance failed: {error}"),
        })?
    } else {
        None
    };
    let eq_filters = eq_result.filters;
    let post_score = eq_result.loss;
    let optimizer_evidence = eq_result.optimizer_evidence;

    info!(
        "  Global EQ: {} filters, score={:.6}",
        eq_filters.len(),
        post_score
    );

    let driver_curves_for_display: Vec<Curve> = prepared
        .subwoofers
        .iter()
        .map(output::extend_curve_to_full_range)
        .collect();
    let driver_display_ref = Some(driver_curves_for_display.as_slice());

    let mut chain = output::build_multisub_dsp_chain_with_allpass(
        channel_name,
        &group.name,
        prepared.subwoofers.len(),
        &result.gains,
        &result.delays,
        &eq_filters,
        None,
        None,
        driver_display_ref,
        allpass_filters.as_deref(),
        sample_rate,
    );

    let iir_resp =
        response::compute_peq_complex_response(&eq_filters, &combined_curve.freq, sample_rate);
    let final_curve = response::apply_complex_response(&combined_curve, &iir_resp);
    let final_primary_curve = primary_curve.as_ref().map(|primary| {
        let response =
            response::compute_peq_complex_response(&eq_filters, &primary.freq, sample_rate);
        response::apply_complex_response(primary, &response)
    });

    // Detect passband for normalization (used for display curves)
    let (norm_range, _passband_mean) = detect_passband_and_mean(&combined_curve);

    // Level alignment follows the active correction support; the pre/post
    // score remains evaluated over the configured observation band.
    let [min_freq, max_freq] = room_config.optimizer.active_correction_band();
    let freqs_f32: Vec<f32> = combined_curve.freq.iter().map(|&f| f as f32).collect();
    let spl_f32: Vec<f32> = combined_curve.spl.iter().map(|&s| s as f32).collect();
    let mean_spl = compute_average_response(
        &freqs_f32,
        &spl_f32,
        Some((min_freq as f32, max_freq as f32)),
    ) as f64;

    // Extend curves to 20 Hz – 20 kHz for display output
    let display_initial = output::extend_curve_to_full_range(&combined_curve);
    let display_resp =
        response::compute_peq_complex_response(&eq_filters, &display_initial.freq, sample_rate);
    let display_final = response::apply_complex_response(&display_initial, &display_resp);

    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;

    chain.initial_curve = Some(initial_data.clone());
    chain.final_curve = Some(final_data.clone());
    chain.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    if let Some(details) = &joint_details {
        chain.joint_sub = Some(multisub::joint_sub_diagnostics(
            details,
            &eq_filters,
            sample_rate,
            [min_freq, max_freq],
            &chain,
        )?);
        if let Some(report) = &mut chain.joint_sub {
            report.shared_eq_rejection_reason = shared_eq_rejection_reason;
        }
    }

    Ok((
        chain,
        pre_score,
        post_score,
        primary_curve.unwrap_or_else(|| combined_curve.clone()),
        final_primary_curve.unwrap_or(final_curve),
        eq_filters,
        mean_spl,
        None, // No single WAV for multi-sub groups
        None, // IIR-only for multi-sub groups
        optimizer_evidence,
    ))
}

pub(super) fn process_multisub_group_multiseat(
    context: &MultiSubExecutionContext<'_>,
    seat_measurements: Vec<Vec<Curve>>,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    let MultiSubExecutionContext {
        channel_name,
        group,
        room_config,
        multi_seat_config,
        sample_rate,
        prepared,
        eq_resources,
        flat_eq_resources,
    } = *context;
    let subwoofer_curves = &prepared.subwoofers;
    let seat_count = seat_measurements.first().map(Vec::len).unwrap_or_default();
    let phase_trustworthy = seat_measurements
        .iter()
        .flatten()
        .all(|curve| curve.phase.is_some());
    let primary_seat = multi_seat_config
        .primary_seat
        .min(seat_count.saturating_sub(1));
    let peq_config = multiseat_peq_config(multi_seat_config, seat_count);
    let min_freq = room_config.optimizer.min_freq;
    let max_freq = room_config.optimizer.max_freq;
    let [active_min_freq, active_max_freq] = room_config.optimizer.active_correction_band();
    let mut optimizer_evidence = Vec::new();

    let raw_measurements = MultiSeatMeasurements::new(seat_measurements.clone())?;
    let raw_identity = identity_multiseat_result(&raw_measurements, multi_seat_config);
    let raw_seat_curves = multiseat::compute_multiseat_combined_curves(
        &raw_measurements,
        &raw_identity,
        (min_freq, max_freq),
        sample_rate,
    )?;
    let raw_combined_curve = average_power_curve(&raw_seat_curves)?;
    let raw_primary_curve = phase_trustworthy.then(|| raw_seat_curves[primary_seat].clone());
    let pre_score = flat_loss_score(&raw_combined_curve, min_freq, max_freq);

    let per_sub_filters = if multi_seat_config.per_sub_peq {
        let mut filters = Vec::with_capacity(seat_measurements.len());
        for (sub_idx, sub_curves) in seat_measurements.iter().enumerate() {
            info!(
                "  Multi-seat per-sub PEQ: optimizing sub {} across {} seats ({:?})",
                sub_idx, seat_count, peq_config.strategy
            );
            let result = eq::optimize_channel_eq_multi_with_auto_optimizer_detailed(
                sub_curves,
                &room_config.optimizer,
                &peq_config,
                Some(flat_eq_resources),
                sample_rate,
                eq::MultiEqAutoOptimizerContext::sub_channel(),
            )
            .map_err(|e| AutoeqError::OptimizationFailed {
                message: format!("Per-sub multi-seat PEQ failed for sub {}: {}", sub_idx, e),
            })?;
            let sub_filters = result.filters;
            let sub_loss = result.loss;
            optimizer_evidence.extend(result.optimizer_evidence);
            info!(
                "  Sub {} per-seat PEQ: {} filters, loss={:.6}",
                sub_idx,
                sub_filters.len(),
                sub_loss
            );
            filters.push(sub_filters);
        }
        filters
    } else {
        vec![Vec::new(); seat_measurements.len()]
    };

    let corrected_measurements =
        apply_per_sub_filters(&seat_measurements, &per_sub_filters, sample_rate);
    let measurements = MultiSeatMeasurements::new(corrected_measurements)?;
    let mso_result =
        if multi_seat_config.strategy == roomeq_model::MultiSeatStrategy::ContinuousArea {
            multiseat::optimize_multiseat_continuous_area(
                &measurements,
                multi_seat_config,
                (active_min_freq, active_max_freq),
                sample_rate,
            )?
        } else {
            multiseat::optimize_multiseat(
                &measurements,
                multi_seat_config,
                (active_min_freq, active_max_freq),
                sample_rate,
            )?
        };
    info!(
        "  Multi-seat multi-sub optimization: gains={:?}, delays={:?} ms, polarities={:?}",
        mso_result.gains, mso_result.delays, mso_result.polarities
    );

    for (sub_idx, filters) in mso_result.allpass_filters.iter().enumerate() {
        for (filter_idx, (freq, q)) in filters.iter().enumerate() {
            info!(
                "  Sub {} all-pass {}: {:.0} Hz Q={:.2}",
                sub_idx, filter_idx, freq, q
            );
        }
    }

    let combined_seat_curves = multiseat::compute_multiseat_combined_curves(
        &measurements,
        &mso_result,
        (
            room_config.optimizer.min_freq,
            room_config.optimizer.max_freq,
        ),
        sample_rate,
    )?;
    let combined_curve = average_power_curve(&combined_seat_curves)?;
    let primary_curve = phase_trustworthy.then(|| combined_seat_curves[primary_seat].clone());

    let mut global_evidence_start = None;
    let mut eq_filters = if multi_seat_config.global_eq {
        let result = match callback {
            Some(callback) => {
                eq::optimize_channel_eq_multi_with_auto_optimizer_and_callback_detailed(
                    &combined_seat_curves,
                    &room_config.optimizer,
                    &peq_config,
                    Some(eq_resources),
                    sample_rate,
                    eq::MultiEqAutoOptimizerContext::sub_channel(),
                    callback,
                )
            }
            None => eq::optimize_channel_eq_multi_with_auto_optimizer_detailed(
                &combined_seat_curves,
                &room_config.optimizer,
                &peq_config,
                Some(eq_resources),
                sample_rate,
                eq::MultiEqAutoOptimizerContext::sub_channel(),
            ),
        }
        .map_err(|e| AutoeqError::OptimizationFailed {
            message: format!("Global multi-seat EQ failed for multi-sub sum: {}", e),
        })?;
        let filters = result.filters;
        let loss = result.loss;
        global_evidence_start = Some(optimizer_evidence.len());
        optimizer_evidence.extend(result.optimizer_evidence);
        info!(
            "  Global multi-seat EQ: {} filters, score={:.6}",
            filters.len(),
            loss
        );
        filters
    } else {
        // Multi-seat gain/delay optimization does not currently expose an
        // iterative hook. Still report its realized loss so callers never
        // lose an explicitly supplied progress callback silently.
        if let Some(mut callback) = callback {
            let realized_loss = flat_loss_score(&combined_curve, min_freq, max_freq);
            let _ = callback(0, realized_loss, None);
        }
        Vec::new()
    };

    let (norm_range, _passband_mean) = detect_passband_and_mean(&combined_curve);

    let global_eq_pre_score = flat_loss_score(&combined_curve, min_freq, max_freq);
    let iir_resp =
        response::compute_peq_complex_response(&eq_filters, &combined_curve.freq, sample_rate);
    let mut final_curve = response::apply_complex_response(&combined_curve, &iir_resp);
    let mut final_primary_curve = primary_curve.as_ref().map(|primary| {
        let response =
            response::compute_peq_complex_response(&eq_filters, &primary.freq, sample_rate);
        response::apply_complex_response(primary, &response)
    });
    let mut post_score = flat_loss_score(&final_curve, min_freq, max_freq);
    if multi_seat_config.global_eq && eq_score_regressed(global_eq_pre_score, post_score) {
        if let Some(start) = global_evidence_start {
            for evidence in &mut optimizer_evidence[start..] {
                evidence.selected_for_output = false;
            }
        }
        warn!(
            "  Global multi-seat EQ rejected for multi-sub sum: flat loss {:.6} -> {:.6}",
            global_eq_pre_score, post_score
        );
        eq_filters.clear();
        final_curve = combined_curve.clone();
        final_primary_curve = primary_curve.clone();
        post_score = global_eq_pre_score;
    }
    let freqs_f32: Vec<f32> = combined_curve.freq.iter().map(|&f| f as f32).collect();
    let spl_f32: Vec<f32> = combined_curve.spl.iter().map(|&s| s as f32).collect();
    let mean_spl = compute_average_response(
        &freqs_f32,
        &spl_f32,
        Some((min_freq as f32, max_freq as f32)),
    ) as f64;

    let driver_curves_for_display: Vec<Curve> = subwoofer_curves
        .iter()
        .map(output::extend_curve_to_full_range)
        .collect();
    let driver_display_ref = Some(driver_curves_for_display.as_slice());

    let mut chain = output::build_multisub_dsp_chain_advanced(
        channel_name,
        &group.name,
        subwoofer_curves.len(),
        &mso_result.gains,
        &mso_result.delays,
        &eq_filters,
        None,
        None,
        driver_display_ref,
        Some(&per_sub_filters),
        Some(&mso_result.polarities),
        Some(&mso_result.allpass_filters),
        sample_rate,
    );

    let display_initial = output::extend_curve_to_full_range(&combined_curve);
    let display_resp =
        response::compute_peq_complex_response(&eq_filters, &display_initial.freq, sample_rate);
    let display_final = response::apply_complex_response(&display_initial, &display_resp);

    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;

    chain.initial_curve = Some(initial_data.clone());
    chain.final_curve = Some(final_data.clone());
    chain.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    Ok((
        chain,
        pre_score,
        post_score,
        raw_primary_curve.unwrap_or(raw_combined_curve),
        final_primary_curve.unwrap_or(final_curve),
        eq_filters,
        mean_spl,
        None,
        None,
        optimizer_evidence,
    ))
}

/// Process DBA configuration
///
/// Returns: (DSP chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms)
pub fn process_dba(
    channel_name: &str,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &DbaPreparedInput,
    eq_resources: &EqResources,
) -> Result<GroupProcessingResult> {
    process_dba_with_callback(
        channel_name,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        None,
    )
}

pub fn process_dba_with_callback(
    channel_name: &str,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &DbaPreparedInput,
    eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    let mut bounded_room_config = room_config.clone();
    bounded_room_config.optimizer = sub_optimizer_config(
        &prepared
            .front
            .iter()
            .chain(&prepared.rear)
            .cloned()
            .collect::<Vec<_>>(),
        &room_config.optimizer,
    );
    let room_config = &bounded_room_config;

    let dba_result = dba::optimize_dba_detailed(prepared, &room_config.optimizer, sample_rate)
        .map_err(|e| AutoeqError::OptimizationFailed {
            message: format!("DBA optimization failed: {}", e),
        })?;
    let result = dba_result.driver;
    let combined_curve = dba_result.combined_curve;
    let mut optimizer_evidence = vec![dba_result.optimizer_evidence];

    info!(
        "  DBA Optimization: Front Gain={:.2}dB, Rear Gain={:.2}dB, Rear Delay={:.2}ms",
        result.gains[0], result.gains[1], result.delays[1]
    );

    let eq_result = match callback {
        Some(callback) => eq::optimize_channel_eq_with_callback_detailed(
            &combined_curve,
            &room_config.optimizer,
            Some(eq_resources),
            sample_rate,
            callback,
        ),
        None => eq::optimize_channel_eq_detailed(
            &combined_curve,
            &room_config.optimizer,
            Some(eq_resources),
            sample_rate,
        ),
    }
    .map_err(|e| AutoeqError::OptimizationFailed {
        message: format!("EQ optimization failed for DBA sum: {}", e),
    })?;
    let min_score_freq = room_config.optimizer.min_freq;
    let max_score_freq = room_config.optimizer.max_freq;
    let pre_score = flat_loss_score(&combined_curve, min_score_freq, max_score_freq);
    let mut eq_filters = eq_result.filters;
    let mut eq_evidence = eq_result.optimizer_evidence;
    let candidate_resp =
        response::compute_peq_complex_response(&eq_filters, &combined_curve.freq, sample_rate);
    let mut final_curve = response::apply_complex_response(&combined_curve, &candidate_resp);
    let mut post_score = flat_loss_score(&final_curve, min_score_freq, max_score_freq);
    if eq_score_regressed(pre_score, post_score) {
        for evidence in &mut eq_evidence {
            evidence.selected_for_output = false;
        }
        warn!(
            " Global EQ rejected DBA channel {}: flat loss {:.6} -> {:.6}",
            channel_name, pre_score, post_score
        );
        eq_filters.clear();
        final_curve = combined_curve.clone();
        post_score = pre_score;
    }
    optimizer_evidence.extend(eq_evidence);

    info!(
        "  Global EQ: {} filters, score={:.6}",
        eq_filters.len(),
        post_score
    );

    // Load front/rear array curves for per-driver display
    // DBA has 2 "drivers": front aggregate and rear aggregate
    let driver_display_ref = match (
        dba::sum_array_response(&prepared.front),
        dba::sum_array_response(&prepared.rear),
    ) {
        (Ok(front), Ok(rear)) => Some(vec![
            output::extend_curve_to_full_range(&front),
            output::extend_curve_to_full_range(&rear),
        ]),
        _ => None,
    };
    let driver_display_slice = driver_display_ref.as_deref();

    let mut chain = output::build_dba_dsp_chain_with_curves(
        channel_name,
        &result.gains,
        &result.delays,
        &eq_filters,
        None,
        None,
        driver_display_slice,
    );

    // Detect passband for normalization (used for display curves)
    let (norm_range, _passband_mean) = detect_passband_and_mean(&combined_curve);

    // Level alignment follows the active correction support; the pre/post
    // score remains evaluated over the configured observation band.
    let [min_freq, max_freq] = room_config.optimizer.active_correction_band();
    let freqs_f32: Vec<f32> = combined_curve.freq.iter().map(|&f| f as f32).collect();
    let spl_f32: Vec<f32> = combined_curve.spl.iter().map(|&s| s as f32).collect();
    let mean_spl = compute_average_response(
        &freqs_f32,
        &spl_f32,
        Some((min_freq as f32, max_freq as f32)),
    ) as f64;

    // Extend curves to 20 Hz – 20 kHz for display output
    let display_initial = output::extend_curve_to_full_range(&combined_curve);
    let display_resp =
        response::compute_peq_complex_response(&eq_filters, &display_initial.freq, sample_rate);
    let display_final = response::apply_complex_response(&display_initial, &display_resp);

    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;

    chain.initial_curve = Some(initial_data.clone());
    chain.final_curve = Some(final_data.clone());
    chain.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    Ok((
        chain,
        pre_score,
        post_score,
        combined_curve.clone(),
        final_curve,
        eq_filters,
        mean_spl,
        None, // No single WAV for DBA
        None, // IIR-only for DBA
        optimizer_evidence,
    ))
}

/// Process Gradient Cardioid configuration
///
/// Returns: (DSP chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms)
pub fn process_cardioid(
    channel_name: &str,
    config: &CardioidConfig,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedCardioidInput,
    eq_resources: &EqResources,
) -> Result<GroupProcessingResult> {
    process_cardioid_with_callback(
        channel_name,
        config,
        room_config,
        sample_rate,
        prepared,
        eq_resources,
        None,
    )
}

pub fn process_cardioid_with_callback(
    channel_name: &str,
    config: &CardioidConfig,
    room_config: &RoomConfig,
    sample_rate: f64,
    prepared: &PreparedCardioidInput,
    eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
) -> Result<GroupProcessingResult> {
    let mut bounded_room_config = room_config.clone();
    bounded_room_config.optimizer = sub_optimizer_config(
        &[prepared.front.clone(), prepared.rear.clone()],
        &room_config.optimizer,
    );
    let room_config = &bounded_room_config;

    let front_curve = prepared.front.clone();
    let rear_curve = prepared.rear.clone();
    if front_curve.phase.is_none() || rear_curve.phase.is_none() {
        return Err(AutoeqError::InvalidMeasurement {
            message: "Cardioid processing requires measured phase for front and rear drivers"
                .to_string(),
        });
    }
    if rear_curve.freq.first() > front_curve.freq.first()
        || rear_curve.freq.last() < front_curve.freq.last()
    {
        return Err(AutoeqError::InvalidMeasurement {
            message: "Cardioid rear measurement must cover the full front frequency span"
                .to_string(),
        });
    }
    let grid = crate::topology::shared_measurement_grid(&[&front_curve, &rear_curve]).ok_or_else(
        || AutoeqError::InvalidMeasurement {
            message: "Cardioid measurements lack common frequency support".into(),
        },
    )?;
    let front_curve = autoeq_core::interpolate_log_space(&grid, &front_curve);
    let rear_curve = autoeq_core::interpolate_log_space(&grid, &rear_curve);

    // 2. Calculate Delay
    let delay_ms = config.separation_meters / 343.0 * 1000.0;
    info!(
        "  Cardioid: Separation {:.2}m -> Delay {:.2}ms",
        config.separation_meters, delay_ms
    );

    // 3. Simulate Combined Response
    use num_complex::Complex;
    let n_points = front_curve.freq.len();
    let mut combined_complex = Vec::with_capacity(n_points);
    let front_phase =
        front_curve
            .phase
            .as_ref()
            .ok_or_else(|| AutoeqError::InvalidMeasurement {
                message: "Cardioid front phase missing after validation".to_string(),
            })?;
    let rear_phase = rear_curve
        .phase
        .as_ref()
        .ok_or_else(|| AutoeqError::InvalidMeasurement {
            message: "Cardioid rear phase missing after interpolation".to_string(),
        })?;

    for i in 0..n_points {
        let f = front_curve.freq[i];
        let omega = 2.0 * std::f64::consts::PI * f;

        // Front
        let f_mag = 10.0_f64.powf(front_curve.spl[i] / 20.0);
        let f_phi = front_phase[i].to_radians();
        let f_c = Complex::from_polar(f_mag, f_phi);

        // Rear (Inverted + Delayed)
        let r_mag = 10.0_f64.powf(rear_curve.spl[i] / 20.0);
        let r_phi_meas = rear_phase[i].to_radians();

        // Delay phase shift: -omega * delay
        let delay_s = delay_ms / 1000.0;
        let delay_phi = -omega * delay_s;

        // Inversion: +180 deg (PI rad)
        let invert_phi = std::f64::consts::PI;

        let r_phi_total = r_phi_meas + delay_phi + invert_phi;
        let r_c = Complex::from_polar(r_mag, r_phi_total);

        let sum = f_c + r_c;
        combined_complex.push(sum);
    }

    let combined_curve = Curve {
        resolution: autoeq_core::resolution::MeasurementResolution::combine([
            front_curve.retained_resolution(),
            rear_curve.retained_resolution(),
        ]),
        freq: front_curve.freq.clone(),
        spl: ndarray::Array1::from_iter(
            combined_complex
                .iter()
                .map(|z| 20.0 * z.norm().max(1e-12).log10()),
        ),
        phase: Some(ndarray::Array1::from_iter(
            combined_complex.iter().map(|z| z.arg().to_degrees()),
        )),
        ..Default::default()
    };

    // 4. Optimize EQ
    let min_freq = room_config.optimizer.min_freq;
    let max_freq = room_config.optimizer.max_freq;
    let pre_score = flat_loss_score(&combined_curve, min_freq, max_freq);

    let eq_result = match callback {
        Some(callback) => eq::optimize_channel_eq_with_callback_detailed(
            &combined_curve,
            &room_config.optimizer,
            Some(eq_resources),
            sample_rate,
            callback,
        ),
        None => eq::optimize_channel_eq_detailed(
            &combined_curve,
            &room_config.optimizer,
            Some(eq_resources),
            sample_rate,
        ),
    }
    .map_err(|e| AutoeqError::OptimizationFailed {
        message: format!("EQ optimization failed for Cardioid sum: {}", e),
    })?;
    let eq_filters = eq_result.filters;
    let mut optimizer_evidence = eq_result.optimizer_evidence;
    let candidate_resp =
        response::compute_peq_complex_response(&eq_filters, &combined_curve.freq, sample_rate);
    let candidate_curve = response::apply_complex_response(&combined_curve, &candidate_resp);
    let candidate_flat_score = flat_loss_score(&candidate_curve, min_freq, max_freq);

    let (eq_filters, post_score, final_curve) =
        if eq_score_regressed(pre_score, candidate_flat_score) {
            for evidence in &mut optimizer_evidence {
                evidence.selected_for_output = false;
            }
            warn!(
                "  Global EQ rejected for Cardioid sum {}: flat loss {:.6} -> {:.6}",
                channel_name, pre_score, candidate_flat_score
            );
            (Vec::new(), pre_score, combined_curve.clone())
        } else {
            info!(
                "  Global EQ: {} filters, pre={:.6}, post={:.6}",
                eq_filters.len(),
                pre_score,
                candidate_flat_score
            );
            (eq_filters, candidate_flat_score, candidate_curve)
        };

    // 5. Build Output Chain
    // Prepare display curves
    let driver_curves_for_display = vec![
        output::extend_curve_to_full_range(&front_curve),
        output::extend_curve_to_full_range(&rear_curve),
    ];

    let mut chain = output::build_cardioid_dsp_chain_with_curves(
        channel_name,
        &[0.0, 0.0],      // Gains (0 for now)
        &[0.0, delay_ms], // Delays
        &eq_filters,
        None,
        None,
        Some(&driver_curves_for_display),
    );

    // Populate initial/final curves in chain
    let (norm_range, _) = detect_passband_and_mean(&combined_curve);
    let display_initial = output::extend_curve_to_full_range(&combined_curve);
    let display_resp =
        response::compute_peq_complex_response(&eq_filters, &display_initial.freq, sample_rate);
    let display_final = response::apply_complex_response(&display_initial, &display_resp);

    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;

    chain.initial_curve = Some(initial_data.clone());
    chain.final_curve = Some(final_data.clone());
    chain.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    // Mean SPL
    let freqs_f32: Vec<f32> = combined_curve.freq.iter().map(|&f| f as f32).collect();
    let spl_f32: Vec<f32> = combined_curve.spl.iter().map(|&s| s as f32).collect();
    let mean_spl = compute_average_response(
        &freqs_f32,
        &spl_f32,
        Some((min_freq as f32, max_freq as f32)),
    ) as f64;

    Ok((
        chain,
        pre_score,
        post_score,
        combined_curve,
        final_curve,
        eq_filters,
        mean_spl,
        None,
        None, // IIR-only for cardioid
        optimizer_evidence,
    ))
}
