
use super::super::seat_response::render_mso_seat_responses;
use super::helpers::mean_band_level;
use super::optimize::optimize_joint_sub_array_with_control;
use super::types::JointSubRequest;
use super::types::JointSubResult;
use crate::error::{AutoeqError, Result};
use autoeq_optim::loss::JointSubWeights;
use autoeq_optim::optim::OptimProgressCallback;
use ndarray::Array1;

/// Selected-joint-mode dispatch: build the transfer-matrix request from
/// prepared per-seat measurements, run the joint optimization, and emit
/// the array controls plus the combined response the shared residual EQ
/// stage consumes.
///
/// The absolute target comes from the configured neutral tilt curve;
/// without one the stage preserves the pre-optimization level and the
/// downstream shared EQ owns absolutes, so this stage never substitutes
/// its own target. Scalarization weights are equal across the retained
/// components. LFE and redirected gains carry no information at this
/// layer and are traced as zeros, never applied twice. Timing scope is
/// left unknown for the upstream measurement envelope to verify; an
/// unknown scope is recorded, never upgraded to validated.
///
/// # Errors
///
/// Returns an error for a ragged seat matrix, missing phase on any
/// sub/seat curve, disagreeing grids, or an inconsistent
/// target/weight/ledger input. A missing seat matrix is the caller's
/// fallback decision, not an error here.
/// Production joint multi-sub dispatch over the transfer matrix.
///
/// `reference_scope` carries the verified shared-timing labels per
/// `[sub][seat]`; every sub must agree within each seat. An unknown
/// (`None`) scope is refused before any array search runs: phase arrays
/// alone never authorize a validated coherent result. The caller falls
/// back to the detailed mode loudly instead of silently replacing it.
pub fn process_joint_sub_group(
    channel_name: &str,
    group: &roomeq_model::MultiSubGroup,
    room_config: &roomeq_model::RoomConfig,
    sample_rate: f64,
    prepared: &crate::multisub::PreparedMultiSubGroup,
    reference_scope: Option<Vec<Vec<String>>>,
) -> Result<(
    autoeq_optim::DriverOptimizationResult,
    super::super::types::MultiSubCombinedResponse,
)> {
    process_joint_sub_group_detailed(
        channel_name,
        group,
        room_config,
        sample_rate,
        prepared,
        reference_scope,
    )
    .map(|(base, combined, _)| (base, combined))
}

/// Run joint dispatch while retaining the complete stage diagnostics.
///
/// # Errors
///
/// Returns the same measurement, timing, and optimization errors as joint dispatch.
pub(crate) fn process_joint_sub_group_detailed(
    channel_name: &str,
    group: &roomeq_model::MultiSubGroup,
    room_config: &roomeq_model::RoomConfig,
    sample_rate: f64,
    prepared: &crate::multisub::PreparedMultiSubGroup,
    reference_scope: Option<Vec<Vec<String>>>,
) -> Result<(
    autoeq_optim::DriverOptimizationResult,
    super::super::types::MultiSubCombinedResponse,
    JointSubResult,
)> {
    process_joint_sub_group_detailed_with_callback(
        channel_name,
        group,
        room_config,
        sample_rate,
        prepared,
        reference_scope,
        None,
    )
}

/// Preserve progress/cancellation through the joint array stage and its dispatch.
pub(crate) fn process_joint_sub_group_detailed_with_callback(
    channel_name: &str,
    group: &roomeq_model::MultiSubGroup,
    room_config: &roomeq_model::RoomConfig,
    sample_rate: f64,
    prepared: &crate::multisub::PreparedMultiSubGroup,
    reference_scope: Option<Vec<Vec<String>>>,
    callback: Option<OptimProgressCallback>,
) -> Result<(
    autoeq_optim::DriverOptimizationResult,
    super::super::types::MultiSubCombinedResponse,
    JointSubResult,
)> {
    let invalid = |message: &str| AutoeqError::InvalidMeasurement {
        message: format!("joint multi-sub dispatch for '{channel_name}': {message}"),
    };
    let reference_scope = reference_scope.ok_or_else(|| AutoeqError::InvalidConfiguration {
        message: format!(
            "joint multi-sub dispatch for '{channel_name}' needs a verified shared timing reference \
             within each seat; scope is unknown, so phase arrays alone cannot authorize coherent \
             optimization — select the detailed mode until scoped measurements are provided"
        ),
    })?;
    let seats = prepared.seat_measurements.as_ref().ok_or_else(|| {
        invalid("no per-seat measurement matrix prepared; select the detailed mode instead")
    })?;
    if seats.is_empty() || prepared.subwoofers.is_empty() {
        return Err(invalid("seat matrix or subwoofer list is empty"));
    }
    let sub_count = prepared.subwoofers.len();
    let seat_count = seats[0].len();
    if !super::super::types::timing_scopes_are_shared(Some(&reference_scope), sub_count, seat_count)
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "joint multi-sub dispatch for '{channel_name}' requires a nonempty matching timing reference at every source and seat"
            ),
        });
    }
    if seats.len() != sub_count || seat_count == 0 {
        return Err(invalid(
            "transfer matrix must have one nonempty row per subwoofer",
        ));
    }
    for (sub_index, seat) in seats.iter().enumerate() {
        if seat.len() != seat_count {
            return Err(invalid(&format!(
                "sub {sub_index} holds {} seat curves, expected {seat_count}",
                seat.len()
            )));
        }
        for (seat_index, curve) in seat.iter().enumerate() {
            match curve.phase.as_ref() {
                Some(phase) if !phase.is_empty() && phase.len() == curve.freq.len() => {}
                _ => {
                    return Err(invalid(&format!(
                        "coherent joint optimization needs measured phase on sub {sub_index} at seat {seat_index}"
                    )));
                }
            }
        }
    }
    let grid = &seats[0][0].freq;
    for seat in seats {
        for curve in seat {
            if curve.freq.len() != grid.len()
                || curve.freq.iter().zip(grid.iter()).any(|(a, b)| a != b)
            {
                return Err(invalid(
                    "seat matrix grids disagree; resample explicitly first",
                ));
            }
        }
    }
    // The workflow loader and joint objective both use [sub][seat].
    // Remove one common calibration offset before pressure conversion. The
    // acoustic task is unchanged, and search decisions no longer depend on
    // rounding at arbitrary absolute measurement levels. Restore it on every
    // retained prediction before returning to the physical workflow.
    let level_reference = seats[0][0]
        .spl
        .first()
        .copied()
        .filter(|level| level.is_finite())
        .ok_or_else(|| invalid("joint calibration reference needs a finite measured level"))?;
    let mut measurements = seats.clone();
    for curve in measurements.iter_mut().flatten() {
        curve.spl.mapv_inplace(|level| level - level_reference);
    }
    let primary_seat = room_config
        .optimizer
        .multi_seat
        .as_ref()
        .map_or(0, |config| config.primary_seat);
    if primary_seat >= seat_count {
        return Err(invalid(&format!(
            "primary seat {primary_seat} unavailable for {seat_count} seats"
        )));
    }
    // Target voicing is a relative shape. Anchor it to the uncontrolled
    // coherent array, not the level of one driver or a zero-dB tilt curve.
    // Center both over the actual correction band so a common calibration
    // offset cannot change the optimization task.
    let bins = grid.len();
    let zeros = vec![0.0; sub_count];
    let baseline = render_mso_seat_responses(&measurements, &zeros, &zeros)?;
    let [min_freq, max_freq] = room_config.optimizer.active_correction_band();
    let freqs = grid.to_vec();
    let baseline_level = baseline
        .iter()
        .map(|curve| mean_band_level(&curve.spl.to_vec(), &freqs, min_freq, max_freq))
        .sum::<f64>()
        / seat_count as f64;
    if !baseline_level.is_finite() {
        return Err(invalid(
            "correction band has no finite combined array level",
        ));
    }
    let shape = match crate::channel_target::build_target_tilt_curve(
        channel_name,
        room_config,
        &measurements[0][0],
        false,
    ) {
        Some(tilt) if tilt.spl.len() == bins => tilt.spl.to_vec(),
        Some(_) => {
            return Err(invalid(
                "neutral tilt curve does not cover the seat matrix grid",
            ));
        }
        None => vec![0.0; bins],
    };
    let shape_level = mean_band_level(&shape, &freqs, min_freq, max_freq);
    let target_db = shape
        .iter()
        .map(|value| baseline_level + value - shape_level)
        .collect();
    let weights = JointSubWeights::default();
    let physical_outputs: Vec<String> = group
        .subwoofers
        .iter()
        .enumerate()
        // Match build_multisub_dsp_chain_advanced's physical driver IDs.
        // Speaker model names are descriptive and need not be unique.
        .map(|(index, _)| format!("{}_{}", group.name, index + 1))
        .collect();
    let request = JointSubRequest {
        measurements,
        target_db,
        weights,
        lfe_gain_db: zeros.clone(),
        redirected_gain_db: zeros,
        physical_outputs,
        reference_scope: Some(reference_scope),
    };
    let mut result = optimize_joint_sub_array_with_control(
        &request,
        &room_config.optimizer,
        sample_rate,
        None,
        callback,
    )?;
    for curve in result
        .per_seat_pre
        .iter_mut()
        .chain(&mut result.per_seat_post)
    {
        curve.spl.mapv_inplace(|level| level + level_reference);
    }
    for view in &mut result.output_views {
        view.pre_level_db += level_reference;
        view.post_level_db += level_reference;
    }
    if !result.coherent_scope_validated {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "joint multi-sub dispatch for '{channel_name}' refused an unvalidated coherent \
                 result (seat scopes {:?}); select the detailed mode until the shared timing \
                 reference is verified",
                result.reference_scope_per_seat
            ),
        });
    }
    // The downstream shared EQ consumes the same combined shape as the
    // detailed mode: mean magnitude across seats plus the configured primary
    // seat's complex response for same-position main/sub crossover alignment.
    let mut mean_spl = vec![0.0; bins];
    for seat_curve in &result.per_seat_post {
        for (bin, value) in mean_spl.iter_mut().enumerate() {
            *value += seat_curve.spl[bin];
        }
    }
    let seats_f64 = result.per_seat_post.len().max(1) as f64;
    for value in mean_spl.iter_mut() {
        *value /= seats_f64;
    }
    let resolution = autoeq_core::resolution::MeasurementResolution::combine(
        seats.iter().flatten().map(|c| c.retained_resolution()),
    );
    let mut primary_seat_complex = result.per_seat_post.get(primary_seat).cloned();
    if let Some(curve) = primary_seat_complex.as_mut() {
        curve.resolution = resolution.clone();
    }
    let combined = super::super::types::MultiSubCombinedResponse {
        spatial_magnitude: crate::Curve {
            resolution,
            freq: grid.clone(),
            spl: Array1::from(mean_spl),
            phase: None,
            ..Default::default()
        },
        primary_seat_complex,
    };
    let base = autoeq_optim::DriverOptimizationResult {
        gains: result.gains_db.clone(),
        delays: result.delays_ms.clone(),
        crossover_freqs: Vec::new(),
        pre_objective: result.pre_components.total,
        post_objective: result.post_components.total,
        converged: result.converged,
    };
    Ok((base, combined, result))
}
