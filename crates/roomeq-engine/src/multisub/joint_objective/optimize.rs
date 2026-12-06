
use super::super::seat_response::render_mso_seat_responses;
use super::bass_gain_ledger::BassGainLedger;
use super::helpers::complex_field_to_levels;
use super::helpers::curve_to_complex;
use super::helpers::mean_band_level;
use super::helpers::seat_power_reference;
use super::types::BassGainStage;
use super::types::JointSubRequest;
use super::types::JointSubResult;
use super::types::SeatRow;
use super::types::UnnormalizedOutputView;
use super::types::render_combined_field;
use crate::Curve;
use crate::error::{AutoeqError, Result};
use autoeq_optim::loss::joint_multisub_loss;
use autoeq_optim::optim::OptimProgressCallback;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::scalar::{ScalarOptimConfig, optimize_bounded_scalar_with_control};
use roomeq_model::OptimizerConfig;

/// Optimize sub gains and delays jointly over the transfer matrix.
///
/// Sub 0 is the fixed gain reference (0 dB); common gain and level
/// matching belong to the later shared-EQ stage, which owns the residual
/// only. LFE and redirected gains are traced in the returned ledger, never
/// folded into the optimized array gains. Every sub can be delayed; a common
/// minimum is removed from the emitted delays without changing their relative
/// alignment. The measured earliest arrival need not be the first sub.
///
/// # Errors
///
/// Returns an error when measurements are ragged, miss phase, share no grid
/// support, disagree on reference scope within a seat, or when the target,
/// gains, or ledger inputs are inconsistent.
///
/// # Panics
///
/// Never panics on validated inputs.
pub fn optimize_joint_sub_array(
    request: &JointSubRequest,
    config: &OptimizerConfig,
    sample_rate: f64,
) -> Result<JointSubResult> {
    optimize_joint_sub_array_with_control(request, config, sample_rate, None, None)
}

/// Optimize a joint array with shared evaluation caps and cooperative cancellation.
///
/// A supplied control shares its quota and stop state with other stages. Without
/// one, `joint_sub_evaluation_limit` creates a stage-local strict search quota.
///
/// # Errors
///
/// Returns measurement/optimizer errors, or an error on cancellation/deadline.
/// No best-effort acoustic result is emitted after a stop request.
pub fn optimize_joint_sub_array_with_control(
    request: &JointSubRequest,
    config: &OptimizerConfig,
    sample_rate: f64,
    control: Option<&OptimizerRunControl>,
    callback: Option<OptimProgressCallback>,
) -> Result<JointSubResult> {
    let local_control = config
        .joint_sub_evaluation_limit
        .map(OptimizerRunControl::new);
    let control = control.or(local_control.as_ref());
    let invalid = |message: &str| AutoeqError::InvalidMeasurement {
        message: format!("joint multi-sub optimization: {message}"),
    };
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(invalid("sample rate must be finite and positive"));
    }
    let subs = request.measurements.len();
    if subs == 0 {
        return Err(invalid("no subwoofer measurements"));
    }
    let seats = request.measurements[0].len();
    if seats == 0 || request.measurements.iter().any(|sub| sub.len() != seats) {
        return Err(invalid("sub/seat count mismatch"));
    }
    if request.lfe_gain_db.len() != subs
        || request.redirected_gain_db.len() != subs
        || request.physical_outputs.len() != subs
    {
        return Err(invalid("per-sub gain/output count mismatch"));
    }
    if request
        .lfe_gain_db
        .iter()
        .chain(request.redirected_gain_db.iter())
        .any(|gain| !gain.is_finite())
    {
        return Err(invalid("nonfinite LFE or redirected gain"));
    }
    let mut unique_outputs = std::collections::BTreeSet::new();
    if request
        .physical_outputs
        .iter()
        .any(|output| output.trim().is_empty() || !unique_outputs.insert(output))
    {
        return Err(invalid(
            "physical output identities must be nonempty and unique",
        ));
    }
    for curve in request.measurements.iter().flatten() {
        curve.validate("joint multi-sub measurement")?;
        if curve.freq.len() < 2
            || curve.spl.len() != curve.freq.len()
            || !crate::topology::curve_has_usable_phase(curve)
        {
            return Err(invalid("invalid measurement or missing measured phase"));
        }
    }

    let reference_scope_per_seat = match &request.reference_scope {
        Some(scope) => {
            if scope.len() != subs || scope.iter().any(|sub| sub.len() != seats) {
                return Err(invalid("reference scope count mismatch"));
            }
            (0..seats)
                .map(|seat| {
                    let first = &scope[0][seat];
                    if scope.iter().any(|sub| &sub[seat] != first) {
                        return Err(invalid("subs disagree on reference scope within a seat"));
                    }
                    Ok(first.clone())
                })
                .collect::<Result<Vec<String>>>()?
        }
        None => vec!["unknown".to_string(); seats],
    };

    let flat: Vec<&Curve> = request.measurements.iter().flatten().collect();
    let grid = crate::topology::shared_measurement_grid(&flat)
        .filter(|grid| grid.len() >= 2)
        .ok_or_else(|| invalid("insufficient common measured support"))?;
    let freqs: Vec<f64> = grid.iter().copied().collect();
    if request.target_db.len() != freqs.len() {
        return Err(invalid("target length must match the shared grid"));
    }
    if request.target_db.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite target response"));
    }

    let matrix: Vec<SeatRow> = (0..seats)
        .map(|seat| SeatRow {
            subs: request
                .measurements
                .iter()
                .map(|sub| curve_to_complex(&sub[seat], &grid))
                .collect(),
        })
        .collect();
    let seat_references: Vec<Vec<f64>> = matrix
        .iter()
        .map(|seat| seat_power_reference(&seat.subs))
        .collect();
    // The output term compares the seat-average absolute response against the
    // seat-average measured power sum, so common attenuation stays visible.
    let average_reference: Vec<f64> = (0..freqs.len())
        .map(|bin| {
            seat_references
                .iter()
                .map(|reference| reference[bin])
                .sum::<f64>()
                / seats as f64
        })
        .collect();

    let [min_freq, max_freq] = config.active_correction_band();
    if !min_freq.is_finite() || !max_freq.is_finite() || min_freq <= 0.0 || min_freq >= max_freq {
        return Err(invalid(
            "correction band must be finite, positive, and increasing",
        ));
    }
    let objective_bins: Vec<_> = freqs
        .iter()
        .enumerate()
        .filter_map(|(index, frequency)| {
            (*frequency >= min_freq && *frequency <= max_freq).then_some(index)
        })
        .collect();
    if objective_bins.len() < 2 {
        return Err(invalid(
            "correction band needs at least two shared measurement bins",
        ));
    }
    // Restrict the search, not the retained measurement or full-response safety
    // check. Gain/delay controls still affect the physical response outside it.
    let objective_freqs: Vec<_> = objective_bins.iter().map(|&index| freqs[index]).collect();
    let objective_target: Vec<_> = objective_bins
        .iter()
        .map(|&index| request.target_db[index])
        .collect();
    let objective_reference: Vec<_> = objective_bins
        .iter()
        .map(|&index| average_reference[index])
        .collect();
    let objective_matrix: Vec<_> = matrix
        .iter()
        .map(|seat| SeatRow {
            subs: seat
                .subs
                .iter()
                .map(|sub| objective_bins.iter().map(|&index| sub[index]).collect())
                .collect(),
        })
        .collect();
    let evaluate_components = |gains: &[f64], delays: &[f64]| {
        let field = render_combined_field(&objective_matrix, &objective_freqs, gains, delays);
        let levels = complex_field_to_levels(&field);
        joint_multisub_loss(
            &levels,
            &objective_reference,
            &objective_target,
            &request.weights,
        )
    };
    let evaluate = |gains: &[f64], delays: &[f64]| -> f64 {
        evaluate_components(gains, delays)
            .map(|components| components.total)
            .unwrap_or(f64::INFINITY)
    };

    let validate_components = |gains: &[f64], delays: &[f64]| {
        control.map_or_else(
            || evaluate_components(gains, delays),
            |control| {
                control
                    .evaluate(
                        autoeq_optim::optim::run_control::EvaluationStage::Validation,
                        seats,
                        || evaluate_components(gains, delays),
                    )
                    .unwrap_or_else(|| Err("joint validation cancelled or deadline reached".into()))
            },
        )
    };

    // Shared EQ owns common gain; no physical sub is privileged as the latest
    // arrival. Fixing its delay would exclude valid alignments of earlier subs.
    let initial_gains = vec![0.0; subs];
    let initial_delays = vec![0.0; subs];
    let pre_components = validate_components(&initial_gains, &initial_delays)
        .map_err(|message| invalid(&message))?;

    let mut lower = Vec::with_capacity(2 * subs);
    let mut upper = Vec::with_capacity(2 * subs);
    for _ in 0..subs {
        lower.push(config.min_db);
        upper.push(config.max_db);
    }
    // Delay search spans 0-20 ms, matching the all-pass stage bounds, so
    // relative arrival differences stay within one practical alignment range.
    for _ in 0..subs {
        lower.push(0.0);
        upper.push(20.0);
    }
    lower[0] = 0.0;
    upper[0] = 0.0;
    let bounds: Vec<(f64, f64)> = lower
        .iter()
        .zip(upper.iter())
        .map(|(l, u)| (*l, *u))
        .collect();
    let initial: Vec<f64> = initial_gains
        .iter()
        .chain(initial_delays.iter())
        .copied()
        .collect();
    let report = optimize_bounded_scalar_with_control(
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
        move |params| evaluate(&params[0..subs], &params[subs..2 * subs]),
        callback,
        control,
    )
    .map_err(|e| invalid(&format!("joint array optimization failed: {e}")))?;

    let (mut gains_db, mut delays_ms, mut post_components, converged) =
        if report.fun.is_finite() && report.fun <= pre_components.total {
            let gains = report.x[0..subs].to_vec();
            let mut delays = report.x[subs..2 * subs].to_vec();
            let common = delays.iter().copied().fold(f64::INFINITY, f64::min);
            for delay in &mut delays {
                *delay -= common;
            }
            let post = validate_components(&gains, &delays).map_err(|message| invalid(&message))?;
            (gains, delays, post, report.success)
        } else {
            (
                initial_gains.clone(),
                initial_delays.clone(),
                pre_components,
                false,
            )
        };
    // Acceptance-side budget record: the emitted array gains/delays must
    // honor the search budgets on the accepted vector.
    let accepted: Vec<f64> = gains_db.iter().chain(delays_ms.iter()).copied().collect();
    autoeq_optim::optim::verify_joint_budgets("joint-sub-array", &accepted, &lower, &upper)
        .map_err(|reason| {
            invalid(&format!(
                "joint sub candidate refused at emission: {reason}"
            ))
        })?;

    // Retain per-seat controlled responses through the shared seat renderer
    // so downstream shared EQ consumes exactly the optimized field.
    let per_seat_pre =
        render_mso_seat_responses(&request.measurements, &initial_gains, &initial_delays)?;
    let mut per_seat_post =
        render_mso_seat_responses(&request.measurements, &gains_db, &delays_ms)?;
    // Reuse the runtime quality policy: every retained seat must preserve
    // target-weighted RMS within its numerical epsilon. This is an array-stage
    // engineering guard, not an audibility threshold or final-route assessment.
    let target = Curve {
        freq: grid.clone(),
        spl: request.target_db.clone().into(),
        phase: None,
        ..Default::default()
    };
    let assessment = roomeq_model::quality::evaluate_multi_seat_acceptance(
        &per_seat_pre,
        &per_seat_post,
        &[],
        &[],
        &target,
    );
    let array_rejection_reason = match assessment {
        Ok(assessment) if assessment.accepted() => None,
        Ok(assessment) => Some(format!(
            "joint array reverted: protected-seat runtime acceptance failed: {:?}",
            assessment
                .training
                .seats
                .iter()
                .filter(|seat| !seat.accepted)
                .collect::<Vec<_>>()
        )),
        Err(reason) => Some(format!(
            "joint array reverted: seat acceptance unavailable: {reason}"
        )),
    };
    if let Some(reason) = &array_rejection_reason {
        log::warn!("{reason}");
        gains_db = initial_gains.clone();
        delays_ms = initial_delays.clone();
        post_components = pre_components;
        per_seat_post = per_seat_pre.clone();
    }
    let pre_field = render_combined_field(&matrix, &freqs, &initial_gains, &initial_delays);
    let pre_levels = complex_field_to_levels(&pre_field);
    let post_levels = complex_field_to_levels(&render_combined_field(
        &matrix, &freqs, &gains_db, &delays_ms,
    ));
    let output_views = (0..seats)
        .map(|seat| {
            let pre = mean_band_level(&pre_levels[seat], &freqs, min_freq, max_freq);
            let post = mean_band_level(&post_levels[seat], &freqs, min_freq, max_freq);
            UnnormalizedOutputView {
                seat,
                pre_level_db: pre,
                post_level_db: post,
                delta_db: post - pre,
            }
        })
        .collect();

    let mut ledger = BassGainLedger::new();
    for sub in 0..subs {
        ledger.apply_gain(
            BassGainStage::Lfe,
            &request.physical_outputs[sub],
            request.lfe_gain_db[sub],
        )?;
        ledger.apply_gain(
            BassGainStage::Redirected,
            &request.physical_outputs[sub],
            request.redirected_gain_db[sub],
        )?;
    }

    let coherent_scope_validated = super::super::types::timing_scopes_are_shared(
        request.reference_scope.as_deref(),
        subs,
        seats,
    );
    Ok(JointSubResult {
        search: report,
        array_rejection_reason,
        physical_outputs: request.physical_outputs.clone(),
        per_seat_pre,
        gains_db,
        delays_ms,
        per_seat_post,
        output_views,
        pre_components,
        post_components,
        ledger,
        reference_scope_per_seat,
        coherent_scope_validated,
        converged,
    })
}
