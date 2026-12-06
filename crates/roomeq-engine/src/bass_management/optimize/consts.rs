
use super::helpers::cancellation_penalty_excess;
use crate::topology::correctable_dip_depth_db;

pub(super) const ROUTE_OPTIMIZER_UNDERFILL_LIMIT_DB: f64 = 1.0;

/// Free trim deviation from the measured level-difference anchor, in dB.
///
/// Crossover interaction shifts the optimal trim slightly off the measured
/// main/sub gap plus target lift; chase deviations run several dB further.
pub(super) const TRIM_ANCHOR_TOLERANCE_DB: f64 = 1.0;

/// Quadratic price of trim deviation beyond the anchor tolerance.
///
/// Calibrated so a ~2 dB chase deviation costs ~20 units (more than the RMS
/// crumbs hole filling earns) while legitimate tracking inside tolerance
/// stays free.
pub(super) const TRIM_DEVIATION_WEIGHT: f64 = 30.0;

/// Price of route trim above the joint-pool remainder, per dB squared.
///
/// Calibrated to zero (off): the trim and the MSO sub-output gains draw
/// from one headroom pool, and trim stacked on spent pool is cut again by
/// safety (measured unknown: +6 trim on +6 MSO, splice plays cold). But a
/// static pool price cannot tell wasted overruns from affordable ones: it
/// settles between the anchor pull and the pool regardless of downstream
/// need, and any weight that moves unknown (10 and 30 measured) tips
/// genelec-fir off its acceptance cliff into identity (even reshaping its
/// basin: L rails to +6 at weight 10). Like the hard cap before it, correct
/// enforcement needs true-headroom pools spanning route+FIR (Phase 3d).
/// The mechanism stays wired so Phase 3d can price true overruns; the
/// Phase 2 advisory keeps reporting the policy-pool position meanwhile.
pub(super) const POOL_OVERRUN_WEIGHT: f64 = 0.0;

/// Price extreme route actuation so the DE prefers sane trims and delays.
///
/// The splice rewards (even hinged) still pay RMS crumbs for hole filling
/// with no counter-pressure, so capping one actuator merely pushes the DE to
/// rail another (measured: +6 dB railed trims, then 17 ms delays once trim
/// was capped). Trim is therefore priced by deviation from its measured
/// anchor (main/sub level gap plus target lift): pricing raw magnitude would
/// also kill legitimate tracking once the dip hinge plateaus its reward.
/// Trim above the joint-pool remainder is additionally priced quadratically:
/// it stacks on MSO-spent headroom that safety cuts again, so the splice
/// plays cold. Relative main/bass delay is free within one cycle at the
/// crossover (genuine arrival alignment) and quadratic beyond it, where phase
/// wraps make larger values redundant for the splice and only add latency and
/// seat-dependent combing. Polarity is binary and stays unpriced.
/// Non-finite anchor or pool prices nothing rather than masking through
/// `f64::max`.
pub(super) fn route_actuation_regularization_db(
    trim_db: f64,
    trim_anchor_db: f64,
    main_delay_ms: f64,
    bass_delay_ms: f64,
    crossover_hz: f64,
    pool_up_db: f64,
) -> f64 {
    let trim_price = if trim_anchor_db.is_finite() {
        let deviation = (trim_db - trim_anchor_db).abs() - TRIM_ANCHOR_TOLERANCE_DB;
        TRIM_DEVIATION_WEIGHT * deviation.max(0.0).powi(2)
    } else {
        0.0
    };
    let pool_price = if pool_up_db.is_finite() {
        let overrun = (trim_db - pool_up_db).max(0.0);
        POOL_OVERRUN_WEIGHT * overrun.powi(2)
    } else {
        0.0
    };
    let relative_delay_ms = (main_delay_ms - bass_delay_ms).abs();
    let cycle_ms = if crossover_hz.is_finite() && crossover_hz > 0.0 {
        1000.0 / crossover_hz
    } else {
        0.0
    };
    let delay_excess_ms = (relative_delay_ms - cycle_ms).max(0.0);
    trim_price + pool_price + delay_excess_ms * delay_excess_ms
}

pub(super) fn constrained_route_loss(
    loss: f64,
    underfill: f64,
    evidence: &roomeq_model::CrossoverCancellationEvidence,
) -> f64 {
    let excess =
        (correctable_dip_depth_db(underfill) - ROUTE_OPTIMIZER_UNDERFILL_LIMIT_DB).max(0.0);
    let unsafe_excess = cancellation_penalty_excess(evidence);
    // Preserve the established separation of scales: target deficits dominate
    // flatness, and policy violations dominate target fitting. Accepted measured
    // residuals must not receive the latter penalty.
    loss + 1_000.0 * excess * excess + 1_000_000.0 * unsafe_excess * unsafe_excess
}

/// Match the former maximum of three 21-point LP sweeps per physical output.
/// Joint optimization spends this bounded budget across frequency, delay, and
/// polarity rather than adding an unrestricted second routing search.
pub(super) const PER_SUB_SPLICE_EVALS_PER_OUTPUT: usize = 63;

/// Preserve the exact retained controls when joint scores differ only numerically.
pub(super) const PER_SUB_SPLICE_TIE_EPS: f64 = 1.0e-9;
