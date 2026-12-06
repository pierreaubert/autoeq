
use super::bass_gain_ledger::BassGainLedger;
use super::helpers::mean_band_level;
use crate::Curve;
use crate::error::{AutoeqError, Result};
use autoeq_optim::loss::{JointSubComponents, JointSubWeights};
use autoeq_optim::optim::scalar::ScalarOptimResult;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Gain stage contributing to one physical sub output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BassGainStage {
    /// Discrete LFE channel gain.
    Lfe,
    /// Bass redirected from mains through the low-pass route.
    Redirected,
}

/// One traced gain application to a physical sub output.
#[derive(Debug, Clone, PartialEq)]
pub struct BassGainEntry {
    /// Which logical stage the gain belongs to.
    pub stage: BassGainStage,
    /// Physical sub output the gain is applied to.
    pub physical_output: String,
    /// Applied gain in dB.
    pub gain_db: f64,
}

/// Absolute output view for one seat; levels are never renormalized.
#[derive(Debug, Clone, PartialEq)]
pub struct UnnormalizedOutputView {
    /// Seat index in the transfer matrix.
    pub seat: usize,
    /// Mean absolute level before array controls, in dB.
    pub pre_level_db: f64,
    /// Mean absolute level after array controls, in dB.
    pub post_level_db: f64,
    /// Absolute level change (`post - pre`), in dB.
    pub delta_db: f64,
}

/// Joint transfer-matrix optimization result.
#[derive(Debug, Clone)]
pub struct JointSubResult {
    /// Exact scalar search effort and termination, before array acceptance.
    pub search: ScalarOptimResult,
    /// Why the proposed array was rejected; absent is not final-chain approval.
    pub array_rejection_reason: Option<String>,
    /// Physical output identities in the same order as array controls.
    pub physical_outputs: Vec<String>,
    /// Uncontrolled combined response for every retained seat.
    pub per_seat_pre: Vec<Curve>,
    /// Optimized per-sub gains in dB (sub 0 is the fixed reference at 0 dB).
    pub gains_db: Vec<f64>,
    /// Causal per-sub delays in ms, normalized so the smallest delay is zero.
    pub delays_ms: Vec<f64>,
    /// Controlled per-seat combined responses, retained per seat.
    pub per_seat_post: Vec<Curve>,
    /// Absolute output views, one per seat.
    pub output_views: Vec<UnnormalizedOutputView>,
    /// Joint loss components before optimization.
    pub pre_components: JointSubComponents,
    /// Joint loss components after optimization.
    pub post_components: JointSubComponents,
    /// Traced LFE versus redirected-bass gains.
    pub ledger: BassGainLedger,
    /// Common reference label verified within each seat.
    pub reference_scope_per_seat: Vec<String>,
    /// Whether every seat carries an explicit (non-`unknown`) verified
    /// scope. An `unknown` scope still optimizes the coherent field, but
    /// the result must not be presented as a validated coherent outcome:
    /// production dispatch refuses it before any array search runs.
    pub coherent_scope_validated: bool,
    /// Whether the scalar optimizer reported convergence.
    pub converged: bool,
}

/// Transfer-matrix row for one seat: complex response of every sub.
pub(super) struct SeatRow {
    /// Complex response per sub on the shared grid.
    pub(super) subs: Vec<Vec<Complex64>>,
}

/// Render the per-seat combined complex field for array controls.
///
/// `matrix` holds `H[s,k]` on `freqs`; gains apply as dB magnitudes and
/// delays as phase rotations `-2 pi f tau`.
pub(super) fn render_combined_field(
    matrix: &[SeatRow],
    freqs: &[f64],
    gains_db: &[f64],
    delays_ms: &[f64],
) -> Vec<Vec<Complex64>> {
    // A candidate has one control transfer per sub, shared by every seat.
    // Keep measured H complex: decomposing it into norm/argument in this hot
    // loop adds square roots and trigonometry without changing the field.
    let controls: Vec<Vec<Complex64>> = gains_db
        .iter()
        .zip(delays_ms)
        .map(|(&gain, &delay)| {
            let magnitude = 10.0_f64.powf(gain / 20.0);
            freqs
                .iter()
                .map(|&frequency| {
                    Complex64::from_polar(magnitude, -2.0 * PI * frequency * delay / 1000.0)
                })
                .collect()
        })
        .collect();
    matrix
        .iter()
        .map(|seat| {
            freqs
                .iter()
                .enumerate()
                .map(|(bin, _)| {
                    seat.subs
                        .iter()
                        .enumerate()
                        .map(|(sub, response)| response[bin] * controls[sub][bin])
                        .sum()
                })
                .collect()
        })
        .collect()
}

/// Joint multi-sub optimization inputs.
#[derive(Debug, Clone)]
pub struct JointSubRequest {
    /// Measurements indexed `[sub][seat]`; every curve needs measured phase.
    pub measurements: Vec<Vec<Curve>>,
    /// Absolute target response on the shared grid, one value per bin.
    pub target_db: Vec<f64>,
    /// Scalarization weights for variation, output/drive, and target error.
    pub weights: JointSubWeights,
    /// LFE gain per sub in dB, traced but not applied twice.
    pub lfe_gain_db: Vec<f64>,
    /// Redirected-bass gain per sub in dB, traced but not applied twice.
    pub redirected_gain_db: Vec<f64>,
    /// Physical sub output names, one per sub.
    pub physical_outputs: Vec<String>,
    /// Reference-scope label per `[sub][seat]`; every sub must agree within
    /// each seat. `None` records `unknown` and marks the result
    /// [`JointSubResult::coherent_scope_validated`] false: library callers
    /// see an explicitly unvalidated coherent field, and production
    /// dispatch refuses it before any array search runs.
    pub reference_scope: Option<Vec<Vec<String>>>,
}

/// Build stage diagnostics without normalizing away output changes.
///
/// # Errors
///
/// Returns an error if the channel controls cannot be fingerprinted.
pub(crate) fn joint_sub_diagnostics(
    result: &JointSubResult,
    shared_eq: &[math_audio_iir_fir::Biquad],
    sample_rate: f64,
    level_band_hz: [f64; 2],
    chain: &roomeq_model::ChannelDspChain,
) -> Result<roomeq_model::JointSubDiagnostics> {
    use roomeq_model::{
        JointSubDiagnostics, JointSubGainApplication, JointSubObjectiveReport, JointSubSeatReport,
    };
    let components = |value: &JointSubComponents| JointSubObjectiveReport {
        variation_db2: value.variation,
        output_drive_penalty: value.output_drive,
        target_error_db2: value.target_error,
        total: value.total,
    };
    let seats = result
        .per_seat_pre
        .iter()
        .zip(&result.per_seat_post)
        .enumerate()
        .map(|(index, (before, after_array))| {
            let response = crate::response::compute_peq_complex_response(
                shared_eq,
                &after_array.freq,
                sample_rate,
            );
            let after_shared = crate::response::apply_complex_response(after_array, &response);
            let level = |curve: &Curve| {
                mean_band_level(
                    &curve.spl.to_vec(),
                    &curve.freq.to_vec(),
                    level_band_hz[0],
                    level_band_hz[1],
                )
            };
            JointSubSeatReport {
                seat_index: index,
                reference_scope: result.reference_scope_per_seat[index].clone(),
                before: before.into(),
                after_array: after_array.into(),
                after_shared_eq: (&after_shared).into(),
                before_level_db: level(before),
                after_array_level_db: level(after_array),
                after_shared_eq_level_db: level(&after_shared),
            }
        })
        .collect();
    let assessed_channel_processing =
        roomeq_model::joint_sub_report::joint_sub_processing_identity(chain).map_err(|error| {
            AutoeqError::InvalidConfiguration {
                message: format!("joint-sub report binding failed: {error}"),
            }
        })?;
    Ok(JointSubDiagnostics {
        search_evaluations: result.search.evaluation_count,
        search_evaluation_limit: result.search.evaluation_limit,
        search_elapsed_ms: result.search.elapsed_ms,
        search_status: result.search.message.clone(),
        shared_eq_rejection_reason: None,
        array_rejection_reason: result.array_rejection_reason.clone(),
        scope: "joint array and shared-EQ stage prediction; objective restricted to level_band_hz; full measured responses retained for protected-seat checks; measurement-relative levels; excludes later trims, global routing, physical output safety, and recorded playback".into(),
        level_band_hz,
        physical_outputs: result.physical_outputs.clone(),
        array_gains_db: result.gains_db.clone(),
        array_delays_ms: result.delays_ms.clone(),
        converged: result.converged,
        before_objective: components(&result.pre_components),
        after_array_objective: components(&result.post_components),
        seats,
        gain_applications: result.ledger.entries().iter().map(|entry| JointSubGainApplication {
            stage: match entry.stage { BassGainStage::Lfe => "lfe", BassGainStage::Redirected => "redirected" }.into(),
            physical_output: entry.physical_output.clone(), gain_db: entry.gain_db,
        }).collect(),
        assessed_channel_processing,
        channel_processing_matches: true,
    })
}
