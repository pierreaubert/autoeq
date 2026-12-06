
use super::derive_::derive_headroom_verdict;
use super::helpers::check_view;
use super::helpers::default_digital_ceiling;
use super::helpers::finite_stage_param;
use super::view_settings::ViewSettings;
use serde::{Deserialize, Serialize};

/// Bass magnitude resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BassDetail {
    /// Unsmoothed raw bass response.
    Raw,
    /// 1/24-octave bass detail.
    Fine24,
}

/// Processing provenance carried by every view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewProvenance {
    /// Measurement identities the view derives from.
    pub measurement_ids: Vec<String>,
    /// Immutable DSP graph identity under test.
    pub graph_identity: String,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// Calibration identity (`uncalibrated` forces unsupported downstream).
    pub calibration: String,
    /// Processing-chain identity (window, filters, routing stages).
    pub processing_chain: String,
}

/// Magnitude view with one smoothing policy for both curves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagnitudeView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Frequency grid in Hz.
    pub freqs: Vec<f64>,
    /// Pre-correction magnitude in dB.
    pub pre_db: Vec<f64>,
    /// Post-correction magnitude in dB.
    pub post_db: Vec<f64>,
}

/// Common-reference IR and step view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrStepView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Time axis in ms with a documented common `t = 0` definition.
    pub times_ms: Vec<f64>,
    /// Definition of the shared time origin.
    pub common_reference: String,
    /// Pre-correction impulse response.
    pub pre_ir: Vec<f64>,
    /// Post-correction impulse response.
    pub post_ir: Vec<f64>,
    /// Pre-correction step response (cumulative sum of `pre_ir`).
    pub pre_step: Vec<f64>,
    /// Post-correction step response (cumulative sum of `post_ir`).
    pub post_step: Vec<f64>,
}

/// One octave-band ETC curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EtcBand {
    /// Octave-band center in Hz.
    pub center_hz: f64,
    /// Time axis in ms.
    pub times_ms: Vec<f64>,
    /// Pre-correction envelope in dB.
    pub pre_db: Vec<f64>,
    /// Post-correction envelope in dB.
    pub post_db: Vec<f64>,
}

/// Octave-band ETC view with left/right similarity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EtcView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// One curve per octave band.
    pub bands: Vec<EtcBand>,
    /// Maximum absolute L/R envelope difference across bands, in dB.
    pub lr_similarity_db: f64,
}

/// Frequency-resolved decay view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecayView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Analysis center frequencies in Hz.
    pub center_freqs: Vec<f64>,
    /// Absolute Schroeder tail energy in dB.
    pub absolute_tail_db: Vec<f64>,
    /// Normalized Schroeder tail in dB (0 dB at direct sound).
    pub normalized_tail_db: Vec<f64>,
    /// T20 fit in seconds with linear-fit quality.
    pub t20_s: (f64, f64),
    /// T30 fit in seconds with linear-fit quality.
    pub t30_s: (f64, f64),
    /// Valid analysis range in Hz.
    pub valid_range_hz: [f64; 2],
    /// Playback tail change after correction, in dB (not room damping).
    pub playback_tail_change_db: f64,
    /// Passive room RT estimate in seconds, never modified by EQ claims.
    pub passive_room_rt_s: f64,
}

/// Calibrated ambient-noise view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmbientNoiseView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Frequency grid in Hz.
    pub freqs: Vec<f64>,
    /// Calibrated ambient noise spectrum in dB SPL.
    pub noise_spl_db: Vec<f64>,
    /// Calibration identity authorizing absolute SPL.
    pub calibration: String,
}

/// Full routed-chain headroom view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutedHeadroomView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Legacy single-output true peak in dBFS (kept readable; no verdict).
    pub true_peak_dbfs: Option<f64>,
    /// Legacy single-output amplifier limit in dB (kept readable; no verdict).
    pub amplifier_limit_db: Option<f64>,
    /// Legacy single-output driver limit in dB (kept readable; no verdict).
    pub driver_limit_db: Option<f64>,
    /// Maximum per-filter gain in dB (insufficient on its own).
    pub per_filter_max_db: f64,
    /// Explicit digital ceiling the demand was compared against, in dBFS.
    #[serde(default = "default_digital_ceiling")]
    pub digital_ceiling_dbfs: f64,
    /// Per-output assessments with retained evidence.
    #[serde(default)]
    pub outputs: Vec<AssessedOutput>,
    /// Whether full-chain headroom is demonstrated.
    pub passes: bool,
    /// Machine-readable reason when `passes` is false.
    pub note: String,
}

/// Final per-driver DSP disposition derived once from the finalized graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriverDisposition {
    /// Driver name.
    pub name: String,
    /// Total gain in dB summed once over driver gain stages.
    pub gain_db: f64,
    /// Total delay in ms summed once over driver delay stages.
    pub delay_ms: f64,
    /// Effective driver polarity after composing all gain-stage inversions.
    pub inverted: bool,
    /// Ordered driver processing route (plugin types in chain order).
    pub route: Vec<String>,
}

/// Final per-channel DSP disposition derived once from the finalized graph.
///
/// Each plugin contributes to exactly one disposition fact: gains sum once,
/// delays sum once, inversion is a single flag with its stage count, and
/// routing/FIR references are descriptive only. Reports and DSP exports
/// built from the same graph bytes therefore tell the same story.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelDisposition {
    /// Channel name.
    pub channel: String,
    /// Total gain in dB summed once over channel gain stages.
    pub gain_db: f64,
    /// Effective channel polarity after composing all gain-stage inversions.
    pub inverted: bool,
    /// Channel gain stages carrying an inversion flag.
    pub invert_stage_count: usize,
    /// Total delay in ms summed once over channel delay stages.
    pub delay_ms: f64,
    /// Mute is not a graph stage: always false, with the reason recorded
    /// on the view. Muting lives outside the delivered graph.
    pub muted: bool,
    /// Ordered processing route (plugin types in chain order).
    pub route: Vec<String>,
    /// Matrix routing summaries (`label: inputs -> outputs`).
    pub matrix_routes: Vec<String>,
    /// Convolution FIR references (`ir_file` values). Tap counts need
    /// sidecar bytes and stay unavailable, never zero-filled.
    pub fir_references: Vec<String>,
    /// Snapshot (pre-correction) curve present for gain labeling.
    pub has_snapshot_curve: bool,
    /// Optimizer target curve present for gain labeling.
    pub has_target_curve: bool,
    /// Final (post-correction) curve present for gain labeling.
    pub has_final_curve: bool,
    /// Per-driver dispositions for multi-driver chains.
    pub drivers: Vec<DriverDisposition>,
}

/// DSP disposition view over every channel of the finalized graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DspDispositionView {
    /// Provenance of this view.
    pub provenance: ViewProvenance,
    /// Settings hash this view was computed with.
    pub settings_hash: String,
    /// Bound graph fingerprint the dispositions were derived from.
    pub graph_identity: String,
    /// One disposition per channel, in sorted channel order.
    pub channels: Vec<ChannelDisposition>,
    /// Machine-readable reasons for unavailable facts (mute stage, FIR
    /// taps, nonfinite stage parameters). Absent facts stay unavailable,
    /// never zero-filled or hidden by omission.
    pub unavailable: Vec<String>,
}

pub(super) fn disposition_for_chain(
    channel: String,
    chain: &roomeq_model::ChannelDspChain,
    driver: Option<&roomeq_model::DriverDspChain>,
) -> Result<ChannelDisposition, String> {
    let plugins = match driver {
        Some(driver) => &driver.plugins,
        None => &chain.plugins,
    };
    let mut gain_db = 0.0;
    let mut delay_ms = 0.0;
    let mut inverted = false;
    let mut invert_stage_count = 0_usize;
    let mut route = Vec::with_capacity(plugins.len());
    let mut matrix_routes = Vec::new();
    let mut fir_references = Vec::new();
    for plugin in plugins {
        route.push(plugin.plugin_type.clone());
        match plugin.plugin_type.as_str() {
            "gain" => {
                gain_db += finite_stage_param(&plugin.parameters, "gain_db", &channel, "gain")?;
                if plugin
                    .parameters
                    .get("invert")
                    .and_then(|value| value.as_bool())
                    .unwrap_or(false)
                {
                    inverted = !inverted;
                    invert_stage_count += 1;
                }
            }
            "delay" => {
                delay_ms += finite_stage_param(&plugin.parameters, "delay_ms", &channel, "delay")?;
            }
            "matrix" => {
                let label = plugin
                    .parameters
                    .get("label")
                    .and_then(|value| value.as_str())
                    .unwrap_or("matrix");
                matrix_routes.push(format!("{label}: route recorded on graph"));
            }
            "convolution" => {
                let reference = plugin
                    .parameters
                    .get("ir_file")
                    .and_then(|value| value.as_str())
                    .unwrap_or("reference unavailable");
                fir_references.push(reference.to_string());
            }
            _ => {}
        }
    }
    let drivers = match driver {
        Some(_) => Vec::new(),
        None => chain
            .drivers
            .as_ref()
            .map(|drivers| {
                drivers
                    .iter()
                    .map(|driver| {
                        let inner =
                            disposition_for_chain(driver.name.clone(), chain, Some(driver))?;
                        Ok(DriverDisposition {
                            name: driver.name.clone(),
                            gain_db: inner.gain_db,
                            delay_ms: inner.delay_ms,
                            inverted: inner.inverted,
                            route: inner.route,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?
            .unwrap_or_default(),
    };
    if !gain_db.is_finite() || !delay_ms.is_finite() || delay_ms < 0.0 {
        return Err(format!(
            "channel '{channel}' has a nonfinite aggregate gain/delay or noncausal delay"
        ));
    }
    Ok(ChannelDisposition {
        channel,
        gain_db,
        inverted,
        invert_stage_count,
        delay_ms,
        muted: false,
        route,
        matrix_routes,
        fir_references,
        has_snapshot_curve: chain.initial_curve.is_some(),
        has_target_curve: chain.target_curve.is_some(),
        has_final_curve: chain.final_curve.is_some(),
        drivers,
    })
}

/// Complete multi-view acceptance bundle.
///
/// Every view is optional at the type level so partial bundles can be
/// assembled and honestly reported; the gate fails them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AcceptanceBundle {
    /// Matched settings every included view must carry.
    pub settings: ViewSettings,
    /// Physical outputs the routed headroom assessment must cover.
    /// Derived from the route plan by producers, never inferred from the
    /// subset of outputs that happened to supply successful measurements.
    /// Legacy absence is readable but cannot establish complete coverage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_output_ids: Vec<String>,
    /// Magnitude view.
    pub magnitude: Option<MagnitudeView>,
    /// IR/step view.
    pub ir_step: Option<IrStepView>,
    /// ETC view.
    pub etc: Option<EtcView>,
    /// Decay view.
    pub decay: Option<DecayView>,
    /// Ambient-noise view.
    pub ambient_noise: Option<AmbientNoiseView>,
    /// Routed headroom view.
    pub headroom: Option<RoutedHeadroomView>,
    /// Final per-channel DSP dispositions derived from the finalized graph.
    pub disposition: Option<DspDispositionView>,
}

/// Bundle gate outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleGate {
    /// Whether required views are internally valid and supplied headroom passes.
    /// This is not acquisition authentication or proof of correction benefit.
    pub passed: bool,
    /// Views absent from the bundle.
    pub missing_views: Vec<&'static str>,
    /// Machine-readable reasons for failure.
    pub failures: Vec<String>,
}

/// Evaluate the acceptance gate for a bundle.
///
/// The gate passes only when every view is present under matched settings
/// with provenance, and the headroom view demonstrates full-chain margin. A
/// smoother magnitude plot alone never passes.
///
/// # Examples
///
/// ```
/// use roomeq_quality::{AcceptanceBundle, evaluate_bundle_gate};
/// let gate = evaluate_bundle_gate(&AcceptanceBundle::default());
/// assert!(!gate.passed);
/// assert_eq!(gate.missing_views.len(), 7);
/// ```
pub fn evaluate_bundle_gate(bundle: &AcceptanceBundle) -> BundleGate {
    let mut missing = Vec::new();
    let mut failures = super::validation::validate_bundle_contents(bundle);
    let expected = bundle.settings.settings_hash();

    match &bundle.magnitude {
        Some(view) => check_view(&view.settings_hash, &expected, "magnitude", &mut failures),
        None => missing.push("magnitude"),
    }
    match &bundle.ir_step {
        Some(view) => check_view(&view.settings_hash, &expected, "ir_step", &mut failures),
        None => missing.push("ir_step"),
    }
    match &bundle.etc {
        Some(view) => check_view(&view.settings_hash, &expected, "etc", &mut failures),
        None => missing.push("etc"),
    }
    match &bundle.decay {
        Some(view) => check_view(&view.settings_hash, &expected, "decay", &mut failures),
        None => missing.push("decay"),
    }
    match &bundle.ambient_noise {
        Some(view) => {
            check_view(
                &view.settings_hash,
                &expected,
                "ambient_noise",
                &mut failures,
            );
            if view.calibration == "uncalibrated" {
                failures.push("ambient noise is uncalibrated".to_string());
            }
        }
        None => missing.push("ambient_noise"),
    }
    match &bundle.headroom {
        Some(view) => {
            check_view(&view.settings_hash, &expected, "headroom", &mut failures);
            // The stored flag is never trusted: the verdict is re-derived
            // from the retained evidence, and any mismatch with the stored
            // assessment fails as tampered or stale.
            let (verdict, consistent) = derive_headroom_verdict(view);
            if verdict != HeadroomVerdict::Pass {
                failures.push(format!(
                    "headroom not demonstrated ({verdict:?}): {}",
                    view.note
                ));
            }
            if !consistent {
                failures.push("headroom stored assessment disagrees with its evidence".to_string());
            }
        }
        None => missing.push("headroom"),
    }

    match &bundle.disposition {
        Some(view) => {
            check_view(&view.settings_hash, &expected, "disposition", &mut failures);
            let derived: Vec<String> = view.channels.iter().map(|c| c.channel.clone()).collect();
            let mut sorted = derived.clone();
            sorted.sort();
            if derived != sorted {
                failures.push("disposition channels are not in sorted order".to_string());
            }
        }
        None => missing.push("disposition"),
    }

    if bundle.magnitude.is_some() && bundle.ir_step.is_none() {
        failures.push("magnitude alone never passes without time-domain views".to_string());
    }

    BundleGate {
        passed: missing.is_empty() && failures.is_empty(),
        missing_views: missing,
        failures,
    }
}

/// Trial identity of a headroom demand or limit.
///
/// Small-signal demand must never be compared against a limiter or
/// compressor trial limit; mismatched trials yield unknown, not pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadroomTrial {
    /// Linear small-signal comparison.
    SmallSignal,
    /// Limiter-engaged trial.
    LimiterTrial,
    /// Compressor-engaged trial.
    CompressorTrial,
}

/// Calibrated physical level with the identity authorizing absolute comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedLevel {
    /// Level in dB SPL.
    pub value_db_spl: f64,
    /// Calibration identity; `"uncalibrated"` never authorizes comparison.
    pub calibration_id: String,
    /// Trial the level was observed under.
    pub trial: HeadroomTrial,
}

/// Safety verdict for one headroom comparison.
///
/// Unknown is never a pass: missing or incomparable evidence fails the gate
/// with a reason instead of passing silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadroomVerdict {
    /// Demand is demonstrated within every applicable limit.
    Pass,
    /// Demand demonstrably exceeds a limit.
    Fail,
    /// Evidence is missing, non-finite, or incomparable.
    Unknown,
}

/// Headroom demand and limits for one physical output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputHeadroomInput {
    /// Physical output name, e.g. `"sub1"`.
    pub output_name: String,
    /// True-peak demand of the full routed chain in dBFS, if measured.
    pub true_peak_dbfs: Option<f64>,
    /// Calibrated peak demand in dB SPL, if measured.
    pub demand_db_spl: Option<CalibratedLevel>,
    /// Amplifier output limit in dB SPL under stated conditions, if known.
    pub amplifier_limit_db_spl: Option<CalibratedLevel>,
    /// Driver excursion/thermal limit in dB SPL under stated conditions, if known.
    pub driver_limit_db_spl: Option<CalibratedLevel>,
}

/// Assessed headroom for one physical output with surviving margins.
///
/// The raw `input` is retained so the gate can re-derive the verdict from
/// evidence instead of trusting a deserialized flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssessedOutput {
    /// Physical output name.
    pub output_name: String,
    /// Evidence this assessment was derived from.
    pub input: OutputHeadroomInput,
    /// Digital margin (`ceiling - true peak`) in dB, when a peak was measured.
    pub digital_margin_db: Option<f64>,
    /// Amplifier margin (`limit - demand`) in dB, when comparable.
    pub amplifier_margin_db: Option<f64>,
    /// Driver margin (`limit - demand`) in dB, when comparable.
    pub driver_margin_db: Option<f64>,
    /// Combined verdict for this output.
    pub verdict: HeadroomVerdict,
    /// Machine-readable reasons, one per failed or unknown comparison.
    pub reasons: Vec<String>,
}

pub(super) fn combine_verdicts(verdicts: &[HeadroomVerdict]) -> HeadroomVerdict {
    if verdicts.contains(&HeadroomVerdict::Fail) {
        HeadroomVerdict::Fail
    } else if verdicts.contains(&HeadroomVerdict::Unknown) {
        HeadroomVerdict::Unknown
    } else {
        HeadroomVerdict::Pass
    }
}
