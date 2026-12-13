//! Leaf operations over a realized [`ChannelDspChain`]: applying the chain
//! to curves, stripping correction stages for baselines, and reading
//! chain-carried facts (delays, physical FIR, excursion HPF). Everything
//! here is a pure function of chains and curves; `phase`, `per_driver_fir`,
//! `reports`, `room_optimization_result`, and `topology` build above it.

use roomeq_engine::room_result::ChannelOptimizationResult;
use roomeq_model::{AutoeqError, ChannelDspChain, Result};
use std::collections::BTreeSet;
use std::path::Path;

fn invalid(message: impl Into<String>) -> AutoeqError {
    AutoeqError::InvalidConfiguration {
        message: message.into(),
    }
}

use roomeq_model::Curve;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CorrectionStage {
    Peq,
    Mso,
    GroupDelay,
    Fir,
    Hybrid,
}

/// Seed ranking compares these means directly. Add channels in a fixed order.
pub(crate) fn mean_channel_scores<'a>(
    channels: impl IntoIterator<Item = (&'a String, &'a ChannelOptimizationResult)>,
) -> (f64, f64) {
    let mut channels: Vec<_> = channels.into_iter().collect();
    channels.sort_unstable_by_key(|(name, _)| *name);
    let count = channels.len().max(1) as f64;
    let mut pre = 0.0;
    let mut post = 0.0;
    for (_, channel) in channels {
        pre += channel.pre_score;
        post += channel.post_score;
    }
    (pre / count, post / count)
}

pub(crate) fn correction_free_chain(chain: &ChannelDspChain) -> ChannelDspChain {
    let mut baseline = chain.clone();
    for stage in correction_stages(chain) {
        remove_correction_stage(&mut baseline, stage);
    }
    baseline
}

pub(crate) fn apply_logical_channel_chain(
    chain: &ChannelDspChain,
    curve: &roomeq_model::Curve,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<roomeq_model::Curve> {
    if has_physical_fir(chain) {
        return replay(chain, curve, sample_rate, sidecar_dir);
    }
    // ChannelOptimizationResult stores the logical combined response. Physical
    // sub-driver branches are validated by bass-management output evidence and
    // cannot be re-applied to that already-combined curve.
    let mut logical = chain.clone();
    logical.drivers = None;
    for plugin in &mut logical.plugins {
        if plugin.plugin_type != "convolution" {
            continue;
        }
        let Some(ir_file) = plugin
            .parameters
            .get("ir_file")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let ir_path = Path::new(ir_file);
        if ir_path.is_relative() {
            plugin.parameters["ir_file"] =
                serde_json::Value::String(sidecar_dir.join(ir_path).to_string_lossy().into_owned());
        }
    }
    crate::ctc::apply_channel_dsp_chain_to_curve(&logical, curve, sample_rate)
}

pub(crate) fn is_graph_routed_bass_output(chain: &ChannelDspChain) -> bool {
    chain.drivers.is_some() || has_route_owned_bass_low_pass(chain)
}

pub(crate) fn has_route_owned_bass_low_pass(chain: &ChannelDspChain) -> bool {
    chain.plugins.iter().any(|plugin| {
        plugin.plugin_type == "crossover"
            && plugin
                .parameters
                .get("output")
                .and_then(serde_json::Value::as_str)
                == Some("low")
            && (plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str)
                == Some("route_owned")
                || plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("room_eq_route_owned"))
    })
}

/// Reconstruct the correction-only curve used by safety and final reporting.
/// A physical bass output's composite programme curve is not the transfer of
/// its named logical input; replay that input's DSP before removing routing.
pub(crate) fn correction_only_curve(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    final_curve: &roomeq_model::Curve,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Option<roomeq_model::Curve> {
    let baseline = routed_baseline_curve(chain, initial, sample_rate)?;
    let realized = if is_graph_routed_bass_output(chain) {
        apply_logical_channel_chain(chain, initial, sample_rate, sidecar_dir).ok()?
    } else {
        final_curve.clone()
    };
    remove_routing_transfer(initial, &baseline, &realized)
}

pub(crate) fn routed_baseline_curve(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    sample_rate: f64,
) -> Option<roomeq_model::Curve> {
    let baseline = correction_free_chain(chain);
    apply_logical_channel_chain(&baseline, initial, sample_rate, Path::new(".")).ok()
}

/// Input curve for the Hybrid-mode post-workflow FIR design.
///
/// On routed (bass-managed) channels the reported final curve includes the
/// intentional crossover high-pass, so its full-band mean is dragged far
/// below the midrange level; designing the residual FIR against that curve
/// bakes a bogus broadband tilt into the filter. Design against the
/// routing-removed curve instead. Unrouted channels keep the reported final
/// curve unchanged.
pub(crate) fn hybrid_fir_design_input(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    final_curve: &roomeq_model::Curve,
    sample_rate: f64,
) -> roomeq_model::Curve {
    let has_crossover = chain
        .plugins
        .iter()
        .any(|plugin| plugin.plugin_type == "crossover");
    if !has_crossover {
        return final_curve.clone();
    }
    routed_baseline_curve(chain, initial, sample_rate)
        .and_then(|baseline| remove_routing_transfer(initial, &baseline, final_curve))
        .unwrap_or_else(|| final_curve.clone())
}

/// Remove the non-correction routing transfer (level alignment, crossover,
/// delay and driver summation) from a realized curve. This keeps the acoustic
/// safety gate focused on PEQ/FIR/MSO correction instead of treating an
/// intentional bass-management high-pass as a broadband response regression.
pub(crate) fn remove_routing_transfer(
    initial: &roomeq_model::Curve,
    routed_baseline: &roomeq_model::Curve,
    realized: &roomeq_model::Curve,
) -> Option<roomeq_model::Curve> {
    if initial.freq != routed_baseline.freq
        || initial.freq != realized.freq
        || initial.spl.len() != routed_baseline.spl.len()
        || initial.spl.len() != realized.spl.len()
    {
        return None;
    }

    let mut corrected = realized.clone();
    corrected.resolution = autoeq_core::resolution::MeasurementResolution::combine([
        initial.retained_resolution(),
        routed_baseline.retained_resolution(),
        realized.retained_resolution(),
    ]);
    corrected.spl = &realized.spl - &routed_baseline.spl + &initial.spl;
    corrected.phase = match (
        initial.phase.as_ref(),
        routed_baseline.phase.as_ref(),
        realized.phase.as_ref(),
    ) {
        (Some(initial), Some(baseline), Some(realized)) => Some(realized - baseline + initial),
        _ => realized.phase.clone(),
    };
    Some(corrected)
}

pub(crate) fn correction_stages(chain: &ChannelDspChain) -> BTreeSet<CorrectionStage> {
    let mut stages: BTreeSet<_> = chain.plugins.iter().filter_map(correction_stage).collect();
    // Routed driver controls are already accepted by the array engine and
    // crossover optimizer. A common-curve EQ check cannot judge or remove them
    // without changing the physical routing graph it was optimized against.
    if !has_route_owned_bass_low_pass(chain) {
        for driver in chain.drivers.iter().flatten() {
            stages.extend(driver.plugins.iter().filter_map(correction_stage));
            if driver
                .plugins
                .iter()
                .any(|plugin| matches!(plugin.plugin_type.as_str(), "gain" | "delay"))
            {
                stages.insert(CorrectionStage::Mso);
            }
        }
    }
    stages
}

pub(crate) fn correction_stage(
    plugin: &roomeq_model::PluginConfigWrapper,
) -> Option<CorrectionStage> {
    // Electrical headroom gains are hard safety controls, not acoustic
    // correction stages. The safety gate must never remove explicitly
    // required attenuation merely because the level change increases target
    // error; this gain is what makes the realized graph electrically safe.
    if plugin
        .parameters
        .get("room_eq_safety_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return None;
    }
    // Broadband gains explicitly marked by the realization layer are
    // corrective stages too.  Treating them as structural would let an
    // electrically unsafe candidate survive an identity fallback.
    if plugin
        .parameters
        .get("room_eq_correction_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return Some(CorrectionStage::Peq);
    }
    if plugin
        .parameters
        .get(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
        .and_then(serde_json::Value::as_str)
        == Some(roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE)
    {
        return Some(CorrectionStage::Hybrid);
    }
    let label = plugin
        .parameters
        .get("label")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if label == "hybrid_fir_latency_alignment" {
        return Some(CorrectionStage::Fir);
    }
    if label.contains("group_delay") {
        return Some(CorrectionStage::GroupDelay);
    }
    if plugin.plugin_type == "convolution" {
        return Some(CorrectionStage::Fir);
    }
    if plugin.plugin_type != "eq" {
        return None;
    }
    if label == "excursion_protection" {
        None
    } else if label.contains("allpass") {
        Some(CorrectionStage::GroupDelay)
    } else if label.contains("mso") || label.contains("multisub") {
        Some(CorrectionStage::Mso)
    } else {
        Some(CorrectionStage::Peq)
    }
}

pub(crate) fn remove_correction_stage(chain: &mut ChannelDspChain, stage: CorrectionStage) {
    let keep_routed_drivers = has_route_owned_bass_low_pass(chain);
    if stage == CorrectionStage::Fir {
        for plugin in chain.plugins.iter_mut().chain(
            chain
                .drivers
                .iter_mut()
                .filter(|_| !keep_routed_drivers)
                .flatten()
                .flat_map(|driver| &mut driver.plugins),
        ) {
            if correction_stage(plugin) == Some(stage)
                && plugin.plugin_type == "convolution"
                && let Some(delay_ms) = plugin
                    .parameters
                    .get("correction_design_delay_ms")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|delay| delay.is_finite() && *delay >= 0.0)
            {
                let routing_stage = plugin.parameters.get("room_eq_stage").cloned();
                let placement = plugin.parameters.get("room_eq_fir_placement").cloned();
                *plugin = roomeq_engine::output::create_delay_plugin(delay_ms);
                if let Some(placement) = placement {
                    plugin.parameters["room_eq_fir_placement"] = placement;
                }
                if let Some(stage) = routing_stage {
                    plugin.parameters["room_eq_stage"] = stage;
                }
                plugin.parameters["label"] = serde_json::json!("fir_design_delay");
            }
        }
    }
    chain
        .plugins
        .retain(|plugin| correction_stage(plugin) != Some(stage));
    if !keep_routed_drivers && let Some(drivers) = &mut chain.drivers {
        for driver in drivers {
            driver.plugins.retain(|plugin| {
                correction_stage(plugin) != Some(stage)
                    && !(stage == CorrectionStage::Mso
                        && matches!(plugin.plugin_type.as_str(), "gain" | "delay")
                        && plugin.parameters.get("label").and_then(|v| v.as_str())
                            != Some("fir_design_delay"))
            });
        }
    }
}

pub(crate) fn has_physical_fir(chain: &ChannelDspChain) -> bool {
    chain.drivers.as_ref().is_some_and(|drivers| {
        drivers.iter().any(|d| {
            d.plugins.iter().any(|p| {
                p.parameters
                    .get("room_eq_fir_placement")
                    .and_then(|v| v.as_str())
                    == Some("per_driver")
            })
        })
    })
}

/// Replay the physical captures rather than multiplying their acoustic sum by
/// an electrical sum of filters. Those operations are not interchangeable.
///
/// # Errors
/// Returns an error for invalid grids, absent drivers, missing or invalid phase,
/// invalid sample rates, failed DSP realization, or non-finite complex sums.
/// Phase availability does not independently establish a common capture clock;
/// the caller must also establish compatible acquisition timing.
pub(crate) fn replay(chain: &ChannelDspChain, grid: &Curve, fs: f64, dir: &Path) -> Result<Curve> {
    use num_complex::Complex64;
    Curve::validate_frequency_grid(&grid.freq, "physical replay grid")?;
    if !fs.is_finite() || fs <= 0.0 || grid.freq.iter().any(|f| *f > fs / 2.0) {
        return Err(invalid(
            "physical replay requires a valid sample rate and sub-Nyquist grid",
        ));
    }
    let drivers = chain
        .drivers
        .as_deref()
        .filter(|drivers| !drivers.is_empty())
        .ok_or_else(|| invalid("physical replay requires at least one driver"))?;
    let mut sum = vec![Complex64::new(0.0, 0.0); grid.freq.len()];
    for driver in drivers {
        let context = format!("physical replay driver '{}'", driver.name);
        let raw: Curve = driver
            .initial_curve
            .clone()
            .ok_or_else(|| invalid(format!("{context}: missing physical capture")))?
            .into();
        raw.validate(&context)?;
        if raw.phase.is_none() {
            return Err(invalid(format!(
                "{context}: measured phase is required for coherent replay"
            )));
        }
        let raw = autoeq_core::interpolate_log_space(&grid.freq, &raw);
        let mut branch = chain.clone();
        branch.drivers = None;
        branch.plugins = driver.plugins.clone();
        branch.plugins.extend(chain.plugins.clone());
        let realized =
            crate::ctc::apply_channel_dsp_chain_to_curve_with_sidecar_dir(&branch, &raw, fs, dir)?;
        realized.validate(&context)?;
        let phase = realized.phase.as_ref().ok_or_else(|| {
            invalid(format!(
                "{context}: realized phase is unavailable for coherent replay"
            ))
        })?;
        for (i, z) in sum.iter_mut().enumerate() {
            *z +=
                Complex64::from_polar(10.0_f64.powf(realized.spl[i] / 20.0), phase[i].to_radians());
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err(invalid(format!(
                    "{context}: non-finite complex sum at bin {i}"
                )));
            }
        }
    }
    Ok(Curve {
        freq: grid.freq.clone(),
        spl: ndarray::Array1::from_iter(sum.iter().map(|z| 20.0 * z.norm().max(1e-15).log10())),
        phase: Some(ndarray::Array1::from_iter(
            sum.iter().map(|z| z.arg().to_degrees()),
        )),
        ..Curve::default()
    })
}

pub(crate) fn total_chain_delay_ms(chain: &ChannelDspChain) -> f64 {
    chain
        .plugins
        .iter()
        .filter(|plugin| plugin.plugin_type == "delay")
        .filter_map(|plugin| {
            plugin
                .parameters
                .get("delay_ms")
                .and_then(|value| value.as_f64())
        })
        .sum()
}

/// Delay added by the arrival-time alignment stage only.
///
/// Later stages add their own intentional delays — bass-management routing
/// (`route_owned`) and crossover phase alignment (`phase_alignment`) — which
/// deliberately trade time alignment for summation and must not be read as
/// arrival misalignment by the timing diagnostics.
pub(crate) fn time_alignment_chain_delay_ms(chain: &ChannelDspChain) -> f64 {
    const INTENTIONAL_STAGES: [&str; 2] = ["route_owned", "phase_alignment"];
    chain
        .plugins
        .iter()
        .filter(|plugin| plugin.plugin_type == "delay")
        .filter(|plugin| {
            let stage = plugin
                .parameters
                .get("room_eq_stage")
                .and_then(|value| value.as_str())
                .unwrap_or_default();
            !INTENTIONAL_STAGES.contains(&stage)
        })
        .filter_map(|plugin| {
            plugin
                .parameters
                .get("delay_ms")
                .and_then(|value| value.as_f64())
        })
        .sum()
}

/// Highest excursion-protection HPF frequency in a deployed chain, if any.
///
/// The protective high-pass is intentional: score bands must start at or above
/// it, otherwise the deliberate bass rolloff is counted as response error
/// (same treatment as the bass-management crossover).
pub(crate) fn excursion_hpf_hz_from_chain(chain: &ChannelDspChain) -> Option<f64> {
    chain
        .plugins
        .iter()
        .filter(|plugin| {
            plugin.plugin_type == "eq"
                && plugin.parameters.get("label").and_then(|v| v.as_str())
                    == Some("excursion_protection")
        })
        .filter_map(|plugin| plugin.parameters.get("filters"))
        .filter_map(|filters| filters.as_array())
        .flatten()
        .filter_map(|filter| filter.get("freq").and_then(|v| v.as_f64()))
        .filter(|freq| freq.is_finite() && *freq > 0.0)
        .reduce(f64::max)
}

pub(crate) fn has_routed_post_eq(chain: &ChannelDspChain) -> bool {
    chain.plugins.iter().any(|plugin| {
        plugin.plugin_type == "eq"
            && plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("post_eq")
            && plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str)
                == Some("pre_route")
    })
}

pub(crate) fn route_passband(
    chain: &ChannelDspChain,
    curve: &roomeq_model::Curve,
    evaluation_band: (f64, f64),
) -> Option<(f64, f64)> {
    let mut low = curve.freq.first().copied()?.max(evaluation_band.0);
    let mut high = curve.freq.last().copied()?.min(evaluation_band.1);
    for plugin in &chain.plugins {
        if plugin.plugin_type != "crossover" {
            continue;
        }
        let route_owned = plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)
            == Some("route_owned")
            || plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("room_eq_route_owned");
        if !route_owned {
            continue;
        }
        let Some(frequency) = plugin
            .parameters
            .get("frequency")
            .and_then(serde_json::Value::as_f64)
            .filter(|value| value.is_finite() && *value > 0.0)
        else {
            continue;
        };
        match plugin
            .parameters
            .get("output")
            .and_then(serde_json::Value::as_str)
        {
            Some("high") => {
                // The routed sum owns the half-to-twice-crossover window.
                // Common Post-EQ is screened there before insertion and by
                // final native-seat replay. Its isolated main gate protects
                // the response above that window; ordinary main correction
                // retains the existing passband.
                let floor = if has_routed_post_eq(chain) {
                    2.0 * frequency
                } else {
                    frequency + 20.0
                };
                low = low.max(floor);
            }
            Some("low") => high = high.min(frequency),
            _ => {}
        }
    }
    (high > low).then_some((low, high))
}

pub(crate) fn crop_curve_to_band(
    curve: &roomeq_model::Curve,
    low: f64,
    high: f64,
) -> Option<roomeq_model::Curve> {
    let indices: Vec<_> = curve
        .freq
        .iter()
        .enumerate()
        .filter_map(|(index, frequency)| (*frequency >= low && *frequency <= high).then_some(index))
        .collect();
    if indices.len() < 2 {
        return None;
    }
    let select = |values: &ndarray::Array1<f64>| {
        ndarray::Array1::from_iter(indices.iter().map(|index| values[*index]))
    };
    Some(roomeq_model::Curve {
        freq: select(&curve.freq),
        spl: select(&curve.spl),
        phase: curve.phase.as_ref().map(select),
        coherence: curve.coherence.as_ref().map(select),
        noise_floor_db: curve.noise_floor_db.as_ref().map(select),
        thd_db: curve.thd_db.as_ref().map(select),
        compression_db: curve.compression_db.as_ref().map(select),
        min_phase: curve.min_phase.as_ref().map(select),
        excess_phase: curve.excess_phase.as_ref().map(select),
        excess_delay_ms: curve.excess_delay_ms,
        resolution: Some(curve.retained_resolution()),
    })
}

pub(crate) fn passband_curves(
    chain: &ChannelDspChain,
    curves: &[&roomeq_model::Curve],
    evaluation_band: (f64, f64),
) -> Option<Vec<roomeq_model::Curve>> {
    let reference = curves.first()?;
    let (low, high) = route_passband(chain, reference, evaluation_band)?;
    curves
        .iter()
        .map(|curve| crop_curve_to_band(curve, low, high))
        .collect()
}

pub(crate) fn evaluate_passband_correction_acceptance(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    post: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    let band = route_passband(chain, initial, evaluation_band)?;
    evaluate_target_passband_correction(
        initial,
        post,
        target,
        smoothing_n,
        band,
        chain.target_curve.is_none() && chain.physical_correction_target.is_none(),
    )
}

/// Compare pressure curves and a preserved target in one explicit reference
/// plane. Shared with final acceptance: crop before smoothing, require target
/// support, and keep calibrated target shape and absolute level unchanged.
pub(crate) fn evaluate_preserved_target_passband(
    before: &roomeq_model::Curve,
    after: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    band: (f64, f64),
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    evaluate_target_passband_correction(before, after, target, smoothing_n, band, false)
}

pub(crate) fn evaluate_target_passband_correction(
    initial: &roomeq_model::Curve,
    post: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    (low, high): (f64, f64),
    align_inferred_target: bool,
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    let target_low = *target.freq.first()?;
    let target_high = *target.freq.last()?;
    // Native target grids need not match the routed measurement grid. Align
    // explicitly, but do not turn unsupported target frequencies into evidence
    // by extrapolating or silently narrowing the requested passband.
    if target_low > low + low.abs() * 1e-9 || target_high < high - high.abs() * 1e-9 {
        return None;
    }
    let aligned_target = autoeq_core::interpolate_log_space(&initial.freq, target);
    let mut passband = [initial, post, &aligned_target]
        .into_iter()
        .map(|curve| crop_curve_to_band(curve, low, high))
        .collect::<Option<Vec<_>>>()?;
    // Bass-managed mains and LFE are evaluated only inside their routed
    // passbands. Re-level the target after cropping so a sloped target is not
    // anchored by out-of-band frequencies that the channel never reproduces.
    // Explicit targets are the calibrated design reference, not merely a
    // shape to normalize again. Only inferred legacy targets need alignment.
    if align_inferred_target {
        let (reference, target) = passband.split_at_mut(2);
        align_target_level(&reference[0], &mut target[0]);
    }
    let curves: Vec<_> = passband
        .iter()
        .map(|curve| roomeq_engine::smooth_one_over_n_octave(curve, smoothing_n))
        .collect();
    roomeq_engine::quality::evaluate_correction_acceptance(
        &curves[0],
        &curves[1],
        &curves[2],
        None,
        roomeq_engine::quality::CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .ok()
}

pub(crate) fn align_target_level(
    reference: &roomeq_model::Curve,
    target: &mut roomeq_model::Curve,
) {
    if reference.spl.len() != target.spl.len() || reference.spl.is_empty() {
        return;
    }
    // Routed sub/LFE responses are intentionally band-limited. Including the
    // stopband here can move a full-range target by tens of decibels and make
    // valid bass PEQ look like a correction regression.
    let passband_floor = reference
        .spl
        .iter()
        .copied()
        .filter(|level| level.is_finite())
        .fold(f64::NEG_INFINITY, f64::max)
        - 30.0;
    let (offset_sum, offset_count) = reference
        .spl
        .iter()
        .zip(&target.spl)
        .filter_map(|(reference, target)| {
            (reference.is_finite() && target.is_finite() && *reference >= passband_floor)
                .then_some(reference - target)
        })
        .fold((0.0, 0_usize), |(sum, count), offset| {
            (sum + offset, count + 1)
        });
    if offset_count == 0 {
        return;
    }
    let offset = offset_sum / offset_count as f64;
    if offset.is_finite() {
        target.spl.mapv_inplace(|spl| spl + offset);
    }
}
