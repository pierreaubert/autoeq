//! Deterministic preprocessing for one prepared RoomEQ channel.

use autoeq_core::{Curve, response};
use autoeq_optim::optim::OptimizerRunEvidence;
use log::{debug, info, warn};
use math_audio_iir_fir::{Biquad, BiquadFilterType, DEFAULT_Q_HIGH_LOW_PASS};
use ndarray::Array1;
use roomeq_model::{PluginConfigWrapper, RoomConfig};

use crate::channel_target::{TargetContext, flatness_score_in_range, target_mean_spl};
use crate::{PreparedChannelInput, cea2034, excursion, output, spectral_align};

pub struct PreprocessedFeatures {
    pub curve: Curve,
    pub curve_for_optim: Curve,
    pub excursion_filters: Vec<Biquad>,
    pub cea2034_filters: Vec<Biquad>,
    pub cea2034_plugins: Vec<PluginConfigWrapper>,
    pub optimizer_evidence: Vec<OptimizerRunEvidence>,
    pub broadband_plugins: Vec<PluginConfigWrapper>,
    pub broadband_biquads: Vec<Biquad>,
    pub broadband_mean_shift: f64,
    pub broadband_enabled: bool,
    pub norm_range: Option<(f64, f64)>,
    /// Lower edge of the flatness-score band. Raised to the excursion
    /// protection HPF frequency when active so the intentional protective
    /// rolloff is not scored as response error.
    pub score_min_freq: f64,
    /// Optional Spinorama Bayesian room weights `(freq_hz, weights)` for Pass 2 (§5.2).
    pub bayesian_room_weights: Option<(Array1<f64>, Array1<f64>)>,
    /// Optional Spinorama anechoic prior metadata persisted into `dsp.json` (§5.2).
    pub spinorama_prior: Option<roomeq_model::SpinoramaPriorMetadata>,
}

pub struct BroadbandPreCorrection {
    pub curve_for_optim: Curve,
    pub plugins: Vec<PluginConfigWrapper>,
    pub biquads: Vec<Biquad>,
    pub mean_shift: f64,
}

struct AppliedCea2034Correction {
    curve: Curve,
    filters: Vec<Biquad>,
    plugins: Vec<PluginConfigWrapper>,
    optimizer_evidence: Vec<OptimizerRunEvidence>,
    post_eq_pir_tilt: Option<Curve>,
    bayesian_room_weights: Option<(Array1<f64>, Array1<f64>)>,
    spinorama_prior: Option<roomeq_model::SpinoramaPriorMetadata>,
}

/// Prepare all deterministic curves, filters, and plugin fragments consumed by
/// channel optimization. No filesystem or source descriptors are accessed.
///
/// # Errors
/// Returns an error if declared usable support contains fewer than two
/// loaded samples or the measurement arrays are invalid.
pub fn preprocess_channel(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    shared_mean_spl: Option<f64>,
    target: &mut TargetContext,
) -> autoeq_core::Result<PreprocessedFeatures> {
    let measurement = prepared.measurements().representative();
    let usable_measurement = prepared.usable_curve(measurement)?;
    let excursion_filters =
        generate_excursion_filters(room_config, &usable_measurement, sample_rate);
    let curve =
        apply_excursion_filters_to_curve(measurement.clone(), &excursion_filters, sample_rate);
    let cea2034 =
        apply_cea2034_speaker_correction(channel_name, prepared, room_config, curve, sample_rate);
    if let Some(ref pir_tilt) = cea2034.post_eq_pir_tilt {
        let user_explicit_target = room_config.target_curve.is_some()
            || room_config
                .optimizer
                .target_response
                .as_ref()
                .is_some_and(|tr| {
                    matches!(
                        tr.shape,
                        roomeq_model::TargetShape::Custom | roomeq_model::TargetShape::File
                    )
                });
        if !user_explicit_target {
            target.target_tilt_curve = Some(pir_tilt.clone());
        }
    }
    let curve = cea2034.curve;
    let usable_curve = prepared.usable_curve(&curve)?;
    let (mut norm_range, _) =
        crate::analysis::response_metrics::detect_fullrange_passband_and_mean(&usable_curve);
    if usable_curve
        .freq
        .last()
        .is_some_and(|frequency| *frequency <= 500.0)
    {
        // Band-limited bass measurements often contain deep internal room
        // nulls. Use the final useful tail, not the first peak's threshold
        // crossing, for both the correction ceiling and level reference.
        let bounded = crate::config_adapter::sub_optimizer_config(
            std::slice::from_ref(usable_curve.as_ref()),
            &room_config.optimizer,
        );
        norm_range = Some((bounded.min_freq, bounded.max_freq));
    }
    if let Some((low, high)) = norm_range {
        info!(
            "  Detected passband for '{}': {:.1} Hz - {:.1} Hz",
            channel_name, low, high
        );
        if high.is_finite() && high > target.min_freq {
            let bounded_max_freq = target.max_freq.min(high);
            if bounded_max_freq < target.max_freq {
                info!(
                    "  Correction ceiling for '{}': {:.1} Hz (configured {:.1} Hz)",
                    channel_name, bounded_max_freq, target.max_freq
                );
                target.max_freq = bounded_max_freq;
            }
        }
    }

    target.min_freq = maybe_clamp_min_freq_for_target_tilt(
        channel_name,
        room_config,
        &usable_curve,
        target.target_tilt_curve.as_ref(),
        target.min_freq,
        target.max_freq,
    );
    // Score from the excursion HPF upward: the protective rolloff below it is
    // intentional and must not be counted as response error (same treatment as
    // the bass-management crossover in the report refresh path).
    let excursion_hpf_hz = excursion_filters
        .iter()
        .filter(|f| f.filter_type == BiquadFilterType::Highpass)
        .map(|f| f.freq)
        .filter(|f| f.is_finite() && *f > 0.0)
        .reduce(f64::max);
    let score_min_freq = excursion_hpf_hz.map_or(target.min_freq, |hz| {
        target.min_freq.max(hz).min(target.max_freq)
    });
    let score_curve = crate::channel_result::subtract_target_tilt(&usable_curve, target);
    let pre_score = flatness_score_in_range(&score_curve, score_min_freq, target.max_freq);
    let reference_target = target
        .target_tilt_curve
        .as_ref()
        .map(|tilt| autoeq_core::interpolate_log_space(&usable_curve.freq, tilt))
        .unwrap_or_else(|| {
            crate::eq::resources::target_curve(&usable_curve, Some(prepared.eq_resources()))
        });
    let channel_mean_spl = spectral_align::limited_correction_target_reference(
        &usable_curve,
        &reference_target,
        target.max_freq,
    )
    .unwrap_or_else(|| {
        crate::analysis::response_metrics::mean_response_in_range(
            &usable_curve,
            target.min_freq,
            target.max_freq,
        )
    });
    let mean_spl = target_mean_spl(channel_name, channel_mean_spl, shared_mean_spl);
    let broadband_enabled = room_config
        .optimizer
        .target_response
        .as_ref()
        .is_some_and(|response| response.broadband_precorrection);
    let [active_min_freq, active_max_freq] = room_config.optimizer.active_correction_band();
    let broadband_min_freq = score_min_freq.max(active_min_freq).min(target.max_freq);
    let broadband_max_freq = target.max_freq.min(active_max_freq);
    let mut broadband = apply_broadband_precorrection_with_f3_curve(
        room_config,
        &usable_curve,
        &usable_measurement,
        mean_spl,
        broadband_min_freq,
        broadband_max_freq,
        sample_rate,
    );
    if prepared.has_valid_bands() {
        // Fit and accept on usable evidence, then replay the selected transfer
        // on the retained raw grid for reporting and later realized checks.
        // Multi-segment support re-selects the union afterwards so the
        // optimizer never fits gap display samples as if they were measured.
        let mut shifted = curve.clone();
        shifted.spl += broadband.mean_shift;
        let transfer =
            response::compute_peq_complex_response(&broadband.biquads, &shifted.freq, sample_rate);
        let replayed = response::apply_complex_response(&shifted, &transfer);
        broadband.curve_for_optim = if prepared.valid_bands_hz().len() > 1 {
            prepared.usable_curve(&replayed)?.into_owned()
        } else {
            replayed
        };
    }

    target.pre_score = pre_score;
    target.mean_spl = mean_spl + broadband.mean_shift;
    Ok(PreprocessedFeatures {
        curve,
        curve_for_optim: broadband.curve_for_optim,
        excursion_filters,
        cea2034_filters: cea2034.filters,
        cea2034_plugins: cea2034.plugins,
        optimizer_evidence: cea2034.optimizer_evidence,
        broadband_plugins: broadband.plugins,
        broadband_biquads: broadband.biquads,
        broadband_mean_shift: broadband.mean_shift,
        broadband_enabled,
        norm_range,
        score_min_freq,
        bayesian_room_weights: cea2034.bayesian_room_weights,
        spinorama_prior: cea2034.spinorama_prior,
    })
}

pub fn apply_excursion_filters_to_curve(
    curve: Curve,
    excursion_filters: &[Biquad],
    sample_rate: f64,
) -> Curve {
    if excursion_filters.is_empty() {
        return curve;
    }
    let filter_response =
        response::compute_peq_complex_response(excursion_filters, &curve.freq, sample_rate);
    info!(
        "  Simulating excursion HPF on optimization curve ({} filters)",
        excursion_filters.len()
    );
    response::apply_complex_response(&curve, &filter_response)
}

fn apply_cea2034_speaker_correction(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    curve: Curve,
    sample_rate: f64,
) -> AppliedCea2034Correction {
    let Some(config) = room_config
        .optimizer
        .cea2034_correction
        .as_ref()
        .filter(|config| config.enabled)
    else {
        return unchanged_cea2034(curve);
    };
    let Some(name) = prepared.cea2034().speaker_name() else {
        debug!(
            "  No speaker_name configured for '{}'. Skipping CEA2034 correction.",
            channel_name
        );
        return unchanged_cea2034(curve);
    };
    let Some(data) = prepared.cea2034().data() else {
        warn!(
            "  No CEA2034 data in cache for speaker '{}'. Skipping Pass 1.",
            name
        );
        return unchanged_cea2034(curve);
    };
    let schroeder_freq = config.min_freq.unwrap_or_else(|| {
        roomeq_model::auto_tune::resolved_schroeder_hz(&room_config.optimizer).unwrap_or(300.0)
    });

    match cea2034::compute_speaker_correction_detailed(
        data,
        config,
        &curve,
        schroeder_freq,
        prepared.arrival_time_ms(),
        sample_rate,
    ) {
        Ok(result) => {
            info!(
                "  Pass 1 CEA2034 correction: {} filters above {:.0} Hz for '{}'",
                result.filters.len(),
                schroeder_freq,
                name
            );
            // CEA-2034 is an externally measured loudspeaker/directivity
            // prefilter, not a room-response inversion. It is intentionally
            // outside the per-filter RoomEQ audibility veto; the complete
            // realized chain remains subject to scorecard and safety gates.
            // Keep the exemption explicit in exported graph metadata.
            let prior = cea2034::build_spinorama_prior_metadata(
                name,
                Some(config.version.as_str()),
                &result,
            );
            let post_eq_pir_tilt = cea2034::build_pass2_pir_tilt_curve(
                &result.corrected_curve.freq,
                &result.post_eq_pir_target,
                schroeder_freq,
            );
            let bayesian_room_weights = Some((
                result.corrected_curve.freq.clone(),
                result.bayesian_room_weights,
            ));
            let plugin = create_cea2034_plugin(&result.filters, Some(&prior));
            AppliedCea2034Correction {
                curve: result.corrected_curve,
                filters: result.filters,
                plugins: vec![plugin],
                optimizer_evidence: result.optimizer_evidence,
                post_eq_pir_tilt: Some(post_eq_pir_tilt),
                bayesian_room_weights,
                spinorama_prior: Some(prior),
            }
        }
        Err(error) => {
            warn!(
                "  CEA2034 correction failed for '{}': {}. Skipping Pass 1.",
                name, error
            );
            unchanged_cea2034(curve)
        }
    }
}

/// Build the explicit CEA-2034 source-model prefilter marker. CEA-2034
/// filters are intentionally outside the room-response per-filter veto, but
/// the complete realized graph is still evaluated by the acoustic scorecard.
fn create_cea2034_plugin(
    filters: &[Biquad],
    prior: Option<&roomeq_model::SpinoramaPriorMetadata>,
) -> PluginConfigWrapper {
    let mut plugin = output::create_labeled_eq_plugin(filters, "cea2034_speaker_correction");
    plugin.parameters["room_eq_audibility_scope"] =
        serde_json::json!("source_model_prefilter_exempt");
    if let Some(prior) = prior
        && let Ok(value) = serde_json::to_value(prior)
    {
        plugin.parameters["spinorama_prior"] = value;
    }
    plugin
}

fn unchanged_cea2034(curve: Curve) -> AppliedCea2034Correction {
    AppliedCea2034Correction {
        curve,
        filters: Vec::new(),
        plugins: Vec::new(),
        optimizer_evidence: Vec::new(),
        post_eq_pir_tilt: None,
        bayesian_room_weights: None,
        spinorama_prior: None,
    }
}

pub fn apply_broadband_precorrection(
    room_config: &RoomConfig,
    curve: &Curve,
    mean_spl: f64,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> BroadbandPreCorrection {
    apply_broadband_precorrection_with_f3_curve(
        room_config,
        curve,
        curve,
        mean_spl,
        min_freq,
        max_freq,
        sample_rate,
    )
}

fn apply_broadband_precorrection_with_f3_curve(
    room_config: &RoomConfig,
    curve: &Curve,
    f3_curve: &Curve,
    mean_spl: f64,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> BroadbandPreCorrection {
    let [correction_min_hz, correction_max_hz] = room_config.optimizer.active_correction_band();
    if !room_config
        .optimizer
        .target_response
        .as_ref()
        .is_some_and(|response| response.broadband_precorrection)
        || !spectral_align::broadband_shelves_supported_by_band((
            correction_min_hz,
            correction_max_hz,
        ))
        || !min_freq.is_finite()
        || !max_freq.is_finite()
        || max_freq <= min_freq
    {
        return unchanged_broadband(curve);
    }
    info!("  Broadband pre-correction enabled...");
    let detected_f3 = detect_broadband_f3(room_config, f3_curve, min_freq, max_freq);
    if let Some(f3) = detected_f3 {
        info!("  Broadband: detected speaker F3={:.1}Hz", f3);
    }
    let broadband_min_freq = detected_f3.unwrap_or(min_freq);
    let target = Curve {
        freq: curve.freq.clone(),
        spl: Array1::from_elem(curve.freq.len(), mean_spl),
        ..Curve::default()
    };
    let Some(mut alignment) = spectral_align::compute_target_alignment(
        curve,
        &target,
        broadband_min_freq,
        20_000.0,
        sample_rate,
    ) else {
        return unchanged_broadband(curve);
    };
    if let Some(f3) = detected_f3
        && alignment.lowshelf_gain_db > 0.0
    {
        info!(
            "  Broadband: suppressing positive low-shelf below measured F3={:.1}Hz (shelf={:.1}Hz)",
            f3,
            spectral_align::LOWSHELF_FREQ
        );
    }
    alignment.lowshelf_gain_db =
        safe_broadband_lowshelf_gain(detected_f3, alignment.lowshelf_gain_db);
    info!(
        "  Broadband correction: LS={:+.2}dB, HS={:+.2}dB, Gain={:+.2}dB",
        alignment.lowshelf_gain_db, alignment.highshelf_gain_db, alignment.flat_gain_db
    );

    let shelf_filters = spectral_align::create_alignment_filters(&alignment, sample_rate);
    let mut plugins = Vec::new();
    let exported_flat_gain = if alignment.flat_gain_db.abs() >= spectral_align::MIN_CORRECTION_DB {
        let mut gain = output::create_gain_plugin(alignment.flat_gain_db);
        // This gain is part of the broadband EQ correction. Mark it so
        // final-seat replay removes it from the original baseline while
        // retaining route/calibration gains that are not corrections.
        gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        plugins.push(gain);
        alignment.flat_gain_db
    } else {
        0.0
    };
    if !shelf_filters.is_empty() {
        plugins.push(output::create_labeled_eq_plugin(
            &shelf_filters,
            "broadband",
        ));
    }

    let mut filters = Vec::new();
    if alignment.lowshelf_gain_db.abs() >= spectral_align::MIN_CORRECTION_DB {
        filters.push(Biquad::new(
            BiquadFilterType::Lowshelf,
            spectral_align::LOWSHELF_FREQ,
            sample_rate,
            DEFAULT_Q_HIGH_LOW_PASS,
            alignment.lowshelf_gain_db,
        ));
    }
    if alignment.highshelf_gain_db.abs() >= spectral_align::MIN_CORRECTION_DB {
        filters.push(Biquad::new(
            BiquadFilterType::Highshelf,
            spectral_align::HIGHSHELF_FREQ,
            sample_rate,
            DEFAULT_Q_HIGH_LOW_PASS,
            alignment.highshelf_gain_db,
        ));
    }
    let mut shifted = curve.clone();
    shifted.spl += exported_flat_gain;
    let corrected = if filters.is_empty() {
        shifted
    } else {
        let filter_response =
            response::compute_peq_complex_response(&filters, &curve.freq, sample_rate);
        response::apply_complex_response(&shifted, &filter_response)
    };
    let score_pre =
        autoeq_optim::loss::flat_loss(&curve.freq, &(&curve.spl - &target.spl), min_freq, max_freq);
    let score_post = autoeq_optim::loss::flat_loss(
        &corrected.freq,
        &(&corrected.spl - &target.spl),
        min_freq,
        max_freq,
    );
    let fit_max_freq = curve
        .freq
        .iter()
        .copied()
        .filter(|frequency| frequency.is_finite())
        .reduce(f64::max)
        .unwrap_or(20_000.0)
        .min(20_000.0);
    let fit_pre = autoeq_optim::loss::flat_loss(
        &curve.freq,
        &(&curve.spl - &target.spl),
        broadband_min_freq,
        fit_max_freq,
    );
    let fit_post = autoeq_optim::loss::flat_loss(
        &corrected.freq,
        &(&corrected.spl - &target.spl),
        broadband_min_freq,
        fit_max_freq,
    );
    if broadband_correction_rejected(score_pre, score_post)
        || broadband_correction_rejected(fit_pre, fit_post)
    {
        warn!(
            "  Broadband correction rejected: deviation from target {:.4} -> {:.4} (worse by {:.0}%). Shelf fit likely confused by room modes or HPF rolloff.",
            score_pre,
            score_post,
            (score_post / score_pre - 1.0) * 100.0,
        );
        unchanged_broadband(curve)
    } else {
        BroadbandPreCorrection {
            curve_for_optim: corrected,
            plugins,
            biquads: filters,
            mean_shift: exported_flat_gain,
        }
    }
}

fn detect_broadband_f3(
    room_config: &RoomConfig,
    f3_curve: &Curve,
    min_freq: f64,
    max_freq: f64,
) -> Option<f64> {
    excursion::detect_f3_with_config(
        f3_curve,
        None,
        room_config.optimizer.excursion_protection.as_ref(),
    )
    .ok()
    .filter(|result| result.f3_hz > min_freq && result.f3_hz < max_freq * 0.5)
    .map(|result| result.f3_hz)
}

fn safe_broadband_lowshelf_gain(detected_f3: Option<f64>, lowshelf_gain_db: f64) -> f64 {
    if detected_f3.is_some() && lowshelf_gain_db > 0.0 {
        0.0
    } else {
        lowshelf_gain_db
    }
}

fn unchanged_broadband(curve: &Curve) -> BroadbandPreCorrection {
    BroadbandPreCorrection {
        curve_for_optim: curve.clone(),
        plugins: Vec::new(),
        biquads: Vec::new(),
        mean_shift: 0.0,
    }
}

pub fn broadband_correction_rejected(pre_score: f64, post_score: f64) -> bool {
    const MAX_WORSENING_RATIO: f64 = 1.2;
    post_score > pre_score * MAX_WORSENING_RATIO
}

pub fn generate_excursion_filters(
    room_config: &RoomConfig,
    curve: &Curve,
    sample_rate: f64,
) -> Vec<Biquad> {
    let Some(config) = room_config
        .optimizer
        .excursion_protection
        .as_ref()
        .filter(|config| config.enabled)
    else {
        return Vec::new();
    };
    info!("  Applying excursion protection...");
    match excursion::generate_excursion_protection(curve, config, sample_rate) {
        Ok(result) => {
            info!(
                "  Excursion protection: F3={:.1}Hz, HPF={:.1}Hz ({} filters)",
                result.f3_hz,
                result.hpf_frequency,
                result.filters.len()
            );
            result.filters
        }
        Err(error) => {
            warn!(
                "  Excursion protection failed: {}. Continuing without protection.",
                error
            );
            Vec::new()
        }
    }
}

pub fn maybe_clamp_min_freq_for_target_tilt(
    channel_name: &str,
    room_config: &RoomConfig,
    curve: &Curve,
    target_tilt_curve: Option<&Curve>,
    min_freq: f64,
    max_freq: f64,
) -> f64 {
    if target_tilt_curve.is_some() && system_has_subwoofer(room_config) {
        match excursion::detect_f3_with_config(
            curve,
            None,
            room_config.optimizer.excursion_protection.as_ref(),
        ) {
            Ok(result) if result.f3_hz > min_freq && result.f3_hz < max_freq * 0.5 => {
                info!(
                    "  Tilt active + subwoofer: clamping min_freq from {:.1}Hz to F3={:.1}Hz to prevent bass over-boost below rolloff",
                    min_freq, result.f3_hz
                );
                return result.f3_hz;
            }
            Err(error) => debug!(
                "  F3 detection failed for tilt clamping: {}. Using configured min_freq.",
                error
            ),
            _ => {}
        }
    } else if target_tilt_curve.is_some() {
        debug!(
            "  Tilt active but no subwoofer: skipping F3 min_freq clamping for '{}' (full-range speakers)",
            channel_name
        );
    }
    min_freq
}

fn system_has_subwoofer(room_config: &RoomConfig) -> bool {
    room_config
        .system
        .as_ref()
        .map(|system| {
            system
                .subwoofers
                .as_ref()
                .is_some_and(|subwoofers| !subwoofers.outputs.is_empty())
        })
        .unwrap_or_else(|| {
            room_config.speakers.keys().any(|name| {
                name.eq_ignore_ascii_case("lfe") || name.to_lowercase().starts_with("sub")
            })
        })
}

#[cfg(test)]
mod tests {
    use autoeq_core::MeasurementSource;
    use roomeq_model::{
        ExcursionProtectionConfig, OptimizerConfig, SpeakerConfig, TargetResponseConfig,
    };

    use super::*;
    use crate::{PreparedCea2034, PreparedChannelMeasurements};

    fn flat_curve() -> Curve {
        Curve {
            freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 96),
            spl: Array1::from_elem(96, 80.0),
            ..Curve::default()
        }
    }

    fn prepared(curve: Curve) -> PreparedChannelInput {
        PreparedChannelInput::new(
            PreparedChannelMeasurements::new(curve.clone(), vec![curve], false),
            None,
            PreparedCea2034::default(),
            crate::eq::EqResources::default(),
        )
    }

    #[test]
    fn default_preprocessing_is_path_free_and_identity() {
        let curve = flat_curve();
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 500.0,
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::build_target_context("left", &config, &curve, None);
        let features =
            preprocess_channel("left", &prepared, &config, 48_000.0, None, &mut target).unwrap();

        assert_eq!(features.curve.spl, curve.spl);
        assert!(features.excursion_filters.is_empty());
        assert!(features.cea2034_plugins.is_empty());
        assert!(features.broadband_plugins.is_empty());
    }

    #[test]
    fn cea2034_plugin_declares_source_model_prefilter_scope() {
        let plugin = create_cea2034_plugin(&[], None);
        assert_eq!(
            plugin.parameters.get("room_eq_audibility_scope"),
            Some(&serde_json::json!("source_model_prefilter_exempt"))
        );
        assert_eq!(
            plugin.parameters.get("label"),
            Some(&serde_json::json!("cea2034_speaker_correction"))
        );
    }

    #[test]
    fn band_limited_sub_room_null_keeps_later_bass_in_correction_band() {
        let curve = Curve {
            freq: ndarray::array![20.0, 30.0, 35.0, 50.0, 80.0, 130.0, 180.0, 200.0],
            spl: ndarray::array![80.0, 85.0, 60.0, 40.0, 82.0, 68.0, 45.0, 20.0],
            ..Default::default()
        };
        let input = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 16000.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut target = crate::channel_target::build_target_context("LFE", &config, &curve, None);
        preprocess_channel("LFE", &input, &config, 48000.0, None, &mut target).unwrap();
        assert_eq!(target.max_freq, 130.0);
    }

    #[test]
    fn preprocessing_caps_correction_at_detected_upper_passband() {
        let mut curve = flat_curve();
        for (frequency_hz, level_db) in curve.freq.iter().zip(curve.spl.iter_mut()) {
            if *frequency_hz > 8_000.0 {
                *level_db -= 30.0;
            }
        }
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 20_000.0,
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::build_target_context("rear", &config, &curve, None);

        preprocess_channel("rear", &prepared, &config, 48_000.0, None, &mut target).unwrap();

        assert!(
            (6_000.0..9_000.0).contains(&target.max_freq),
            "unexpected correction ceiling: {:.1} Hz",
            target.max_freq
        );
    }

    #[test]
    fn excursion_filters_are_generated_and_applied() {
        let curve = flat_curve();
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                excursion_protection: Some(ExcursionProtectionConfig {
                    enabled: true,
                    auto_detect_f3: false,
                    manual_f3_hz: Some(60.0),
                    ..ExcursionProtectionConfig::default()
                }),
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let filters = generate_excursion_filters(&config, &curve, 48_000.0);
        assert!(!filters.is_empty());
        assert_ne!(
            apply_excursion_filters_to_curve(curve.clone(), &filters, 48_000.0).spl,
            curve.spl
        );
    }

    #[test]
    fn excursion_protection_raises_score_band_floor() {
        let curve = flat_curve();
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 500.0,
                excursion_protection: Some(ExcursionProtectionConfig {
                    enabled: true,
                    auto_detect_f3: false,
                    manual_f3_hz: Some(60.0),
                    ..ExcursionProtectionConfig::default()
                }),
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::build_target_context("left", &config, &curve, None);
        let features =
            preprocess_channel("left", &prepared, &config, 48_000.0, None, &mut target).unwrap();

        assert!(
            features.score_min_freq > 20.0,
            "score band must start at the excursion HPF, got {}",
            features.score_min_freq
        );
        assert!(features.score_min_freq <= 500.0);
        let expected = flatness_score_in_range(&features.curve, features.score_min_freq, 500.0);
        assert_eq!(target.pre_score, expected);
    }

    #[test]
    fn no_excursion_protection_keeps_optimizer_score_band() {
        let curve = flat_curve();
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 500.0,
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::build_target_context("left", &config, &curve, None);
        let features =
            preprocess_channel("left", &prepared, &config, 48_000.0, None, &mut target).unwrap();
        assert_eq!(features.score_min_freq, 20.0);
    }

    #[test]
    fn broadband_f3_comes_from_raw_curve_and_positive_shelves_are_suppressed() {
        let freq = Array1::logspace(10.0, f64::log10(20.0), f64::log10(1_000.0), 100);
        let raw = Curve {
            spl: freq.mapv(|frequency| {
                let ratio = frequency / 60.0;
                80.0 + 20.0 * (ratio.powi(2) / (1.0 + ratio.powi(2))).max(1e-6).log10()
            }),
            freq: freq.clone(),
            ..Curve::default()
        };
        let already_highpassed = Curve {
            freq,
            spl: Array1::from_elem(100, 80.0),
            ..Curve::default()
        };
        let config = RoomConfig::default();

        let raw_f3 = detect_broadband_f3(&config, &raw, 20.0, 1_000.0);
        let processed_f3 = detect_broadband_f3(&config, &already_highpassed, 20.0, 1_000.0);
        assert!(raw_f3.is_some_and(|f3| (40.0..80.0).contains(&f3)));
        assert_eq!(processed_f3, None);

        assert_eq!(safe_broadband_lowshelf_gain(Some(250.0), 6.0), 0.0);
        assert_eq!(safe_broadband_lowshelf_gain(Some(60.0), 3.0), 0.0);
        assert_eq!(safe_broadband_lowshelf_gain(Some(250.0), -3.0), -3.0);
        assert_eq!(safe_broadband_lowshelf_gain(None, 6.0), 6.0);
    }

    #[test]
    fn broadband_disabled_is_identity_and_rejection_threshold_is_strict() {
        let curve = flat_curve();
        let result = apply_broadband_precorrection(
            &RoomConfig::default(),
            &curve,
            80.0,
            20.0,
            500.0,
            48_000.0,
        );
        assert_eq!(result.curve_for_optim.spl, curve.spl);
        assert!(!broadband_correction_rejected(1.0, 1.1));
        assert!(broadband_correction_rejected(1.0, 1.21));
    }

    #[test]
    fn broadband_precorrection_respects_active_correction_band() {
        let mut curve = flat_curve();
        curve.spl = curve
            .freq
            .mapv(|frequency| 80.0 + 3.0 * (frequency / 1000.0).log2());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 1600.0,
                target_response: Some(TargetResponseConfig {
                    broadband_precorrection: true,
                    ..TargetResponseConfig::default()
                }),
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let result = apply_broadband_precorrection(&config, &curve, 80.0, 20.0, 1600.0, 48000.0);
        assert_eq!(result.curve_for_optim.spl, curve.spl);
        assert!(result.biquads.is_empty());
        assert!(result.plugins.is_empty());
    }

    #[test]
    fn tilt_minimum_clamps_only_when_a_subwoofer_is_present() {
        let mut curve = flat_curve();
        for (frequency, level) in curve.freq.iter().zip(curve.spl.iter_mut()) {
            if *frequency < 80.0 {
                *level -= 24.0 * (80.0 / *frequency).log2();
            }
        }
        let tilt = flat_curve();
        let mut config = RoomConfig::default();
        assert_eq!(
            maybe_clamp_min_freq_for_target_tilt("left", &config, &curve, Some(&tilt), 20.0, 500.0,),
            20.0
        );
        config.speakers.insert(
            "sub".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve.clone())),
        );
        assert!(
            maybe_clamp_min_freq_for_target_tilt("left", &config, &curve, Some(&tilt), 20.0, 500.0,)
                > 20.0
        );
    }

    #[test]
    fn pre_score_uses_the_same_tilt_reference_as_post_score() {
        let mut curve = flat_curve();
        let tilt_spl = curve
            .freq
            .mapv(|frequency| -3.0 * (frequency / 1_000.0).log2());
        curve.spl += &tilt_spl;
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 20_000.0,
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::TargetContext {
            target_tilt_curve: Some(Curve {
                freq: curve.freq.clone(),
                spl: tilt_spl,
                ..Curve::default()
            }),
            min_freq: 20.0,
            max_freq: 20_000.0,
            pre_score: f64::NAN,
            mean_spl: 80.0,
            cea2034_active: false,
        };

        preprocess_channel("left", &prepared, &config, 48_000.0, None, &mut target).unwrap();
        assert!(
            target.pre_score < 1e-4,
            "tilt-referenced pre-score was {}",
            target.pre_score
        );
    }

    #[test]
    fn broadband_feature_flag_flows_into_preprocessed_contract() {
        let curve = flat_curve();
        let prepared = prepared(curve.clone());
        let config = RoomConfig {
            optimizer: OptimizerConfig {
                min_freq: 20.0,
                max_freq: 500.0,
                target_response: Some(TargetResponseConfig {
                    broadband_precorrection: true,
                    ..TargetResponseConfig::default()
                }),
                ..OptimizerConfig::default()
            },
            ..RoomConfig::default()
        };
        let mut target = crate::channel_target::build_target_context("left", &config, &curve, None);
        let features =
            preprocess_channel("left", &prepared, &config, 48_000.0, None, &mut target).unwrap();
        assert!(features.broadband_enabled);
        assert_eq!(features.curve.freq, curve.freq);
    }
}
