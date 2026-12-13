use super::apply::{gd_delay_padding_samples, realize_gd_fir_delay};
use crate::Curve;
use crate::eq::{EqResources, PreparedEqTarget};
pub use crate::fir_design::FirPhase;
use ndarray::Array1;
use roomeq_model::OptimizerConfig;
use std::error::Error;
use std::sync::Once;

static EXCESS_PHASE_IDENTITY_WARNING: Once = Once::new();
/// The slice of optimizer configuration the FIR design lane consumes.
///
/// FIR design functions take this instead of the whole
/// [`OptimizerConfig`]: the FIR settings, the resolved correction band,
/// and the magnitude-smoothing denominator are all they read. Callers at
/// the workflow boundary extract it once via
/// [`Self::from_optimizer_config`].
#[derive(Debug, Clone)]
pub struct FirDesignSettings<'a> {
    fir: std::borrow::Cow<'a, roomeq_model::FirConfig>,
    /// Active correction band `[low, high]` in Hz.
    pub band_hz: [f64; 2],
    /// Smoothing denominator (`1/smooth_n` octave) for magnitude bases.
    pub smooth_n: usize,
}

impl<'a> FirDesignSettings<'a> {
    /// Extract the FIR design slice from a full optimizer configuration.
    ///
    /// # Errors
    /// Returns an error when the configuration carries no FIR section,
    /// matching the historical FIR-generation failure.
    pub fn from_optimizer_config(config: &'a OptimizerConfig) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            fir: std::borrow::Cow::Borrowed(
                config.fir.as_ref().ok_or("FIR configuration missing")?,
            ),
            band_hz: config.active_correction_band(),
            smooth_n: config.smooth_n,
        })
    }

    /// The borrowed FIR configuration section.
    pub fn fir(&self) -> &roomeq_model::FirConfig {
        &self.fir
    }

    /// Whether the configured FIR phase is linear-phase.
    pub fn is_linear(&self) -> bool {
        self.fir.phase.eq_ignore_ascii_case("linear")
    }

    /// Whether the configured FIR phase is minimum-phase or Kirkeby.
    pub fn is_minimum_or_kirkeby(&self) -> bool {
        self.fir.phase.eq_ignore_ascii_case("minimum")
            || self.fir.phase.eq_ignore_ascii_case("kirkeby")
    }

    /// Whether Kirkeby excess-phase correction was requested.
    pub fn corrects_excess_phase(&self) -> bool {
        self.fir.phase.eq_ignore_ascii_case("kirkeby") && self.fir.correct_excess_phase
    }

    /// The same settings with excess-phase correction disabled
    /// (magnitude-only fallback); other fields are preserved.
    pub fn magnitude_only(mut self) -> Self {
        self.fir.to_mut().correct_excess_phase = false;
        self
    }
}

static MISSING_PHASE_FALLBACK_WARNING: Once = Once::new();

/// Fit the realized finite FIR, not just the pre-window inversion spectrum.
/// Windowing a band-limited excess-phase inverse can attenuate its bass even
/// when the requested magnitude was correct. Retain only improving candidates.
pub fn generate_group_residual_fir_prepared(
    measurement: &Curve,
    settings: &FirDesignSettings<'_>,
    target: &Curve,
    sample_rate: f64,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let [active_min_freq, active_max_freq] = settings.band_hz;
    let mut best = generate_fir_correction_prepared(measurement, settings, target, sample_rate)?;
    if !settings.corrects_excess_phase() {
        return Ok(best);
    }
    let fir = settings.fir();
    let evaluate = |coeffs: &[f64]| {
        let response =
            crate::response::compute_fir_complex_response(coeffs, &measurement.freq, sample_rate);
        let corrected = crate::response::apply_complex_response(measurement, &response);
        let score =
            crate::group::target_error_score(&corrected, target, active_min_freq, active_max_freq);
        (score, corrected)
    };
    let (mut best_score, mut realized) = evaluate(&best);
    let initial_score = best_score;
    let mut design_target = target.clone();
    for _ in 0..6 {
        if best_score < 0.05 {
            break;
        }
        for i in 0..design_target.freq.len() {
            if (active_min_freq..=active_max_freq).contains(&design_target.freq[i]) {
                let error = target.spl[i] - realized.spl[i];
                design_target.spl[i] = (design_target.spl[i] + 0.8 * error)
                    .clamp(target.spl[i] - 12.0, target.spl[i] + 12.0);
            }
        }
        let candidate =
            generate_fir_correction_prepared(measurement, settings, &design_target, sample_rate)?;
        let (score, candidate_curve) = evaluate(&candidate);
        // Keep the existing Kirkeby boost limit (or a stricter explicit cap).
        let boost_limit = fir.max_boost_db.unwrap_or(15.0);
        let boost_ok = candidate_curve
            .spl
            .iter()
            .zip(measurement.spl.iter())
            .all(|(&after, &before)| after.is_finite() && after - before <= boost_limit + 0.1);
        if !score.is_finite() || !boost_ok || score >= best_score {
            break;
        }
        best_score = score;
        best = candidate;
        realized = candidate_curve;
    }
    log::info!(
        "Realized residual FIR target RMS: {initial_score:.3} -> {best_score:.3} dB ({} taps)",
        best.len()
    );
    Ok(best)
}

/// Resolve a workflow-prepared FIR target on the measurement grid.
pub fn prepared_fir_target_curve(
    measurement: &Curve,
    band_hz: [f64; 2],
    resources: &EqResources,
) -> Curve {
    let [active_min_freq, active_max_freq] = band_hz;
    let mut target = match resources.target.as_ref() {
        Some(PreparedEqTarget::Curve(target)) => {
            autoeq_core::normalize_and_interpolate_response(&measurement.freq, target)
        }
        Some(PreparedEqTarget::Predefined(name)) => {
            autoeq_core::build_target_curve_by_name(name, &measurement.freq, measurement)
        }
        None => {
            let (sum, count) = measurement
                .freq
                .iter()
                .zip(measurement.spl.iter())
                .filter_map(|(&frequency, &level)| {
                    (frequency >= active_min_freq && frequency <= active_max_freq).then_some(level)
                })
                .fold((0.0, 0_usize), |(sum, count), level| {
                    (sum + level, count + 1)
                });
            let mean_level = if count == 0 { 0.0 } else { sum / count as f64 };
            Curve {
                freq: measurement.freq.clone(),
                spl: Array1::from_elem(measurement.freq.len(), mean_level),
                phase: None,
                ..Curve::default()
            }
        }
    };
    let measurement_mean = crate::analysis::response_metrics::mean_response_in_range(
        measurement,
        active_min_freq,
        active_max_freq,
    );
    let target_mean = crate::analysis::response_metrics::mean_response_in_range(
        &target,
        active_min_freq,
        active_max_freq,
    );
    // IIR and FIR stages must share the same immutable measured reference.
    // In particular, a bass-only correction band is not a level-reference band.
    let reference = crate::spectral_align::limited_correction_target_reference(
        measurement,
        &target,
        active_max_freq,
    )
    .unwrap_or(measurement_mean - target_mean);
    if reference.is_finite() {
        target.spl += reference;
    }
    target
}

/// Add the neutral `target_response` tilt shape to an absolute target.
///
/// The optimizer flattens the tilt-subtracted measurement, so the delivered
/// response should retain the tilt shape around its band level. A flat
/// prepared target would judge that intentional tilt as an error. The tilt
/// is centered on the active band so the prepared level reference is kept.
pub fn apply_neutral_target_tilt(
    target: &mut Curve,
    measurement: &Curve,
    config: &OptimizerConfig,
    channel_name: &str,
) {
    let Some(target_response) = config.target_response.as_ref() else {
        return;
    };
    let room_config = roomeq_model::RoomConfig {
        optimizer: config.clone(),
        ..roomeq_model::RoomConfig::default()
    };
    let Some(tilt) = crate::channel_target::build_target_tilt_curve(
        channel_name,
        &room_config,
        measurement,
        false,
    ) else {
        return;
    };
    let [active_min_freq, active_max_freq] = config.active_correction_band();
    let tilt = autoeq_core::interpolate_log_space(&target.freq, &tilt);
    let tilt_mean = crate::analysis::response_metrics::mean_response_in_range(
        &tilt,
        active_min_freq,
        active_max_freq,
    );
    if !tilt_mean.is_finite() {
        return;
    }
    for (level, tilt_db) in target.spl.iter_mut().zip(tilt.spl.iter()) {
        *level += tilt_db - tilt_mean;
    }
    let _ = target_response;
}

/// Generate FIR coefficients using only workflow-prepared in-memory resources.
pub fn generate_fir_correction_with_resources(
    measurement: &Curve,
    config: &OptimizerConfig,
    resources: &EqResources,
    sample_rate: f64,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let target = prepared_fir_target_curve(measurement, config.active_correction_band(), resources);
    let settings = FirDesignSettings::from_optimizer_config(config)?;
    generate_fir_correction_prepared(measurement, &settings, &target, sample_rate)
}

fn correction_rms_db(measurement: &Curve, target: &Curve, min_freq: f64, max_freq: f64) -> f64 {
    let (sum_squares, count) = measurement
        .freq
        .iter()
        .zip(measurement.spl.iter())
        .zip(target.spl.iter())
        .filter(|((frequency, _), _)| **frequency >= min_freq && **frequency <= max_freq)
        .fold((0.0, 0_usize), |(sum, count), ((_, measured), desired)| {
            (sum + (desired - measured).powi(2), count + 1)
        });
    if count == 0 {
        0.0
    } else {
        (sum_squares / count as f64).sqrt()
    }
}

fn is_effectively_identity_fir(coefficients: &[f64]) -> bool {
    let Some((peak_index, peak)) = coefficients
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
    else {
        return false;
    };
    let off_peak = coefficients
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != peak_index)
        .map(|(_, coefficient)| coefficient.abs())
        .reduce(f64::max)
        .unwrap_or(0.0);
    (peak.abs() - 1.0).abs() <= 1.0e-5 && off_peak <= 1.0e-8
}

/// Retry an identity-like excess-phase result only for a nontrivial target.
pub(super) fn recover_excess_phase_identity(
    coefficients: Vec<f64>,
    correct_excess_phase: bool,
    correction_rms: f64,
    magnitude_only: impl FnOnce() -> Vec<f64>,
) -> Vec<f64> {
    if correct_excess_phase && correction_rms > 0.1 && is_effectively_identity_fir(&coefficients) {
        EXCESS_PHASE_IDENTITY_WARNING.call_once(|| {
            log::warn!(
                "One or more excess-phase FIR designs collapsed to identity despite a non-trivial magnitude correction; retrying magnitude-only Kirkeby inversion"
            );
        });
        magnitude_only()
    } else {
        coefficients
    }
}

/// Generate an FIR correction filter for a single channel
///
/// This is the main entry point for FIR-based room correction. It handles:
/// - Phase type selection (linear, minimum, or kirkeby)
/// - FIR coefficient generation
///
/// # Arguments
/// * `measurement` - The room measurement curve
/// * `settings` - FIR design slice (FIR config, correction band, smoothing)
/// * `target_curve` - Prepared target curve on the measurement frequency grid
/// * `sample_rate` - Sample rate in Hz
///
/// # Returns
/// * Vector of FIR coefficients on success
pub fn generate_fir_correction_prepared(
    measurement: &Curve,
    settings: &FirDesignSettings<'_>,
    target_curve: &Curve,
    sample_rate: f64,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let requested =
        generate_fir_correction_prepared_raw(measurement, settings, target_curve, sample_rate)?;
    if !settings.corrects_excess_phase() || measurement.phase.is_none() {
        return Ok(requested);
    }

    // A complex inverse has the desired magnitude before truncation/windowing,
    // not necessarily afterwards. In particular, long acoustic delays can put
    // its energy outside the available taps. Do not sacrifice magnitude EQ to
    // an unrealizable excess-phase request.
    let magnitude_settings = settings.clone().magnitude_only();
    let magnitude = generate_fir_correction_prepared_raw(
        measurement,
        &magnitude_settings,
        target_curve,
        sample_rate,
    )?;
    let [low, high] = settings.band_hz;
    let score = |coefficients: &[f64]| {
        let transfer = crate::response::compute_fir_complex_response(
            coefficients,
            &measurement.freq,
            sample_rate,
        );
        let realized = crate::response::apply_complex_response(measurement, &transfer);
        crate::group::target_error_score(&realized, target_curve, low, high)
    };
    let requested_error = score(&requested);
    let magnitude_error = score(&magnitude);
    // Keep feasible phase correction, allowing only negligible realization
    // differences. Runtime electrical/acoustic acceptance still applies later.
    if magnitude_error.is_finite()
        && (!requested_error.is_finite() || requested_error > magnitude_error + 0.05)
    {
        log::warn!(
            "Excess-phase FIR magnitude regression after realization ({requested_error:.3} dB vs \
             {magnitude_error:.3} dB magnitude-only over {low:.1}-{high:.1} Hz); \
             retaining magnitude correction without excess-phase inversion"
        );
        Ok(magnitude)
    } else {
        Ok(requested)
    }
}

fn checked_coefficients(
    coefficients: Vec<f64>,
    requested_taps: usize,
) -> Result<Vec<f64>, Box<dyn Error>> {
    if coefficients.len() != requested_taps || coefficients.iter().any(|tap| !tap.is_finite()) {
        return Err("FIR design produced an invalid tap count or nonfinite coefficients".into());
    }
    Ok(coefficients)
}

// Apply the warrant to the regularized design spectrum, retaining original
// acquisition support rather than inferring it from the dense FFT grid.
pub(super) fn generate_resolved_kirkeby(
    measurement: &Curve,
    target: &Curve,
    settings: &FirDesignSettings<'_>,
    design: &math_audio_iir_fir::FirDesignConfig,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let support = measurement.retained_resolution();
    let [source_low, source_high] = support
        .support_band_hz()
        .ok_or("Kirkeby correction has no common measurement resolution support")?;
    let band = [
        design.min_freq.max(source_low),
        design.max_freq.min(source_high),
    ];
    if band[0] >= band[1] {
        return Err("Kirkeby correction band has no measurement resolution support".into());
    }
    let supported_design = math_audio_iir_fir::FirDesignConfig {
        min_freq: band[0],
        max_freq: band[1],
        ..design.clone()
    };
    let upper_envelope = fir_boost_envelope(measurement, settings.fir().max_boost_db);
    let mut context = math_audio_iir_fir::FirDesignContext::new();
    context.generate_kirkeby_correction_with_magnitude_projection(
        &measurement.freq.to_vec(),
        &measurement.spl.to_vec(),
        measurement
            .phase
            .as_ref()
            .map(|phase| phase.to_vec())
            .as_deref(),
        &target.spl.to_vec(),
        &supported_design,
        |frequencies, magnitude| -> Result<(), Box<dyn Error>> {
            let spectrum = Curve {
                freq: Array1::from_vec(frequencies.to_vec()),
                spl: Array1::from_vec(magnitude.to_vec()),
                resolution: Some(support.clone()),
                ..Default::default()
            };
            let mut basis = autoeq_core::curve_transforms::ResolutionMagnitudeBasis::new(
                &spectrum,
                &spectrum.spl,
                1.0 / settings.smooth_n.max(1) as f64,
                band,
            )?;
            basis.cap_positive_support(&measurement.freq, &upper_envelope)?;
            let constrained = basis.evaluate(&spectrum.freq);
            magnitude.copy_from_slice(
                constrained
                    .as_slice()
                    .ok_or("Noncontiguous FIR magnitude")?,
            );
            Ok(())
        },
    )
}

fn fir_boost_envelope(measurement: &Curve, max_boost_db: Option<f64>) -> Array1<f64> {
    let cap = max_boost_db.unwrap_or(f64::MAX / 4.0);
    Array1::from_iter(
        super::fir_null_mask(measurement)
            .into_iter()
            .map(|protected| if protected { 0.0 } else { cap }),
    )
}

fn generate_fir_correction_prepared_raw(
    measurement: &Curve,
    settings: &FirDesignSettings<'_>,
    target_curve: &Curve,
    sample_rate: f64,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let [active_min_freq, active_max_freq] = settings.band_hz;
    let fir_config = settings.fir();
    let n_taps = fir_config.taps;

    // Library entry points also accept programmatically constructed configs;
    // validate before allocations or unchecked numerical design kernels.
    if !sample_rate.is_finite()
        || sample_rate <= 0.0
        || sample_rate > crate::fir_design::MAX_CHECKED_SAMPLE_RATE
    {
        return Err(
            crate::fir_design::FirDesignError::InvalidSampleRate { value: sample_rate }.into(),
        );
    }
    if !(crate::fir_design::MIN_CHECKED_TAPS..=crate::fir_design::MAX_CHECKED_TAPS)
        .contains(&n_taps)
    {
        return Err(crate::fir_design::FirDesignError::InvalidTapCount { n_taps }.into());
    }
    if measurement.freq.len() < 2 {
        return Err("Prepared FIR measurement needs at least two frequency bins".into());
    }
    if !active_min_freq.is_finite()
        || !active_max_freq.is_finite()
        || active_min_freq <= 0.0
        || active_max_freq <= active_min_freq
        || active_max_freq > sample_rate / 2.0
    {
        return Err(
            crate::fir_design::FirDesignError::UnsupportedFrequencySpan {
                min_freq: active_min_freq,
                max_freq: active_max_freq,
                nyquist: sample_rate / 2.0,
            }
            .into(),
        );
    }
    if fir_config
        .max_boost_db
        .is_some_and(|boost| !boost.is_finite() || boost < 0.0)
    {
        return Err("FIR maximum boost must be finite and nonnegative".into());
    }
    if !fir_config.phase_smoothing.is_finite() || fir_config.phase_smoothing < 0.0 {
        return Err("FIR phase smoothing must be finite and nonnegative".into());
    }
    if fir_config.pre_ringing.as_ref().is_some_and(|policy| {
        !policy.threshold_db.is_finite()
            || !policy.max_time_s.is_finite()
            || policy.max_time_s < 0.0
    }) {
        return Err("FIR pre-ringing policy must have finite values and nonnegative time".into());
    }

    // Prepared targets must already share the measurement grid. In particular,
    // boost capping below is pointwise, not an interpolation operation.
    if target_curve.freq != measurement.freq
        || target_curve.spl.len() != measurement.freq.len()
        || measurement.spl.len() != measurement.freq.len()
    {
        return Err(
            "Prepared FIR target and levels must match the measurement frequency grid".into(),
        );
    }

    measurement.validate("prepared FIR measurement")?;
    target_curve.validate("prepared FIR target")?;

    // Constrain the magnitude proposal on the original numerical support.
    // Preserve the measurement itself: changing it would also change the
    // minimum/excess-phase decomposition used by Kirkeby inversion.
    let correction = &target_curve.spl - &measurement.spl;
    if !fir_config.phase.eq_ignore_ascii_case("kirkeby")
        && fir_config.max_boost_db.is_none()
        && correction
            .iter()
            .any(|gain| !10.0_f64.powf(*gain / 20.0).is_finite())
    {
        // Conditioning must not turn an unrepresentable inversion into an
        // apparently valid neutral result merely because support is sparse.
        return Err("FIR proposal would produce nonfinite coefficients".into());
    }
    let correction = if let Some(max_boost) = fir_config.max_boost_db {
        correction.mapv(|gain| gain.min(max_boost))
    } else {
        correction
    };
    // Cap the input proposal before projection. Clipping individual projected
    // samples afterwards could reintroduce unsupported narrow features.
    let [source_min, source_max] = measurement
        .retained_resolution()
        .support_band_hz()
        .ok_or("prepared FIR has no original measurement resolution support")?;
    let supported_band = [
        active_min_freq.max(source_min),
        active_max_freq.min(source_max),
    ];
    // The basis stays neutral outside full supported features. An extrapolated
    // display grid must neither acquire correction support nor abort the fit.
    let mut magnitude_basis = autoeq_core::curve_transforms::ResolutionMagnitudeBasis::new(
        measurement,
        &correction,
        1.0 / settings.smooth_n.max(1) as f64,
        supported_band,
    )?;
    magnitude_basis.cap_positive_support(
        &measurement.freq,
        &fir_boost_envelope(measurement, fir_config.max_boost_db),
    )?;
    let mut resolved_target = target_curve.clone();
    resolved_target.spl = &measurement.spl + &magnitude_basis.evaluate(&measurement.freq);
    let target_curve = &resolved_target;

    if fir_config.phase.to_lowercase() == "kirkeby" {
        // Use Kirkeby regularized inversion with optional excess phase correction
        let pre_ringing =
            fir_config
                .pre_ringing
                .as_ref()
                .map(|pr| math_audio_iir_fir::PreRingingConfig {
                    threshold_db: pr.threshold_db,
                    max_time_s: pr.max_time_s,
                });
        let design = math_audio_iir_fir::FirDesignConfig {
            n_taps,
            sample_rate,
            phase: FirPhase::Kirkeby,
            min_freq: active_min_freq,
            max_freq: active_max_freq,
            correct_excess_phase: fir_config.correct_excess_phase && measurement.phase.is_some(),
            phase_smoothing_octaves: fir_config.phase_smoothing,
            pre_ringing,
            ..Default::default()
        };
        if fir_config.correct_excess_phase && measurement.phase.is_none() {
            MISSING_PHASE_FALLBACK_WARNING.call_once(|| {
                log::warn!(
                    "Excess-phase FIR correction requested but measurement has no phase data; falling back to magnitude-only Kirkeby inversion"
                );
            });
        }
        let coeffs = generate_resolved_kirkeby(measurement, target_curve, settings, &design)?;
        let correction_rms =
            correction_rms_db(measurement, target_curve, active_min_freq, active_max_freq);
        let coeffs = if design.correct_excess_phase
            && correction_rms > 0.1
            && is_effectively_identity_fir(&coeffs)
        {
            let magnitude_design = math_audio_iir_fir::FirDesignConfig {
                correct_excess_phase: false,
                ..design
            };
            let fallback =
                generate_resolved_kirkeby(measurement, target_curve, settings, &magnitude_design)?;
            recover_excess_phase_identity(coeffs, true, correction_rms, || fallback)
        } else {
            coeffs
        };
        checked_coefficients(coeffs, n_taps)
    } else {
        // Evaluate the supported analytic basis on the designer's exact FFT
        // bins; interpolation of a coarse sampled proposal must not reshape
        // the boundary transitions. A sub-bin neutral anchor fixes DC.
        let fft_size = (n_taps * 8).next_power_of_two().max(4096);
        let step = sample_rate / fft_size as f64;
        let anchor = (step * 0.5).min(active_min_freq * 0.5);
        let freqs: Vec<f64> = std::iter::once(anchor)
            .chain((1..=fft_size / 2).map(|index| index as f64 * step))
            .collect();
        let magnitude_db: Vec<f64> = freqs
            .iter()
            .map(|&frequency| magnitude_basis.at(frequency))
            .collect();

        let phase_type = match fir_config.phase.to_lowercase().as_str() {
            "linear" => FirPhase::Linear,
            "minimum" => FirPhase::Minimum,
            _ => return Err(format!("Unknown FIR phase type: {}", fir_config.phase).into()),
        };

        // Convert pre-ringing config if present
        let pre_ringing =
            fir_config
                .pre_ringing
                .as_ref()
                .map(|pr| math_audio_iir_fir::PreRingingConfig {
                    threshold_db: pr.threshold_db,
                    max_time_s: pr.max_time_s,
                });

        // A causal minimum-phase impulse begins at tap zero. Symmetric windows
        // (the default Blackman) are zero at tap zero and would erase the
        // leading energy, destroying the minimum-phase result. Truncation is
        // sufficient for that phase type.
        let fir_design_config = math_audio_iir_fir::FirDesignConfig {
            n_taps,
            sample_rate,
            phase: phase_type,
            pre_ringing,
            window: if phase_type == FirPhase::Minimum {
                math_audio_iir_fir::WindowType::Rectangular
            } else {
                math_audio_iir_fir::FirDesignConfig::default().window
            },
            ..Default::default()
        };

        let coeffs = math_audio_iir_fir::generate_fir_from_response(
            &freqs,
            &magnitude_db,
            &fir_design_config,
        );
        checked_coefficients(coeffs, n_taps)
    }
}

/// Generate a correction FIR and apply an optional group-delay alignment
/// target to the selected channel.
/// All channels receive the common causal padding returned by
/// `gd_delay_padding_samples(&target.per_channel_delay_ms, sample_rate)`.
/// Consumers must include that padding in their absolute latency report.
pub fn generate_fir_correction_with_gd_target_prepared(
    measurement: &Curve,
    settings: &FirDesignSettings<'_>,
    target_curve: &Curve,
    sample_rate: f64,
    gd_target: Option<&crate::gd_opt::GdAlignmentTarget>,
    channel_index: usize,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let mut coeffs =
        generate_fir_correction_prepared(measurement, settings, target_curve, sample_rate)?;
    if let Some(target) = gd_target {
        let delay_ms = target
            .per_channel_delay_ms
            .get(channel_index)
            .copied()
            .ok_or("missing channel in FIR group-delay target")?;
        let padding = gd_delay_padding_samples(&target.per_channel_delay_ms, sample_rate);
        coeffs = realize_gd_fir_delay(&coeffs, delay_ms, sample_rate, padding)?.coefficients;
    }
    if gd_target
        .and_then(|target| target.per_channel_polarity_inverted.get(channel_index))
        .copied()
        .unwrap_or(false)
    {
        for coefficient in &mut coeffs {
            *coefficient = -*coefficient;
        }
    }
    Ok(coeffs)
}
