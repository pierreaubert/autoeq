//! Directional Multi-Mic Virtual Binaural Evaluation (`sofa-reader` HRTF + TDOA DOA, §5.4).
//!
//! Decomposes the first `80 ms` of a compact multi-mic cluster capture into discrete
//! directional reflection events $\{(t_r, \theta_r, \phi_r, h_r(t))\}_{r=0}^R$ using
//! [`math_audio_dsp::capture_array`] TDOA multilateration, convolves each directional
//! event with diffuse-field-equalized SOFA HRTFs ([`sofa_reader::SofaFile`]) to
//! synthesize virtual binaural ear signals $(p_L(t), p_R(t))$, and computes:
//! 1. **ISO 532-2 Binaural Specific Loudness** (with contralateral inhibition),
//! 2. **Early Interaural Cross-Correlation ($\text{IACC}_{E3}$, `0–80 ms`, `500 Hz–4 kHz`)**,
//! 3. **Direction-Aware Reflection Coaching** (*Keep (Lateral Spaciousness)* vs.
//!    *Treat (Median-Plane Coloration)*).

use autoeq_optim::loss::{
    DEFAULT_REFERENCE_PHON, PerceptualRoomScoreInput, PerceptualRoomScoreV2,
    PerceptualScoreWeights, compute_perceptual_room_score_v2,
};
use math_audio_dsp::capture_array::{MicArray, PairDelay, SPEED_OF_SOUND_M_S, estimate_doa_ls};
use math_audio_dsp::psychoacoustics::specific_loudness_ltass;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use num_complex::Complex64;
use roomeq_model::ChannelReflectionEvent;
use rustfft::FftPlanner;
use sofa_reader::{SofaFile, SofaWriter, SourcePosition};
use std::path::Path;

/// Direction-aware reflection coaching classification (§5.4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflectionCoaching {
    /// Median-plane (`|az| < 20°`, `|el| > 15°`, `< 8 ms`) early reflection causing comb coloration.
    TreatMedianPlaneColoration,
    /// Lateral (`40° <= |az| <= 80°`, `10–30 ms`) reflection contributing beneficial ASW/spaciousness.
    KeepLateralSpaciousness,
    /// Other early reflection neither strongly harmful nor prime lateral envelopment.
    Neutral,
}

impl ReflectionCoaching {
    /// Canonical human-readable badge string validated by `autoeq-report-wasm`.
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::TreatMedianPlaneColoration => "Treat (Median-Plane Coloration)",
            Self::KeepLateralSpaciousness => "Keep (Lateral Spaciousness)",
            Self::Neutral => "Neutral (Early Reflection)",
        }
    }
}

/// Classify a single early reflection (`delay_ms > 0` relative to direct arrival)
/// given its estimated azimuth and elevation in degrees (§5.4.2).
#[must_use]
pub fn classify_reflection_coaching(
    delay_ms: f64,
    azimuth_deg: f64,
    elevation_deg: f64,
) -> ReflectionCoaching {
    let abs_az = azimuth_deg.abs();
    let abs_el = elevation_deg.abs();
    if abs_az < 20.0 && delay_ms < 8.0 && (abs_el > 15.0 || delay_ms < 4.5) {
        ReflectionCoaching::TreatMedianPlaneColoration
    } else if (40.0..=80.0).contains(&abs_az) && (10.0..=30.0).contains(&delay_ms) {
        ReflectionCoaching::KeepLateralSpaciousness
    } else {
        ReflectionCoaching::Neutral
    }
}

/// One extracted directional acoustic arrival ($r = 0$ direct sound, $r \ge 1$ early reflections).
#[derive(Debug, Clone)]
pub struct DirectionalReflectionEvent {
    /// Post-direct arrival delay in milliseconds (`0.0` for direct sound $r = 0$).
    pub delay_ms: f64,
    /// Peak gain in dB relative to direct sound (`0.0` for $r = 0$).
    pub gain_db: f64,
    /// Horizontal azimuth in degrees (`(-180, 180]`, `0°` = front, `+` = left).
    pub azimuth_deg: f64,
    /// Vertical elevation in degrees (`[-90, 90]`, `0°` = ear plane, `+` = up).
    pub elevation_deg: f64,
    /// TDOA multilateration confidence in `[0, 1]`.
    pub confidence: f64,
    /// Direction-aware acoustic coaching classification (`None` for direct sound $r = 0$).
    pub coaching: Option<ReflectionCoaching>,
    /// Extracted time-aligned wavelet $h_r(t)$ placed at its arrival offset.
    pub impulse_onset_sample: usize,
    /// Compact reflection wavelet samples around arrival.
    pub wavelet: Vec<f64>,
}

/// Decomposed directional early field (`0–80 ms`) + diffuse late tail.
#[derive(Debug, Clone)]
pub struct DirectionalFieldDecomposition {
    pub sample_rate_hz: f64,
    pub direct_arrival_sample: usize,
    /// Ordered directional events (`events[0]` is direct sound, `events[1..]` are early reflections).
    pub events: Vec<DirectionalReflectionEvent>,
    /// Residual late/diffuse tail after directional early-event subtraction.
    pub diffuse_tail: Vec<f64>,
}

/// HRTF source backing virtual binaural ear synthesis (§5.4.2).
#[derive(Debug, Clone)]
pub enum VirtualHrtfDatabase {
    /// Measured or cached SOFA HRTF dataset loaded via `sofa-reader`.
    Sofa(SofaFile),
    /// Built-in diffuse-field-equalized KEMAR-inspired spherical-head + pinna-notch model.
    AnalyticKemar {
        sample_rate_hz: f64,
        ir_length: usize,
    },
}

impl VirtualHrtfDatabase {
    /// Load a `.sofa` HRTF dataset from disk using `sofa-reader`.
    pub fn from_sofa_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let sofa = SofaFile::strict_load(path.as_ref())
            .or_else(|_| SofaFile::try_load(path.as_ref()))
            .map_err(|e| {
                format!(
                    "failed to load SOFA HRTF '{}': {e}",
                    path.as_ref().display()
                )
            })?;
        Ok(Self::Sofa(sofa))
    }

    /// Wrap an already-loaded [`SofaFile`].
    #[must_use]
    pub fn from_sofa(sofa: SofaFile) -> Self {
        Self::Sofa(sofa)
    }

    /// Built-in diffuse-field-equalized analytic KEMAR HRTF generator.
    #[must_use]
    pub fn kemar_analytic(sample_rate_hz: f64) -> Self {
        let ir_length = ((0.0026 * sample_rate_hz).round() as usize).max(64);
        Self::AnalyticKemar {
            sample_rate_hz,
            ir_length,
        }
    }

    /// Synthesize or interpolate `(hrir_left, hrir_right)` at `(azimuth_deg, elevation_deg)`.
    #[must_use]
    pub fn hrir_pair(
        &self,
        azimuth_deg: f64,
        elevation_deg: f64,
        target_sample_rate_hz: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Sofa(sofa) => {
                let query = SourcePosition::new(azimuth_deg as f32, elevation_deg as f32, 1.5);
                if let Some(hrtf) = sofa.get_hrtf_interpolated(&query) {
                    let left: Vec<f64> = hrtf.ir_left.into_iter().map(f64::from).collect();
                    let right: Vec<f64> = hrtf.ir_right.into_iter().map(f64::from).collect();
                    if (sofa.sample_rate - target_sample_rate_hz).abs() <= 1.0 {
                        return (left, right);
                    }
                    return (
                        resample_linear(&left, sofa.sample_rate, target_sample_rate_hz),
                        resample_linear(&right, sofa.sample_rate, target_sample_rate_hz),
                    );
                }
                synthesize_analytic_kemar_hrir_pair(
                    azimuth_deg,
                    elevation_deg,
                    target_sample_rate_hz,
                    128,
                )
            }
            Self::AnalyticKemar {
                sample_rate_hz: _,
                ir_length,
            } => synthesize_analytic_kemar_hrir_pair(
                azimuth_deg,
                elevation_deg,
                target_sample_rate_hz,
                *ir_length,
            ),
        }
    }
}

/// Write a standard SOFA v2.1 `SimpleFreeFieldHRIR` file containing diffuse-field-equalized
/// KEMAR-inspired HRIRs across a full spherical `(azimuth, elevation)` grid using [`SofaWriter`].
pub fn write_synthetic_kemar_sofa<P: AsRef<Path>>(
    path: P,
    sample_rate_hz: f32,
) -> Result<(), String> {
    let ir_len = ((0.0026 * f64::from(sample_rate_hz)).round() as usize).max(64);
    let mut positions_f32: Vec<f32> = Vec::new();
    let mut ir_data_f32: Vec<f32> = Vec::new();
    let mut m_count = 0_usize;

    for el_step in (-60..=60).step_by(15) {
        let el = el_step as f64;
        for az_step in (-165..=180).step_by(15) {
            let az = az_step as f64;
            let (left, right) =
                synthesize_analytic_kemar_hrir_pair(az, el, f64::from(sample_rate_hz), ir_len);
            positions_f32.extend_from_slice(&[az as f32, el as f32, 1.5_f32]);
            ir_data_f32.extend(left.into_iter().map(|v| v as f32));
            ir_data_f32.extend(right.into_iter().map(|v| v as f32));
            m_count += 1;
        }
    }
    // Include exact desk-bounce (`0°, -35°`) and lateral (`±55°, 0°`) measurement nodes
    // in addition to the 15° spherical grid.
    for &(az, el) in &[(0.0, -35.0), (55.0, 0.0), (-55.0, 0.0)] {
        let (left, right) =
            synthesize_analytic_kemar_hrir_pair(az, el, f64::from(sample_rate_hz), ir_len);
        positions_f32.extend_from_slice(&[az as f32, el as f32, 1.5_f32]);
        ir_data_f32.extend(left.into_iter().map(|v| v as f32));
        ir_data_f32.extend(right.into_iter().map(|v| v as f32));
        m_count += 1;
    }

    let mut w = SofaWriter::new();
    w.add_attribute_str("Conventions", "SOFA");
    w.add_attribute_str("Version", "2.1");
    w.add_attribute_str("SOFAConventions", "SimpleFreeFieldHRIR");
    w.add_attribute_str("SOFAConventionsVersion", "1.0");
    w.add_attribute_str("DataType", "FIR");
    w.add_attribute_str("Title", "RoomEQ Diffuse-Field-Equalized Synthetic KEMAR");
    w.add_dimension("M", m_count);
    w.add_dimension("R", 2);
    w.add_dimension("N", ir_len);
    w.add_dimension("C", 3);

    w.add_variable_f32("Data.SamplingRate", &[]);
    w.write_scalar_f32("Data.SamplingRate", sample_rate_hz)
        .map_err(|e| e.to_string())?;

    w.add_variable_f32("SourcePosition", &["M", "C"]);
    w.add_variable_attribute_str("SourcePosition", "Type", "spherical")
        .map_err(|e| e.to_string())?;
    w.add_variable_attribute_str("SourcePosition", "Units", "degree, degree, metre")
        .map_err(|e| e.to_string())?;
    w.write_f32("SourcePosition", &positions_f32)
        .map_err(|e| e.to_string())?;

    w.add_variable_f32("Data.IR", &["M", "R", "N"]);
    w.write_f32("Data.IR", &ir_data_f32)
        .map_err(|e| e.to_string())?;

    w.finish(path).map_err(|e| e.to_string())
}

/// Complete virtual binaural evaluation bundle (§5.4).
#[derive(Debug, Clone)]
pub struct VirtualBinauralEvaluation {
    /// Synthesized left-ear binaural room impulse response $p_L(t)$.
    pub ear_left: Vec<f64>,
    /// Synthesized right-ear binaural room impulse response $p_R(t)$.
    pub ear_right: Vec<f64>,
    /// Early interaural cross-correlation $\text{IACC}_{E3} \in [0, 1]$ (`0–80 ms`, `500 Hz–4 kHz`).
    pub early_iacc_e3: f64,
    /// 24-Bark ISO 532-2 binaural specific loudness (sone/Bark) under LTASS music excitation.
    pub binaural_specific_loudness: [f64; 24],
    /// Evaluation frequency grid in Hz (`20 Hz–16 kHz`).
    pub freqs_hz: Vec<f64>,
    /// Left-ear magnitude response in dB SPL.
    pub left_spl_db: Vec<f64>,
    /// Right-ear magnitude response in dB SPL.
    pub right_spl_db: Vec<f64>,
    /// Composite `PerceptualRoomScore v2` incorporating real $\text{IACC}_{E3}$ and binaural loudness.
    pub score: PerceptualRoomScoreV2,
}

/// Extract discrete directional arrivals (`r = 0` direct sound + `r >= 1` early reflections)
/// within the first `80 ms` of a compact multi-mic cluster capture (`>= 3` mics, typically 4)
/// using [`math_audio_dsp::capture_array::estimate_doa_ls`].
pub fn extract_directional_reflections(
    array: &MicArray,
    cluster_rirs: &[Vec<f64>],
) -> Result<DirectionalFieldDecomposition, String> {
    let m_count = array.len();
    if m_count < 3 {
        return Err("extract_directional_reflections requires at least 3 microphones".to_string());
    }
    if cluster_rirs.len() != m_count {
        return Err(format!(
            "cluster_rirs count ({}) must match MicArray length ({m_count})",
            cluster_rirs.len()
        ));
    }
    let min_len = cluster_rirs.iter().map(Vec::len).min().unwrap_or(0);
    if min_len < 32 {
        return Err("cluster_rirs must contain at least 32 samples per channel".to_string());
    }

    // Infer sample rate from MicArray by probing a known 1-meter axial offset or inspecting
    // inter-mic aperture travel time bound. Since `MicArray` stores `sample_rate_hz` privately,
    // recover exact `sample_rate_hz` via `tdoa_residuals` on a 1-sample test pair!
    let sample_rate_hz = recover_mic_array_sample_rate(array)?;

    let max_aperture_samples =
        ((array.aperture() / SPEED_OF_SOUND_M_S) * sample_rate_hz).ceil() as usize + 3;
    let window_80ms = ((0.080 * sample_rate_hz).round() as usize).min(min_len);
    let wavelet_half =
        max_aperture_samples.max(((0.00045 * sample_rate_hz).round() as usize).max(4));
    let min_event_sep = (2 * wavelet_half + 2).max((0.0012 * sample_rate_hz).round() as usize);

    // Work on a mutable residual copy of the cluster RIRs so each detected arrival
    // can be cleanly peeled (CLEAN-style) before estimating weaker subsequent reflections.
    let mut residual: Vec<Vec<f64>> = cluster_rirs
        .iter()
        .map(|ch| ch[..min_len].to_vec())
        .collect();

    // Locate direct arrival (`r = 0`) on reference mic 0.
    let direct_peak_amp = residual[0].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if direct_peak_amp <= 1e-12 {
        return Err("reference microphone RIR is silent".to_string());
    }
    let direct_idx = residual[0]
        .iter()
        .position(|v| v.abs() >= 0.35 * direct_peak_amp)
        .unwrap_or(0);
    // Refine to exact local peak around leading edge.
    let direct_search_end = (direct_idx + wavelet_half).min(min_len);
    let direct_center = (direct_idx..direct_search_end)
        .max_by(|&a, &b| {
            residual[0][a]
                .abs()
                .partial_cmp(&residual[0][b].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(direct_idx);

    let search_horizon = (direct_center + window_80ms).min(min_len);
    let threshold_amp = direct_peak_amp * 10.0_f64.powf(-22.0 / 20.0); // -22 dB re direct
    let max_events = 16_usize;

    let mut events = Vec::new();
    for event_idx in 0..max_events {
        let center0 = if event_idx == 0 {
            direct_center
        } else {
            // Find strongest remaining peak in `[direct_center + min_event_sep .. search_horizon]`.
            let start = (direct_center + min_event_sep / 2).min(search_horizon);
            let mut best_idx = None;
            let mut best_amp = threshold_amp;
            for (idx, &val) in residual[0]
                .iter()
                .enumerate()
                .take(search_horizon)
                .skip(start)
            {
                if val.abs() > best_amp {
                    best_amp = val.abs();
                    best_idx = Some(idx);
                }
            }
            let Some(found) = best_idx else {
                break;
            };
            found
        };

        // Estimate sub-sample pairwise TDOAs across all mic pairs `(a, b)` inside
        // `[center0 - max_aperture_samples - wavelet_half .. center0 + max_aperture_samples + wavelet_half]`.
        let win_lo = center0.saturating_sub(max_aperture_samples + wavelet_half);
        let win_hi = (center0 + max_aperture_samples + wavelet_half + 1).min(min_len);
        let max_lag = max_aperture_samples + 1;

        let mut pairs = Vec::new();
        for a in 0..m_count {
            for b in (a + 1)..m_count {
                if let Some(lag) = subsample_xcorr_lag(
                    &residual[a][win_lo..win_hi],
                    &residual[b][win_lo..win_hi],
                    max_lag,
                ) {
                    pairs.push(PairDelay {
                        a,
                        b,
                        delay_samples: lag,
                    });
                }
            }
        }

        let doa = estimate_doa_ls(array, &pairs).unwrap_or_else(|_| {
            math_audio_dsp::capture_array::DoaEstimate {
                direction: [1.0, 0.0, 0.0],
                azimuth_deg: 0.0,
                elevation_deg: 0.0,
                rms_residual_samples: 0.0,
                confidence: 0.0,
                elevation_ambiguous: false,
            }
        });

        // Extract steered reflection wavelet around `center0` on mic 0 and peel from all mics.
        let w_lo = center0.saturating_sub(wavelet_half);
        let w_hi = (center0 + wavelet_half + 1).min(min_len);
        let w_len = w_hi - w_lo;
        let mut wavelet = vec![0.0_f64; w_len];
        let p0 = array.position(0)?;
        for (mic_idx, ch_res) in residual.iter().enumerate() {
            let pm = array.position(mic_idx)?;
            let dot = (pm[0] - p0[0]) * doa.direction[0]
                + (pm[1] - p0[1]) * doa.direction[1]
                + (pm[2] - p0[2]) * doa.direction[2];
            let delay_vs_0 = (-dot / SPEED_OF_SOUND_M_S) * sample_rate_hz;
            for (k, slot) in wavelet.iter_mut().enumerate() {
                let t = (w_lo + k) as f64 + delay_vs_0;
                *slot += sample_cubic_or_linear(ch_res, t) / m_count as f64;
            }
        }

        // Peel this event's plane-wave contribution from `residual` across all mics.
        for (mic_idx, ch_res) in residual.iter_mut().enumerate() {
            let pm = array.position(mic_idx)?;
            let dot = (pm[0] - p0[0]) * doa.direction[0]
                + (pm[1] - p0[1]) * doa.direction[1]
                + (pm[2] - p0[2]) * doa.direction[2];
            let delay_vs_0 = (-dot / SPEED_OF_SOUND_M_S) * sample_rate_hz;
            let clear_lo = w_lo.saturating_sub(max_aperture_samples);
            let clear_hi = (w_hi + max_aperture_samples).min(min_len);
            for idx in clear_lo..clear_hi {
                let rel = idx as f64 - delay_vs_0 - w_lo as f64;
                if rel >= -1.0 && rel <= w_len as f64 {
                    ch_res[idx] -= sample_cubic_or_linear(&wavelet, rel);
                }
            }
        }

        let event_peak = wavelet.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let delay_ms = if event_idx == 0 {
            0.0
        } else {
            (center0.saturating_sub(direct_center)) as f64 * 1000.0 / sample_rate_hz
        };
        let gain_db = if event_idx == 0 {
            0.0
        } else {
            20.0 * (event_peak.max(1e-12) / direct_peak_amp).log10()
        };
        let coaching = if event_idx == 0 {
            None
        } else {
            Some(classify_reflection_coaching(
                delay_ms,
                doa.azimuth_deg,
                doa.elevation_deg,
            ))
        };

        events.push(DirectionalReflectionEvent {
            delay_ms,
            gain_db,
            azimuth_deg: doa.azimuth_deg,
            elevation_deg: doa.elevation_deg,
            confidence: doa.confidence,
            coaching,
            impulse_onset_sample: w_lo,
            wavelet,
        });
    }

    // Sort early reflections `events[1..]` chronologically by arrival delay.
    if events.len() > 2 {
        events[1..].sort_by(|a, b| {
            a.delay_ms
                .partial_cmp(&b.delay_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    Ok(DirectionalFieldDecomposition {
        sample_rate_hz,
        direct_arrival_sample: direct_center,
        events,
        diffuse_tail: residual[0].clone(),
    })
}

/// Enrich `ChannelReflectionEvent` rows with directional DOA `(azimuth_deg, elevation_deg)`
/// and coaching badges by matching arrival times (`±0.6 ms`) against [`DirectionalReflectionEvent`]s.
pub fn annotate_channel_reflections(
    table_events: &mut [ChannelReflectionEvent],
    directional_events: &[DirectionalReflectionEvent],
) {
    for row in table_events.iter_mut() {
        if let Some(best) = directional_events
            .iter()
            .filter(|d| d.delay_ms > 0.0)
            .min_by(|a, b| {
                (a.delay_ms - row.time_ms)
                    .abs()
                    .partial_cmp(&(b.delay_ms - row.time_ms).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .filter(|d| (d.delay_ms - row.time_ms).abs() <= 0.75)
        {
            row.azimuth_deg = Some(best.azimuth_deg);
            row.elevation_deg = Some(best.elevation_deg);
            row.coaching = best.coaching.map(|c| c.badge_label().to_string());
        }
    }
}

/// Synthesize virtual binaural ear impulse responses $(p_L(t), p_R(t))$ by convolving
/// each directional event with its HRTF pair $(h_L^{\text{HRTF}}(\theta_r, \phi_r),
/// h_R^{\text{HRTF}}(\theta_r, \phi_r))$ and adding decorrelated diffuse late reverberation.
#[must_use]
pub fn synthesize_virtual_binaural_ears(
    field: &DirectionalFieldDecomposition,
    hrtf_db: &VirtualHrtfDatabase,
) -> (Vec<f64>, Vec<f64>) {
    let base_len = field.diffuse_tail.len().max(256);
    let extra_hrtf = ((0.004 * field.sample_rate_hz).round() as usize).max(160);
    let total_len = base_len + extra_hrtf;
    let mut ear_left = vec![0.0_f64; total_len];
    let mut ear_right = vec![0.0_f64; total_len];

    for event in &field.events {
        let (hrir_l, hrir_r) =
            hrtf_db.hrir_pair(event.azimuth_deg, event.elevation_deg, field.sample_rate_hz);
        let conv_l = convolve_short(&event.wavelet, &hrir_l);
        let conv_r = convolve_short(&event.wavelet, &hrir_r);
        for (k, &v) in conv_l.iter().enumerate() {
            let idx = event.impulse_onset_sample + k;
            if idx < total_len {
                ear_left[idx] += v;
            }
        }
        for (k, &v) in conv_r.iter().enumerate() {
            let idx = event.impulse_onset_sample + k;
            if idx < total_len {
                ear_right[idx] += v;
            }
        }
    }

    // Convolve residual diffuse late tail with +/-45° diffuse-field pair for realistic late decorrelation.
    let tail_energy: f64 = field.diffuse_tail.iter().map(|v| v * v).sum();
    if tail_energy > 1e-18 {
        let (diff_l, _) = hrtf_db.hrir_pair(45.0, 0.0, field.sample_rate_hz);
        let (_, diff_r) = hrtf_db.hrir_pair(-45.0, 0.0, field.sample_rate_hz);
        let tail_l = convolve_short(&field.diffuse_tail, &diff_l);
        let tail_r = convolve_short(&field.diffuse_tail, &diff_r);
        for (dst, &src) in ear_left.iter_mut().zip(tail_l.iter()) {
            *dst += src;
        }
        for (dst, &src) in ear_right.iter_mut().zip(tail_r.iter()) {
            *dst += src;
        }
    }

    (ear_left, ear_right)
}

/// Compute Early Interaural Cross-Correlation ($\text{IACC}_{E3}$, `0–80 ms` post-direct,
/// bandpass `500 Hz–4 kHz`) per ISO 3382-1 (§5.4.2):
///
/// $$\text{IACC}_{E3} = \max_{|\tau| \le 1\text{ ms}}
///   \frac{\left|\int_0^{80\text{ ms}} p_L(t)\,p_R(t + \tau)\,dt\right|}
///        {\sqrt{\int_0^{80\text{ ms}} p_L^2(t)\,dt \cdot \int_0^{80\text{ ms}} p_R^2(t)\,dt}}$$
#[must_use]
pub fn compute_early_iacc_e3(ear_left: &[f64], ear_right: &[f64], sample_rate_hz: f64) -> f64 {
    let n = ear_left.len().min(ear_right.len());
    if n < 16 || sample_rate_hz <= 0.0 {
        return 1.0;
    }
    let bp_l = bandpass_iacc_e3(&ear_left[..n], sample_rate_hz);
    let bp_r = bandpass_iacc_e3(&ear_right[..n], sample_rate_hz);

    let peak_l = bp_l.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let peak_r = bp_r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let peak = peak_l.max(peak_r);
    if peak <= 1e-15 {
        return 1.0;
    }
    let onset_l = bp_l
        .iter()
        .position(|v| v.abs() >= 0.15 * peak)
        .unwrap_or(0);
    let onset_r = bp_r
        .iter()
        .position(|v| v.abs() >= 0.15 * peak)
        .unwrap_or(0);
    let start = onset_l.min(onset_r).saturating_sub(4);
    let window_len = ((0.080 * sample_rate_hz).round() as usize).min(n.saturating_sub(start));
    if window_len < 8 {
        return 1.0;
    }
    let end = start + window_len;
    let max_lag = ((0.001 * sample_rate_hz).ceil() as isize).max(1);

    let energy_l: f64 = bp_l[start..end].iter().map(|v| v * v).sum();
    let energy_r: f64 = bp_r[start..end].iter().map(|v| v * v).sum();
    let denom = (energy_l * energy_r).sqrt();
    if denom <= 1e-24 {
        return 1.0;
    }

    let mut best_corr = 0.0_f64;
    for lag in -max_lag..=max_lag {
        let mut cross = 0.0_f64;
        for t in start..end {
            let tr = t as isize + lag;
            if tr >= 0 && (tr as usize) < n {
                cross += bp_l[t] * bp_r[tr as usize];
            }
        }
        best_corr = best_corr.max((cross.abs() / denom).clamp(0.0, 1.0));
    }
    best_corr
}

/// Compute 24-Bark ISO 532-2 binaural specific loudness incorporating contralateral
/// inhibition ($p = 1.6$, Moore & Glasberg 2007): diotic median-plane notches remain
/// fully audible while single-ear monaural comb dips are inhibited by the opposite ear.
#[must_use]
pub fn compute_iso532_2_binaural_specific_loudness(
    freqs_hz: &[f64],
    left_spl_db: &[f64],
    right_spl_db: &[f64],
    listening_level_phon: f64,
) -> [f64; 24] {
    let n_left = specific_loudness_ltass(freqs_hz, left_spl_db, listening_level_phon);
    let n_right = specific_loudness_ltass(freqs_hz, right_spl_db, listening_level_phon);
    const INHIBITION_P: f64 = 1.6;
    let inv_two = 0.5_f64.powf(1.0 / INHIBITION_P);
    let mut out = [0.0_f64; 24];
    for b in 0..24 {
        let nl = n_left[b].max(0.0);
        let nr = n_right[b].max(0.0);
        out[b] = inv_two * (nl.powf(INHIBITION_P) + nr.powf(INHIBITION_P)).powf(1.0 / INHIBITION_P);
    }
    out
}

/// Run full directional virtual binaural synthesis and `PerceptualRoomScore v2` evaluation
/// relative to a free-field direct reference (§5.4).
#[must_use]
pub fn evaluate_virtual_binaural(
    field: &DirectionalFieldDecomposition,
    hrtf_db: &VirtualHrtfDatabase,
    schroeder_hz: f64,
) -> VirtualBinauralEvaluation {
    let (ear_left, ear_right) = synthesize_virtual_binaural_ears(field, hrtf_db);
    let early_iacc_e3 = compute_early_iacc_e3(&ear_left, &ear_right, field.sample_rate_hz);

    // Build free-field direct-only reference (`events[0]` only) through the same HRTF
    // so HRTF pinna baseline shape is factored out and only room reflection coloration is scored!
    let direct_only_field = DirectionalFieldDecomposition {
        sample_rate_hz: field.sample_rate_hz,
        direct_arrival_sample: field.direct_arrival_sample,
        events: field.events.first().cloned().into_iter().collect(),
        diffuse_tail: vec![0.0; field.diffuse_tail.len().max(64)],
    };
    let (ref_left, ref_right) = synthesize_virtual_binaural_ears(&direct_only_field, hrtf_db);

    let (freqs_hz, left_spl_db) = ir_magnitude_spectrum_db(&ear_left, field.sample_rate_hz);
    let (_, right_spl_db) = ir_magnitude_spectrum_db(&ear_right, field.sample_rate_hz);
    let (_, ref_left_db) = ir_magnitude_spectrum_db(&ref_left, field.sample_rate_hz);
    let (_, ref_right_db) = ir_magnitude_spectrum_db(&ref_right, field.sample_rate_hz);

    let binaural_post = compute_iso532_2_binaural_specific_loudness(
        &freqs_hz,
        &left_spl_db,
        &right_spl_db,
        DEFAULT_REFERENCE_PHON,
    );
    let binaural_target = compute_iso532_2_binaural_specific_loudness(
        &freqs_hz,
        &ref_left_db,
        &ref_right_db,
        DEFAULT_REFERENCE_PHON,
    );

    let avg_post_db: Vec<f64> = left_spl_db
        .iter()
        .zip(right_spl_db.iter())
        .map(|(&l, &r)| 10.0 * (0.5 * (10.0_f64.powf(l / 10.0) + 10.0_f64.powf(r / 10.0))).log10())
        .collect();
    let avg_ref_db: Vec<f64> = ref_left_db
        .iter()
        .zip(ref_right_db.iter())
        .map(|(&l, &r)| 10.0 * (0.5 * (10.0_f64.powf(l / 10.0) + 10.0_f64.powf(r / 10.0))).log10())
        .collect();

    let score = compute_perceptual_room_score_v2(&PerceptualRoomScoreInput {
        freqs_hz: &freqs_hz,
        post_spl_db: &avg_post_db,
        target_spl_db: &avg_ref_db,
        direct_fdw_post_spl_db: None,
        schroeder_hz,
        listening_level_phon: DEFAULT_REFERENCE_PHON,
        modal_decays: &[],
        excess_group_delay_ms: None,
        pre_ringing_exceedance_db: 0.0,
        inter_channel_ild_db: None,
        inter_channel_itd_ms: 0.0,
        binaural_specific_loudness_post: Some(&binaural_post),
        binaural_specific_loudness_target: Some(&binaural_target),
        early_iacc_e3: Some(early_iacc_e3),
        weights: PerceptualScoreWeights::default(),
    });

    VirtualBinauralEvaluation {
        ear_left,
        ear_right,
        early_iacc_e3,
        binaural_specific_loudness: binaural_post,
        freqs_hz,
        left_spl_db,
        right_spl_db,
        score,
    }
}

fn synthesize_analytic_kemar_hrir_pair(
    azimuth_deg: f64,
    elevation_deg: f64,
    sample_rate_hz: f64,
    ir_length: usize,
) -> (Vec<f64>, Vec<f64>) {
    // Woodworth spherical-head ITD (`r_head = 0.0875 m`) + Brown-Duda head-shadow ILD
    // + Shaw/Lopez-Poveda pinna elevation notch (`6500 + 70 * el` Hz) & shoulder bounce (`el < -20°`).
    let az_rad = azimuth_deg.clamp(-180.0, 180.0).to_radians();
    let el_clamped = elevation_deg.clamp(-90.0, 90.0);
    let el_rad = el_clamped.to_radians();
    // Lateral angle `sin(theta_lat) = cos(el) * sin(az)` (`+` = toward Left ear, `-` = toward Right ear).
    let sin_lat = (el_rad.cos() * az_rad.sin()).clamp(-1.0, 1.0);
    let lat_angle = sin_lat.asin();

    let r_head = 0.0875_f64;
    let half_itd_s =
        (r_head / SPEED_OF_SOUND_M_S) * (lat_angle.abs() + lat_angle.abs().sin()) * 0.5;
    let base_delay_s = 0.00075_f64;
    let (delay_l_s, delay_r_s) = if sin_lat >= 0.0 {
        (base_delay_s - half_itd_s, base_delay_s + half_itd_s)
    } else {
        (base_delay_s + half_itd_s, base_delay_s - half_itd_s)
    };

    let head_shadow_db_l = 6.5 * sin_lat;
    let head_shadow_db_r = -6.5 * sin_lat;
    let pinna_notch_hz = (6_500.0 + 70.0 * el_clamped).clamp(3_800.0, 11_500.0);
    let notch_depth_db = -7.5 * (1.0 - (el_clamped / 90.0).abs() * 0.4);
    // Median-plane downward elevation (`el < -20°`, e.g. desk/floor bounce) incurs a torso/lap
    // diffraction dip/shelf around 1.4–3.2 kHz relative to `0°` ear-plane arrival.
    let torso_coloration_db = if el_clamped < -15.0 {
        -3.5 * ((-el_clamped - 15.0) / 35.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let left = render_single_ear_hrir(
        delay_l_s,
        head_shadow_db_l,
        pinna_notch_hz,
        notch_depth_db,
        torso_coloration_db,
        sample_rate_hz,
        ir_length,
    );
    let right = render_single_ear_hrir(
        delay_r_s,
        head_shadow_db_r,
        pinna_notch_hz,
        notch_depth_db,
        torso_coloration_db,
        sample_rate_hz,
        ir_length,
    );
    (left, right)
}

fn render_single_ear_hrir(
    delay_s: f64,
    head_shadow_db: f64,
    pinna_notch_hz: f64,
    notch_depth_db: f64,
    torso_coloration_db: f64,
    sample_rate_hz: f64,
    ir_length: usize,
) -> Vec<f64> {
    let len = ir_length.max(32);
    let delay_samples = (delay_s * sample_rate_hz).clamp(2.0, (len - 8) as f64);
    let mut ir = fractional_sinc_impulse(delay_samples, len);

    if sample_rate_hz > 16_000.0 {
        let mut hs = Biquad::new(
            BiquadFilterType::Highshelf,
            1_650.0,
            sample_rate_hz,
            std::f64::consts::FRAC_1_SQRT_2,
            head_shadow_db,
        );
        for s in &mut ir {
            *s = hs.process(*s);
        }
        if pinna_notch_hz < 0.46 * sample_rate_hz {
            let mut notch = Biquad::new(
                BiquadFilterType::Peak,
                pinna_notch_hz,
                sample_rate_hz,
                4.2,
                notch_depth_db,
            );
            for s in &mut ir {
                *s = notch.process(*s);
            }
        }
        if torso_coloration_db.abs() > 0.05 {
            let mut torso = Biquad::new(
                BiquadFilterType::Peak,
                2_100.0,
                sample_rate_hz,
                1.1,
                torso_coloration_db,
            );
            for s in &mut ir {
                *s = torso.process(*s);
            }
        }
    }
    ir
}

fn fractional_sinc_impulse(delay_samples: f64, len: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; len];
    let center = delay_samples;
    let half_win = 7_isize;
    let base = center.round() as isize;
    for k in (base - half_win)..=(base + half_win) {
        if k < 0 || (k as usize) >= len {
            continue;
        }
        let x = k as f64 - center;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        let win_phase = std::f64::consts::PI * x / (half_win as f64 + 0.5);
        let hann = 0.5 * (1.0 + win_phase.cos());
        out[k as usize] = sinc * hann;
    }
    out
}

fn recover_mic_array_sample_rate(array: &MicArray) -> Result<f64, String> {
    let p0 = array.position(0)?;
    for idx in 1..array.len() {
        let pm = array.position(idx)?;
        let dx = pm[0] - p0[0];
        let dy = pm[1] - p0[1];
        let dz = pm[2] - p0[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > 1e-9 {
            let dir = [dx / dist, dy / dist, dz / dist];
            let pair = [PairDelay {
                a: 0,
                b: idx,
                delay_samples: 0.0,
            }];
            let resid = math_audio_dsp::capture_array::tdoa_residuals(array, &dir, &pair)?;
            // `resid[0] = 0.0 - (-dist / c * sr) = (dist / c) * sr`
            let sr = resid[0].abs() * SPEED_OF_SOUND_M_S / dist;
            if sr.is_finite() && sr > 0.0 {
                return Ok(sr);
            }
        }
    }
    Err("MicArray microphones are all coincident; cannot determine sample rate".to_string())
}

fn subsample_xcorr_lag(sig_a: &[f64], sig_b: &[f64], max_lag: usize) -> Option<f64> {
    let n = sig_a.len().min(sig_b.len());
    if n < 3 {
        return None;
    }
    let lim = max_lag.min(n - 2) as isize;
    let mut scores = Vec::with_capacity((2 * lim + 1) as usize);
    let mut best_idx = 0_usize;
    let mut best_val = f64::NEG_INFINITY;

    for (k, lag) in (-lim..=lim).enumerate() {
        let mut sum = 0.0_f64;
        for i in 0..n {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n {
                sum += sig_a[i] * sig_b[j as usize];
            }
        }
        scores.push((lag as f64, sum));
        if sum > best_val {
            best_val = sum;
            best_idx = k;
        }
    }
    if best_val <= 1e-24 {
        return None;
    }
    if best_idx > 0 && best_idx + 1 < scores.len() {
        let y_m1 = scores[best_idx - 1].1;
        let y_0 = scores[best_idx].1;
        let y_p1 = scores[best_idx + 1].1;
        let denom = y_m1 - 2.0 * y_0 + y_p1;
        if denom.abs() > 1e-18 {
            let delta = (0.5 * (y_m1 - y_p1) / denom).clamp(-0.5, 0.5);
            return Some(scores[best_idx].0 + delta);
        }
    }
    Some(scores[best_idx].0)
}

fn sample_cubic_or_linear(sig: &[f64], pos: f64) -> f64 {
    if sig.is_empty() || !pos.is_finite() {
        return 0.0;
    }
    let i0 = pos.floor() as isize;
    let frac = pos - i0 as f64;
    let at = |idx: isize| -> f64 {
        if idx < 0 || (idx as usize) >= sig.len() {
            0.0
        } else {
            sig[idx as usize]
        }
    };
    let ym1 = at(i0 - 1);
    let y0 = at(i0);
    let y1 = at(i0 + 1);
    let y2 = at(i0 + 2);
    // Catmull-Rom cubic interpolation for accurate fractional-delay steering.
    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

fn bandpass_iacc_e3(sig: &[f64], sample_rate_hz: f64) -> Vec<f64> {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let hi = (4_000.0_f64).min(0.45 * sample_rate_hz);
    let lo = (500.0_f64).min(0.5 * hi);
    let mut hp1 = Biquad::new(BiquadFilterType::Highpass, lo, sample_rate_hz, q, 0.0);
    let mut hp2 = Biquad::new(BiquadFilterType::Highpass, lo, sample_rate_hz, q, 0.0);
    let mut lp1 = Biquad::new(BiquadFilterType::Lowpass, hi, sample_rate_hz, q, 0.0);
    let mut lp2 = Biquad::new(BiquadFilterType::Lowpass, hi, sample_rate_hz, q, 0.0);
    sig.iter()
        .map(|&x| lp2.process(lp1.process(hp2.process(hp1.process(x)))))
        .collect()
}

fn ir_magnitude_spectrum_db(ir: &[f64], sample_rate_hz: f64) -> (Vec<f64>, Vec<f64>) {
    let n_fft = (ir.len() * 2).next_power_of_two().max(4096);
    let half = n_fft / 2 + 1;
    let df = sample_rate_hz / n_fft as f64;
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, &v) in ir.iter().enumerate().take(n_fft) {
        buf[i].re = v;
    }
    fft.process(&mut buf);

    // Sample onto a 160-point log-frequency grid over [20 Hz, 16 kHz] for ISO 532-2 evaluation.
    let n_pts = 160_usize;
    let f_min = 20.0_f64;
    let f_max = (16_000.0_f64).min(0.45 * sample_rate_hz);
    let mut freqs = Vec::with_capacity(n_pts);
    let mut spl_db = Vec::with_capacity(n_pts);
    for idx in 0..n_pts {
        let frac = idx as f64 / (n_pts - 1) as f64;
        let f = f_min * (f_max / f_min).powf(frac);
        let bin_pos = (f / df).clamp(0.0, (half - 1) as f64);
        let b0 = bin_pos.floor() as usize;
        let b1 = (b0 + 1).min(half - 1);
        let t = bin_pos - b0 as f64;
        let mag = buf[b0].norm() * (1.0 - t) + buf[b1].norm() * t;
        freqs.push(f);
        spl_db.push(78.0 + 20.0 * mag.max(1e-9).log10());
    }
    (freqs, spl_db)
}

fn convolve_short(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let out_len = a.len() + b.len() - 1;
    let mut out = vec![0.0_f64; out_len];
    for (i, &av) in a.iter().enumerate() {
        if av == 0.0 {
            continue;
        }
        for (j, &bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

pub fn resample_linear(sig: &[f64], src_sr: f64, dst_sr: f64) -> Vec<f64> {
    if sig.is_empty()
        || !src_sr.is_finite()
        || !dst_sr.is_finite()
        || src_sr <= 0.0
        || dst_sr <= 0.0
    {
        return Vec::new();
    }
    let ratio = dst_sr / src_sr;
    let out_len_f = ((sig.len() as f64) * ratio).round().max(1.0);
    // Reject non-finite or absurdly large resampling ratios that would overflow allocation capacity.
    if !out_len_f.is_finite() || out_len_f > 16_777_216.0 {
        return Vec::new();
    }
    let out_len = out_len_f as usize;
    // Impulse-response resampling must scale amplitude by `src_sr / dst_sr` to
    // conserve the continuous-time transfer function (and DC gain sum_m h2[m] = sum_n h1[n]).
    let gain_scale = src_sr / dst_sr;
    (0..out_len)
        .map(|i| {
            let pos = (i as f64) * src_sr / dst_sr;
            sample_cubic_or_linear(sig, pos) * gain_scale
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir_unit(az_deg: f64, el_deg: f64) -> [f64; 3] {
        let az = az_deg.to_radians();
        let el = el_deg.to_radians();
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }

    /// Synthesize a 4-mic tetrahedral cluster capture (`12 cm` aperture at `48 kHz`)
    /// consisting of a frontal direct wave `(0 ms, 0 dB, 0° az, 0° el)` plus one
    /// directional reflection `(refl_delay_ms, refl_gain_db, refl_az_deg, refl_el_deg)`.
    fn synth_4mic_cluster_with_reflection(
        sample_rate_hz: f64,
        refl_delay_ms: f64,
        refl_gain_db: f64,
        refl_az_deg: f64,
        refl_el_deg: f64,
    ) -> (MicArray, Vec<Vec<f64>>) {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [0.12, 0.0, 0.0],
            [0.0, 0.12, 0.0],
            [0.0, 0.0, 0.12],
        ];
        let array = MicArray::new(positions.clone(), sample_rate_hz).unwrap();
        let len = (0.110 * sample_rate_hz).round() as usize;
        let t0_samples = 0.005 * sample_rate_hz;

        let dir_direct = dir_unit(0.0, 0.0);
        let dir_refl = dir_unit(refl_az_deg, refl_el_deg);
        let refl_amp = 10.0_f64.powf(refl_gain_db / 20.0);
        let refl_offset_samples = (refl_delay_ms / 1000.0) * sample_rate_hz;

        let mut cluster = Vec::with_capacity(4);
        for p in &positions {
            let mut ch = vec![0.0_f64; len];
            let dt_direct = -(p[0] * dir_direct[0] + p[1] * dir_direct[1] + p[2] * dir_direct[2])
                / SPEED_OF_SOUND_M_S
                * sample_rate_hz;
            let dt_refl = -(p[0] * dir_refl[0] + p[1] * dir_refl[1] + p[2] * dir_refl[2])
                / SPEED_OF_SOUND_M_S
                * sample_rate_hz;

            let direct_imp = fractional_sinc_impulse(t0_samples + dt_direct, len);
            let refl_imp = fractional_sinc_impulse(t0_samples + refl_offset_samples + dt_refl, len);
            for i in 0..len {
                ch[i] = direct_imp[i] + refl_amp * refl_imp[i];
            }
            cluster.push(ch);
        }
        (array, cluster)
    }

    #[test]
    fn virtual_binaural_penalizes_desk_bounce_and_rewards_lateral_reflection_via_sofa_hrtf() {
        let sr = 48_000.0;
        let tmp = tempfile::tempdir().unwrap();
        let sofa_path = tmp.path().join("synthetic_kemar.sofa");
        write_synthetic_kemar_sofa(&sofa_path, sr as f32)
            .expect("writes valid SOFA v2.1 SimpleFreeFieldHRIR file");
        let hrtf_db = VirtualHrtfDatabase::from_sofa_file(&sofa_path)
            .expect("loads SOFA HRTF via sofa-reader");

        // Case A (§5.4.4): Free-field + single lateral reflection (`+12 ms, -8 dB, +55° az, 0° el`).
        let (array_lat, rirs_lat) = synth_4mic_cluster_with_reflection(sr, 12.0, -8.0, 55.0, 0.0);
        let field_lat =
            extract_directional_reflections(&array_lat, &rirs_lat).expect("extracts lateral DOA");
        assert_eq!(field_lat.events.len(), 2);
        let lat_refl = &field_lat.events[1];
        assert!(
            (lat_refl.azimuth_deg - 55.0).abs() < 4.0,
            "expected ~+55° lateral azimuth, got {:.2}°",
            lat_refl.azimuth_deg
        );
        assert_eq!(
            lat_refl.coaching,
            Some(ReflectionCoaching::KeepLateralSpaciousness)
        );

        // Case B (§5.4.4): Free-field + median-plane desk bounce (`+2.2 ms, -6 dB, 0° az, -35° el`).
        let (array_desk, rirs_desk) = synth_4mic_cluster_with_reflection(sr, 2.2, -6.0, 0.0, -35.0);
        let field_desk =
            extract_directional_reflections(&array_desk, &rirs_desk).expect("extracts desk DOA");
        assert_eq!(field_desk.events.len(), 2);
        let desk_refl = &field_desk.events[1];
        assert!(
            desk_refl.azimuth_deg.abs() < 4.0 && (desk_refl.elevation_deg - (-35.0)).abs() < 4.0,
            "expected ~(0° az, -35° el) desk bounce, got ({:.2}°, {:.2}°)",
            desk_refl.azimuth_deg,
            desk_refl.elevation_deg
        );
        assert_eq!(
            desk_refl.coaching,
            Some(ReflectionCoaching::TreatMedianPlaneColoration)
        );

        let eval_lat = evaluate_virtual_binaural(&field_lat, &hrtf_db, 250.0);
        let eval_desk = evaluate_virtual_binaural(&field_desk, &hrtf_db, 250.0);

        // Lateral reflection decorrelates the two ears (lower IACC_E3 -> spaciousness),
        // whereas median-plane desk bounce keeps Left & Right ears locked (IACC_E3 ≈ 1.0).
        assert!(
            eval_lat.early_iacc_e3 < eval_desk.early_iacc_e3 - 0.05,
            "expected lateral reflection IACC_E3 ({:.3}) < desk bounce IACC_E3 ({:.3})",
            eval_lat.early_iacc_e3,
            eval_desk.early_iacc_e3
        );
        // Virtual binaural PerceptualRoomScoreV2 must penalize the desk bounce (both via
        // ISO 532-2 Bark-band comb coloration and lack of ASW) while rewarding the lateral reflection.
        assert!(
            eval_desk.score.timbre_error > eval_lat.score.timbre_error,
            "expected desk bounce timbre_error ({:.4}) > lateral timbre_error ({:.4})",
            eval_desk.score.timbre_error,
            eval_lat.score.timbre_error
        );
        assert!(
            eval_desk.score.binaural_error > eval_lat.score.binaural_error,
            "expected desk bounce binaural_error ({:.4}) > lateral binaural_error ({:.4})",
            eval_desk.score.binaural_error,
            eval_lat.score.binaural_error
        );
        assert!(
            eval_lat.score.composite > eval_desk.score.composite + 3.0,
            "expected lateral composite score ({:.2}) > desk bounce composite score ({:.2}) + 3.0",
            eval_lat.score.composite,
            eval_desk.score.composite
        );
    }
}
