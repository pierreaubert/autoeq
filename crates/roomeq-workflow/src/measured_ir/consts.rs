use super::grid::grid_shape_ok;
use super::helpers::is_sub_channel;
use math_audio_dsp::rir_waterfall::{WaterfallConfig, detect_resonances, waterfall_grid};
use math_audio_dsp::rir_wavelet::{WaveletConfig, wavelet_heatmap_detailed};
use math_rir::report::{
    DEFAULT_MIN_R2, ReflectionTableConfig, T60BatchConfig, T60FitRange, analyze_t60_octaves,
    early_reflection_table,
};
use roomeq_model::{
    ChannelDspChain, ChannelEarlyReflections, ChannelOctaveT60, ChannelReflectionEvent,
    ChannelResonanceDecay, ChannelResonanceDecays, ChannelT60Band, ChannelWaterfall,
    ChannelWavelet, IrWaveform,
};

/// Approximately one period of the lowest STI modulation (0.63 Hz).
/// Shorter captures require an explicit check that the decay was not truncated.
pub(super) const STI_SHORT_CAPTURE_S: f64 = 1.6;

/// Minimum samples for a measured IR to ingest.
pub(super) const MIN_SAMPLES: usize = 64;

/// Maximum relative deviation of the time grid step for the grid to count
/// as uniform (sample rate is derived from the grid).
pub(super) const MAX_GRID_DEVIATION: f64 = 0.01;

/// R1 picking threshold in dB below the direct peak. The viewer contract
/// admits event gains in `[-15, 0]` dBFS, so the picker keeps exactly that
/// window; anything fainter stays out rather than rendering as invalid.
pub(super) const REFLECTION_THRESHOLD_DB: f64 = 15.0;

/// R1 picking window after the direct peak in ms (viewer maximum).
pub(super) const REFLECTION_WINDOW_MS: f64 = 15.0;

/// R1 minimum separation between picked reflections in ms.
pub(super) const REFLECTION_MIN_SEPARATION_MS: f64 = 0.5;

/// Retain all 2 ms waterfall frames and dense early wavelet samples.
pub(super) const GRID_MAX_FRAMES: usize = 800;

/// Retain the positive FFT bins at 48 kHz without losing the bass in pooling.
pub(super) const GRID_MAX_BINS: usize = 2049;

/// R5 log-grid density in frequencies per octave (viewer contract).
pub(super) const WAVELET_FREQS_PER_OCTAVE: f64 = 48.0;

/// Contract strings shared with the viewer (single source; the model
/// doc-comments pin the same values).
pub(super) const BASIS_MEASURED_ROOM_IR: &str = "measured_room_ir";

pub(super) const METHOD_REFLECTION_TABLE: &str = "bandlimited_early_reflection_table_v1";

pub(super) const METHOD_WATERFALL: &str = "hann_stft_waterfall_v1";

pub(super) const METHOD_WAVELET: &str = "complex_morlet_three_cycle_v1";

pub(super) const REFERENCE_FULL_GRID_PEAK: &str = "full_grid_peak";

pub(super) const DIRECT_REFERENCE_REFLECTION_TABLE: &str =
    "broadband SSIR direct TOA with bandpassed peak search +/-1 ms";

/// R1 band-limited early-reflection table from a measured IR.
///
/// Gains are clamped into the viewer-admitted `[-15, 0]` window the picker
/// threshold already enforces (float rounding at the boundary); events are
/// strictly post-direct, ascending, and capped by the picker's separation
/// gate far below the viewer maximum. Returns `None` (cell stays pending)
/// when any mapped value would violate the viewer contract.
pub(super) fn reflection_report(
    samples: &[f32],
    sample_rate_hz: f64,
) -> Option<ChannelEarlyReflections> {
    if sample_rate_hz <= 16_000.0 {
        return None;
    }
    let table = early_reflection_table(
        samples,
        sample_rate_hz,
        &ReflectionTableConfig {
            threshold_db: REFLECTION_THRESHOLD_DB,
            min_separation_ms: REFLECTION_MIN_SEPARATION_MS,
            window_ms: REFLECTION_WINDOW_MS,
        },
    );
    // Dense ringing (e.g. flutter echo) can yield more envelope crests than
    // the table holds. Keep the loudest candidates instead of declining
    // the whole channel; the cap itself is unchanged.
    let mut picked = table.reflections;
    if picked.len() > 64 {
        picked.sort_by(|a, b| b.gain_db.total_cmp(&a.gain_db));
        picked.truncate(64);
        picked.sort_by(|a, b| a.delay_ms.total_cmp(&b.delay_ms));
    }
    let mut pre = Vec::with_capacity(picked.len());
    let mut last_time_ms = 0.0;
    for reflection in &picked {
        let gain_dbfs = reflection.gain_db.clamp(-15.0, 0.0);
        let time_ms = reflection.delay_ms;
        let distance_cm = reflection.path_difference_m * 100.0;
        // Drop individual out-of-contract events (a refined peak can land
        // just past the window) instead of declining the whole table.
        if !(time_ms > last_time_ms
            && time_ms <= REFLECTION_WINDOW_MS
            && distance_cm > 0.0
            && reflection.first_dip_hz > 0.0
            && reflection.comb_ripple_db >= 0.0
            && gain_dbfs.is_finite()
            && time_ms.is_finite()
            && distance_cm.is_finite()
            && reflection.first_dip_hz.is_finite()
            && reflection.comb_ripple_db.is_finite())
        {
            continue;
        }
        last_time_ms = time_ms;
        pre.push(ChannelReflectionEvent {
            gain_dbfs,
            time_ms,
            distance_cm,
            first_dip_hz: reflection.first_dip_hz,
            ripple_db: Some(reflection.comb_ripple_db),
            azimuth_deg: None,
            elevation_deg: None,
            coaching: None,
        });
    }
    Some(ChannelEarlyReflections {
        basis: BASIS_MEASURED_ROOM_IR.to_string(),
        method: METHOD_REFLECTION_TABLE.to_string(),
        band_hz: [1000.0, 8000.0],
        threshold_dbfs: -15.0,
        direct_reference: DIRECT_REFERENCE_REFLECTION_TABLE.to_string(),
        pre,
        post: Vec::new(),
    })
}

/// R3 nine-band octave T60 from a measured IR.
///
/// EDT-only selections stay invalid (EDT alone is not late-decay T60) with
/// the primitive's reason; the viewer renders invalid rows with reasons.
/// Returns `None` only when the nine-band shape itself cannot be honored.
pub(super) fn t60_report(samples: &[f32], sample_rate_hz: f64) -> Option<ChannelOctaveT60> {
    let config = T60BatchConfig {
        min_r2: DEFAULT_MIN_R2,
        ..T60BatchConfig::default()
    };
    let rows = analyze_t60_octaves(samples, sample_rate_hz, &config);
    if rows.len() != 9 {
        return None;
    }
    let mut bands = Vec::with_capacity(rows.len());
    for row in &rows {
        if row.centre_hz * std::f64::consts::SQRT_2 >= sample_rate_hz / 2.0 {
            bands.push(ChannelT60Band {
                centre_hz: row.centre_hz,
                t60_s: None,
                fit_range: None,
                r2: 0.0,
                valid: false,
                reason: "octave band exceeds native capture Nyquist frequency".into(),
            });
            continue;
        }
        let fit = match row.fit_range {
            T60FitRange::T30 => Some("T30"),
            T60FitRange::T20 => Some("T20"),
            T60FitRange::Edt | T60FitRange::None => None,
        };
        let r2 = if row.r2.is_finite() {
            row.r2.clamp(0.0, 1.0)
        } else {
            return None;
        };
        let value = if row.t60_s.is_finite() && row.t60_s > 0.0 {
            Some(row.t60_s)
        } else {
            None
        };
        let valid = row.valid && fit.is_some() && value.is_some() && r2 >= DEFAULT_MIN_R2;
        if valid {
            bands.push(ChannelT60Band {
                centre_hz: row.centre_hz,
                t60_s: value,
                fit_range: fit.map(str::to_string),
                r2,
                valid: true,
                reason: String::new(),
            });
        } else {
            let reason = if row.reason.trim().is_empty() {
                if fit.is_none() {
                    "edt-only"
                } else {
                    "below-threshold"
                }
            } else {
                row.reason.trim()
            };
            bands.push(ChannelT60Band {
                centre_hz: row.centre_hz,
                t60_s: None,
                fit_range: None,
                r2,
                valid: false,
                reason: reason.to_string(),
            });
        }
    }
    Some(ChannelOctaveT60 {
        basis: BASIS_MEASURED_ROOM_IR.to_string(),
        min_r2: DEFAULT_MIN_R2,
        bands,
    })
}

/// R4 STFT waterfall grid plus R4 resonance decays from a measured IR.
///
/// Returns `None` (both cells stay pending) when the grid shape, the
/// emitted band, or any resonance row would violate the viewer contract.
pub(super) fn waterfall_report(
    samples: &[f32],
    sample_rate_hz: f64,
) -> Option<(ChannelWaterfall, ChannelResonanceDecays)> {
    let config = WaterfallConfig {
        max_frames: GRID_MAX_FRAMES,
        max_bins: GRID_MAX_BINS,
        ..WaterfallConfig::default()
    };
    let mut grid = waterfall_grid(samples, sample_rate_hz, &config);
    // DC cannot be represented on a log-frequency axis. Preserve every positive bin.
    if grid.freqs_hz.first() == Some(&0.0) {
        grid.freqs_hz.remove(0);
        for row in &mut grid.mags_db {
            row.remove(0);
        }
    }
    if grid.times_ms.is_empty()
        || grid.freqs_hz.is_empty()
        || !grid_shape_ok(&grid.times_ms, &grid.freqs_hz, &grid.mags_db, -100.0)
    {
        return None;
    }
    let first_hz = grid.freqs_hz[0];
    let last_hz = grid.freqs_hz[grid.freqs_hz.len() - 1];
    // Finiteness is established by grid_shape_ok above.
    if first_hz >= last_hz {
        return None;
    }
    let mut decays = Vec::new();
    for resonance in detect_resonances(&grid, &config) {
        if !(resonance.freq_hz.is_finite()
            && first_hz <= resonance.freq_hz
            && resonance.freq_hz <= last_hz
            && resonance.level_db.is_finite()
            && (-100.0..=0.0).contains(&resonance.level_db))
        {
            return None;
        }
        let decay_time_s = if resonance.decay_time_s.is_finite() && resonance.decay_time_s > 0.0 {
            Some(resonance.decay_time_s)
        } else {
            None
        };
        // NaN decay is unfittable (→ null); a finite non-positive decay is
        // a broken fit, not an unfittable one.
        if resonance.decay_time_s.is_finite() && decay_time_s.is_none() {
            return None;
        }
        if decays.len() >= 64 {
            return None;
        }
        decays.push(ChannelResonanceDecay {
            freq_hz: resonance.freq_hz,
            level_db: resonance.level_db,
            decay_time_s,
        });
    }
    let waterfall = ChannelWaterfall {
        basis: BASIS_MEASURED_ROOM_IR.to_string(),
        method: METHOD_WATERFALL.to_string(),
        reference: REFERENCE_FULL_GRID_PEAK.to_string(),
        valid_band_hz: [first_hz, last_hz],
        window_ms: 32.0,
        hop_ms: 2.0,
        post_ms: 500.0,
        times_ms: grid.times_ms.clone(),
        freqs_hz: grid.freqs_hz.clone(),
        mags_db: grid.mags_db.clone(),
        scope: String::from(
            "Pre-correction STFT waterfall of the measured room IR, dB relative \
             to the grid peak; levels do not compare between channels.",
        ),
    };
    let resonance_decays = ChannelResonanceDecays {
        basis: BASIS_MEASURED_ROOM_IR.to_string(),
        method: METHOD_WATERFALL.to_string(),
        reference: REFERENCE_FULL_GRID_PEAK.to_string(),
        slice_ms: 60.0,
        decays,
    };
    Some((waterfall, resonance_decays))
}

/// R5 three-cycle wavelet heatmap from a measured IR.
///
/// Returns `None` (cell stays pending) when the heatmap shape or any value
/// would violate the viewer contract.
pub(super) fn wavelet_report(samples: &[f32], sample_rate_hz: f64) -> Option<ChannelWavelet> {
    let config = WaveletConfig {
        freqs_per_octave: WAVELET_FREQS_PER_OCTAVE,
        max_freqs: GRID_MAX_BINS,
        max_frames: GRID_MAX_FRAMES,
    };
    let heatmap = wavelet_heatmap_detailed(samples, sample_rate_hz, &config);
    if heatmap.freqs_hz.is_empty()
        || heatmap.times_ms.is_empty()
        || heatmap.mags_db.len() != heatmap.freqs_hz.len()
        || !(2..=GRID_MAX_BINS).contains(&heatmap.freqs_hz.len())
        || !(2..=GRID_MAX_FRAMES).contains(&heatmap.times_ms.len())
    {
        return None;
    }
    if heatmap.times_ms.windows(2).any(|w| w[0] >= w[1])
        || heatmap.freqs_hz.windows(2).any(|w| w[0] >= w[1])
        || heatmap.times_ms.iter().any(|v| !v.is_finite())
        || heatmap.freqs_hz.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    for row in &heatmap.mags_db {
        if row.len() != heatmap.times_ms.len()
            || row.iter().any(|v| !v.is_finite() || *v < -30.0 || *v > 0.0)
        {
            return None;
        }
    }
    let first_hz = heatmap.freqs_hz[0];
    let last_hz = heatmap.freqs_hz[heatmap.freqs_hz.len() - 1];
    // Finiteness is established by the ascending-order gate above.
    if first_hz >= last_hz {
        return None;
    }
    Some(ChannelWavelet {
        basis: BASIS_MEASURED_ROOM_IR.to_string(),
        method: METHOD_WAVELET.to_string(),
        reference: REFERENCE_FULL_GRID_PEAK.to_string(),
        valid_band_hz: [first_hz, last_hz],
        cycles: 3.0,
        freqs_per_octave: WAVELET_FREQS_PER_OCTAVE,
        hop_ms: 0.1,
        display_range_db: [-30.0, 0.0],
        freqs_hz: heatmap.freqs_hz.clone(),
        times_ms: heatmap.times_ms.clone(),
        mags_db: heatmap.mags_db.clone(),
    })
}

pub(super) fn speech_transmission_report(
    samples: &[f32],
    sample_rate_hz: f64,
) -> Result<roomeq_model::ChannelSpeechTransmission, String> {
    use math_rir::sti::{STI_MODULATION_FREQUENCIES_HZ, STI_OCTAVE_CENTERS_HZ, analyze_sti};
    let result = analyze_sti(samples, sample_rate_hz).map_err(|error| error.to_string())?;
    let warnings = if result.duration_s < STI_SHORT_CAPTURE_S {
        vec!["Capture is shorter than 1.6 s; verify the full room decay was captured. Truncation can overestimate STI.".into()]
    } else {
        Vec::new()
    };
    Ok(roomeq_model::ChannelSpeechTransmission {
        method: "iec_60268_16_2020_indirect_ir_only_v1".into(),
        basis: BASIS_MEASURED_ROOM_IR.into(),
        sample_rate_hz,
        duration_s: result.duration_s,
        sti: result.sti,
        octave_centers_hz: STI_OCTAVE_CENTERS_HZ,
        modulation_frequencies_hz: STI_MODULATION_FREQUENCIES_HZ,
        modulation_transfer: result.modulation_transfer,
        mti: result.mti,
        warnings,
    })
}

/// Run the R1–R5 chain-level acoustic analyses on measured IR samples.
///
/// Every analysis is quality-gated: a decline leaves the field unset (the
/// report cell stays pending) and records a warning instead of fabricating
/// a value.
pub(super) fn apply_chain_acoustics(
    chain: &mut ChannelDspChain,
    samples: &[f32],
    sample_rate_hz: f64,
    channel: &str,
    warnings: &mut Vec<String>,
) {
    match crate::channel_acoustics::measured_early_late_curves(
        samples,
        sample_rate_hz,
        is_sub_channel(channel),
    ) {
        Some(curves) => chain.early_late_curves = Some(curves),
        None => warnings.push(format!(
            "channel '{channel}': early/late analysis declined on the measured IR \
             (too short or too narrow for the 1–8 kHz contract); cell stays pending"
        )),
    }
    match reflection_report(samples, sample_rate_hz) {
        Some(report) => chain.early_reflections = Some(report),
        None => warnings.push(format!(
            "channel '{channel}': reflection-table analysis declined on the measured IR; \
             cell stays pending"
        )),
    }
    // The predicted after-EQ candidates come from running the same table
    // on the chain's predicted post-correction IR, when one is saved.
    if let Some(report) = chain.early_reflections.as_mut()
        && let Some(post_ir) = chain.post_ir.as_ref()
        && let Some((post_samples, post_rate_hz)) = waveform_samples(post_ir)
        && let Some(post_report) = reflection_report(&post_samples, post_rate_hz)
    {
        report.post = post_report.pre;
    }
    match t60_report(samples, sample_rate_hz) {
        Some(report) => chain.t60_octaves = Some(report),
        None => warnings.push(format!(
            "channel '{channel}': octave-T60 analysis declined on the measured IR; \
             cell stays pending"
        )),
    }
    match waterfall_report(samples, sample_rate_hz) {
        Some((waterfall, decays)) => {
            chain.waterfall = Some(waterfall);
            chain.resonance_decays = Some(decays);
        }
        None => warnings.push(format!(
            "channel '{channel}': waterfall analysis declined on the measured IR; \
             cells stay pending"
        )),
    }
    match wavelet_report(samples, sample_rate_hz) {
        Some(report) => chain.wavelet = Some(report),
        None => warnings.push(format!(
            "channel '{channel}': wavelet analysis declined on the measured IR; \
             cell stays pending"
        )),
    }
}

/// Extract native-rate samples from a saved IR waveform, when regular.
pub(super) fn waveform_samples(waveform: &IrWaveform) -> Option<(Vec<f32>, f64)> {
    if waveform.time_ms.len() != waveform.amplitude.len() || waveform.time_ms.len() < MIN_SAMPLES {
        return None;
    }
    let step_ms = waveform.time_ms[1] - waveform.time_ms[0];
    if !step_ms.is_finite() || step_ms <= 0.0 {
        return None;
    }
    let samples: Vec<f32> = waveform
        .amplitude
        .iter()
        .map(|&amplitude| amplitude as f32)
        .collect();
    if samples.iter().any(|sample| !sample.is_finite()) {
        return None;
    }
    Some((samples, 1000.0 / step_ms))
}

/// Maximum capture-derived IR length fed to the acoustic analyses.
///
/// Five seconds covers domestic-room decays and the STI duration check
/// while bounding analysis cost; later deconvolution noise is excluded.
pub(super) const MAX_CAPTURE_IR_SECONDS: f64 = 5.0;
