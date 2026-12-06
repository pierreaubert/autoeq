use hound::{SampleFormat, WavReader};
#[cfg(test)]
use math_audio_dsp::biquad_complex_response as dsp_biquad_complex_response;
use math_audio_dsp::{
    direct_peak_sample, direct_peak_windowed_half_spectrum, fdw_complex_half_spectrum,
};
#[cfg(test)]
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use num_complex::Complex64;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_model::CtcWindowConfig;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

pub(super) const CTC_ARTIFACT_VERSION: &str = "ctc-recommended-v1";
#[cfg(test)]
pub(super) use roomeq_engine::ctc::{
    CTC_CONDITION_WARNING_THRESHOLD, amplitude_to_db, beta_for_frequency, ctc_condition_warning,
    enforce_electrical_sum_headroom, reconstruction_error_to_db,
};

pub(super) fn invalid_ctc_configuration(message: impl Into<String>) -> AutoeqError {
    let message = message.into();
    log::error!("  CTC configuration invalid: {}", message);
    AutoeqError::InvalidConfiguration { message }
}

#[cfg(test)]
pub(super) fn biquad_filter_response(
    filter: &serde_json::Value,
    freq: f64,
    sample_rate: f64,
) -> Result<Complex64> {
    let filter_type = filter
        .get("filter_type")
        .and_then(|value| value.as_str())
        .and_then(parse_biquad_filter_type)
        .ok_or_else(|| AutoeqError::InvalidConfiguration {
            message: format!(
                "unsupported RoomEQ biquad filter type in CTC joint path: {}",
                filter
            ),
        })?;
    let freq_hz = filter
        .get("freq")
        .and_then(|value| value.as_f64())
        .unwrap_or(1000.0);
    let q = filter
        .get("q")
        .and_then(|value| value.as_f64())
        .unwrap_or(1.0);
    let db_gain = filter
        .get("db_gain")
        .and_then(|value| value.as_f64())
        .unwrap_or(0.0);
    Ok(dsp_biquad_complex_response(
        &Biquad::new(filter_type, freq_hz, sample_rate, q, db_gain),
        freq,
    ))
}

#[cfg(test)]
pub(super) fn parse_biquad_filter_type(value: &str) -> Option<BiquadFilterType> {
    match value {
        "lowpass" => Some(BiquadFilterType::Lowpass),
        "highpass" => Some(BiquadFilterType::Highpass),
        "highpassvariableq" => Some(BiquadFilterType::HighpassVariableQ),
        "bandpass" => Some(BiquadFilterType::Bandpass),
        "peak" => Some(BiquadFilterType::Peak),
        "notch" => Some(BiquadFilterType::Notch),
        "lowshelf" => Some(BiquadFilterType::Lowshelf),
        "highshelf" => Some(BiquadFilterType::Highshelf),
        "allpass" => Some(BiquadFilterType::AllPass),
        "lowshelforf" => Some(BiquadFilterType::LowshelfOrf),
        "highshelforf" => Some(BiquadFilterType::HighshelfOrf),
        "peakmatched" => Some(BiquadFilterType::PeakMatched),
        _ => None,
    }
}

pub(crate) fn checked_sample_rate(sample_rate: f64) -> Result<u32> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || sample_rate > u32::MAX as f64 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("invalid sample rate for CTC: {}", sample_rate),
        });
    }
    Ok(sample_rate.round() as u32)
}

pub(super) fn two_channel_ir_spectrum(
    left: &[f64],
    right: &[f64],
    window: &CtcWindowConfig,
    sample_rate: u32,
    fft_size: usize,
) -> Result<[Vec<Complex64>; 2]> {
    Ok([
        ir_to_half_spectrum(left, window, sample_rate, fft_size)?,
        ir_to_half_spectrum(right, window, sample_rate, fft_size)?,
    ])
}

pub(super) fn ir_to_half_spectrum(
    ir: &[f64],
    window: &CtcWindowConfig,
    sample_rate: u32,
    fft_size: usize,
) -> Result<Vec<Complex64>> {
    match window.window_type.as_str() {
        "ctc_direct" => direct_peak_windowed_half_spectrum(
            ir,
            sample_rate as f64,
            fft_size,
            window.start_ms,
            window.length_ms,
            window.fade_ms,
        )
        .map_err(|message| AutoeqError::InvalidMeasurement {
            message: format!("failed direct-windowing CTC IR: {}", message),
        }),
        "fdw" => fdw_complex_half_spectrum(
            ir,
            sample_rate as f64,
            fft_size,
            direct_peak_sample(ir),
            window.fdw_cycles,
            window.fdw_min_ms,
            window.fdw_max_ms,
        )
        .map_err(|message| AutoeqError::InvalidMeasurement {
            message: format!("failed FDW-windowing CTC IR: {}", message),
        }),
        other => Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "unsupported ctc.window.window_type '{}'; expected 'ctc_direct' or 'fdw'",
                other
            ),
        }),
    }
}

type TrialFirEntry = (u64, u32, Arc<Vec<f64>>);

static TRIAL_FIR_STORE: OnceLock<RwLock<HashMap<PathBuf, TrialFirEntry>>> = OnceLock::new();
static ACTIVE_TRIAL_DIRS: OnceLock<RwLock<HashMap<PathBuf, usize>>> = OnceLock::new();
static NEXT_TRIAL_FIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn trial_fir_store() -> &'static RwLock<HashMap<PathBuf, TrialFirEntry>> {
    TRIAL_FIR_STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn active_trial_dirs() -> &'static RwLock<HashMap<PathBuf, usize>> {
    ACTIVE_TRIAL_DIRS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Scoped in-memory FIR tap store for finalization candidate trials.
///
/// While active for `dir`, scaled FIR trials register float32-quantized taps
/// in memory instead of writing and re-reading WAV files for every rejected
/// candidate. Only the winning candidate's FIRs are persisted to disk.
pub(crate) struct TrialFirScope {
    dir: PathBuf,
    scope_id: u64,
}

impl TrialFirScope {
    pub(crate) fn for_dir(dir: &Path) -> Self {
        let dir = dir.to_path_buf();
        let scope_id = NEXT_TRIAL_FIR_SEQ.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut dirs) = active_trial_dirs().write() {
            *dirs.entry(dir.clone()).or_insert(0) += 1;
        }
        Self { dir, scope_id }
    }

    /// Persist any in-memory scaled FIRs referenced by `paths` to disk and `store`.
    pub(crate) fn persist_files(
        &self,
        ir_files: &[String],
        sample_rate: f64,
        store: &dyn crate::artifacts::ArtifactStore,
    ) -> Result<()> {
        let sr = checked_sample_rate(sample_rate)?;
        let guard = trial_fir_store()
            .read()
            .expect("trial FIR store lock poisoned");
        for ir_file in ir_files {
            let full_path = self.dir.join(ir_file);
            if let Some((_, entry_sr, taps)) = guard.get(&full_path) {
                if *entry_sr != sr {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "in-memory trial FIR '{}' sample rate {} differs from {}",
                            full_path.display(),
                            entry_sr,
                            sr
                        ),
                    });
                }
                if let Some(parent) = full_path.parent() {
                    std::fs::create_dir_all(parent).map_err(|err| {
                        AutoeqError::InvalidMeasurement {
                            message: format!(
                                "failed to create FIR parent directory '{}': {err}",
                                parent.display()
                            ),
                        }
                    })?;
                }
                math_audio_iir_fir::save_fir_to_wav(taps, sr, &full_path).map_err(|err| {
                    AutoeqError::InvalidMeasurement {
                        message: format!(
                            "failed to persist selected FIR '{}': {err}",
                            full_path.display()
                        ),
                    }
                })?;
                let bytes =
                    std::fs::read(&full_path).map_err(|err| AutoeqError::InvalidMeasurement {
                        message: format!(
                            "failed to read persisted selected FIR '{}': {err}",
                            full_path.display()
                        ),
                    })?;
                store.write(&full_path, &bytes)?;
            }
        }
        Ok(())
    }
}

impl Drop for TrialFirScope {
    fn drop(&mut self) {
        if let Ok(mut dirs) = active_trial_dirs().write()
            && let Some(count) = dirs.get_mut(&self.dir)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                dirs.remove(&self.dir);
            }
        }
        if let Ok(mut map) = trial_fir_store().write() {
            map.retain(|path, (owner_scope, _, _)| {
                *owner_scope != self.scope_id && !path.starts_with(&self.dir)
                    || active_trial_dirs()
                        .read()
                        .map(|dirs| dirs.contains_key(&self.dir))
                        .unwrap_or(false)
                        && *owner_scope != self.scope_id
            });
        }
    }
}

pub(crate) fn is_trial_fir_scope_active(dir: &Path) -> bool {
    active_trial_dirs()
        .read()
        .map(|dirs| dirs.get(dir).copied().unwrap_or(0) > 0)
        .unwrap_or(false)
}

/// Register a float32-quantized trial FIR in memory and return its unique filename under `dir`.
pub(crate) fn register_trial_fir(
    dir: &Path,
    owner: &str,
    strength: f64,
    sample_rate: u32,
    taps: &[f64],
) -> String {
    let sanitized: String = owner
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    // Quantize to f32 identically to save_fir_to_wav so in-memory replay matches disk WAV bit-for-bit.
    let quantized: Arc<Vec<f64>> = Arc::new(taps.iter().map(|&v| f64::from(v as f32)).collect());
    let mut map = trial_fir_store()
        .write()
        .expect("trial FIR store lock poisoned");
    loop {
        let seq = NEXT_TRIAL_FIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let filename = format!(
            "fir_{sanitized}_strength_{strength:.5}_{sample_rate}hz_t{seq}.wav"
        );
        let full = dir.join(&filename);
        if !map.contains_key(&full) && !full.exists() {
            map.insert(full, (0, sample_rate, quantized));
            return filename;
        }
    }
}

pub(crate) fn lookup_trial_fir(path: &Path, sample_rate: u32) -> Option<Result<Arc<Vec<f64>>>> {
    let map = trial_fir_store().read().ok()?;
    let (_, stored_sr, taps) = map.get(path)?;
    if *stored_sr != sample_rate {
        return Some(Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "in-memory trial FIR '{}' sample rate {} differs from roomEQ sample rate {}",
                path.display(),
                stored_sr,
                sample_rate
            ),
        }));
    }
    Some(Ok(Arc::clone(taps)))
}

pub(crate) fn read_wav_channels_f64(
    path: &Path,
    sample_rate: u32,
    label: &str,
) -> Result<Vec<Vec<f64>>> {
    if let Some(cached) = lookup_trial_fir(path, sample_rate) {
        return cached.map(|taps| vec![taps.as_ref().clone()]);
    }
    let reader = WavReader::open(path).map_err(|err| AutoeqError::InvalidMeasurement {
        message: format!("failed to open {} '{}': {}", label, path.display(), err),
    })?;
    decode_wav_channels_f64(reader, path, sample_rate, label)
}

pub(crate) fn read_wav_bytes_channels_f64(
    bytes: &[u8],
    path: &Path,
    sample_rate: u32,
    label: &str,
) -> Result<Vec<Vec<f64>>> {
    let reader = WavReader::new(std::io::Cursor::new(bytes)).map_err(|err| {
        AutoeqError::InvalidMeasurement {
            message: format!("failed to open {} '{}': {}", label, path.display(), err),
        }
    })?;
    decode_wav_channels_f64(reader, path, sample_rate, label)
}

fn decode_wav_channels_f64<R: std::io::Read>(
    mut reader: WavReader<R>,
    path: &Path,
    sample_rate: u32,
    label: &str,
) -> Result<Vec<Vec<f64>>> {
    let spec = reader.spec();
    if spec.sample_rate != sample_rate {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "{} '{}' sample rate {} differs from roomEQ sample rate {}",
                label,
                path.display(),
                spec.sample_rate,
                sample_rate
            ),
        });
    }
    if spec.channels == 0 {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!("{} '{}' has no channels", label, path.display()),
        });
    }
    let mut channels = vec![Vec::new(); spec.channels as usize];
    match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => {
            for (idx, sample) in reader.samples::<f32>().enumerate() {
                let value = sample.map_err(|err| AutoeqError::InvalidMeasurement {
                    message: format!("failed reading '{}': {}", path.display(), err),
                })? as f64;
                channels[idx % spec.channels as usize].push(value);
            }
        }
        (SampleFormat::Int, bits) if bits <= 16 => {
            let scale = (1_i64 << (bits - 1)) as f64;
            for (idx, sample) in reader.samples::<i16>().enumerate() {
                let value = sample.map_err(|err| AutoeqError::InvalidMeasurement {
                    message: format!("failed reading '{}': {}", path.display(), err),
                })? as f64
                    / scale;
                channels[idx % spec.channels as usize].push(value);
            }
        }
        (SampleFormat::Int, bits) => {
            let scale = (1_i64 << (bits - 1)) as f64;
            for (idx, sample) in reader.samples::<i32>().enumerate() {
                let value = sample.map_err(|err| AutoeqError::InvalidMeasurement {
                    message: format!("failed reading '{}': {}", path.display(), err),
                })? as f64
                    / scale;
                channels[idx % spec.channels as usize].push(value);
            }
        }
        other => {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "unsupported {} format {:?} in '{}'",
                    label,
                    other,
                    path.display()
                ),
            });
        }
    }
    Ok(channels)
}
