//! Pre- and post-correction impulse response waveform computation.
//!
//! Converts frequency-domain measurements (log-spaced SPL + phase) into
//! time-domain impulse responses for visualization purposes.

use crate::analysis::IrWaveform;
use num_complex::Complex64;
use rustfft::FftPlanner;
use std::cell::RefCell;
use std::f64::consts::PI;

const FFT_SIZE: usize = 65536;
const CROP_MS: f64 = 400.0;

thread_local! {
    static IR_FFT_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

/// Evaluate an FIR filter on the uniform one-sided `fft_size` FFT grid
/// (`k * sample_rate / fft_size`, `k = 0..=fft_size/2`) in $O(N \log N)$ time.
///
/// Taps beyond `fft_size` are folded modulo `fft_size`, which is algebraically
/// exact for the DFT evaluated at the uniform bin frequencies.
fn fir_spectrum_on_fft_grid(coeffs: &[f64], fft_size: usize) -> Vec<Complex64> {
    let n_bins = fft_size / 2 + 1;
    if coeffs.is_empty() {
        return vec![Complex64::new(1.0, 0.0); n_bins];
    }
    let mut buffer = vec![Complex64::new(0.0, 0.0); fft_size];
    for (idx, &tap) in coeffs.iter().enumerate() {
        buffer[idx % fft_size].re += tap;
    }
    IR_FFT_PLANNER.with(|planner| {
        let fft = planner.borrow_mut().plan_fft_forward(fft_size);
        fft.process(&mut buffer);
    });
    buffer.truncate(n_bins);
    buffer
}

/// Return a phase sequence suitable for interpolation.
///
/// Measurement curves inside RoomEQ normally carry unwrapped phase.  Running
/// the unwrap algorithm on those values again is destructive when adjacent
/// points on a sparse log-frequency grid differ by more than 180 degrees (as
/// they routinely do for room-scale propagation delays).  Wrapped input is
/// still accepted for callers that construct curves at the API boundary.
fn phase_for_interpolation(phase_deg: &ndarray::Array1<f64>) -> ndarray::Array1<f64> {
    let already_unwrapped = phase_deg
        .iter()
        .any(|phase| phase.is_finite() && phase.abs() > 180.0);
    if already_unwrapped {
        phase_deg.clone()
    } else {
        autoeq_core::phase_utils::unwrap_phase_degrees(phase_deg)
    }
}

/// Compute pre- and post-correction IR waveforms for one channel.
///
/// Returns `None` if phase data is absent in `initial_curve`.
pub fn compute_channel_ir_waveforms(
    initial_curve: &autoeq_core::Curve,
    biquads: &[autoeq_core::iir::Biquad],
    fir_coeffs: Option<&[f64]>,
    delay_ms: f64,
    sample_rate: f64,
) -> Option<(IrWaveform, IrWaveform)> {
    compute_channel_ir_waveforms_with_transfer(initial_curve, sample_rate, |linear_freqs| {
        let freqs = ndarray::Array1::from(linear_freqs.to_vec());
        let mut response =
            autoeq_core::response::compute_peq_complex_response(biquads, &freqs, sample_rate);
        if let Some(coeffs) = fir_coeffs {
            let fir = fir_spectrum_on_fft_grid(coeffs, FFT_SIZE);
            for (value, fir) in response.iter_mut().zip(fir) {
                *value *= fir;
            }
        }
        for (value, &frequency) in response.iter_mut().zip(linear_freqs) {
            *value *= Complex64::from_polar(1.0, -2.0 * PI * frequency * delay_ms / 1000.0);
        }
        Some(response)
    })
}

/// Reconstruct waveform views using a supplied complete complex correction transfer.
///
/// `transfer` receives the uniform DC-to-Nyquist grid for a 65,536-point IFFT
/// and must return one complex value per bin, including all processing delay.
/// The forward convention is exp(-j 2 pi f t); inverse normalization is 1/N.
/// Both views use the uncorrected peak reference and are cropped to 400 ms.
/// This finite-period spectral reconstruction is a visualization, not a raw
/// capture or proof of linear-convolution support for arbitrary long responses.
///
/// Returns `None` for missing/invalid measurement phase, invalid sample rate,
/// failed transfer evaluation, mismatched response size, or nonfinite spectra.
pub fn compute_channel_ir_waveforms_with_transfer(
    initial_curve: &autoeq_core::Curve,
    sample_rate: f64,
    transfer: impl FnOnce(&[f64]) -> Option<Vec<Complex64>>,
) -> Option<(IrWaveform, IrWaveform)> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return None;
    }
    initial_curve.validate("IR waveform measurement").ok()?;
    let phase_deg = initial_curve.phase.as_ref()?;

    let n_bins = FFT_SIZE / 2 + 1;
    let linear_freqs: Vec<f64> = (0..n_bins)
        .map(|k| k as f64 * sample_rate / FFT_SIZE as f64)
        .collect();

    // Interpolate SPL and unwrapped phase from log-spaced measurement to linear grid
    let unwrapped_phase = phase_for_interpolation(phase_deg);
    let freq_vec: Vec<f64> = initial_curve.freq.to_vec();
    let spl_grid =
        interpolate_to_linear_grid(&freq_vec, &initial_curve.spl.to_vec(), &linear_freqs);
    let phase_grid =
        interpolate_to_linear_grid(&freq_vec, &unwrapped_phase.to_vec(), &linear_freqs);

    // Build pre-IR complex spectrum
    let mut pre_spectrum: Vec<Complex64> = (0..n_bins)
        .map(|k| {
            let mag = 10f64.powf(spl_grid[k] / 20.0);
            let phase_rad = phase_grid[k].to_radians();
            Complex64::from_polar(mag, phase_rad)
        })
        .collect();

    // Force DC and Nyquist to be real
    pre_spectrum[0] = Complex64::new(pre_spectrum[0].re.abs(), 0.0);
    pre_spectrum[n_bins - 1] = Complex64::new(pre_spectrum[n_bins - 1].re, 0.0);
    if pre_spectrum
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return None;
    }

    // The caller owns topology realization. Never infer an advanced filter's
    // transfer from a PEQ-shaped diagnostic summary or add its delay twice.
    let correction = transfer(&linear_freqs)?;
    if correction.len() != n_bins {
        return None;
    }
    let mut post_spectrum: Vec<Complex64> = pre_spectrum
        .iter()
        .zip(correction.iter())
        .map(|(&h_pre, &h_eq)| h_pre * h_eq)
        .collect();
    if post_spectrum
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return None;
    }
    // A real IFFT requires self-conjugate DC and Nyquist bins. Fractional
    // delays rotate Nyquist away from the real axis, so restore the invariant
    // after applying every complex correction.
    post_spectrum[0] = Complex64::new(post_spectrum[0].re, 0.0);
    post_spectrum[n_bins - 1] = Complex64::new(post_spectrum[n_bins - 1].re, 0.0);

    waveforms_from_spectra(&pre_spectrum, &post_spectrum, sample_rate)
}

/// Reconstruct two acoustic responses using a common uncorrected peak reference.
///
/// Use this when parallel physical branches have already been summed as complex
/// acoustic responses. No common electrical correction or division by the
/// uncorrected response is assumed. Both curves require valid phase; their
/// frequency grids may differ. The caller must establish compatible measurement
/// timing, level calibration, and processing provenance.
///
/// Returns `None` for invalid curves, absent phase, invalid sample rate, nonfinite
/// spectra, or an unusably small uncorrected peak. Views use a 65,536-point IFFT
/// and a 400 ms crop, not raw captures or a long-response convolution guarantee.
pub fn compute_channel_ir_waveforms_from_curves(
    initial_curve: &autoeq_core::Curve,
    final_curve: &autoeq_core::Curve,
    sample_rate: f64,
) -> Option<(IrWaveform, IrWaveform)> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return None;
    }
    let linear_freqs: Vec<_> = (0..=FFT_SIZE / 2)
        .map(|k| k as f64 * sample_rate / FFT_SIZE as f64)
        .collect();
    let pre = acoustic_spectrum(initial_curve, &linear_freqs)?;
    let post = acoustic_spectrum(final_curve, &linear_freqs)?;
    waveforms_from_spectra(&pre, &post, sample_rate)
}

fn acoustic_spectrum(curve: &autoeq_core::Curve, frequencies: &[f64]) -> Option<Vec<Complex64>> {
    curve.validate("IR waveform acoustic response").ok()?;
    let phase = phase_for_interpolation(curve.phase.as_ref()?);
    let spl = interpolate_to_linear_grid(&curve.freq.to_vec(), &curve.spl.to_vec(), frequencies);
    let phase = interpolate_to_linear_grid(&curve.freq.to_vec(), &phase.to_vec(), frequencies);
    let mut spectrum: Vec<_> = spl
        .iter()
        .zip(phase)
        .map(|(&spl, phase)| Complex64::from_polar(10.0_f64.powf(spl / 20.0), phase.to_radians()))
        .collect();
    if spectrum
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return None;
    }
    // Preserve polarity while imposing real-valued self-conjugate endpoints.
    spectrum[0].im = 0.0;
    spectrum.last_mut()?.im = 0.0;
    Some(spectrum)
}

fn waveforms_from_spectra(
    pre_spectrum: &[Complex64],
    post_spectrum: &[Complex64],
    sample_rate: f64,
) -> Option<(IrWaveform, IrWaveform)> {
    let pre_ir_raw = spectrum_to_impulse_response(pre_spectrum, FFT_SIZE);
    let post_ir_raw = spectrum_to_impulse_response(post_spectrum, FFT_SIZE);
    if pre_ir_raw
        .iter()
        .chain(&post_ir_raw)
        .any(|value| !value.is_finite())
    {
        return None;
    }

    // Normalize both by pre-IR peak
    let pre_peak = pre_ir_raw.iter().map(|&x| x.abs()).fold(0.0_f64, f64::max);

    if pre_peak < 1e-12 {
        return None;
    }
    let scale = 1.0 / pre_peak;

    // Crop
    let crop_samples = ((CROP_MS / 1000.0) * sample_rate) as usize;
    let n_out = FFT_SIZE.min(crop_samples);

    let time_ms: Vec<f64> = (0..n_out)
        .map(|n| n as f64 * 1000.0 / sample_rate)
        .collect();

    let pre_amplitude: Vec<f64> = pre_ir_raw[..n_out].iter().map(|&x| x * scale).collect();
    let post_amplitude: Vec<f64> = post_ir_raw[..n_out].iter().map(|&x| x * scale).collect();

    Some((
        IrWaveform {
            time_ms: time_ms.clone(),
            amplitude: pre_amplitude,
        },
        IrWaveform {
            time_ms,
            amplitude: post_amplitude,
        },
    ))
}

/// Interpolate values from log-spaced measurement points to a linear frequency grid.
///
/// Uses linear interpolation in log-frequency space with boundary extrapolation.
fn interpolate_to_linear_grid(
    meas_freq: &[f64],
    meas_values: &[f64],
    linear_freqs: &[f64],
) -> Vec<f64> {
    let n = meas_freq.len();
    assert!(n >= 2, "measurement must have at least 2 points");

    let log_freq: Vec<f64> = meas_freq.iter().map(|&f| f.max(1e-6).log10()).collect();
    let mut out = Vec::with_capacity(linear_freqs.len());
    let mut cursor = 0usize;

    for &f in linear_freqs {
        // Skip DC (f == 0): extrapolate from first measurement
        if f < meas_freq[0] {
            out.push(meas_values[0]);
            continue;
        }
        if f >= meas_freq[n - 1] {
            out.push(meas_values[n - 1]);
            continue;
        }

        let log_f = f.max(1e-6).log10();
        // Fast monotonic advance when `linear_freqs` is sorted; falls back to
        // binary search if a caller ever passes an unsorted frequency query.
        if log_f < log_freq[cursor] {
            cursor = log_freq
                .partition_point(|&lf| lf <= log_f)
                .saturating_sub(1)
                .min(n - 2);
        } else {
            while cursor + 1 < n - 1 && log_freq[cursor + 1] <= log_f {
                cursor += 1;
            }
        }
        let i0 = cursor;
        let i1 = i0 + 1;
        let t = (log_f - log_freq[i0]) / (log_freq[i1] - log_freq[i0]);
        out.push(meas_values[i0] + t * (meas_values[i1] - meas_values[i0]));
    }
    out
}

/// Convert a one-sided complex spectrum (DC … Nyquist) to a real impulse response
/// via inverse FFT.
fn spectrum_to_impulse_response(one_sided: &[Complex64], fft_size: usize) -> Vec<f64> {
    // Reconstruct the full two-sided spectrum with Hermitian symmetry
    let mut full: Vec<Complex64> = Vec::with_capacity(fft_size);
    full.extend_from_slice(one_sided); // bins 0 … N/2
    // Mirror: bins N/2+1 … N-1 = conjugate of bins N/2-1 … 1
    for k in (1..one_sided.len() - 1).rev() {
        full.push(one_sided[k].conj());
    }

    IR_FFT_PLANNER.with(|planner| {
        let ifft = planner.borrow_mut().plan_fft_inverse(fft_size);
        ifft.process(&mut full);
    });

    let norm = fft_size as f64;
    full.iter().map(|c| c.re / norm).collect()
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    fn flat() -> autoeq_core::Curve {
        autoeq_core::Curve {
            freq: ndarray::array![20.0, 20_000.0],
            spl: ndarray::array![0.0, 0.0],
            phase: Some(ndarray::array![0.0, 0.0]),
            ..Default::default()
        }
    }

    #[test]
    fn waveform_transfer_preserves_gain_delay_polarity_and_energy() {
        let sample_rate = 48_000.0;
        let (pre, post) =
            compute_channel_ir_waveforms_with_transfer(&flat(), sample_rate, |frequencies| {
                Some(
                    frequencies
                        .iter()
                        .map(|frequency| {
                            -0.5 * Complex64::from_polar(
                                1.0,
                                -2.0 * PI * frequency * 17.0 / sample_rate,
                            )
                        })
                        .collect(),
                )
            })
            .unwrap();
        assert!((pre.amplitude[0] - 1.0).abs() < 1e-12);
        for (index, amplitude) in post.amplitude.iter().enumerate() {
            let expected = if index == 17 { -0.5 } else { 0.0 };
            assert!((amplitude - expected).abs() < 1e-12);
        }
        let energy: f64 = post.amplitude.iter().map(|value| value * value).sum();
        assert!((energy - 0.25).abs() < 1e-12);
        assert_eq!(post.time_ms[17], 17.0 * 1000.0 / sample_rate);
    }

    #[test]
    fn waveform_transfer_withholds_missing_or_invalid_evidence() {
        let mut missing = flat();
        missing.phase = None;
        assert!(
            compute_channel_ir_waveforms_with_transfer(&missing, 48_000.0, |_| panic!(
                "missing phase must not be invented"
            ))
            .is_none()
        );
        let mut malformed = flat();
        malformed.phase = Some(ndarray::array![0.0]);
        assert!(
            compute_channel_ir_waveforms_with_transfer(&malformed, 48_000.0, |_| panic!(
                "invalid measurement must not be evaluated"
            ))
            .is_none()
        );
        assert!(
            compute_channel_ir_waveforms_with_transfer(&flat(), f64::NAN, |_| panic!(
                "invalid sample rate"
            ))
            .is_none()
        );
        assert!(compute_channel_ir_waveforms_with_transfer(&flat(), 48_000.0, |_| None).is_none());
        assert!(
            compute_channel_ir_waveforms_with_transfer(&flat(), 48_000.0, |_| Some(vec![
                Complex64::new(1.0, 0.0)
            ]))
            .is_none()
        );
        assert!(
            compute_channel_ir_waveforms_with_transfer(&flat(), 48_000.0, |frequencies| Some(
                vec![Complex64::new(f64::NAN, 0.0); frequencies.len()]
            ))
            .is_none()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acoustic_curve_pair_preserves_gain_and_polarity_multirate() {
        for rate in [44100.0, 48000.0, 96000.0] {
            let initial = autoeq_core::Curve {
                freq: ndarray::array![20.0, 20000.0],
                spl: ndarray::array![80.0, 80.0],
                phase: Some(ndarray::array![0.0, 0.0]),
                ..Default::default()
            };
            for gain_db in [-6.0, 6.0] {
                for polarity in [1.0, -1.0] {
                    // Different grids must not imply different level references.
                    let final_curve = autoeq_core::Curve {
                        freq: ndarray::array![20.0, 1000.0, 20000.0],
                        spl: ndarray::Array1::from_elem(3, 80.0 + gain_db),
                        phase: Some(ndarray::Array1::from_elem(
                            3,
                            if polarity < 0.0 { 180.0 } else { 0.0 },
                        )),
                        ..Default::default()
                    };
                    let (pre, post) =
                        compute_channel_ir_waveforms_from_curves(&initial, &final_curve, rate)
                            .unwrap();
                    let expected = polarity * 10.0_f64.powf(gain_db / 20.0);
                    assert!((pre.amplitude[0] - 1.0).abs() < 1e-12);
                    assert!((post.amplitude[0] - expected).abs() < 1e-12);
                    assert!(post.amplitude[1..].iter().all(|value| value.abs() < 1e-12));
                    assert_eq!(pre.time_ms, post.time_ms);
                }
            }
        }
    }

    #[test]
    fn acoustic_curve_pair_rejects_unavailable_or_invalid_evidence() {
        let initial = autoeq_core::Curve {
            freq: ndarray::array![20.0, 20000.0],
            spl: ndarray::array![80.0, 80.0],
            phase: Some(ndarray::array![0.0, 0.0]),
            ..Default::default()
        };
        let mut invalid = initial.clone();
        invalid.phase = None;
        assert!(compute_channel_ir_waveforms_from_curves(&initial, &invalid, 48000.0).is_none());
        assert!(compute_channel_ir_waveforms_from_curves(&invalid, &initial, 48000.0).is_none());
        invalid.phase = Some(ndarray::array![f64::NAN, 0.0]);
        assert!(compute_channel_ir_waveforms_from_curves(&initial, &invalid, 48000.0).is_none());
        assert!(compute_channel_ir_waveforms_from_curves(&initial, &initial, f64::NAN).is_none());
        invalid = initial.clone();
        invalid.spl.fill(-4000.0);
        assert!(compute_channel_ir_waveforms_from_curves(&invalid, &initial, 48000.0).is_none());
    }
    use ndarray::Array1;
    use std::f64::consts::PI;

    /// Build a synthetic Curve with linear-phase response (pure delay τ).
    fn make_delay_curve(tau_ms: f64, freqs: &[f64]) -> autoeq_core::Curve {
        let tau_s = tau_ms / 1000.0;
        let spl: Vec<f64> = vec![0.0; freqs.len()]; // flat magnitude
        let phase: Vec<f64> = freqs
            .iter()
            .map(|&f| (-2.0 * PI * f * tau_s).to_degrees())
            .collect();
        autoeq_core::Curve {
            freq: Array1::from(freqs.to_vec()),
            spl: Array1::from(spl),
            phase: Some(Array1::from(phase)),
            ..Default::default()
        }
    }

    #[test]
    fn test_pre_ir_peaks_at_delay() {
        // Build a 200-point log-spaced measurement with 0.5 ms pure delay.
        // At 48 kHz with 200 log-spaced points (20–20 kHz), the maximum phase step between
        // consecutive samples is ~123° (at 20 kHz), safely below the 180° unwrap threshold.
        let tau_ms = 0.5;
        let freqs: Vec<f64> = (0..200)
            .map(|i| 20.0 * (1000.0f64).powf(i as f64 / 199.0))
            .collect();
        let curve = make_delay_curve(tau_ms, &freqs);

        let sample_rate = 48000.0;
        let result = compute_channel_ir_waveforms(&curve, &[], None, 0.0, sample_rate);
        assert!(
            result.is_some(),
            "should return Some when phase data present"
        );

        let (pre_ir, _) = result.unwrap();

        // Find peak sample
        let (peak_idx, _) = pre_ir
            .amplitude
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
            .unwrap();

        let peak_ms = pre_ir.time_ms[peak_idx];
        // The peak should be within 1 ms of tau_ms
        assert!(
            (peak_ms - tau_ms).abs() < 1.0,
            "pre-IR peak expected near {tau_ms} ms, got {peak_ms:.2} ms"
        );

        // Amplitude at peak should be 1.0 (normalized)
        assert!(
            (pre_ir.amplitude[peak_idx] - 1.0).abs() < 0.05,
            "pre-IR peak amplitude should be ~1.0, got {}",
            pre_ir.amplitude[peak_idx]
        );
    }

    #[test]
    fn test_pre_ir_preserves_large_already_unwrapped_delay() {
        // A room measurement commonly contains tens of milliseconds of bulk
        // delay.  On a sparse logarithmic grid its already-unwrapped phase can
        // advance by many turns between adjacent points and must not be
        // unwrapped a second time.
        let tau_ms = 90.0;
        let freqs: Vec<f64> = (0..333)
            .map(|i| 20.0 * (1000.0f64).powf(i as f64 / 332.0))
            .collect();
        let curve = make_delay_curve(tau_ms, &freqs);

        let (pre_ir, _) = compute_channel_ir_waveforms(&curve, &[], None, 0.0, 48_000.0).unwrap();
        let (peak_idx, _) = pre_ir
            .amplitude
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
            .unwrap();
        let peak_ms = pre_ir.time_ms[peak_idx];

        assert!(
            (peak_ms - tau_ms).abs() < 1.0,
            "pre-IR peak expected near {tau_ms} ms, got {peak_ms:.2} ms"
        );
    }

    #[test]
    fn test_post_ir_peak_matches_pre_when_no_correction() {
        // With identity biquad list and zero delay, post-IR peak should match pre-IR peak.
        // Use 0.5 ms delay so phase steps stay below the 180° unwrap threshold.
        let tau_ms = 0.5;
        let freqs: Vec<f64> = (0..200)
            .map(|i| 20.0 * (1000.0f64).powf(i as f64 / 199.0))
            .collect();
        let curve = make_delay_curve(tau_ms, &freqs);

        let sample_rate = 48000.0;
        let (pre_ir, post_ir) =
            compute_channel_ir_waveforms(&curve, &[], None, 0.0, sample_rate).unwrap();

        let find_peak_idx = |ir: &IrWaveform| {
            ir.amplitude
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };

        let pre_peak_idx = find_peak_idx(&pre_ir);
        let post_peak_idx = find_peak_idx(&post_ir);

        assert_eq!(
            pre_peak_idx, post_peak_idx,
            "pre and post IR peaks should coincide with identity correction"
        );
    }

    #[test]
    fn test_returns_none_without_phase() {
        let freqs: Vec<f64> = (0..200)
            .map(|i| 20.0 * (1000.0f64).powf(i as f64 / 199.0))
            .collect();
        let curve = autoeq_core::Curve {
            freq: Array1::from(freqs),
            spl: Array1::zeros(200),
            phase: None, // no phase
            ..Default::default()
        };

        let result = compute_channel_ir_waveforms(&curve, &[], None, 0.0, 48000.0);
        assert!(
            result.is_none(),
            "should return None when phase data absent"
        );
    }
}
