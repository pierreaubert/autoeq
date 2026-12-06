
use super::error::assess_per_driver_phase_target;
use super::helpers::band_weight;
use super::helpers::fir_null_mask;
use super::helpers::sum;
use super::types::PerDriverFir;
use crate::Curve;
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::{OptimizerConfig, ProcessingMode};
use rustfft::FftPlanner;

#[derive(Debug)]
pub(super) struct MagnitudeBasis {
    pub(super) width_octaves: f64,
    pub(super) coefficients: Vec<(f64, f64)>,
}

impl MagnitudeBasis {
    pub(super) fn at(&self, frequency: f64) -> f64 {
        if frequency <= 0.0 {
            return 0.0;
        }
        let logarithm = frequency.log2();
        let right = self
            .coefficients
            .partition_point(|(center, _)| *center <= logarithm);
        // At most two lattice neighbours overlap; omitted stopband kernels
        // contribute zero and must not stretch the neighbouring supports.
        self.coefficients[right.saturating_sub(1)..(right + 1).min(self.coefficients.len())]
            .iter()
            .map(|&(center, gain)| {
                let distance = (logarithm - center) / self.width_octaves;
                if distance.abs() < 1.0 {
                    gain * 0.5 * (1.0 + (std::f64::consts::PI * distance).cos())
                } else {
                    0.0
                }
            })
            .sum()
    }
}

pub(super) fn magnitude_basis(
    branch: &Curve,
    measurement: &Curve,
    baseline: &Curve,
    target: &Curve,
    protected: &[bool],
    config: &OptimizerConfig,
    boost: f64,
) -> Result<MagnitudeBasis, String> {
    let support = autoeq_core::resolution::MeasurementResolution::combine([
        branch.retained_resolution(),
        measurement.retained_resolution(),
        baseline.retained_resolution(),
    ])
    .ok_or("per-driver FIR has no measurement resolution support")?;
    let [source_low, source_high] = support
        .support_band_hz()
        .ok_or("per-driver FIR has no common measurement resolution support")?;
    let [requested_low, requested_high] = config.active_correction_band();
    let low = requested_low.max(source_low);
    let high = requested_high.min(source_high);
    if low >= high {
        return Err("per-driver FIR band has no common measurement resolution support".into());
    }
    // A common width avoids narrowing transitions between variable-width
    // kernels. Query original knots, including those absent from a derived grid.
    let width = support
        .max_width_octaves([low, high])
        .ok_or("per-driver FIR band has no finite measurement resolution warrant")?
        .max(1.0 / config.smooth_n.max(1) as f64);
    let mut basis = MagnitudeBasis {
        width_octaves: width,
        coefficients: Vec::new(),
    };
    let mut center = low.log2() + width;
    // Full support is twice the FWHM. Never shrink a kernel at band boundaries.
    while center + width <= high.log2() {
        let mut weighted_sum = 0.0;
        let mut weight_sum = 0.0;
        let mut cap = boost;
        let mut stopband = false;
        let frequencies = target
            .freq
            .as_slice()
            .ok_or("per-driver FIR needs a contiguous frequency grid")?;
        let first =
            frequencies.partition_point(|frequency| *frequency <= 2.0_f64.powf(center - width));
        let last =
            frequencies.partition_point(|frequency| *frequency < 2.0_f64.powf(center + width));
        for (i, &frequency) in frequencies.iter().enumerate().take(last).skip(first) {
            let distance = (frequency.log2() - center) / width;
            if distance.abs() >= 1.0 {
                continue;
            }
            let weight = 0.5 * (1.0 + (std::f64::consts::PI * distance).cos());
            // Log-frequency quadrature prevents denser display regions from
            // receiving more authority. Endpoint cells use one adjacent span.
            let left = if i > 0 && target.freq[i - 1] > 0.0 {
                (frequency / target.freq[i - 1]).ln()
            } else {
                0.0
            };
            let right = if i + 1 < target.freq.len() {
                (target.freq[i + 1] / frequency).ln()
            } else {
                0.0
            };
            let cell = if left > 0.0 && right > 0.0 {
                0.5 * (left + right)
            } else {
                left.max(right)
            };
            weighted_sum += weight * cell * (target.spl[i] - baseline.spl[i]);
            weight_sum += weight * cell;
            let retained_boost = (branch.spl[i] - measurement.spl[i]).max(0.0);
            cap = cap.min(if protected[i] {
                0.0
            } else {
                (boost - retained_boost).max(0.0)
            });
            stopband |= branch.spl[i] < baseline.spl[i] - 30.0;
        }
        if weight_sum > 0.0 && !stopband {
            // The existing 12 dB cut bound applies to the whole partition.
            let gain = (weighted_sum / weight_sum).clamp(-12.0, cap);
            basis.coefficients.push((center, gain));
        }
        center += width;
    }
    Ok(basis)
}

/// Real, centered Hann-windowed FIR, with inverse FFT normalization 1/N.
/// Phase is interpolated on log Hz; analytic magnitude is sampled directly.
/// DC/Nyquist remain real.
fn realize(
    freq: &Array1<f64>,
    phase: &[f64],
    magnitude: Option<&MagnitudeBasis>,
    strength: f64,
    taps: usize,
    fs: f64,
) -> Vec<f64> {
    let n = (taps * 4).max(65536).next_power_of_two();
    let mut spectrum = vec![Complex64::new(1.0, 0.0); n];
    for k in 1..n / 2 {
        let f = k as f64 * fs / n as f64;
        let (mut left, mut right) = (0, freq.len());
        while left < right {
            let middle = (left + right) / 2;
            if freq[middle] < f {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        let j = left;
        let angle = if j == 0 || j == freq.len() {
            0.0
        } else {
            let t = (f / freq[j - 1]).ln() / (freq[j] / freq[j - 1]).ln();
            phase[j - 1] + t * (phase[j] - phase[j - 1])
        };
        let gain = magnitude.map_or(0.0, |basis| strength * basis.at(f));
        spectrum[k] = Complex64::from_polar(10.0_f64.powf(gain / 20.0), angle.to_radians());
        spectrum[n - k] = spectrum[k].conj();
    }
    FftPlanner::<f64>::new()
        .plan_fft_inverse(n)
        .process(&mut spectrum);
    let center = taps / 2;
    (0..taps)
        .map(|i| {
            let window = 0.5
                + 0.5 * (std::f64::consts::PI * (i as f64 - center as f64) / center as f64).cos();
            spectrum[(n + i - center) % n].re / n as f64 * window
        })
        .collect()
}

/// Design bounded FIRs jointly for phase-referenced physical branches.
///
/// `branches` include retained gain/delay/crossover/IIR and common DSP, on an
/// identical grid; `measurements` are their unfiltered calibrated captures.
/// Mixed phase retains phase-only semantics. A delayed identity is an explicit
/// safe fallback when no finite candidate improves the protected objective.
/// Explicit excess-phase requests require a supported numerical assessment
/// for every raw capture. Callers must separately authorize source timing,
/// target policy, and measurement provenance before deploying the result.
///
/// # Errors
/// Returns an error for invalid inputs or an unsupported excess-phase assessment.
pub fn generate_per_driver_firs(
    branches: &[Curve],
    measurements: &[Curve],
    target: &Curve,
    config: &OptimizerConfig,
    fs: f64,
) -> Result<PerDriverFir, String> {
    let [active_min_freq, active_max_freq] = config.active_correction_band();
    let fir = config.fir.clone().unwrap_or_default();
    if branches.is_empty() || branches.len() != measurements.len() || !fs.is_finite() || fs <= 0.0 {
        return Err("invalid per-driver FIR inputs".into());
    }
    target
        .validate("per-driver FIR target")
        .map_err(|e| e.to_string())?;
    for c in branches.iter().chain(measurements) {
        c.validate("per-driver FIR branch")
            .map_err(|e| e.to_string())?;
        if c.freq != target.freq {
            return Err("per-driver FIR grids must match".into());
        }
        if c.phase.is_none() {
            return Err("per-driver FIR coherent design requires measured branch phase".into());
        }
    }
    if !active_min_freq.is_finite()
        || !active_max_freq.is_finite()
        || active_min_freq <= 0.0
        || active_max_freq <= active_min_freq
        || active_max_freq >= fs / 2.0
    {
        return Err("invalid per-driver FIR correction band".into());
    }
    let phase_only = config.processing_mode == ProcessingMode::MixedPhase;
    let mp = config.mixed_phase.as_ref();
    let taps = if phase_only {
        ((mp.map_or(10.0, |c| c.max_fir_length_ms) * fs / 1000.0).round() as usize).max(31) | 1
    } else {
        fir.taps
    };
    if !(31..=131072).contains(&taps) {
        return Err("per-driver FIR taps must be 31..=131072".into());
    }
    let minimum_phase = !phase_only && fir.phase.eq_ignore_ascii_case("minimum");
    let latency = if minimum_phase { 0 } else { taps / 2 };
    let mut identity = vec![0.0; taps];
    identity[latency] = 1.0;
    let mut best = vec![identity; branches.len()];
    let baseline = sum(branches, &best, fs);
    let masks: Vec<_> = measurements.iter().map(fir_null_mask).collect();
    let combined_mask = fir_null_mask(&baseline);
    let protected_bins = masks.iter().flatten().filter(|&&v| v).count();
    let score = |c: &Curve| {
        let mut error = 0.0;
        let mut weight = 0.0;
        for (i, &masked) in combined_mask[..c.freq.len()].iter().enumerate().skip(1) {
            if !masked && (active_min_freq..=active_max_freq).contains(&c.freq[i]) {
                let w = (c.freq[i] / c.freq[i - 1]).ln();
                error += w * (c.spl[i] - target.spl[i]).powi(2);
                weight += w;
            }
        }
        (error / weight.max(1e-12)).sqrt()
    };
    let before = score(&baseline);
    let mut best_score = before;
    let mut best_curve = baseline.clone();
    let mut selected_phase_strength = 0.0;
    let boost = fir
        .max_boost_db
        .unwrap_or(config.max_db)
        .min(config.max_db)
        .max(0.0);
    let phase_enabled =
        phase_only || (fir.phase.eq_ignore_ascii_case("kirkeby") && fir.correct_excess_phase);
    let assessment = mp
        .map(|config| config.assessment.clone())
        .unwrap_or_default();
    let phases: Vec<_> = measurements
        .iter()
        .enumerate()
        .map(|(driver, c)| {
            if phase_enabled {
                assess_per_driver_phase_target(
                    c,
                    &assessment,
                    [active_min_freq, active_max_freq],
                    fs,
                )
                .map_err(|reason| format!("per-driver {driver} excess-phase assessment: {reason}"))
            } else {
                Ok(vec![0.0; c.freq.len()])
            }
        })
        .collect::<Result<_, String>>()?;
    let magnitudes = if phase_only {
        Vec::new()
    } else {
        branches
            .iter()
            .enumerate()
            .map(|(driver, branch)| {
                let protected: Vec<_> = masks[driver]
                    .iter()
                    .zip(&combined_mask)
                    .map(|(individual, combined)| *individual || *combined)
                    .collect();
                magnitude_basis(
                    branch,
                    &measurements[driver],
                    &baseline,
                    target,
                    &protected,
                    config,
                    boost,
                )
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    // Joint search: every candidate is a complete set, never a collection of
    // independently accepted full-target inverses.
    for phase_strength in [0.0, 0.25, 0.5, 1.0] {
        if !phase_enabled && phase_strength != 0.0 {
            continue;
        }
        for strength in [0.0, 0.25, 0.5, 1.0] {
            if (phase_only && strength != 1.0) || (phase_strength == 0.0 && strength == 0.0) {
                continue;
            }
            let candidate: Vec<_> = branches
                .iter()
                .enumerate()
                .map(|(driver, branch)| {
                    let mut phase = vec![0.0; target.freq.len()];
                    for i in 0..phase.len() {
                        let band = band_weight(target.freq[i], active_min_freq, active_max_freq);
                        if !masks[driver][i] {
                            // The assessment already negates and tapers the excess
                            // phase. Search only bounded strengths of that proposal.
                            phase[i] = phase_strength * band * phases[driver][i];
                        }
                        if branch.spl[i] < baseline.spl[i] - 30.0 {
                            phase[i] = 0.0;
                        }
                    }
                    let magnitude = (!phase_only).then(|| &magnitudes[driver]);
                    if minimum_phase {
                        // Evaluate the analytic basis on the designer's own FFT
                        // bins, rather than optimizing an interpolated dense grid.
                        let n = (taps * 8).next_power_of_two().max(4096);
                        let frequencies: Vec<_> = (1..=n / 2)
                            .map(|index| index as f64 * fs / n as f64)
                            .collect();
                        let db: Vec<_> = frequencies
                            .iter()
                            .map(|&frequency| {
                                magnitude.map_or(0.0, |basis| strength * basis.at(frequency))
                            })
                            .collect();
                        math_audio_iir_fir::generate_fir_from_response(
                            &frequencies,
                            &db,
                            &math_audio_iir_fir::FirDesignConfig {
                                n_taps: taps,
                                sample_rate: fs,
                                phase: crate::fir_design::FirPhase::Minimum,
                                // A symmetric window erases the leading energy
                                // of a causal minimum-phase impulse.
                                window: math_audio_iir_fir::WindowType::Rectangular,
                                ..Default::default()
                            },
                        )
                    } else {
                        realize(&target.freq, &phase, magnitude, strength, taps, fs)
                    }
                })
                .collect();
            let safe = candidate.iter().enumerate().all(|(driver, coefficients)| {
                if coefficients.iter().any(|v| !v.is_finite()) {
                    return false;
                }
                if phase_only || fir.pre_ringing.is_some() {
                    let threshold = if phase_only {
                        mp.map_or(-30.0, |c| c.pre_ringing_threshold_db)
                    } else {
                        fir.pre_ringing.as_ref().unwrap().threshold_db
                    };
                    let peak = coefficients.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                    let pre = coefficients[..latency]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0_f64, f64::max);
                    if pre > peak * 10.0_f64.powf(threshold / 20.0) {
                        return false;
                    }
                }
                let response =
                    crate::response::compute_fir_complex_response(coefficients, &target.freq, fs);
                response.iter().enumerate().all(|(i, h)| {
                    let db = 20.0 * h.norm().max(1e-15).log10();
                    let protected = masks[driver][i] || combined_mask[i];
                    let outside =
                        target.freq[i] < active_min_freq || target.freq[i] > active_max_freq;
                    let retained_boost =
                        (branches[driver].spl[i] - measurements[driver].spl[i]).max(0.0);
                    db <= (if protected {
                        0.1
                    } else {
                        (boost - retained_boost).max(0.0) + 0.1
                    }) && (!phase_only || db.abs() <= 0.5)
                        && (!outside || db.abs() <= 0.5)
                })
            });
            if !safe {
                continue;
            }
            let curve = sum(branches, &candidate, fs);
            let loss = score(&curve);
            if loss.is_finite() && loss + 1e-6 < best_score {
                best = candidate;
                best_score = loss;
                best_curve = curve;
                selected_phase_strength = phase_strength;
            }
        }
    }
    log::info!(
        "Per-driver FIR: {} outputs, {} taps, {} protected bins, target RMS {:.3} -> {:.3} dB{}",
        branches.len(),
        taps,
        protected_bins,
        before,
        best_score,
        if best_score == before {
            " (delayed identity: no safe improving candidate)"
        } else {
            ""
        }
    );
    Ok(PerDriverFir {
        coefficients: best,
        final_curve: best_curve,
        latency_samples: latency,
        protected_bins,
        before_rms_db: before,
        after_rms_db: best_score,
        selected_phase_strength,
    })
}
