use super::helpers::mean_over_log_frequency;
use super::log_frequency_integral::LogFrequencyIntegral;
use super::psychoacoustic_smoothing_config::PsychoacousticSmoothingConfig;
use super::psychoacoustic_smoothing_config::calculate_variable_n;
use super::resolution_magnitude_basis::ResolutionMagnitudeBasis;
use crate::Curve;
use ndarray::Array1;

/// Apply frequency-dependent psychoacoustic smoothing.
pub fn smooth_psychoacoustic(curve: &Curve, config: &PsychoacousticSmoothingConfig) -> Curve {
    let mut spl = Array1::zeros(curve.spl.len());
    let integral = LogFrequencyIntegral::new(&curve.freq, &curve.spl);
    for index in 0..curve.freq.len() {
        let frequency = curve.freq[index].max(1e-12);
        let bands_per_octave = calculate_variable_n(frequency, config);
        let half_window = 2.0_f64.powf(1.0 / (2.0 * bands_per_octave));
        let lower = frequency / half_window;
        let upper = frequency * half_window;
        spl[index] = match &integral {
            Some(integral) => integral.mean(lower, upper),
            None => mean_over_log_frequency(&curve.freq, &curve.spl, lower, upper),
        }
        .unwrap_or(curve.spl[index]);
    }
    Curve {
        freq: curve.freq.clone(),
        spl,
        phase: curve.phase.clone(),
        coherence: curve.coherence.clone(),
        noise_floor_db: curve.noise_floor_db.clone(),
        thd_db: curve.thd_db.clone(),
        compression_db: curve.compression_db.clone(),
        resolution: Some(
            curve
                .retained_resolution()
                .with_smoothing(
                    curve
                        .freq
                        .iter()
                        .copied()
                        .filter(|f| *f > 0.0)
                        .map(|f| (f, 1.0 / calculate_variable_n(f, config)))
                        .collect(),
                )
                .unwrap_or_else(|| {
                    std::sync::Arc::new(crate::resolution::MeasurementResolution::unsupported())
                }),
        ),
        ..Default::default()
    }
}

/// Apply simple 1/N-octave smoothing.
pub fn smooth_one_over_n_octave(curve: &Curve, bands_per_octave: usize) -> Curve {
    let bands_per_octave = bands_per_octave.max(1);
    let half_window = 2.0_f64.powf(1.0 / (2.0 * bands_per_octave as f64));
    let mut spl = Array1::zeros(curve.spl.len());
    let integral = LogFrequencyIntegral::new(&curve.freq, &curve.spl);
    for index in 0..curve.freq.len() {
        let frequency = curve.freq[index].max(1e-12);
        let lower = frequency / half_window;
        let upper = frequency * half_window;
        spl[index] = match &integral {
            Some(integral) => integral.mean(lower, upper),
            None => mean_over_log_frequency(&curve.freq, &curve.spl, lower, upper),
        }
        .unwrap_or(curve.spl[index]);
    }
    Curve {
        freq: curve.freq.clone(),
        spl,
        phase: curve.phase.clone(),
        coherence: curve.coherence.clone(),
        noise_floor_db: curve.noise_floor_db.clone(),
        thd_db: curve.thd_db.clone(),
        compression_db: curve.compression_db.clone(),
        resolution: Some(
            curve
                .retained_resolution()
                .with_smoothing(
                    curve
                        .freq
                        .iter()
                        .copied()
                        .filter(|f| *f > 0.0)
                        .map(|f| (f, 1.0 / bands_per_octave as f64))
                        .collect(),
                )
                .unwrap_or_else(|| {
                    std::sync::Arc::new(crate::resolution::MeasurementResolution::unsupported())
                }),
        ),
        ..Default::default()
    }
}

/// Project correction magnitudes onto full-width retained-support features.
///
/// Returns neutral samples outside complete basis supports, including band
/// boundaries. Original magnitude and phase remain unchanged. This is a design
/// constraint, not a hearing or acquisition assessment.
///
/// # Errors
///
/// Returns the refusal from [`ResolutionMagnitudeBasis::new`].
pub fn smooth_correction_to_resolution(
    source: &Curve,
    correction_db: &Array1<f64>,
    additional_octaves: f64,
    band_hz: [f64; 2],
) -> Result<Array1<f64>, String> {
    Ok(
        ResolutionMagnitudeBasis::new(source, correction_db, additional_octaves, band_hz)?
            .evaluate(&source.freq),
    )
}

/// Apply Gaussian smoothing to a scalar signal.
pub fn smooth_gaussian(signal: &Array1<f64>, sigma: f64) -> Array1<f64> {
    if signal.is_empty() || !sigma.is_finite() || sigma <= 0.0 {
        return signal.clone();
    }
    let max_half = signal.len().saturating_sub(1);
    let half_size = (3.0 * sigma).ceil().min(max_half as f64) as usize;
    let kernel_size = 2 * half_size + 1;
    let mut kernel: Vec<_> = (0..kernel_size)
        .map(|index| {
            let x = index as f64 - half_size as f64;
            (-0.5 * (x / sigma).powi(2)).exp()
        })
        .collect();
    let kernel_sum: f64 = kernel.iter().sum();
    for weight in &mut kernel {
        *weight /= kernel_sum;
    }
    let mut output = Array1::zeros(signal.len());
    for index in 0..signal.len() {
        let mut weighted_sum = 0.0;
        let mut weight_sum = 0.0;
        for (kernel_index, &weight) in kernel.iter().enumerate() {
            let sample_index = index as isize + kernel_index as isize - half_size as isize;
            if (0..signal.len() as isize).contains(&sample_index) {
                weighted_sum += signal[sample_index as usize] * weight;
                weight_sum += weight;
            }
        }
        output[index] = if weight_sum > 0.0 {
            weighted_sum / weight_sum
        } else {
            signal[index]
        };
    }
    output
}
