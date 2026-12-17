//! Hardware-agnostic per-band EQ constraints and parameter quantization.
//!
//! Hardware DSP targets (such as the RME ADI-2 DAC) often enforce asymmetric
//! per-band limits (e.g. different frequency/Q ranges per slot, variable shelf Q,
//! and coarse discrete steps such as 0.5 dB gain / 0.1 Q / piecewise Hz grids).
//! Expressing these limits in `autoeq-core` lets `autoeq-optim` optimize inside
//! the exact feasible region and perform discrete coordinate-descent polishing
//! without coupling the DSP core to any specific device transport.

use crate::PeqModel;
use crate::iir::{Biquad, BiquadFilterType};
use crate::param_utils::{PeqLayout, freq_from_log10, freq_to_log10};

/// Frequency grid quantization rule for a hardware EQ band.
#[derive(Debug, Clone, PartialEq)]
pub enum FreqQuantization {
    /// Continuous (no frequency quantization).
    Continuous,
    /// Piecewise-linear Hz steps: `(upper_bound_hz, step_hz)` sorted ascending.
    ///
    /// Example for RME ADI-2 DAC MIDI wire grid:
    /// `vec![(2_000.0, 1.0), (20_000.0, 10.0)]`
    /// gives 1 Hz resolution up to 2000 Hz and 10 Hz resolution above 2000 Hz.
    PiecewiseLinear(Vec<(f64, f64)>),
}

impl FreqQuantization {
    /// Return the Hz step active at `freq_hz`, or `None` if continuous.
    #[must_use]
    pub fn step_at(&self, freq_hz: f64) -> Option<f64> {
        match self {
            Self::Continuous => None,
            Self::PiecewiseLinear(segments) => {
                for &(upper, step) in segments {
                    if freq_hz <= upper {
                        return Some(step);
                    }
                }
                segments.last().map(|&(_, step)| step)
            }
        }
    }

    /// Snap `freq_hz` to the nearest representable frequency inside `[min_hz, max_hz]`.
    #[must_use]
    pub fn quantize(&self, freq_hz: f64, min_hz: f64, max_hz: f64) -> f64 {
        let clamped = freq_hz.clamp(min_hz, max_hz);
        let Some(step) = self.step_at(clamped) else {
            return clamped;
        };
        if !step.is_finite() || step <= 0.0 {
            return clamped;
        }
        let snapped = (clamped / step).round() * step;
        // Re-check if rounding crossed into a coarser segment above `upper`.
        let final_step = self.step_at(snapped).unwrap_or(step);
        let aligned = if (final_step - step).abs() > 1e-12 {
            (snapped / final_step).round() * final_step
        } else {
            snapped
        };
        aligned.clamp(min_hz, max_hz)
    }

    /// Move `freq_hz` by `delta_steps` discrete grid steps within `[min_hz, max_hz]`.
    #[must_use]
    pub fn step_by(&self, freq_hz: f64, delta_steps: i32, min_hz: f64, max_hz: f64) -> f64 {
        if delta_steps == 0 {
            return self.quantize(freq_hz, min_hz, max_hz);
        }
        let mut cur = self.quantize(freq_hz, min_hz, max_hz);
        let dir = delta_steps.signum() as f64;
        for _ in 0..delta_steps.unsigned_abs() {
            // When moving down from a segment boundary (e.g. 2010 -> 2000 -> 1999),
            // probe slightly below `cur` to pick the lower segment's step size.
            let probe = if dir < 0.0 { cur - 1e-6 } else { cur + 1e-6 };
            let Some(step) = self.step_at(probe) else {
                // Continuous: ~1% step fallback.
                cur = (cur * (1.0 + 0.01 * dir)).clamp(min_hz, max_hz);
                continue;
            };
            let next = self.quantize(cur + dir * step, min_hz, max_hz);
            if (next - cur).abs() < 1e-12 {
                break;
            }
            cur = next;
        }
        cur
    }
}

/// Hardware constraints and quantization for a single EQ band slot.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareBandSpec {
    pub label: String,
    pub allowed_types: Vec<BiquadFilterType>,
    pub freq_min_hz: f64,
    pub freq_max_hz: f64,
    pub freq_quantization: FreqQuantization,
    pub q_min: f64,
    pub q_max: f64,
    pub q_step: Option<f64>,
    pub gain_min_db: f64,
    pub gain_max_db: f64,
    pub gain_step_db: Option<f64>,
    /// When `true`, fixed-topology shelf models (`PkLsHs`, `LsPkHs`, `LsPk`)
    /// allow the optimizer to vary shelf Q freely within `[q_min, q_max]`
    /// instead of pinning Q to `1 / sqrt(2)`.
    pub variable_shelf_q: bool,
}

impl HardwareBandSpec {
    #[must_use]
    pub fn quantize_freq_hz(&self, freq_hz: f64) -> f64 {
        self.freq_quantization
            .quantize(freq_hz, self.freq_min_hz, self.freq_max_hz)
    }

    #[must_use]
    pub fn step_freq_hz(&self, freq_hz: f64, delta_steps: i32) -> f64 {
        self.freq_quantization
            .step_by(freq_hz, delta_steps, self.freq_min_hz, self.freq_max_hz)
    }

    #[must_use]
    pub fn quantize_q(&self, q: f64) -> f64 {
        let clamped = q.clamp(self.q_min, self.q_max);
        match self.q_step {
            Some(step) if step.is_finite() && step > 0.0 => {
                // Round via integer multiples to avoid floating drift (e.g. 0.30000000000000004).
                let inv = (1.0 / step).round();
                let snapped = if (inv * step - 1.0).abs() < 1e-9 {
                    (clamped * inv).round() / inv
                } else {
                    (clamped / step).round() * step
                };
                snapped.clamp(self.q_min, self.q_max)
            }
            _ => clamped,
        }
    }

    #[must_use]
    pub fn quantize_gain_db(&self, gain_db: f64) -> f64 {
        let clamped = gain_db.clamp(self.gain_min_db, self.gain_max_db);
        match self.gain_step_db {
            Some(step) if step.is_finite() && step > 0.0 => {
                let inv = (1.0 / step).round();
                let snapped = if (inv * step - 1.0).abs() < 1e-9 {
                    (clamped * inv).round() / inv
                } else {
                    (clamped / step).round() * step
                };
                snapped.clamp(self.gain_min_db, self.gain_max_db)
            }
            _ => clamped,
        }
    }

    /// Validate a single biquad against this band's hardware limits and grid.
    pub fn validate_biquad(&self, filter: &Biquad) -> Result<(), String> {
        if !self.allowed_types.contains(&filter.filter_type) {
            return Err(format!(
                "{}: filter type {:?} is not supported (allowed: {:?})",
                self.label, filter.filter_type, self.allowed_types
            ));
        }
        if !filter.freq.is_finite()
            || filter.freq < self.freq_min_hz - 1e-6
            || filter.freq > self.freq_max_hz + 1e-6
        {
            return Err(format!(
                "{}: frequency {:.2} Hz outside [{:.1}, {:.1}] Hz",
                self.label, filter.freq, self.freq_min_hz, self.freq_max_hz
            ));
        }
        let q_freq = self.quantize_freq_hz(filter.freq);
        if (filter.freq - q_freq).abs() > 1e-4 {
            return Err(format!(
                "{}: frequency {:.3} Hz is off hardware grid (nearest: {:.1} Hz)",
                self.label, filter.freq, q_freq
            ));
        }
        if !filter.q.is_finite() || filter.q < self.q_min - 1e-6 || filter.q > self.q_max + 1e-6 {
            return Err(format!(
                "{}: Q {:.3} outside [{:.2}, {:.2}]",
                self.label, filter.q, self.q_min, self.q_max
            ));
        }
        let q_snapped = self.quantize_q(filter.q);
        if (filter.q - q_snapped).abs() > 1e-4 {
            return Err(format!(
                "{}: Q {:.4} is off hardware grid (nearest: {:.2})",
                self.label, filter.q, q_snapped
            ));
        }
        let is_pass = matches!(
            filter.filter_type,
            BiquadFilterType::Highpass
                | BiquadFilterType::HighpassVariableQ
                | BiquadFilterType::Lowpass
        );
        if !is_pass {
            if !filter.db_gain.is_finite()
                || filter.db_gain < self.gain_min_db - 1e-6
                || filter.db_gain > self.gain_max_db + 1e-6
            {
                return Err(format!(
                    "{}: gain {:+.2} dB outside [{:+.1}, {:+.1}] dB",
                    self.label, filter.db_gain, self.gain_min_db, self.gain_max_db
                ));
            }
            let g_snapped = self.quantize_gain_db(filter.db_gain);
            if (filter.db_gain - g_snapped).abs() > 1e-4 {
                return Err(format!(
                    "{}: gain {:+.4} dB is off hardware grid (nearest: {:+.2} dB)",
                    self.label, filter.db_gain, g_snapped
                ));
            }
        }
        Ok(())
    }
}

/// Complete ordered hardware EQ profile used by the optimizer and verifier.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareEqProfile {
    pub id: String,
    pub bands: Vec<HardwareBandSpec>,
    pub peq_model: PeqModel,
}

impl HardwareEqProfile {
    /// Quantize a flat optimizer parameter vector `x` onto this profile's discrete hardware grid.
    #[must_use]
    pub fn quantize_x(&self, x: &[f64]) -> Vec<f64> {
        let ppf = self.peq_model.params_per_filter();
        let mut out = x.to_vec();
        let n = self.peq_model.num_filters(x).min(self.bands.len());
        for i in 0..n {
            let mut params = self.peq_model.get_filter_params(x, i);
            let band = &self.bands[i];
            let ftype = self
                .peq_model
                .determine_filter_type(i, n, params.filter_type);
            let freq_hz = band.quantize_freq_hz(freq_from_log10(params.freq));
            params.freq = freq_to_log10(freq_hz);
            params.q = band.quantize_q(params.q);
            params.gain = if matches!(
                ftype,
                BiquadFilterType::Highpass
                    | BiquadFilterType::HighpassVariableQ
                    | BiquadFilterType::Lowpass
            ) {
                0.0
            } else {
                band.quantize_gain_db(params.gain)
            };
            debug_assert_eq!(out.len() / ppf, self.peq_model.num_filters(x));
            self.peq_model.set_filter_params(&mut out, i, &params);
        }
        out
    }

    /// Validate that a flat parameter vector `x` lies exactly on this profile's hardware grid.
    pub fn validate_x(&self, x: &[f64], sample_rate: f64) -> Result<(), String> {
        let n = self.peq_model.num_filters(x);
        if n != self.bands.len() {
            return Err(format!(
                "hardware profile '{}' expects {} filters, got {n}",
                self.id,
                self.bands.len()
            ));
        }
        let peq = crate::x2peq::x2peq(x, sample_rate, self.peq_model);
        let biquads: Vec<Biquad> = peq.into_iter().map(|(_, b)| b).collect();
        self.validate_biquads(&biquads)
    }

    /// Validate a slice of biquads slot-by-slot against this hardware profile.
    pub fn validate_biquads(&self, filters: &[Biquad]) -> Result<(), String> {
        if filters.len() != self.bands.len() {
            return Err(format!(
                "hardware profile '{}' expects {} filters, got {}",
                self.id,
                self.bands.len(),
                filters.len()
            ));
        }
        for (band, filter) in self.bands.iter().zip(filters.iter()) {
            band.validate_biquad(filter)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rme_freq_grid() -> FreqQuantization {
        FreqQuantization::PiecewiseLinear(vec![(2_000.0, 1.0), (20_000.0, 10.0)])
    }

    #[test]
    fn piecewise_freq_quantize_and_step_across_2khz_boundary() {
        let grid = rme_freq_grid();
        assert_eq!(grid.quantize(1999.6, 20.0, 20_000.0), 2_000.0);
        assert_eq!(grid.quantize(2004.0, 20.0, 20_000.0), 2_000.0);
        assert_eq!(grid.quantize(2006.0, 20.0, 20_000.0), 2_010.0);
        assert_eq!(grid.quantize(19_996.0, 20.0, 20_000.0), 20_000.0);

        // Stepping up across 2000 Hz transitions from 1 Hz to 10 Hz steps.
        assert_eq!(grid.step_by(1_999.0, 1, 20.0, 20_000.0), 2_000.0);
        assert_eq!(grid.step_by(2_000.0, 1, 20.0, 20_000.0), 2_010.0);
        // Stepping down across 2000 Hz transitions back to 1 Hz steps.
        assert_eq!(grid.step_by(2_010.0, -1, 20.0, 20_000.0), 2_000.0);
        assert_eq!(grid.step_by(2_000.0, -1, 20.0, 20_000.0), 1_999.0);
    }

    #[test]
    fn band_quantizers_and_validation_enforce_grid_and_bounds() {
        let band = HardwareBandSpec {
            label: "Band 4".into(),
            allowed_types: vec![BiquadFilterType::Peak],
            freq_min_hz: 200.0,
            freq_max_hz: 20_000.0,
            freq_quantization: rme_freq_grid(),
            q_min: 0.5,
            q_max: 5.0,
            q_step: Some(0.1),
            gain_min_db: -12.0,
            gain_max_db: 12.0,
            gain_step_db: Some(0.5),
            variable_shelf_q: false,
        };
        assert_eq!(band.quantize_freq_hz(150.0), 200.0);
        assert_eq!(band.quantize_q(7.3), 5.0);
        assert_eq!(band.quantize_q(1.26), 1.3);
        assert_eq!(band.quantize_gain_db(-3.26), -3.5);
        assert_eq!(band.quantize_gain_db(14.0), 12.0);

        let good = Biquad::new(BiquadFilterType::Peak, 2_450.0, 48_000.0, 1.3, -3.5);
        assert!(band.validate_biquad(&good).is_ok());

        let bad_freq = Biquad::new(BiquadFilterType::Peak, 150.0, 48_000.0, 1.3, -3.5);
        assert!(band.validate_biquad(&bad_freq).is_err());

        let bad_gain = Biquad::new(BiquadFilterType::Peak, 2_450.0, 48_000.0, 1.3, -3.25);
        assert!(band.validate_biquad(&bad_gain).is_err());
    }
}
