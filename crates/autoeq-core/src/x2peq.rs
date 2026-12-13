//! AutoEQ - A library for audio equalization and filter optimization
//!
//! Copyright (C) 2025-2026 Pierre Aubert pierre(at)spinorama(dot)org
//!
//! This program is free software: you can redistribute it and/or modify
//! it under the terms of the GNU General Public License as published by
//! the Free Software Foundation, either version 3 of the License, or
//! (at your option) any later version.
//!
//! This program is distributed in the hope that it will be useful,
//! but WITHOUT ANY WARRANTY; without even the implied warranty of
//! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//! GNU General Public License for more details.
//!
//! You should have received a copy of the GNU General Public License
//! along with this program.  If not, see <https://www.gnu.org/licenses/>.

use crate::PeqModel;
use crate::error::{AutoeqError, Result};
use crate::iir::{Biquad, BiquadFilterType, Peq};
use crate::param_utils::{self, FilterParams};
use ndarray::Array1;

/// Center-frequency ratio (`freq / srate`) above which standard bilinear
/// peaking biquads suffer noticeable Nyquist cramping and should upgrade to
/// [`BiquadFilterType::PeakMatched`] when Nyquist-matched HF filters are enabled.
pub const PEAK_MATCHED_NYQUIST_RATIO: f64 = 0.15;

/// Upgrade a standard [`BiquadFilterType::Peak`] filter to
/// [`BiquadFilterType::PeakMatched`] when `use_peak_matched_hf` is enabled and
/// `freq > PEAK_MATCHED_NYQUIST_RATIO * srate` (non-Free models only).
#[inline]
pub fn resolve_hf_peak_type(
    ftype: BiquadFilterType,
    freq: f64,
    srate: f64,
    peq_model: PeqModel,
    use_peak_matched_hf: bool,
) -> BiquadFilterType {
    if use_peak_matched_hf
        && ftype == BiquadFilterType::Peak
        && !matches!(peq_model, PeqModel::Free | PeqModel::FreePkFree)
        && srate > 0.0
        && freq > PEAK_MATCHED_NYQUIST_RATIO * srate
    {
        BiquadFilterType::PeakMatched
    } else {
        ftype
    }
}

/// Convert parameter vector to Peq structure, optionally upgrading HF peaking
/// filters (`freq > 0.15 * srate`) to [`BiquadFilterType::PeakMatched`].
pub fn x2peq_with_hf_matched(
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    use_peak_matched_hf: bool,
) -> Peq {
    let num_filters = param_utils::num_filters(x, peq_model);
    let mut peq = Vec::with_capacity(num_filters);
    x2peq_into_with_hf_matched(x, srate, peq_model, use_peak_matched_hf, &mut peq);
    peq
}

/// Convert parameter vector into caller-owned PEQ storage, optionally upgrading
/// HF peaking filters (`freq > 0.15 * srate`) to [`BiquadFilterType::PeakMatched`].
pub fn x2peq_into_with_hf_matched(
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    use_peak_matched_hf: bool,
    peq: &mut Peq,
) {
    let num_filters = param_utils::num_filters(x, peq_model);
    peq.clear();
    if peq.capacity() < num_filters {
        peq.reserve(num_filters - peq.capacity());
    }

    for i in 0..num_filters {
        let params = param_utils::get_filter_params(x, i, peq_model);
        let freq = 10f64.powf(params.freq);
        let q = params.q;
        let gain = params.gain;

        let ftype = resolve_hf_peak_type(
            param_utils::determine_filter_type(i, num_filters, peq_model, params.filter_type),
            freq,
            srate,
            peq_model,
            use_peak_matched_hf,
        );

        let filter = Biquad::new(ftype, freq, srate, q, gain);
        peq.push((1.0, filter));
    }
}

/// Convert parameter vector to Peq structure
///
/// # Arguments
/// * `x` - Parameter vector with filter parameters (layout depends on PeqModel)
/// * `srate` - Sample rate in Hz
/// * `peq_model` - PEQ model that defines the filter structure
///
/// # Returns
/// A Peq structure containing the filters
pub fn x2peq(x: &[f64], srate: f64, peq_model: PeqModel) -> Peq {
    let num_filters = param_utils::num_filters(x, peq_model);
    let mut peq = Vec::with_capacity(num_filters);

    x2peq_into(x, srate, peq_model, &mut peq);
    peq
}

/// Convert a parameter vector into caller-owned PEQ storage.
///
/// Once `peq` has enough capacity this function performs no heap allocation,
/// which makes it suitable for population-optimizer worker scratch.
pub fn x2peq_into(x: &[f64], srate: f64, peq_model: PeqModel, peq: &mut Peq) {
    x2peq_into_with_hf_matched(x, srate, peq_model, false, peq);
}

/// Convert Peq structure back to parameter vector
///
/// # Arguments
/// * `peq` - Peq structure containing the filters
/// * `peq_model` - PEQ model that defines the parameter layout
///
/// # Returns
/// Parameter vector with appropriate layout for the PEQ model
pub fn peq2x(peq: &Peq, peq_model: PeqModel) -> Vec<f64> {
    let ppf = param_utils::params_per_filter(peq_model);
    let mut x = Vec::with_capacity(peq.len() * ppf);

    use crate::param_utils::PeqLayout;

    for (_weight, filter) in peq {
        let params = FilterParams {
            filter_type: if ppf == 4 {
                Some(param_utils::encode_filter_type(filter.filter_type))
            } else {
                None
            },
            freq: param_utils::freq_to_log10(filter.freq),
            q: filter.q,
            gain: filter.db_gain,
        };

        peq_model.append_filter_params(&mut x, &params);
    }

    x
}

/// Convert parameter vector to parametric EQ frequency response
///
/// Computes the combined frequency response of all filters specified in the parameter vector.
/// This is a compatibility function that uses x2peq and compute_peq_response internally.
///
/// # Arguments
/// * `freqs` - Frequency points for evaluation (Hz)
/// * `x` - Parameter vector with filter parameters (layout depends on PeqModel)
/// * `srate` - Sample rate in Hz
/// * `peq_model` - PEQ model that defines the filter structure
///
/// # Returns
/// Frequency response in dB SPL at the specified frequency points
pub fn x2spl(freqs: &Array1<f64>, x: &[f64], srate: f64, peq_model: PeqModel) -> Array1<f64> {
    let mut peq = Peq::new();
    let mut response = Array1::zeros(freqs.len());
    let mut filter_scratch = Array1::zeros(freqs.len());
    x2spl_into(
        freqs,
        x,
        srate,
        peq_model,
        &mut peq,
        &mut response,
        &mut filter_scratch,
    );
    response
}

/// Precomputed trigonometric basis for fast biquad magnitude-squared evaluation.
///
/// For each frequency $f_i$ at sample rate $f_s$, stores
/// $\phi_i = \sin^2(\pi f_i / f_s)$ and $\phi_i^2$.
/// Evaluating $K$ cascaded unit-weight biquads then needs zero trig calls and
/// only a single `log10` per frequency bin.
#[derive(Debug, Clone)]
pub struct PrecomputedFreqGrid {
    pub phi: Vec<f64>,
    pub phi2: Vec<f64>,
}

impl PrecomputedFreqGrid {
    /// Precompute $\sin^2(\pi f / f_s)$ and its square for `freqs`.
    pub fn new(freqs: &[f64], srate: f64) -> Self {
        let scale = std::f64::consts::PI / srate;
        let mut phi = Vec::with_capacity(freqs.len());
        let mut phi2 = Vec::with_capacity(freqs.len());
        for &f in freqs {
            let s = (f * scale).sin();
            let p = s * s;
            phi.push(p);
            phi2.push(p * p);
        }
        Self { phi, phi2 }
    }

    pub fn len(&self) -> usize {
        self.phi.len()
    }

    pub fn is_empty(&self) -> bool {
        self.phi.is_empty()
    }
}

/// Exact half-angle magnitude-squared polynomial coefficients
/// `[r_up0, r_up1, r_up2, r_dw0, r_dw1, r_dw2]` for a digital biquad:
/// $|H(e^{j\omega})|^2 = \frac{r_{up0} + r_{up1}\phi + r_{up2}\phi^2}{r_{dw0} + r_{dw1}\phi + r_{dw2}\phi^2}$
/// where $\phi = \sin^2(\omega / 2)$.
#[inline]
pub fn biquad_mag_sq_coeffs(filter: &Biquad) -> [f64; 6] {
    let (a1, a2, b0, b1, b2) = filter.constants();
    let sum_b = b0 + b1 + b2;
    let sum_a = 1.0 + a1 + a2;
    [
        sum_b * sum_b,
        -4.0 * (b0 * b1 + 4.0 * b0 * b2 + b1 * b2),
        16.0 * b0 * b2,
        sum_a * sum_a,
        -4.0 * (a1 + 4.0 * a2 + a1 * a2),
        16.0 * a2,
    ]
}

/// Compute a parameter-vector PEQ response into reusable caller storage using a
/// precomputed `(phi, phi2)` frequency grid.
///
/// Accumulates the cascaded power ratio across all unit-weight filters in a
/// tight SIMD-friendly loop and evaluates a single `log10` per frequency bin.
pub fn x2spl_into_precomputed(
    grid: &PrecomputedFreqGrid,
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    peq: &mut Peq,
    response: &mut Array1<f64>,
) {
    x2spl_into_precomputed_with_hf_matched(grid, x, srate, peq_model, false, peq, response);
}

/// Like [`x2spl_into_precomputed`], with optional Nyquist-matched HF peaking
/// biquads above `0.15 * srate`.
pub fn x2spl_into_precomputed_with_hf_matched(
    grid: &PrecomputedFreqGrid,
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    use_peak_matched_hf: bool,
    peq: &mut Peq,
    response: &mut Array1<f64>,
) {
    assert_eq!(response.len(), grid.len());
    x2peq_into_with_hf_matched(x, srate, peq_model, use_peak_matched_hf, peq);
    if peq.is_empty() {
        response.fill(0.0);
        return;
    }
    let Some(resp) = response.as_slice_mut() else {
        unreachable!("response Array1 must be contiguous");
    };
    resp.fill(1.0);
    let phi = &grid.phi;
    let phi2 = &grid.phi2;
    // Fuse up to 4 biquads per memory pass so `(resp, phi, phi2)` stay in registers
    // and floating-point divisions drop by 4x without risking f64 underflow/overflow.
    for chunk in peq.chunks(4) {
        match chunk.len() {
            4 => {
                let c0 = biquad_mag_sq_coeffs(&chunk[0].1);
                let c1 = biquad_mag_sq_coeffs(&chunk[1].1);
                let c2 = biquad_mag_sq_coeffs(&chunk[2].1);
                let c3 = biquad_mag_sq_coeffs(&chunk[3].1);
                for ((prod, &p), &p2) in resp.iter_mut().zip(phi.iter()).zip(phi2.iter()) {
                    let n0 = c0[0] + c0[1] * p + c0[2] * p2;
                    let d0 = c0[3] + c0[4] * p + c0[5] * p2;
                    let n0 = if n0 < 1e-30 * d0 { 1e-30 * d0 } else { n0 };

                    let n1 = c1[0] + c1[1] * p + c1[2] * p2;
                    let d1 = c1[3] + c1[4] * p + c1[5] * p2;
                    let n1 = if n1 < 1e-30 * d1 { 1e-30 * d1 } else { n1 };

                    let n2 = c2[0] + c2[1] * p + c2[2] * p2;
                    let d2 = c2[3] + c2[4] * p + c2[5] * p2;
                    let n2 = if n2 < 1e-30 * d2 { 1e-30 * d2 } else { n2 };

                    let n3 = c3[0] + c3[1] * p + c3[2] * p2;
                    let d3 = c3[3] + c3[4] * p + c3[5] * p2;
                    let n3 = if n3 < 1e-30 * d3 { 1e-30 * d3 } else { n3 };

                    let ratio = ((n0 * n1) * (n2 * n3)) / ((d0 * d1) * (d2 * d3));
                    *prod *= if ratio < 1e-30 { 1e-30 } else { ratio };
                }
            }
            2 | 3 => {
                let c0 = biquad_mag_sq_coeffs(&chunk[0].1);
                let c1 = biquad_mag_sq_coeffs(&chunk[1].1);
                if chunk.len() == 3 {
                    let c2 = biquad_mag_sq_coeffs(&chunk[2].1);
                    for ((prod, &p), &p2) in resp.iter_mut().zip(phi.iter()).zip(phi2.iter()) {
                        let n0 = c0[0] + c0[1] * p + c0[2] * p2;
                        let d0 = c0[3] + c0[4] * p + c0[5] * p2;
                        let n0 = if n0 < 1e-30 * d0 { 1e-30 * d0 } else { n0 };

                        let n1 = c1[0] + c1[1] * p + c1[2] * p2;
                        let d1 = c1[3] + c1[4] * p + c1[5] * p2;
                        let n1 = if n1 < 1e-30 * d1 { 1e-30 * d1 } else { n1 };

                        let n2 = c2[0] + c2[1] * p + c2[2] * p2;
                        let d2 = c2[3] + c2[4] * p + c2[5] * p2;
                        let n2 = if n2 < 1e-30 * d2 { 1e-30 * d2 } else { n2 };

                        let ratio = (n0 * n1 * n2) / (d0 * d1 * d2);
                        *prod *= if ratio < 1e-30 { 1e-30 } else { ratio };
                    }
                } else {
                    for ((prod, &p), &p2) in resp.iter_mut().zip(phi.iter()).zip(phi2.iter()) {
                        let n0 = c0[0] + c0[1] * p + c0[2] * p2;
                        let d0 = c0[3] + c0[4] * p + c0[5] * p2;
                        let n0 = if n0 < 1e-30 * d0 { 1e-30 * d0 } else { n0 };

                        let n1 = c1[0] + c1[1] * p + c1[2] * p2;
                        let d1 = c1[3] + c1[4] * p + c1[5] * p2;
                        let n1 = if n1 < 1e-30 * d1 { 1e-30 * d1 } else { n1 };

                        let ratio = (n0 * n1) / (d0 * d1);
                        *prod *= if ratio < 1e-30 { 1e-30 } else { ratio };
                    }
                }
            }
            _ => {
                for &(_weight, ref filter) in chunk {
                    let [u0, u1, u2, d0, d1, d2] = biquad_mag_sq_coeffs(filter);
                    for ((prod, &p), &p2) in resp.iter_mut().zip(phi.iter()).zip(phi2.iter()) {
                        let num = u0 + u1 * p + u2 * p2;
                        let den = d0 + d1 * p + d2 * p2;
                        let ratio = num / den;
                        // Branchless-friendly clamp that preserves NaN (since NaN < 1e-30 is false).
                        *prod *= if ratio < 1e-30 { 1e-30 } else { ratio };
                    }
                }
            }
        }
    }
    for v in resp.iter_mut() {
        let db = 10.0 * v.log10();
        if !db.is_nan() {
            *v = db.max(crate::response::MIN_FILTER_RESPONSE_DB);
        } else {
            *v = db;
        }
    }
}

/// Compute a parameter-vector PEQ response into reusable caller storage.
pub fn x2spl_into(
    freqs: &Array1<f64>,
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    peq: &mut Peq,
    response: &mut Array1<f64>,
    filter_scratch: &mut Array1<f64>,
) {
    assert_eq!(response.len(), freqs.len());
    assert_eq!(filter_scratch.len(), freqs.len());
    x2peq_into(x, srate, peq_model, peq);
    response.fill(0.0);
    for (weight, filter) in peq.iter() {
        filter.np_log_result_into(freqs, filter_scratch);
        for (sum, value) in response.iter_mut().zip(filter_scratch.iter()) {
            *sum += *value * *weight;
        }
    }
    for db in response.iter_mut() {
        if !db.is_nan() {
            *db = db.max(crate::response::MIN_FILTER_RESPONSE_DB);
        }
    }
}

/// Checked parameter-to-response entry point for untrusted public inputs.
pub fn try_x2spl(
    freqs: &Array1<f64>,
    x: &[f64],
    sample_rate: f64,
    peq_model: PeqModel,
) -> Result<Array1<f64>> {
    crate::Curve::validate_frequency_grid(freqs, "PEQ parameter response")?;
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("sample rate must be finite and positive, got {sample_rate}"),
        });
    }
    let parameters_per_filter = param_utils::params_per_filter(peq_model);
    if !x.len().is_multiple_of(parameters_per_filter) || x.iter().any(|value| !value.is_finite()) {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "PEQ parameter vector must contain finite complete {parameters_per_filter}-value filters"
            ),
        });
    }

    let response = x2spl(freqs, x, sample_rate, peq_model);
    if response.iter().any(|value| !value.is_finite()) {
        return Err(AutoeqError::InvalidConfiguration {
            message: "PEQ parameters produced a non-finite response".to_string(),
        });
    }
    Ok(response)
}

/// Compute the combined PEQ response from parameter vector
///
/// This is an alias for x2spl, provided for compatibility
pub fn compute_peq_response_from_x(
    freqs: &Array1<f64>,
    x: &[f64],
    sample_rate: f64,
    peq_model: PeqModel,
) -> Array1<f64> {
    x2spl(freqs, x, sample_rate, peq_model)
}

/// Checked alias for [`try_x2spl`].
pub fn try_compute_peq_response_from_x(
    freqs: &Array1<f64>,
    x: &[f64],
    sample_rate: f64,
    peq_model: PeqModel,
) -> Result<Array1<f64>> {
    try_x2spl(freqs, x, sample_rate, peq_model)
}

/// Build a vector of sorted filter rows from optimization parameters
///
/// # Arguments
/// * `x` - Slice of optimization parameters (layout depends on PeqModel)
/// * `peq_model` - PEQ model that defines the filter structure
///
/// # Returns
/// * Vector of FilterRow structs sorted by frequency
///
/// # Details
/// Converts the flat parameter vector into a vector of FilterRow structs,
/// sorts them by frequency, and marks filters according to the PEQ model.
pub fn build_sorted_filters(x: &[f64], peq_model: PeqModel) -> Vec<crate::iir::FilterRow> {
    let num_filters = param_utils::num_filters(x, peq_model);
    let mut rows: Vec<crate::iir::FilterRow> = Vec::with_capacity(num_filters);

    for i in 0..num_filters {
        let params = param_utils::get_filter_params(x, i, peq_model);
        let freq = 10f64.powf(params.freq);
        let q = params.q;
        let gain = params.gain;

        let ftype =
            param_utils::determine_filter_type(i, num_filters, peq_model, params.filter_type);

        rows.push(crate::iir::FilterRow {
            freq,
            q,
            gain,
            kind: ftype.short_name(),
        });
    }

    rows.sort_by(|a, b| {
        a.freq
            .partial_cmp(&b.freq)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // For highpass and lowpass filters, set gain to 0 for display
    for row in &mut rows {
        if row.kind == "HPQ" || row.kind == "LP" || row.kind == "HP" {
            row.gain = 0.0;
        }
    }

    rows
}

/// Print a formatted table of the parametric EQ filters.
///
/// The filters are printed with any non-Peak filters marked according to the PEQ model,
/// with all filters sorted by frequency.
pub fn peq_print_from_x(x: &[f64], srate: f64, peq_model: PeqModel) {
    let peq = x2peq(x, srate, peq_model);
    crate::iir::peq_print(&peq);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PeqModel;
    use ndarray::Array1;

    #[test]
    fn x2spl_empty_is_flat() {
        let freqs = Array1::from_vec(vec![100.0, 1000.0]);
        let x: Vec<f64> = vec![];
        let spl = x2spl(&freqs, &x, 48000.0, PeqModel::Pk);
        assert_eq!(spl.len(), freqs.len());
        assert!(spl.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn x2spl_zero_gain_peak_is_flat() {
        let freqs = Array1::from_vec(vec![1000.0]);
        let x = vec![3.0, 1.0, 0.0]; // log10(1000)=3, Q=1, gain=0
        let spl = x2spl(&freqs, &x, 48000.0, PeqModel::Pk);
        assert!((spl[0] - 0.0).abs() < 1e-6, "got {}", spl[0]);
    }

    #[test]
    fn x2spl_into_matches_and_overwrites_allocating_response() {
        let freqs = Array1::from_vec(vec![100.0, 500.0, 1_000.0, 5_000.0]);
        let x = vec![3.0, 1.5, 6.0, 2.7, 0.8, -3.0];
        let expected = x2spl(&freqs, &x, 48_000.0, PeqModel::Pk);
        let mut peq = Peq::new();
        let mut response = Array1::from_elem(freqs.len(), 99.0);
        let mut filter_scratch = Array1::from_elem(freqs.len(), -99.0);

        x2spl_into(
            &freqs,
            &x,
            48_000.0,
            PeqModel::Pk,
            &mut peq,
            &mut response,
            &mut filter_scratch,
        );

        assert!(
            response
                .iter()
                .zip(expected.iter())
                .all(|(actual, expected)| (actual - expected).abs() < 1e-12)
        );
        response.fill(42.0);
        x2spl_into(
            &freqs,
            &x,
            48_000.0,
            PeqModel::Pk,
            &mut peq,
            &mut response,
            &mut filter_scratch,
        );
        assert!(
            response
                .iter()
                .zip(expected.iter())
                .all(|(actual, expected)| (actual - expected).abs() < 1e-12)
        );
    }

    #[test]
    fn audit_free_notch_response_is_limited_to_minus_40_db() {
        let freqs = Array1::from_vec(vec![1000.0]);
        let x = vec![7.0, 3.0, 1.0, 0.0];
        let spl = x2spl(&freqs, &x, 48_000.0, PeqModel::Free);

        assert!(spl[0].is_finite(), "notch response must be finite");
        assert!(spl[0] >= -40.0, "notch response was {} dB", spl[0]);
    }

    #[test]
    fn checked_x2spl_rejects_invalid_frequency_grids_and_sample_rates() {
        let valid = Array1::from_vec(vec![100.0, 1_000.0]);
        for sample_rate in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                try_x2spl(&valid, &[], sample_rate, PeqModel::Pk),
                Err(AutoeqError::InvalidConfiguration { .. })
            ));
        }

        for invalid in [
            Array1::from_vec(vec![]),
            Array1::from_vec(vec![1_000.0]),
            Array1::from_vec(vec![100.0, f64::NAN]),
            Array1::from_vec(vec![100.0, f64::INFINITY]),
            Array1::from_vec(vec![1_000.0, 100.0]),
        ] {
            assert!(matches!(
                try_x2spl(&invalid, &[], 48_000.0, PeqModel::Pk),
                Err(AutoeqError::InvalidMeasurement { .. })
            ));
        }
    }

    #[test]
    fn checked_x2spl_rejects_incomplete_or_non_finite_parameters() {
        let frequencies = Array1::from_vec(vec![100.0, 1_000.0]);
        for parameters in [vec![3.0, 1.0], vec![3.0, 1.0, f64::NAN]] {
            assert!(matches!(
                try_x2spl(&frequencies, &parameters, 48_000.0, PeqModel::Pk),
                Err(AutoeqError::InvalidConfiguration { .. })
            ));
        }
    }

    #[test]
    fn x2peq_pk_ls_hs_decodes_trailing_tilt_pair() {
        use crate::iir::BiquadFilterType;
        // One peak plus the LS/HS tilt pair.
        let x = vec![
            2.0, 1.0, -3.0, // 100 Hz peak
            2.0, 1.0, 2.0, // LS hinge
            3.5, 1.0, -4.0, // HS hinge
        ];
        let peq = x2peq(&x, 48_000.0, PeqModel::PkLsHs);
        assert_eq!(peq.len(), 3);
        assert_eq!(peq[0].1.filter_type, BiquadFilterType::Peak);
        assert_eq!(peq[1].1.filter_type, BiquadFilterType::Lowshelf);
        assert_eq!(peq[2].1.filter_type, BiquadFilterType::Highshelf);
        assert!((peq[1].1.freq - 100.0).abs() < 1e-9);
        // Roundtrip preserves order, types, and values.
        let back = peq2x(&peq, PeqModel::PkLsHs);
        assert_eq!(back.len(), x.len());
        for (a, b) in back.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-9, "{a} != {b}");
        }
    }

    #[test]
    fn build_sorted_filters_orders_by_frequency() {
        let x = vec![3.0, 1.0, 0.0, 2.0, 1.0, 0.0]; // 1kHz then 100Hz
        let rows = build_sorted_filters(&x, PeqModel::Pk);
        assert_eq!(rows.len(), 2);
        assert!(rows[0].freq < rows[1].freq);
        assert!((rows[0].freq - 100.0).abs() < 1e-9);
        assert!((rows[1].freq - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn build_sorted_filters_hp_gain_zeroed() {
        let x = vec![2.0, 0.5, 0.0, 3.0, 1.0, 0.0]; // HP at 100Hz then peak at 1kHz
        let rows = build_sorted_filters(&x, PeqModel::HpPk);
        let hp_row = rows.iter().find(|r| r.kind == "HPQ").unwrap();
        assert_eq!(hp_row.gain, 0.0);
    }

    #[test]
    fn x2spl_into_precomputed_matches_x2spl_across_models_and_preserves_nan() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 256);
        let srate = 48_000.0;
        let grid = PrecomputedFreqGrid::new(freqs.as_slice().unwrap(), srate);
        let mut peq = Peq::new();
        let mut fast = Array1::zeros(freqs.len());

        let cases = [
            (
                PeqModel::Pk,
                vec![1.8, 3.5, -6.2, 2.4, 1.8, 4.1, 3.2, 5.0, -3.7, 3.9, 1.2, 2.5],
            ),
            (
                PeqModel::PkLsHs,
                vec![2.0, 2.5, -5.0, 2.8, 1.4, 3.0, 2.1, 0.7, 2.5, 3.7, 0.8, -3.5],
            ),
            (
                PeqModel::HpPkLp,
                vec![1.6, 0.707, 0.0, 2.5, 2.0, -4.0, 4.0, 0.707, 0.0],
            ),
            (
                PeqModel::Free,
                vec![
                    0.0, 2.2, 4.0, -7.5, // Peak
                    3.0, 2.0, 0.7, 3.0, // Lowshelf
                    4.0, 3.6, 0.7, -2.5, // Highshelf
                    5.0, 2.9, 6.0, 0.0, // Notch
                ],
            ),
        ];

        for (model, x) in cases {
            let reference = x2spl(&freqs, &x, srate, model);
            x2spl_into_precomputed(&grid, &x, srate, model, &mut peq, &mut fast);
            let max_diff = reference
                .iter()
                .zip(fast.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-10,
                "model {model:?} max diff {max_diff} exceeded 1e-10 dB"
            );
        }

        // Empty filter vector yields 0.0 everywhere.
        x2spl_into_precomputed(&grid, &[], srate, PeqModel::Pk, &mut peq, &mut fast);
        assert!(fast.iter().all(|&v| v == 0.0));

        // Biquad::new sanitizes non-finite Q to 0.01; fast path must match x2spl.
        let nan_q_x = [2.0, f64::NAN, 3.0];
        let reference_nan_q = x2spl(&freqs, &nan_q_x, srate, PeqModel::Pk);
        x2spl_into_precomputed(&grid, &nan_q_x, srate, PeqModel::Pk, &mut peq, &mut fast);
        let max_nan_q_diff = reference_nan_q
            .iter()
            .zip(fast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(fast.iter().all(|v| v.is_finite()));
        assert!(max_nan_q_diff < 1e-10);

        // NaN frequency bins must propagate NaN rather than being masked by ratio floor clamps.
        let nan_freqs = Array1::from_vec(vec![100.0, f64::NAN, 1_000.0]);
        let nan_grid = PrecomputedFreqGrid::new(nan_freqs.as_slice().unwrap(), srate);
        let mut nan_fast = Array1::zeros(nan_freqs.len());
        let valid_x = [2.0, 1.5, -4.0];
        x2spl_into_precomputed(
            &nan_grid,
            &valid_x,
            srate,
            PeqModel::Pk,
            &mut peq,
            &mut nan_fast,
        );
        assert!(nan_fast[0].is_finite());
        assert!(nan_fast[1].is_nan());
        assert!(nan_fast[2].is_finite());
    }

    #[test]
    fn x2peq_hf_matched_upgrades_peaks_above_nyquist_ratio() {
        let srate = 48_000.0;
        // 1 kHz (< 0.15 * 48k = 7.2 kHz) stays Peak; 14 kHz (> 7.2 kHz) becomes PeakMatched.
        let x = [1000.0_f64.log10(), 2.0, 4.0, 14_000.0_f64.log10(), 2.0, 4.0];
        let peq_matched = x2peq_with_hf_matched(&x, srate, PeqModel::Pk, true);
        assert_eq!(peq_matched[0].1.filter_type, BiquadFilterType::Peak);
        assert_eq!(peq_matched[1].1.filter_type, BiquadFilterType::PeakMatched);

        // Matched HF peak preserves symmetric bandwidth near Nyquist (less cramping at 20 kHz).
        let freqs = Array1::from_vec(vec![14_000.0, 20_000.0]);
        let grid = PrecomputedFreqGrid::new(freqs.as_slice().unwrap(), srate);
        let mut peq_buf = Peq::new();
        let mut resp_std = Array1::zeros(2);
        let mut resp_matched = Array1::zeros(2);
        x2spl_into_precomputed_with_hf_matched(
            &grid,
            &x[3..],
            srate,
            PeqModel::Pk,
            false,
            &mut peq_buf,
            &mut resp_std,
        );
        x2spl_into_precomputed_with_hf_matched(
            &grid,
            &x[3..],
            srate,
            PeqModel::Pk,
            true,
            &mut peq_buf,
            &mut resp_matched,
        );
        assert!((resp_matched[0] - 4.0).abs() < 1e-6);
        assert!(
            resp_matched[1] > resp_std[1],
            "PeakMatched should suffer less Nyquist cramping at 20 kHz: matched={} vs std={}",
            resp_matched[1],
            resp_std[1]
        );
    }
}
