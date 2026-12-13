//! SVD subwoofer modal controllability advisor (§5.3.2.4).
//!
//! At modal frequencies $f_m \in [20, 150]\text{ Hz}$, forms the $P \times S$
//! complex sub-to-seat transfer matrix $\mathbf{H}_{\text{sub}}(f_m) \in \mathbb{C}^{P \times S}$
//! across $P$ listening seats and $S$ subwoofers, computes its singular value
//! decomposition $\mathbf{H}_{\text{sub}}(f_m) = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^H$,
//! and checks the modal condition ratio $\sigma_{\min} / \sigma_1$.
//!
//! When $\sigma_{\min} / \sigma_1 < 0.15$, the subwoofer array excites the room's
//! standing-wave modes almost collinearly across seats (for example, symmetric
//! front-left / front-right mirror placement driving identical longitudinal modes
//! while leaving transverse modes uncontrollable), and an asymmetric placement
//! advisory is emitted into `dsp.json` and the Amateur Executive Report before
//! or alongside array optimization.

use crate::Curve;
use crate::analysis::frequency_grid::same_frequency_grid;
use nalgebra::DMatrix;
use roomeq_model::{ModalControllabilityPoint, SubControllabilityReport};

/// Default modal analysis band `[20.0, 150.0]` Hz for subwoofer controllability (§5.3.2.4).
pub const DEFAULT_CONTROLLABILITY_BAND_HZ: [f64; 2] = [20.0, 150.0];

/// Default condition-ratio threshold $\sigma_{\min} / \sigma_1 < 0.15$ flagging collinear subwoofer excitation (§5.3.2.4).
pub const DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD: f64 = 0.15;

/// Compute singular values $(\sigma_1, \dots, \sigma_r)$ ($r = \min(P, S)$, sorted descending)
/// of a $P \times S$ complex transfer matrix $\mathbf{H} \in \mathbb{C}^{P \times S}$ via its
/// exact realified $2P \times 2S$ block representation:
/// $$\widetilde{\mathbf{H}} = \begin{bmatrix} \operatorname{Re}(\mathbf{H}) & -\operatorname{Im}(\mathbf{H}) \\ \operatorname{Im}(\mathbf{H}) & \operatorname{Re}(\mathbf{H}) \end{bmatrix}$$
/// whose singular values equal those of $\mathbf{H}$ with multiplicity 2.
#[must_use]
pub fn complex_matrix_singular_values(re: &DMatrix<f64>, im: &DMatrix<f64>) -> Vec<f64> {
    let p = re.nrows();
    let s = re.ncols();
    let rank = p.min(s);
    if rank == 0 || im.nrows() != p || im.ncols() != s {
        return Vec::new();
    }

    let mut realified = DMatrix::<f64>::zeros(2 * p, 2 * s);
    for r in 0..p {
        for c in 0..s {
            let h_re = re[(r, c)];
            let h_im = im[(r, c)];
            realified[(r, c)] = h_re;
            realified[(r, s + c)] = -h_im;
            realified[(p + r, c)] = h_im;
            realified[(p + r, s + c)] = h_re;
        }
    }

    let svd = realified.svd(false, false);
    let mut doubled: Vec<f64> = svd
        .singular_values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.0))
        .collect();
    doubled.sort_by(|a, b| b.total_cmp(a));

    // Each singular value of H appears twice in sorted `doubled`: take pair means.
    let mut singular_values = Vec::with_capacity(rank);
    for k in 0..rank {
        let idx = 2 * k;
        let val = match (doubled.get(idx), doubled.get(idx + 1)) {
            (Some(&a), Some(&b)) => 0.5 * (a + b),
            (Some(&a), None) => a,
            _ => 0.0,
        };
        singular_values.push(val);
    }
    singular_values
}

/// Analyze modal controllability of a multi-subwoofer transfer matrix (§5.3.2.4).
///
/// `seat_measurements` is indexed `[sub_idx][seat_idx]`. Returns `None` when
/// fewer than 2 subwoofers or fewer than 2 seats are provided, when phase is
/// missing, or when no samples fall inside `band_hz`.
#[must_use]
pub fn analyze_subwoofer_controllability(
    seat_measurements: &[Vec<Curve>],
    band_hz: [f64; 2],
    collinear_threshold: f64,
) -> Option<SubControllabilityReport> {
    let num_subs = seat_measurements.len();
    if num_subs < 2 || band_hz[1] <= band_hz[0] {
        return None;
    }
    let num_seats = seat_measurements.first()?.len();
    if num_seats < 2 {
        return None;
    }

    let ref_freq = &seat_measurements[0][0].freq;
    if ref_freq.is_empty() {
        return None;
    }
    for sub_seats in seat_measurements {
        if sub_seats.len() != num_seats {
            return None;
        }
        for curve in sub_seats {
            let phase = curve.phase.as_ref()?;
            if phase.len() != ref_freq.len()
                || curve.spl.len() != ref_freq.len()
                || !same_frequency_grid(ref_freq, &curve.freq)
            {
                return None;
            }
        }
    }

    let threshold = if collinear_threshold.is_finite() && collinear_threshold > 0.0 {
        collinear_threshold
    } else {
        DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD
    };

    // Subsample dense grids to ~1.5–2 Hz modal steps in [20, 150] Hz so serialized
    // dsp.json reports remain compact while capturing every axial/tangential mode.
    let mut modal_points = Vec::new();
    let mut flagged_frequencies_hz = Vec::new();
    let mut min_condition_ratio = 1.0_f64;
    let mut worst_modal_freq_hz = band_hz[0];
    let mut last_emitted_hz = f64::NEG_INFINITY;

    let mut h_re = DMatrix::<f64>::zeros(num_seats, num_subs);
    let mut h_im = DMatrix::<f64>::zeros(num_seats, num_subs);

    for (bin, &freq_hz) in ref_freq.iter().enumerate() {
        if freq_hz < band_hz[0] || freq_hz > band_hz[1] || !freq_hz.is_finite() {
            continue;
        }
        if freq_hz - last_emitted_hz < 1.0 && bin + 1 < ref_freq.len() {
            continue;
        }
        last_emitted_hz = freq_hz;

        for (sub_idx, sub_seats) in seat_measurements.iter().enumerate() {
            for (seat_idx, curve) in sub_seats.iter().enumerate() {
                let mag = 10.0_f64.powf(curve.spl[bin] / 20.0);
                let phi = curve.phase.as_ref().expect("checked")[bin].to_radians();
                h_re[(seat_idx, sub_idx)] = mag * phi.cos();
                h_im[(seat_idx, sub_idx)] = mag * phi.sin();
            }
        }

        let sv = complex_matrix_singular_values(&h_re, &h_im);
        let max_singular_value = sv.first().copied().unwrap_or(0.0);
        let min_singular_value = sv.last().copied().unwrap_or(0.0);
        let condition_ratio = if max_singular_value > 1e-18 {
            (min_singular_value / max_singular_value).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if modal_points.is_empty() || condition_ratio < min_condition_ratio {
            min_condition_ratio = condition_ratio;
            worst_modal_freq_hz = freq_hz;
        }
        let collinear_warning = condition_ratio < threshold;
        if collinear_warning {
            flagged_frequencies_hz.push(freq_hz);
        }
        modal_points.push(ModalControllabilityPoint {
            freq_hz,
            max_singular_value,
            min_singular_value,
            condition_ratio,
            collinear_warning,
        });
    }

    if modal_points.is_empty() {
        return None;
    }

    let collinear_excitation_detected = !flagged_frequencies_hz.is_empty();
    let advisory = if collinear_excitation_detected {
        let lo = flagged_frequencies_hz
            .first()
            .copied()
            .unwrap_or(band_hz[0]);
        let hi = flagged_frequencies_hz.last().copied().unwrap_or(band_hz[1]);
        Some(format!(
            "Collinear subwoofer modal excitation detected across {num_seats} seats ({num_subs} subs): \
             minimum SVD condition ratio σ_min/σ_1 = {min_condition_ratio:.3} (< {threshold:.2}) at \
             {worst_modal_freq_hz:.0} Hz (flagged across {lo:.0}–{hi:.0} Hz). Your subwoofers drive \
             nearly identical standing-wave ratios across the listening area (common with symmetric \
             left/right placement), so DSP gain/delay alone cannot independently flatten all seats. \
             Consider asymmetric subwoofer placement (e.g. front-wall quarter-width + rear or opposite \
             side-wall offset) before re-measuring."
        ))
    } else {
        None
    };

    Some(SubControllabilityReport {
        num_seats,
        num_subs,
        min_condition_ratio,
        worst_modal_freq_hz,
        collinear_excitation_detected,
        advisory,
        modal_points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn make_curve(freqs: &[f64], spl: &[f64], phase: &[f64]) -> Curve {
        Curve {
            freq: Array1::from_vec(freqs.to_vec()),
            spl: Array1::from_vec(spl.to_vec()),
            phase: Some(Array1::from_vec(phase.to_vec())),
            ..Default::default()
        }
    }

    #[test]
    fn svd_controllability_flags_collinear_symmetric_subs_and_clears_orthogonal_subs() {
        let freqs = vec![30.0, 45.0, 63.0, 80.0, 110.0, 140.0];
        let n = freqs.len();

        // Case 1: Symmetric collinear sub pair — Sub 2 is a fixed scalar multiple of Sub 1
        // across both seats (`H[:, 1] ≈ 0.95 * H[:, 0]`), so rank(H) ≈ 1 and σ_min/σ_1 << 0.15!
        let sub1_seat0 = make_curve(
            &freqs,
            &[84.0; 6],
            &[10.0, -25.0, -70.0, -110.0, -150.0, 170.0],
        );
        let sub1_seat1 = make_curve(&freqs, &[76.0; 6], &[15.0, -20.0, 105.0, 70.0, 25.0, -10.0]);
        let sub2_seat0 = make_curve(
            &freqs,
            &[83.6; 6],
            &[11.0, -24.0, -69.0, -109.0, -149.0, 171.0],
        );
        let sub2_seat1 = make_curve(&freqs, &[75.6; 6], &[16.0, -19.0, 106.0, 71.0, 26.0, -9.0]);

        let collinear_report = analyze_subwoofer_controllability(
            &[
                vec![sub1_seat0.clone(), sub1_seat1.clone()],
                vec![sub2_seat0, sub2_seat1],
            ],
            DEFAULT_CONTROLLABILITY_BAND_HZ,
            DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD,
        )
        .expect("controllability report");

        assert!(collinear_report.collinear_excitation_detected);
        assert!(
            collinear_report.min_condition_ratio < 0.05,
            "collinear subs should have σ_min/σ_1 < 0.05, got {}",
            collinear_report.min_condition_ratio
        );
        assert_eq!(
            collinear_report
                .modal_points
                .iter()
                .filter(|pt| pt.collinear_warning)
                .count(),
            n
        );
        assert!(
            collinear_report
                .advisory
                .as_deref()
                .is_some_and(|msg| msg.contains("asymmetric subwoofer placement"))
        );

        // Case 2: Asymmetric front/rear sub pair — Sub 1 and Sub 2 have orthogonal modal
        // phase across Seat 0 and Seat 1 (`[+1, +1]` vs `[+1, -1]`, unitary Hadamard -> σ_2/σ_1 = 1.0!).
        let asym_sub1_seat0 = make_curve(&freqs, &[82.0; 6], &[0.0; 6]);
        let asym_sub1_seat1 = make_curve(&freqs, &[82.0; 6], &[0.0; 6]);
        let asym_sub2_seat0 = make_curve(&freqs, &[82.0; 6], &[0.0; 6]);
        let asym_sub2_seat1 = make_curve(&freqs, &[82.0; 6], &[180.0; 6]);

        let orthogonal_report = analyze_subwoofer_controllability(
            &[
                vec![asym_sub1_seat0, asym_sub1_seat1],
                vec![asym_sub2_seat0, asym_sub2_seat1],
            ],
            DEFAULT_CONTROLLABILITY_BAND_HZ,
            DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD,
        )
        .expect("orthogonal controllability report");

        assert!(!orthogonal_report.collinear_excitation_detected);
        assert!(
            (orthogonal_report.min_condition_ratio - 1.0).abs() < 1e-6,
            "Hadamard +/- sub pair should achieve condition ratio 1.0, got {}",
            orthogonal_report.min_condition_ratio
        );
        assert!(orthogonal_report.advisory.is_none());
    }
}
