use crate::Curve;
use ndarray::Array1;

/// Interpolate a frequency-dependent envelope in log-frequency space.
pub fn interpolate_boost_envelope(envelope: &[(f64, f64)], freq_hz: f64) -> f64 {
    if envelope.is_empty() {
        return f64::INFINITY;
    }
    if freq_hz <= envelope[0].0 {
        return envelope[0].1;
    }
    let last = envelope.len() - 1;
    if freq_hz >= envelope[last].0 {
        return envelope[last].1;
    }
    for i in 0..last {
        let (f0, db0) = envelope[i];
        let (f1, db1) = envelope[i + 1];
        if freq_hz >= f0 && freq_hz <= f1 {
            let t = (freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
            return db0 + t * (db1 - db0);
        }
    }
    envelope[last].1
}

pub fn maybe_smooth_error(
    freqs: &Array1<f64>,
    error: Array1<f64>,
    smooth: bool,
    smooth_n: usize,
) -> Array1<f64> {
    if !smooth {
        return error;
    }
    let curve = Curve {
        freq: freqs.clone(),
        spl: error,
        phase: None,
        ..Default::default()
    };
    crate::read::smooth_one_over_n_octave(&curve, smooth_n).spl
}

pub fn apply_audibility_deadband(
    freqs: &Array1<f64>,
    error: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
    config: Option<&crate::roomeq::AudibilityDeadbandConfig>,
) -> Array1<f64> {
    let Some(config) = config.filter(|cfg| cfg.enabled) else {
        return error.clone();
    };

    let mut out = error.clone();
    for (idx, value) in out.iter_mut().enumerate() {
        let Some(&freq) = freqs.get(idx) else {
            continue;
        };
        if freq < min_freq || freq > max_freq {
            continue;
        }
        if config.disable_below_schroeder && freq < config.schroeder_hz {
            continue;
        }
        let threshold = audibility_deadband_threshold(freq, config);
        let magnitude = value.abs();
        if magnitude <= threshold {
            *value = 0.0;
        } else {
            *value = value.signum() * (magnitude - threshold);
        }
    }
    out
}

pub fn audibility_deadband_threshold(
    freq: f64,
    config: &crate::roomeq::AudibilityDeadbandConfig,
) -> f64 {
    if freq <= config.bass_mid_hz {
        config.bass_db
    } else if freq >= config.mid_treble_hz {
        config.treble_db
    } else {
        let t = (freq.ln() - config.bass_mid_hz.ln())
            / (config.mid_treble_hz.ln() - config.bass_mid_hz.ln());
        config.mid_db + t * (config.treble_db - config.mid_db)
    }
}

/// Compute second-difference L1 (or Lp) penalty on cascaded magnitude in
/// log-frequency. Returns 0.0 when disabled or under-sampled.
pub fn compute_smoothness_penalty(
    y: &Array1<f64>,
    freqs: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
    cfg: &crate::SmoothnessPenaltyConfig,
) -> f64 {
    if cfg.tv2_weight <= 0.0 || y.len() < 3 || freqs.len() != y.len() {
        return 0.0;
    }

    let mut acc = 0.0_f64;
    let mut active_terms = 0usize;
    for i in 1..(y.len() - 1) {
        let f_c = freqs[i];
        if f_c < min_freq
            || f_c > max_freq
            || f_c <= 0.0
            || freqs[i - 1] <= 0.0
            || freqs[i + 1] <= 0.0
        {
            continue;
        }

        let lf_p = freqs[i + 1].log10();
        let lf_c = f_c.log10();
        let lf_m = freqs[i - 1].log10();
        let dx_fwd = lf_p - lf_c;
        let dx_bwd = lf_c - lf_m;
        if dx_fwd <= 0.0 || dx_bwd <= 0.0 {
            continue;
        }

        let slope_fwd = (y[i + 1] - y[i]) / dx_fwd;
        let slope_bwd = (y[i] - y[i - 1]) / dx_bwd;
        let curvature = (slope_fwd - slope_bwd) / (0.5 * (dx_fwd + dx_bwd));
        let w = match cfg.schroeder_hz {
            Some(fs) if f_c < fs => cfg.modal_weight_scale,
            _ => 1.0,
        };
        let term = if (cfg.exponent - 1.0).abs() < 1e-9 {
            curvature.abs()
        } else if (cfg.exponent - 2.0).abs() < 1e-9 {
            curvature * curvature
        } else {
            curvature.abs().powf(cfg.exponent)
        };
        acc += w * term;
        active_terms += 1;
    }

    if active_terms == 0 {
        0.0
    } else {
        cfg.tv2_weight * acc / active_terms as f64
    }
}

#[cfg(test)]
mod audibility_deadband_tests {

    use crate::optim::misc::apply_audibility_deadband;
    use crate::roomeq::AudibilityDeadbandConfig;
    use ndarray::array;

    #[test]
    fn deadband_zeroes_inaudible_midrange_residuals() {
        let freqs = array![100.0, 1_000.0, 4_000.0];
        let error = array![0.2, 0.5, -1.5];
        let cfg = AudibilityDeadbandConfig {
            bass_db: 0.25,
            mid_db: 0.75,
            treble_db: 1.0,
            disable_below_schroeder: true,
            schroeder_hz: 250.0,
            ..Default::default()
        };

        let out = apply_audibility_deadband(&freqs, &error, 20.0, 20_000.0, Some(&cfg));

        assert_eq!(out[0], 0.2, "below Schroeder is preserved by default");
        assert_eq!(out[1], 0.0, "midrange residual below JND is ignored");
        assert!(out[2] < 0.0 && out[2].abs() < error[2].abs());
    }
}

/// Weighted Euclidean compromise distance from the ideal point.
///
/// Each objective is normalised by the ideal-nadir span before the weighted
/// sum of squares is computed.  This is shared between the NSGA and Bayesian
/// Pareto selection code.
pub fn compromise_distance(
    objectives: &[f64],
    ideal: &[f64],
    nadir: &[f64],
    weights: &[f64],
) -> f64 {
    objectives
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let span = nadir[i] - ideal[i];
            let norm = if span > 0.0 && span.is_finite() {
                (v - ideal[i]) / span
            } else {
                0.0
            };
            weights[i] * norm * norm
        })
        .sum::<f64>()
        .sqrt()
}

/// Runner-up margin and weight-flip radius for a normalized-compromise
/// selection over `objectives` (one vector per candidate).
///
/// The flip radius probes relative per-objective weight perturbations
/// `w_i * (1 ± eps)` on a fixed geometric ladder up to 100% and reports
/// the smallest probed `eps` that changes the winner; `None` means no
/// probed axis perturbation flipped it, not that none exists. Returns
/// `None` when fewer than two finite candidates compete.
pub fn selection_sensitivity(
    objectives: &[Vec<f64>],
    ideal: &[f64],
    nadir: &[f64],
    weights: &[f64],
    selected: usize,
) -> Option<(usize, f64, Option<f64>)> {
    if objectives.len() < 2 || selected >= objectives.len() {
        return None;
    }
    let distances = |weights: &[f64]| -> Vec<f64> {
        objectives
            .iter()
            .map(|values| compromise_distance(values, ideal, nadir, weights))
            .collect()
    };
    let base = distances(weights);
    if base.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let (runner_up, margin) = base
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != selected)
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, distance)| (index, distance - base[selected]))?;
    if margin < 0.0 {
        return None;
    }
    let winner = |weights: &[f64]| -> usize {
        distances(weights)
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(selected, |(index, _)| index)
    };
    let mut flip_radius = None;
    'ladder: for step in 0..=20u32 {
        let eps = 1e-3 * 10f64.powf(f64::from(step) * 3.0 / 20.0);
        for axis in 0..weights.len() {
            for sign in [1.0, -1.0] {
                let mut perturbed = weights.to_vec();
                perturbed[axis] *= 1.0 + sign * eps;
                if perturbed[axis] < 0.0 {
                    continue;
                }
                if winner(&perturbed) != selected {
                    flip_radius = Some(eps);
                    break 'ladder;
                }
            }
        }
    }
    Some((runner_up, margin, flip_radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn sensitivity_reports_margin_and_flip_radius() {
        // Winner is better on objective 0, runner-up on objective 1:
        // a modest weight shift toward objective 1 must flip the winner.
        let objectives = vec![vec![0.0, 10.0], vec![4.0, 4.0], vec![10.0, 0.0]];
        let ideal = [0.0, 0.0];
        let nadir = [10.0, 10.0];
        let weights = [0.6, 0.4];
        let distances: Vec<f64> = objectives
            .iter()
            .map(|o| compromise_distance(o, &ideal, &nadir, &weights))
            .collect();
        let selected = distances
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        let (runner_up, margin, flip) =
            selection_sensitivity(&objectives, &ideal, &nadir, &weights, selected)
                .expect("three competing candidates");
        assert_ne!(runner_up, selected);
        assert!(margin >= 0.0 && margin.is_finite());
        let flip = flip.expect("a probed weight shift flips this front");
        assert!((0.0..=1.0).contains(&flip));

        // A strictly dominating winner never flips within the ladder.
        let objectives = vec![vec![0.0, 0.0], vec![5.0, 5.0], vec![9.0, 9.0]];
        let (_, _, flip) = selection_sensitivity(&objectives, &ideal, &nadir, &weights, 0)
            .expect("dominating winner still reports sensitivity");
        assert_eq!(flip, None);
        assert!(selection_sensitivity(&objectives[..1], &ideal, &nadir, &weights, 0).is_none());
    }

    #[test]
    fn interpolate_boost_envelope_empty() {
        assert_eq!(interpolate_boost_envelope(&[], 100.0), f64::INFINITY);
    }

    #[test]
    fn interpolate_boost_envelope_clamping() {
        let env = vec![(100.0, 5.0), (1000.0, 10.0)];
        assert_eq!(interpolate_boost_envelope(&env, 50.0), 5.0);
        assert_eq!(interpolate_boost_envelope(&env, 2000.0), 10.0);
    }

    #[test]
    fn interpolate_boost_envelope_interpolation() {
        let env = vec![(100.0, 0.0), (1000.0, 10.0)];
        let val = interpolate_boost_envelope(&env, 316.2277660168379);
        assert!((val - 5.0).abs() < 1e-9);
    }

    #[test]
    fn maybe_smooth_error_noop_when_disabled() {
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let error = Array1::from_vec(vec![1.0, 2.0]);
        let out = maybe_smooth_error(&freqs, error.clone(), false, 1);
        assert_eq!(out.to_vec(), error.to_vec());
    }

    #[test]
    fn maybe_smooth_error_smooths_when_enabled() {
        let freqs = Array1::from_vec(vec![100.0, 150.0, 200.0]);
        let error = Array1::from_vec(vec![0.0, 10.0, 0.0]);
        let out = maybe_smooth_error(&freqs, error.clone(), true, 1);
        assert_eq!(out.len(), error.len());
        assert!(out[1] < error[1]);
        assert!(out[1] > 0.0);
    }
}
