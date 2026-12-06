use super::helpers::normalized_weights;
use super::helpers::validate_spatial_curves;
use crate::analysis::Curve;
use ndarray::Array1;

/// Compute per-frequency standard deviation across positions (in dB).
///
/// A low std dev at a frequency means the feature is spatially consistent
/// (e.g., a room mode). A high std dev means position-dependent (e.g., comb
/// filtering from reflections arriving at different phase per position).
pub fn spatial_std_dev(curves: &[Curve]) -> Array1<f64> {
    spatial_std_dev_weighted(curves, None)
}

pub fn spatial_std_dev_weighted(curves: &[Curve], weights: Option<&[f64]>) -> Array1<f64> {
    try_spatial_std_dev_weighted(curves, weights).unwrap_or_else(|error| {
        log::warn!("Spatial-deviation aggregation skipped: {error}");
        Array1::zeros(0)
    })
}

pub fn try_spatial_std_dev(curves: &[Curve]) -> crate::analysis::error::Result<Array1<f64>> {
    try_spatial_std_dev_weighted(curves, None)
}

pub fn try_spatial_std_dev_weighted(
    curves: &[Curve],
    weights: Option<&[f64]>,
) -> crate::analysis::error::Result<Array1<f64>> {
    validate_spatial_curves(curves)?;
    if curves.len() == 1 {
        // Single curve: zero variance everywhere
        return Ok(Array1::zeros(curves[0].freq.len()));
    }
    let len = curves[0].freq.len();
    let weights = normalized_weights(curves.len(), weights);

    let mut std_dev = Array1::zeros(len);
    for bin in 0..len {
        let mean: f64 = curves
            .iter()
            .zip(weights.iter())
            .map(|(c, weight)| weight * c.spl[bin])
            .sum();
        let variance: f64 = curves
            .iter()
            .zip(weights.iter())
            .map(|(c, weight)| weight * (c.spl[bin] - mean).powi(2))
            .sum::<f64>();
        let unbiased_denominator = 1.0 - weights.iter().map(|w| w * w).sum::<f64>();
        let denominator_floor = 1.0 / curves.len() as f64;
        std_dev[bin] = (variance / unbiased_denominator.max(denominator_floor)).sqrt();
    }

    Ok(std_dev)
}

/// Compute null-robust per-frequency spatial spread across listening seats in
/// linear cochlear power domain, converted to an equivalent dB spread
/// `10 * log10(1 + std(P) / mean(P))`.
///
/// Unlike dB-domain [`spatial_std_dev`], a deep destructive phase null in one
/// seat (`-20 dB` vs `-45 dB`) contributes near-zero acoustic power and moves
/// the spatial spread by `< 0.1 dB` instead of `> 10 dB`.
pub fn power_domain_spatial_std_dev(curves: &[Curve], weights: Option<&[f64]>) -> Array1<f64> {
    try_power_domain_spatial_std_dev_weighted(curves, weights).unwrap_or_else(|error| {
        log::warn!("Power-domain spatial-deviation aggregation skipped: {error}");
        Array1::zeros(0)
    })
}

pub fn try_power_domain_spatial_std_dev_weighted(
    curves: &[Curve],
    weights: Option<&[f64]>,
) -> crate::analysis::error::Result<Array1<f64>> {
    validate_spatial_curves(curves)?;
    if curves.len() == 1 {
        return Ok(Array1::zeros(curves[0].freq.len()));
    }
    let len = curves[0].freq.len();
    let weights = normalized_weights(curves.len(), weights);
    let unbiased_denominator = (1.0 - weights.iter().map(|w| w * w).sum::<f64>())
        .max(1.0 / curves.len() as f64);

    let mut spread_db = Array1::zeros(len);
    for bin in 0..len {
        // Stabilize linear power by subtracting the bin's maximum SPL.
        let max_spl = curves
            .iter()
            .map(|c| c.spl[bin])
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_spl.is_finite() {
            spread_db[bin] = 0.0;
            continue;
        }
        let mut mean_p = 0.0_f64;
        for (c, &w) in curves.iter().zip(weights.iter()) {
            let delta = (c.spl[bin] - max_spl) / 10.0;
            let p = if delta > -30.0 {
                10.0_f64.powf(delta)
            } else {
                0.0
            };
            mean_p += w * p;
        }
        if mean_p <= 1e-30 {
            spread_db[bin] = 0.0;
            continue;
        }
        let mut var_p = 0.0_f64;
        for (c, &w) in curves.iter().zip(weights.iter()) {
            let delta = (c.spl[bin] - max_spl) / 10.0;
            let p = if delta > -30.0 {
                10.0_f64.powf(delta)
            } else {
                0.0
            };
            let diff = p - mean_p;
            var_p += w * diff * diff;
        }
        let std_p = (var_p / unbiased_denominator).sqrt();
        spread_db[bin] = 10.0 * (1.0 + std_p / mean_p).log10();
    }

    Ok(spread_db)
}

#[cfg(test)]
mod power_spatial_tests {
    use super::*;

    #[test]
    fn power_domain_spatial_std_dev_is_insensitive_to_deep_single_seat_null() {
        let freq = Array1::from_vec(vec![80.0, 160.0, 320.0]);
        let make = |null_db: f64| {
            vec![
                Curve {
                    freq: freq.clone(),
                    spl: Array1::from_vec(vec![80.0, 80.0, 80.0]),
                    ..Default::default()
                },
                Curve {
                    freq: freq.clone(),
                    spl: Array1::from_vec(vec![80.0, 80.0, 80.0]),
                    ..Default::default()
                },
                Curve {
                    freq: freq.clone(),
                    spl: Array1::from_vec(vec![80.0, 80.0 - null_db, 80.0]),
                    ..Default::default()
                },
            ]
        };
        let p20 = power_domain_spatial_std_dev(&make(20.0), None);
        let p45 = power_domain_spatial_std_dev(&make(45.0), None);
        let db20 = spatial_std_dev(&make(20.0));
        let db45 = spatial_std_dev(&make(45.0));

        assert!(
            (p45[1] - p20[1]).abs() < 0.1,
            "power-domain spread should shift < 0.1 dB on -20 -> -45 dB null, got {:.4} dB",
            (p45[1] - p20[1]).abs()
        );
        assert!(
            (db45[1] - db20[1]).abs() > 10.0,
            "sanity: dB-domain std dev swings dramatically ({:.2} dB)",
            (db45[1] - db20[1]).abs()
        );
        // Zero spread where seats match identically.
        assert!(p20[0].abs() < 1e-12 && p20[2].abs() < 1e-12);
    }
}
