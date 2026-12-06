
use super::super::metrics::weighted_mean;
use super::helpers::center;
use super::helpers::curve_max_freq;
use super::helpers::group_delay_ripple_rms_ms;
use super::helpers::sample_log;
use super::types::Sample;
use autoeq_core::Curve;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QualityEvaluationConfig {
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schroeder_hz: Option<f64>,
    /// Freeze the pre measurement's weighted level offset for pre/post scoring.
    /// Explicitly permitted gain shifts the post reference without fitting it.
    pub normalize_level: bool,
}

impl QualityEvaluationConfig {
    pub(super) fn validate(self) -> Result<(), String> {
        if !self.min_freq_hz.is_finite()
            || !self.max_freq_hz.is_finite()
            || self.min_freq_hz <= 0.0
            || self.max_freq_hz <= self.min_freq_hz
        {
            return Err("invalid acoustic quality evaluation band".to_string());
        }
        if self
            .schroeder_hz
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err("invalid Schroeder frequency".to_string());
        }
        Ok(())
    }
}

pub(super) fn aligned_samples(
    pre: &Curve,
    post: &Curve,
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
) -> Result<Vec<Sample>, String> {
    let low = config
        .min_freq_hz
        .max(pre.freq[0])
        .max(post.freq[0])
        .max(target.map_or(0.0, |curve| curve.freq[0]));
    let target_high = target
        .map(curve_max_freq)
        .transpose()?
        .unwrap_or(f64::INFINITY);
    let high = config
        .max_freq_hz
        .min(curve_max_freq(pre)?)
        .min(curve_max_freq(post)?)
        .min(target_high);
    if high <= low {
        return Err("quality curves have no overlap in the evaluation band".to_string());
    }
    // Every supplied grid can carry distinct evidence (e.g. a new native
    // cancellation bin in post). Sampling only the baseline grid can erase it.
    let mut frequencies: Vec<_> = pre
        .freq
        .iter()
        .chain(post.freq.iter())
        .chain(target.into_iter().flat_map(|curve| curve.freq.iter()))
        .copied()
        .filter(|frequency| *frequency >= low && *frequency <= high)
        .collect();
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    let samples: Vec<_> = frequencies
        .into_iter()
        .map(|frequency| Sample {
            frequency,
            pre: sample_log(pre, frequency, &pre.spl),
            post: sample_log(post, frequency, &post.spl),
            target: target.map_or(0.0, |curve| sample_log(curve, frequency, &curve.spl)),
        })
        .collect();
    if samples.len() < 2 {
        return Err("quality evaluation overlap needs at least two bins".to_string());
    }
    Ok(samples)
}

pub(super) fn normalized_seat_spread(
    curves: &[Curve],
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
) -> Result<(f64, f64), String> {
    if curves.len() < 2 {
        return Ok((0.0, 0.0));
    }
    let reference = target.unwrap_or(&curves[0]);
    let low = curves
        .iter()
        .fold(config.min_freq_hz.max(reference.freq[0]), |value, curve| {
            value.max(curve.freq[0])
        });
    let high = curves.iter().try_fold(
        config.max_freq_hz.min(curve_max_freq(reference)?),
        |value, curve| Ok::<_, String>(value.min(curve_max_freq(curve)?)),
    )?;
    let frequencies: Vec<f64> = reference
        .freq
        .iter()
        .copied()
        .filter(|frequency| *frequency >= low && *frequency <= high)
        .collect();
    if frequencies.len() < 2 {
        return Err("seat curves have insufficient shared frequency overlap".to_string());
    }
    let mut seats: Vec<Vec<f64>> = curves
        .iter()
        .map(|curve| {
            frequencies
                .iter()
                .map(|frequency| sample_log(curve, *frequency, &curve.spl))
                .collect()
        })
        .collect();
    if config.normalize_level {
        seats
            .iter_mut()
            .for_each(|values| center(&frequencies, values));
    }
    let spreads: Vec<f64> = (0..frequencies.len())
        .map(|index| {
            let values: Vec<f64> = seats.iter().map(|seat| seat[index]).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            (values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / values.len() as f64)
                .sqrt()
        })
        .collect();
    Ok((
        weighted_mean(&frequencies, &spreads),
        spreads.into_iter().fold(0.0, f64::max),
    ))
}

pub(super) fn induced_group_delay_rms_ms(
    pre: &Curve,
    post: &Curve,
    config: QualityEvaluationConfig,
    bulk_latency_ms: f64,
) -> Result<Option<f64>, String> {
    let (Some(pre_phase), Some(post_phase)) = (&pre.phase, &post.phase) else {
        return Ok(None);
    };
    let low = config.min_freq_hz.max(pre.freq[0]).max(post.freq[0]);
    let high = config
        .max_freq_hz
        .min(curve_max_freq(pre)?)
        .min(curve_max_freq(post)?);
    let frequencies: Vec<f64> = pre
        .freq
        .iter()
        .copied()
        .filter(|frequency| *frequency >= low && *frequency <= high)
        .collect();
    if frequencies.len() < 3 {
        return Ok(None);
    }
    let pre_ripple_ms = group_delay_ripple_rms_ms(pre, pre_phase, &frequencies, 0.0);
    let post_ripple_ms = group_delay_ripple_rms_ms(post, post_phase, &frequencies, bulk_latency_ms);

    // "Induced" group delay is the dispersion added by the correction, not
    // the group-delay shape of the correction filter in isolation. An
    // excess-phase FIR intentionally carries the inverse of the room's delay
    // ripple; scoring that inverse alone rejects the very timing improvement
    // the filter is designed to make. Keep the safety metric one-sided: a
    // correction that reduces existing dispersion induces no regression.
    Ok(pre_ripple_ms
        .zip(post_ripple_ms)
        .map(|(pre, post)| (post - pre).max(0.0)))
}
