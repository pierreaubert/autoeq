use super::consts::ROOM_EQ_RESAMPLE_SMOOTHING_BANDS_PER_OCTAVE;
use super::consts::significant_extrema;
use super::helpers::clipped_hybrid_frequency_grid;
use super::helpers::reconstruct_resampled_phase;
use anyhow::{Result, anyhow};
use autoeq_measurements::read::{interpolate_log_space, smooth_one_over_n_octave};
use ndarray::Array1;
use roomeq_model::Curve;

pub(super) fn cap_measurement_curve(curve: Curve, frequency_samples: usize) -> Curve {
    if frequency_samples == 0
        || curve.freq.len() <= frequency_samples
        || curve
            .freq
            .last()
            .is_some_and(|&frequency| frequency <= 500.0)
    {
        return curve;
    }

    let Some(base_grid) = clipped_hybrid_frequency_grid(&curve, frequency_samples) else {
        return curve;
    };
    // Preserve significant narrow extrema that fall between hybrid-grid bins.
    let preserved = significant_extrema(&curve);
    let mut frequencies = base_grid.to_vec();
    // Phase-critical bass summation needs every measured bin, including bins
    // which are not extrema in either individual sub's magnitude response.
    frequencies.extend(
        curve
            .freq
            .iter()
            .copied()
            .filter(|&frequency| frequency <= 500.0),
    );
    for (frequency, _, _) in &preserved {
        let already_close = frequencies
            .iter()
            .any(|&existing| (existing - *frequency).abs() <= f64::EPSILON * 8.0);
        if !already_close {
            frequencies.push(*frequency);
        }
    }
    frequencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    frequencies.dedup_by(|a, b| (*a - *b).abs() < 1e-8);
    let frequency_grid = Array1::from_vec(frequencies);
    let resampled = interpolate_log_space(&frequency_grid, &curve);
    let mut smoothed =
        smooth_one_over_n_octave(&resampled, ROOM_EQ_RESAMPLE_SMOOTHING_BANDS_PER_OCTAVE);
    // Smoothing dilutes single-bin extrema back toward the local mean; restore
    // the measured peak/null values so loading does not erase them.
    for (frequency, spl, is_max) in &preserved {
        if let Some(index) = smoothed
            .freq
            .iter()
            .position(|&candidate| candidate == *frequency)
        {
            if *is_max {
                if smoothed.spl[index] < *spl {
                    smoothed.spl[index] = *spl;
                }
            } else if smoothed.spl[index] > *spl {
                smoothed.spl[index] = *spl;
            }
        }
    }
    reconstruct_resampled_phase(&curve, &mut smoothed);
    for (index, &frequency) in smoothed.freq.iter().enumerate() {
        if frequency <= 500.0 {
            smoothed.spl[index] = resampled.spl[index];
            if let (Some(phase), Some(original)) =
                (smoothed.phase.as_mut(), resampled.phase.as_ref())
            {
                phase[index] = original[index];
            }
        }
    }
    // Bass bins above were restored from the unsmoothed source. Retain the
    // actual half-octave smoothing floor only in the remaining upper band.
    let upper_widths: Vec<_> = resampled
        .freq
        .iter()
        .copied()
        .filter(|frequency| *frequency > 500.0)
        .map(|frequency| {
            (
                frequency,
                1.0 / ROOM_EQ_RESAMPLE_SMOOTHING_BANDS_PER_OCTAVE as f64,
            )
        })
        .collect();
    let support = resampled.retained_resolution();
    smoothed.resolution = Some(if upper_widths.is_empty() {
        support
    } else {
        support.with_smoothing(upper_widths).unwrap_or_else(|| {
            std::sync::Arc::new(autoeq_core::resolution::MeasurementResolution::unsupported())
        })
    });
    smoothed
}

pub(super) fn cap_source_curve(
    curve: Curve,
    frequency_samples: usize,
    valid_band: Option<[f64; 2]>,
) -> Result<Curve> {
    cap_source_curve_bands(
        curve,
        frequency_samples,
        &valid_band.into_iter().collect::<Vec<_>>(),
    )
}

/// Condition a source curve on declared usable segments, preserving internal
/// coverage gaps.
///
/// Each segment is selected and dense-grid conditioned independently, so
/// resampling, smoothing, and extrema selection never cross invalid support.
/// Gap bins are retained from the globally conditioned curve as display
/// samples only; the engine drops them before optimization and scoring.
/// An empty band list conditions the whole grid (legacy behavior).
pub(super) fn cap_source_curve_bands(
    curve: Curve,
    frequency_samples: usize,
    bands: &[[f64; 2]],
) -> Result<Curve> {
    if bands.is_empty() {
        return Ok(cap_measurement_curve(curve, frequency_samples));
    }
    if bands.len() == 1 {
        let [low, high] = bands[0];
        if curve.freq.first().is_some_and(|&f| f >= low)
            && curve.freq.last().is_some_and(|&f| f <= high)
        {
            let selected = curve.select_frequency_band([low, high])?;
            let mut single = cap_measurement_curve(selected, frequency_samples);
            single.min_phase = None;
            single.excess_phase = None;
            single.excess_delay_ms = None;
            single.resolution = Some(single.retained_resolution());
            single.validate("band-isolated conditioned measurement")?;
            return Ok(single);
        }
    }
    // Condition usable evidence independently. Smoothing, extrema selection,
    // and minimum-phase reconstruction must not see excluded samples.
    let mut usable_segments = Vec::with_capacity(bands.len());
    for band in bands {
        let selected = curve.select_frequency_band(*band)?;
        usable_segments.push(cap_measurement_curve(selected, frequency_samples));
    }
    if usable_segments.len() == 1 {
        let [low, high] = bands[0];
        return merge_conditioned_segments(curve, frequency_samples, usable_segments, |f| {
            *f < low || *f > high
        });
    }
    let is_gap = |f: &f64| !bands.iter().any(|[low, high]| *f >= *low && *f <= *high);
    merge_conditioned_segments(curve, frequency_samples, usable_segments, is_gap)
}

/// Merge independently conditioned segments with retained gap display samples.
pub(super) fn merge_conditioned_segments(
    curve: Curve,
    frequency_samples: usize,
    usable_segments: Vec<Curve>,
    is_gap: impl Fn(&f64) -> bool,
) -> Result<Curve> {
    let full = cap_measurement_curve(curve, frequency_samples);
    // (segment index or gap, sample index): gap samples come from the
    // globally conditioned curve, segment samples from their independently
    // conditioned segment.
    let mut indices: Vec<(Option<usize>, usize)> = full
        .freq
        .iter()
        .enumerate()
        .filter_map(|(i, f)| is_gap(f).then_some((None, i)))
        .collect();
    for (segment, usable) in usable_segments.iter().enumerate() {
        indices.extend((0..usable.freq.len()).map(|i| (Some(segment), i)));
    }
    let frequency = |(segment, i): &(Option<usize>, usize)| match segment {
        Some(segment) => usable_segments[*segment].freq[*i],
        None => full.freq[*i],
    };
    indices.sort_by(|a, b| frequency(a).total_cmp(&frequency(b)));
    let at = |(segment, i): &(Option<usize>, usize), values: &[&Array1<f64>]| match segment {
        Some(segment) => values[*segment + 1][*i],
        None => values[0][*i],
    };
    let merge = |outer: &Array1<f64>, inners: &[&Array1<f64>]| {
        let values: Vec<&Array1<f64>> = std::iter::once(outer)
            .chain(inners.iter().copied())
            .collect();
        Array1::from_iter(indices.iter().map(|key| at(key, &values)))
    };
    let merge_optional = |outer: Option<&Array1<f64>>,
                          inners: Vec<Option<&Array1<f64>>>|
     -> Result<Option<Array1<f64>>> {
        match (outer, inners.iter().all(|inner| inner.is_none())) {
            (Some(outer), false) => {
                let inners: Option<Vec<&Array1<f64>>> = inners.into_iter().collect();
                match inners {
                    Some(inners) => Ok(Some(merge(outer, &inners))),
                    None => Err(anyhow!(
                        "measurement conditioning changed optional sample metadata availability"
                    )),
                }
            }
            (None, true) => Ok(None),
            _ => Err(anyhow!(
                "measurement conditioning changed optional sample metadata availability"
            )),
        }
    };
    let inners: Vec<&Curve> = usable_segments.iter().collect();
    let spl: Vec<&Array1<f64>> = inners.iter().map(|curve| &curve.spl).collect();
    let result = Curve {
        freq: merge(
            &full.freq,
            &inners.iter().map(|curve| &curve.freq).collect::<Vec<_>>(),
        ),
        spl: merge(&full.spl, &spl),
        phase: merge_optional(
            full.phase.as_ref(),
            inners.iter().map(|curve| curve.phase.as_ref()).collect(),
        )?,
        coherence: merge_optional(
            full.coherence.as_ref(),
            inners
                .iter()
                .map(|curve| curve.coherence.as_ref())
                .collect(),
        )?,
        noise_floor_db: merge_optional(
            full.noise_floor_db.as_ref(),
            inners
                .iter()
                .map(|curve| curve.noise_floor_db.as_ref())
                .collect(),
        )?,
        thd_db: merge_optional(
            full.thd_db.as_ref(),
            inners.iter().map(|curve| curve.thd_db.as_ref()).collect(),
        )?,
        compression_db: merge_optional(
            full.compression_db.as_ref(),
            inners
                .iter()
                .map(|curve| curve.compression_db.as_ref())
                .collect(),
        )?,
        // No global phase decomposition is valid for this piecewise view.
        min_phase: None,
        excess_phase: None,
        excess_delay_ms: None,
        resolution: Some(full.retained_resolution()),
    };
    result.validate("band-isolated conditioned measurement")?;
    Ok(result)
}
