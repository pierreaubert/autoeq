
use super::super::helpers::level_matched_rms_curve_difference_db;
use super::helpers::median;
use roomeq_model::Curve;

/// Complete channel and mode coverage for one strict parity band.
#[derive(Debug)]
pub(in super::super) struct CrossModeBandComparison {
    pub(in super::super) expected_comparisons: usize,
    pub(in super::super) available_comparisons: usize,
    pub(in super::super) unavailable: Vec<String>,
    pub(in super::super) median_rms: f64,
    pub(in super::super) max_rms: f64,
}

impl CrossModeBandComparison {
    pub(in super::super) fn passes(&self, median_limit: f64, max_limit: Option<f64>) -> bool {
        self.expected_comparisons > 0
            && self.available_comparisons == self.expected_comparisons
            && self.unavailable.is_empty()
            && self.median_rms <= median_limit
            && max_limit.is_none_or(|limit| self.max_rms <= limit)
    }
}

pub(in super::super) fn compare_cross_mode_band(
    channel_curves: &[(String, Vec<Option<Curve>>)],
    mode_names: &[&str],
    fmin: f64,
    fmax: f64,
) -> CrossModeBandComparison {
    let mut differences = Vec::new();
    let mut unavailable = Vec::new();
    let mut expected_comparisons = 0;
    if channel_curves.is_empty() || mode_names.len() < 2 {
        unavailable.push("no declared channels or fewer than two modes".to_string());
    }
    for (channel, curves) in channel_curves {
        for first in 0..mode_names.len() {
            for second in (first + 1)..mode_names.len() {
                expected_comparisons += 1;
                let rms = curves
                    .get(first)
                    .and_then(Option::as_ref)
                    .zip(curves.get(second).and_then(Option::as_ref))
                    .and_then(|(first, second)| {
                        level_matched_rms_curve_difference_db(first, second, fmin, fmax)
                    });
                if let Some(rms) = rms {
                    differences.push(rms);
                } else {
                    unavailable.push(format!(
                        "{channel} {} vs {} ({fmin}..{fmax}Hz)",
                        mode_names[first], mode_names[second]
                    ));
                }
            }
        }
    }
    let available_comparisons = differences.len();
    let median_rms = median(differences.clone()).unwrap_or(f64::INFINITY);
    let max_rms = differences
        .into_iter()
        .reduce(f64::max)
        .unwrap_or(f64::INFINITY);
    CrossModeBandComparison {
        expected_comparisons,
        available_comparisons,
        unavailable,
        median_rms,
        max_rms,
    }
}
