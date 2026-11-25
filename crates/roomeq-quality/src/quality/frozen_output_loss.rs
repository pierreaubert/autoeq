//! Output loss on the common frequency support of a frozen playback pair.

// Rust guideline compliant 2026-10-09

use super::{
    Curve, QualityEvaluationConfig, Sample, aligned_samples, validate_pairs, weighted_rms,
};
use serde::Serialize;

/// Log-frequency-weighted loss over the assessed band and its portion up to 200 Hz.
#[derive(Debug, Serialize)]
pub struct OutputLossRms {
    /// RMS over the entire evaluated frequency range.
    pub full_band_db: f64,
    /// Available when at least two evaluated samples are at or below 200 Hz.
    pub bass_db: Option<f64>,
}

/// Fixed-level comparison of a delivered curve with its bypass and optional published target.
#[derive(Debug, Serialize)]
pub struct FrozenOutputLoss {
    /// First and last sampled frequencies on the shared grid.
    pub evaluated_band_hz: [f64; 2],
    /// Sampled bass range when it contains at least two points.
    pub bass_evaluated_band_hz: Option<[f64; 2]>,
    /// Distinct native baseline, delivered and target knots inside their overlap.
    pub sample_count: usize,
    /// Every reduction below bypass counts toward this score.
    pub gross: OutputLossRms,
    /// Reduction left unexplained after crediting corrections toward the target.
    pub target_relative: Option<OutputLossRms>,
    /// Includes dips already present in the bypass measurement.
    pub delivered_target_shortfall_rms_db: Option<f64>,
}

impl Sample {
    fn output_loss(&self, has_target: bool, permitted_gain_db: f64) -> f64 {
        // A cut that moves the delivered response closer to the target is correction.
        if has_target && (self.post - self.target).abs() <= (self.pre - self.target).abs() {
            return 0.0;
        }
        let reference = if has_target {
            self.pre.min(self.target)
        } else {
            self.pre
        };
        (reference + permitted_gain_db - self.post).max(0.0)
    }
}

pub(super) fn output_losses(samples: &[Sample], has_target: bool, gain_db: f64) -> Vec<f64> {
    samples
        .iter()
        .map(|s| s.output_loss(has_target, gain_db))
        .collect()
}

pub(super) fn bass_bins(frequencies: &[f64]) -> usize {
    frequencies.partition_point(|f| *f <= 200.0)
}

pub(super) fn loss_rms(frequencies: &[f64], losses: &[f64], bass: usize) -> OutputLossRms {
    OutputLossRms {
        full_band_db: weighted_rms(frequencies, losses),
        bass_db: (bass >= 2).then(|| weighted_rms(&frequencies[..bass], &losses[..bass])),
    }
}

pub(super) fn target_shortfall_rms(samples: &[Sample], frequencies: &[f64]) -> f64 {
    let deficits: Vec<_> = samples
        .iter()
        .map(|s| (s.target - s.post).max(0.0))
        .collect();
    weighted_rms(frequencies, &deficits)
}

/// Score gross and target-relative loss on exactly the same log-interpolated samples.
/// Uses zero permitted gain and retains the supplied response levels in both arms.
///
/// # Errors
/// Returns an error for invalid curves, an invalid evaluation band or insufficient shared support.
pub fn evaluate_frozen_output_loss(
    baseline: &Curve,
    delivered: &Curve,
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
) -> Result<FrozenOutputLoss, String> {
    config.validate()?;
    validate_pairs(
        "frozen output",
        std::slice::from_ref(baseline),
        std::slice::from_ref(delivered),
    )?;
    if let Some(target) = target {
        target
            .validate("frozen output target")
            .map_err(|error| error.to_string())?;
    }
    let samples = aligned_samples(baseline, delivered, target, config)?;
    let frequencies: Vec<_> = samples.iter().map(|s| s.frequency).collect();
    let bass = bass_bins(&frequencies);
    let loss = |has_target| {
        loss_rms(
            &frequencies,
            &output_losses(&samples, has_target, 0.0),
            bass,
        )
    };
    Ok(FrozenOutputLoss {
        evaluated_band_hz: [frequencies[0], frequencies[frequencies.len() - 1]],
        bass_evaluated_band_hz: (bass >= 2).then(|| [frequencies[0], frequencies[bass - 1]]),
        sample_count: frequencies.len(),
        gross: loss(false),
        target_relative: target.map(|_| loss(true)),
        delivered_target_shortfall_rms_db: target
            .map(|_| target_shortfall_rms(&samples, &frequencies)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(freq: &[f64], spl: &[f64]) -> Curve {
        Curve {
            freq: freq.to_vec().into(),
            spl: spl.to_vec().into(),
            ..Default::default()
        }
    }

    #[test]
    fn both_losses_use_the_target_knots_and_stop_at_its_edges() {
        let pre = curve(&[25., 400.], &[0., 0.]);
        let post = curve(&[25., 50., 200., 400.], &[-30., -4., 4., -30.]);
        let target = curve(&[50., 100., 200.], &[-8., 2., 4.]);
        let config = QualityEvaluationConfig {
            min_freq_hz: 25.,
            max_freq_hz: 400.,
            schroeder_hz: None,
            normalize_level: true,
        };
        let loss = evaluate_frozen_output_loss(&pre, &post, Some(&target), config).unwrap();
        assert_eq!(loss.sample_count, 3);
        assert_eq!(loss.evaluated_band_hz, [50., 200.]);
        assert_eq!(loss.bass_evaluated_band_hz, Some([50., 200.]));
        assert!((loss.gross.full_band_db - 2.).abs() < 1e-12);
        assert!((loss.gross.bass_db.unwrap() - 2.).abs() < 1e-12);
        assert_eq!(loss.target_relative.unwrap().full_band_db, 0.);
        // At the target-only 100 Hz knot the delivered level interpolates to 0 dB.
        assert!((loss.delivered_target_shortfall_rms_db.unwrap() - 2f64.sqrt()).abs() < 1e-12);
        let raw = evaluate_frozen_output_loss(&pre, &post, None, config).unwrap();
        assert_eq!(raw.evaluated_band_hz, [25., 400.]);
        assert!(raw.gross.full_band_db > 10.);
        assert!(raw.delivered_target_shortfall_rms_db.is_none());
    }
}
