use crate::loss::{AsymmetricLossConfig, LossType, PreparedAsymmetricLoss, PreparedFlatLoss};
use crate::optim::SmoothnessPenaltyConfig;
use ndarray::Array1;
use std::sync::Arc;

/// Borrowed specification fields a [`PreparedObjective`] is compiled from.
///
/// This is the raw-specification side of the layering: the compiled kernel
/// below is built from plain grids and configs and does not know the
/// aggregate objective type that caches it.
pub(crate) struct PreparedObjectiveInputs<'a> {
    pub freqs: &'a Array1<f64>,
    pub deviation: &'a Array1<f64>,
    pub srate: f64,
    pub min_freq: f64,
    pub max_freq: f64,
    pub loss_type: LossType,
    pub per_bin_weights: Option<&'a Arc<Array1<f64>>>,
    pub null_suppression: Option<&'a Arc<Array1<f64>>>,
    pub asymmetric_loss_config: &'a AsymmetricLossConfig,
    pub audibility_deadband: Option<&'a crate::roomeq::AudibilityDeadbandConfig>,
    pub smoothness_penalty: Option<&'a SmoothnessPenaltyConfig>,
    pub epa_config: Option<&'a crate::loss::epa::score::EpaConfig>,
    pub epa_flatness_regression_weight: f64,
}

/// Candidate-independent data derived from an objective frequency grid.
#[derive(Debug, Clone)]
pub struct PreparedObjective {
    run_control: Option<super::run_control::OptimizerRunControl>,
    evaluation_stage: super::run_control::EvaluationStage,
    freq_grid: crate::x2peq::PrecomputedFreqGrid,
    flat: Option<PreparedFlatLoss>,
    asymmetric: Option<PreparedAsymmetricLoss>,
    epa: Option<PreparedEpaLoss>,
    null_boost: Option<PreparedFlatLoss>,
    epa_regression: Option<PreparedEpaRegression>,
    deadband_thresholds: Option<Vec<f64>>,
    per_bin_sqrt_weights: Option<Vec<f64>>,
    smoothness: Option<PreparedSmoothnessPenalty>,
}

/// Named summands of the prepared flat response evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PreparedFlatSummands {
    pub(crate) base: f64,
    pub(crate) epa_regression: f64,
    pub(crate) null_boost_penalty: f64,
    pub(crate) smoothness_penalty: f64,
}

impl PreparedFlatSummands {
    pub(crate) fn total(&self) -> f64 {
        self.base + self.epa_regression + self.null_boost_penalty + self.smoothness_penalty
    }
}

impl PreparedObjective {
    pub(crate) fn new(data: &PreparedObjectiveInputs<'_>) -> Self {
        let freq_grid = crate::x2peq::PrecomputedFreqGrid::new(
            data.freqs.as_slice().unwrap_or(&[]),
            data.srate,
        );
        let flat = matches!(
            data.loss_type,
            LossType::SpeakerFlat | LossType::HeadphoneFlat
        )
        .then(|| match data.null_suppression.cloned() {
            Some(mask) if matches!(data.loss_type, LossType::SpeakerFlat) => {
                PreparedFlatLoss::new_with_null_suppression(
                    data.freqs,
                    data.min_freq,
                    data.max_freq,
                    mask,
                )
            }
            _ if matches!(data.loss_type, LossType::HeadphoneFlat) => {
                PreparedFlatLoss::new_headphone_uncertain(data.freqs, data.min_freq, data.max_freq)
            }
            _ => PreparedFlatLoss::new(data.freqs, data.min_freq, data.max_freq),
        });
        let asymmetric = matches!(data.loss_type, LossType::SpeakerFlatAsymmetric).then(|| {
            PreparedAsymmetricLoss::new(
                data.freqs,
                data.min_freq,
                data.max_freq,
                data.asymmetric_loss_config,
                data.null_suppression.map(|mask| mask.as_ref()),
            )
        });
        let epa = matches!(data.loss_type, LossType::Epa).then(|| {
            PreparedEpaLoss::new(
                data.freqs,
                data.min_freq,
                data.max_freq,
                data.epa_config,
                data.null_suppression.cloned(),
            )
        });
        // Unit weight preserves the flat loss's dB scale and perceptual
        // integration. Suppressed dip error cannot reward boost into a null;
        // this separate cost also discourages spill from neighboring filters.
        let null_boost = matches!(
            data.loss_type,
            LossType::SpeakerFlat | LossType::SpeakerFlatAsymmetric | LossType::Epa
        )
        .then(|| data.null_suppression.cloned())
        .flatten()
        .map(|mask| {
            PreparedFlatLoss::new_with_null_suppression(
                data.freqs,
                data.min_freq,
                data.max_freq,
                mask,
            )
        });
        let deadband_thresholds = data
            .audibility_deadband
            .filter(|config| config.enabled)
            .map(|config| {
                data.freqs
                    .iter()
                    .map(|&freq| {
                        if freq < data.min_freq
                            || freq > data.max_freq
                            || (config.disable_below_schroeder && freq < config.schroeder_hz)
                        {
                            0.0
                        } else {
                            super::helpers::audibility_deadband_threshold(freq, config)
                        }
                    })
                    .collect()
            });
        let smoothness = data
            .smoothness_penalty
            .filter(|config| config.tv2_weight > 0.0)
            .map(|config| {
                PreparedSmoothnessPenalty::new(
                    data.freqs.as_slice().unwrap_or(&[]),
                    data.min_freq,
                    data.max_freq,
                    config,
                )
            });
        let per_bin_sqrt_weights = data
            .per_bin_weights
            .filter(|weights| weights.len() == data.freqs.len())
            .map(|weights| {
                weights
                    .iter()
                    .map(|&w| {
                        if w.is_finite() && w > 0.0 {
                            w.sqrt()
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<_>>()
            });
        Self {
            run_control: None,
            evaluation_stage: super::run_control::EvaluationStage::Search,
            freq_grid,
            flat,
            asymmetric,
            epa,
            null_boost,
            epa_regression: (data.epa_flatness_regression_weight != 0.0
                && matches!(
                    data.loss_type,
                    LossType::SpeakerFlat
                        | LossType::HeadphoneFlat
                        | LossType::SpeakerFlatAsymmetric
                ))
            .then(|| {
                PreparedEpaRegression::new(
                    data.freqs,
                    data.deviation,
                    data.min_freq,
                    data.max_freq,
                    data.epa_config,
                    data.epa_flatness_regression_weight,
                )
            }),
            deadband_thresholds,
            per_bin_sqrt_weights,
            smoothness,
        }
    }

    pub(crate) fn freq_grid(&self) -> &crate::x2peq::PrecomputedFreqGrid {
        &self.freq_grid
    }

    pub(crate) fn with_run_control(
        mut self,
        run_control: super::run_control::OptimizerRunControl,
    ) -> Self {
        self.run_control = Some(run_control);
        self
    }

    pub(crate) fn evaluate_flat_response_detailed(
        &self,
        response: &Array1<f64>,
        error: &mut Array1<f64>,
        loss_type: LossType,
    ) -> PreparedFlatSummands {
        let prepared = self;
        // Score the unsuppressed signed error before deadband mutates the scratch.
        let epa_regression = prepared
            .epa_regression
            .as_ref()
            .map_or(0.0, |cost| cost.evaluate(error));
        // A non-contiguous scratch or a loss kernel that does not match
        // `loss_type` cannot be scored; report an infinite base loss
        // instead of panicking (the release profile aborts on panic).
        let Some(error_slice) = error.as_slice_mut() else {
            return PreparedFlatSummands {
                base: f64::INFINITY,
                epa_regression,
                null_boost_penalty: 0.0,
                smoothness_penalty: 0.0,
            };
        };
        prepared.apply_deadband(error_slice);
        if let Some(sqrt_weights) = prepared.per_bin_sqrt_weights.as_ref() {
            for (value, &sw) in error_slice.iter_mut().zip(sqrt_weights.iter()) {
                *value *= sw;
            }
        }
        let base = match loss_type {
            LossType::SpeakerFlat | LossType::HeadphoneFlat => prepared
                .flat
                .as_ref()
                .map_or(f64::INFINITY, |loss| loss.evaluate(error)),
            LossType::SpeakerFlatAsymmetric => prepared
                .asymmetric
                .as_ref()
                .map_or(f64::INFINITY, |loss| loss.evaluate(error)),
            LossType::Epa => prepared
                .epa
                .as_ref()
                .map_or(f64::INFINITY, |loss| loss.evaluate(error)),
            _ => f64::INFINITY,
        };
        PreparedFlatSummands {
            base,
            epa_regression,
            null_boost_penalty: prepared.evaluate_null_boost(response).unwrap_or(0.0),
            smoothness_penalty: prepared
                .smoothness
                .as_ref()
                .and_then(|penalty| {
                    response
                        .as_slice()
                        .map(|response_slice| penalty.evaluate(response_slice))
                })
                .unwrap_or(0.0),
        }
    }

    pub(crate) fn with_evaluation_stage(
        mut self,
        stage: super::run_control::EvaluationStage,
    ) -> Self {
        self.evaluation_stage = stage;
        self
    }

    pub(crate) fn shared_run_control(&self) -> Option<super::run_control::OptimizerRunControl> {
        self.run_control.clone()
    }

    pub(crate) fn begin_controlled_evaluation(
        &self,
        component_count: usize,
    ) -> Result<Option<super::run_control::ObjectiveEvaluationGuard>, ()> {
        let Some(control) = self.run_control.as_ref() else {
            return Ok(None);
        };
        control
            .begin_evaluation(self.evaluation_stage, component_count)
            .map(Some)
            .ok_or(())
    }

    pub(crate) fn terminal_stop_requested(&self) -> bool {
        self.run_control.as_ref().is_some_and(|control| {
            let snapshot = control.snapshot();
            snapshot.cancellation_requested || snapshot.deadline_reached
        })
    }

    pub(crate) fn evaluate_null_boost(&self, response: &Array1<f64>) -> Option<f64> {
        self.null_boost
            .as_ref()
            .map(|penalty| penalty.evaluate_null_boost(response))
    }

    pub(crate) fn apply_deadband(&self, error: &mut [f64]) {
        let Some(thresholds) = self.deadband_thresholds.as_ref() else {
            return;
        };
        for (value, &threshold) in error.iter_mut().zip(thresholds) {
            if threshold <= 0.0 {
                continue;
            }
            let magnitude = value.abs();
            if magnitude <= threshold {
                *value = 0.0;
            } else {
                *value = value.signum() * (magnitude - threshold);
            }
        }
    }
}

/// Cached ERB + band-weighted spectral flatness kernel for [`LossType::Epa`].
#[derive(Debug, Clone)]
struct PreparedEpaLoss {
    kernel: crate::loss::enhanced_weights::PreparedWeightedLoss,
    erb_weight: f64,
    band_weight: f64,
    null_suppression: Option<Arc<Array1<f64>>>,
}

impl PreparedEpaLoss {
    fn new(
        freqs: &Array1<f64>,
        min_freq: f64,
        max_freq: f64,
        epa_config: Option<&crate::loss::epa::score::EpaConfig>,
        null_suppression: Option<Arc<Array1<f64>>>,
    ) -> Self {
        let config = epa_config.cloned().unwrap_or_default();
        let kernel = crate::loss::enhanced_weights::PreparedWeightedLoss::new(
            freqs,
            min_freq,
            max_freq,
            config.flatness_band_weights,
        );
        Self {
            kernel,
            erb_weight: config.flatness_erb_weight,
            band_weight: config.flatness_band_weight,
            null_suppression,
        }
    }

    fn evaluate(&self, error: &Array1<f64>) -> f64 {
        if self.kernel.is_empty() {
            return f64::INFINITY;
        }
        if let Some(ref mask) = self.null_suppression {
            let Some(mask_slice) = mask.as_slice() else {
                return f64::INFINITY;
            };
            self.kernel.evaluate_with_dip_suppression(
                error,
                self.erb_weight,
                self.band_weight,
                mask_slice,
            )
        } else {
            self.kernel
                .evaluate(error, self.erb_weight, self.band_weight)
        }
    }
}

/// Cached spectral EPA baseline and integration kernel, excluding diagnostics.
#[derive(Debug, Clone)]
pub(crate) struct PreparedEpaRegression {
    kernel: crate::loss::enhanced_weights::PreparedWeightedLoss,
    baseline: f64,
    weight: f64,
    erb_weight: f64,
    band_weight: f64,
    valid_band_weights: bool,
}

impl PreparedEpaRegression {
    fn new(
        freqs: &Array1<f64>,
        deviation: &Array1<f64>,
        min_freq: f64,
        max_freq: f64,
        epa_config: Option<&crate::loss::epa::score::EpaConfig>,
        weight: f64,
    ) -> Self {
        let config = epa_config.cloned().unwrap_or_default();
        let valid_band_weights = [
            config.flatness_band_weights.bass_weight,
            config.flatness_band_weights.mid_weight,
            config.flatness_band_weights.treble_weight,
        ]
        .into_iter()
        .all(|weight| weight.is_finite() && weight >= 0.0);
        let kernel = crate::loss::enhanced_weights::PreparedWeightedLoss::new(
            freqs,
            min_freq,
            max_freq,
            config.flatness_band_weights,
        );
        // The uncorrected response has residual -deviation. This norm is sign
        // symmetric, so no baseline allocation is needed beyond preparation.
        let baseline = kernel.evaluate(
            deviation,
            config.flatness_erb_weight,
            config.flatness_band_weight,
        );
        Self {
            kernel,
            baseline,
            weight,
            erb_weight: config.flatness_erb_weight,
            band_weight: config.flatness_band_weight,
            valid_band_weights,
        }
    }

    pub(crate) fn evaluate(&self, error: &ndarray::Array1<f64>) -> f64 {
        if !self.weight.is_finite()
            || !self.valid_band_weights
            || self.weight < 0.0
            || !self.baseline.is_finite()
            || !self.erb_weight.is_finite()
            || self.erb_weight < 0.0
            || !self.band_weight.is_finite()
            || self.band_weight < 0.0
            || self.erb_weight + self.band_weight <= 0.0
        {
            return f64::INFINITY;
        }
        let candidate = self
            .kernel
            .evaluate(error, self.erb_weight, self.band_weight);
        if !candidate.is_finite() {
            return f64::INFINITY;
        }
        self.weight * (candidate - self.baseline).max(0.0)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedSmoothnessPenalty {
    terms: Vec<SmoothnessTerm>,
    weight: f64,
    exponent: f64,
}

#[derive(Debug, Clone, Copy)]
struct SmoothnessTerm {
    index: usize,
    inverse_forward: f64,
    inverse_backward: f64,
    inverse_mean_spacing: f64,
    modal_weight: f64,
}

impl PreparedSmoothnessPenalty {
    fn new(freqs: &[f64], min_freq: f64, max_freq: f64, config: &SmoothnessPenaltyConfig) -> Self {
        let mut terms = Vec::with_capacity(freqs.len().saturating_sub(2));
        for index in 1..freqs.len().saturating_sub(1) {
            let center = freqs[index];
            if center < min_freq
                || center > max_freq
                || freqs[index - 1] <= 0.0
                || center <= 0.0
                || freqs[index + 1] <= 0.0
            {
                continue;
            }
            let forward = freqs[index + 1].log10() - center.log10();
            let backward = center.log10() - freqs[index - 1].log10();
            if forward <= 0.0 || backward <= 0.0 {
                continue;
            }
            terms.push(SmoothnessTerm {
                index,
                inverse_forward: forward.recip(),
                inverse_backward: backward.recip(),
                inverse_mean_spacing: (0.5 * (forward + backward)).recip(),
                modal_weight: match config.schroeder_hz {
                    Some(schroeder) if center < schroeder => config.modal_weight_scale,
                    _ => 1.0,
                },
            });
        }
        Self {
            terms,
            weight: config.tv2_weight,
            exponent: config.exponent,
        }
    }

    pub(crate) fn evaluate(&self, response: &[f64]) -> f64 {
        let mut sum = 0.0;
        for term in &self.terms {
            let index = term.index;
            // Terms are built from the prepared frequency grid; a shorter
            // response cannot be scored, so refuse it instead of indexing.
            let (Some(&previous), Some(&current), Some(&next)) = (
                response.get(index.wrapping_sub(1)),
                response.get(index),
                response.get(index + 1),
            ) else {
                return f64::INFINITY;
            };
            if index == 0 {
                return f64::INFINITY;
            }
            let curvature = ((next - current) * term.inverse_forward
                - (current - previous) * term.inverse_backward)
                * term.inverse_mean_spacing;
            let value = if (self.exponent - 1.0).abs() < 1e-9 {
                curvature.abs()
            } else if (self.exponent - 2.0).abs() < 1e-9 {
                curvature * curvature
            } else {
                curvature.abs().powf(self.exponent)
            };
            sum += term.modal_weight * value;
        }
        if self.terms.is_empty() {
            0.0
        } else {
            self.weight * sum / self.terms.len() as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PreparedSmoothnessPenalty;
    use crate::optim::SmoothnessPenaltyConfig;
    use ndarray::Array1;

    #[test]
    fn prepared_smoothness_is_invariant_to_log_grid_density() {
        let evaluate = |count| {
            let frequencies = Array1::<f64>::logspace(10.0, 1.0, 4.0, count);
            let response = frequencies.mapv(|frequency| frequency.ln().powi(2));
            let prepared = PreparedSmoothnessPenalty::new(
                frequencies.as_slice().unwrap(),
                10.0,
                10_000.0,
                &SmoothnessPenaltyConfig {
                    tv2_weight: 1.0,
                    exponent: 2.0,
                    ..Default::default()
                },
            );
            prepared.evaluate(response.as_slice().unwrap())
        };

        let coarse = evaluate(17);
        let dense = evaluate(257);
        assert!(coarse > 0.0 && dense > 0.0);
        assert!(
            (coarse - dense).abs() <= 1e-10 * coarse.max(dense),
            "coarse={coarse}, dense={dense}"
        );
    }

    #[test]
    fn smoothness_evaluate_rejects_short_response_without_panicking() {
        let frequencies = Array1::<f64>::logspace(10.0, 1.0, 4.0, 17);
        let prepared = PreparedSmoothnessPenalty::new(
            frequencies.as_slice().unwrap(),
            10.0,
            10_000.0,
            &SmoothnessPenaltyConfig {
                tv2_weight: 1.0,
                exponent: 2.0,
                ..Default::default()
            },
        );
        assert_eq!(prepared.evaluate(&[0.0]), f64::INFINITY);
    }

    #[test]
    fn flat_response_with_noncontiguous_error_returns_infinite_base() {
        use super::{PreparedObjective, PreparedObjectiveInputs};
        use crate::loss::{AsymmetricLossConfig, LossType};

        let freqs = Array1::<f64>::logspace(10.0, 1.0, 4.0, 8);
        let deviation = Array1::<f64>::zeros(8);
        let asymmetric_config = AsymmetricLossConfig::default();
        let prepared = PreparedObjective::new(&PreparedObjectiveInputs {
            freqs: &freqs,
            deviation: &deviation,
            srate: 48_000.0,
            min_freq: 20.0,
            max_freq: 20_000.0,
            loss_type: LossType::SpeakerFlat,
            per_bin_weights: None,
            null_suppression: None,
            asymmetric_loss_config: &asymmetric_config,
            audibility_deadband: None,
            smoothness_penalty: None,
            epa_config: None,
            epa_flatness_regression_weight: 0.0,
        });
        let mut error = Array1::<f64>::from_vec(vec![0.1; 16]);
        error.slice_axis_inplace(ndarray::Axis(0), ndarray::Slice::new(0, None, 2));
        let response = Array1::<f64>::zeros(8);
        let summands =
            prepared.evaluate_flat_response_detailed(&response, &mut error, LossType::SpeakerFlat);
        assert_eq!(summands.base, f64::INFINITY);
    }
}
