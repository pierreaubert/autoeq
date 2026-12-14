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
    pub temporal_masking_modes: &'a [crate::loss::epa::score::TemporalMaskingMode],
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
        let deadband_thresholds: Option<Vec<f64>> = data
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
        let per_bin_sqrt_weights: Option<Vec<f64>> = data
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
        let asymmetric = matches!(data.loss_type, LossType::SpeakerFlatAsymmetric).then(|| {
            let dip_floors: Vec<f64> = (0..data.freqs.len())
                .map(|idx| {
                    let raw_pre = -data.deviation.get(idx).copied().unwrap_or(0.0);
                    let db_pre = if let Some(thresh) =
                        deadband_thresholds.as_deref().and_then(|t| t.get(idx)).copied()
                        && thresh > 0.0
                    {
                        let abs_v = raw_pre.abs();
                        if abs_v <= thresh {
                            0.0
                        } else {
                            raw_pre.signum() * (abs_v - thresh)
                        }
                    } else {
                        raw_pre
                    };
                    let sw = per_bin_sqrt_weights
                        .as_deref()
                        .and_then(|w| w.get(idx))
                        .copied()
                        .unwrap_or(1.0);
                    let scaled_pre = db_pre * sw;
                    if scaled_pre.is_finite() {
                        scaled_pre.min(0.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            PreparedAsymmetricLoss::new_with_dip_floor(
                data.freqs,
                data.min_freq,
                data.max_freq,
                data.asymmetric_loss_config,
                data.null_suppression.map(|mask| mask.as_ref()),
                &dip_floors,
            )
        });
        let epa = matches!(data.loss_type, LossType::Epa).then(|| {
            PreparedEpaLoss::new(
                data.freqs,
                data.deviation,
                data.min_freq,
                data.max_freq,
                data.epa_config,
                data.asymmetric_loss_config,
                data.null_suppression.map(|mask| mask.as_ref()),
                deadband_thresholds.as_deref(),
                per_bin_sqrt_weights.as_deref(),
                data.temporal_masking_modes,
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
        // Evaluate Bark sone/sharpness/roughness and SSIR modal temporal-masking
        // terms on the physical dB residual (after JND deadband, before per-bin
        // spatial/mode sqrt weights mutate `error_slice` in place).
        let epa_psycho_and_temporal = if matches!(loss_type, LossType::Epa) {
            prepared.epa.as_ref().map_or(f64::INFINITY, |loss| {
                loss.evaluate_psycho_and_temporal(error_slice, response)
            })
        } else {
            0.0
        };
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
            LossType::Epa => prepared.epa.as_ref().map_or(f64::INFINITY, |loss| {
                loss.evaluate_spectral(error) + epa_psycho_and_temporal
            }),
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

#[derive(Debug, Clone, Copy)]
struct PreparedTemporalMode {
    idx_lo: usize,
    idx_hi: usize,
    t: f64,
    prominence: f64,
    q_sev_sq: f64,
}

/// Zero-allocation ERB/band + 24-Bark Zwicker loudness/sharpness/roughness +
/// SSIR temporal-masking kernel for [`LossType::Epa`].
#[derive(Debug, Clone)]
pub(crate) struct PreparedEpaLoss {
    kernel: crate::loss::enhanced_weights::PreparedWeightedLoss,
    erb_weight: f64,
    band_weight: f64,
    sqrt_peak_weights: Vec<f64>,
    sqrt_dip_weights: Vec<f64>,
    dip_floors: Vec<f64>,
    valid: bool,
    // Precomputed 24-Bark programme-loudness integration tables
    active_bark_band: Vec<u8>,
    active_prog_power: Vec<f64>,
    inactive_band_power: [f64; 24],
    band_df_weight: [f64; 24],
    ref_specific: [f64; 24],
    ref_sharpness: f64,
    pre_tot: f64,
    b_lo: usize,
    b_hi: usize,
    has_treble_active: bool,
    is_asymmetric: bool,
    evaluation_weight: f64,
    potency_weight: f64,
    activity_weight: f64,
    target_sharpness: f64,
    // Precomputed SSIR modal temporal-masking brackets
    temporal_modes: Vec<PreparedTemporalMode>,
    temporal_scale: f64,
}

impl PreparedEpaLoss {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        freqs: &Array1<f64>,
        deviation: &Array1<f64>,
        min_freq: f64,
        max_freq: f64,
        epa_config: Option<&crate::loss::epa::score::EpaConfig>,
        asymmetric_config: &AsymmetricLossConfig,
        null_suppression: Option<&Array1<f64>>,
        deadband_thresholds: Option<&[f64]>,
        per_bin_sqrt_weights: Option<&[f64]>,
        temporal_masking_modes: &[crate::loss::epa::score::TemporalMaskingMode],
    ) -> Self {
        use crate::loss::asymmetric::asymmetric_weight;
        use crate::loss::epa::loudness::{
            bark_band_index, bark_levels_from_power_and_weight, programme_spectral_weight_db,
            specific_loudness_from_bark_levels,
        };
        use crate::loss::epa::score::TemporalMaskingProfile;
        use crate::loss::epa::sharpness::sharpness;

        let config = epa_config.cloned().unwrap_or_default();
        let valid_band_weights = [
            config.flatness_band_weights.bass_weight,
            config.flatness_band_weights.mid_weight,
            config.flatness_band_weights.treble_weight,
        ]
        .into_iter()
        .all(|w| w.is_finite() && w >= 0.0)
            && config.flatness_erb_weight.is_finite()
            && config.flatness_erb_weight >= 0.0
            && config.flatness_band_weight.is_finite()
            && config.flatness_band_weight >= 0.0
            && (config.flatness_erb_weight + config.flatness_band_weight) > 0.0;
        let valid = valid_band_weights
            && deviation.len() == freqs.len()
            && null_suppression.is_none_or(|mask| mask.len() == freqs.len());
        let valid_mask = null_suppression.filter(|mask| mask.len() == freqs.len());
        let kernel = crate::loss::enhanced_weights::PreparedWeightedLoss::new(
            freqs,
            min_freq,
            max_freq,
            config.flatness_band_weights,
        );

        let deadband_value = |idx: usize, raw: f64| -> f64 {
            if let Some(thr) = deadband_thresholds.and_then(|t| t.get(idx)).copied() {
                let mag = raw.abs();
                if mag <= thr {
                    0.0
                } else {
                    raw.signum() * (mag - thr)
                }
            } else {
                raw
            }
        };

        // 1. Precompute scale-normalized asymmetric peak/dip amplitude weights
        //    and per-bin pre-EQ dip floors so high asymmetry (25:1 / 60:1) never
        //    pulls broadband speaker level below target via EQ-induced over-cuts.
        let transition_hz = asymmetric_config.transition_freq.max(1.0);
        let log_transition = transition_hz.ln();
        let sigmoid_k = 2.0 * 9.0_f64.ln() / 2.0_f64.ln();
        let m = kernel.indices().len();
        let mut sqrt_peak_weights = Vec::with_capacity(m);
        let mut sqrt_dip_weights = Vec::with_capacity(m);
        let mut dip_floors = Vec::with_capacity(m);
        for &src_idx in kernel.indices() {
            let f = freqs[src_idx].max(1.0);
            let raw_peak =
                asymmetric_weight(f, 1.0, asymmetric_config, log_transition, sigmoid_k, 1.0)
                    .max(0.0);
            let raw_dip =
                asymmetric_weight(f, -1.0, asymmetric_config, log_transition, sigmoid_k, 1.0)
                    .max(0.0);
            let norm = 2.0 / (raw_peak + raw_dip).max(1e-6);
            let null_mask = valid_mask
                .map(|mask| mask[src_idx].clamp(0.0, 1.0))
                .unwrap_or(1.0);
            sqrt_peak_weights.push((raw_peak * norm).sqrt());
            sqrt_dip_weights.push((raw_dip * norm * null_mask).sqrt());

            let raw_pre = -deviation.get(src_idx).copied().unwrap_or(0.0);
            let db_pre = deadband_value(src_idx, raw_pre);
            let sw = per_bin_sqrt_weights
                .and_then(|w| w.get(src_idx))
                .copied()
                .unwrap_or(1.0);
            let scaled_pre = db_pre * sw;
            dip_floors.push(if scaled_pre.is_finite() {
                scaled_pre.min(0.0)
            } else {
                0.0
            });
        }

        // 2. Precompute 24-Bark programme-loudness reference and per-bin linear powers.
        let n = freqs.len();
        let phon = if config.listening_level_phon.is_finite() {
            config.listening_level_phon
        } else {
            75.0
        };
        let mut is_active = vec![false; n];
        for &src_idx in kernel.indices() {
            is_active[src_idx] = true;
        }
        let mut inactive_band_power = [0.0_f64; 24];
        let mut ref_band_power = [0.0_f64; 24];
        let mut pre_band_power = [0.0_f64; 24];
        let mut band_df_weight = [0.0_f64; 24];
        let mut bin_prog_power = vec![0.0_f64; n];
        let mut bin_bark = vec![255_u8; n];
        const LN10_OVER_10: f64 = std::f64::consts::LN_10 * 0.1;
        for i in 0..n {
            let f = freqs[i];
            if !f.is_finite() || f <= 0.0 {
                continue;
            }
            let df = if n <= 1 {
                1.0
            } else if i == 0 {
                (freqs[1] - freqs[0]).max(1e-6)
            } else if i + 1 == n {
                (freqs[n - 1] - freqs[n - 2]).max(1e-6)
            } else {
                (0.5 * (freqs[i + 1] - freqs[i - 1])).max(1e-6)
            };
            if let Some(b) = bark_band_index(f) {
                let p = df * 10.0_f64.powf((phon + programme_spectral_weight_db(f)) / 10.0);
                bin_bark[i] = b as u8;
                bin_prog_power[i] = p;
                ref_band_power[b] += p;
                band_df_weight[b] += df;
                if is_active[i] {
                    let pre_e = deadband_value(i, -deviation.get(i).copied().unwrap_or(0.0));
                    let pre_e = if pre_e.is_finite() {
                        pre_e.clamp(-36.0, 36.0)
                    } else {
                        0.0
                    };
                    pre_band_power[b] += p * (LN10_OVER_10 * pre_e).exp();
                } else {
                    inactive_band_power[b] += p;
                    pre_band_power[b] += p;
                }
            }
        }
        let mut active_bark_band = Vec::with_capacity(m);
        let mut active_prog_power = Vec::with_capacity(m);
        for &src_idx in kernel.indices() {
            active_bark_band.push(bin_bark[src_idx]);
            active_prog_power.push(bin_prog_power[src_idx]);
        }
        let ref_levels = bark_levels_from_power_and_weight(&ref_band_power, &band_df_weight);
        let ref_specific = specific_loudness_from_bark_levels(&ref_levels);
        let ref_sharpness = sharpness(&ref_specific);
        let b_lo = bark_band_index(min_freq.max(20.0)).unwrap_or(0);
        let b_hi = bark_band_index(max_freq.min(20_000.0))
            .unwrap_or(23)
            .max(b_lo);
        let pre_levels = bark_levels_from_power_and_weight(&pre_band_power, &band_df_weight);
        let pre_specific = specific_loudness_from_bark_levels(&pre_levels);
        let pre_tot: f64 = pre_specific[b_lo..=b_hi].iter().sum();
        let has_treble_active =
            max_freq >= 2_000.0 && freqs.last().copied().unwrap_or(0.0) >= 2_000.0;
        let is_asymmetric = (asymmetric_config.peak_weight - asymmetric_config.dip_weight).abs()
            > 1e-9
            || (asymmetric_config.bass_peak_weight - asymmetric_config.bass_dip_weight).abs()
                > 1e-9;

        // 3. Precompute O(1) log-frequency brackets for SSIR temporal-masking modes.
        let mut temporal_modes = Vec::new();
        let mut sev_sq_sum = 0.0_f64;
        if config.temporal_masking.enabled && config.temporal_masking.weight > 0.0 && n > 0 {
            for mode in temporal_masking_modes {
                let sev = mode.temporal_severity_db.max(0.0);
                let prom = mode.prominence_db.max(0.0);
                if !mode.frequency.is_finite() || mode.frequency <= 0.0 || sev <= 0.0 || prom <= 0.0
                {
                    continue;
                }
                let (idx_lo, idx_hi, t) = if mode.frequency <= freqs[0] || n == 1 {
                    (0, 0, 0.0)
                } else if mode.frequency >= freqs[n - 1] {
                    (n - 1, n - 1, 0.0)
                } else {
                    let hi = freqs
                        .as_slice()
                        .map(|s| s.partition_point(|&f| f < mode.frequency))
                        .unwrap_or(1)
                        .clamp(1, n - 1);
                    let lo = hi - 1;
                    let f0 = freqs[lo];
                    let f1 = freqs[hi];
                    let t = if f0 > 0.0 && f1 > f0 {
                        ((mode.frequency.ln() - f0.ln()) / (f1.ln() - f0.ln())).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (lo, hi, t)
                };
                let q_scale = (mode.q.max(1.0) / 10.0).sqrt().clamp(0.5, 2.5);
                let q_sev_sq = q_scale * sev * sev;
                sev_sq_sum += q_sev_sq;
                temporal_modes.push(PreparedTemporalMode {
                    idx_lo,
                    idx_hi,
                    t,
                    prominence: prom,
                    q_sev_sq,
                });
            }
        }
        let profile_scale = match config.temporal_masking.profile {
            TemporalMaskingProfile::Transient => 1.35,
            TemporalMaskingProfile::Mixed => 1.0,
            TemporalMaskingProfile::Sustained => 0.65,
        };
        let temporal_scale = if temporal_modes.is_empty() {
            0.0
        } else {
            let mean_sev_sq = (sev_sq_sum / temporal_modes.len() as f64).max(1.0);
            2.0 * config.temporal_masking.weight.max(0.0) * profile_scale
                / (temporal_modes.len() as f64 * mean_sev_sq)
        };

        Self {
            kernel,
            erb_weight: config.flatness_erb_weight,
            band_weight: config.flatness_band_weight,
            sqrt_peak_weights,
            sqrt_dip_weights,
            dip_floors,
            valid,
            active_bark_band,
            active_prog_power,
            inactive_band_power,
            band_df_weight,
            ref_specific,
            ref_sharpness,
            pre_tot,
            b_lo,
            b_hi,
            has_treble_active,
            is_asymmetric,
            evaluation_weight: config.evaluation_weight.max(0.0),
            potency_weight: config.potency_weight.max(0.0),
            activity_weight: config.activity_weight.max(0.0),
            target_sharpness: config.target_sharpness,
            temporal_modes,
            temporal_scale,
        }
    }

    pub(crate) fn evaluate_spectral(&self, error: &Array1<f64>) -> f64 {
        if !self.valid || self.kernel.is_empty() {
            return f64::INFINITY;
        }
        self.kernel.evaluate_asymmetric_with_dip_floor(
            error,
            &self.sqrt_peak_weights,
            &self.sqrt_dip_weights,
            &self.dip_floors,
            self.erb_weight,
            self.band_weight,
        )
    }

    /// Zero-allocation stack-only evaluation of 24-Bark Zwicker cochlear masking,
    /// DIN 45692 sharpness shift, protruding-Bark roughness, and SSIR modal
    /// temporal-masking ringing penalty.
    pub(crate) fn evaluate_psycho_and_temporal(
        &self,
        raw_error: &[f64],
        response: &Array1<f64>,
    ) -> f64 {
        use crate::loss::epa::loudness::{
            bark_levels_from_power_and_weight, specific_loudness_from_bark_levels,
        };
        use crate::loss::epa::sharpness::sharpness;

        if !self.valid || self.kernel.is_empty() {
            return f64::INFINITY;
        }

        // Multi-Bark Zwicker tonal contour, protruding-Bark roughness, and
        // DIN 45692 sharpness require a broadband span (>= 5 critical bands)
        // and active perceptual voicing; narrowband LFE/subwoofer passes and
        // symmetric inverse-reconstruction runs rely on ERB spectral flatness.
        let psycho_cost = if self.is_asymmetric && self.b_hi >= self.b_lo + 4 {
            const LN10_OVER_10: f64 = std::f64::consts::LN_10 * 0.1;
            let mut band_power = self.inactive_band_power;
            for (k, &src_idx) in self.kernel.indices().iter().enumerate() {
                let b = self.active_bark_band[k];
                if b < 24 {
                    let Some(&err) = raw_error.get(src_idx) else {
                        return f64::INFINITY;
                    };
                    if !err.is_finite() {
                        return f64::INFINITY;
                    }
                    let e = err.clamp(-36.0, 36.0);
                    band_power[b as usize] += self.active_prog_power[k] * (LN10_OVER_10 * e).exp();
                }
            }
            let levels = bark_levels_from_power_and_weight(&band_power, &self.band_df_weight);
            let spec = specific_loudness_from_bark_levels(&levels);

            let active_bands = (self.b_hi - self.b_lo + 1) as f64;
            let ref_tot: f64 = self.ref_specific[self.b_lo..=self.b_hi].iter().sum();
            if ref_tot > 1e-4 {
                let ref_mean = (ref_tot / active_bands).max(1e-3);
                let cand_tot: f64 = spec[self.b_lo..=self.b_hi].iter().sum();
                // Sones scale multiplicatively with uniform broadband SPL offsets
                // (`2^(Δphon / 10)`), so level-invariant tonal contour deviation
                // compares `spec[b]` against `level_scale * ref_specific[b]` rather
                // than subtracting an additive sone mean across unequal Bark bands.
                let level_scale = (cand_tot / ref_tot).clamp(0.1, 10.0);
                let mut delta_spec = [0.0_f64; 24];
                let mut sone_sq = 0.0_f64;
                for b in self.b_lo..=self.b_hi {
                    let contour_d = spec[b] - level_scale * self.ref_specific[b];
                    delta_spec[b] = contour_d;
                    let ds = contour_d / ref_mean;
                    let w = if ds > 0.0 { 1.6 } else { 0.6 };
                    sone_sq += w * ds * ds;
                }
                let sone_rms = (sone_sq / active_bands).sqrt();

                let mut jagged_sq = 0.0_f64;
                for b in self.b_lo..=self.b_hi {
                    let w_start = b.saturating_sub(2).max(self.b_lo);
                    let w_end = (b + 2).min(self.b_hi);
                    let win_len = (w_end - w_start + 1) as f64;
                    let loc_mean = delta_spec[w_start..=w_end].iter().sum::<f64>() / win_len;
                    let prot = (delta_spec[b] - loc_mean) / ref_mean;
                    let w = if prot > 0.0 { 1.8 } else { 0.6 };
                    jagged_sq += w * prot * prot;
                }
                let bark_rough = (jagged_sq / active_bands).sqrt();

                let sharp_err = if self.has_treble_active {
                    let cand_sharp = sharpness(&spec);
                    let eff_target =
                        (self.ref_sharpness + 0.35 * (self.target_sharpness - 1.2)).clamp(0.4, 3.0);
                    (cand_sharp - eff_target).abs()
                } else {
                    0.0
                };
                let potency_ceiling = ref_tot.max(self.pre_tot).max(1e-4);
                let potency_excess = ((cand_tot - potency_ceiling) / potency_ceiling).max(0.0);

                0.25 * (self.evaluation_weight * (sone_rms + sharp_err)
                    + self.activity_weight * bark_rough
                    + self.potency_weight * potency_excess)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let mut temporal_cost = 0.0_f64;
        if self.temporal_scale > 0.0 && !self.temporal_modes.is_empty() {
            let Some(resp_slice) = response.as_slice() else {
                return f64::INFINITY;
            };
            let mut sum = 0.0_f64;
            for m in &self.temporal_modes {
                let (Some(&r0), Some(&r1)) = (resp_slice.get(m.idx_lo), resp_slice.get(m.idx_hi))
                else {
                    return f64::INFINITY;
                };
                let eq_at_mode = r0 + m.t * (r1 - r0);
                let res_prom = (m.prominence + eq_at_mode).max(0.0);
                let res_ratio = (res_prom / m.prominence.max(1e-6)).clamp(0.0, 4.0);
                let boost_pen = eq_at_mode.max(0.0) / m.prominence.max(1.0);
                sum += m.q_sev_sq * (res_ratio * res_ratio + boost_pen * boost_pen);
            }
            temporal_cost = self.temporal_scale * sum;
        }

        psycho_cost + temporal_cost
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
            temporal_masking_modes: &[],
            epa_flatness_regression_weight: 0.0,
        });
        let mut error = Array1::<f64>::from_vec(vec![0.1; 16]);
        error.slice_axis_inplace(ndarray::Axis(0), ndarray::Slice::new(0, None, 2));
        let response = Array1::<f64>::zeros(8);
        let summands =
            prepared.evaluate_flat_response_detailed(&response, &mut error, LossType::SpeakerFlat);
        assert_eq!(summands.base, f64::INFINITY);
    }

    #[test]
    fn prepared_epa_enforces_peak_dip_asymmetry_while_resisting_broadband_overcut() {
        use super::{PreparedObjective, PreparedObjectiveInputs};
        use crate::loss::{AsymmetricLossConfig, LossType};

        let freqs = Array1::<f64>::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 128);
        let asym = AsymmetricLossConfig {
            bass_peak_weight: 5.0,
            bass_dip_weight: 0.2,
            peak_weight: 2.0,
            dip_weight: 0.5,
            transition_freq: 200.0,
        };
        // Pre-existing +6 dB bass peak (deviation = -6 dB at 70 Hz) vs -6 dB bass dip (deviation = +6 dB)
        let peak_dev = freqs.mapv(|f| -6.0 * (-(((f / 70.0).log2()) / 0.2).powi(2)).exp());
        let dip_dev = freqs.mapv(|f| 6.0 * (-(((f / 70.0).log2()) / 0.2).powi(2)).exp());
        let build = |dev: &Array1<f64>| {
            PreparedObjective::new(&PreparedObjectiveInputs {
                freqs: &freqs,
                deviation: dev,
                srate: 48_000.0,
                min_freq: 20.0,
                max_freq: 20_000.0,
                loss_type: LossType::Epa,
                per_bin_weights: None,
                null_suppression: None,
                asymmetric_loss_config: &asym,
                audibility_deadband: None,
                smoothness_penalty: None,
                epa_config: None,
                temporal_masking_modes: &[],
                epa_flatness_regression_weight: 0.0,
            })
        };
        let zero_resp = Array1::zeros(freqs.len());
        let mut peak_err = &zero_resp - &peak_dev;
        let peak_loss = build(&peak_dev)
            .evaluate_flat_response_detailed(&zero_resp, &mut peak_err, LossType::Epa)
            .base;
        let mut dip_err = &zero_resp - &dip_dev;
        let dip_loss = build(&dip_dev)
            .evaluate_flat_response_detailed(&zero_resp, &mut dip_err, LossType::Epa)
            .base;
        assert!(
            peak_loss > 2.5 * dip_loss,
            "pre-existing bass peak must cost substantially more than pre-existing bass dip ({peak_loss} vs {dip_loss})"
        );

        // An EQ-induced -4 dB broadband hole on an initially flat response must pay
        // peak-restoring penalty rather than getting a 25:1 dip discount.
        let flat_dev = Array1::zeros(freqs.len());
        let hole_resp = Array1::from_elem(freqs.len(), -4.0);
        let mut hole_err = &hole_resp - &flat_dev;
        let hole_loss = build(&flat_dev)
            .evaluate_flat_response_detailed(&hole_resp, &mut hole_err, LossType::Epa)
            .base;
        assert!(
            hole_loss > 4.0,
            "EQ-induced -4 dB broadband over-cut must pay restoring penalty, got {hole_loss}"
        );
    }

    #[test]
    fn prepared_asymmetric_penalizes_overcut_below_pre_existing_null_floor() {
        use super::{PreparedObjective, PreparedObjectiveInputs};
        use crate::loss::{AsymmetricLossConfig, LossType};

        let freqs = Array1::<f64>::logspace(10.0, 20.0_f64.log10(), 1_000.0_f64.log10(), 64);
        let asym = AsymmetricLossConfig::default();
        // Pre-existing -20 dB suppressed narrow null everywhere (deviation = +20 dB, mask = 0).
        let null_dev = Array1::from_elem(freqs.len(), 20.0);
        let zero_mask = std::sync::Arc::new(Array1::zeros(freqs.len()));
        let prepared = PreparedObjective::new(&PreparedObjectiveInputs {
            freqs: &freqs,
            deviation: &null_dev,
            srate: 48_000.0,
            min_freq: 20.0,
            max_freq: 1_000.0,
            loss_type: LossType::SpeakerFlatAsymmetric,
            per_bin_weights: None,
            null_suppression: Some(&zero_mask),
            asymmetric_loss_config: &asym,
            audibility_deadband: None,
            smoothness_penalty: None,
            epa_config: None,
            temporal_masking_modes: &[],
            epa_flatness_regression_weight: 0.0,
        });

        // Identity (no EQ): pre-existing suppressed null stays at zero base loss.
        let zero_resp = Array1::zeros(freqs.len());
        let mut id_err = &zero_resp - &null_dev;
        let id_loss = prepared
            .evaluate_flat_response_detailed(&zero_resp, &mut id_err, LossType::SpeakerFlatAsymmetric)
            .base;
        assert!(
            id_loss.abs() < 1e-12,
            "pre-existing suppressed null must remain zero-cost at identity, got {id_loss}"
        );

        // Over-cutting -5 dB deeper into the suppressed null must pay peak-equivalent penalty,
        // never zero.
        let cut_resp = Array1::from_elem(freqs.len(), -5.0);
        let mut cut_err = &cut_resp - &null_dev;
        let cut_loss = prepared
            .evaluate_flat_response_detailed(&cut_resp, &mut cut_err, LossType::SpeakerFlatAsymmetric)
            .base;
        assert!(
            cut_loss > 5.0,
            "EQ-induced -5 dB over-cut into a suppressed null must be penalized, got {cut_loss}"
        );
    }
}
