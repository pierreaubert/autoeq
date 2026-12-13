use crate::loss::AsymmetricLossConfig;
use crate::loss::epa::score::{EpaConfig, TemporalMaskingMode};
use crate::optim::loss::{Objective, ObjectiveContext};
use crate::optim::prepared_objective::PreparedEpaLoss;

/// EPA perceptual objective for [`LossType::Epa`].
#[derive(Debug, Clone)]
pub struct EpaStrategy {
    pub config: EpaConfig,
    pub asymmetric_config: AsymmetricLossConfig,
    pub temporal_masking_modes: Vec<TemporalMaskingMode>,
}

impl Objective for EpaStrategy {
    fn compute(&self, x: &[f64], ctx: &ObjectiveContext) -> f64 {
        self.compute_response(&ctx.peq_spl(x), ctx)
            .unwrap_or(f64::INFINITY)
    }

    fn compute_response(
        &self,
        peq_spl: &ndarray::Array1<f64>,
        ctx: &ObjectiveContext,
    ) -> Option<f64> {
        if peq_spl.len() != ctx.freqs.len()
            || peq_spl.len() != ctx.deviation.len()
            || peq_spl.iter().any(|value| !value.is_finite())
        {
            return Some(f64::INFINITY);
        }
        let error = peq_spl - ctx.deviation;
        let error = ctx.apply_deadband(&error);
        let Some(error_slice) = error.as_slice() else {
            return Some(f64::INFINITY);
        };
        let deadband_thresholds: Option<Vec<f64>> = ctx
            .audibility_deadband
            .filter(|cfg| cfg.enabled)
            .map(|cfg| {
                ctx.freqs
                    .iter()
                    .map(|&freq| {
                        if freq < ctx.min_freq
                            || freq > ctx.max_freq
                            || (cfg.disable_below_schroeder && freq < cfg.schroeder_hz)
                        {
                            0.0
                        } else {
                            crate::optim::helpers::audibility_deadband_threshold(freq, cfg)
                        }
                    })
                    .collect()
            });
        let prepared = PreparedEpaLoss::new(
            ctx.freqs,
            ctx.deviation,
            ctx.min_freq,
            ctx.max_freq,
            Some(&self.config),
            &self.asymmetric_config,
            None,
            deadband_thresholds.as_deref(),
            None,
            &self.temporal_masking_modes,
        );
        let loss = prepared.evaluate_spectral(&error)
            + prepared.evaluate_psycho_and_temporal(error_slice, peq_spl);
        Some(loss + ctx.smoothness_penalty(peq_spl))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PeqModel;
    use crate::loss::epa::score::epa_flatness;
    use ndarray::Array1;

    #[test]
    fn epa_strategy_steers_bark_coloration_and_ssir_temporal_modes() {
        let freqs = Array1::<f64>::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 128);
        let target = Array1::from_elem(freqs.len(), 75.0);
        // Zero deviation -> exact target match yields zero flatness & zero Bark coloration
        let zero_dev = Array1::zeros(freqs.len());
        let config = EpaConfig::default();
        let strategy = EpaStrategy {
            config: config.clone(),
            asymmetric_config: AsymmetricLossConfig::symmetric(),
            temporal_masking_modes: Vec::new(),
        };
        let zero_ctx = ObjectiveContext {
            freqs: &freqs,
            target: &target,
            deviation: &zero_dev,
            srate: 48_000.0,
            peq_model: PeqModel::Pk,
            min_freq: 20.0,
            max_freq: 20_000.0,
            smooth: false,
            smooth_n: 3,
            audibility_deadband: None,
            smoothness_penalty: None,
        };
        let zero_loss = strategy
            .compute_response(&Array1::zeros(freqs.len()), &zero_ctx)
            .unwrap();
        assert!(
            zero_loss < 1e-12,
            "exact target match must have zero EPA loss, got {zero_loss}"
        );

        // A protruding room mode adds Bark psychoacoustic + SSIR temporal-masking cost
        // above pure ERB spectral flatness, and cutting the mode reduces total loss.
        let deviation = freqs.mapv(|f| -8.0 * (-(((f / 80.0).log2()) / 0.2).powi(2)).exp());
        let ctx = ObjectiveContext {
            deviation: &deviation,
            ..zero_ctx
        };
        let flatness_only = epa_flatness(
            &freqs,
            &(&Array1::zeros(freqs.len()) - &deviation),
            20.0,
            20_000.0,
            &config,
        );
        let with_mode = EpaStrategy {
            config: config.clone(),
            asymmetric_config: AsymmetricLossConfig::symmetric(),
            temporal_masking_modes: vec![TemporalMaskingMode {
                frequency: 80.0,
                q: 8.0,
                prominence_db: 8.0,
                temporal_severity_db: 6.0,
            }],
        };
        let no_cut_loss = with_mode
            .compute_response(&Array1::zeros(freqs.len()), &ctx)
            .unwrap();
        let cut_response = deviation.clone();
        let cut_loss = with_mode.compute_response(&cut_response, &ctx).unwrap();
        assert!(
            no_cut_loss > flatness_only,
            "protruding Bark mode + SSIR ringing must exceed flatness-only ({no_cut_loss} vs {flatness_only})"
        );
        assert!(
            cut_loss < 0.05 && cut_loss < no_cut_loss,
            "cutting the ringing mode must reduce EPA loss ({cut_loss} vs {no_cut_loss})"
        );
    }
}
