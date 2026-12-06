use crate::loss::{
    HeadphoneLossData, PreparedFlatLoss, SpeakerLossData, headphone_loss_slices, speaker_score_loss,
};
use crate::optim::loss::{Objective, ObjectiveContext};
use ndarray::Array1;
use std::borrow::Cow;

/// Deadbanded error without cloning when no deadband is configured.
fn deadbanded<'a>(ctx: &ObjectiveContext, error: Cow<'a, Array1<f64>>) -> Cow<'a, Array1<f64>> {
    match ctx.audibility_deadband {
        Some(config) if config.enabled => Cow::Owned(ctx.apply_deadband(&error)),
        _ => error,
    }
}

/// Speaker preference-score objective for [`LossType::SpeakerScore`].
///
/// The flatness term reuses the fixed-grid prepared kernel built once
/// per objective (same values as the allocating `flat_loss` helper,
/// pinned by parity tests) instead of rebuilding in-range arrays on
/// every evaluation.
#[derive(Debug, Clone)]
pub struct SpeakerScoreStrategy {
    pub score_data: SpeakerLossData,
    pub flat: std::sync::Arc<PreparedFlatLoss>,
}

impl Objective for SpeakerScoreStrategy {
    fn compute(&self, x: &[f64], ctx: &ObjectiveContext) -> f64 {
        self.compute_response(&ctx.peq_spl(x), ctx)
            .expect("scalar response objective")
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
        let s = speaker_score_loss(&self.score_data, ctx.freqs, peq_spl);
        let error = deadbanded(ctx, Cow::Owned(error));
        let p = self.flat.evaluate(&error) / 3.0;
        // SpeakerScore fitness: minimize (100 - score + flatness/3 + smoothness)
        Some(100.0 - s + p + ctx.smoothness_penalty(peq_spl))
    }

    fn preference_score(
        &self,
        peq_spl: &ndarray::Array1<f64>,
        ctx: &ObjectiveContext,
    ) -> Option<f64> {
        Some(speaker_score_loss(&self.score_data, ctx.freqs, peq_spl))
    }
}

/// Headphone preference-score objective for [`LossType::HeadphoneScore`].
#[derive(Debug, Clone)]
pub struct HeadphoneScoreStrategy {
    pub data: HeadphoneLossData,
    pub flat: std::sync::Arc<PreparedFlatLoss>,
}

impl HeadphoneScoreStrategy {
    fn smoothed_error(&self, peq_spl: &Array1<f64>, ctx: &ObjectiveContext) -> Array1<f64> {
        let (should_smooth, smooth_n) = if self.data.smooth {
            (true, self.data.smooth_n)
        } else if ctx.smooth {
            (true, ctx.smooth_n)
        } else {
            (false, 0)
        };
        crate::optim::helpers::maybe_smooth_error(
            ctx.freqs,
            peq_spl - ctx.deviation,
            should_smooth,
            smooth_n,
        )
    }
}

impl Objective for HeadphoneScoreStrategy {
    fn compute(&self, x: &[f64], ctx: &ObjectiveContext) -> f64 {
        self.compute_response(&ctx.peq_spl(x), ctx)
            .expect("scalar response objective")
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
        let error = self.smoothed_error(peq_spl, ctx);
        let error = deadbanded(ctx, Cow::Owned(error));
        let s = headphone_loss_slices(ctx.freqs, &error);
        let p = self.flat.evaluate(&error);
        // HeadphoneScore fitness: minimize (1000 - score + flatness*20 + smoothness)
        Some(1000.0 - s + p * 20.0 + ctx.smoothness_penalty(peq_spl))
    }

    fn preference_score(
        &self,
        peq_spl: &ndarray::Array1<f64>,
        ctx: &ObjectiveContext,
    ) -> Option<f64> {
        let error = self.smoothed_error(peq_spl, ctx);
        let error = deadbanded(ctx, Cow::Owned(error));
        Some(headphone_loss_slices(ctx.freqs, &error))
    }
}
