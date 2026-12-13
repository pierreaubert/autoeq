use crate::PeqModel;
use crate::optim::helpers::{
    apply_audibility_deadband, apply_multiscale_audibility_deadband, compute_smoothness_penalty,
    maybe_smooth_error,
};
use crate::x2peq::{PrecomputedFreqGrid, x2spl, x2spl_into_precomputed};
use ndarray::Array1;
use std::cell::RefCell;

struct ContextPeqScratch {
    fingerprint: (usize, u64, u64, u64, u64),
    grid: Option<PrecomputedFreqGrid>,
    peq: crate::iir::Peq,
}

thread_local! {
    static CONTEXT_PEQ_SCRATCH: RefCell<ContextPeqScratch> = const {
        RefCell::new(ContextPeqScratch {
            fingerprint: (0, 0, 0, 0, 0),
            grid: None,
            peq: Vec::new(),
        })
    };
}

/// Shared evaluation context passed to every [`super::Objective`] strategy.
///
/// This struct borrows data from [`crate::optim::ObjectiveData`] so that the
/// strategy implementations do not need to know about the full god object.
#[derive(Debug, Clone, Copy)]
pub struct ObjectiveContext<'a> {
    /// Frequency grid for evaluation.
    pub freqs: &'a Array1<f64>,
    /// Target SPL curve.
    pub target: &'a Array1<f64>,
    /// Deviation curve (`target - input`).
    pub deviation: &'a Array1<f64>,
    /// Sample rate in Hz.
    pub srate: f64,
    /// PEQ parameter layout.
    pub peq_model: PeqModel,
    /// Minimum frequency for evaluation.
    pub min_freq: f64,
    /// Maximum frequency for evaluation.
    pub max_freq: f64,
    /// Whether to apply 1/N octave smoothing to the error curve.
    pub smooth: bool,
    /// Smoothing resolution as 1/N octave.
    pub smooth_n: usize,
    /// Optional JND deadband applied to residual errors.
    pub audibility_deadband: Option<&'a crate::roomeq::AudibilityDeadbandConfig>,
    /// Optional TV² smoothness regularizer on the correction curve.
    pub smoothness_penalty: Option<&'a crate::optim::SmoothnessPenaltyConfig>,
}

impl ObjectiveContext<'_> {
    /// Compute the cascaded PEQ magnitude response for `x` on the context grid.
    pub fn peq_spl(&self, x: &[f64]) -> Array1<f64> {
        let Some(slice) = self.freqs.as_slice() else {
            return x2spl(self.freqs, x, self.srate, self.peq_model);
        };
        let n = slice.len();
        if n == 0 {
            return Array1::zeros(0);
        }
        let fp = (
            n,
            slice[0].to_bits(),
            slice[n / 2].to_bits(),
            slice[n - 1].to_bits(),
            self.srate.to_bits(),
        );
        CONTEXT_PEQ_SCRATCH.with(|slot| {
            let mut scratch = slot.borrow_mut();
            if scratch.fingerprint != fp || scratch.grid.is_none() {
                scratch.grid = Some(PrecomputedFreqGrid::new(slice, self.srate));
                scratch.fingerprint = fp;
            }
            let mut out = Array1::zeros(n);
            let ContextPeqScratch { grid, peq, .. } = &mut *scratch;
            x2spl_into_precomputed(
                grid.as_ref().expect("precomputed context grid"),
                x,
                self.srate,
                self.peq_model,
                peq,
                &mut out,
            );
            out
        })
    }

    /// Optionally smooth an error curve using the context smoothing settings.
    pub fn smooth_error(&self, error: Array1<f64>) -> Array1<f64> {
        maybe_smooth_error(self.freqs, error, self.smooth, self.smooth_n)
    }

    /// Apply the configured audibility deadband to an error curve.
    pub fn apply_deadband(&self, error: &Array1<f64>) -> Array1<f64> {
        apply_audibility_deadband(
            self.freqs,
            error,
            self.min_freq,
            self.max_freq,
            self.audibility_deadband,
        )
    }

    /// Apply the smooth multiscale (broadband vs local ERB) JND deadband.
    pub fn apply_multiscale_deadband(&self, error: &Array1<f64>) -> Array1<f64> {
        let Some(cfg) = self.audibility_deadband else {
            return error.clone();
        };
        if !cfg.enabled {
            return error.clone();
        }
        let broad_db = cfg.mid_db.min(0.25).max(0.0);
        let local_db = cfg.bass_db.max(cfg.mid_db).max(cfg.treble_db);
        apply_multiscale_audibility_deadband(
            self.freqs,
            error,
            self.min_freq,
            self.max_freq,
            broad_db,
            local_db,
        )
    }

    /// Compute the smoothness penalty for a PEQ magnitude response.
    pub fn smoothness_penalty(&self, peq_spl: &Array1<f64>) -> f64 {
        self.smoothness_penalty
            .map(|cfg| {
                compute_smoothness_penalty(peq_spl, self.freqs, self.min_freq, self.max_freq, cfg)
            })
            .unwrap_or(0.0)
    }
}
