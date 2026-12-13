use crate::loss::drivers::drivers_flat_loss_from_response;
use crate::loss::multisub::multisub_flat_loss_from_response;
use crate::loss::{DriversLossData, compute_drivers_combined_response};
use crate::optim::loss::{Objective, ObjectiveContext};

/// Mode selector for the driver/subwoofer objective.
#[derive(Debug, Clone, Copy)]
pub enum DriversMode {
    /// Multi-driver crossover optimization.
    Flat,
    /// Multi-subwoofer gain/delay optimization.
    MultiSub,
}

/// Multi-driver / multi-subwoofer objective for [`LossType::DriversFlat`] and
/// [`LossType::MultiSubFlat`].
#[derive(Debug, Clone)]
pub struct DriversStrategy {
    pub data: DriversLossData,
    pub mode: DriversMode,
    pub fixed_crossover_freqs: Option<Vec<f64>>,
}

impl Objective for DriversStrategy {
    fn compute(&self, x: &[f64], ctx: &ObjectiveContext) -> f64 {
        let n_drivers = self.data.drivers.len();
        let gains = &x[0..n_drivers];
        let delays = &x[n_drivers..2 * n_drivers];

        match self.mode {
            DriversMode::Flat => {
                let xover_owned;
                let xover_freqs: &[f64] = if let Some(ref fixed) = self.fixed_crossover_freqs {
                    fixed.as_slice()
                } else {
                    xover_owned = x[2 * n_drivers..]
                        .iter()
                        .map(|f| 10.0_f64.powf(*f))
                        .collect::<Vec<f64>>();
                    &xover_owned
                };
                let combined = compute_drivers_combined_response(
                    &self.data,
                    gains,
                    xover_freqs,
                    Some(delays),
                    ctx.srate,
                );
                let base = drivers_flat_loss_from_response(
                    &self.data,
                    &combined,
                    ctx.min_freq,
                    ctx.max_freq,
                );
                base + ctx.smoothness_penalty(&combined)
            }
            DriversMode::MultiSub => {
                let combined = compute_drivers_combined_response(
                    &self.data,
                    gains,
                    &[],
                    Some(delays),
                    ctx.srate,
                );
                let base = multisub_flat_loss_from_response(
                    &self.data,
                    &combined,
                    gains,
                    ctx.min_freq,
                    ctx.max_freq,
                );
                base + ctx.smoothness_penalty(&combined)
            }
        }
    }
}
