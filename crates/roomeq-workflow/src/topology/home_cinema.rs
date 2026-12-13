#[cfg(test)]
use helpers::embedded_convolution_irs;
#[cfg(test)]
use helpers::{
    configured_crossover_phase_advisories, protected_main_target_preservation,
    supporting_only_home_cinema_result, with_sub_crossover_alignment,
};
#[cfg(test)]
use main::main_preeq_lower_bound;
#[cfg(test)]
use math_audio_iir_fir::{Biquad, BiquadFilterType};
#[cfg(test)]
use physical::physical_sub_speaker_config;
#[cfg(test)]
use roomeq_engine::topology::complex_sum_mains;

#[cfg(test)]
use roomeq_engine::bass_management as engine_bass_management;
#[cfg(test)]
use roomeq_engine::bass_management::joint_bass_management_report_from_parts;
#[cfg(test)]
use roomeq_engine::topology::{
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve,
};

pub(crate) use apply::recalibrate_post_dsp_levels;
pub(crate) use consts::CROSSOVER_CANCELLATION_UNASSESSED_ADVISORY;
pub(crate) use consts::crossover_timing_refused;
pub(super) use home_cinema_executor::HomeCinemaExecutor;
pub(crate) use main::main_level_alignment_band;
pub(crate) use reconstruct::reconstruct_deployed_snapshot_best_effort;
pub(crate) use reconstruct::reconstruct_deployed_source_curves;
pub(crate) use reconstruct::reconstruct_deployed_source_curves_unenforced;
pub(crate) use reconstruct::reconstruct_deployed_source_curves_with_evidence;
pub use post_eq::routed_sub_training_gain_adjust_db;
pub use reconstruct::reconstruct_deployed_source_curves_with_ir_provider;
pub use reconstruct::reconstruct_deployed_source_curves_with_ir_provider_and_evidence;
pub(crate) use role_splice_outcome::collect_routed_splice_outcomes;
pub(crate) use types::RoleSpliceOutcome;

mod fir_latency;

#[path = "home_cinema/apply.rs"]
mod apply;
#[path = "home_cinema/assemble_cinema.rs"]
mod assemble_cinema;
#[path = "home_cinema/consts.rs"]
mod consts;
#[path = "home_cinema/crossover_solve.rs"]
mod crossover_solve;
#[path = "home_cinema/helpers.rs"]
mod helpers;
#[path = "home_cinema/home_cinema_executor.rs"]
mod home_cinema_executor;
#[path = "home_cinema/is.rs"]
mod is;
#[path = "home_cinema/main.rs"]
mod main;
#[path = "home_cinema/no_sub.rs"]
mod no_sub;
#[path = "home_cinema/optimize.rs"]
mod optimize;
#[path = "home_cinema/physical.rs"]
mod physical;
#[path = "home_cinema/post.rs"]
mod post;
#[path = "home_cinema/post_eq.rs"]
mod post_eq;
#[path = "home_cinema/pre_eq.rs"]
mod pre_eq;
#[path = "home_cinema/realize.rs"]
mod realize;
#[path = "home_cinema/reconstruct.rs"]
mod reconstruct;
#[path = "home_cinema/role_splice_outcome.rs"]
mod role_splice_outcome;
#[path = "home_cinema/splice_safety.rs"]
mod splice_safety;
#[path = "home_cinema/stage.rs"]
mod stage;
#[path = "home_cinema/stereo.rs"]
mod stereo;
#[cfg(test)]
#[path = "home_cinema/tests.rs"]
mod tests;
#[path = "home_cinema/types.rs"]
mod types;
