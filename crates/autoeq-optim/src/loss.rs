//! AutoEQ - A library for audio equalization and filter optimization
//! Loss functions and types for AutoEQ optimizer
//!
//! Copyright (C) 2025-2026 Pierre Aubert pierre(at)spinorama(dot)org
//!
//! This program is free software: you can redistribute it and/or modify
//! it under the terms of the GNU General Public License as published by
//! the Free Software Foundation, either version 3 of the License, or
//! (at your option) any later version.
//!
//! This program is distributed in the hope that it will be useful,
//! but WITHOUT ANY WARRANTY; without even the implied warranty of
//! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//! GNU General Public License for more details.
//!
//! You should have received a copy of the GNU General Public License
//! along with this program.  If not, see <https://www.gnu.org/licenses/>.

pub mod asymmetric;
pub mod bass_boost;
pub mod drivers;
pub mod enhanced_weights;
pub mod epa;
pub mod flat;
pub mod headphone;
pub mod joint_multisub;
pub mod multisub;
pub mod perceptual_room_score;
pub mod phase_aware;
pub mod slope;
pub mod speaker;
pub mod types;

pub use asymmetric::{
    AsymmetricLossConfig, PreparedAsymmetricLoss, flat_loss_asymmetric, weighted_mse_asymmetric,
};
pub use drivers::{
    CrossoverType, DriverMeasurement, DriversLossData, compute_drivers_combined_response,
    compute_drivers_combined_response_complex, compute_per_driver_responses, drivers_flat_loss,
};
pub use flat::{
    PreparedFlatLoss, flat_loss, headphone_hf_max_boost_envelope, headphone_hf_max_q,
    headphone_hf_uncertainty_weight,
};
pub use headphone::{headphone_loss, headphone_loss_slices, headphone_loss_with_target};
pub use joint_multisub::{JointSubComponents, JointSubWeights, joint_multisub_loss};
pub use multisub::multisub_flat_loss;
pub use perceptual_room_score::{
    DEFAULT_REFERENCE_PHON, ModalDecayObservation, PerceptualRoomScoreInput, PerceptualRoomScoreV2,
    PerceptualScoreWeights, compute_perceptual_room_score_v2, fazenda_music_t60_threshold_s,
    room_group_delay_jnd_ms,
};
pub use slope::{
    calculate_standard_deviation_in_range, curve_slope_per_octave_in_range,
    regression_slope_per_octave_in_range,
};
pub use speaker::{mixed_loss, speaker_score_loss};
pub use types::{HeadphoneLossData, LossType, SpeakerLossData, is_peq_layout_loss};
