
use super::helpers::configured_group_frequency_bounds;
use roomeq_model::RoomConfig;

pub(super) fn joint_group_frequency_bounds(
    config: &RoomConfig,
    group_id: &str,
    current_frequency_hz: f64,
) -> (f64, f64) {
    if let Some(bounds) = configured_group_frequency_bounds(config, group_id) {
        return bounds;
    }

    let octave = 2.0_f64.sqrt();
    let role_bounds = if group_id == "height" {
        (60.0, 200.0)
    } else {
        (40.0, 160.0)
    };
    let minimum = (current_frequency_hz / octave).clamp(role_bounds.0, role_bounds.1);
    let maximum = (current_frequency_hz * octave).clamp(minimum, role_bounds.1);
    (minimum, maximum)
}
