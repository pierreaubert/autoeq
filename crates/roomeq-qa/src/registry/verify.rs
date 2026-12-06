
use super::helpers::speaker_has_multi_measurement;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{RoomConfig, SpeakerConfig, SubwooferStrategy, SystemModel};

/// Assert that a loaded effective config actually activates each structural
/// feature claimed by its registry entry.
pub fn verify_config_claims(config: &RoomConfig, claims: &[String]) -> Vec<String> {
    let mut failures = Vec::new();
    let system = config.system.as_ref();
    let has_sub = system.and_then(|value| value.subwoofers.as_ref()).is_some();
    for claim in claims {
        let satisfied = match claim.as_str() {
            "cardioid" => config
                .speakers
                .values()
                .any(|speaker| matches!(speaker, SpeakerConfig::Cardioid(_))),
            "mso" => config
                .speakers
                .values()
                .any(|speaker| matches!(speaker, SpeakerConfig::MultiSub(_)))
                || system
                    .and_then(|value| value.subwoofers.as_ref())
                    .is_some_and(|value| value.config == SubwooferStrategy::Mso),
            "four_subwoofers" => system
                .and_then(|value| value.subwoofers.as_ref())
                .is_some_and(|subwoofers| subwoofers.outputs.len() >= 4)
                || config.speakers.values().any(|speaker| {
                    matches!(speaker, SpeakerConfig::MultiSub(group) if group.subwoofers.len() >= 4)
                }),
            "speaker_group" => config.speakers.values().any(|speaker| {
                matches!(speaker, SpeakerConfig::Group(_) | SpeakerConfig::Topology(_))
            }),
            "multi_measurement" | "multi_seat" => config
                .speakers
                .values()
                .any(speaker_has_multi_measurement),
            "bass_management" => has_sub,
            "home_cinema" | "surround" => system
                .is_some_and(|value| value.model == SystemModel::HomeCinema),
            "height_channels" => system.is_some_and(|value| {
                value.speakers.keys().any(|role| {
                    let role = role.to_ascii_uppercase();
                    role.starts_with('T') || role.contains("HEIGHT")
                })
            }),
            "stereo" => system.is_some_and(|value| value.model == SystemModel::Stereo),
            "full_range" => !has_sub,
            "multi_sub" => config
                .speakers
                .values()
                .any(|speaker| matches!(speaker, SpeakerConfig::MultiSub(_)))
                || system
                    .and_then(|value| value.subwoofers.as_ref())
                    .is_some_and(|value| value.config == SubwooferStrategy::Mso),
            // Home-cinema entries carry these as explicit runtime expectations;
            // validate_home_cinema_result checks the corresponding stage/report.
            "lfe_only"
            | "redirected_bass"
            | "linear_phase_fir"
            | "kirkeby_fir"
            | "hybrid"
            | "mixed_phase"
            | "adaptive_allpass"
            | "height_alignment"
            | "channel_matching"
            | "timing_alignment"
            | "excursion_protection"
            | "schroeder_split"
            | "modal_basis" => true,
            other => {
                failures.push(format!("unsupported structural claim '{other}'"));
                continue;
            }
        };
        if !satisfied {
            failures.push(format!("claimed feature '{claim}' is not active"));
        }
    }
    failures
}

/// Verify runtime evidence for claims whose activation is observable only
/// after the workflow executes.
pub fn verify_result_claims(result: &RoomOptimizationResult, claims: &[String]) -> Vec<String> {
    let mut failures = Vec::new();
    for claim in claims {
        let satisfied = match claim.as_str() {
            "cardioid" | "mso" | "four_subwoofers" | "speaker_group" => {
                result.channels.values().any(|chain| {
                    chain
                        .drivers
                        .as_ref()
                        .is_some_and(|drivers| drivers.len() >= 2)
                })
            }
            "bass_management" => result
                .metadata
                .bass_management
                .as_ref()
                .is_some_and(|report| report.enabled),
            "home_cinema" | "surround" | "height_channels" => {
                result.metadata.home_cinema_layout.is_some()
            }
            "multi_seat" => {
                result.metadata.multi_seat_coverage.is_some()
                    || result.metadata.multi_seat_correction.is_some()
            }
            // These are input-shape claims and were already checked before run.
            "multi_measurement" | "stereo" | "full_range" => true,
            // Home-cinema claims are checked against their typed runtime
            // expectations by validate_home_cinema_result.
            "lfe_only"
            | "redirected_bass"
            | "linear_phase_fir"
            | "kirkeby_fir"
            | "hybrid"
            | "mixed_phase"
            | "adaptive_allpass"
            | "height_alignment"
            | "channel_matching"
            | "timing_alignment"
            | "excursion_protection"
            | "schroeder_split"
            | "modal_basis"
            | "multi_sub" => true,
            other => {
                failures.push(format!("unsupported runtime claim '{other}'"));
                continue;
            }
        };
        if !satisfied {
            failures.push(format!(
                "claimed feature '{claim}' produced no runtime evidence"
            ));
        }
    }
    failures
}
