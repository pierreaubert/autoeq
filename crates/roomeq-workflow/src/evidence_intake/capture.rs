
use super::helpers::seat_labels;
use super::types::Capture;
use super::types::SourceCapture;
use roomeq_model::{AutoeqError, RoomConfig, SpeakerConfig};
use std::collections::BTreeMap;

pub(super) fn capture_invalid(message: impl Into<String>) -> AutoeqError {
    AutoeqError::InvalidMeasurement {
        message: message.into(),
    }
}

pub fn capture_training(config: &RoomConfig) -> roomeq_model::Result<Vec<Capture>> {
    capture_training_impl(config, None)
}

pub(crate) fn capture_training_impl(
    config: &RoomConfig,
    mut receipt: Option<&mut crate::evidence_intake::receipt::Receipt>,
) -> roomeq_model::Result<Vec<Capture>> {
    let roles: BTreeMap<String, String> = match &config.system {
        Some(system) => {
            let mut roles: BTreeMap<String, String> = system
                .speakers
                .iter()
                .map(|(a, b)| (a.clone(), b.clone()))
                .collect();
            if let Some(subwoofers) = system.subwoofers.as_ref() {
                roles.extend(
                    subwoofers
                        .outputs
                        .iter()
                        .map(|output| (output.id.clone(), output.speaker.clone())),
                );
            }
            roles
        }
        None => config
            .speakers
            .keys()
            .map(|name| (name.clone(), name.clone()))
            .collect(),
    };
    let mut captures = Vec::new();
    for (role, key) in roles {
        let speaker = config
            .speakers
            .get(&key)
            .ok_or_else(|| capture_invalid(format!("unknown measurement '{key}'")))?;
        let mut sources: Vec<SourceCapture<'_>> = match speaker {
            SpeakerConfig::Single(source) => vec![(None, source)],
            SpeakerConfig::Topology(topology) => topology
                .drivers
                .iter()
                .enumerate()
                .map(|(i, d)| (Some((Some(d.id.clone()), i)), &d.measurement))
                .collect(),
            SpeakerConfig::MultiSub(group) => group
                .subwoofers
                .iter()
                .enumerate()
                .map(|(i, source)| (Some((None, i)), source))
                .collect(),
            SpeakerConfig::Dba(group) => group
                .front
                .iter()
                .chain(&group.rear)
                .enumerate()
                .map(|(i, source)| (Some((None, i)), source))
                .collect(),
            SpeakerConfig::Cardioid(group) => vec![
                (Some((None, 0)), &group.front),
                (Some((None, 1)), &group.rear),
            ],
            SpeakerConfig::Group(group) => group
                .measurements
                .iter()
                .enumerate()
                .map(|(i, source)| (Some((None, i)), source))
                .collect(),
            // The primary loudspeaker remains a physical room-seat branch and
            // must participate in final replay. The supporting signal is a
            // generated, delayed/decorrelated source; it has no independent
            // room-seat measurement in this configuration, so it is deliberately
            // not treated as additional seat evidence.
            SpeakerConfig::SupportingSource(group) => vec![(None, &group.primary)],
        };
        // A v3 grouped sub measurement may be referenced by one declaration
        // per physical output. Assign each declaration its own branch instead
        // of loading the complete group again under every output name.
        if matches!(
            speaker,
            SpeakerConfig::MultiSub(_) | SpeakerConfig::Dba(_) | SpeakerConfig::Cardioid(_)
        ) && let Some(subwoofers) = config
            .system
            .as_ref()
            .and_then(|system| system.subwoofers.as_ref())
        {
            let outputs: Vec<_> = subwoofers
                .outputs
                .iter()
                .filter(|output| output.speaker == key)
                .collect();
            if outputs.len() > 1
                && let Some(index) = outputs.iter().position(|output| output.id == role)
            {
                if outputs.len() != sources.len() {
                    return Err(capture_invalid(
                        "physical sub output declarations must cover every grouped capture branch",
                    ));
                }
                sources = vec![(None, sources[index].1)];
            }
        }
        for (driver, source) in sources {
            // Retain native support, grids, levels, and auxiliary evidence.
            // Alignment belongs to the later physical-branch summation, not
            // capture retention. Parsed responses are not raw recordings.
            let curves = autoeq_measurements::read::load_source_unaligned(source)
                .map_err(|error| capture_invalid(format!("{error:#}")))?;
            for curve in &curves {
                curve.validate("final-seat raw capture")?;
            }
            if matches!(speaker, SpeakerConfig::Group(_)) && curves.len() > 1 {
                return Err(capture_invalid(
                    "multi-seat legacy driver groups require explicit topology IDs for final replay",
                ));
            }
            let capture = Capture {
                channel: role.clone(),
                driver,
                curves,
                seat_labels: seat_labels(source),
            };
            if let Some(receipt) = receipt.as_deref_mut() {
                receipt.record("training", Some(&key), &capture, source.provenance())?;
            }
            captures.push(capture);
        }
    }
    Ok(captures)
}
