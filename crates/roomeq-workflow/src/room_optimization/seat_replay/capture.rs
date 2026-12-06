
use super::helpers::measured;
use super::types::PhysicalMeasurementContributor;
pub use crate::evidence_intake::Capture;
use crate::evidence_intake::capture_training_impl;
use crate::evidence_intake::receipt::Receipt as IntakeReceipt;
use roomeq_model::{Curve, Result, RoomConfig};
use std::collections::{BTreeMap, HashMap};

pub(crate) fn capture_with_receipt(
    config: &RoomConfig,
    held_out: &HashMap<String, Vec<Curve>>,
) -> Result<(Vec<Capture>, roomeq_model::StageOutcome)> {
    let mut receipt = IntakeReceipt::default();
    let captures = capture_training_impl(config, Some(&mut receipt))?;
    // Stable ordering makes retained identity independent of HashMap iteration.
    let held_out: BTreeMap<_, _> = held_out.iter().collect();
    for (channel, curves) in held_out {
        receipt.record(
            "held_out",
            None,
            &Capture {
                channel: channel.clone(),
                driver: None,
                curves: curves.clone(),
                seat_labels: None,
            },
            Default::default(),
        )?;
    }
    Ok((captures, receipt.into_stage()))
}

pub(super) fn capture_measurement_contributors(
    physical: &BTreeMap<String, Vec<Curve>>,
    outputs: &[String],
    seat: usize,
) -> Result<Vec<PhysicalMeasurementContributor>> {
    outputs
        .iter()
        .map(|output| {
            Ok(PhysicalMeasurementContributor {
                physical_output: output.clone(),
                measured_curve: measured(physical, output, seat)?.clone(),
            })
        })
        .collect()
}
