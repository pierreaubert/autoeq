
use super::super::{MeasurementRef, MeasurementSource};
use super::helpers::phase_confidence_of;
use super::types::SeatProvenance;
use crate::Curve;

pub(super) fn seat_for_ref(measurement: &MeasurementRef, index: usize) -> SeatProvenance {
    SeatProvenance {
        seat_id: measurement
            .name()
            .map(String::from)
            .unwrap_or_else(|| format!("seat-{index}")),
        source_path: measurement.path().map(|path| path.display().to_string()),
        ..Default::default()
    }
}

pub(super) fn seats_for_aligned(
    source: &MeasurementSource,
    curves: &[Curve],
) -> Vec<SeatProvenance> {
    let mut seats: Vec<SeatProvenance> = match source {
        MeasurementSource::Single(s) => vec![seat_for_ref(&s.measurement, 0)],
        MeasurementSource::Multiple(m) => m
            .measurements
            .iter()
            .enumerate()
            .map(|(index, measurement)| seat_for_ref(measurement, index))
            .collect(),
        MeasurementSource::InMemory(_) => vec![SeatProvenance {
            seat_id: "seat-0".to_string(),
            ..Default::default()
        }],
        MeasurementSource::InMemoryMultiple(_) => (0..curves.len())
            .map(|index| SeatProvenance {
                seat_id: format!("seat-{index}"),
                ..Default::default()
            })
            .collect(),
    };
    for (seat, curve) in seats.iter_mut().zip(curves) {
        seat.phase_confidence = phase_confidence_of(curve);
    }
    seats
}
