//! Ideal + deformation round-trip QA: reconstruct a known-perfect response.
//!
//! Each case starts from a ground-truth ideal, deforms it with a few
//! parametric peaks plus light noise ([`roomeq_model::synthetic::roundtrip`]), runs
//! the production [`roomeq_workflow::optimize_room`] path once with a fixed
//! seed (no median-seed search: these cases must be fast and deterministic),
//! and asserts the corrected response matches the ideal in-band.
//!
//! Failing modes this catches (beyond "score improved"):
//! - main/sub role reversal and misrouted bass (2.1 / 5.1),
//! - cross-channel leakage and channel indexing bugs (distinct peaks/channel),
//! - invented corrections on flat inputs (identity case),
//! - joint-sub and seat-aggregation bugs (MSO / multiseat cases).
//!
//! Failure diagnostics (env-gated, off by default): `ROUNDTRIP_STAGES=1`
//! prints stage outcomes, acceptance, published keys, DSP chains, and
//! per-channel biquads; `ROUNDTRIP_SPLICE=1` prints deployed-vs-ideal curves
//! across 40-150 Hz; `ROUNDTRIP_GRADE=1` prints grading band statistics.
//! `ROUNDTRIP_DIAGNOSTICS=<directory>` retains the production finalization trace.


use autoeq_core::MeasurementProvenance;
use autoeq_core::ProvenanceCaptureKind;
use roomeq_model::Curve;
use roomeq_model::InlineMeasurement;
use roomeq_model::MeasurementMultiple;
use roomeq_model::MeasurementRef;
use roomeq_model::MeasurementSingle;
use roomeq_model::MeasurementSource;
use roomeq_model::RoomConfig;
use roomeq_model::synthetic::RoundtripCase;
use std::collections::HashMap;

#[path = "roundtrip/consts.rs"]
mod consts;
#[path = "roundtrip/helpers.rs"]
mod helpers;
#[path = "roundtrip/roundtrip_report.rs"]
mod roundtrip_report;
#[path = "roundtrip/run.rs"]
mod run;
#[cfg(test)]
#[path = "roundtrip/tests.rs"]
mod tests;
#[path = "roundtrip/types.rs"]
mod types;

use consts::ROUNDTRIP_TIMING_REF;

fn roundtrip_provenance() -> MeasurementProvenance {
    MeasurementProvenance {
        capture_kind: ProvenanceCaptureKind::StationaryIr,
        timing_reference_id: Some(ROUNDTRIP_TIMING_REF.to_string()),
        ..Default::default()
    }
}

fn roundtrip_inline(curve: &Curve, name: &str) -> MeasurementRef {
    MeasurementRef::Inline(InlineMeasurement {
        frequencies: curve.freq.to_vec(),
        magnitude_db: curve.spl.to_vec(),
        phase_deg: curve.phase.as_ref().map(|phase| phase.to_vec()),
        name: Some(name.to_string()),
        wav_path: None,
        csv_path: None,
    })
}

/// Single-measurement source with declared synthetic provenance.
fn roundtrip_source(curve: &Curve, key: &str) -> MeasurementSource {
    // Speaker names allow only alphanumerics, spaces, and hyphens.
    let speaker = format!("roundtrip-{}", key.replace('_', "-"));
    MeasurementSource::Single(MeasurementSingle {
        measurement: roundtrip_inline(curve, key),
        speaker_name: Some(speaker),
        provenance: roundtrip_provenance(),
    })
}

/// Multi-measurement source with declared synthetic provenance.
///
/// Seat names are identical across speakers (`seat-0`, `seat-1`, ...): the
/// routed crossover requires the same physical seat order everywhere.
fn roundtrip_multi_source(curves: &[Curve], key: &str) -> MeasurementSource {
    MeasurementSource::Multiple(MeasurementMultiple {
        measurements: curves
            .iter()
            .enumerate()
            .map(|(seat, curve)| roundtrip_inline(curve, &format!("seat-{seat}")))
            .collect(),
        speaker_name: Some(format!("roundtrip-{}", key.replace('_', "-"))),
        provenance: roundtrip_provenance(),
        estimated_position: None,
    })
}
