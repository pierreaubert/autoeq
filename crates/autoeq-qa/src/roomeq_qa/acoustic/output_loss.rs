//! Per-seat gross and target-relative output loss from the selected native preset.

// Rust guideline compliant 2026-10-09

use super::sha256_hex;
use anyhow::{Context, Result};
use roomeq_model::quality::{
    FrozenOutputLoss, QualityEvaluationConfig, evaluate_frozen_output_loss,
};
use roomeq_model::{BassManagementRoutingGraph, ChannelDspChain, Curve};
use roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct TargetFile {
    /// Absent for a target embedded in the slim graph. Its digest then covers the graph bytes.
    member: Option<String>,
    sha256: String,
}

pub(super) fn target_files(
    bundle: &roomeq_workflow::FrozenOutputBundle,
) -> Result<BTreeMap<String, TargetFile>> {
    #[derive(Default, Deserialize)]
    struct Index {
        #[serde(default)]
        channels: BTreeMap<String, Fields>,
    }
    #[derive(Deserialize)]
    struct Fields {
        target_curve_metadata: Option<String>,
        target_curve: Option<String>,
    }
    let index: Index = bundle
        .measurement_index_json()
        .map(serde_json::from_slice)
        .transpose()?
        .unwrap_or_default();
    bundle
        .output()
        .channels
        .iter()
        .filter(|(_, chain)| chain.target_curve.is_some())
        .map(|(name, _)| {
            let member = index
                .channels
                .get(name)
                .and_then(|f| f.target_curve_metadata.as_ref().or(f.target_curve.as_ref()));
            let bytes = match member {
                Some(path) => bundle
                    .measurement_sidecar(path)
                    .with_context(|| format!("missing frozen target member for {name}"))?,
                None => bundle.slim_graph_bytes(),
            };
            Ok((
                name.clone(),
                TargetFile {
                    member: member.cloned(),
                    sha256: sha256_hex(bytes),
                },
            ))
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Position {
    logical_input: String,
    seat_index: usize,
    seat_label: Option<String>,
}

#[derive(Debug, Serialize)]
struct SeatLoss {
    partition: String,
    #[serde(flatten)]
    position: Position,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_observation: Option<TargetObservation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_unavailable_reason: Option<String>,
    #[serde(flatten)]
    loss: FrozenOutputLoss,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum TargetObservation {
    DirectChannel,
    RoutedMainSum,
}

fn target_observation(
    seat: &FinalPhysicalSeatPlayback,
    channel: Option<&ChannelDspChain>,
    routing: Option<&BassManagementRoutingGraph>,
) -> Result<TargetObservation, &'static str> {
    let input = &seat.logical_input;
    let Some(routing) = routing else {
        return if seat.physical_outputs.as_slice() == [input.as_str()] {
            Ok(TargetObservation::DirectChannel)
        } else {
            Err("combined playback has no verified target at the summed observation point")
        };
    };
    let routes = || routing.routes.iter().filter(|r| r.source_channel == *input);
    if !routes().any(|r| r.route_kind == "main_highpass_to_self" && r.destination == *input)
        || channel.is_none_or(|c| c.physical_correction_target.is_none())
    {
        return Err("no owning routed Main reference for this logical input");
    }
    let destinations: BTreeSet<_> = routes().map(|r| &r.destination).collect();
    if destinations.len() != seat.physical_outputs.len()
        || destinations != seat.physical_outputs.iter().collect()
    {
        return Err("replayed outputs differ from the published Main route");
    }
    // Native seat replay uses the logical channel target for the coherent sum.
    // Its physical correction target belongs to a separate main-only assessment.
    Ok(TargetObservation::RoutedMainSum)
}

#[derive(Debug, Serialize)]
struct WorstLoss {
    #[serde(flatten)]
    position: Position,
    band_hz: [f64; 2],
    rms_db: f64,
}

impl WorstLoss {
    fn update(top: &mut Option<Self>, position: &Position, band: [f64; 2], value: f64) {
        // The same transfer at two seats can differ by a few floating-point ulps.
        // Break ties at one nanodecibel by source and seat; retain the unrounded score.
        let rank = |db: f64| (db * 1e9).round();
        if top.as_ref().is_none_or(|old| {
            rank(value) > rank(old.rms_db)
                || (rank(value) == rank(old.rms_db) && position < &old.position)
        }) {
            *top = Some(Self {
                position: position.clone(),
                band_hz: band,
                rms_db: value,
            });
        }
    }
}

#[derive(Debug, Default, Serialize)]
struct PartitionWorst {
    seats: usize,
    seats_with_target: usize,
    seats_with_bass: usize,
    seats_with_target_bass: usize,
    gross: Option<WorstLoss>,
    target_relative: Option<WorstLoss>,
    gross_bass: Option<WorstLoss>,
    target_relative_bass: Option<WorstLoss>,
}

impl PartitionWorst {
    fn observe(&mut self, seat: &SeatLoss) {
        let loss = &seat.loss;
        let position = &seat.position;
        self.seats += 1;
        WorstLoss::update(
            &mut self.gross,
            position,
            loss.evaluated_band_hz,
            loss.gross.full_band_db,
        );
        if let Some(target) = &loss.target_relative {
            self.seats_with_target += 1;
            WorstLoss::update(
                &mut self.target_relative,
                position,
                loss.evaluated_band_hz,
                target.full_band_db,
            );
        }
        if let (Some(band), Some(db)) = (loss.bass_evaluated_band_hz, loss.gross.bass_db) {
            self.seats_with_bass += 1;
            WorstLoss::update(&mut self.gross_bass, position, band, db);
            if let Some(db) = loss.target_relative.as_ref().and_then(|r| r.bass_db) {
                self.seats_with_target_bass += 1;
                WorstLoss::update(&mut self.target_relative_bass, position, band, db);
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct OutputLossReport {
    target_reference: &'static str,
    permitted_gain_db: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    unavailable_reason: Option<String>,
    seats: Vec<SeatLoss>,
    worst_by_partition: BTreeMap<String, PartitionWorst>,
}

impl Default for OutputLossReport {
    fn default() -> Self {
        Self {
            target_reference: "published_channel_target_at_saved_relative_level",
            permitted_gain_db: 0.0,
            unavailable_reason: None,
            seats: Vec::new(),
            worst_by_partition: BTreeMap::new(),
        }
    }
}

impl OutputLossReport {
    pub(super) fn evaluate(
        playback: &[FinalPhysicalSeatPlayback],
        channels: &HashMap<String, ChannelDspChain>,
        routing: Option<&BassManagementRoutingGraph>,
        config: QualityEvaluationConfig,
        global_limitation: Option<&str>,
    ) -> Result<Self> {
        if let Some(reason) = global_limitation {
            return Ok(Self {
                unavailable_reason: Some(reason.into()),
                ..Self::default()
            });
        }
        let targets: HashMap<_, _> = channels
            .iter()
            .filter_map(|(channel, chain)| {
                chain
                    .target_curve
                    .clone()
                    .map(|t| (channel.as_str(), Curve::from(t)))
            })
            .collect();
        let mut report = Self::default();
        for seat in playback {
            let score = |target| {
                evaluate_frozen_output_loss(&seat.baseline, &seat.delivered, target, config)
            };
            let observed = target_observation(seat, channels.get(&seat.logical_input), routing)
                .and_then(|kind| {
                    targets
                        .get(seat.logical_input.as_str())
                        .map(|target| (kind, target))
                        .ok_or("no target published for this channel")
                })
                .map_err(str::to_owned)
                .and_then(|(kind, target)| score(Some(target)).map(|loss| (kind, loss)));
            let (loss, target_observation, reason) = match observed {
                Ok((kind, loss)) => (loss, Some(kind), None),
                Err(reason) => (score(None).map_err(anyhow::Error::msg)?, None, Some(reason)),
            };
            let row = SeatLoss {
                partition: seat.partition.clone(),
                position: Position {
                    logical_input: seat.logical_input.clone(),
                    seat_index: seat.seat_index,
                    seat_label: seat.seat_label.clone(),
                },
                target_unavailable_reason: reason,
                target_observation,
                loss,
            };
            report
                .worst_by_partition
                .entry(row.partition.clone())
                .or_default()
                .observe(&row);
            report.seats.push(row);
        }
        Ok(report)
    }

    pub(super) fn markdown_rows(&self, scenario: &str, preset: &str) -> String {
        use std::fmt::Write as _;
        let cell = |s: &str| s.replace('|', "\\|").replace(['\n', '\r'], " ");
        let worst = |w: &Option<WorstLoss>| {
            w.as_ref().map_or_else(
                || "—".into(),
                |w| {
                    let p = &w.position;
                    let label = p
                        .seat_label
                        .as_deref()
                        .map(|s| format!(" ({})", cell(s)))
                        .unwrap_or_default();
                    format!(
                        "{:.2} · {} #{}{} · {:.1}–{:.1} Hz",
                        w.rms_db,
                        cell(&p.logical_input),
                        p.seat_index,
                        label,
                        w.band_hz[0],
                        w.band_hz[1]
                    )
                },
            )
        };
        if let Some(reason) = &self.unavailable_reason {
            return format!(
                "| {} | {preset} | unavailable | — | — | — | — | {} |\n",
                cell(scenario),
                cell(reason)
            );
        }
        let mut out = String::new();
        for name in ["training", "held_out"] {
            if let Some(p) = self.worst_by_partition.get(name) {
                writeln!(
                    out,
                    "| {} | {preset} | {name} | {} | {} | {} | {} | {}/{} full, {}/{} bass |",
                    cell(scenario),
                    worst(&p.gross),
                    worst(&p.target_relative),
                    worst(&p.gross_bass),
                    worst(&p.target_relative_bass),
                    p.seats_with_target,
                    p.seats,
                    p.seats_with_target_bass,
                    p.seats
                )
                .expect("write to String");
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
