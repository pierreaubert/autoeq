
use super::super::{RoomOptimizationResult, seat_replay};
use super::helpers::append_conditions;
use super::helpers::processing;
use super::types::Evidence;
use ndarray::Array1;
use roomeq_model::{Curve, RoomConfig};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn evidence(
    result: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    held: &BTreeMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    grid: Option<&Array1<f64>>,
) -> std::result::Result<Evidence, String> {
    let budget = config
        .optimizer
        .pruning_budget
        .as_ref()
        .ok_or("missing pruning budget")?;
    let declaration = budget
        .evaluation
        .as_ref()
        .ok_or("missing condition declaration")?;
    declaration.validate()?;
    let mut inputs: Vec<_> = if let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.routing_graph.as_ref())
    {
        graph
            .input_channels
            .iter()
            .filter(|input| {
                graph
                    .routes
                    .iter()
                    .any(|route| &route.source_channel == *input)
            })
            .cloned()
            .collect()
    } else {
        result.channels.keys().cloned().collect()
    };
    inputs.sort();
    inputs.dedup();
    if inputs.is_empty() {
        return Err(String::from("no delivered logical inputs"));
    }
    let mut all = Vec::new();
    let mut frequencies = grid.cloned();
    for (partition, captures) in [("training", physical), ("held_out", held)] {
        if captures.is_empty() {
            if partition == "training" {
                return Err(String::from("missing training captures"));
            }
            continue;
        }
        if captures
            .values()
            .any(|curves| curves.len() != declaration.measurement_ids.len())
        {
            return Err(format!(
                "{partition} physical seat counts do not match the complete declaration"
            ));
        }
        if inputs.len() > 1
            && captures
                .values()
                .flatten()
                .any(|curve| !roomeq_engine::topology::curve_has_usable_phase(curve))
        {
            return Err(format!(
                "{partition} correlated-input replay requires measured phase at every seat"
            ));
        }
        let mut correlated: Vec<Vec<Curve>> = vec![Vec::new(); declaration.measurement_ids.len()];
        for input in &inputs {
            let mut delivered = Vec::new();
            for (seat, group) in correlated.iter_mut().enumerate() {
                let playback = seat_replay::replay_final_physical_seat(
                    result, captures, input, seat, config, fs, dir, partition,
                )
                .map_err(|error| error.to_string())?;
                if frequencies.is_none() {
                    // Replay unions native grids with exact configured bounds.
                    // The same physical bin can differ by a few floating-point
                    // ULPs, which cannot provide a positive ERB integration cell.
                    // Only the evaluation grid is collapsed, not capture data.
                    let mut grid: Vec<f64> = Vec::new();
                    for &frequency in &playback.delivered.freq {
                        if grid.last().is_none_or(|previous| {
                            (frequency - previous).abs()
                                > 8.0 * f64::EPSILON * frequency.abs().max(previous.abs())
                        }) {
                            grid.push(frequency);
                        }
                    }
                    frequencies = Some(Array1::from_vec(grid));
                }
                group.push(playback.delivered.clone());
                delivered.push(playback.delivered);
            }
            append_conditions(
                &mut all,
                &delivered,
                frequencies.as_ref().unwrap(),
                budget,
                &format!("{partition}/{input}"),
            )?;
        }
        if inputs.len() > 1 {
            let mut sums = Vec::new();
            for group in correlated {
                if group
                    .iter()
                    .any(|curve| !roomeq_engine::topology::curve_has_usable_phase(curve))
                    || !roomeq_engine::topology::all_curves_share_frequency_grid(
                        &group.iter().collect::<Vec<_>>(),
                    )
                {
                    return Err(String::from(
                        "correlated-input playback lacks aligned phase evidence",
                    ));
                }
                sums.push(roomeq_engine::topology::complex_sum_mains(
                    &group.iter().collect::<Vec<_>>(),
                ));
            }
            append_conditions(
                &mut all,
                &sums,
                frequencies.as_ref().unwrap(),
                budget,
                &format!("{partition}/correlated-inputs"),
            )?;
        }
    }
    Ok(Evidence {
        ids: all.iter().map(|condition| condition.id.clone()).collect(),
        conditions: all,
        frequencies: frequencies.ok_or("no delivered frequency grid")?,
    })
}

pub(super) fn reference(
    f0: &RoomOptimizationResult,
    config: &RoomConfig,
    evidence: Option<&Evidence>,
) -> String {
    // Stable FNV identity, matching the engine's non-cryptographic F0 convention.
    let mut hash = 0xcbf29ce484222325_u64;
    let mut append = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    append(&serde_json::to_vec(&processing(f0)).expect("serializable graph"));
    append(
        &serde_json::to_vec(&config.optimizer.pruning_budget).expect("serializable declaration"),
    );
    if let Some(evidence) = evidence {
        for frequency in &evidence.frequencies {
            append(&frequency.to_bits().to_le_bytes());
        }
        for condition in &evidence.conditions {
            append(condition.id.as_bytes());
            append(&condition.listening_phon.to_bits().to_le_bytes());
            for value in &condition.background_db {
                append(&value.to_bits().to_le_bytes());
            }
        }
    }
    format!("F0:routed-conditions-v1:{hash:016x}")
}
