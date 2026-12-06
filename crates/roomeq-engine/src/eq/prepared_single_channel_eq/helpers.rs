
use crate::PeqModel;
use autoeq_core::param_utils::PeqLayout;
use std::error::Error;

#[path = "helpers/optimization_pass_context.rs"]
mod optimization_pass_context;
#[path = "helpers/prepare.rs"]
mod prepare;
#[path = "helpers/run.rs"]
mod run;
#[cfg(test)]
#[path = "helpers/tests.rs"]
mod tests;
#[path = "helpers/types.rs"]
mod types;

pub(in crate::eq) use optimization_pass_context::*;
pub(in crate::eq) use prepare::*;
pub(in crate::eq) use run::*;
pub(in crate::eq) use types::*;

/// Seed a larger model with compatible previous filters and neutral additions.
/// Returns whether the initial transfer is preserved without bounding changes.
fn extend_previous_solution(
    initial: &mut [f64],
    previous: &[f64],
    lower: &[f64],
    upper: &[f64],
    model: PeqModel,
) -> Result<bool, Box<dyn Error>> {
    use autoeq_core::iir::BiquadFilterType;
    let width = model.params_per_filter();
    if previous.len() > initial.len()
        || !previous.len().is_multiple_of(width)
        || !initial.len().is_multiple_of(width)
        || lower.len() != initial.len()
        || upper.len() != initial.len()
        || previous
            .iter()
            .chain(initial.iter())
            .any(|value| !value.is_finite())
        || lower
            .iter()
            .zip(upper)
            .any(|(low, high)| !low.is_finite() || !high.is_finite() || low > high)
    {
        return Err("adaptive warm start has invalid parameters, bounds or filter count".into());
    }
    let old_count = previous.len() / width;
    let new_count = initial.len() / width;
    let layout = model.layout();
    if let Some(type_index) = layout.type_idx
        && (0..new_count).any(|slot| {
            lower[slot * width + type_index] < 0.0 || upper[slot * width + type_index] >= 12.0
        })
    {
        return Err("adaptive warm start has invalid free-filter type bounds".into());
    }
    let mut values = Vec::with_capacity(old_count);
    let mut kinds = Vec::with_capacity(old_count);
    for index in 0..old_count {
        let params = model.get_filter_params(previous, index);
        if params
            .filter_type
            .is_some_and(|kind| !(0.0..12.0).contains(&kind))
        {
            return Err("adaptive warm start has an invalid previous filter type".into());
        }
        let kind = model.determine_filter_type(index, old_count, params.filter_type);
        let mut canonical = previous[index * width..(index + 1) * width].to_vec();
        if let Some(type_index) = layout.type_idx {
            // A free-model interior slot may ignore its stored discriminator.
            // Encode the actual old topology before moving it to a free end.
            canonical[type_index] = autoeq_core::param_utils::encode_filter_type(kind);
        }
        kinds.push(kind);
        values.push(canonical);
    }
    let tail = match model {
        PeqModel::PkLsHs => old_count.min(2),
        PeqModel::LsPkHs | PeqModel::HpPkLp | PeqModel::FreePkFree if old_count >= 2 => 1,
        _ => 0,
    };
    let compatible = |old: usize, slot: usize| {
        let kind = layout.type_idx.map(|index| {
            values[old][index].clamp(lower[slot * width + index], upper[slot * width + index])
        });
        model.determine_filter_type(slot, new_count, kind) == kinds[old]
    };
    let mut edges = Vec::with_capacity(old_count);
    for (old, parameters) in values.iter().enumerate() {
        let preferred = if old >= old_count - tail {
            new_count - (old_count - old)
        } else {
            old
        };
        let mut slots: Vec<_> = (0..new_count)
            .filter(|slot| {
                compatible(old, *slot)
                    && parameters
                        .iter()
                        .enumerate()
                        .zip(
                            lower[*slot * width..(*slot + 1) * width]
                                .iter()
                                .zip(&upper[*slot * width..(*slot + 1) * width]),
                        )
                        .all(|((index, value), (low, high))| {
                            layout.type_idx == Some(index) || (value >= low && value <= high)
                        })
            })
            .collect();
        slots.sort_by_key(|slot| slot.abs_diff(preferred));
        edges.push(slots);
    }
    fn assign(
        old: usize,
        edges: &[Vec<usize>],
        owners: &mut [Option<usize>],
        visited: &mut [bool],
    ) -> bool {
        for &slot in &edges[old] {
            if visited[slot] {
                continue;
            }
            visited[slot] = true;
            if owners[slot].is_none_or(|previous| assign(previous, edges, owners, visited)) {
                owners[slot] = Some(old);
                return true;
            }
        }
        false
    }
    let mut owners = vec![None; new_count];
    for old in 0..old_count {
        assign(old, &edges, &mut owners, &mut vec![false; new_count]);
    }
    let mut exact = owners.iter().filter(|owner| owner.is_some()).count() == old_count;
    // When progressive boxes prevent exact reuse, keep the topology and use
    // a bounded seed. Its transfer must be re-evaluated, never called neutral.
    for (old, parameters) in values.iter().enumerate() {
        if owners.contains(&Some(old)) {
            continue;
        }
        let slot = (0..new_count)
            .filter(|slot| owners[*slot].is_none() && compatible(old, *slot))
            .min_by(|a, b| {
                let distance = |slot: usize| {
                    parameters
                        .iter()
                        .enumerate()
                        .map(|(parameter, value)| {
                            let low = lower[slot * width + parameter];
                            let high = upper[slot * width + parameter];
                            let span = (high - low).max(f64::EPSILON);
                            ((value - value.clamp(low, high)) / span).powi(2)
                        })
                        .sum::<f64>()
                };
                distance(*a).total_cmp(&distance(*b))
            })
            .ok_or("adaptive warm start cannot retain a previous filter topology")?;
        owners[slot] = Some(old);
    }
    for (slot, owner) in owners.into_iter().enumerate() {
        let offset = slot * width;
        if let Some(old) = owner {
            for (parameter, value) in values[old].iter().enumerate() {
                initial[offset + parameter] =
                    value.clamp(lower[offset + parameter], upper[offset + parameter]);
            }
        } else {
            if let Some(type_index) = layout.type_idx
                && lower[offset + type_index] <= 0.0
                && upper[offset + type_index] >= 0.0
            {
                initial[offset + type_index] = 0.0;
            }
            initial[offset + layout.gain_idx] = 0.0;
            for parameter in 0..width {
                initial[offset + parameter] = initial[offset + parameter]
                    .clamp(lower[offset + parameter], upper[offset + parameter]);
            }
            let params = model.get_filter_params(initial, slot);
            let kind = model.determine_filter_type(slot, new_count, params.filter_type);
            let neutral = params.gain == 0.0
                && matches!(
                    kind,
                    BiquadFilterType::Peak
                        | BiquadFilterType::PeakMatched
                        | BiquadFilterType::Lowshelf
                        | BiquadFilterType::Highshelf
                        | BiquadFilterType::LowshelfOrf
                        | BiquadFilterType::HighshelfOrf
                );
            exact &= neutral;
        }
    }
    Ok(exact)
}

fn bind_prepared_objective_identity(
    run_identity: &str,
    objective: &autoeq_optim::optim::ObjectiveData,
    params: &autoeq_optim::OptimParams,
) -> Result<String, Box<dyn Error>> {
    if objective.multi_objective.is_some() {
        return Err("exact RoomEQ DE recovery does not support multi-objective data".into());
    }
    let f64_bits = |values: Vec<f64>| {
        values
            .into_iter()
            .map(|value| format!("{:016x}", value.to_bits()))
            .collect::<Vec<_>>()
    };
    let identity = serde_json::json!({
        "schema": "roomeq-prepared-de-objective-v1",
        "source_run_identity": run_identity,
        "frequency_bits": f64_bits(objective.freqs.iter().copied().collect()),
        "target_bits": f64_bits(objective.target.iter().copied().collect()),
        "deviation_bits": f64_bits(objective.deviation.iter().copied().collect()),
        "sample_rate_bits": format!("{:016x}", objective.srate.to_bits()),
        "min_frequency_bits": format!("{:016x}", objective.min_freq.to_bits()),
        "max_frequency_bits": format!("{:016x}", objective.max_freq.to_bits()),
        "objective_options": {
            // The production builder derives the strategy from these options;
            // this identity deliberately binds the declared loss separately.
            "strategy": format!("{:?}", objective.loss_type),
            "min_spacing_oct_bits": format!("{:016x}", objective.min_spacing_oct.to_bits()),
            "spacing_weight_bits": format!("{:016x}", objective.spacing_weight.to_bits()),
            "max_db_bits": format!("{:016x}", objective.max_db.to_bits()),
            "min_db_bits": format!("{:016x}", objective.min_db.to_bits()),
            "loss_type": format!("{:?}", objective.loss_type),
            "peq_model": format!("{:?}", objective.peq_model),
            "speaker_score_data": format!("{:?}", objective.speaker_score_data),
            "headphone_score_data": format!("{:?}", objective.headphone_score_data),
            "input_curve": format!("{:?}", objective.input_curve),
            "drivers_data": format!("{:?}", objective.drivers_data),
            "fixed_crossover_freqs": format!("{:?}", objective.fixed_crossover_freqs),
            "penalty_w_ceiling_bits": format!("{:016x}", objective.penalty_w_ceiling.to_bits()),
            "penalty_w_spacing_bits": format!("{:016x}", objective.penalty_w_spacing.to_bits()),
            "penalty_w_mingain_bits": format!("{:016x}", objective.penalty_w_mingain.to_bits()),
            "integrality": format!("{:?}", objective.integrality),
            "smooth": objective.smooth,
            "smooth_n": objective.smooth_n,
            "max_boost_envelope": format!("{:?}", objective.max_boost_envelope),
            "min_cut_envelope": format!("{:?}", objective.min_cut_envelope),
            "epa_config": format!("{:?}", objective.epa_config),
            "temporal_masking_modes": format!("{:?}", objective.temporal_masking_modes),
            "detected_problems": format!("{:?}", objective.detected_problems),
            "mode_proximity_evidence": format!("{:?}", objective.mode_proximity_evidence),
            "null_suppression_bits": objective.null_suppression.as_ref().map(|mask| {
                f64_bits(mask.iter().copied().collect())
            }),
            "asymmetric_loss_config": format!("{:?}", objective.asymmetric_loss_config),
            "smoothness_penalty": format!("{:?}", objective.smoothness_penalty),
            "audibility_deadband": format!("{:?}", objective.audibility_deadband),
        },
        "optimizer_params": format!("{params:?}"),
    });
    let fingerprint =
        roomeq_model::decision_ledger::canonical_value_identity(&identity).fingerprint;
    Ok(format!("{run_identity}:prepared-objective:{fingerprint}"))
}

#[cfg(test)]
mod adaptive_warm_start_tests {
    use super::extend_previous_solution;
    use autoeq_core::PeqModel;

    #[test]
    fn peaks_retain_the_previous_correction_and_new_peaks_are_neutral() {
        let previous = [2.0, 1.2, -3.0, 3.0, 0.8, -1.0];
        let mut initial = [1.7, 1.0, 2.0, 2.7, 1.0, 2.0, 3.7, 1.0, 2.0];
        extend_previous_solution(
            &mut initial,
            &previous,
            &[1.0, 0.1, -12.0].repeat(3),
            &[4.0, 6.0, 6.0].repeat(3),
            PeqModel::Pk,
        )
        .expect("valid warm start");
        assert_eq!(&initial[..6], &previous);
        assert_eq!(&initial[6..], &[3.7, 1.0, 0.0]);
    }

    #[test]
    fn tilt_shelves_keep_their_positions_when_a_peak_is_added() {
        let previous = [2.0, 1.2, -3.0, 1.5, 0.8, -1.0, 3.5, 0.7, 1.0];
        let mut initial = [2.2, 1.0, 2.0, 2.8, 1.0, 2.0, 1.5, 0.7, 0.0, 3.5, 0.7, 0.0];
        extend_previous_solution(
            &mut initial,
            &previous,
            &[1.0, 0.1, -12.0].repeat(4),
            &[4.0, 6.0, 6.0].repeat(4),
            PeqModel::PkLsHs,
        )
        .expect("valid tilt warm start");
        assert_eq!(&initial[..3], &previous[..3]);
        assert_eq!(&initial[3..6], &[2.8, 1.0, 0.0]);
        assert_eq!(&initial[6..], &previous[3..]);
    }

    fn assert_same_transfer(previous: &[f64], expanded: &[f64], model: PeqModel) {
        let before = autoeq_core::x2peq::x2peq(previous, 48_000.0, model);
        let after = autoeq_core::x2peq::x2peq(expanded, 48_000.0, model);
        for bin in 0..1024 {
            let frequency = 20.0 * 1000.0_f64.powf(bin as f64 / 1023.0);
            let transfer = |filters: &autoeq_core::iir::Peq| {
                filters
                    .iter()
                    .map(|(_, filter)| filter.complex_response(frequency))
                    .product::<num_complex::Complex64>()
            };
            assert!(
                (transfer(&before) - transfer(&after)).norm() < 1e-9,
                "changed transfer at {frequency} Hz"
            );
        }
    }

    #[test]
    fn free_model_additions_are_neutral_even_when_initial_types_are_pass_or_notch() {
        for model in [PeqModel::Free, PeqModel::FreePkFree] {
            let previous = [2.0, 2.0, 0.7, 0.0, 7.0, 3.0, 1.0, 0.0];
            let mut initial = [1.0, 2.0, 0.7, 4.0, 7.0, 2.7, 1.0, 4.0, 1.0, 3.0, 1.0, 4.0];
            assert!(
                extend_previous_solution(
                    &mut initial,
                    &previous,
                    &[0.0, 1.0, 0.1, -12.0].repeat(3),
                    &[11.999, 4.3, 6.0, 6.0].repeat(3),
                    model
                )
                .unwrap()
            );
            assert_same_transfer(&previous, &initial, model);
        }
    }

    #[test]
    fn progressive_frequency_boxes_move_old_peak_without_clamping_its_response() {
        let previous = [5000.0_f64.log10(), 1.2, -5.0];
        let mut initial = [2.0, 1.0, 3.0, 3.3, 1.0, 3.0];
        assert!(
            extend_previous_solution(
                &mut initial,
                &previous,
                &[1.0, 0.1, -12.0, 3.0, 0.1, -12.0],
                &[3.0, 6.0, 6.0, 4.3, 6.0, 6.0],
                PeqModel::Pk
            )
            .unwrap()
        );
        assert_eq!(&initial[3..], &previous);
        assert_same_transfer(&previous, &initial, PeqModel::Pk);
    }

    #[test]
    fn ignored_interior_discriminator_cannot_turn_a_moved_peak_into_a_notch() {
        let previous = [
            0.0, 2.0, 1.0, -2.0, 7.0, 3.8, 1.2, -4.0, 0.0, 3.2, 0.8, -1.0,
        ];
        let mut initial = [
            7.0, 2.0, 1.0, 3.0, 7.0, 2.8, 1.0, 3.0, 7.0, 3.2, 1.0, 3.0, 7.0, 3.8, 1.0, 3.0,
        ];
        assert!(
            extend_previous_solution(
                &mut initial,
                &previous,
                &[
                    0.0, 1.0, 0.1, -12.0, 0.0, 2.5, 0.1, -12.0, 0.0, 3.0, 0.1, -12.0, 0.0, 3.5,
                    0.1, -12.0
                ],
                &[
                    11.999, 2.5, 6.0, 6.0, 11.999, 3.0, 6.0, 6.0, 11.999, 3.5, 6.0, 6.0, 11.999,
                    4.3, 6.0, 6.0
                ],
                PeqModel::FreePkFree
            )
            .unwrap()
        );
        assert_eq!(initial[12], 0.0);
        assert_same_transfer(&previous, &initial, PeqModel::FreePkFree);
    }

    #[test]
    fn mandatory_lowpass_addition_is_reported_as_a_structural_change() {
        let previous = [2.0, 0.7, 0.0];
        let mut initial = [2.0, 0.7, 0.0, 3.0, 0.7, 0.0];
        assert!(
            !extend_previous_solution(
                &mut initial,
                &previous,
                &[1.0, 0.1, -12.0].repeat(2),
                &[4.0, 6.0, 6.0].repeat(2),
                PeqModel::HpPkLp
            )
            .unwrap()
        );
        let before = autoeq_core::x2peq::x2peq(&previous, 48_000.0, PeqModel::HpPkLp);
        let after = autoeq_core::x2peq::x2peq(&initial, 48_000.0, PeqModel::HpPkLp);
        for frequency in [20.0, 100.0, 1000.0, 10_000.0] {
            assert!(
                (before[0].1.complex_response(frequency) - after[0].1.complex_response(frequency))
                    .norm()
                    < 1e-12
            );
        }
        assert!(after[1].1.complex_response(10_000.0).norm() < 0.1);
    }

    #[test]
    fn free_type_bounds_cannot_silently_relabel_a_previous_notch_as_a_peak() {
        let previous = [7.0, 3.0, 1.0, 0.0];
        let mut initial = [0.0, 3.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0];
        assert!(
            extend_previous_solution(
                &mut initial,
                &previous,
                &[0.0, 1.0, 0.1, -12.0].repeat(2),
                &[0.999, 4.0, 6.0, 6.0].repeat(2),
                PeqModel::Free
            )
            .is_err()
        );
    }

    #[test]
    fn invalid_previous_solution_is_refused() {
        let mut initial = [2.0, 1.0, 0.0];
        for previous in [&[2.0, 1.0][..], &[2.0, f64::NAN, 0.0][..]] {
            assert!(
                extend_previous_solution(
                    &mut initial,
                    previous,
                    &[1.0, 0.1, -12.0],
                    &[4.0, 6.0, 6.0],
                    PeqModel::Pk,
                )
                .is_err()
            );
        }
    }
}

#[cfg(test)]
mod prepared_objective_identity_tests {
    use super::bind_prepared_objective_identity;
    use autoeq_optim::optim::ObjectiveDataBuilder;
    use autoeq_optim::{OptimParams, PeqModel};
    use ndarray::array;

    fn objective(
        target_offset: f64,
        deviation_offset: f64,
        envelope_max: f64,
    ) -> autoeq_optim::ObjectiveData {
        ObjectiveDataBuilder::speaker_flat(
            array![40.0, 80.0, 160.0, 320.0],
            array![
                target_offset,
                target_offset + 1.0,
                target_offset + 2.0,
                target_offset + 3.0
            ],
            array![
                deviation_offset,
                deviation_offset + 1.0,
                deviation_offset + 2.0,
                deviation_offset + 3.0
            ],
            48_000.0,
            PeqModel::Pk,
        )
        .freq_range(40.0, 320.0)
        .min_db(-12.0)
        .max_db(9.0)
        .max_boost_envelope(vec![(40.0, envelope_max), (320.0, envelope_max)])
        .build()
        .expect("valid flat objective")
    }

    fn params() -> OptimParams {
        super::super::super::helpers::build_optim_params(
            &roomeq_model::OptimizerConfig::default(),
            40.0,
            320.0,
            48_000.0,
            autoeq_optim::loss::LossType::SpeakerFlat,
            PeqModel::Pk,
        )
    }

    fn identity(data: &autoeq_optim::ObjectiveData, params: &OptimParams) -> String {
        bind_prepared_objective_identity("room-run-identity", data, params).unwrap()
    }

    #[test]
    fn prepared_identity_is_stable_and_binds_samples_options_and_bounds() {
        let baseline_objective = objective(0.0, 2.0, 6.0);
        let baseline_params = params();
        let baseline = identity(&baseline_objective, &baseline_params);
        assert_eq!(baseline, identity(&baseline_objective, &baseline_params));

        assert_ne!(
            baseline,
            identity(&objective(0.125, 2.0, 6.0), &baseline_params)
        );
        assert_ne!(
            baseline,
            identity(&objective(0.0, 2.125, 6.0), &baseline_params)
        );
        assert_ne!(
            baseline,
            identity(&objective(0.0, 2.0, 5.5), &baseline_params)
        );

        let mut changed_bounds = baseline_params.clone();
        changed_bounds.max_q += 0.25;
        assert_ne!(baseline, identity(&baseline_objective, &changed_bounds));
    }

    #[test]
    fn prepared_identity_refuses_unbound_multi_objective_data() {
        let base = objective(0.0, 2.0, 6.0);
        let mut multi = base.clone();
        // Multi-objective scoring has a separate list of per-measurement
        // objectives. This exact single-channel lane refuses it rather than
        // hashing only the top-level display arrays.
        multi.multi_objective = Some(autoeq_optim::MultiObjectiveData {
            objectives: vec![base],
            strategy: autoeq_optim::roomeq::MultiMeasurementStrategy::Average,
            weights: vec![1.0],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        assert!(bind_prepared_objective_identity("room-run-identity", &multi, &params()).is_err());
    }
}

fn clamp_combined_boost(
    x: &mut [f64],
    freqs: &ndarray::Array1<f64>,
    sample_rate: f64,
    peq_model: PeqModel,
    max_boost_db: f64,
) {
    if x.is_empty() || freqs.is_empty() || !max_boost_db.is_finite() {
        return;
    }
    let peak_boost = |candidate: &[f64]| {
        autoeq_core::x2peq::x2spl(freqs, candidate, sample_rate, peq_model)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let original = x.to_vec();
    let original_peak = peak_boost(&original);
    if original_peak <= max_boost_db {
        return;
    }

    let apply_scale = |candidate: &mut [f64], scale: f64| {
        candidate.copy_from_slice(&original);
        for index in 0..peq_model.num_filters(&original) {
            let mut params = peq_model.get_filter_params(&original, index);
            if params.gain > 0.0 {
                params.gain *= scale;
                peq_model.set_filter_params(candidate, index, &params);
            }
        }
    };

    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..32 {
        let middle = 0.5 * (lower + upper);
        apply_scale(x, middle);
        if peak_boost(x) <= max_boost_db {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    apply_scale(x, lower);
    log::info!(
        "Scaled positive PEQ gains by {:.4} to cap combined boost at {:.2} dB (was {:.2} dB)",
        lower,
        max_boost_db,
        original_peak,
    );
}

/// Zero positive filter gains centered inside suppressed narrow nulls.
///
/// High-Q dips are acoustic cancellations that EQ boost cannot fill (see the
/// detection-time rationale above `null_suppression_mask`). The mask only
/// removes the loss reward for filling them, which leaves the optimizer
/// indifferent: free boost variables still drift into nulls, wasting
/// headroom that downstream gates read as lost useful output. A filter whose
/// center sits where the mask is more suppressed than not (< 0.5)
/// contributes its boost overwhelmingly to unfillable output, so its gain is
/// zeroed here and the near-zero prune below removes it. Cuts are preserved:
/// taming a resonance that happens to neighbor a null stays legitimate.
fn zero_null_filling_boosts(
    x: &mut [f64],
    freqs: &ndarray::Array1<f64>,
    null_suppression: Option<&ndarray::Array1<f64>>,
    peq_model: PeqModel,
) -> usize {
    let (Some(freq_grid), Some(mask)) = (
        freqs.as_slice(),
        null_suppression.and_then(|mask| mask.as_slice()),
    ) else {
        return 0;
    };
    if freq_grid.len() != mask.len() || freq_grid.is_empty() {
        return 0;
    }
    let suppression_at = |center_hz: f64| {
        let mut best = 0;
        for (index, frequency) in freq_grid.iter().enumerate() {
            if (frequency - center_hz).abs() < (freq_grid[best] - center_hz).abs() {
                best = index;
            }
        }
        mask[best]
    };
    let mut dropped = 0;
    for index in 0..peq_model.num_filters(x) {
        let mut params = peq_model.get_filter_params(x, index);
        if params.gain <= 0.0 {
            continue;
        }
        if suppression_at(10.0_f64.powf(params.freq)) < 0.5 {
            params.gain = 0.0;
            peq_model.set_filter_params(x, index, &params);
            dropped += 1;
        }
    }
    if dropped > 0 {
        log::info!(
            "  Dropped {dropped} null-filling boost(s) centered inside suppressed narrow nulls"
        );
    }
    dropped
}

#[cfg(test)]
mod null_boost_tests {
    use super::*;
    use autoeq_core::param_utils::PeqLayout;

    #[test]
    fn boosts_centered_in_suppressed_nulls_are_zeroed_and_cuts_kept() {
        let freqs = ndarray::arr1(&[70.0, 76.0, 82.0, 150.0]);
        // Suppression core at 76 Hz (mask < 0.5), taper edge at 82 Hz.
        let mask = ndarray::arr1(&[1.0, 0.0, 0.8, 1.0]);
        let mut parameters = Vec::new();
        for (frequency, q, gain) in [
            (76.0_f64, 5.0_f64, 6.0_f64),
            (76.0_f64, 5.0_f64, -6.0_f64),
            (150.0_f64, 1.0_f64, 4.5_f64),
            (70.0_f64, 1.0_f64, 3.0_f64),
        ] {
            parameters.extend_from_slice(&[frequency.log10(), q, gain]);
        }
        let dropped = zero_null_filling_boosts(&mut parameters, &freqs, Some(&mask), PeqModel::Pk);
        assert_eq!(dropped, 1);
        let gains: Vec<f64> = (0..4)
            .map(|index| PeqModel::Pk.get_filter_params(&parameters, index).gain)
            .collect();
        assert_eq!(gains, vec![0.0, -6.0, 4.5, 3.0]);
    }

    #[test]
    fn missing_or_mismatched_mask_disables_pruning() {
        let freqs = ndarray::arr1(&[76.0]);
        let mut parameters = vec![76.0_f64.log10(), 5.0, 6.0];
        assert_eq!(
            zero_null_filling_boosts(&mut parameters, &freqs, None, PeqModel::Pk),
            0
        );
        let short = ndarray::arr1(&[0.0, 0.0]);
        assert_eq!(
            zero_null_filling_boosts(&mut parameters, &freqs, Some(&short), PeqModel::Pk),
            0
        );
        assert_eq!(PeqModel::Pk.get_filter_params(&parameters, 0).gain, 6.0);
    }
}

#[cfg(test)]
mod combined_boost_tests {
    use super::*;

    #[test]
    fn overlapping_positive_filters_are_scaled_to_combined_limit() {
        let freqs = ndarray::arr1(&[1_000.0]);
        let center = 1_000.0_f64.log10();
        let mut parameters = vec![center, 1.0, 8.0, center, 1.0, 8.0];

        clamp_combined_boost(&mut parameters, &freqs, 48_000.0, PeqModel::Pk, 12.0);

        let response = autoeq_core::x2peq::x2spl(&freqs, &parameters, 48_000.0, PeqModel::Pk);
        assert!(
            response[0] <= 12.0 + 1e-6,
            "combined boost was {} dB",
            response[0]
        );
        assert!((parameters[2] - 6.0).abs() < 1e-5);
        assert!((parameters[5] - 6.0).abs() < 1e-5);
    }
}
