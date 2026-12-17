use super::super::types::ChannelOptimizationResult;
use super::super::*;
use super::fir_delay::apply_phase_linear_delay_target;
use super::helpers::apply_gd_opt_result;
use super::helpers::build_gd_sweep_realisations_with_frequency_samples;
use super::helpers::coherence_average_gd_realisations;

/// Polarity optimization requires trusted phase (coherence). Both GD paths
/// must gate it off under missing coherence, matching the
/// `missing_coherence_delay_only` advisory they report.
pub(in super::super) fn effective_optimize_polarity(
    user_optimize_polarity: bool,
    missing_coherence: bool,
) -> bool {
    user_optimize_polarity && !missing_coherence
}

struct PreparedGdInputs<'a> {
    gd_user_config: &'a roomeq_model::GroupDelayOptimizationConfig,
    gd_channels: Vec<roomeq_engine::gd_opt::ChannelMeasurementInput>,
    gd_channel_names: Vec<String>,
    band: (f64, f64),
    missing_coherence: bool,
}

fn prepare_gd_inputs<'a>(
    config: &'a RoomConfig,
    channel_results: &HashMap<String, ChannelOptimizationResult>,
    skip_sub_or_lfe: bool,
) -> std::result::Result<PreparedGdInputs<'a>, Option<roomeq_engine::gd_opt::GroupDelayOptSummary>> {
    use roomeq_engine::gd_opt::*;

    let Some(gd_user_config) = config.optimizer.group_delay.as_ref() else {
        return Err(None);
    };
    if !gd_user_config.enabled {
        return Err(None);
    }

    // Collect channels with phase data from the current post-DSP curves.
    // Sort by name for deterministic ordering (HashMap iteration is arbitrary).
    let mut sorted_channels: Vec<(&String, &ChannelOptimizationResult)> =
        channel_results.iter().collect();
    sorted_channels.sort_by_key(|(name, _)| (*name).clone());

    let mut gd_channels: Vec<ChannelMeasurementInput> = Vec::new();
    let mut gd_channel_names: Vec<String> = Vec::new();
    let mut missing_coherence = false;

    for (name, ch) in &sorted_channels {
        if skip_sub_or_lfe
            && roomeq_engine::home_cinema::role_for_channel(name).is_sub_or_lfe()
        {
            continue;
        }
        // Curve.phase is in degrees — convert to radians for GD computation
        let phase = match ch.final_curve.phase.as_ref() {
            Some(p) => p.mapv(|deg| deg.to_radians()),
            None => continue, // skip channels without phase
        };

        // Coherence is a measurement-confidence signal, so carry it forward
        // from the measurement when the final curve lost metadata during DSP.
        let coherence = ch
            .final_curve
            .coherence
            .clone()
            .or_else(|| ch.initial_curve.coherence.clone())
            .unwrap_or_else(|| {
                missing_coherence = true;
                ndarray::Array1::from_elem(ch.final_curve.freq.len(), 1.0)
            });

        gd_channels.push(ChannelMeasurementInput {
            freq: ch.final_curve.freq.clone(),
            spl: ch.final_curve.spl.clone(),
            phase,
            coherence,
            resolution: autoeq_core::resolution::MeasurementResolution::combine([
                ch.initial_curve.retained_resolution(),
                ch.final_curve.retained_resolution(),
            ]),
        });
        gd_channel_names.push((*name).clone());
    }

    if gd_channels.len() < 2 {
        if channel_results.len() >= 2 {
            return Err(Some(GroupDelayOptSummary::from_advisory(
                &GdOptAdvisory::NoPhaseData,
            )));
        }
        return Err(None);
    }

    // Derive band from crossover config or use default (80 Hz XO assumption)
    let crossover_freq = config
        .crossovers
        .as_ref()
        .and_then(|xos| xos.values().filter_map(|xo| xo.frequency).reduce(f64::min))
        .unwrap_or(80.0);
    let band = derive_band(config.optimizer.min_freq, crossover_freq);

    // Validate consistent grid lengths and values across channels
    let n_freq = gd_channels[0].freq.len();
    for ch in &gd_channels[1..] {
        if ch.freq.len() != n_freq
            || !roomeq_engine::analysis::frequency_grid::same_frequency_grid(
                &gd_channels[0].freq,
                &ch.freq,
            )
        {
            info!("GD-Opt: skipped — inconsistent frequency grid across channels");
            return Err(Some(GroupDelayOptSummary::from_advisory(
                &GdOptAdvisory::FrequencyGridMismatch,
            )));
        }
    }

    let band_count = (0..n_freq)
        .filter(|&i| gd_channels[0].freq[i] >= band.0 && gd_channels[0].freq[i] <= band.1)
        .count();
    if band_count < 3 {
        return Err(Some(GroupDelayOptSummary::from_advisory(
            &GdOptAdvisory::EmptyBand,
        )));
    }

    let mean_coh: f64 = gd_channels
        .iter()
        .flat_map(|ch| {
            (0..n_freq)
                .filter(|&i| ch.freq[i] >= band.0 && ch.freq[i] <= band.1)
                .map(|i| ch.coherence[i])
        })
        .sum::<f64>()
        / (gd_channels.len() * band_count) as f64;

    if !missing_coherence && mean_coh < gd_user_config.coherence_threshold {
        return Err(Some(GroupDelayOptSummary::from_advisory(
            &GdOptAdvisory::CoherenceBelowThreshold {
                mean_coherence: mean_coh,
            },
        )));
    }

    Ok(PreparedGdInputs {
        gd_user_config,
        gd_channels,
        gd_channel_names,
        band,
        missing_coherence,
    })
}

pub(in super::super) fn try_run_gd_opt_with_frequency_samples(
    config: &RoomConfig,
    channel_results: &mut HashMap<String, ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
    sample_rate: f64,
    frequency_samples: usize,
) -> Option<roomeq_engine::gd_opt::GroupDelayOptSummary> {
    use roomeq_engine::gd_opt::*;

    // Bass timing and phase are owned by MSO/bass-management alignment.
    // A routed LFE output is not backed by one directly addressable source,
    // so including it makes adaptive sweep bootstrap fail for every channel.
    let PreparedGdInputs {
        gd_user_config,
        mut gd_channels,
        gd_channel_names,
        band,
        missing_coherence,
    } = match prepare_gd_inputs(config, channel_results, config.system.is_some()) {
        Ok(inputs) => inputs,
        Err(summary) => return summary,
    };

    // Configure and run.
    // AP frequency range is clamped to [20, 500] intersected with the band.
    // If the range is degenerate (min >= max), disable AP filters.
    let ap_min_freq = band.0.max(20.0);
    let ap_max_freq = band.1.min(500.0);
    let (mut ap_per_channel, ap_min_freq, ap_max_freq) = if ap_min_freq < ap_max_freq {
        (gd_user_config.ap_per_channel, ap_min_freq, ap_max_freq)
    } else {
        // AP range is empty — run delay-only
        (0, 20.0, 300.0)
    };
    let mut advisory_override: Option<GdOptAdvisory> = None;
    let mut optimize_polarity = gd_user_config.optimize_polarity;

    let mut adaptive_realisations: Option<Vec<Vec<ChannelMeasurementInput>>> = None;

    if missing_coherence {
        ap_per_channel = 0;
        optimize_polarity = false;
        advisory_override = Some(GdOptAdvisory::MissingCoherenceDelayOnly);
    } else if gd_user_config.adaptive_allpass && ap_per_channel > 0 {
        adaptive_realisations = build_gd_sweep_realisations_with_frequency_samples(
            config,
            channel_results,
            &gd_channel_names,
            frequency_samples,
        );
        if let Some(realisations) = adaptive_realisations.as_ref() {
            if let Some(averaged_channels) = coherence_average_gd_realisations(realisations) {
                // Multi-position magnitude aggregation intentionally drops
                // phase. Adaptive GD fitting instead uses a coherence-weighted
                // circular phase average of the independent raw sweeps.
                gd_channels = averaged_channels;
            } else {
                adaptive_realisations = None;
            }
        }
        if adaptive_realisations.is_none() {
            // Keep the existing safety gate when production has only an
            // averaged measurement. Independent sweeps are required before
            // accepting all-pass filters from the adaptive bootstrap.
            ap_per_channel = 0;
            advisory_override = Some(GdOptAdvisory::AllPassDisabledNoBootstrapRealisations);
        }
    }

    if matches!(config.optimizer.processing_mode, ProcessingMode::MixedPhase) {
        ap_per_channel = ap_per_channel.min(1);
    }

    let gd_config = GdOptConfig {
        sample_rate,
        max_delay_ms: gd_user_config.max_delay_ms,
        ap_per_channel,
        ap_min_freq,
        ap_max_freq,
        ap_min_q: gd_user_config.ap_min_q,
        ap_max_q: gd_user_config.ap_max_q,
        optimize_polarity,
        algorithm: config.optimizer.algorithm.clone(),
        strategy: config.optimizer.strategy.clone(),
        max_iter: gd_user_config.max_iter,
        popsize: gd_user_config.popsize,
        tol: gd_user_config.tol,
        seed: config.optimizer.seed,
    };

    let result = if let Some(realisations) = adaptive_realisations.as_deref() {
        if let ProcessingMode::Hybrid = config.optimizer.processing_mode {
            let xo_freq = config
                .optimizer
                .mixed_config
                .as_ref()
                .map(|m| m.crossover_freq)
                .unwrap_or(300.0);
            if band.1 > xo_freq {
                Err(format!(
                    "Hybrid mode: GD-Opt band_hi ({:.1} Hz) exceeds mixed_config crossover \
                     ({:.1} Hz). AP filters must stay in the IIR band.",
                    band.1, xo_freq,
                ))
            } else {
                optimize_group_delay_adaptive(&gd_channels, realisations, band, &gd_config)
            }
        } else {
            info!(
                "GD-Opt: adaptive all-pass bootstrap using {} sweep realisations",
                realisations.len()
            );
            optimize_group_delay_adaptive(&gd_channels, realisations, band, &gd_config)
        }
    } else {
        optimize_group_delay_for_mode(
            &gd_channels,
            band,
            &gd_config,
            &config.optimizer.processing_mode,
            config.optimizer.mixed_config.as_ref(),
        )
    };

    match result {
        Ok(gd_result) => {
            if gd_result.improvement_db < gd_user_config.min_improvement_db {
                info!(
                    "GD-Opt: minimal improvement ({:.1} dB), skipping",
                    gd_result.improvement_db
                );
                Some(GroupDelayOptSummary::from_advisory(
                    &GdOptAdvisory::MinimalImprovement {
                        improvement_db: gd_result.improvement_db,
                    },
                ))
            } else {
                let applied = apply_gd_opt_result(
                    &gd_result,
                    &gd_channel_names,
                    channel_results,
                    channel_chains,
                    sample_rate,
                );
                info!(
                    "GD-Opt: improvement {:.1} dB (pre={:.2}ms, post={:.2}ms) in band [{:.0}, {:.0}] Hz; applied={}",
                    gd_result.improvement_db,
                    gd_result.sum_gd_pre_rms_ms,
                    gd_result.sum_gd_post_rms_ms,
                    band.0,
                    band.1,
                    applied,
                );
                let mut summary = GroupDelayOptSummary::from_result_with_names(
                    &gd_result,
                    gd_channel_names.clone(),
                )
                .with_applied(applied);
                if let Some(advisory) = advisory_override {
                    summary.advisory = GroupDelayOptSummary::from_advisory(&advisory).advisory;
                    if matches!(advisory, GdOptAdvisory::MissingCoherenceDelayOnly) {
                        summary.mean_coherence = 0.0;
                    }
                }
                Some(summary)
            }
        }
        Err(e) => {
            info!("GD-Opt: skipped — {}", e);
            // Map known error messages to advisories
            if e.contains("PhaseLinear") {
                Some(GroupDelayOptSummary::from_advisory(
                    &GdOptAdvisory::PhaseLinearNoTarget,
                ))
            } else {
                None
            }
        }
    }
}

pub(in super::super) fn try_run_phase_linear_fir_gd(
    config: &RoomConfig,
    channel_results: &mut HashMap<String, ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
    sample_rate: f64,
    output_dir: Option<&Path>,
) -> Option<roomeq_engine::gd_opt::GroupDelayOptSummary> {
    use roomeq_engine::gd_opt::*;

    let PreparedGdInputs {
        gd_user_config,
        gd_channels,
        gd_channel_names,
        band,
        missing_coherence,
    } = match prepare_gd_inputs(config, channel_results, false) {
        Ok(inputs) => inputs,
        Err(summary) => return summary,
    };

    let gd_config = GdOptConfig {
        sample_rate,
        max_delay_ms: gd_user_config.max_delay_ms,
        ap_per_channel: 0,
        ap_min_freq: 20.0,
        ap_max_freq: 300.0,
        ap_min_q: gd_user_config.ap_min_q,
        ap_max_q: gd_user_config.ap_max_q,
        optimize_polarity: effective_optimize_polarity(
            gd_user_config.optimize_polarity,
            missing_coherence,
        ),
        algorithm: config.optimizer.algorithm.clone(),
        strategy: config.optimizer.strategy.clone(),
        max_iter: gd_user_config.max_iter,
        popsize: gd_user_config.popsize,
        tol: gd_user_config.tol,
        seed: config.optimizer.seed,
    };

    let gd_result = match optimize_group_delay(&gd_channels, band, &gd_config) {
        Ok(result) => result,
        Err(e) => {
            info!("GD-Opt FIR target: skipped — {}", e);
            return None;
        }
    };

    if gd_result.improvement_db < gd_user_config.min_improvement_db {
        return Some(GroupDelayOptSummary::from_advisory(
            &GdOptAdvisory::MinimalImprovement {
                improvement_db: gd_result.improvement_db,
            },
        ));
    }

    let target = build_gd_alignment_target(&gd_channels, &gd_result, &gd_config);
    let mut summary =
        GroupDelayOptSummary::from_result_with_names(&gd_result, gd_channel_names.clone());
    match apply_phase_linear_delay_target(
        channel_results,
        channel_chains,
        &gd_channel_names,
        &target.per_channel_delay_ms,
        &target.per_channel_polarity_inverted,
        sample_rate,
        output_dir.unwrap_or(Path::new(".")),
    ) {
        Ok(applied_delays) => {
            summary.applied = !applied_delays.is_empty();
            summary.channel_names = applied_delays
                .iter()
                .map(|(name, _, _)| name.clone())
                .collect();
            summary.per_channel_delay_ms =
                applied_delays.iter().map(|(_, delay, _)| *delay).collect();
            summary.per_channel_polarity_inverted = applied_delays
                .iter()
                .map(|(_, _, polarity)| *polarity)
                .collect();
            summary.per_channel_ap_count = vec![0; applied_delays.len()];
        }
        Err(error) => {
            summary.applied = false;
            summary.advisory = format!("gd_fir_delay_not_applied: {error}");
            return Some(summary);
        }
    }
    if missing_coherence {
        summary.advisory =
            GroupDelayOptSummary::from_advisory(&GdOptAdvisory::MissingCoherenceDelayOnly).advisory;
        summary.mean_coherence = 0.0;
    }
    Some(summary)
}
