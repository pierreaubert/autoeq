//! Optimizer configuration validation rules.

use super::super::helpers::PHASE_LINEAR_RECOMMENDED_MAX_FREQ_HZ;
use super::super::validation_result::ValidationContext;
use super::finite::{
    all_finite_nonneg, all_finite_nonneg_prefixed, all_finite_positive_prefixed,
    all_finite_prefixed, all_nonneg_prefixed, all_positive_prefixed, finite, finite_in,
    finite_nonneg, finite_opt, finite_opt_nonneg, finite_opt_positive, finite_positive,
};
use crate::config::{Cea2034CorrectionMode, MultiSeatStrategy, ProcessingMode};

pub fn rule_num_filters(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.num_filters == 0 {
        ctx.add_warning("num_filters is 0, no EQ will be applied");
    }
}

pub fn rule_freq_range(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.min_freq >= ctx.opt.max_freq {
        ctx.add_error(format!(
            "min_freq ({}) must be less than max_freq ({})",
            ctx.opt.min_freq, ctx.opt.max_freq
        ));
    }
    if ctx.opt.min_freq <= 0.0 {
        ctx.add_error(format!("min_freq ({}) must be positive", ctx.opt.min_freq));
    }
    if ctx.opt.max_freq > 24000.0 {
        ctx.add_warning(format!(
            "max_freq ({}) is above Nyquist for 48kHz sample rate",
            ctx.opt.max_freq
        ));
    }
}

/// Validate the optional active-correction support without changing the
/// observation band used by reports and acceptance.
pub fn rule_correction_band(ctx: &mut ValidationContext<'_>) {
    if let Some(policy) = ctx.opt.correction_band
        && let Err(error) = policy.validate_against(ctx.opt.min_freq, ctx.opt.max_freq)
    {
        ctx.add_error(format!("optimizer.correction_band: {error}"));
    }
}

pub fn rule_q_range(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.min_q > ctx.opt.max_q {
        ctx.add_error(format!(
            "min_q ({}) must be less than or equal to max_q ({})",
            ctx.opt.min_q, ctx.opt.max_q
        ));
    }
    if ctx.opt.min_q <= 0.0 {
        ctx.add_error(format!("min_q ({}) must be positive", ctx.opt.min_q));
    }
}

pub fn rule_finite_numeric_bounds(ctx: &mut ValidationContext<'_>) {
    for (name, value) in [
        ("min_freq", ctx.opt.min_freq),
        ("max_freq", ctx.opt.max_freq),
        ("min_q", ctx.opt.min_q),
        ("max_q", ctx.opt.max_q),
        ("min_db", ctx.opt.min_db),
        ("max_db", ctx.opt.max_db),
        ("tolerance", ctx.opt.tolerance),
        ("atolerance", ctx.opt.atolerance),
    ] {
        if !value.is_finite() {
            ctx.add_error(format!("{name} must be finite, got {value}"));
        }
    }
}

/// Finiteness (and documented-range) validation for every numeric
/// policy field participating in optimization.
///
/// JSON cannot encode NaN, but programmatic Rust configs can, and the
/// per-block rules below compare with ordered operators (`< 0.0`), which
/// NaN silently passes. This rule makes non-finite values an explicit,
/// named error before any adaptation runs. It adds no new policy ranges
/// beyond the ones the field documentation already states.
pub fn rule_finite_policy_fields(ctx: &mut ValidationContext<'_>) {
    let opt = ctx.opt;
    all_finite_nonneg(
        ctx,
        &[
            ("tolerance", opt.tolerance),
            ("atolerance", opt.atolerance),
            ("min_filter_improvement", opt.min_filter_improvement),
            ("elimination_threshold", opt.elimination_threshold),
            (
                "max_crossover_cancellation_db",
                opt.max_crossover_cancellation_db,
            ),
        ],
    );
    finite_opt_positive(ctx, "time_budget_seconds", opt.time_budget_seconds);
    finite_opt_nonneg(
        ctx,
        "bo_posterior_std_threshold",
        opt.bo_posterior_std_threshold,
    );
    finite_opt_nonneg(ctx, "temperature_margin_c", opt.temperature_margin_c);
    if let Some(ref mimo) = opt.mimo_active_damping {
        finite_in(
            ctx,
            "mimo_active_damping.max_freq_hz",
            mimo.max_freq_hz,
            20.0,
            500.0,
        );
        if !mimo.max_support_level_db.is_finite() || mimo.max_support_level_db > 0.0 {
            ctx.add_error(format!(
                "mimo_active_damping.max_support_level_db must be finite and <= 0.0, got {}",
                mimo.max_support_level_db
            ));
        }
        if mimo.tap_length < 16 {
            ctx.add_error(format!(
                "mimo_active_damping.tap_length must be >= 16, got {}",
                mimo.tap_length
            ));
        }
    }
    finite_opt(
        ctx,
        "from_measurement_slope_override",
        opt.from_measurement_slope_override,
    );
    for (channel, gain) in &opt.permitted_output_gain_db {
        if channel.is_empty() {
            ctx.add_error("permitted_output_gain_db keys must be non-empty");
        }
        finite(ctx, "permitted_output_gain_db values", *gain);
    }
    for bound in opt.upper_band_acoustic_bounds.values().flatten() {
        let [lo, hi] = bound.band_hz;
        if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo >= hi {
            ctx.add_error(format!(
                "upper_band_acoustic_bounds band_hz must be finite with 0 < lo < hi, got [{lo}, {hi}]"
            ));
        }
        finite(
            ctx,
            "upper_band_acoustic_bounds.max_spl_db",
            bound.max_spl_db,
        );
        if let Some(rolloff) = bound.rolloff_db_per_oct
            && (!rolloff.is_finite() || rolloff > 0.0)
        {
            ctx.add_error(format!(
                "upper_band_acoustic_bounds.rolloff_db_per_oct must be finite and <= 0, got {rolloff}"
            ));
        }
    }
    if let Some(v) = opt.psychoacoustic_smoothing {
        all_finite_prefixed(
            ctx,
            "psychoacoustic_smoothing",
            &[("low_freq", v.low_freq), ("high_freq", v.high_freq)],
        );
    }
    if let Some(v) = opt.asymmetric_loss_config {
        all_finite_prefixed(
            ctx,
            "asymmetric_loss_config",
            &[
                ("transition_freq", v.transition_freq),
                ("peak_weight", v.peak_weight),
                ("dip_weight", v.dip_weight),
                ("bass_peak_weight", v.bass_peak_weight),
                ("bass_dip_weight", v.bass_dip_weight),
            ],
        );
    }
    if let Some(v) = opt.audibility_deadband {
        all_finite_prefixed(
            ctx,
            "audibility_deadband",
            &[
                ("bass_db", v.bass_db),
                ("mid_db", v.mid_db),
                ("treble_db", v.treble_db),
                ("bass_mid_hz", v.bass_mid_hz),
                ("mid_treble_hz", v.mid_treble_hz),
                ("schroeder_hz", v.schroeder_hz),
            ],
        );
    }
    if let Some(v) = &opt.filter_audibility {
        all_finite_prefixed(
            ctx,
            "filter_audibility",
            &[
                ("jnd_db", v.jnd_db),
                ("min_audible_erb_width", v.min_audible_erb_width),
                ("mode_proximity_ban_erbs", v.mode_proximity_ban_erbs),
                ("hf_guard_max_q", v.hf_guard_max_q),
                (
                    "elimination_loudness_delta_sones",
                    v.elimination_loudness_delta_sones,
                ),
            ],
        );
        finite_opt_positive(
            ctx,
            "filter_audibility.hf_guard_start_hz",
            v.hf_guard_start_hz,
        );
        finite_opt(
            ctx,
            "filter_audibility.listening_level_phon",
            v.listening_level_phon,
        );
    }
    if let Some(v) = opt.high_frequency_correction {
        all_finite_prefixed(
            ctx,
            "high_frequency_correction",
            &[
                ("start_hz", v.start_hz),
                ("extra_deadband_db", v.extra_deadband_db),
                ("max_q", v.max_q),
            ],
        );
    }
    if let Some(v) = &opt.early_late_correction {
        all_finite_prefixed(
            ctx,
            "early_late_correction",
            &[
                ("direct_window_ms", v.direct_window_ms),
                ("early_window_ms", v.early_window_ms),
                ("late_window_ms", v.late_window_ms),
                ("early_cue_risk_db", v.early_cue_risk_db),
            ],
        );
    }
    if let Some(v) = &opt.excursion_protection {
        all_finite_prefixed(
            ctx,
            "excursion_protection",
            &[
                ("f3_reference_min_hz", v.f3_reference_min_hz),
                ("f3_reference_max_hz", v.f3_reference_max_hz),
                ("margin_octaves", v.margin_octaves),
            ],
        );
        finite_opt(ctx, "excursion_protection.manual_f3_hz", v.manual_f3_hz);
    }
    if let Some(v) = &opt.phase_alignment {
        all_finite_prefixed(
            ctx,
            "phase_alignment",
            &[
                ("min_freq", v.min_freq),
                ("max_freq", v.max_freq),
                ("max_delay_ms", v.max_delay_ms),
            ],
        );
    }
    if let Some(v) = &opt.group_delay {
        all_finite_prefixed(
            ctx,
            "group_delay",
            &[
                ("max_delay_ms", v.max_delay_ms),
                ("ap_min_q", v.ap_min_q),
                ("ap_max_q", v.ap_max_q),
                ("coherence_threshold", v.coherence_threshold),
                ("min_improvement_db", v.min_improvement_db),
                ("tol", v.tol),
            ],
        );
    }
    if let Some(v) = &opt.multi_seat {
        finite_nonneg(ctx, "multi_seat.max_deviation_db", v.max_deviation_db);
        finite(ctx, "multi_seat.primary_seat_weight", v.primary_seat_weight);
        if let Some(weights) = &v.seat_weights {
            for weight in weights {
                finite(ctx, "multi_seat.seat_weights", *weight);
            }
        }
    }
    if let Some(v) = &opt.mixed_config {
        finite_positive(ctx, "mixed_config.crossover_freq", v.crossover_freq);
    }
    if let Some(v) = &opt.cea2034_correction {
        all_finite_prefixed(
            ctx,
            "cea2034_correction",
            &[
                ("nearfield_threshold_m", v.nearfield_threshold_m),
                ("max_q", v.max_q),
                ("max_db", v.max_db),
                ("min_db", v.min_db),
            ],
        );
        finite_opt_positive(
            ctx,
            "cea2034_correction.listening_distance_m",
            v.listening_distance_m,
        );
        finite_opt_nonneg(
            ctx,
            "cea2034_correction.system_latency_ms",
            v.system_latency_ms,
        );
        finite_opt_positive(ctx, "cea2034_correction.min_freq", v.min_freq);
    }
    if let Some(v) = &opt.schroeder_split {
        finite_positive(ctx, "schroeder_split.schroeder_freq", v.schroeder_freq);
        all_finite_prefixed(
            ctx,
            "schroeder_split.low_freq_config",
            &[
                ("min_q", v.low_freq_config.min_q),
                ("max_q", v.low_freq_config.max_q),
            ],
        );
        finite_opt(
            ctx,
            "schroeder_split.low_freq_config.max_db",
            v.low_freq_config.max_db,
        );
    }
    if let Some(v) = &opt.target_response {
        finite(
            ctx,
            "target_response.slope_db_per_octave",
            v.slope_db_per_octave,
        );
        all_finite_positive_prefixed(
            ctx,
            "target_response",
            &[
                ("reference_freq", v.reference_freq),
                ("preference.bass_shelf_freq", v.preference.bass_shelf_freq),
                (
                    "preference.treble_shelf_freq",
                    v.preference.treble_shelf_freq,
                ),
            ],
        );
        all_finite_prefixed(
            ctx,
            "target_response.preference",
            &[
                ("bass_shelf_db", v.preference.bass_shelf_db),
                ("treble_shelf_db", v.preference.treble_shelf_db),
            ],
        );
    }
    if let Some(v) = &opt.epa_config {
        all_finite_prefixed(
            ctx,
            "epa_config",
            &[
                ("listening_level_phon", v.listening_level_phon),
                ("target_sharpness", v.target_sharpness),
                ("max_roughness", v.max_roughness),
                ("evaluation_weight", v.evaluation_weight),
                ("potency_weight", v.potency_weight),
                ("activity_weight", v.activity_weight),
                ("flatness_erb_weight", v.flatness_erb_weight),
                ("flatness_band_weight", v.flatness_band_weight),
            ],
        );
        let bands = &v.flatness_band_weights;
        all_finite_prefixed(
            ctx,
            "epa_config.flatness_band_weights",
            &[
                ("bass_min", bands.bass_min),
                ("bass_max", bands.bass_max),
                ("mid_min", bands.mid_min),
                ("mid_max", bands.mid_max),
                ("treble_min", bands.treble_min),
                ("treble_max", bands.treble_max),
                ("bass_weight", bands.bass_weight),
                ("mid_weight", bands.mid_weight),
                ("treble_weight", bands.treble_weight),
            ],
        );
        if bands.bass_min >= bands.bass_max
            || bands.mid_min >= bands.mid_max
            || bands.treble_min >= bands.treble_max
        {
            ctx.add_error("epa_config.flatness_band_weights require min < max per band");
        }
        let tm = &v.temporal_masking;
        all_finite_nonneg_prefixed(
            ctx,
            "epa_config.temporal_masking",
            &[
                ("weight", tm.weight),
                ("ir_weight", tm.ir_weight),
                ("pre_mask_ms", tm.pre_mask_ms),
                ("post_mask_ms", tm.post_mask_ms),
                ("pre_ringing_weight", tm.pre_ringing_weight),
                ("post_ringing_weight", tm.post_ringing_weight),
            ],
        );
        finite(
            ctx,
            "epa_config.temporal_masking.ir_audibility_threshold_db",
            tm.ir_audibility_threshold_db,
        );
    }
    if let Some(v) = &opt.sub_config {
        all_finite_prefixed(
            ctx,
            "sub_config",
            &[
                ("min_db", v.min_db),
                ("max_db", v.max_db),
                ("min_q", v.min_q),
                ("max_q", v.max_q),
            ],
        );
        if v.min_db > v.max_db {
            ctx.add_error("sub_config requires min_db <= max_db");
        }
        if v.min_q <= 0.0 || v.max_q < v.min_q {
            ctx.add_error("sub_config requires 0 < min_q <= max_q");
        }
    }
    if let Some(v) = &opt.channel_matching {
        finite_nonneg(ctx, "channel_matching.threshold_db", v.threshold_db);
    }
    if let Some(mm) = &opt.multi_measurement {
        if let Some(v) = &mm.spatial_robustness {
            finite_nonneg(
                ctx,
                "multi_measurement.spatial_robustness.variance_threshold_db",
                v.variance_threshold_db,
            );
            all_finite_positive_prefixed(
                ctx,
                "multi_measurement.spatial_robustness",
                &[
                    ("transition_width_db", v.transition_width_db),
                    ("mask_smoothing_octaves", v.mask_smoothing_octaves),
                ],
            );
            finite_in(
                ctx,
                "multi_measurement.spatial_robustness.min_correction_depth",
                v.min_correction_depth,
                0.0,
                1.0,
            );
        }
        if let Some(v) = &mm.rir_prototype {
            for component in v.reference_position.into_iter().chain(v.source_position) {
                finite(ctx, "multi_measurement.rir_prototype positions", component);
            }
            for component in v.microphone_positions.iter().flatten() {
                finite(
                    ctx,
                    "multi_measurement.rir_prototype.microphone_positions",
                    *component,
                );
            }
            if let crate::rir_prototype_config::DistanceWeightMode::Gaussian { sigma_m } =
                v.distance_mode
            {
                finite_positive(
                    ctx,
                    "multi_measurement.rir_prototype.distance_mode.sigma_m",
                    sigma_m,
                );
            }
            if let crate::rir_prototype_config::DirectivityModel::SphericalHead { radius_m } =
                v.directivity
            {
                finite_positive(
                    ctx,
                    "multi_measurement.rir_prototype.directivity.radius_m",
                    radius_m,
                );
            }
        }
    }
    if let Some(v) = &opt.fir {
        finite_positive(ctx, "fir.phase_smoothing", v.phase_smoothing);
        finite_opt(ctx, "fir.max_boost_db", v.max_boost_db);
        if let Some(pre) = &v.pre_ringing {
            finite(ctx, "fir.pre_ringing.threshold_db", pre.threshold_db);
            finite_positive(ctx, "fir.pre_ringing.max_time_s", pre.max_time_s);
        }
    }
    for (name, config) in [
        ("mixed_phase", &opt.mixed_phase),
        ("phase_correction", &opt.phase_correction),
    ] {
        let Some(v) = config else {
            continue;
        };
        let a = &v.assessment;
        all_finite_positive_prefixed(
            ctx,
            name,
            &[
                ("max_fir_length_ms", v.max_fir_length_ms),
                ("phase_smoothing_octaves", v.phase_smoothing_octaves),
                ("assessment.smooth_narrow_oct", a.smooth_narrow_oct),
                ("assessment.smooth_wide_oct", a.smooth_wide_oct),
            ],
        );
        all_finite_prefixed(
            ctx,
            name,
            &[
                ("pre_ringing_threshold_db", v.pre_ringing_threshold_db),
                ("min_spatial_depth", v.min_spatial_depth),
                ("assessment.snr_floor_db", a.snr_floor_db),
            ],
        );
        finite_opt_positive(
            ctx,
            &format!("{name}.max_correction_latency_ms"),
            v.max_correction_latency_ms,
        );
        all_finite_nonneg_prefixed(
            ctx,
            name,
            &[
                ("assessment.taper_oct", a.taper_oct),
                ("assessment.consistency_tol_ms", a.consistency_tol_ms),
                ("assessment.dip_depth_db", a.dip_depth_db),
            ],
        );
        finite_in(
            ctx,
            &format!("{name}.assessment.min_valid_fraction"),
            a.min_valid_fraction,
            0.0,
            1.0,
        );
    }
}

/// Explicit search-budget policies must be self-valid and must not
/// contradict the legacy fields they shadow.
pub fn rule_search_budget_consistency(ctx: &mut ValidationContext<'_>) {
    let Some(policy) = &ctx.opt.search_budget else {
        return;
    };
    if let Err(error) = policy.validate() {
        ctx.add_error(format!("search_budget: {error}"));
    }
    if policy.search_evaluations.get() != ctx.opt.max_iter {
        ctx.add_error(format!(
            "search_budget.search_evaluations ({}) conflicts with max_iter ({}); \
             set one effective search allowance",
            policy.search_evaluations.get(),
            ctx.opt.max_iter
        ));
    }
    if let (Some(policy_seed), Some(seed)) = (policy.seed, ctx.opt.seed)
        && policy_seed != seed
    {
        ctx.add_error(format!(
            "search_budget.seed ({policy_seed}) conflicts with seed ({seed})"
        ));
    }
}

pub fn rule_gain_envelopes(ctx: &mut ValidationContext<'_>) {
    for error in ctx.opt.gain_envelope_errors() {
        ctx.add_error(error);
    }
}

pub fn rule_smooth_n(ctx: &mut ValidationContext<'_>) {
    if !(1..=48).contains(&ctx.opt.smooth_n) {
        ctx.add_error(format!(
            "smooth_n ({}) must be in range [1..48]",
            ctx.opt.smooth_n
        ));
    }
}

pub fn rule_psychoacoustic_smoothing(ctx: &mut ValidationContext<'_>) {
    let Some(smoothing) = ctx.opt.psychoacoustic_smoothing else {
        return;
    };
    if smoothing.low_freq_n == 0 || smoothing.high_freq_n == 0 {
        ctx.add_error("psychoacoustic_smoothing low_freq_n/high_freq_n must be at least 1");
    }
    if smoothing.low_freq <= 0.0 || smoothing.high_freq <= smoothing.low_freq {
        ctx.add_error(format!(
            "psychoacoustic_smoothing requires 0 < low_freq < high_freq (got {:.1}..{:.1})",
            smoothing.low_freq, smoothing.high_freq
        ));
    }
}

pub fn rule_asymmetric_loss(ctx: &mut ValidationContext<'_>) {
    let Some(asym) = ctx.opt.asymmetric_loss_config else {
        return;
    };
    if asym.transition_freq <= 0.0 {
        ctx.add_error(format!(
            "asymmetric_loss_config.transition_freq ({}) must be positive",
            asym.transition_freq
        ));
    }
    if asym.peak_weight < 0.0
        || asym.dip_weight < 0.0
        || asym.bass_peak_weight < 0.0
        || asym.bass_dip_weight < 0.0
    {
        ctx.add_error("asymmetric_loss_config weights must be non-negative");
    }
}

pub fn rule_audibility_deadband(ctx: &mut ValidationContext<'_>) {
    let Some(deadband) = ctx.opt.audibility_deadband else {
        return;
    };
    if deadband.bass_db < 0.0 || deadband.mid_db < 0.0 || deadband.treble_db < 0.0 {
        ctx.add_error("audibility_deadband thresholds must be non-negative");
    }
    if deadband.bass_mid_hz <= 0.0 || deadband.mid_treble_hz <= deadband.bass_mid_hz {
        ctx.add_error(format!(
            "audibility_deadband requires 0 < bass_mid_hz < mid_treble_hz (got {:.1}..{:.1})",
            deadband.bass_mid_hz, deadband.mid_treble_hz
        ));
    }
    if deadband.schroeder_hz <= 0.0 {
        ctx.add_error(format!(
            "audibility_deadband.schroeder_hz ({}) must be positive",
            deadband.schroeder_hz
        ));
    }
}

pub fn rule_filter_audibility(ctx: &mut ValidationContext<'_>) {
    let Some(veto) = ctx.opt.filter_audibility else {
        return;
    };
    all_positive_prefixed(
        ctx,
        "filter_audibility",
        &[
            ("jnd_db", veto.jnd_db),
            ("min_audible_erb_width", veto.min_audible_erb_width),
        ],
    );
    all_nonneg_prefixed(
        ctx,
        "filter_audibility",
        &[
            ("mode_proximity_ban_erbs", veto.mode_proximity_ban_erbs),
            (
                "elimination_loudness_delta_sones",
                veto.elimination_loudness_delta_sones,
            ),
        ],
    );
    if veto.hf_guard_enabled {
        if veto.hf_guard_start_hz.is_some_and(|hz| hz <= 0.0) {
            ctx.add_error(format!(
                "filter_audibility.hf_guard_start_hz ({:?}) must be positive",
                veto.hf_guard_start_hz
            ));
        }
        all_positive_prefixed(
            ctx,
            "filter_audibility",
            &[("hf_guard_max_q", veto.hf_guard_max_q)],
        );
    }
    if !veto.report_only && !veto.enforcement_authorized() {
        ctx.add_warning(
            "filter_audibility.report_only is false without \
             allow_enforcement_with_experimental_proxy: stays advisory, no filters will be removed",
        );
    } else if !veto.report_only {
        ctx.add_warning(
            "filter_audibility.report_only is false: inaudible filters will be removed \
             under the experimental proxy (verify veto counts before relying on it)",
        );
    }
}

/// Shape validation for the Stage 0 cumulative pruning budget.
///
/// The budget is recorded and reported against; it is not enforced yet
/// (enforcement arrives with the Stage 1 cumulative checks). These errors
/// reject nonsense shapes only — a set budget changes no optimizer output.
pub fn rule_pruning_budget(ctx: &mut ValidationContext<'_>) {
    let Some(budget) = ctx.opt.pruning_budget.as_ref() else {
        return;
    };
    match budget.max_cumulative_delta {
        Some(cap) if !cap.is_finite() => {
            ctx.add_error(format!(
                "pruning_budget.max_cumulative_delta ({cap}) must be finite"
            ));
        }
        Some(cap) if cap < 0.0 => {
            ctx.add_error(format!(
                "pruning_budget.max_cumulative_delta ({cap}) must be non-negative"
            ));
        }
        _ => {}
    }
    if let Some(evaluation) = &budget.evaluation {
        match evaluation.condition_ids() {
            Err(reason) => ctx.add_error(format!("pruning_budget.evaluation: {reason}")),
            Ok(ids) if !budget.conditions.is_empty() => {
                let generated: std::collections::BTreeSet<_> = ids.iter().collect();
                let declared: std::collections::BTreeSet<_> = budget.conditions.iter().collect();
                if declared.len() != budget.conditions.len() || generated != declared {
                    ctx.add_error(String::from("pruning_budget.conditions must match every generated evaluation condition exactly once"));
                }
            }
            Ok(_) => {}
        }
    }
}

pub fn rule_high_frequency_correction(ctx: &mut ValidationContext<'_>) {
    let Some(hf) = ctx.opt.high_frequency_correction else {
        return;
    };
    all_positive_prefixed(
        ctx,
        "high_frequency_correction",
        &[("start_hz", hf.start_hz), ("max_q", hf.max_q)],
    );
    all_nonneg_prefixed(
        ctx,
        "high_frequency_correction",
        &[("extra_deadband_db", hf.extra_deadband_db)],
    );
    if hf.smoothing_n == 0 {
        ctx.add_error("high_frequency_correction.smoothing_n must be at least 1");
    }
    if hf.max_q < ctx.opt.min_q {
        ctx.add_error(format!(
            "high_frequency_correction.max_q ({}) must be >= optimizer.min_q ({})",
            hf.max_q, ctx.opt.min_q
        ));
    }
}

pub fn rule_tilt_stage(ctx: &mut ValidationContext<'_>) {
    let Some(tilt) = ctx.opt.tilt_stage else {
        return;
    };
    if !tilt.enabled {
        return;
    }
    if ctx.opt.peq_model.as_str() != "pk" {
        ctx.add_error(format!(
            "tilt_stage requires peq_model 'pk' (got '{}'): the tilt pair is only defined after peak filters",
            ctx.opt.peq_model
        ));
    }
    let [band_lo, band_hi] = ctx.opt.active_correction_band();
    for (name, band) in [
        ("ls_band_hz", tilt.ls_band_hz),
        ("hs_band_hz", tilt.hs_band_hz),
    ] {
        let Some([lo, hi]) = band else {
            continue;
        };
        if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 {
            ctx.add_error(format!(
                "tilt_stage.{name} ([{lo}, {hi}]) must be finite with a positive lower edge"
            ));
            continue;
        }
        if lo >= hi {
            ctx.add_error(format!(
                "tilt_stage.{name} ([{lo}, {hi}]) must ascend (lo < hi)"
            ));
            continue;
        }
        if hi <= band_lo || lo >= band_hi {
            ctx.add_error(format!(
                "tilt_stage.{name} ([{lo}, {hi}]) lies fully outside the correction band [{band_lo}, {band_hi}]"
            ));
        }
    }
}

pub fn rule_early_late_correction(ctx: &mut ValidationContext<'_>) {
    let Some(early_late) = ctx.opt.early_late_correction else {
        return;
    };
    if early_late.direct_window_ms <= 0.0
        || early_late.early_window_ms <= early_late.direct_window_ms
        || early_late.late_window_ms <= early_late.early_window_ms
    {
        ctx.add_error(format!(
            "early_late_correction windows must satisfy 0 < direct < early < late (got {:.1}, {:.1}, {:.1} ms)",
            early_late.direct_window_ms,
            early_late.early_window_ms,
            early_late.late_window_ms
        ));
    }
    if !early_late.early_cue_risk_db.is_finite() {
        ctx.add_error("early_late_correction.early_cue_risk_db must be finite");
    }
}

pub fn rule_validation_bundle(ctx: &mut ValidationContext<'_>) {
    if let Some(bundle) = ctx.opt.validation_bundle
        && !bundle.target_lufs.is_finite()
    {
        ctx.add_error("validation_bundle.target_lufs must be finite");
    }
}

pub fn rule_gain_bounds(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.min_db > ctx.opt.max_db {
        ctx.add_error(format!(
            "min_db ({}) must be less than or equal to max_db ({})",
            ctx.opt.min_db, ctx.opt.max_db
        ));
    }
}

pub fn rule_excursion_protection(ctx: &mut ValidationContext<'_>) {
    let Some(excursion) = &ctx.opt.excursion_protection else {
        return;
    };
    if excursion.f3_reference_min_hz <= 0.0
        || excursion.f3_reference_max_hz <= excursion.f3_reference_min_hz
    {
        ctx.add_error(format!(
            "excursion_protection F3 reference band must satisfy 0 < min < max (got {:.1}..{:.1})",
            excursion.f3_reference_min_hz, excursion.f3_reference_max_hz
        ));
    }
    if !matches!(excursion.filter_order, 2 | 4 | 6 | 8) {
        ctx.add_error(format!(
            "excursion_protection.filter_order ({}) must be one of 2, 4, 6, or 8",
            excursion.filter_order
        ));
    }
    if !excursion.auto_detect_f3
        && excursion
            .manual_f3_hz
            .is_none_or(|frequency| !frequency.is_finite() || frequency <= 0.0)
    {
        ctx.add_error(format!(
            "excursion_protection.manual_f3_hz must be finite and positive when auto_detect_f3 is false (got {:?})",
            excursion.manual_f3_hz
        ));
    }
    if !excursion.margin_octaves.is_finite() || excursion.margin_octaves < 0.0 {
        ctx.add_error(format!(
            "excursion_protection.margin_octaves must be finite and nonnegative (got {})",
            excursion.margin_octaves
        ));
    }
}

pub fn rule_phase_alignment(ctx: &mut ValidationContext<'_>) {
    let Some(phase) = &ctx.opt.phase_alignment else {
        return;
    };
    if phase.min_freq <= 0.0 || phase.max_freq <= phase.min_freq {
        ctx.add_error(format!(
            "phase_alignment requires 0 < min_freq < max_freq (got {}..{})",
            phase.min_freq, phase.max_freq
        ));
    }
    if !phase.max_delay_ms.is_finite() || phase.max_delay_ms <= 0.0 {
        ctx.add_error("phase_alignment.max_delay_ms must be finite and positive");
    }
}

pub fn rule_group_delay(ctx: &mut ValidationContext<'_>) {
    let Some(group_delay) = &ctx.opt.group_delay else {
        return;
    };
    if group_delay.ap_min_q <= 0.0 || group_delay.ap_min_q > group_delay.ap_max_q {
        ctx.add_error(format!(
            "group_delay requires 0 < ap_min_q <= ap_max_q (got {}..{})",
            group_delay.ap_min_q, group_delay.ap_max_q
        ));
    }
    if !group_delay.max_delay_ms.is_finite() || group_delay.max_delay_ms <= 0.0 {
        ctx.add_error("group_delay.max_delay_ms must be finite and positive");
    }
    if !group_delay.coherence_threshold.is_finite()
        || !(0.0..=1.0).contains(&group_delay.coherence_threshold)
    {
        ctx.add_error("group_delay.coherence_threshold must be in [0, 1]");
    }
    if !group_delay.min_improvement_db.is_finite() || group_delay.min_improvement_db < 0.0 {
        ctx.add_error("group_delay.min_improvement_db must be finite and non-negative");
    }
    if !group_delay.tol.is_finite() || group_delay.tol <= 0.0 {
        ctx.add_error("group_delay.tol must be finite and positive");
    }
    if group_delay.max_iter == 0 {
        ctx.add_error("group_delay.max_iter must be at least 1");
    }
    if group_delay.popsize == 0 {
        ctx.add_error("group_delay.popsize must be at least 1");
    }
}

pub fn rule_smoothness_penalty(ctx: &mut ValidationContext<'_>) {
    let Some(smoothness) = &ctx.opt.smoothness_penalty else {
        return;
    };
    all_finite_nonneg_prefixed(
        ctx,
        "smoothness_penalty",
        &[
            ("tv2_weight", smoothness.tv2_weight),
            ("modal_weight_scale", smoothness.modal_weight_scale),
        ],
    );
    finite_positive(ctx, "smoothness_penalty.exponent", smoothness.exponent);
    finite_opt_positive(
        ctx,
        "smoothness_penalty.schroeder_hz",
        smoothness.schroeder_hz,
    );
}

pub fn rule_decomposed_correction(ctx: &mut ValidationContext<'_>) {
    let Some(config) = &ctx.opt.decomposed_correction else {
        return;
    };
    all_finite_positive_prefixed(
        ctx,
        "decomposed_correction",
        &[
            ("schroeder_freq", config.schroeder_freq),
            ("transition_width_oct", config.transition_width_oct),
            ("min_mode_q", config.min_mode_q),
            ("fdw_cycles", config.fdw_cycles),
            ("fdw_smoothing_octaves", config.fdw_smoothing_octaves),
        ],
    );
    finite_nonneg(
        ctx,
        "decomposed_correction.min_mode_prominence_db",
        config.min_mode_prominence_db,
    );
    for (name, value) in [
        ("mode_correction_weight", config.mode_correction_weight),
        ("early_reflection_weight", config.early_reflection_weight),
        ("steady_state_weight", config.steady_state_weight),
    ] {
        finite_in(
            ctx,
            &format!("decomposed_correction.{name}"),
            value,
            0.0,
            1.0,
        );
    }
    if !config.fdw_min_window_ms.is_finite()
        || !config.fdw_max_window_ms.is_finite()
        || config.fdw_min_window_ms <= 0.0
        || config.fdw_max_window_ms < config.fdw_min_window_ms
    {
        ctx.add_error("decomposed_correction FDW windows must be finite, positive, and min <= max");
    }
}

pub fn rule_auto_optimizer(ctx: &mut ValidationContext<'_>) {
    let Some(auto) = &ctx.opt.auto_optimizer else {
        return;
    };
    if !auto.enabled {
        return;
    }

    if auto.min_filters == 0 {
        ctx.add_error("auto_optimizer.min_filters must be at least 1");
    }
    if auto.max_filters == 0 {
        ctx.add_error("auto_optimizer.max_filters must be at least 1");
    }
    if auto.min_filters > auto.max_filters {
        ctx.add_error(format!(
            "auto_optimizer.min_filters ({}) must be <= max_filters ({})",
            auto.min_filters, auto.max_filters
        ));
    }
    if !auto.filter_count && !auto.q_bounds && !auto.gain_bounds {
        ctx.add_warning("auto_optimizer is enabled but all automatic selection flags are disabled");
    }
    if auto.filter_count
        && auto.max_filters < 2
        && ctx
            .opt
            .schroeder_split
            .as_ref()
            .is_some_and(|split| split.enabled)
    {
        ctx.add_error(
            "auto_optimizer.max_filters must be at least 2 when schroeder_split is enabled",
        );
    }
}

pub fn rule_multi_seat(ctx: &mut ValidationContext<'_>) {
    let Some(multi_seat) = &ctx.opt.multi_seat else {
        return;
    };
    if !multi_seat.enabled {
        if multi_seat.optimize_polarity
            || multi_seat.allpass_filters_per_sub > 0
            || multi_seat.continuous_area.is_some()
            || multi_seat.search.is_some()
        {
            ctx.add_warning(
                "multi_seat is disabled; optimize_polarity, allpass_filters_per_sub, \
                 continuous_area, or search are set but inactive",
            );
        }
        return;
    }
    if multi_seat.strategy != MultiSeatStrategy::ContinuousArea
        && multi_seat.continuous_area.is_some()
    {
        ctx.add_warning(
            "multi_seat.continuous_area is set but strategy is not continuous_area; \
             the prior is not consulted",
        );
    }
    let search = multi_seat.effective_search();
    for error in search.validate() {
        ctx.add_error(error);
    }
    if multi_seat.allpass_filters_per_sub > search.max_allpass_per_sub {
        ctx.add_error(format!(
            "multi_seat.allpass_filters_per_sub ({}) exceeds \
             multi_seat.search.max_allpass_per_sub ({})",
            multi_seat.allpass_filters_per_sub, search.max_allpass_per_sub
        ));
    }

    if multi_seat.max_deviation_db < 0.0 {
        ctx.add_error(format!(
            "multi_seat.max_deviation_db ({}) must be non-negative",
            multi_seat.max_deviation_db
        ));
    }
    if !multi_seat.primary_seat_weight.is_finite() || multi_seat.primary_seat_weight <= 0.0 {
        ctx.add_error(format!(
            "multi_seat.primary_seat_weight ({}) must be positive",
            multi_seat.primary_seat_weight
        ));
    }
    if let Some(weights) = &multi_seat.seat_weights {
        if weights.is_empty() {
            ctx.add_error("multi_seat.seat_weights must not be empty");
        }
        for (idx, weight) in weights.iter().enumerate() {
            if !weight.is_finite() || *weight < 0.0 {
                ctx.add_error(format!(
                    "multi_seat.seat_weights[{}] ({}) must be finite and non-negative",
                    idx, weight
                ));
            }
        }
    }
}

pub fn rule_max_iter(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.max_iter == 0 {
        ctx.add_warning("max_iter is 0, optimization will not run");
    }
}

pub fn rule_algorithm(ctx: &mut ValidationContext<'_>) {
    let valid_prefixes = ["nlopt:", "autoeq:"];
    let valid_bare = ["cobyla", "de", "cmaes", "cma-es", "lm", "hybrid-lm", "hybrid_lm"];
    let algo = ctx.opt.algorithm.as_str();
    let is_known = valid_prefixes.iter().any(|p| algo.starts_with(p)) || valid_bare.contains(&algo);
    if !is_known {
        ctx.add_warning(format!(
            "Unknown algorithm '{}', may not be supported",
            ctx.opt.algorithm
        ));
    }
}

pub fn rule_loss_type(ctx: &mut ValidationContext<'_>) {
    let valid_loss_types = ["flat", "headphone_flat", "score", "epa"];
    if !valid_loss_types.contains(&ctx.opt.loss_type.as_str()) {
        ctx.add_error(format!(
            "Unknown loss_type '{}', must be one of {:?}",
            ctx.opt.loss_type, valid_loss_types
        ));
    } else if ctx.opt.loss_type == "epa" {
        ctx.add_warning(
            "loss_type 'epa' is experimental: transfer-response EPA descriptors are diagnostic heuristics, not validated programme loudness, roughness, or measured decay"
                .to_string(),
        );
    }
}

pub fn rule_peq_model(ctx: &mut ValidationContext<'_>) {
    let valid_peq_models = [
        "pk",
        "hp-pk",
        "ls-pk",
        "hp-pk-lp",
        "ls-pk-hs",
        "pk-ls-hs",
        "free-pk-free",
        "free",
    ];
    if !valid_peq_models.contains(&ctx.opt.peq_model.as_str()) {
        ctx.add_warning(format!(
            "Unknown peq_model '{}', may not be supported",
            ctx.opt.peq_model
        ));
    }
}

pub fn rule_cea2034_correction(ctx: &mut ValidationContext<'_>) {
    let Some(ref cea) = ctx.opt.cea2034_correction else {
        return;
    };
    if !cea.enabled {
        return;
    }

    if cea.num_filters == 0 || cea.num_filters > 20 {
        ctx.add_error(format!(
            "cea2034_correction.num_filters ({}) must be in range [1..20]",
            cea.num_filters
        ));
    }
    if cea.max_q <= 0.0 {
        ctx.add_error(format!(
            "cea2034_correction.max_q ({}) must be positive",
            cea.max_q
        ));
    }
    if cea.min_db >= 0.0 {
        ctx.add_warning(format!(
            "cea2034_correction.min_db ({}) is non-negative; speaker correction typically needs cuts",
            cea.min_db
        ));
    }
    if cea.max_db < cea.min_db {
        ctx.add_error(format!(
            "cea2034_correction.max_db ({}) must be >= min_db ({})",
            cea.max_db, cea.min_db
        ));
    }
    if cea.correction_mode == Cea2034CorrectionMode::Score {
        ctx.add_error(
            "cea2034_correction.correction_mode=score is not supported in roomeq; \
             Harman/Olive speaker score is defined for anechoic spinorama data, while \
             roomeq CEA2034 correction only supports flat Listening Window pre-correction",
        );
    }
    if cea.nearfield_threshold_m <= 0.0 {
        ctx.add_error(format!(
            "cea2034_correction.nearfield_threshold_m ({}) must be positive",
            cea.nearfield_threshold_m
        ));
    }
}

pub fn rule_phase_linear_max_freq(ctx: &mut ValidationContext<'_>) {
    if ctx.opt.processing_mode == ProcessingMode::PhaseLinear
        && ctx.opt.max_freq > PHASE_LINEAR_RECOMMENDED_MAX_FREQ_HZ
    {
        ctx.add_warning(format!(
            "processing_mode=phase_linear with max_freq={:.0} Hz exceeds the recommended \
             ceiling of {:.0} Hz for reasonable FIR tap counts. Consider capping max_freq \
             or increasing fir.taps; the resulting correction will otherwise be accurate \
             only in the bass/low-mid range.",
            ctx.opt.max_freq, PHASE_LINEAR_RECOMMENDED_MAX_FREQ_HZ
        ));
    }
}

pub fn rule_schroeder_split(ctx: &mut ValidationContext<'_>) {
    let Some(split) = ctx
        .opt
        .schroeder_split
        .as_ref()
        .filter(|split| split.enabled)
    else {
        return;
    };

    if ctx.opt.multi_measurement.is_some() {
        ctx.add_error(
            "schroeder_split cannot be combined with multi_measurement because split optimization does not preserve the multi-measurement objective",
        );
    }

    if split.high_freq_config.shelving_only && ctx.opt.num_filters < 3 {
        ctx.add_error(
            "schroeder_split with high_freq_config.shelving_only requires at least 3 filters",
        );
    }

    if split.low_freq_config.min_q <= 0.0
        || split.low_freq_config.min_q > split.low_freq_config.max_q
    {
        ctx.add_error(format!(
            "schroeder_split requires 0 < low_freq_config.min_q <= max_q (got {}..{})",
            split.low_freq_config.min_q, split.low_freq_config.max_q
        ));
    }
    let high_min_q = ctx.opt.min_q.max(0.3);
    if !split.high_freq_config.max_q.is_finite() || high_min_q > split.high_freq_config.max_q {
        ctx.add_error(format!(
            "schroeder_split high-frequency max_q ({}) must be at least effective min_q ({high_min_q})",
            split.high_freq_config.max_q
        ));
    }

    let has_slope = ctx
        .opt
        .target_response
        .as_ref()
        .map(|t| match t.shape {
            // Mirrors build_complete_target_curve: Harman always carries a
            // -0.8 dB/oct tilt, Custom reads the slope field, and every
            // other shape (notably Flat, whose slope field keeps the inert
            // -0.8 default) has no effective tilt.
            crate::config::TargetShape::Harman => true,
            crate::config::TargetShape::Custom => t.slope_db_per_octave.abs() > f64::EPSILON,
            _ => false,
        })
        .unwrap_or(false);
    if has_slope {
        ctx.add_warning(
            "schroeder_split is enabled together with a non-zero target slope \
             (target_response.slope_db_per_octave). The modal and diffuse regions \
             are optimized independently, so the requested slope will be \
             approximated rather than matched exactly across the crossover.",
        );
    }
}

pub fn rule_fir_config(ctx: &mut ValidationContext<'_>) {
    if matches!(
        ctx.opt.processing_mode,
        ProcessingMode::PhaseLinear | ProcessingMode::Hybrid | ProcessingMode::MixedPhase
    ) && ctx.opt.fir.is_none()
    {
        ctx.add_warning(format!(
            "processing_mode={:?} requires FIR configuration; using defaults",
            ctx.opt.processing_mode
        ));
    }

    let Some(ref fir) = ctx.opt.fir else {
        return;
    };
    if fir.taps == 0 {
        ctx.add_error("FIR taps must be greater than 0");
    }
    if fir.taps < 256 {
        ctx.add_warning(format!(
            "FIR taps ({}) is low, may result in poor frequency resolution",
            fir.taps
        ));
    }
    let valid_phases = ["linear", "minimum", "kirkeby"];
    if !valid_phases.contains(&fir.phase.to_lowercase().as_str()) {
        ctx.add_error(format!(
            "Unknown FIR phase '{}', must be one of {:?}",
            fir.phase, valid_phases
        ));
    }
}

pub fn rule_mixed_config(ctx: &mut ValidationContext<'_>) {
    let Some(ref mixed_config) = ctx.opt.mixed_config else {
        return;
    };

    if ctx.opt.processing_mode != ProcessingMode::Hybrid {
        ctx.add_warning(
            "mixed_config specified but processing_mode is not Hybrid, configuration will be ignored",
        );
    }

    if mixed_config.crossover_freq <= 0.0 {
        ctx.add_error(format!(
            "mixed_config.crossover_freq ({}) must be positive",
            mixed_config.crossover_freq
        ));
    }
    if mixed_config.crossover_freq < ctx.opt.min_freq {
        ctx.add_warning(format!(
            "mixed_config.crossover_freq ({}) is below min_freq ({}), some frequencies may not be optimized",
            mixed_config.crossover_freq, ctx.opt.min_freq
        ));
    }
    if mixed_config.crossover_freq > ctx.opt.max_freq {
        ctx.add_warning(format!(
            "mixed_config.crossover_freq ({}) is above max_freq ({}), some frequencies may not be optimized",
            mixed_config.crossover_freq, ctx.opt.max_freq
        ));
    }

    let valid_crossover_types = ["LR24", "LR48", "LR4", "LR8"];
    if !valid_crossover_types
        .iter()
        .any(|&t| t.eq_ignore_ascii_case(&mixed_config.crossover_type))
    {
        ctx.add_error(format!(
            "Unknown mixed_config.crossover_type '{}', must be one of {:?}",
            mixed_config.crossover_type, valid_crossover_types
        ));
    }

    let valid_fir_bands = ["low", "high"];
    if !valid_fir_bands
        .iter()
        .any(|&b| b.eq_ignore_ascii_case(&mixed_config.fir_band))
    {
        ctx.add_error(format!(
            "Unknown mixed_config.fir_band '{}', must be 'low' or 'high'",
            mixed_config.fir_band
        ));
    }

    let (band_label, low_band, high_band) = if mixed_config.fir_band.eq_ignore_ascii_case("low") {
        ("low", "FIR", "IIR")
    } else {
        ("high", "IIR", "FIR")
    };
    let crossover = mixed_config.crossover_freq;
    if crossover <= ctx.opt.min_freq {
        ctx.add_error(format!(
            "In mixed mode with fir_band='{band_label}', crossover_freq ({crossover}) must be greater than min_freq ({}) \
             to give the {low_band} band a valid range",
            ctx.opt.min_freq
        ));
    }
    if crossover >= ctx.opt.max_freq {
        ctx.add_error(format!(
            "In mixed mode with fir_band='{band_label}', crossover_freq ({crossover}) must be less than max_freq ({}) \
             to give the {high_band} band a valid range",
            ctx.opt.max_freq
        ));
    }
}

/// Runs the full set of optimizer validation rules against `ctx`.
///
/// This is the orchestrator used by `validate_optimizer_config`.
pub fn run_optimizer_validation_rules(ctx: &mut ValidationContext<'_>) {
    rule_num_filters(ctx);
    rule_finite_numeric_bounds(ctx);
    rule_finite_policy_fields(ctx);
    rule_search_budget_consistency(ctx);
    rule_freq_range(ctx);
    rule_correction_band(ctx);
    rule_q_range(ctx);
    rule_smooth_n(ctx);
    rule_psychoacoustic_smoothing(ctx);
    rule_asymmetric_loss(ctx);
    rule_audibility_deadband(ctx);
    rule_filter_audibility(ctx);
    rule_pruning_budget(ctx);
    rule_high_frequency_correction(ctx);
    rule_tilt_stage(ctx);
    rule_early_late_correction(ctx);
    rule_validation_bundle(ctx);
    rule_gain_bounds(ctx);
    rule_gain_envelopes(ctx);
    rule_excursion_protection(ctx);
    rule_phase_alignment(ctx);
    rule_group_delay(ctx);
    rule_smoothness_penalty(ctx);
    rule_decomposed_correction(ctx);
    rule_auto_optimizer(ctx);
    rule_multi_seat(ctx);
    rule_max_iter(ctx);
    rule_algorithm(ctx);
    rule_loss_type(ctx);
    rule_peq_model(ctx);
    rule_cea2034_correction(ctx);
    rule_phase_linear_max_freq(ctx);
    rule_schroeder_split(ctx);
    rule_fir_config(ctx);
    rule_mixed_config(ctx);
}

#[cfg(test)]
#[path = "tests.rs"]
pub(super) mod optimizer_rule_tests;
