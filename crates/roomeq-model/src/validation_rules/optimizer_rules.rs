// Independent validation rules for `OptimizerConfig`.
//
// Each rule is a pure function of the config that pushes errors/warnings into a
// shared `ValidationContext`.  Rules are individually unit-testable and are
// orchestrated by `validate_optimizer_config` in `validate.rs`.

use super::misc::PHASE_LINEAR_RECOMMENDED_MAX_FREQ_HZ;
use super::validation_result::ValidationContext;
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

fn finite(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() {
        ctx.add_error(format!("{path} must be finite, got {value}"));
    }
}

fn finite_nonneg(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() || value < 0.0 {
        ctx.add_error(format!(
            "{path} must be finite and non-negative, got {value}"
        ));
    }
}

fn finite_positive(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() || value <= 0.0 {
        ctx.add_error(format!("{path} must be finite and positive, got {value}"));
    }
}

fn finite_in(ctx: &mut ValidationContext<'_>, path: &str, value: f64, lo: f64, hi: f64) {
    if !value.is_finite() || value < lo || value > hi {
        ctx.add_error(format!(
            "{path} must be finite and in [{lo}, {hi}], got {value}"
        ));
    }
}

fn finite_opt(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite(ctx, path, value);
    }
}

fn finite_opt_nonneg(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite_nonneg(ctx, path, value);
    }
}

fn finite_opt_positive(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite_positive(ctx, path, value);
    }
}

fn all_finite(ctx: &mut ValidationContext<'_>, fields: &[(&str, f64)]) {
    for (path, value) in fields {
        finite(ctx, path, *value);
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
    finite_nonneg(ctx, "tolerance", opt.tolerance);
    finite_nonneg(ctx, "atolerance", opt.atolerance);
    finite_nonneg(ctx, "min_filter_improvement", opt.min_filter_improvement);
    finite_nonneg(ctx, "elimination_threshold", opt.elimination_threshold);
    finite_nonneg(
        ctx,
        "max_crossover_cancellation_db",
        opt.max_crossover_cancellation_db,
    );
    finite_opt_positive(ctx, "time_budget_seconds", opt.time_budget_seconds);
    finite_opt_nonneg(
        ctx,
        "bo_posterior_std_threshold",
        opt.bo_posterior_std_threshold,
    );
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
        all_finite(
            ctx,
            &[
                ("psychoacoustic_smoothing.low_freq", v.low_freq),
                ("psychoacoustic_smoothing.high_freq", v.high_freq),
            ],
        );
    }
    if let Some(v) = opt.asymmetric_loss_config {
        all_finite(
            ctx,
            &[
                ("asymmetric_loss_config.transition_freq", v.transition_freq),
                ("asymmetric_loss_config.peak_weight", v.peak_weight),
                ("asymmetric_loss_config.dip_weight", v.dip_weight),
                (
                    "asymmetric_loss_config.bass_peak_weight",
                    v.bass_peak_weight,
                ),
                ("asymmetric_loss_config.bass_dip_weight", v.bass_dip_weight),
            ],
        );
    }
    if let Some(v) = opt.audibility_deadband {
        all_finite(
            ctx,
            &[
                ("audibility_deadband.bass_db", v.bass_db),
                ("audibility_deadband.mid_db", v.mid_db),
                ("audibility_deadband.treble_db", v.treble_db),
                ("audibility_deadband.bass_mid_hz", v.bass_mid_hz),
                ("audibility_deadband.mid_treble_hz", v.mid_treble_hz),
                ("audibility_deadband.schroeder_hz", v.schroeder_hz),
            ],
        );
    }
    if let Some(v) = &opt.filter_audibility {
        all_finite(
            ctx,
            &[
                ("filter_audibility.jnd_db", v.jnd_db),
                (
                    "filter_audibility.min_audible_erb_width",
                    v.min_audible_erb_width,
                ),
                (
                    "filter_audibility.mode_proximity_ban_erbs",
                    v.mode_proximity_ban_erbs,
                ),
                ("filter_audibility.hf_guard_max_q", v.hf_guard_max_q),
                (
                    "filter_audibility.elimination_loudness_delta_sones",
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
        all_finite(
            ctx,
            &[
                ("high_frequency_correction.start_hz", v.start_hz),
                (
                    "high_frequency_correction.extra_deadband_db",
                    v.extra_deadband_db,
                ),
                ("high_frequency_correction.max_q", v.max_q),
            ],
        );
    }
    if let Some(v) = &opt.early_late_correction {
        all_finite(
            ctx,
            &[
                ("early_late_correction.direct_window_ms", v.direct_window_ms),
                ("early_late_correction.early_window_ms", v.early_window_ms),
                ("early_late_correction.late_window_ms", v.late_window_ms),
                (
                    "early_late_correction.early_cue_risk_db",
                    v.early_cue_risk_db,
                ),
            ],
        );
    }
    if let Some(v) = &opt.excursion_protection {
        all_finite(
            ctx,
            &[
                (
                    "excursion_protection.f3_reference_min_hz",
                    v.f3_reference_min_hz,
                ),
                (
                    "excursion_protection.f3_reference_max_hz",
                    v.f3_reference_max_hz,
                ),
                ("excursion_protection.margin_octaves", v.margin_octaves),
            ],
        );
        finite_opt(ctx, "excursion_protection.manual_f3_hz", v.manual_f3_hz);
    }
    if let Some(v) = &opt.phase_alignment {
        all_finite(
            ctx,
            &[
                ("phase_alignment.min_freq", v.min_freq),
                ("phase_alignment.max_freq", v.max_freq),
                ("phase_alignment.max_delay_ms", v.max_delay_ms),
            ],
        );
    }
    if let Some(v) = &opt.group_delay {
        all_finite(
            ctx,
            &[
                ("group_delay.max_delay_ms", v.max_delay_ms),
                ("group_delay.ap_min_q", v.ap_min_q),
                ("group_delay.ap_max_q", v.ap_max_q),
                ("group_delay.coherence_threshold", v.coherence_threshold),
                ("group_delay.min_improvement_db", v.min_improvement_db),
                ("group_delay.tol", v.tol),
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
        all_finite(
            ctx,
            &[
                (
                    "cea2034_correction.nearfield_threshold_m",
                    v.nearfield_threshold_m,
                ),
                ("cea2034_correction.max_q", v.max_q),
                ("cea2034_correction.max_db", v.max_db),
                ("cea2034_correction.min_db", v.min_db),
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
        all_finite(
            ctx,
            &[
                (
                    "schroeder_split.low_freq_config.min_q",
                    v.low_freq_config.min_q,
                ),
                (
                    "schroeder_split.low_freq_config.max_q",
                    v.low_freq_config.max_q,
                ),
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
        finite_positive(ctx, "target_response.reference_freq", v.reference_freq);
        all_finite(
            ctx,
            &[
                (
                    "target_response.preference.bass_shelf_db",
                    v.preference.bass_shelf_db,
                ),
                (
                    "target_response.preference.treble_shelf_db",
                    v.preference.treble_shelf_db,
                ),
            ],
        );
        finite_positive(
            ctx,
            "target_response.preference.bass_shelf_freq",
            v.preference.bass_shelf_freq,
        );
        finite_positive(
            ctx,
            "target_response.preference.treble_shelf_freq",
            v.preference.treble_shelf_freq,
        );
    }
    if let Some(v) = &opt.epa_config {
        all_finite(
            ctx,
            &[
                ("epa_config.listening_level_phon", v.listening_level_phon),
                ("epa_config.target_sharpness", v.target_sharpness),
                ("epa_config.max_roughness", v.max_roughness),
                ("epa_config.evaluation_weight", v.evaluation_weight),
                ("epa_config.potency_weight", v.potency_weight),
                ("epa_config.activity_weight", v.activity_weight),
                ("epa_config.flatness_erb_weight", v.flatness_erb_weight),
                ("epa_config.flatness_band_weight", v.flatness_band_weight),
            ],
        );
        let bands = &v.flatness_band_weights;
        all_finite(
            ctx,
            &[
                ("epa_config.flatness_band_weights.bass_min", bands.bass_min),
                ("epa_config.flatness_band_weights.bass_max", bands.bass_max),
                ("epa_config.flatness_band_weights.mid_min", bands.mid_min),
                ("epa_config.flatness_band_weights.mid_max", bands.mid_max),
                (
                    "epa_config.flatness_band_weights.treble_min",
                    bands.treble_min,
                ),
                (
                    "epa_config.flatness_band_weights.treble_max",
                    bands.treble_max,
                ),
                (
                    "epa_config.flatness_band_weights.bass_weight",
                    bands.bass_weight,
                ),
                (
                    "epa_config.flatness_band_weights.mid_weight",
                    bands.mid_weight,
                ),
                (
                    "epa_config.flatness_band_weights.treble_weight",
                    bands.treble_weight,
                ),
            ],
        );
        if bands.bass_min >= bands.bass_max
            || bands.mid_min >= bands.mid_max
            || bands.treble_min >= bands.treble_max
        {
            ctx.add_error("epa_config.flatness_band_weights require min < max per band");
        }
        let tm = &v.temporal_masking;
        finite_nonneg(ctx, "epa_config.temporal_masking.weight", tm.weight);
        finite_nonneg(ctx, "epa_config.temporal_masking.ir_weight", tm.ir_weight);
        finite_nonneg(
            ctx,
            "epa_config.temporal_masking.pre_mask_ms",
            tm.pre_mask_ms,
        );
        finite_nonneg(
            ctx,
            "epa_config.temporal_masking.post_mask_ms",
            tm.post_mask_ms,
        );
        finite_nonneg(
            ctx,
            "epa_config.temporal_masking.pre_ringing_weight",
            tm.pre_ringing_weight,
        );
        finite_nonneg(
            ctx,
            "epa_config.temporal_masking.post_ringing_weight",
            tm.post_ringing_weight,
        );
        finite(
            ctx,
            "epa_config.temporal_masking.ir_audibility_threshold_db",
            tm.ir_audibility_threshold_db,
        );
    }
    if let Some(v) = &opt.sub_config {
        all_finite(
            ctx,
            &[
                ("sub_config.min_db", v.min_db),
                ("sub_config.max_db", v.max_db),
                ("sub_config.min_q", v.min_q),
                ("sub_config.max_q", v.max_q),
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
            finite_positive(
                ctx,
                "multi_measurement.spatial_robustness.transition_width_db",
                v.transition_width_db,
            );
            finite_in(
                ctx,
                "multi_measurement.spatial_robustness.min_correction_depth",
                v.min_correction_depth,
                0.0,
                1.0,
            );
            finite_positive(
                ctx,
                "multi_measurement.spatial_robustness.mask_smoothing_octaves",
                v.mask_smoothing_octaves,
            );
        }
        if let Some(v) = &mm.rir_prototype {
            for position in [v.reference_position, v.source_position] {
                for component in position {
                    finite(ctx, "multi_measurement.rir_prototype positions", component);
                }
            }
            for position in &v.microphone_positions {
                for component in position {
                    finite(
                        ctx,
                        "multi_measurement.rir_prototype.microphone_positions",
                        *component,
                    );
                }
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
        if let Some(v) = config {
            finite_positive(
                ctx,
                &format!("{name}.max_fir_length_ms"),
                v.max_fir_length_ms,
            );
            finite(
                ctx,
                &format!("{name}.pre_ringing_threshold_db"),
                v.pre_ringing_threshold_db,
            );
            finite(
                ctx,
                &format!("{name}.min_spatial_depth"),
                v.min_spatial_depth,
            );
            finite_positive(
                ctx,
                &format!("{name}.phase_smoothing_octaves"),
                v.phase_smoothing_octaves,
            );
            finite_opt_positive(
                ctx,
                &format!("{name}.max_correction_latency_ms"),
                v.max_correction_latency_ms,
            );
            let a = &v.assessment;
            finite_nonneg(ctx, &format!("{name}.assessment.taper_oct"), a.taper_oct);
            finite(
                ctx,
                &format!("{name}.assessment.snr_floor_db"),
                a.snr_floor_db,
            );
            finite_in(
                ctx,
                &format!("{name}.assessment.min_valid_fraction"),
                a.min_valid_fraction,
                0.0,
                1.0,
            );
            finite_positive(
                ctx,
                &format!("{name}.assessment.smooth_narrow_oct"),
                a.smooth_narrow_oct,
            );
            finite_positive(
                ctx,
                &format!("{name}.assessment.smooth_wide_oct"),
                a.smooth_wide_oct,
            );
            finite_nonneg(
                ctx,
                &format!("{name}.assessment.consistency_tol_ms"),
                a.consistency_tol_ms,
            );
            finite_nonneg(
                ctx,
                &format!("{name}.assessment.dip_depth_db"),
                a.dip_depth_db,
            );
        }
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
    if veto.jnd_db <= 0.0 {
        ctx.add_error(format!(
            "filter_audibility.jnd_db ({}) must be positive",
            veto.jnd_db
        ));
    }
    if veto.min_audible_erb_width <= 0.0 {
        ctx.add_error(format!(
            "filter_audibility.min_audible_erb_width ({}) must be positive",
            veto.min_audible_erb_width
        ));
    }
    if veto.mode_proximity_ban_erbs < 0.0 {
        ctx.add_error(format!(
            "filter_audibility.mode_proximity_ban_erbs ({}) must be non-negative",
            veto.mode_proximity_ban_erbs
        ));
    }
    if veto.hf_guard_enabled {
        if veto.hf_guard_start_hz.is_some_and(|hz| hz <= 0.0) {
            ctx.add_error(format!(
                "filter_audibility.hf_guard_start_hz ({:?}) must be positive",
                veto.hf_guard_start_hz
            ));
        }
        if veto.hf_guard_max_q <= 0.0 {
            ctx.add_error(format!(
                "filter_audibility.hf_guard_max_q ({}) must be positive",
                veto.hf_guard_max_q
            ));
        }
    }
    if veto.elimination_loudness_delta_sones < 0.0 {
        ctx.add_error(format!(
            "filter_audibility.elimination_loudness_delta_sones ({}) must be non-negative",
            veto.elimination_loudness_delta_sones
        ));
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
    if hf.start_hz <= 0.0 {
        ctx.add_error(format!(
            "high_frequency_correction.start_hz ({}) must be positive",
            hf.start_hz
        ));
    }
    if hf.extra_deadband_db < 0.0 {
        ctx.add_error(format!(
            "high_frequency_correction.extra_deadband_db ({}) must be non-negative",
            hf.extra_deadband_db
        ));
    }
    if hf.smoothing_n == 0 {
        ctx.add_error("high_frequency_correction.smoothing_n must be at least 1");
    }
    if hf.max_q <= 0.0 {
        ctx.add_error(format!(
            "high_frequency_correction.max_q ({}) must be positive",
            hf.max_q
        ));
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
    if !smoothness.tv2_weight.is_finite() || smoothness.tv2_weight < 0.0 {
        ctx.add_error("smoothness_penalty.tv2_weight must be finite and non-negative");
    }
    if !smoothness.modal_weight_scale.is_finite() || smoothness.modal_weight_scale < 0.0 {
        ctx.add_error("smoothness_penalty.modal_weight_scale must be finite and non-negative");
    }
    if !smoothness.exponent.is_finite() || smoothness.exponent <= 0.0 {
        ctx.add_error("smoothness_penalty.exponent must be finite and positive");
    }
    if smoothness
        .schroeder_hz
        .is_some_and(|frequency| !frequency.is_finite() || frequency <= 0.0)
    {
        ctx.add_error("smoothness_penalty.schroeder_hz must be finite and positive");
    }
}

pub fn rule_decomposed_correction(ctx: &mut ValidationContext<'_>) {
    let Some(config) = &ctx.opt.decomposed_correction else {
        return;
    };
    if !config.schroeder_freq.is_finite() || config.schroeder_freq <= 0.0 {
        ctx.add_error("decomposed_correction.schroeder_freq must be finite and positive");
    }
    if !config.transition_width_oct.is_finite() || config.transition_width_oct <= 0.0 {
        ctx.add_error("decomposed_correction.transition_width_oct must be finite and positive");
    }
    if !config.min_mode_q.is_finite() || config.min_mode_q <= 0.0 {
        ctx.add_error("decomposed_correction.min_mode_q must be finite and positive");
    }
    if !config.min_mode_prominence_db.is_finite() || config.min_mode_prominence_db < 0.0 {
        ctx.add_error(
            "decomposed_correction.min_mode_prominence_db must be finite and non-negative",
        );
    }
    for (name, value) in [
        ("mode_correction_weight", config.mode_correction_weight),
        ("early_reflection_weight", config.early_reflection_weight),
        ("steady_state_weight", config.steady_state_weight),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            ctx.add_error(format!(
                "decomposed_correction.{name} must be finite and in [0, 1]"
            ));
        }
    }
    if !config.fdw_cycles.is_finite() || config.fdw_cycles <= 0.0 {
        ctx.add_error("decomposed_correction.fdw_cycles must be finite and positive");
    }
    if !config.fdw_min_window_ms.is_finite()
        || !config.fdw_max_window_ms.is_finite()
        || config.fdw_min_window_ms <= 0.0
        || config.fdw_max_window_ms < config.fdw_min_window_ms
    {
        ctx.add_error("decomposed_correction FDW windows must be finite, positive, and min <= max");
    }
    if !config.fdw_smoothing_octaves.is_finite() || config.fdw_smoothing_octaves <= 0.0 {
        ctx.add_error("decomposed_correction.fdw_smoothing_octaves must be finite and positive");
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
    let valid_prefixes = ["nlopt:", "mh:", "autoeq:"];
    let valid_bare = ["cobyla", "de", "cobra"];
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

    let fir_uses_low = mixed_config.fir_band.eq_ignore_ascii_case("low");
    let crossover = mixed_config.crossover_freq;

    if fir_uses_low {
        if crossover <= ctx.opt.min_freq {
            ctx.add_error(format!(
                "In mixed mode with fir_band='low', crossover_freq ({}) must be greater than min_freq ({}) \
                to give the FIR band a valid range",
                crossover, ctx.opt.min_freq
            ));
        }
        if crossover >= ctx.opt.max_freq {
            ctx.add_error(format!(
                "In mixed mode with fir_band='low', crossover_freq ({}) must be less than max_freq ({}) \
                to give the IIR band a valid range",
                crossover, ctx.opt.max_freq
            ));
        }
    } else {
        if crossover <= ctx.opt.min_freq {
            ctx.add_error(format!(
                "In mixed mode with fir_band='high', crossover_freq ({}) must be greater than min_freq ({}) \
                to give the IIR band a valid range",
                crossover, ctx.opt.min_freq
            ));
        }
        if crossover >= ctx.opt.max_freq {
            ctx.add_error(format!(
                "In mixed mode with fir_band='high', crossover_freq ({}) must be less than max_freq ({}) \
                to give the FIR band a valid range",
                crossover, ctx.opt.max_freq
            ));
        }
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
mod optimizer_rule_tests {
    use super::*;
    use crate::config::OptimizerConfig;
    use crate::validation_rules::validation_result::{ValidationContext, ValidationResult};

    fn run_rule(f: fn(&mut ValidationContext<'_>), config: &OptimizerConfig) -> ValidationResult {
        let mut result = ValidationResult::valid();
        let mut ctx = ValidationContext::new(config, &mut result);
        f(&mut ctx);
        result
    }

    fn default_config() -> OptimizerConfig {
        OptimizerConfig::default()
    }

    #[test]
    fn rule_num_filters_default_is_silent() {
        let result = run_rule(rule_num_filters, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_tilt_stage_default_is_silent() {
        let result = run_rule(rule_tilt_stage, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_tilt_stage_enabled_with_auto_bands_is_silent() {
        let mut config = default_config();
        config.tilt_stage = Some(crate::TiltStageConfig::default());
        let result = run_rule(rule_tilt_stage, &config);
        assert!(result.errors.is_empty());
    }

    #[test]
    fn rule_tilt_stage_disabled_ignores_bands() {
        let mut config = default_config();
        config.tilt_stage = Some(crate::TiltStageConfig {
            enabled: false,
            ls_band_hz: Some([500.0, 100.0]),
            hs_band_hz: Some([f64::NAN, 0.0]),
        });
        let result = run_rule(rule_tilt_stage, &config);
        assert!(result.errors.is_empty());
    }

    #[test]
    fn rule_tilt_stage_rejects_non_pk_base() {
        let mut config = default_config();
        config.peq_model = "free".to_string();
        config.tilt_stage = Some(crate::TiltStageConfig::default());
        let result = run_rule(rule_tilt_stage, &config);
        assert!(
            result.errors.iter().any(|e| e.contains("peq_model 'pk'")),
            "errors: {:?}",
            result.errors
        );
    }

    #[test]
    fn rule_tilt_stage_rejects_malformed_bands() {
        for band in [
            [500.0, 100.0],
            [0.0, 100.0],
            [-20.0, 100.0],
            [f64::NAN, 100.0],
            [100.0, f64::INFINITY],
        ] {
            let mut config = default_config();
            config.tilt_stage = Some(crate::TiltStageConfig {
                ls_band_hz: Some(band),
                ..Default::default()
            });
            let result = run_rule(rule_tilt_stage, &config);
            assert!(
                result.errors.iter().any(|e| e.contains("ls_band_hz")),
                "band {band:?} should error: {:?}",
                result.errors
            );
        }
    }

    #[test]
    fn rule_tilt_stage_rejects_bands_outside_correction_band() {
        // Default correction band is [20, 1600].
        let mut config = default_config();
        config.tilt_stage = Some(crate::TiltStageConfig {
            hs_band_hz: Some([5000.0, 20000.0]),
            ..Default::default()
        });
        let result = run_rule(rule_tilt_stage, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("outside the correction band")),
            "errors: {:?}",
            result.errors
        );

        // Partial overlap is clamped, not rejected.
        config.tilt_stage = Some(crate::TiltStageConfig {
            hs_band_hz: Some([1000.0, 5000.0]),
            ..Default::default()
        });
        let result = run_rule(rule_tilt_stage, &config);
        assert!(result.errors.is_empty());
    }

    #[test]
    fn rule_num_filters_zero_warns() {
        let mut config = default_config();
        config.num_filters = 0;
        let result = run_rule(rule_num_filters, &config);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("num_filters is 0"))
        );
    }

    #[test]
    fn rule_freq_range_default_is_valid() {
        let result = run_rule(rule_freq_range, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_freq_range_reversed_errors() {
        let mut config = default_config();
        config.min_freq = 200.0;
        config.max_freq = 100.0;
        let result = run_rule(rule_freq_range, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_freq_range_non_positive_min_errors() {
        let mut config = default_config();
        config.min_freq = 0.0;
        let result = run_rule(rule_freq_range, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_freq_range_above_nyquist_warns() {
        let mut config = default_config();
        config.max_freq = 30000.0;
        let result = run_rule(rule_freq_range, &config);
        assert!(result.is_valid);
        assert!(result.warnings.iter().any(|w| w.contains("Nyquist")));
    }

    #[test]
    fn rule_q_range_default_is_valid() {
        let result = run_rule(rule_q_range, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_q_range_reversed_errors() {
        let mut config = default_config();
        config.min_q = 5.0;
        config.max_q = 2.0;
        let result = run_rule(rule_q_range, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_q_range_non_positive_errors() {
        let mut config = default_config();
        config.min_q = 0.0;
        let result = run_rule(rule_q_range, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_smooth_n_default_is_valid() {
        let result = run_rule(rule_smooth_n, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_smooth_n_out_of_range_errors() {
        let mut config = default_config();
        config.smooth_n = 0;
        let result = run_rule(rule_smooth_n, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_algorithm_known_is_silent() {
        let result = run_rule(rule_algorithm, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_algorithm_unknown_warns() {
        let mut config = default_config();
        config.algorithm = "unknown:algo".to_string();
        let result = run_rule(rule_algorithm, &config);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("Unknown algorithm"))
        );
    }

    #[test]
    fn rule_loss_type_known_is_valid() {
        let result = run_rule(rule_loss_type, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_loss_type_headphone_flat_is_valid() {
        let mut config = default_config();
        config.loss_type = "headphone_flat".to_string();
        let result = run_rule(rule_loss_type, &config);
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_loss_type_unknown_errors() {
        let mut config = default_config();
        config.loss_type = "invalid".to_string();
        let result = run_rule(rule_loss_type, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_peq_model_known_is_silent() {
        let result = run_rule(rule_peq_model, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_peq_model_unknown_warns() {
        let mut config = default_config();
        config.peq_model = "unknown-model".to_string();
        let result = run_rule(rule_peq_model, &config);
        assert!(result.is_valid);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("Unknown peq_model"))
        );
    }

    #[test]
    fn rule_max_iter_default_is_silent() {
        let result = run_rule(rule_max_iter, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_max_iter_zero_warns() {
        let mut config = default_config();
        config.max_iter = 0;
        let result = run_rule(rule_max_iter, &config);
        assert!(result.is_valid);
        assert!(result.warnings.iter().any(|w| w.contains("max_iter is 0")));
    }

    #[test]
    fn rule_gain_bounds_default_is_valid() {
        let result = run_rule(rule_gain_bounds, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_gain_bounds_reversed_errors() {
        let mut config = default_config();
        config.min_db = 10.0;
        config.max_db = 5.0;
        let result = run_rule(rule_gain_bounds, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_phase_linear_max_freq_default_is_silent() {
        let result = run_rule(rule_phase_linear_max_freq, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_phase_linear_max_freq_exceeds_recommended_warns() {
        let mut config = default_config();
        config.processing_mode = crate::roomeq::types::ProcessingMode::PhaseLinear;
        config.max_freq = 5000.0;
        let result = run_rule(rule_phase_linear_max_freq, &config);
        assert!(result.is_valid);
        assert!(result.warnings.iter().any(|w| w.contains("phase_linear")));
    }

    #[test]
    fn rule_schroeder_split_no_slope_is_silent() {
        let result = run_rule(rule_schroeder_split, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_fir_config_default_is_valid() {
        let result = run_rule(rule_fir_config, &default_config());
        assert!(result.is_valid);
    }

    #[test]
    fn rule_fir_config_zero_taps_errors() {
        let mut config = default_config();
        config.fir = Some(crate::roomeq::types::FirConfig {
            taps: 0,
            phase: "linear".to_string(),
            ..Default::default()
        });
        let result = run_rule(rule_fir_config, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_fir_config_invalid_phase_errors() {
        let mut config = default_config();
        config.fir = Some(crate::roomeq::types::FirConfig {
            taps: 256,
            phase: "invalid".to_string(),
            ..Default::default()
        });
        let result = run_rule(rule_fir_config, &config);
        assert!(!result.is_valid);
    }

    #[test]
    fn rule_mixed_config_default_is_silent() {
        let result = run_rule(rule_mixed_config, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn rule_cea2034_correction_disabled_is_silent() {
        let result = run_rule(rule_cea2034_correction, &default_config());
        assert!(result.is_valid);
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn decomposed_correction_rejects_out_of_range_and_nonfinite_weights() {
        for (field, value) in [
            ("mode_correction_weight", -0.1),
            ("mode_correction_weight", 1.1),
            ("early_reflection_weight", f64::NAN),
            ("early_reflection_weight", f64::INFINITY),
            ("steady_state_weight", -1.0),
            ("steady_state_weight", 2.0),
        ] {
            let mut decomposed = crate::DecomposedCorrectionSerdeConfig::default();
            match field {
                "mode_correction_weight" => decomposed.mode_correction_weight = value,
                "early_reflection_weight" => decomposed.early_reflection_weight = value,
                "steady_state_weight" => decomposed.steady_state_weight = value,
                _ => unreachable!(),
            }
            let mut config = default_config();
            config.decomposed_correction = Some(decomposed);

            let result = run_rule(rule_decomposed_correction, &config);
            assert!(!result.is_valid, "{field}={value} should be rejected");
            assert!(result.errors.iter().any(|error| error.contains(field)));
        }
    }

    #[test]
    fn schroeder_split_rejects_multi_measurement_and_undersized_shelving_layout() {
        let mut split = crate::SchroederSplitConfig {
            enabled: true,
            ..crate::SchroederSplitConfig::default()
        };
        split.high_freq_config.shelving_only = true;

        let mut config = default_config();
        config.num_filters = 2;
        config.schroeder_split = Some(split.clone());
        let undersized = run_rule(rule_schroeder_split, &config);
        assert!(!undersized.is_valid);
        assert!(
            undersized
                .errors
                .iter()
                .any(|error| error.contains("requires at least 3 filters"))
        );

        config.num_filters = 4;
        config.multi_measurement = Some(crate::MultiMeasurementConfig::default());
        let multi = run_rule(rule_schroeder_split, &config);
        assert!(!multi.is_valid);
        assert!(
            multi
                .errors
                .iter()
                .any(|error| error.contains("cannot be combined with multi_measurement"))
        );
    }

    #[test]
    fn run_optimizer_validation_rules_default_is_valid() {
        let config = default_config();
        let mut result = ValidationResult::valid();
        let mut ctx = ValidationContext::new(&config, &mut result);
        run_optimizer_validation_rules(&mut ctx);
        assert!(result.is_valid);
    }

    #[test]
    fn finite_policy_fields_reject_nan_and_negative_thresholds() {
        for (label, mutate) in [
            ("min_filter_improvement", 0usize),
            ("elimination_threshold", 1),
            ("tolerance", 2),
            ("max_crossover_cancellation_db", 3),
            ("time_budget_seconds", 4),
        ] {
            for bad in [f64::NAN, f64::INFINITY] {
                let mut config = default_config();
                match mutate {
                    0 => config.min_filter_improvement = bad,
                    1 => config.elimination_threshold = bad,
                    2 => config.tolerance = bad,
                    3 => config.max_crossover_cancellation_db = bad,
                    _ => config.time_budget_seconds = Some(bad),
                }
                let result = run_rule(rule_finite_policy_fields, &config);
                assert!(
                    result.errors.iter().any(|e| e.contains(label)),
                    "{label}={bad} must error naming the field, got {:?}",
                    result.errors
                );
            }
        }
        let mut config = default_config();
        config.min_filter_improvement = -1e-9;
        let result = run_rule(rule_finite_policy_fields, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_filter_improvement")),
            "negative threshold must error, got {:?}",
            result.errors
        );
        // Zero disables and defaults stay valid under the full orchestrator.
        let mut config = default_config();
        config.min_filter_improvement = 0.0;
        config.elimination_threshold = 0.0;
        let mut result = ValidationResult::valid();
        let mut ctx = ValidationContext::new(&config, &mut result);
        run_optimizer_validation_rules(&mut ctx);
        assert!(result.is_valid, "{:?}", result.errors);
    }

    #[test]
    fn populated_presets_pass_full_validation() {
        // Regression guard: finiteness/range rules must not reject any
        // shipped preset's populated defaults.
        for preset in [
            crate::config::PerceptualPolicyPreset::Reference,
            crate::config::PerceptualPolicyPreset::Music,
            crate::config::PerceptualPolicyPreset::Cinema,
            crate::config::PerceptualPolicyPreset::Night,
            crate::config::PerceptualPolicyPreset::Speech,
        ] {
            let mut config = default_config();
            config.perceptual_policy = Some(crate::config::PerceptualPolicyConfig {
                preset,
                ..Default::default()
            });
            config.apply_perceptual_policy_defaults();
            let mut result = ValidationResult::valid();
            let mut ctx = ValidationContext::new(&config, &mut result);
            run_optimizer_validation_rules(&mut ctx);
            assert!(result.is_valid, "preset {preset:?}: {:?}", result.errors);
        }
    }

    #[test]
    fn finite_policy_fields_reject_nan_in_nested_blocks() {
        let mut config = default_config();
        config.audibility_deadband = Some(crate::config::AudibilityDeadbandConfig {
            bass_db: f64::NAN,
            ..Default::default()
        });
        let result = run_rule(rule_finite_policy_fields, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("audibility_deadband.bass_db")),
            "got {:?}",
            result.errors
        );

        let mut config = default_config();
        config.epa_config = Some(crate::EpaConfig {
            evaluation_weight: f64::NAN,
            ..Default::default()
        });
        let result = run_rule(rule_finite_policy_fields, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("epa_config.evaluation_weight")),
            "got {:?}",
            result.errors
        );

        let mut config = default_config();
        config
            .permitted_output_gain_db
            .insert("L".to_string(), f64::INFINITY);
        let result = run_rule(rule_finite_policy_fields, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("permitted_output_gain_db")),
            "got {:?}",
            result.errors
        );
    }

    #[test]
    fn rule_psychoacoustic_smoothing_errors() {
        let mut config = default_config();
        config.psychoacoustic_smoothing = Some(crate::PsychoacousticSmoothingConfig {
            low_freq_n: 0,
            high_freq_n: 1,
            low_freq: 100.0,
            high_freq: 1000.0,
        });
        let result = run_rule(rule_psychoacoustic_smoothing, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("low_freq_n/high_freq_n must be at least 1"))
        );

        let mut config = default_config();
        config.psychoacoustic_smoothing = Some(crate::PsychoacousticSmoothingConfig {
            low_freq_n: 1,
            high_freq_n: 1,
            low_freq: 200.0,
            high_freq: 100.0,
        });
        let result = run_rule(rule_psychoacoustic_smoothing, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("0 < low_freq < high_freq"))
        );
    }

    #[test]
    fn rule_asymmetric_loss_errors() {
        let mut config = default_config();
        config.asymmetric_loss_config = Some(crate::AsymmetricLossConfig {
            transition_freq: 0.0,
            peak_weight: -1.0,
            dip_weight: 1.0,
            bass_peak_weight: 1.0,
            bass_dip_weight: 1.0,
        });
        let result = run_rule(rule_asymmetric_loss, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("transition_freq") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("weights must be non-negative"))
        );
    }

    #[test]
    fn rule_audibility_deadband_errors() {
        let mut config = default_config();
        config.audibility_deadband = Some(crate::roomeq::types::AudibilityDeadbandConfig {
            bass_db: -1.0,
            mid_db: 1.0,
            treble_db: 1.0,
            bass_mid_hz: 200.0,
            mid_treble_hz: 100.0,
            schroeder_hz: 0.0,
            ..Default::default()
        });
        let result = run_rule(rule_audibility_deadband, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("thresholds must be non-negative"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("0 < bass_mid_hz < mid_treble_hz"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("schroeder_hz") && e.contains("must be positive"))
        );
    }

    #[test]
    fn rule_filter_audibility_errors_and_enforcement_warning() {
        let mut config = default_config();
        config.filter_audibility = Some(crate::FilterAudibilityConfig {
            jnd_db: 0.0,
            min_audible_erb_width: -0.5,
            hf_guard_max_q: 0.0,
            elimination_loudness_delta_sones: -0.1,
            ..Default::default()
        });
        let result = run_rule(rule_filter_audibility, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("jnd_db") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_audible_erb_width") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("hf_guard_max_q") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("elimination_loudness_delta_sones")
                    && e.contains("must be non-negative"))
        );

        // Defaults are report-only: no enforcement warning.
        let mut config = default_config();
        config.filter_audibility = Some(crate::FilterAudibilityConfig::default());
        let result = run_rule(rule_filter_audibility, &config);
        assert!(result.errors.is_empty());
        assert!(result.warnings.is_empty());

        // Opt-in enforcement warns.
        let mut config = default_config();
        config.filter_audibility = Some(crate::FilterAudibilityConfig {
            report_only: false,
            ..Default::default()
        });
        let result = run_rule(rule_filter_audibility, &config);
        assert!(result.errors.is_empty());
        assert!(
            result.warnings.iter().any(|w| w.contains("stays advisory")),
            "unacknowledged enforcement must warn it stays advisory, got {:?}",
            result.warnings
        );
        // Acknowledged experimental enforcement warns about removal.
        let mut config = default_config();
        config.filter_audibility = Some(crate::FilterAudibilityConfig {
            report_only: false,
            allow_enforcement_with_experimental_proxy: true,
            ..Default::default()
        });
        let result = run_rule(rule_filter_audibility, &config);
        assert!(result.errors.is_empty());
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("will be removed"))
        );
    }

    #[test]
    fn rule_pruning_budget_rejects_nonsense_shapes_only() {
        // Absent budget: no errors, no warnings.
        let result = run_rule(rule_pruning_budget, &default_config());
        assert!(result.errors.is_empty());
        assert!(result.warnings.is_empty());

        // Negative and non-finite caps are structural nonsense.
        for cap in [-0.5, f64::NAN, f64::INFINITY] {
            let mut config = default_config();
            config.pruning_budget = Some(crate::PruningBudget {
                max_cumulative_delta: Some(cap),
                ..Default::default()
            });
            let result = run_rule(rule_pruning_budget, &config);
            assert!(
                result
                    .errors
                    .iter()
                    .any(|e| e.contains("max_cumulative_delta")),
                "cap {cap} should error"
            );
        }

        // A well-formed budget validates clean — and warns nothing,
        // because a set budget still changes no optimizer output.
        let mut config = default_config();
        config.pruning_budget = Some(crate::PruningBudget {
            max_cumulative_delta: Some(0.5),
            conditions: vec![String::from("seat-1")],
            ..Default::default()
        });
        let result = run_rule(rule_pruning_budget, &config);
        assert!(result.errors.is_empty());
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn qa_roomeq_pruning_conditions_validation_rejects_an_omitted_seat() {
        let mut config = default_config();
        let evaluation: crate::PruningEvaluation = serde_json::from_value(serde_json::json!({
            "version": "spectral-v1",
            "measurement_ids": ["seat-a", "seat-b"],
            "programmes": [{"id": "music", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]}],
            "listening_levels_phon": [75]
        }))
        .unwrap();
        config.pruning_budget = Some(crate::PruningBudget {
            conditions: vec![String::from("seat-a/music/75phon")],
            evaluation: Some(evaluation),
            ..Default::default()
        });
        assert!(!run_rule(rule_pruning_budget, &config).errors.is_empty());
        config.pruning_budget.as_mut().unwrap().conditions.clear();
        assert!(run_rule(rule_pruning_budget, &config).errors.is_empty());
    }

    #[test]
    fn rule_high_frequency_correction_errors() {
        let mut config = default_config();
        config.high_frequency_correction =
            Some(crate::roomeq::types::HighFrequencyCorrectionConfig {
                enabled: true,
                start_hz: 0.0,
                extra_deadband_db: -1.0,
                smoothing_n: 0,
                max_q: 0.0,
            });
        let result = run_rule(rule_high_frequency_correction, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("start_hz") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("extra_deadband_db") && e.contains("must be non-negative"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("smoothing_n must be at least 1"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_q") && e.contains("must be positive"))
        );
    }

    #[test]
    fn rule_early_late_correction_errors() {
        let mut config = default_config();
        config.early_late_correction = Some(crate::roomeq::types::EarlyLateCorrectionConfig {
            direct_window_ms: 2.0,
            early_window_ms: 1.0,
            late_window_ms: 0.5,
            early_cue_risk_db: f64::NAN,
            ..Default::default()
        });
        let result = run_rule(rule_early_late_correction, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("0 < direct < early < late"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("early_cue_risk_db must be finite"))
        );
    }

    #[test]
    fn rule_validation_bundle_errors() {
        let mut config = default_config();
        config.validation_bundle = Some(crate::roomeq::types::ValidationBundleConfig {
            target_lufs: f64::NAN,
            ..Default::default()
        });
        let result = run_rule(rule_validation_bundle, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("target_lufs must be finite"))
        );
    }

    #[test]
    fn rule_excursion_protection_errors() {
        let mut config = default_config();
        config.excursion_protection = Some(crate::roomeq::types::ExcursionProtectionConfig {
            f3_reference_min_hz: 200.0,
            f3_reference_max_hz: 100.0,
            ..Default::default()
        });
        let result = run_rule(rule_excursion_protection, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("F3 reference band") && e.contains("0 < min < max"))
        );
    }

    #[test]
    fn rule_auto_optimizer_errors_and_warnings() {
        let mut config = default_config();
        config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
            enabled: true,
            min_filters: 0,
            max_filters: 0,
            filter_count: false,
            q_bounds: false,
            gain_bounds: false,
        });
        let result = run_rule(rule_auto_optimizer, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_filters must be at least 1"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_filters must be at least 1"))
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("all automatic selection flags are disabled"))
        );

        // max_filters < 2 with schroeder_split enabled
        let mut config = default_config();
        config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
            enabled: true,
            min_filters: 1,
            max_filters: 1,
            filter_count: true,
            q_bounds: true,
            gain_bounds: true,
        });
        config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
            enabled: true,
            ..Default::default()
        });
        let result = run_rule(rule_auto_optimizer, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e
                    .contains("max_filters must be at least 2 when schroeder_split is enabled"))
        );

        // min_filters > max_filters
        let mut config = default_config();
        config.auto_optimizer = Some(crate::roomeq::types::AutoOptimizerConfig {
            enabled: true,
            min_filters: 5,
            max_filters: 2,
            filter_count: true,
            q_bounds: true,
            gain_bounds: true,
        });
        let result = run_rule(rule_auto_optimizer, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("min_filters (5) must be <= max_filters (2)"))
        );
    }

    #[test]
    fn rule_multi_seat_errors() {
        let mut config = default_config();
        config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
            enabled: true,
            max_deviation_db: -1.0,
            primary_seat_weight: 0.0,
            seat_weights: Some(vec![0.5, f64::NAN]),
            ..Default::default()
        });
        let result = run_rule(rule_multi_seat, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_deviation_db") && e.contains("must be non-negative"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("primary_seat_weight") && e.contains("must be positive"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("seat_weights[1]") && e.contains("must be finite"))
        );

        // empty seat_weights
        let mut config = default_config();
        config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
            enabled: true,
            seat_weights: Some(vec![]),
            ..Default::default()
        });
        let result = run_rule(rule_multi_seat, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("seat_weights must not be empty"))
        );
    }

    #[test]
    fn rule_cea2034_correction_enabled_errors() {
        let mut config = default_config();
        config.cea2034_correction = Some(crate::roomeq::types::Cea2034CorrectionConfig {
            enabled: true,
            num_filters: 0,
            max_q: 0.0,
            min_db: 1.0,
            max_db: -1.0,
            correction_mode: crate::roomeq::types::Cea2034CorrectionMode::Score,
            nearfield_threshold_m: 0.0,
            ..Default::default()
        });
        let result = run_rule(rule_cea2034_correction, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("num_filters") && e.contains("range [1..20]"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_q") && e.contains("must be positive"))
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("min_db") && w.contains("non-negative"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("max_db") && e.contains("must be >= min_db"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("score is not supported"))
        );
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("nearfield_threshold_m") && e.contains("must be positive"))
        );
    }

    #[test]
    fn rule_fir_config_warnings_and_errors() {
        let mut config = default_config();
        config.processing_mode = crate::roomeq::types::ProcessingMode::PhaseLinear;
        config.fir = None;
        let result = run_rule(rule_fir_config, &config);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("requires FIR configuration"))
        );

        let mut config = default_config();
        config.fir = Some(crate::roomeq::types::FirConfig {
            taps: 128,
            phase: "linear".to_string(),
            ..Default::default()
        });
        let result = run_rule(rule_fir_config, &config);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("FIR taps (128) is low"))
        );
    }

    #[test]
    fn rule_schroeder_split_slope_warning() {
        let mut config = default_config();
        config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
            enabled: true,
            ..Default::default()
        });
        config.target_response = Some(crate::roomeq::types::TargetResponseConfig {
            // Custom is the only shape that reads `slope_db_per_octave`;
            // the Flat default ignores it.
            shape: crate::roomeq::types::TargetShape::Custom,
            slope_db_per_octave: 1.0,
            ..Default::default()
        });
        let result = run_rule(rule_schroeder_split, &config);
        assert!(result.warnings.iter().any(|w| {
            w.contains("schroeder_split is enabled together with a non-zero target slope")
        }));
    }

    #[test]
    fn rule_schroeder_split_harman_shape_warns() {
        // Harman always carries a -0.8 dB/oct tilt even though the slope
        // field is not read for that shape.
        let mut config = default_config();
        config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
            enabled: true,
            ..Default::default()
        });
        config.target_response = Some(crate::roomeq::types::TargetResponseConfig {
            shape: crate::roomeq::types::TargetShape::Harman,
            ..Default::default()
        });
        let result = run_rule(rule_schroeder_split, &config);
        assert!(result.warnings.iter().any(|w| {
            w.contains("schroeder_split is enabled together with a non-zero target slope")
        }));
    }

    #[test]
    fn rule_schroeder_split_flat_default_is_silent() {
        // The Flat shape ignores `slope_db_per_octave`; its inert -0.8
        // default must not trigger the warning.
        let mut config = default_config();
        config.schroeder_split = Some(crate::roomeq::types::SchroederSplitConfig {
            enabled: true,
            ..Default::default()
        });
        config.target_response = Some(crate::roomeq::types::TargetResponseConfig::default());
        let result = run_rule(rule_schroeder_split, &config);
        assert!(result.warnings.iter().all(|w| {
            !w.contains("schroeder_split is enabled together with a non-zero target slope")
        }));
    }

    #[test]
    fn rule_mixed_config_fir_band_high_crossover_bounds() {
        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 5.0,
            crossover_type: "LR24".to_string(),
            fir_band: "high".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(result.errors.iter().any(|e| {
            e.contains("fir_band='high', crossover_freq (5) must be greater than min_freq")
        }));

        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 25000.0,
            crossover_type: "LR24".to_string(),
            fir_band: "high".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(result.errors.iter().any(|e| {
            e.contains("fir_band='high', crossover_freq (25000) must be less than max_freq")
        }));
    }

    #[test]
    fn rule_asymmetric_loss_config_negative_weights_errors() {
        let mut config = default_config();
        config.asymmetric_loss_config = Some(crate::AsymmetricLossConfig {
            peak_weight: -1.0,
            ..Default::default()
        });
        let result = run_rule(rule_asymmetric_loss, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("asymmetric_loss_config weights must be non-negative"))
        );
    }

    #[test]
    fn rule_early_late_correction_window_order_errors() {
        let mut config = default_config();
        config.early_late_correction = Some(crate::config::EarlyLateCorrectionConfig {
            enabled: true,
            direct_window_ms: 10.0,
            early_window_ms: 5.0,
            ..Default::default()
        });
        let result = run_rule(rule_early_late_correction, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("windows must satisfy 0 < direct < early < late"))
        );
    }

    #[test]
    fn rule_auto_optimizer_min_filters_zero_errors() {
        let mut config = default_config();
        config.auto_optimizer = Some(crate::config::AutoOptimizerConfig {
            enabled: true,
            min_filters: 0,
            ..Default::default()
        });
        let result = run_rule(rule_auto_optimizer, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("auto_optimizer.min_filters must be at least 1"))
        );
    }

    #[test]
    fn rule_multi_seat_max_deviation_negative_errors() {
        let mut config = default_config();
        config.multi_seat = Some(crate::roomeq::types::MultiSeatConfig {
            enabled: true,
            max_deviation_db: -1.0,
            ..Default::default()
        });
        let result = run_rule(rule_multi_seat, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("multi_seat.max_deviation_db (-1) must be non-negative"))
        );
    }

    #[test]
    fn rule_mixed_config_validation() {
        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 0.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("crossover_freq (0) must be positive"))
        );

        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 100.0,
            crossover_type: "unknown".to_string(),
            fir_band: "low".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("Unknown mixed_config.crossover_type"))
        );

        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 100.0,
            crossover_type: "LR24".to_string(),
            fir_band: "unknown".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .errors
                .iter()
                .any(|e| e.contains("Unknown mixed_config.fir_band"))
        );

        // warnings for crossover outside frequency range
        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 10.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("crossover_freq (10) is below min_freq"))
        );

        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig {
            crossover_freq: 25000.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        });
        config.processing_mode = crate::roomeq::types::ProcessingMode::Hybrid;
        config.min_freq = 20.0;
        config.max_freq = 20000.0;
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("crossover_freq (25000) is above max_freq"))
        );

        // non-hybrid warning
        let mut config = default_config();
        config.mixed_config = Some(crate::roomeq::types::MixedModeConfig::default());
        let result = run_rule(rule_mixed_config, &config);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.contains("mixed_config specified but processing_mode is not Hybrid"))
        );
    }

    #[test]
    fn rule_group_delay_rejects_every_invalid_numeric_contract() {
        let group_delay = crate::GroupDelayOptimizationConfig {
            ap_min_q: 4.0,
            ap_max_q: 2.0,
            max_delay_ms: 0.0,
            coherence_threshold: 1.1,
            min_improvement_db: -0.1,
            tol: 0.0,
            max_iter: 0,
            popsize: 0,
            ..Default::default()
        };
        let mut config = default_config();
        config.group_delay = Some(group_delay);

        let result = run_rule(rule_group_delay, &config);
        for field in [
            "ap_min_q",
            "max_delay_ms",
            "coherence_threshold",
            "min_improvement_db",
            "tol",
            "max_iter",
            "popsize",
        ] {
            assert!(
                result.errors.iter().any(|error| error.contains(field)),
                "missing validation error for {field}: {:?}",
                result.errors
            );
        }
    }

    #[test]
    fn phase_excursion_smoothness_and_schroeder_contracts_are_validated() {
        let mut config = default_config();
        config.phase_alignment = Some(crate::PhaseAlignmentConfig {
            min_freq: 100.0,
            max_freq: 80.0,
            ..Default::default()
        });
        assert!(!run_rule(rule_phase_alignment, &config).is_valid);

        config.excursion_protection = Some(crate::ExcursionProtectionConfig {
            filter_order: 3,
            ..Default::default()
        });
        let excursion = run_rule(rule_excursion_protection, &config);
        assert!(
            excursion
                .errors
                .iter()
                .any(|error| error.contains("filter_order"))
        );

        config.smoothness_penalty = Some(crate::SmoothnessPenaltyConfigSerde {
            tv2_weight: -1.0,
            modal_weight_scale: -0.5,
            exponent: 0.0,
            schroeder_hz: Some(0.0),
        });
        let smoothness = run_rule(rule_smoothness_penalty, &config);
        assert_eq!(smoothness.errors.len(), 4);

        config.min_q = 2.0;
        config.schroeder_split = Some(crate::SchroederSplitConfig {
            enabled: true,
            ..Default::default()
        });
        let schroeder = run_rule(rule_schroeder_split, &config);
        assert!(
            schroeder
                .errors
                .iter()
                .any(|error| error.contains("high-frequency max_q"))
        );
    }
}
