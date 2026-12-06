//! Stage 3 (Virtual Main) and Stage 4 (Crossover Optimization) for home-cinema with subwoofer.

use super::super::bass_management::*;
use super::super::types::WorkflowAssembly;
use super::consts::{BASS_MANAGEMENT_LOG_TARGET, CROSSOVER_TIMING_REFUSED_ADVISORY_PREFIX};
use super::helpers::load_primary_crossover_curve;
use log::info;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::topology::{
    all_curves_have_usable_phase, all_curves_share_frequency_grid, average_mains_magnitude,
    bass_management_objective, normalize_crossover_delays, predict_bass_management_sum,
    select_bass_management_crossover_type,
};
use roomeq_engine::{Curve, home_cinema as engine_home_cinema};
use roomeq_model::decision_ledger::DecisionRecord;
use roomeq_model::{CrossoverConfig, RoomConfig, SystemConfig};
use std::collections::{BTreeMap, HashMap};

pub(super) struct HomeCinemaCrossoverRequest<'a, 'cfg, 'p, 's> {
    pub config: &'a RoomConfig,
    pub sys: &'a SystemConfig,
    pub main_roles: &'a [String],
    pub sub_role: &'a str,
    pub sub_preprocess: &'a SubPreprocessResult,
    pub xover_config: &'a CrossoverConfig,
    pub xover_type_str: &'a str,
    pub min_xo: f64,
    pub max_xo: f64,
    pub est_xo: f64,
    pub bass_management: Option<&'a engine_home_cinema::EffectiveBassManagement>,
    pub gains: &'a HashMap<String, f64>,
    pub aligned_curves: &'a HashMap<String, Curve>,
    pub aligned_pre_eq_curves: &'a HashMap<String, Curve>,
    pub optimizer_pre_eq_curves: &'a HashMap<String, Curve>,
    pub phase_quality_advisories: Vec<String>,
    pub sample_rate: f64,
    pub assembly: &'a WorkflowAssembly<'cfg, 'p, 's>,
}

pub(super) struct HomeCinemaCrossoverSolution {
    pub sub_curve_aligned: Curve,
    pub virtual_main: Curve,
    pub timing_reference: std::result::Result<String, String>,
    pub phase_available: bool,
    pub optimization_advisories: Vec<String>,
    pub final_xover_type: String,
    pub objective_before: Option<f64>,
    pub crossover_provisional: Vec<DecisionRecord>,
    pub final_xo_freq: f64,
    pub main_gain_post: f64,
    pub sub_gain_raw: f64,
    pub sub_gain_post: f64,
    pub main_delay_post: f64,
    pub sub_delay_post: f64,
    pub sub_inverted: bool,
    pub group_results_by_id: BTreeMap<String, engine_home_cinema::BassManagementGroupReport>,
}

pub(super) fn solve_home_cinema_crossover(
    req: HomeCinemaCrossoverRequest<'_, '_, '_, '_>,
) -> Result<HomeCinemaCrossoverSolution> {
    let HomeCinemaCrossoverRequest {
        config,
        sys,
        main_roles,
        sub_role,
        sub_preprocess,
        xover_config,
        xover_type_str,
        min_xo,
        max_xo,
        est_xo,
        bass_management,
        gains,
        aligned_curves,
        aligned_pre_eq_curves,
        optimizer_pre_eq_curves,
        phase_quality_advisories,
        sample_rate,
        assembly,
    } = req;
    let sub_role = sub_role.to_string();
    // 3. Bass-managed virtual main
    let crossover_grid = roomeq_engine::topology::bass_management_measurement_grid(
        &aligned_pre_eq_curves[&main_roles[0]],
        &aligned_pre_eq_curves.values().collect::<Vec<_>>(),
    );
    let aligned_main_phase_curves: Vec<Curve> = main_roles
        .iter()
        .map(|role| {
            autoeq_measurements::read::interpolate_log_space(
                &crossover_grid,
                &aligned_pre_eq_curves[role],
            )
        })
        .collect();
    let main_refs: Vec<&Curve> = aligned_main_phase_curves.iter().collect();
    let sub_curve_aligned = autoeq_measurements::read::interpolate_log_space(
        &crossover_grid,
        &aligned_pre_eq_curves[&sub_role],
    );
    let sub_curve = &sub_curve_aligned;
    // `load_source` intentionally power-averages multi-seat magnitudes and
    // drops phase. Crossover timing must instead use one synchronously
    // measured seat (the configured primary seat), just as MSO does.
    let primary_seat = config
        .optimizer
        .multi_seat
        .as_ref()
        .map(|multi_seat| multi_seat.primary_seat)
        .unwrap_or(0);
    let measured_main_curves: Vec<Curve> = main_roles
        .iter()
        .map(|role| {
            let source = resolve_single_source(role, config, sys)?;
            let mut curve = load_primary_crossover_curve(
                source,
                primary_seat,
                assembly.frequency_samples,
                role,
            )?;
            let gain = *gains.get(role).unwrap_or(&0.0);
            curve.spl.mapv_inplace(|spl| spl + gain);
            Ok(autoeq_measurements::read::interpolate_log_space(
                &crossover_grid,
                &curve,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut measured_phase_check_refs: Vec<&Curve> = measured_main_curves.iter().collect();
    measured_phase_check_refs.push(sub_curve);
    let mut phase_check_refs = main_refs.clone();
    phase_check_refs.push(sub_curve);
    let measured_phase_available = all_curves_have_usable_phase(&measured_phase_check_refs);
    let processed_phase_available = all_curves_have_usable_phase(&phase_check_refs);
    let measured_grid_available = all_curves_share_frequency_grid(&measured_phase_check_refs);
    let processed_grid_available = all_curves_share_frequency_grid(&phase_check_refs);
    let shared_grid_available = measured_grid_available && processed_grid_available;
    let overlap_factor = 2.0_f64.powf(crate::crossover_summation::OVERLAP_BAND_HALF_OCTAVES);
    let timing_reference = crate::evidence_intake::crossover_timing_reference(
        config,
        main_roles,
        [
            (min_xo / overlap_factor).max(crossover_grid.first().copied().unwrap_or(f64::NAN)),
            (max_xo * overlap_factor).min(crossover_grid.last().copied().unwrap_or(f64::NAN)),
        ],
    );
    let phase_available = measured_phase_available
        && processed_phase_available
        && shared_grid_available
        && timing_reference.is_ok();
    let mut optimization_advisories = sub_preprocess.advisories.clone();
    optimization_advisories.extend(phase_quality_advisories);
    if let Err(reason) = &timing_reference {
        optimization_advisories.push(format!(
            "{CROSSOVER_TIMING_REFUSED_ADVISORY_PREFIX}{reason}"
        ));
    } else if let Ok(reference) = &timing_reference {
        optimization_advisories.push(format!(
            "crossover_declared_common_timing_reference:{reference}"
        ));
    }
    if !measured_phase_available || !processed_phase_available {
        optimization_advisories.push("missing_phase_crossover_alignment_skipped".to_string());
        let mut missing_roles: Vec<_> = main_roles
            .iter()
            .zip(&main_refs)
            .filter_map(|(role, curve)| {
                (!roomeq_engine::topology::curve_has_usable_phase(curve)).then_some(role.as_str())
            })
            .collect();
        if !roomeq_engine::topology::curve_has_usable_phase(sub_curve) {
            missing_roles.push(sub_role.as_str());
        }
        optimization_advisories.push(format!(
            "missing_phase_channels:{}",
            missing_roles.join(",")
        ));
    } else if !shared_grid_available {
        optimization_advisories
            .push("frequency_grid_mismatch_crossover_alignment_skipped".to_string());
        optimization_advisories.push(format!(
            "crossover_grid_status:measured={measured_grid_available},processed={processed_grid_available}"
        ));
    }
    // Programme channels are independent inputs. Their phases must not enter
    // a shared tonal target; source-paired crossover sums are optimized below.
    let virtual_main = average_mains_magnitude(&main_refs);

    // 4. Crossover optimization between virtual main and physical bass output
    let final_xover_type = select_bass_management_crossover_type(
        xover_type_str,
        &virtual_main,
        sub_curve,
        est_xo,
        sample_rate,
    );
    let xover_type_str = final_xover_type.as_str();
    let _crossover_type_enum: roomeq_engine::loss::CrossoverType = xover_type_str
        .parse()
        .map_err(|e: String| AutoeqError::InvalidConfiguration { message: e })?;

    let objective_before_curve = predict_bass_management_sum(
        &virtual_main,
        sub_curve,
        xover_type_str,
        est_xo,
        sample_rate,
        0.0,
        0.0,
        0.0,
        0.0,
        false,
    );
    let objective_before = bass_management_objective(objective_before_curve.as_ref(), est_xo);

    // `virtual_main` is magnitude-only (`average_mains_magnitude`), so
    // phase-sensitive alignment happens per-source via `reconcile_main_sub_summation` below.
    let (main_gain_post, main_delay_raw, sub_gain_raw, sub_delay_raw, sub_inverted, final_xo_freq) =
        (0.0, 0.0, 0.0, 0.0, false, est_xo);
    // C06: the overlap-band summation search selects polarity/delay/gain
    // against measured phase and reconciles with the optimizer candidate.
    // The search wins only on strict full-band improvement; refusals and
    // ties keep the optimizer values with explicit reason codes. The
    // reconciled gain feeds the single downstream application (with the
    // separate LFE gain and the headroom limit), so no gain applies twice.
    // Adopted selections also emit provisional ledger rows (C08); retained
    // or refused searches leave only advisory reason codes, never Applied
    // rows for numbers that were not emitted.
    let mut crossover_provisional = Vec::new();
    let (main_delay_raw, sub_delay_raw, sub_gain_raw, sub_inverted) = if phase_available {
        let reconciled = crate::crossover_summation::reconcile_main_sub_summation(
            &main_refs,
            sub_curve,
            final_xo_freq,
            sample_rate,
            &crate::crossover_summation::MainSubOptimizerValues {
                main_delay_ms: main_delay_raw,
                sub_delay_ms: sub_delay_raw,
                sub_gain_db: sub_gain_raw,
                sub_inverted,
            },
            timing_reference.as_deref().ok(),
        );
        optimization_advisories.extend(reconciled.advisories.iter().cloned());
        if let Some(report) = &reconciled.report
            && reconciled
                .advisories
                .iter()
                .any(|advisory| advisory.contains("search_selected"))
        {
            let mut measurement_refs = main_roles.to_vec();
            measurement_refs.push(sub_role.clone());
            crossover_provisional.extend(
                crate::crossover_summation::reconcile_summation_decisions(
                    report,
                    &main_roles.join("+"),
                    sub_role.as_str(),
                    measurement_refs,
                    Vec::new(),
                    None,
                ),
            );
        }
        (
            reconciled.main_delay_ms,
            reconciled.sub_delay_ms,
            reconciled.sub_gain_db,
            reconciled.sub_inverted,
        )
    } else {
        (main_delay_raw, sub_delay_raw, sub_gain_raw, sub_inverted)
    };
    let (main_delay_post, sub_delay_post) =
        normalize_crossover_delays(main_delay_raw, sub_delay_raw);
    let sub_gain_post = sub_gain_raw;

    info!(target: BASS_MANAGEMENT_LOG_TARGET,
        "  Crossover Optimized: Freq={:.1} Hz, Main Gain={:.2}, Sub Gain={:.2}, Main Delay={:.2}, Sub Delay={:.2}",
        final_xo_freq, main_gain_post, sub_gain_post, main_delay_post, sub_delay_post
    );

    let group_results_by_id = if bass_management
        .as_ref()
        .map(|bm| bm.config.optimize_groups)
        .unwrap_or(true)
    {
        optimize_home_cinema_group_crossovers(
            config,
            main_roles,
            aligned_curves,
            optimizer_pre_eq_curves,
            &sub_role,
            xover_config,
            sample_rate,
            bass_management,
        )?
    } else {
        engine_home_cinema::bass_management_groups(config, None)
            .into_iter()
            .map(|group| (group.group_id.clone(), group))
            .collect()
    };

    Ok(HomeCinemaCrossoverSolution {
        sub_curve_aligned,
        virtual_main,
        timing_reference,
        phase_available,
        optimization_advisories,
        final_xover_type,
        objective_before,
        crossover_provisional,
        final_xo_freq,
        main_gain_post,
        sub_gain_raw,
        sub_gain_post,
        main_delay_post,
        sub_delay_post,
        sub_inverted,
        group_results_by_id,
    })
}
