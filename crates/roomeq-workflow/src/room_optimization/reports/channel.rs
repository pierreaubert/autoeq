use super::super::helpers::is_subwoofer_channel;
use super::super::room_optimization_result::RoomOptimizationResult;
use super::super::types::ChannelOptimizationResult;
use super::super::*;
use super::helpers::apply_channel_matching_correction;
use super::helpers::final_score_band_for_channel;
use super::helpers::recompute_curve_flatness_score;
use super::role::role_aware_channel_matching_groups_with_keys;
use super::types::RoleChannelMatchingProfile;

pub(in super::super) fn channel_matching_profile_for_role_key(
    role_key: &str,
    base_threshold_db: f64,
) -> RoleChannelMatchingProfile {
    let base_threshold_db = base_threshold_db.max(0.05);
    let (threshold_factor, correction_weight, min_freq_hz, max_freq_hz) = match role_key {
        "front_lr" => (2.0 / 3.0, 1.0, 80.0, 16_000.0),
        "side_surrounds" | "rear_surrounds" | "wides" => (1.0, 0.85, 100.0, 12_000.0),
        "top_front" | "top_middle" | "top_rear" => (4.0 / 3.0, 0.65, 120.0, 10_000.0),
        _ => (1.0, 0.8, 200.0, 10_000.0),
    };
    let rms_threshold_db = base_threshold_db * threshold_factor;

    RoleChannelMatchingProfile {
        rms_threshold_db,
        correction: roomeq_engine::spectral_align::ChannelMatchingCorrectionProfile {
            peak_tolerance_db: rms_threshold_db,
            correction_weight,
            min_freq_hz,
            max_freq_hz,
            max_q: 1.0,
        },
    }
}

fn matching_profile_inside_correction_band(
    mut profile: roomeq_engine::spectral_align::ChannelMatchingCorrectionProfile,
    min_freq: f64,
    max_freq: f64,
    f3: f64,
) -> Option<roomeq_engine::spectral_align::ChannelMatchingCorrectionProfile> {
    profile.min_freq_hz = profile.min_freq_hz.max(min_freq);
    profile.max_freq_hz = profile.max_freq_hz.min(max_freq);
    (profile.max_freq_hz > profile.min_freq_hz.max(f3)).then_some(profile)
}

pub(in super::super) fn channel_matching_band_rms_db(
    icd: &roomeq_model::InterChannelDeviation,
    band: (f64, f64),
) -> f64 {
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for (freq, spread) in &icd.deviation_per_freq {
        if *freq >= band.0 && *freq <= band.1 {
            sum_sq += spread * spread;
            count += 1;
        }
    }

    if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        icd.midrange_rms_db
    }
}

pub(in super::super) fn channel_matching_worsens_reported_scores(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
    baseline: &HashMap<String, ChannelOptimizationResult>,
) -> Option<(String, f64, f64)> {
    let applied_crossover_hz = super::helpers::applied_bass_crossover_hz(result);
    result.channel_results.iter().find_map(|(name, ch)| {
        let before = baseline.get(name)?.post_score;
        let (score_min, score_max) =
            final_score_band_for_channel(config, name, applied_crossover_hz);
        let after = recompute_curve_flatness_score(&ch.final_curve, score_min, score_max);
        if after > before + 1e-6 {
            Some((name.clone(), before, after))
        } else {
            None
        }
    })
}

/// Compute inter-channel deviation and optionally apply correction filters.
///
/// Called after per-channel optimization on any result with >1 channel.
/// If `channel_matching` config is enabled and ICD exceeds threshold, adds
/// targeted PEQ filters to bring channels closer together.
pub(in super::super) fn compute_and_correct_icd(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
) {
    let final_curves: HashMap<String, roomeq_model::Curve> = result
        .channel_results
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, ch)| {
            (
                name.clone(),
                result
                    .deployed_source_curves
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| ch.final_curve.clone()),
            )
        })
        .collect();
    if final_curves.len() <= 1 {
        result.metadata.inter_channel_deviation = None;
        return;
    }

    let f3 = final_curves
        .values()
        .filter_map(|c| {
            roomeq_engine::excursion::detect_f3(c, None)
                .ok()
                .map(|r| r.f3_hz)
        })
        .reduce(f64::min)
        .unwrap_or(50.0);

    let icd = roomeq_engine::spectral_align::compute_inter_channel_deviation(&final_curves, f3);
    info!(
        "Inter-channel deviation: midrange_rms={:.2}dB, peak={:.1}dB @{:.0}Hz, passband_rms={:.2}dB",
        icd.midrange_rms_db, icd.midrange_peak_db, icd.midrange_peak_freq, icd.passband_rms_db,
    );

    // Check if correction is enabled and needed.
    // When the user omits `channel_matching`, fall back to `ChannelMatchingConfig::default()`
    // so the two paths (None vs Some(default)) produce identical behaviour.
    let matching_cfg = config
        .optimizer
        .channel_matching
        .clone()
        .unwrap_or_default();
    let enabled = matching_cfg.enabled;
    let threshold = matching_cfg.threshold_db;
    let max_filters = matching_cfg.max_filters;
    let [active_min_freq, active_max_freq] = config.optimizer.active_correction_band();

    if enabled {
        let matching_groups = role_aware_channel_matching_groups_with_keys(&final_curves);
        let mut applied_any = false;
        let baseline_channel_results = result.channel_results.clone();
        let baseline_channels = result.channels.clone();
        let baseline_deployed_source_curves = result.deployed_source_curves.clone();

        if matching_groups.is_empty() {
            info!("No role-compatible channel matching groups found; skipping ICD correction");
        }

        for group in matching_groups {
            let mut group_names: Vec<_> = group.curves.keys().cloned().collect();
            group_names.sort();
            let profile = channel_matching_profile_for_role_key(group.role_key, threshold);
            let correction_profile =
                roomeq_engine::spectral_align::constrain_channel_matching_profile_to_passbands(
                    profile.correction,
                    &group.curves,
                );
            // Role presets describe useful matching ranges, not permission to
            // add EQ outside the user's correction band. Check the intersection
            // before profile sanitization can turn an empty band back around.
            let Some(correction_profile) = matching_profile_inside_correction_band(
                correction_profile,
                active_min_freq,
                active_max_freq,
                f3,
            ) else {
                continue;
            };
            let matching_band = correction_profile.matching_band(f3);

            let group_icd =
                roomeq_engine::spectral_align::compute_inter_channel_deviation(&group.curves, f3);
            let group_rms_db = channel_matching_band_rms_db(&group_icd, matching_band);
            if group_rms_db <= profile.rms_threshold_db {
                info!(
                    "ICD group [{}] role={} rms={:.2}dB over {:.0}-{:.0}Hz <= threshold={:.2}dB - no correction needed",
                    group_names.join(", "),
                    group.role_key,
                    group_rms_db,
                    matching_band.0,
                    matching_band.1,
                    profile.rms_threshold_db,
                );
                continue;
            }

            info!(
                "ICD group [{}] role={} rms={:.2}dB over {:.0}-{:.0}Hz > threshold={:.2}dB - applying role-aware channel matching (tolerance {:.2}dB, weight {:.2}, max {} filters/ch)",
                group_names.join(", "),
                group.role_key,
                group_rms_db,
                matching_band.0,
                matching_band.1,
                profile.rms_threshold_db,
                correction_profile.peak_tolerance_db,
                correction_profile.correction_weight,
                max_filters,
            );

            let corrections =
                roomeq_engine::spectral_align::correct_inter_channel_deviation_with_profile(
                    &group.curves,
                    f3,
                    max_filters,
                    sample_rate,
                    correction_profile,
                );

            for correction in &corrections {
                if !correction.filters.is_empty() {
                    apply_channel_matching_correction(result, correction, sample_rate);
                    applied_any = true;
                }
            }
        }

        if !applied_any {
            result.metadata.inter_channel_deviation = Some(icd);
            return;
        }

        if let Some((channel_name, before, after)) =
            channel_matching_worsens_reported_scores(result, config, &baseline_channel_results)
        {
            info!(
                "ICD correction discarded: channel '{}' score would regress from {:.4} to {:.4}",
                channel_name, before, after
            );
            result.channel_results = baseline_channel_results;
            result.channels = baseline_channels;
            result.deployed_source_curves = baseline_deployed_source_curves;
            result.metadata.inter_channel_deviation = Some(icd);
            return;
        }

        // Re-compute global ICD after role-aware correction.
        let corrected_curves: HashMap<String, roomeq_model::Curve> = result
            .channel_results
            .iter()
            .filter(|(name, _)| !is_subwoofer_channel(config, name))
            .map(|(name, ch)| {
                (
                    name.clone(),
                    result
                        .deployed_source_curves
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| ch.final_curve.clone()),
                )
            })
            .collect();
        let icd_after =
            roomeq_engine::spectral_align::compute_inter_channel_deviation(&corrected_curves, f3);
        info!(
            "ICD after correction: midrange_rms={:.2}dB (was {:.2}dB), peak={:.1}dB @{:.0}Hz",
            icd_after.midrange_rms_db,
            icd.midrange_rms_db,
            icd_after.midrange_peak_db,
            icd_after.midrange_peak_freq,
        );
        result.metadata.inter_channel_deviation = Some(icd_after);
    } else {
        result.metadata.inter_channel_deviation = Some(icd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::empty_metadata;
    use ndarray::Array1;
    use roomeq_engine::room_result::{ChannelOptimizationResult, RoomOptimizationResult};
    use roomeq_engine::spectral_align::ChannelMatchingCorrectionProfile;
    use roomeq_model::{ChannelMatchingConfig, InterChannelDeviation, OptimizerConfig};
    use std::collections::HashMap;

    fn small_curve() -> roomeq_model::Curve {
        roomeq_model::Curve {
            freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 32),
            spl: Array1::from_elem(32, 80.0),
            phase: None,
            ..Default::default()
        }
    }

    fn wavy_curve() -> roomeq_model::Curve {
        let freq = Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 32);
        let spl: Vec<f64> = freq
            .iter()
            .enumerate()
            .map(|(i, _)| 80.0 + (i as f64 % 5.0) * 2.0)
            .collect();
        roomeq_model::Curve {
            freq,
            spl: Array1::from(spl),
            phase: None,
            ..Default::default()
        }
    }

    fn result_with_channel(name: &str, curve: roomeq_model::Curve) -> RoomOptimizationResult {
        let ch = ChannelOptimizationResult {
            measurement_conditioning: None,
            name: name.to_string(),
            pre_score: 0.5,
            post_score: 0.1,
            initial_curve: curve.clone(),
            final_curve: curve,
            biquads: Vec::new(),
            fir_coeffs: None,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
        };
        RoomOptimizationResult {
            finalized_decisions: None,
            channels: HashMap::new(),
            channel_results: HashMap::from([(name.to_string(), ch)]),
            deployed_source_curves: HashMap::new(),
            combined_pre_score: 0.5,
            combined_post_score: 0.1,
            metadata: empty_metadata(),
        }
    }

    fn config_with_channel_matching(enabled: bool) -> RoomConfig {
        RoomConfig {
            version: roomeq_model::default_config_version(),
            system: None,
            speakers: HashMap::new(),
            crossovers: None,
            target_curve: None,
            optimizer: OptimizerConfig {
                channel_matching: Some(ChannelMatchingConfig {
                    enabled,
                    ..ChannelMatchingConfig::default()
                }),
                ..OptimizerConfig::default()
            },
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        }
    }

    #[test]
    fn channel_matching_respects_bass_only_optimizer_bounds() {
        let profile = channel_matching_profile_for_role_key("front_lr", 0.1).correction;
        let bounded = matching_profile_inside_correction_band(profile, 20.0, 200.0, 50.0).unwrap();
        assert_eq!(bounded.max_freq_hz, 200.0);
        let curves = HashMap::from([
            ("L".to_string(), wavy_curve()),
            ("R".to_string(), small_curve()),
        ]);
        let corrections =
            roomeq_engine::spectral_align::correct_inter_channel_deviation_with_profile(
                &curves, 50.0, 5, 48_000.0, bounded,
            );
        for correction in corrections {
            for filter in correction.filters {
                assert!(
                    filter.freq >= 20.0 && filter.freq <= 200.0,
                    "{}",
                    filter.freq
                );
            }
        }
        assert!(matching_profile_inside_correction_band(profile, 20.0, 50.0, 50.0).is_none());
    }

    #[test]
    fn channel_matching_profile_front_lr_scaled() {
        let profile = channel_matching_profile_for_role_key("front_lr", 3.0);
        assert!((profile.rms_threshold_db - 2.0).abs() < 1e-9);
        assert_eq!(profile.correction.min_freq_hz, 80.0);
        assert_eq!(profile.correction.max_freq_hz, 16_000.0);
        assert_eq!(profile.correction.max_q, 1.0);
    }

    #[test]
    fn channel_matching_skips_when_active_band_has_no_role_overlap() {
        let left = wavy_curve();
        let right = small_curve();
        let mut result = result_with_channel("left", left.clone());
        let right_result = result_with_channel("right", right.clone());
        result.channel_results.extend(right_result.channel_results);

        let mut config = config_with_channel_matching(true);
        config.optimizer.correction_band = Some(roomeq_model::CorrectionBandPolicy {
            min_hz: 20.0,
            max_hz: 60.0,
            allow_natural_rolloff: false,
        });

        compute_and_correct_icd(&mut result, &config, 48_000.0);

        // Front-L/R matching starts at 80 Hz.  A 20–60 Hz active band must
        // therefore produce no channel-matching filters, even when ICD is
        // large in the measured curves.
        assert_eq!(result.channel_results["left"].final_curve.spl, left.spl);
        assert_eq!(result.channel_results["right"].final_curve.spl, right.spl);
        assert!(result.metadata.inter_channel_deviation.is_some());
    }

    #[test]
    fn channel_matching_group_stops_at_narrowest_measured_passband() {
        let full_range = small_curve();
        let mut rolled_off = small_curve();
        for (frequency, level) in rolled_off.freq.iter().zip(rolled_off.spl.iter_mut()) {
            if *frequency > 9_000.0 {
                *level -= 35.0;
            }
        }
        let profile = ChannelMatchingCorrectionProfile {
            max_freq_hz: 12_000.0,
            ..ChannelMatchingCorrectionProfile::default()
        };

        let constrained =
            roomeq_engine::spectral_align::constrain_channel_matching_profile_to_passbands(
                profile,
                &HashMap::from([
                    ("BL".to_string(), rolled_off),
                    ("BR".to_string(), full_range.clone()),
                ]),
            );
        assert!(constrained.max_freq_hz < 12_000.0);
        assert!(constrained.max_freq_hz > 6_000.0);

        let unchanged =
            roomeq_engine::spectral_align::constrain_channel_matching_profile_to_passbands(
                profile,
                &HashMap::from([("L".to_string(), full_range)]),
            );
        assert_eq!(unchanged.max_freq_hz, 12_000.0);
    }

    #[test]
    fn channel_matching_profile_unknown_uses_default_band() {
        let profile = channel_matching_profile_for_role_key("unknown", 3.0);
        assert!((profile.rms_threshold_db - 3.0).abs() < 1e-9);
        assert_eq!(profile.correction.min_freq_hz, 200.0);
    }

    #[test]
    fn channel_matching_profile_threshold_clamped_positive() {
        let profile = channel_matching_profile_for_role_key("front_lr", -1.0);
        assert!(profile.rms_threshold_db > 0.0);
    }

    #[test]
    fn channel_matching_band_rms_db_computes_band() {
        let icd = InterChannelDeviation {
            deviation_per_freq: vec![(100.0, 1.0), (1000.0, 3.0), (5000.0, 2.0)],
            midrange_rms_db: 99.0,
            passband_rms_db: 2.0,
            midrange_peak_db: 3.0,
            midrange_peak_freq: 1000.0,
        };
        let rms = channel_matching_band_rms_db(&icd, (500.0, 4_000.0));
        assert!((rms - 3.0).abs() < 1e-9);
    }

    #[test]
    fn channel_matching_band_rms_db_empty_band_fallback() {
        let icd = InterChannelDeviation {
            deviation_per_freq: vec![(10_000.0, 1.0)],
            midrange_rms_db: 2.5,
            passband_rms_db: 1.0,
            midrange_peak_db: 1.0,
            midrange_peak_freq: 10_000.0,
        };
        assert_eq!(channel_matching_band_rms_db(&icd, (100.0, 200.0)), 2.5);
    }

    #[test]
    fn channel_matching_worsens_reported_scores_detects_regression() {
        let mut result = result_with_channel("left", wavy_curve());
        result.channel_results.get_mut("left").unwrap().post_score = 0.0;
        let baseline = result.channel_results.clone();
        let config = config_with_channel_matching(false);
        let regression = channel_matching_worsens_reported_scores(&result, &config, &baseline);
        assert!(regression.is_some());
        let (name, before, after) = regression.unwrap();
        assert_eq!(name, "left");
        assert_eq!(before, 0.0);
        assert!(after > before);
    }

    #[test]
    fn channel_matching_worsens_reported_scores_no_regression() {
        let mut result = result_with_channel("left", small_curve());
        result.channel_results.get_mut("left").unwrap().post_score = 100.0;
        let baseline = result.channel_results.clone();
        let config = config_with_channel_matching(false);
        let regression = channel_matching_worsens_reported_scores(&result, &config, &baseline);
        assert!(regression.is_none());
    }

    #[test]
    fn compute_and_correct_icd_disabled_sets_metadata() {
        let mut result = RoomOptimizationResult {
            finalized_decisions: None,
            channels: HashMap::new(),
            channel_results: HashMap::from([
                (
                    "left".to_string(),
                    ChannelOptimizationResult {
                        measurement_conditioning: None,
                        name: "left".to_string(),
                        pre_score: 0.5,
                        post_score: 0.1,
                        initial_curve: small_curve(),
                        final_curve: small_curve(),
                        biquads: Vec::new(),
                        fir_coeffs: None,
                        optimizer_evidence: Vec::new(),
                        audibility_veto: Vec::new(),
                        veto_adjudication: None,
                    },
                ),
                (
                    "right".to_string(),
                    ChannelOptimizationResult {
                        measurement_conditioning: None,
                        name: "right".to_string(),
                        pre_score: 0.5,
                        post_score: 0.1,
                        initial_curve: small_curve(),
                        final_curve: small_curve(),
                        biquads: Vec::new(),
                        fir_coeffs: None,
                        optimizer_evidence: Vec::new(),
                        audibility_veto: Vec::new(),
                        veto_adjudication: None,
                    },
                ),
            ]),
            deployed_source_curves: HashMap::new(),
            combined_pre_score: 0.5,
            combined_post_score: 0.1,
            metadata: empty_metadata(),
        };
        let config = config_with_channel_matching(false);
        compute_and_correct_icd(&mut result, &config, 48_000.0);
        assert!(result.metadata.inter_channel_deviation.is_some());
    }

    #[test]
    fn compute_and_correct_icd_single_channel_clears_metadata() {
        let mut result = result_with_channel("left", small_curve());
        let config = config_with_channel_matching(false);
        compute_and_correct_icd(&mut result, &config, 48_000.0);
        assert!(result.metadata.inter_channel_deviation.is_none());
    }

    #[test]
    fn role_aware_groups_front_lr_pair() {
        let curves = HashMap::from([
            ("left".to_string(), small_curve()),
            ("right".to_string(), small_curve()),
        ]);
        let groups =
            crate::room_optimization::reports::role::role_aware_channel_matching_groups_with_keys(
                &curves,
            );
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].role_key, "front_lr");
        assert!(groups[0].curves.contains_key("left"));
    }

    #[test]
    fn compute_and_correct_icd_prefers_authoritative_deployed_curves() {
        let deployed = small_curve();
        let mut left_final = small_curve();
        let mut right_final = small_curve();
        for (index, level) in left_final.spl.iter_mut().enumerate() {
            *level += if index % 2 == 0 { 8.0 } else { -8.0 };
        }
        for (index, level) in right_final.spl.iter_mut().enumerate() {
            *level += if index % 2 == 0 { -8.0 } else { 8.0 };
        }

        let mut result = result_with_channel("left", left_final);
        let right = result_with_channel("right", right_final);
        result.channel_results.extend(right.channel_results);
        result.channels.extend(right.channels);
        result.deployed_source_curves = HashMap::from([
            ("left".to_string(), deployed.clone()),
            ("right".to_string(), deployed),
        ]);

        compute_and_correct_icd(&mut result, &config_with_channel_matching(false), 48_000.0);

        let icd = result.metadata.inter_channel_deviation.unwrap();
        assert!(icd.midrange_rms_db < 1.0e-9);
        assert!(icd.passband_rms_db < 1.0e-9);
    }

    #[test]
    fn matching_band_from_profile_uses_f3_floor() {
        let profile = RoleChannelMatchingProfile {
            rms_threshold_db: 1.0,
            correction: ChannelMatchingCorrectionProfile {
                peak_tolerance_db: 1.0,
                correction_weight: 1.0,
                min_freq_hz: 100.0,
                max_freq_hz: 10_000.0,
                max_q: 1.0,
            },
        };
        let (min, max) = profile.correction.matching_band(150.0);
        assert_eq!(min, 150.0);
        assert_eq!(max, 10_000.0);
    }
}
