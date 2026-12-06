
use super::super::types::{AcousticOracle, CandidateTransfer, ProhibitedBehavior};
use super::acceptance_thresholds::AcceptanceThresholds;
use super::acoustic_metrics::AcousticMetrics;
use super::consts::magnitude_db;
use super::helpers::group_delay_ms;
use super::helpers::impulse_metrics;
use super::helpers::log_frequency_weights;
use super::helpers::percentile;
use super::types::AcceptanceReport;
use super::types::DistributionSummary;
use super::types::violation;
use super::weighted::weighted_percentile;
use super::weighted::weighted_rms;
use super::worst::worst_tail_mean;

/// Evaluate generated DSP against analytic complex ground truth.
///
/// Spectral metrics are integrated with [`ORACLE_FREQUENCY_MEASURE_VERSION`]
/// weights; the complex shape/transfer checks below (exact transfer
/// comparison, correction-region, null-boost, group-delay, latency, and
/// pre-ringing prohibitions) are per-bin or time-domain and unchanged.
/// Reported values must not be compared with ERB-rate-weighted acceptance
/// metrics as if they were the same metric.
pub fn evaluate_oracle(
    oracle: &AcousticOracle,
    candidate: CandidateTransfer<'_>,
    thresholds: &AcceptanceThresholds,
) -> Result<AcceptanceReport, String> {
    oracle.validate()?;
    if candidate.transfer.len() != oracle.expected_transfer.len() {
        return Err(format!(
            "candidate length {} does not match oracle length {}",
            candidate.transfer.len(),
            oracle.expected_transfer.len()
        ));
    }

    let finite = candidate
        .transfer
        .iter()
        .all(|value| value.re.is_finite() && value.im.is_finite());
    let residual_transfer = candidate
        .transfer
        .iter()
        .zip(oracle.expected_transfer.iter())
        .map(|(&candidate, &expected)| candidate / expected)
        .collect::<Vec<_>>();
    let residual_db = residual_transfer
        .iter()
        .map(|&value| magnitude_db(value))
        .collect::<Vec<_>>();
    let absolute_residual_db = residual_db
        .iter()
        .map(|value| value.abs())
        .collect::<Vec<_>>();
    let frequencies = oracle.frequencies_hz.as_slice().unwrap_or(&[]);
    let weights = log_frequency_weights(frequencies);
    let target_weighted_rms_db = weighted_rms(frequencies, &residual_db);
    // Measure-integrated quantile under ORACLE_FREQUENCY_MEASURE_VERSION: same
    // weights as the RMS above, so densifying a narrow band cannot move p95
    // without changing the physical response.
    let p95_abs_residual_db = weighted_percentile(&absolute_residual_db, &weights, 0.95);
    let worst_abs_residual_db = absolute_residual_db.iter().copied().fold(0.0_f64, f64::max);
    let correction_db = residual_db.clone();
    // Weighted by the same frequency measure as the RMS: energy reductions
    // below used to be unweighted bin means, a different metric presented
    // under the same name.
    let correction_energy_db2 = correction_db
        .iter()
        .zip(weights.iter())
        .map(|(value, weight)| value * value * weight)
        .sum::<f64>();
    let max_boost_db = correction_db
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let group_delay = group_delay_ms(frequencies, &residual_transfer);
    // Weight each inter-bin interval by its normalized log-frequency width so
    // the group-delay RMS is grid-invariant like the spectral metrics.
    let group_delay_residual_rms_ms = if group_delay.is_empty() {
        0.0
    } else {
        let mut weight_total = 0.0;
        let mut weighted_squares = 0.0;
        for (index, value) in group_delay.iter().enumerate() {
            let width = frequencies
                .get(index)
                .zip(frequencies.get(index + 1))
                .map(|(&low, &high)| {
                    if low > 0.0 && high > low {
                        (high / low).ln().max(0.0)
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            weight_total += width;
            weighted_squares += value * value * width;
        }
        if weight_total > 0.0 {
            (weighted_squares / weight_total).sqrt()
        } else {
            (group_delay.iter().map(|value| value * value).sum::<f64>() / group_delay.len() as f64)
                .sqrt()
        }
    };
    let (pre_ringing_energy_db, latency_ms) = candidate
        .impulse
        .map(impulse_metrics)
        .unwrap_or((None, None));

    let metrics = AcousticMetrics {
        target_weighted_rms_db,
        p95_abs_residual_db,
        worst_abs_residual_db,
        correction_energy_db2,
        group_delay_residual_rms_ms,
        max_boost_db,
        pre_ringing_energy_db,
        latency_ms,
        finite,
    };
    let mut violations = Vec::new();
    if !finite {
        violations.push(violation(
            "finite_transfer",
            0.0,
            1.0,
            "candidate contains NaN or infinity",
        ));
    }
    if target_weighted_rms_db > thresholds.max_weighted_rms_db {
        violations.push(violation(
            "target_weighted_rms_db",
            target_weighted_rms_db,
            thresholds.max_weighted_rms_db,
            "target-weighted magnitude RMS exceeded",
        ));
    }
    if p95_abs_residual_db > thresholds.max_p95_residual_db {
        violations.push(violation(
            "p95_abs_residual_db",
            p95_abs_residual_db,
            thresholds.max_p95_residual_db,
            "95th-percentile magnitude residual exceeded",
        ));
    }
    if worst_abs_residual_db > thresholds.max_worst_residual_db {
        violations.push(violation(
            "worst_abs_residual_db",
            worst_abs_residual_db,
            thresholds.max_worst_residual_db,
            "worst magnitude residual exceeded",
        ));
    }
    if correction_energy_db2 > thresholds.max_correction_energy_db2 {
        violations.push(violation(
            "correction_energy_db2",
            correction_energy_db2,
            thresholds.max_correction_energy_db2,
            "correction energy exceeded",
        ));
    }
    if group_delay_residual_rms_ms > thresholds.max_group_delay_residual_rms_ms {
        violations.push(violation(
            "group_delay_residual_rms_ms",
            group_delay_residual_rms_ms,
            thresholds.max_group_delay_residual_rms_ms,
            "group-delay residual exceeded",
        ));
    }

    for prohibited in &oracle.prohibited_behaviors {
        match *prohibited {
            ProhibitedBehavior::NonFiniteTransfer if !finite => {}
            ProhibitedBehavior::NonFiniteTransfer => {}
            ProhibitedBehavior::CorrectionOutsideRegion { max_abs_db } => {
                let observed = oracle
                    .frequencies_hz
                    .iter()
                    .zip(correction_db.iter())
                    .filter(|(frequency, _)| {
                        **frequency < oracle.valid_correction_region_hz.0
                            || **frequency > oracle.valid_correction_region_hz.1
                    })
                    .map(|(_, value)| value.abs())
                    .fold(0.0_f64, f64::max);
                if observed > max_abs_db {
                    violations.push(violation(
                        "correction_outside_region_db",
                        observed,
                        max_abs_db,
                        "candidate changed bins outside the valid correction region",
                    ));
                }
            }
            ProhibitedBehavior::BoostIntoNull {
                center_hz,
                half_width_octaves,
                max_boost_db,
            } => {
                let low = center_hz / 2.0_f64.powf(half_width_octaves);
                let high = center_hz * 2.0_f64.powf(half_width_octaves);
                let observed = oracle
                    .frequencies_hz
                    .iter()
                    .zip(correction_db.iter())
                    .filter(|(frequency, _)| **frequency >= low && **frequency <= high)
                    .map(|(_, value)| *value)
                    .fold(f64::NEG_INFINITY, f64::max);
                if observed > max_boost_db {
                    violations.push(violation(
                        "boost_into_null_db",
                        observed,
                        max_boost_db,
                        format!("candidate boosted the null around {center_hz:.1} Hz"),
                    ));
                }
            }
            ProhibitedBehavior::GroupDelayResidual { max_rms_ms } => {
                if group_delay_residual_rms_ms > max_rms_ms {
                    violations.push(violation(
                        "fixture_group_delay_residual_rms_ms",
                        group_delay_residual_rms_ms,
                        max_rms_ms,
                        "fixture-specific group-delay limit exceeded",
                    ));
                }
            }
            ProhibitedBehavior::Latency { max_ms } => {
                if let Some(observed) = latency_ms
                    && observed > max_ms
                {
                    violations.push(violation(
                        "latency_ms",
                        observed,
                        max_ms,
                        "latency limit exceeded",
                    ));
                }
            }
            ProhibitedBehavior::PreRinging { max_energy_db } => {
                if let Some(observed) = pre_ringing_energy_db
                    && observed > max_energy_db
                {
                    violations.push(violation(
                        "pre_ringing_energy_db",
                        observed,
                        max_energy_db,
                        "pre-ringing energy limit exceeded",
                    ));
                }
            }
        }
    }

    Ok(AcceptanceReport {
        oracle_name: oracle.name.clone(),
        accepted: violations.is_empty(),
        metrics,
        violations,
    })
}

/// Cross-oracle summary over per-oracle weighted-RMS values. The median/p95
/// here are unweighted quantiles across oracles (each oracle already carries
/// its own frequency-measure integration), not frequency bins: do not compare
/// them with within-response p95 metrics.
pub fn summarize_distribution(reports: &[AcceptanceReport]) -> DistributionSummary {
    let values = reports
        .iter()
        .map(|report| report.metrics.target_weighted_rms_db)
        .collect::<Vec<_>>();
    DistributionSummary {
        count: reports.len(),
        accepted_fraction: if reports.is_empty() {
            0.0
        } else {
            reports.iter().filter(|report| report.accepted).count() as f64 / reports.len() as f64
        },
        median_weighted_rms_db: percentile(values.clone(), 0.5),
        p95_weighted_rms_db: percentile(values.clone(), 0.95),
        worst_tail_cvar_db: worst_tail_mean(&values, 0.05),
    }
}
