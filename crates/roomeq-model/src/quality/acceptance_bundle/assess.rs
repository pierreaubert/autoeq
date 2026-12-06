
use super::helpers::HEADROOM_EPSILON_DB;
use super::types::AssessedOutput;
use super::types::CalibratedLevel;
use super::types::HeadroomVerdict;
use super::types::OutputHeadroomInput;
use super::types::RoutedHeadroomView;
use super::types::ViewProvenance;
use super::types::combine_verdicts;

pub(super) fn assess_digital(
    output_name: &str,
    ceiling_dbfs: f64,
    true_peak_dbfs: Option<f64>,
    reasons: &mut Vec<String>,
) -> (Option<f64>, HeadroomVerdict) {
    match true_peak_dbfs {
        None => (None, HeadroomVerdict::Unknown),
        Some(peak) => {
            if !peak.is_finite() || !ceiling_dbfs.is_finite() {
                reasons.push(format!("{output_name}: non-finite true peak or ceiling"));
                return (None, HeadroomVerdict::Unknown);
            }
            let margin = ceiling_dbfs - peak;
            if !margin.is_finite() {
                reasons.push(format!("{output_name}: non-finite digital margin"));
                return (None, HeadroomVerdict::Unknown);
            }
            if margin >= -HEADROOM_EPSILON_DB {
                (Some(margin), HeadroomVerdict::Pass)
            } else {
                reasons.push(format!(
                    "{output_name}: true peak {peak:.3} dBFS exceeds ceiling {ceiling_dbfs:.3} dBFS"
                ));
                (Some(margin), HeadroomVerdict::Fail)
            }
        }
    }
}

pub(super) fn assess_physical(
    output_name: &str,
    kind: &str,
    demand: &Option<CalibratedLevel>,
    limit: &Option<CalibratedLevel>,
    reasons: &mut Vec<String>,
) -> (Option<f64>, HeadroomVerdict) {
    match (demand, limit) {
        (Some(demand), Some(limit)) => {
            if !demand.value_db_spl.is_finite() || !limit.value_db_spl.is_finite() {
                reasons.push(format!("{output_name}: non-finite {kind} demand or limit"));
                return (None, HeadroomVerdict::Unknown);
            }
            if [&demand.calibration_id, &limit.calibration_id]
                .iter()
                .any(|id| id.trim().is_empty() || id.trim().eq_ignore_ascii_case("uncalibrated"))
            {
                reasons.push(format!(
                    "{output_name}: {kind} comparison lacks calibration"
                ));
                return (None, HeadroomVerdict::Unknown);
            }
            if demand.calibration_id != limit.calibration_id {
                reasons.push(format!(
                    "{output_name}: {kind} calibration mismatch (demand '{}' vs limit '{}')",
                    demand.calibration_id, limit.calibration_id
                ));
                return (None, HeadroomVerdict::Unknown);
            }
            if demand.trial != limit.trial {
                reasons.push(format!(
                    "{output_name}: {kind} trial mismatch ({:?} vs {:?})",
                    demand.trial, limit.trial
                ));
                return (None, HeadroomVerdict::Unknown);
            }
            let margin = limit.value_db_spl - demand.value_db_spl;
            if !margin.is_finite() {
                reasons.push(format!("{output_name}: non-finite {kind} margin"));
                return (None, HeadroomVerdict::Unknown);
            }
            if margin >= -HEADROOM_EPSILON_DB {
                (Some(margin), HeadroomVerdict::Pass)
            } else {
                reasons.push(format!(
                    "{output_name}: {kind} demand {:.3} dB SPL exceeds limit {:.3} dB SPL",
                    demand.value_db_spl, limit.value_db_spl
                ));
                (Some(margin), HeadroomVerdict::Fail)
            }
        }
        (Some(_), None) => {
            reasons.push(format!("{output_name}: no applicable {kind} limit"));
            (None, HeadroomVerdict::Unknown)
        }
        (None, _) => {
            reasons.push(format!("{output_name}: no calibrated {kind} demand"));
            (None, HeadroomVerdict::Unknown)
        }
    }
}

/// Assess one physical output against the digital ceiling and physical limits.
///
/// Digital demand is compared to the explicit ceiling; physical demand is
/// compared to a limit only when both share units (dB SPL), calibration
/// identity, and trial. Anything else yields unknown for that comparison.
pub fn assess_output_headroom(ceiling_dbfs: f64, input: &OutputHeadroomInput) -> AssessedOutput {
    let mut reasons = Vec::new();
    let mut verdicts = Vec::new();
    let had_any_demand = input.true_peak_dbfs.is_some() || input.demand_db_spl.is_some();

    let (digital_margin_db, digital) = assess_digital(
        &input.output_name,
        ceiling_dbfs,
        input.true_peak_dbfs,
        &mut reasons,
    );
    if input.true_peak_dbfs.is_some() {
        verdicts.push(digital);
    }
    let (amplifier_margin_db, amplifier) = assess_physical(
        &input.output_name,
        "amplifier",
        &input.demand_db_spl,
        &input.amplifier_limit_db_spl,
        &mut reasons,
    );
    verdicts.push(amplifier);
    let (driver_margin_db, driver) = assess_physical(
        &input.output_name,
        "driver",
        &input.demand_db_spl,
        &input.driver_limit_db_spl,
        &mut reasons,
    );
    verdicts.push(driver);

    let mut verdict = combine_verdicts(&verdicts);
    if !had_any_demand {
        reasons.push(format!("{}: no demand evidence", input.output_name));
        verdict = HeadroomVerdict::Unknown;
    }
    AssessedOutput {
        output_name: input.output_name.clone(),
        input: input.clone(),
        digital_margin_db,
        amplifier_margin_db,
        driver_margin_db,
        verdict,
        reasons,
    }
}

/// Build a routed headroom view from full-chain measurements.
///
/// `passes` requires every assessed output to demonstrate its digital demand
/// within the explicit ceiling and its physical demand within every
/// applicable limit in compatible units, calibration, and trial. A per-filter
/// maximum alone is informational and never authorizes a pass. Missing,
/// non-finite, or incomparable evidence yields unknown, which fails the gate.
pub fn assess_routed_headroom(
    provenance: ViewProvenance,
    settings_hash: String,
    digital_ceiling_dbfs: f64,
    per_filter_max_db: f64,
    outputs: Vec<OutputHeadroomInput>,
) -> RoutedHeadroomView {
    let assessed: Vec<AssessedOutput> = outputs
        .iter()
        .map(|input| assess_output_headroom(digital_ceiling_dbfs, input))
        .collect();
    let verdict = if assessed.is_empty() {
        HeadroomVerdict::Unknown
    } else {
        combine_verdicts(
            &assessed
                .iter()
                .map(|output| output.verdict)
                .collect::<Vec<_>>(),
        )
    };
    let mut note = String::new();
    if assessed.is_empty() {
        note.push_str("no output assessed; ");
    }
    for output in &assessed {
        for reason in &output.reasons {
            note.push_str(reason);
            note.push_str("; ");
        }
    }
    // Legacy scalar fields stay populated from the first output so old
    // readers keep working; they no longer decide the verdict.
    let (true_peak_dbfs, amplifier_limit_db, driver_limit_db) = match outputs.first() {
        Some(first) => (
            first.true_peak_dbfs,
            first
                .amplifier_limit_db_spl
                .as_ref()
                .map(|limit| limit.value_db_spl),
            first
                .driver_limit_db_spl
                .as_ref()
                .map(|limit| limit.value_db_spl),
        ),
        None => (None, None, None),
    };
    RoutedHeadroomView {
        provenance,
        settings_hash,
        true_peak_dbfs,
        amplifier_limit_db,
        driver_limit_db,
        per_filter_max_db,
        digital_ceiling_dbfs,
        outputs: assessed,
        passes: verdict == HeadroomVerdict::Pass,
        note: note.trim_end_matches("; ").to_string(),
    }
}
