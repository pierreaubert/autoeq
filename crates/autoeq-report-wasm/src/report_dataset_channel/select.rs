
use super::helpers::is_curve;
use super::helpers::match_identity;
use super::helpers::tagged_channel_curve;
use crate::PreparedReportData;
use crate::report_dataset::ReportDatasetOptions;
use serde_json::{Value, json};

pub(super) fn select_channel_baseline(
    prepared: &PreparedReportData,
    channel_name: &str,
    channel: &Value,
    driver: Option<&Value>,
) -> Option<Value> {
    if let Some(driver) = driver {
        let curve = driver.get("initial_curve")?;
        return Some(crate::report_data::clip_curve_to_measured_band(
            curve, driver,
        ));
    }
    if prepared.replay.is_some()
        && channel["drivers"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    {
        return tagged_channel_curve(
            prepared
                .replay
                .as_ref()?
                .context
                .get("channel_baselines")?
                .get(channel_name)?,
        );
    }
    channel
        .get("initial_curve")
        .filter(|value| !value.is_null())
        .cloned()
}

pub(super) fn select_channel_curve(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
    channel_name: &str,
) -> Option<Value> {
    if let Some(replay) = &prepared.replay {
        return replay
            .context
            .get("routed_sources")
            .and_then(|items| items.get(channel_name))
            .and_then(tagged_channel_curve);
    }
    options
        .legacy_source_curves
        .as_ref()?
        .get(channel_name)
        .and_then(tagged_channel_curve)
        .or_else(|| {
            options
                .legacy_source_curves
                .as_ref()?
                .get(channel_name)
                .filter(|value| is_curve(value))
                .cloned()
        })
}

pub(super) fn select_driver_curve(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
    channel_name: &str,
    entry: &Value,
    driver: &Value,
) -> Option<Value> {
    if let Some(replay) = &prepared.replay {
        let candidates = replay
            .context
            .get("drivers")?
            .get(channel_name)?
            .as_array()?;
        let state = match_identity(candidates, entry, driver)?;
        let curve = tagged_channel_curve(state.get("state")?)?;
        return Some(crate::report_data::clip_curve_to_measured_band(
            &curve, driver,
        ));
    }
    let candidates = options
        .legacy_source_curves
        .as_ref()?
        .get("drivers")?
        .get(channel_name)?
        .as_array()?;
    match_identity(candidates, entry, driver)
        .and_then(|candidate| tagged_channel_curve(candidate.get("state")?))
        .map(|curve| crate::report_data::clip_curve_to_measured_band(&curve, driver))
}

pub(super) fn select_eq_curve(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
    entry: &Value,
    channel_name: &str,
    driver: Option<&Value>,
    channel: &Value,
) -> Option<Value> {
    if let Some(driver) = driver {
        let curves = options
            .driver_eq_curves
            .as_ref()?
            .get(channel_name)?
            .as_array()?;
        return match_identity(curves, entry, driver)
            .and_then(|item| tagged_channel_curve(item.get("state")?));
    }
    if let Some(replay) = &prepared.replay {
        return replay
            .context
            .get("channels")
            .and_then(|channels| channels.get(channel_name))
            .filter(|state| state["status"] == "available")
            .and_then(|state| state.get("transfer_curve"))
            .filter(|curve| is_curve(curve))
            .cloned();
    }
    channel
        .get("eq_response")
        .filter(|value| is_curve(value))
        .cloned()
}

pub(super) fn selected_eq_figure(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
    entry: &Value,
    channel_name: &str,
    channel: &Value,
    driver: Option<&Value>,
) -> Result<Option<Value>, String> {
    let Some(curve) = select_eq_curve(prepared, options, entry, channel_name, driver, channel)
    else {
        return Ok(None);
    };
    let Some(freq) = curve.get("freq").and_then(Value::as_array) else {
        return Ok(None);
    };
    let Some(spl) = curve.get("spl").and_then(Value::as_array) else {
        return Ok(None);
    };
    if freq.len() != spl.len() {
        return Ok(None);
    }
    let request = json!({"channel_name":entry["label"],"tab":entry["label"],"freq_points":freq,"combined_response":spl,"filters":[]});
    crate::eq_figures::build_eq_figure("single", &request).map(Some)
}
