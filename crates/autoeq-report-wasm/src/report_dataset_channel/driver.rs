
use super::helpers::match_identity;
use serde_json::Value;

pub(super) fn driver_replay_reason(
    replay: &crate::PreparedReplay,
    channel_name: &str,
    entry: &Value,
    driver: &Value,
) -> String {
    let Some(candidates) = replay
        .context
        .get("drivers")
        .and_then(|value| value.get(channel_name))
        .and_then(Value::as_array)
    else {
        return format!(
            "Corrected response unavailable for {}: no prepared driver evidence was supplied.",
            entry["label"].as_str().unwrap_or(channel_name)
        );
    };
    let Some(item) = match_identity(candidates, entry, driver) else {
        return format!(
            "Corrected response unavailable for {}: source driver identity is missing or ambiguous.",
            entry["label"].as_str().unwrap_or(channel_name)
        );
    };
    let reason = item["state"]["reason"]
        .as_str()
        .unwrap_or("prepared response is unavailable");
    format!(
        "Raw measurement only; corrected response unavailable for {}: {}.",
        entry["label"].as_str().unwrap_or(channel_name),
        reason
    )
}

pub(super) fn driver_shaping_summary(driver: &Value) -> String {
    let mut gain_db = 0.0;
    let mut delay_ms = 0.0;
    let mut inverted = false;
    let mut low_pass = None;
    for plugin in driver["plugins"].as_array().into_iter().flatten() {
        let params = &plugin["parameters"];
        match plugin["plugin_type"].as_str().unwrap_or_default() {
            "gain" => {
                gain_db += params["gain_db"].as_f64().unwrap_or(0.0);
                inverted |= params["invert"].as_bool().unwrap_or(false);
            }
            "delay" => delay_ms += params["delay_ms"].as_f64().unwrap_or(0.0),
            "crossover"
                if params["output"]
                    .as_str()
                    .unwrap_or_default()
                    .to_lowercase()
                    .starts_with("low") =>
            {
                if let Some(frequency) = params["frequency"].as_f64().filter(|value| *value > 0.0) {
                    low_pass = Some((frequency, params["type"].as_str().map(str::to_owned)));
                }
            }
            _ => {}
        }
    }
    let mut parts = vec![format!("driver gain {gain_db:+.1} dB")];
    if inverted {
        parts.push("polarity inverted".into());
    }
    if delay_ms.abs() > 1.0e-9 {
        parts.push(format!("delay {delay_ms:.3} ms"));
    }
    if let Some((hz, kind)) = low_pass {
        parts.push(format!(
            "low-pass{} @ {hz:.1} Hz",
            kind.map(|value| format!(" {value}")).unwrap_or_default()
        ));
    }
    parts.join("; ")
}
