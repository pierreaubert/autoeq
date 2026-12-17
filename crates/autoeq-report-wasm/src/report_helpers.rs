//! Small formatting helpers shared by canonical report sections.

// Rust guideline compliant 2026-02-21

/// Returns the report's established classical channel sort key.
pub(crate) fn channel_sort_key(name: &str) -> (u16, &str) {
    const CHANNELS: &[(&str, u16)] = &[
        ("L", 10),
        ("LEFT", 10),
        ("R", 20),
        ("RIGHT", 20),
        ("C", 30),
        ("CENTER", 30),
        ("LFE", 40),
        ("SUB", 40),
        ("SUBWOOFER", 40),
        ("LFE1", 41),
        ("LFE2", 42),
        ("SL", 50),
        ("SURROUND LEFT", 50),
        ("LS", 50),
        ("SR", 60),
        ("SURROUND RIGHT", 60),
        ("RS", 60),
        ("SBL", 70),
        ("SURROUND BACK LEFT", 70),
        ("LBS", 70),
        ("LB", 70),
        ("SBR", 80),
        ("SURROUND BACK RIGHT", 80),
        ("RBS", 80),
        ("RB", 80),
        ("FHL", 90),
        ("FRONT HEIGHT LEFT", 90),
        ("FHR", 100),
        ("FRONT HEIGHT RIGHT", 100),
        ("BHL", 110),
        ("BACK HEIGHT LEFT", 110),
        ("BHR", 120),
        ("BACK HEIGHT RIGHT", 120),
    ];
    let uppercase = name.to_uppercase();
    let order = CHANNELS
        .iter()
        .find_map(|(alias, order)| {
            if uppercase == *alias
                || (uppercase.starts_with(alias)
                    && uppercase[alias.len()..]
                        .chars()
                        .next()
                        .is_some_and(|character| !character.is_alphanumeric()))
            {
                Some(*order)
            } else {
                None
            }
        })
        .unwrap_or(1000);
    (order, name)
}

/// Escapes text with the same quote handling as Python's `html.escape`.
pub(crate) fn escape_html(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#x27;"),
            _ => escaped.push(character),
        }
    }
    escaped
}

pub(crate) fn display_value(value: &serde_json::Value) -> String {
    use serde_json::Value;
    match value {
        Value::Null => "-".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::String(value) => value.clone(),
        _ => value.to_string(),
    }
}

pub(crate) fn format_compact_number(value: &serde_json::Value) -> String {
    value
        .as_f64()
        .filter(|number| number.is_finite())
        .map(|number| {
            if number.fract() == 0.0 {
                format!("{number:.0}")
            } else {
                number.to_string()
            }
        })
        .unwrap_or_else(|| display_value(value))
}

pub(crate) fn format_significant(value: f64, precision: usize) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if exponent < -4 || exponent >= precision as i32 {
        let text = format!("{:.*e}", precision.saturating_sub(1), value);
        if let Some((mantissa, exp)) = text.split_once('e') {
            let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
            let exponent = exp.parse::<i32>().unwrap_or_default();
            return format!("{mantissa}e{exponent:+03}");
        }
        text
    } else {
        let decimals = precision.saturating_sub(1 + exponent.max(0) as usize);
        let text = format!("{value:.decimals$}");
        if decimals == 0 {
            text
        } else {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    }
}

pub(crate) fn numeric_value(value: &serde_json::Value) -> Option<f64> {
    value.as_f64().or_else(|| {
        value
            .as_bool()
            .map(|boolean| if boolean { 1.0 } else { 0.0 })
    })
}

pub(crate) fn format_db(value: Option<&serde_json::Value>) -> String {
    value
        .and_then(numeric_value)
        .map(|number| format!("{number:+.2} dB"))
        .unwrap_or_else(|| "-".to_string())
}

pub(crate) fn format_hz(value: Option<&serde_json::Value>) -> String {
    value
        .and_then(numeric_value)
        .map(|number| format!("{number:.1} Hz"))
        .unwrap_or_else(|| "-".to_string())
}

pub(crate) fn format_ms(value: Option<&serde_json::Value>) -> String {
    value
        .and_then(numeric_value)
        .map(|number| format!("{number:.3} ms"))
        .unwrap_or_else(|| "-".to_string())
}

pub(crate) fn is_truthy(value: &serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
    }
}
