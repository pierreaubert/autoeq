
use super::helpers::decay_modes;
use super::helpers::finite;
use crate::report_document::{
    DiagnosticBlock, ResonanceCell, ResonanceEvidence, ResonanceRow, diagnostic_html,
};
use crate::report_helpers::python_string;
use serde_json::Value;

/// Renders the all-speaker resonance table from already validated saved grids.
pub fn resonance_summary_html(data: &Value) -> String {
    resonance_summary(data)
        .map(|block| diagnostic_html(&[block]))
        .unwrap_or_default()
}

pub(super) fn resonance_summary(data: &Value) -> Option<DiagnosticBlock> {
    let channels = data["channels"].as_object()?;
    let mut entries = Vec::<(String, Option<&[Value]>)>::new();
    for (name, channel) in channels {
        let valid_drivers = channel["drivers"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|driver| driver.is_object() && driver["measured_acoustics"].is_object())
            .collect::<Vec<_>>();
        if valid_drivers.is_empty() {
            entries.push((name.clone(), decay_modes(channel)));
        } else {
            for driver in valid_drivers {
                let driver_name = driver
                    .get("name")
                    .map(python_string)
                    .unwrap_or_else(|| "driver".into());
                let acoustic = &driver["measured_acoustics"];
                entries.push((format!("{name} / {driver_name}"), decay_modes(acoustic)));
            }
        }
    }
    let columns = entries
        .iter()
        .filter_map(|(_, modes)| modes.map(<[Value]>::len))
        .max()?
        .max(1);
    let rows = entries
        .into_iter()
        .map(|(name, modes)| {
            let evidence = match modes {
                None => ResonanceEvidence::Unavailable,
                Some([]) => ResonanceEvidence::NoCandidates,
                Some(modes) => {
                    let mut candidates = modes.iter().collect::<Vec<_>>();
                    candidates.sort_by(|left, right| {
                        finite(&left["freq_hz"])
                            .unwrap_or_default()
                            .total_cmp(&finite(&right["freq_hz"]).unwrap_or_default())
                    });
                    ResonanceEvidence::Candidates(
                        candidates
                            .into_iter()
                            .map(|mode| {
                                let frequency = finite(&mode["freq_hz"]).unwrap_or_default();
                                let level = finite(&mode["level_db"]).unwrap_or_default();
                                let decay = finite(&mode["decay_time_s"])
                                    .map(|value| format!("{value:.3} s"))
                                    .unwrap_or_else(|| "fit unavailable".into());
                                ResonanceCell {
                                    lines: [
                                        format!("{frequency:.1} Hz"),
                                        format!("{level:.2} dB"),
                                        decay,
                                    ],
                                    color: resonance_color(frequency),
                                }
                            })
                            .collect(),
                    )
                }
            };
            ResonanceRow { name, evidence }
        })
        .collect();
    Some(DiagnosticBlock::ResonanceSummary { columns, rows })
}

pub(super) fn resonance_color(frequency: f64) -> u32 {
    let ratio = ((frequency.max(10.0) / 10.0).ln() / 30.0_f64.ln()).clamp(0.0, 1.0);
    let h = 0.5 + ratio / 3.0;
    let s = 0.65;
    let v = 0.8;
    let i = (h * 6.0).floor() as i32;
    let f = h * 6.0 - i as f64;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match i.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    let [r, g, b] = [r, g, b].map(|value| (value * 255.0).round() as u32);
    (r << 16) | (g << 8) | b
}
