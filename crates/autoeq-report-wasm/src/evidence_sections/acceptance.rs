
use super::helpers::labelled_heading;
use crate::report_document::{
    DiagnosticBlock, DiagnosticIntroduction, DiagnosticSectionStyle, diagnostic_section,
    section_fragment,
};
use crate::report_helpers::python_string;
use serde_json::{Value, json};

pub(super) fn acceptance_magnitude_figure(view: &Value, label: &str) -> Result<Value, String> {
    let frequencies = view["freqs"]
        .as_array()
        .ok_or("magnitude traces are missing")?;
    let pre = view["pre_db"]
        .as_array()
        .ok_or("magnitude traces are missing")?;
    let post = view["post_db"]
        .as_array()
        .ok_or("magnitude traces are missing")?;
    if frequencies.len() < 2
        || frequencies.len() != pre.len()
        || frequencies.len() != post.len()
        || frequencies.len() > 100_000
    {
        return Err("magnitude traces are empty, unaligned, or oversized".into());
    }
    let numeric = |values: &[Value]| -> Result<Vec<f64>, String> {
        values
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| "magnitude traces contain invalid values".into())
            })
            .collect()
    };
    let x = numeric(frequencies)?;
    let before = numeric(pre)?;
    let after = numeric(post)?;
    if x[0] <= 0.0 || x.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("magnitude frequency axis is invalid".into());
    }
    let mut all_levels = before.iter().chain(&after);
    let first = all_levels
        .next()
        .copied()
        .ok_or("magnitude traces are missing")?;
    let (low, high) = all_levels.fold((first, first), |(lo, hi), value| {
        (lo.min(*value), hi.max(*value))
    });
    if !(high - low).max(1.0).is_finite() {
        return Err("magnitude range overflow".into());
    }
    let axis =
        |label: &str, scale: &str| json!({"label":label,"scale":scale,"min":null,"max":null});
    let series = |name: &str, values: &[f64], color: &str| json!({"name":name,"x":x,"y":values,"color":color,"width":2.0,"dash":"solid","visible":true,"y_axis":0});
    Ok(json!({
        "kind":"figure",
        "figure":{
            "title":label,
            "x":axis("Frequency (Hz)","log"),
            "y":axis("Magnitude (dB)","linear"),
            "y2":null,
            "series":[series("Before",&before,"#2864b4"),series("Retained prediction after",&after,"#c56816")],
            "hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
        },
        "tab":null
    }))
}

pub(super) fn acceptance_views_html(request: &Value) -> String {
    section_fragment(acceptance_views_section(request))
        .expect("acceptance views are serialized by AutoEQ")
}

pub(super) fn acceptance_views_section(request: &Value) -> Value {
    use DiagnosticBlock::{AcceptanceChart, EvidenceList, Heading, Paragraph};
    let data = &request["data"];
    let label = request["label"].as_str().unwrap_or_default();
    let section = |blocks: Vec<DiagnosticBlock>| {
        let mut section = diagnostic_section(blocks);
        section["introduction"] = json!(DiagnosticIntroduction {
            title: labelled_heading("Acceptance diagnostics", label),
            text: String::new(),
            style: DiagnosticSectionStyle::AcceptanceViews,
        });
        section
    };
    let unavailable = |reason: &str| section(vec![Paragraph(format!("Unavailable: {reason}"))]);
    let evidence = &data["correction_decisions"]["acceptance_evidence"];
    if evidence.is_null() {
        return unavailable(
            "no production acceptance views were recorded (legacy or unfinalized output).",
        );
    }
    if request["binding_verified"] != true {
        return unavailable(
            request["binding_reason"]
                .as_str()
                .unwrap_or("Payload binding unavailable."),
        );
    }
    if request["acceptance_evidence_verified"] != true {
        return unavailable(
            request["acceptance_evidence_reason"]
                .as_str()
                .unwrap_or("Acceptance-view payload binding is unavailable."),
        );
    }
    let graph_identity = request["binding_graph_identity"]
        .as_str()
        .unwrap_or_default();
    if graph_identity.is_empty() {
        return unavailable("Payload binding has no graph identity.");
    }
    if evidence["version"] != "acceptance-evidence-v1" {
        return unavailable("unsupported acceptance-evidence version");
    }
    let payload = &evidence["payload"];
    let channels = payload["channels"].as_object();
    let data_channels = data["channels"].as_object();
    let (Some(channels), Some(data_channels)) = (channels, data_channels) else {
        return unavailable("acceptance diagnostics do not cover the delivered channel set");
    };
    if channels.keys().collect::<std::collections::BTreeSet<_>>()
        != data_channels
            .keys()
            .collect::<std::collections::BTreeSet<_>>()
    {
        return unavailable("acceptance diagnostics do not cover the delivered channel set");
    }
    let mut blocks = vec![
        Paragraph("Retained predictions and serialized DSP controls—not recorded playback, physical safety certification, or demonstrated listener benefit. Existing measurement conditioning is retained; additional smoothing cannot recover raw detail.".into()),
        Paragraph(format!("Graph: {graph_identity}")),
    ];
    for (channel, entry) in channels {
        if entry["source_id"].as_str() != Some(channel)
            || entry["evidence_kind"] != "retained_prediction"
        {
            return unavailable("unsupported source or evidence classification");
        }
        blocks.push(Heading(channel.clone()));
        let seat = entry
            .get("seat_provenance")
            .and_then(Value::as_str)
            .unwrap_or("unavailable");
        blocks.push(Paragraph(format!("Seat provenance: {seat}")));
        let Some(bundle) = entry.get("bundle").filter(|value| value.is_object()) else {
            return unavailable("acceptance bundle is missing or malformed");
        };
        let Some(settings) = bundle.get("settings").filter(|value| value.is_object()) else {
            return unavailable("acceptance settings are missing or malformed");
        };
        let rate = python_string(&settings["sample_rate_hz"]);
        let Some(normalization) = settings["normalization"].as_str() else {
            return unavailable("acceptance normalization is missing or malformed");
        };
        let Some(window) = settings["window"].as_str() else {
            return unavailable("acceptance window is missing or malformed");
        };
        blocks.push(Paragraph(format!(
            "Rate: {rate} Hz; levels: {normalization}; window: {window}"
        )));
        for (key, title, view) in [
            (
                "magnitude",
                "General magnitude (additional 1/12-octave smoothing)",
                &bundle["magnitude"],
            ),
            (
                "fine_magnitude",
                "Fine magnitude (additional 1/24-octave smoothing)",
                &entry["fine_magnitude"],
            ),
        ] {
            if !view.is_null() {
                if view["provenance"]["graph_identity"] != graph_identity {
                    return unavailable(&format!("{key} graph provenance mismatch"));
                }
                match acceptance_magnitude_figure(view, title) {
                    Ok(chart) => blocks.push(AcceptanceChart(chart)),
                    Err(error) => return unavailable(&error),
                }
            }
        }
        let disposition = &bundle["disposition"];
        if !disposition.is_null() {
            if disposition["graph_identity"] != graph_identity {
                return unavailable("DSP disposition graph identity mismatch");
            }
            blocks.push(Paragraph(
                "Serialized DSP disposition (not calibrated output capability):".into(),
            ));
            let controls = disposition["channels"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|control| {
                    format!(
                        "{}: gain {} dB; delay {} ms; inverted {}",
                        python_string(&control["channel"]),
                        python_string(&control["gain_db"]),
                        python_string(&control["delay_ms"]),
                        python_string(&control["inverted"]),
                    )
                })
                .collect();
            blocks.push(EvidenceList(controls));
        }
        let Some(inventory) = entry.get("unavailable").and_then(Value::as_object) else {
            return unavailable("acceptance unavailable-view inventory is missing or malformed");
        };
        blocks.push(Paragraph("Unavailable evidence:".into()));
        blocks.push(EvidenceList(
            inventory
                .iter()
                .map(|(view, reason)| format!("{view}: {}", python_string(reason)))
                .collect(),
        ));
        blocks.push(Paragraph(
            "No complete acoustic/headroom acceptance is established by these diagnostics.".into(),
        ));
    }
    section(blocks)
}
