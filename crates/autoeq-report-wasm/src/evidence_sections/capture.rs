use super::helpers::clock_config;
use super::helpers::finite;
use super::helpers::finite_values;
use super::helpers::known;
use super::helpers::numeric_array_equals;
use super::resonance::resonance_color;
use crate::report_document::{
    DiagnosticBlock, DiagnosticIntroduction, DiagnosticSectionStyle, diagnostic_section,
    render_capture_clock_qa, section_fragment,
};
use crate::report_helpers::{display_value, format_compact_number, format_significant};
use crate::report_table::ReportTable;
use serde_json::{Map, Value, json};

pub(super) fn capture_reason(source: &Value) -> Option<String> {
    if !source.is_object() {
        return Some("capture provenance is unavailable".into());
    }
    let provenance = &source["provenance"];
    let capture = &provenance["capture"];
    if !capture.is_object() {
        return Some("per-microphone clock bounds are unavailable".into());
    }
    let measurements = source["measurements"].as_array();
    let takes = capture["takes"].as_array();
    let (Some(measurements), Some(takes)) = (measurements, takes) else {
        return Some("clock evidence does not identify every microphone".into());
    };
    if !(2..=4).contains(&takes.len()) || takes.len() != measurements.len() {
        return Some("clock evidence does not identify every microphone".into());
    }
    let geometry = capture["geometry"].as_str();
    if !matches!(geometry, Some("spread" | "compact")) {
        return Some("session geometry is unavailable".into());
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut reference: Option<&str> = None;
    for take in takes {
        if !take.is_object() {
            return Some("invalid microphone clock record".into());
        }
        let mic = take["microphone_id"].as_str().unwrap_or("unknown");
        let prefix = format!("{mic}: ");
        if !known(&take["microphone_id"])
            || !ids.insert(mic.to_string())
            || !known(&take["device_id"])
            || !known(&take["calibration_id"])
        {
            return Some(format!(
                "{prefix}microphone, device, or calibration identity is invalid"
            ));
        }
        let position = take["position_m"].as_array();
        let uncertainty = finite(&take["position_uncertainty_mm"]);
        if position.is_none_or(|position| {
            position.len() != 3 || position.iter().any(|v| finite(v).is_none())
        }) || uncertainty
            .is_none_or(|value| value < 0.0 || (geometry == Some("compact") && value > 1.0))
        {
            return Some(format!("{prefix}microphone geometry is invalid"));
        }
        if finite(&take["gain_db"]).is_none()
            || !matches!(
                take["calibration_orientation"].as_str(),
                Some("on_axis" | "ninety_degrees")
            )
        {
            return Some(format!(
                "{prefix}gain or calibration orientation is invalid"
            ));
        }
        if take["correction_applied"] != "resampled" || take["preserves_acoustic_delay"] != true {
            return Some(format!(
                "{prefix}common-clock acoustic-delay evidence is unavailable"
            ));
        }
        if take["quality_passed"] != true {
            return Some(format!("{prefix}measurement quality is pending or failed"));
        }
        let skew = finite(&take["skew_ppm"]);
        if finite(&take["offset_samples"]).is_none()
            || skew.is_none_or(|value| value.abs() > 5000.0)
        {
            return Some(format!("{prefix}clock fit is invalid"));
        }
        let bound = finite(&take["residual_uncertainty_us"]);
        if bound.is_none_or(|value| value < 0.0 || value >= 50.0) {
            return Some(format!(
                "{prefix}residual bound is unavailable or not below 50 µs"
            ));
        }
        let declared = take["timing_reference_id"].as_str();
        if declared.is_none_or(|value| {
            !known(&take["timing_reference_id"]) || reference.is_some_and(|old| old != value)
        }) {
            return Some(format!(
                "{prefix}microphones do not share a timing reference"
            ));
        }
        reference = declared;
    }
    if reference != provenance["timing_reference_id"].as_str() {
        return Some("source and microphone timing references disagree".into());
    }
    if !matches!(
        provenance["capture_kind"].as_str(),
        Some("stationary_ir" | "direct_sound")
    ) {
        return Some("source contains magnitude-only acquisition evidence".into());
    }
    None
}

/// Returns the first persisted clock-gate failure for a requested output pair.
///
/// Channel-to-source resolution uses the same saved `system.speakers` mapping as
/// the capture-view renderer. A missing source, duplicate channel/source, or a
/// failed per-source clock check returns a reason; callers must not sum phase
/// coherently when this returns `Some`.
#[must_use]
pub fn coherent_capture_clock_reason(data: &Value, channels: [&str; 2]) -> Option<String> {
    if channels[0].is_empty() || channels[1].is_empty() || channels[0] == channels[1] {
        return Some("two distinct output channels are required".into());
    }
    let config = clock_config(data);
    let Some(sources) = config["speakers"].as_object() else {
        return Some("capture source inventory is unavailable".into());
    };
    let mappings = config["system"]["speakers"].as_object();
    let mut source_ids = std::collections::BTreeSet::new();
    for channel in channels {
        let source_id = mappings
            .and_then(|items| items.get(channel))
            .and_then(Value::as_str)
            .unwrap_or(channel);
        if !source_ids.insert(source_id) {
            return Some(format!(
                "output channels resolve to the same capture source: {source_id}"
            ));
        }
        let Some(source) = sources.get(source_id) else {
            return Some(format!("capture provenance is unavailable for {source_id}"));
        };
        if let Some(reason) = capture_reason(source) {
            return Some(format!("{source_id}: {reason}"));
        }
    }
    None
}

pub(super) fn capture_clock_qa(data: &Value) -> Option<ReportTable> {
    let config = clock_config(data);
    let speakers = config["speakers"].as_object()?;
    let mut rows = Vec::new();
    for (source_name, source) in speakers {
        if !source.is_object() {
            continue;
        }
        let capture = &source["provenance"]["capture"];
        if !capture.is_object() {
            continue;
        }
        let reason = capture_reason(source);
        let takes = capture["takes"].as_array();
        let fallback = vec![Value::Object(Map::new())];
        for take in takes.filter(|items| !items.is_empty()).unwrap_or(&fallback) {
            if !take.is_object() {
                continue;
            }
            let number_text = |name: &str| {
                finite(&take[name])
                    .map(|value| format!("{value:.3}"))
                    .unwrap_or_else(|| "unavailable".into())
            };
            let geometry = capture["geometry"].as_str().unwrap_or("unknown");
            let microphone = take["microphone_id"].as_str().unwrap_or("unknown");
            let device = take["device_id"].as_str().unwrap_or("unknown");
            let correction = take["correction_applied"].as_str().unwrap_or("unknown");
            let status = reason
                .as_deref()
                .unwrap_or("Clock gate passed; phase validity still required");
            rows.push(vec![
                source_name.to_string(),
                geometry.into(),
                microphone.into(),
                device.into(),
                number_text("offset_samples"),
                number_text("skew_ppm"),
                number_text("residual_uncertainty_us"),
                correction.into(),
                status.into(),
            ]);
        }
    }
    (!rows.is_empty()).then(|| ReportTable {
        title: "Capture clock QA".into(),
        note: "Every participating microphone needs a finite residual bound below 50 µs, a common reference, and passed measurement quality. Missing evidence uses magnitude only. Bounds assume linear clocks and correctly isolated timing markers.".into(),
        columns: ["Source", "Geometry", "Microphone", "Device", "Offset (samples)",
            "Skew (ppm)", "Residual (µs)", "Correction", "Coherent-use status"]
            .map(str::to_owned).to_vec(),
        rows,
    })
}

pub(super) fn capture_clock_qa_html(data: &Value) -> String {
    capture_clock_qa(data)
        .as_ref()
        .map(render_capture_clock_qa)
        .unwrap_or_default()
}

/// Renders serialized captured-arrival evidence without estimating new directions.
pub fn capture_reflections_html(data: &Value) -> String {
    section_fragment(capture_reflections_section(data))
        .expect("capture reflection evidence is serialized by AutoEQ")
}

pub(super) fn capture_reflections_section(data: &Value) -> Value {
    let config = clock_config(data);
    let channels = data
        .get("channels")
        .and_then(Value::as_object)
        .or_else(|| config.get("speakers").and_then(Value::as_object));
    let Some(channels) = channels else {
        return Value::Null;
    };
    let system_speakers = config["system"]["speakers"].as_object();
    let sources = config["speakers"].as_object();
    let mut blocks = Vec::new();
    for channel in channels.keys() {
        let source_id = system_speakers
            .and_then(|speakers| speakers.get(channel))
            .and_then(Value::as_str)
            .unwrap_or(channel);
        let source = sources
            .and_then(|items| items.get(source_id))
            .unwrap_or(&Value::Null);
        let report = &source["provenance"]["capture"]["reflection_report"];
        if !report.is_object() {
            continue;
        }
        let mut events = Vec::new();
        let direct = report.get("direct_sound").filter(|event| event.is_object());
        if let Some(direct) = direct {
            events.push((direct, true));
        }
        if let Some(reflections) = report.get("early_reflections").and_then(Value::as_array) {
            events.extend(
                reflections
                    .iter()
                    .take(64)
                    .filter(|event| event.is_object())
                    .map(|event| (event, false)),
            );
        }
        let mut rows = Vec::new();
        let mut plot_series = Vec::new();
        for (index, (event, is_direct)) in events.into_iter().enumerate() {
            let relative = finite(&event["relative_ms"]);
            let level = finite(&event["level_db"]);
            let mut reason = capture_reflection_direction_reason(source, event);
            if report["source_id"] != source_id {
                reason = Some("arrival source identity does not match this channel".into());
            }
            if relative.is_none_or(|value| !(0.0..=80.0).contains(&value)) || level.is_none() {
                reason = Some("finite early-arrival time/level unavailable".into());
            }
            let label = if is_direct {
                "Direct candidate".to_string()
            } else {
                format!(
                    "Reflection candidate {}",
                    index + 1 - usize::from(direct.is_some())
                )
            };
            let has_direction = reason.is_none();
            let mut status = reason
                .clone()
                .unwrap_or_else(|| "Conditional measured direction".into());
            if has_direction {
                let direction = &event["direction"];
                let x = finite(&direction[0]).unwrap_or(0.0);
                let y = finite(&direction[1]).unwrap_or(0.0);
                let z = finite(&direction[2]).unwrap_or(0.0);
                let horizontal = x.hypot(y);
                let azimuth = y.atan2(x).to_degrees();
                let elevation = z.clamp(-1.0, 1.0).asin().to_degrees();
                if horizontal <= 1e-6 {
                    status = format!(
                        "Conditional vertical arrival; azimuth undefined, elevation {elevation:.1}°"
                    );
                } else {
                    status.push_str(&format!(
                        "; azimuth {azimuth:.1}°, elevation {elevation:.1}°"
                    ));
                    if !is_direct {
                        let time = relative.unwrap_or_default();
                        let level = level.unwrap_or_default();
                        plot_series.push(json!({
                            "name":format!("{label}: {level:.1} dB"),
                            "x":[azimuth,azimuth],
                            "y":[0.0,time],
                            "color":"#56b4e9",
                            "width":2.0,
                            "dash":"solid",
                            "visible":true,
                            "y_axis":0
                        }));
                    }
                }
            }
            if let Some(issues) = event.get("issues").and_then(Value::as_array) {
                let issues = issues
                    .iter()
                    .map(display_value)
                    .collect::<Vec<_>>()
                    .join("; ");
                if !issues.is_empty() {
                    status.push_str("; ");
                    status.push_str(&issues);
                }
            }
            let time_text = relative
                .map(|value| format!("{value:.2}"))
                .unwrap_or_else(|| "—".into());
            let level_text = level
                .map(|value| format!("{value:.1}"))
                .unwrap_or_else(|| "—".into());
            rows.push(vec![label, time_text, level_text, status]);
        }
        let chart = (!plot_series.is_empty()).then(|| json!({
                "kind":"figure",
                "figure":{
                    "title":"Conditional arrival azimuth and delay",
                    "x":{"label":"Azimuth (degrees)","scale":"linear","min":-180,"max":180},
                    "y":{"label":"Delay from direct candidate (ms)","scale":"linear","min":0,"max":80},
                    "y2":null,"series":plot_series,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
                },
                "tab":null
            }));
        let notes = report
            .get("issues")
            .and_then(Value::as_array)
            .map(|issues| {
                issues
                    .iter()
                    .map(display_value)
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .unwrap_or_default();
        blocks.push(DiagnosticBlock::CaptureArrival {
            table: ReportTable {
                title: format!("{channel}: early-arrival candidates"),
                note: notes,
                columns: ["Event", "Relative ms", "Level dB", "Evidence"]
                    .map(str::to_owned)
                    .to_vec(),
                rows,
            },
            chart,
        });
    }
    if blocks.is_empty() {
        return Value::Null;
    }
    let mut section = diagnostic_section(blocks);
    section["introduction"] = json!(DiagnosticIntroduction {
        title: "Measured arrival evidence".into(),
        style: DiagnosticSectionStyle::Plain,
        text: "Energy-based arrival candidates and conditional plane-wave directions. Microphone phase and source distance are not independently verified; fit residuals are not angular uncertainty bounds.".into(),
    });
    section
}

pub(super) fn capture_reflection_direction_reason(source: &Value, event: &Value) -> Option<String> {
    if let Some(reason) = capture_reason(source) {
        return Some(reason);
    }
    let capture = &source["provenance"]["capture"];
    if capture["geometry"] != "compact" {
        return Some("array directions require compact geometry".into());
    }
    if event["mirror_ambiguous"] != false {
        return Some("planar mirror ambiguity is unresolved".into());
    }
    let direction = event["direction"].as_array();
    let Some(direction) = direction.filter(|values| values.len() == 3) else {
        return Some("finite unit direction unavailable".into());
    };
    let Some(vector) = direction.iter().map(finite).collect::<Option<Vec<_>>>() else {
        return Some("finite unit direction unavailable".into());
    };
    let norm = vector.iter().map(|value| value * value).sum::<f64>();
    if (norm - 1.0).abs() > 1e-3 {
        return Some("finite unit direction unavailable".into());
    }
    if finite(&event["residual_samples"]).is_none_or(|value| !(0.0..=0.5).contains(&value)) {
        return Some("plane-wave fit residual unavailable or too large".into());
    }
    let band = event["band_hz"].as_array();
    if band.is_none_or(|values| {
        values.len() != 2
            || finite(&values[0]).is_none_or(|value| value <= 0.0)
            || finite(&values[1]).is_none_or(|value| value <= finite(&values[0]).unwrap_or(0.0))
            || finite(&values[1]).is_some_and(|value| value > 3000.0)
    }) {
        return Some("supported direction-analysis band unavailable".into());
    }
    let mut uncertainties = capture["takes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|take| finite(&take["residual_uncertainty_us"]))
        .collect::<Vec<_>>();
    uncertainties.sort_by(f64::total_cmp);
    uncertainties.reverse();
    let relative_us = uncertainties
        .first()
        .zip(uncertainties.get(1))
        .map(|(a, b)| a + b);
    if relative_us.is_none_or(|value| value <= 0.0)
        || finite(&band.unwrap()[1])
            .is_some_and(|value| value > 25_000.0 / relative_us.unwrap_or(1.0))
    {
        return Some(
            "relative timing uncertainty exceeds the direction-analysis band limit".into(),
        );
    }
    None
}

/// Renders capture verification views only after the native host confirms the
/// frozen comparison payload bindings supplied in `verification`.
pub fn capture_views_html(report: &Value, verification: &Value) -> String {
    section_fragment(capture_views_section(report, verification).0)
        .expect("capture comparisons are serialized by AutoEQ")
}

pub(crate) fn capture_views_section(report: &Value, verification: &Value) -> (Value, bool) {
    use DiagnosticBlock::{EvidenceList, Heading, MajorHeading, Paragraph, VerificationStatus};
    let section = |blocks| {
        let mut section = diagnostic_section(blocks);
        section["introduction"] = json!(DiagnosticIntroduction {
            title: "Capture acceptance diagnostics".into(),
            text: String::new(),
            style: DiagnosticSectionStyle::CaptureViews,
        });
        section
    };
    let unavailable = |reason: &str| {
        (
            section(vec![Paragraph(format!("Unavailable: {reason}"))]),
            false,
        )
    };
    if !report.is_object() {
        return unavailable("'Value' object has no attribute 'get'");
    }
    let mut complete = true;
    let mut blocks = vec![Paragraph("These plots do not establish safety, improved room damping, or listener benefit. Hashes check artifact consistency, not operator declarations or hardware authenticity.".into())];
    let status = report.get("status").filter(|value| !value.is_null());
    if let Some(status) = status {
        let status = status.as_str().unwrap_or_default();
        if !matches!(
            status,
            "accepted" | "unchanged" | "rejected" | "insufficient_evidence"
        ) {
            return unavailable("unsupported verification status");
        }
        let count = report["verified_captures"].as_u64();
        let exit_code = report["exit_code"].as_i64();
        let (Some(count), Some(exit_code)) = (count, exit_code) else {
            return unavailable("invalid verification capture count or exit code");
        };
        blocks.push(VerificationStatus {
            status: status.into(),
            count,
            exit_code,
        });
        if !report["detail"].is_null() {
            let Some(detail) = report["detail"].as_str() else {
                return unavailable("invalid verification detail");
            };
            blocks.push(Paragraph(format!("Recorded detail: {detail}")));
        }
    } else {
        blocks.push(Paragraph(
            "Recorded capture verification status unavailable in this legacy report.".into(),
        ));
    }
    let graph = report["graph_id"].as_str();
    let comparisons = report["comparisons"].as_array();
    let (Some(graph), Some(comparisons)) = (graph, comparisons) else {
        return unavailable("missing comparison identity or entries");
    };
    if graph.is_empty() || comparisons.is_empty() {
        return unavailable("missing comparison identity or entries");
    }
    if verification["graph_id"] != graph {
        return unavailable(
            "verification candidate graph does not match the saved optimization graph",
        );
    }
    let binding_rows = verification["comparisons"].as_array();
    let Some(binding_rows) = binding_rows else {
        return unavailable("capture-view payload verification is unavailable");
    };
    if binding_rows.len() != comparisons.len() {
        return unavailable(
            "capture-view payload verification does not cover each comparison exactly once",
        );
    }
    let mut t60_groups = Vec::<(String, String, Value)>::new();
    for (index, comparison) in comparisons.iter().enumerate() {
        let views = &comparison["capture_views"];
        if views.is_null() {
            complete = false;
            blocks.push(Paragraph(
                "Unavailable: legacy comparison has no capture views.".into(),
            ));
            continue;
        }
        let binding = binding_rows.get(index);
        let stored_binding = &comparison["capture_views_binding"];
        if binding.is_none_or(|binding| {
            binding["index"].as_u64() != Some(index as u64)
                || binding["verified"] != true
                || binding["source"] != comparison["source"]
                || binding["seat"] != comparison["seat"]
                || binding["payload_sha256"] != stored_binding["sha256"]
                || binding["payload_sha256"].as_str().is_none_or(str::is_empty)
        }) || stored_binding["algorithm"] != "sha256-json-typed-v1"
            || stored_binding["graph_identity"] != graph
            || views["candidate_graph_id"] != graph
            || views["source"] != comparison["source"]
            || views["seat"] != comparison["seat"]
        {
            return unavailable("capture view payload or graph/source/seat binding changed");
        }
        let Some(source) = views["source"].as_str() else {
            return unavailable("invalid capture identity or scope");
        };
        let Some(seat) = views["seat"].as_str() else {
            return unavailable("invalid capture identity or scope");
        };
        let Some(baseline) = views["baseline_graph_id"].as_str() else {
            return unavailable("invalid capture identity or scope");
        };
        let Some(scope) = views["scope"].as_str() else {
            return unavailable("invalid capture identity or scope");
        };
        let kind = views["evidence_kind"].as_str().unwrap_or_default();
        if !matches!(
            kind,
            "unavailable" | "synthetic_capture_pair" | "operator_declared_recorded_capture_pair"
        ) {
            return unavailable("unsupported capture evidence kind");
        }
        blocks.push(MajorHeading(format!("{source} / {seat}")));
        blocks.push(Paragraph(format!(
            "Matched IR evidence: {kind}; baseline {baseline}; candidate {graph}"
        )));
        blocks.push(Paragraph(scope.into()));
        if !views["ir_step"].is_null() {
            let view = &views["ir_step"];
            if view["provenance"]["graph_identity"] != graph {
                return unavailable("IR graph identity mismatch");
            }
            let Some(reference) = view["common_reference"].as_str() else {
                return unavailable("missing IR sample-zero reference");
            };
            blocks.push(Paragraph(format!(
                "Common sample-zero reference: {reference}"
            )));
            match capture_trace_figure(view, "ir", "raw sample units", "IR") {
                Ok(chart) => blocks.push(chart),
                Err(reason) => return unavailable(&reason),
            }
            match capture_trace_figure(view, "step", "raw sample units", "STEP") {
                Ok(chart) => blocks.push(chart),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["etc"].is_null() {
            let etc = &views["etc"];
            if etc["provenance"]["graph_identity"] != graph
                || etc["method"] != "hann_analytic_octave_linear_v1"
            {
                return unavailable("ETC graph identity or analysis method mismatch");
            }
            if etc["window_ms"] != json!([0.0, 40.0])
                || etc["bands"].as_array().is_none_or(|bands| bands.len() != 4)
                || etc["bands"].as_array().is_some_and(|bands| {
                    bands
                        .iter()
                        .map(|band| band["center_hz"].as_f64())
                        .collect::<Vec<_>>()
                        != [Some(500.0), Some(1000.0), Some(2000.0), Some(4000.0)]
                })
            {
                return unavailable("ETC band/window contract mismatch");
            }
            let Some(etc_scope) = etc["scope"].as_str() else {
                return unavailable("missing ETC scope");
            };
            blocks.push(Heading("Matched octave ETC".into()));
            blocks.push(Paragraph(etc_scope.into()));
            blocks.push(Paragraph(format!(
                "Analysis half-support by band (ms): {}; display floor: {} dB.",
                display_value(&etc["filter_half_support_ms"]),
                display_value(&etc["display_floor_db"]),
            )));
            for band in etc["bands"].as_array().unwrap() {
                let trace = json!({"times_ms":band["times_ms"],"pre_etc":band["pre_db"],"post_etc":band["post_db"]});
                let label = format!("ETC {} Hz", format_compact_number(&band["center_hz"]));
                match capture_trace_figure(
                    &trace,
                    "etc",
                    "dB relative to the same baseline-band peak",
                    &label,
                ) {
                    Ok(chart) => blocks.push(chart),
                    Err(reason) => return unavailable(&reason),
                }
            }
        }
        if !views["decay"].is_null() {
            match capture_decay_blocks(&views["decay"], graph) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["octave_t60"].is_null() {
            match capture_octave_t60_blocks(&views["octave_t60"]) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
            let band = &views["valid_band_hz"];
            let sample_rate = finite(&views["sample_rate_hz"]);
            let stimulus = views["stimulus_hash"].as_str();
            let settings = &views["settings"];
            if kind != "unavailable"
                && settings.is_object()
                && band.as_array().is_some_and(|values| {
                    values.len() == 2
                        && finite(&values[0]).is_some_and(|value| value > 0.0)
                        && finite(&values[1])
                            .is_some_and(|value| value > finite(&values[0]).unwrap_or(0.0))
                        && views["octave_t60"]["valid_band_hz"]
                            .as_array()
                            .is_some_and(|other| values == other)
                })
                && stimulus.is_some_and(|value| !value.is_empty())
                && sample_rate.is_some_and(|value| value > 0.0)
            {
                let key = format!(
                    "{}|{}|{}|{}|{}|{}|{}",
                    views["seat"],
                    kind,
                    views["baseline_graph_id"],
                    stimulus.unwrap_or_default(),
                    sample_rate.unwrap_or_default(),
                    serde_json::to_string(settings).unwrap_or_else(|_| "null".into()),
                    band
                );
                t60_groups.push((key, source.to_string(), views["octave_t60"].clone()));
            }
        }
        if !views["early_reflections"].is_null() {
            match capture_early_reflections_blocks(&views["early_reflections"]) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["early_late_curves"].is_null() {
            match capture_early_late_blocks(&views["early_late_curves"]) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["waterfall"].is_null() {
            match capture_waterfall_blocks(&views["waterfall"]) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["wavelet"].is_null() {
            match capture_wavelet_blocks(&views["wavelet"]) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        if !views["ambient_noise"].is_null() {
            match capture_noise_blocks(&views["ambient_noise"], graph) {
                Ok(contents) => blocks.extend(contents),
                Err(reason) => return unavailable(&reason),
            }
        }
        let unavailable_rows = views["unavailable"].as_object();
        let Some(unavailable_rows) = unavailable_rows else {
            return unavailable("'unavailable'");
        };
        let mut unavailable_items = Vec::new();
        for (key, reason) in unavailable_rows {
            let Some(reason) = reason.as_str() else {
                return unavailable("invalid capture unavailability reason");
            };
            unavailable_items.push(format!("{key} unavailable: {reason}"));
        }
        blocks.push(EvidenceList(unavailable_items));
    }
    blocks.extend(capture_room_mean_t60_blocks(&t60_groups));
    (section(blocks), complete)
}

pub(super) fn capture_trace_figure(
    view: &Value,
    prefix: &str,
    units: &str,
    title: &str,
) -> Result<DiagnosticBlock, String> {
    let times = view["times_ms"]
        .as_array()
        .ok_or("missing raw trace arrays")?;
    let before = view[format!("pre_{prefix}")]
        .as_array()
        .ok_or("missing raw trace arrays")?;
    let after = view[format!("post_{prefix}")]
        .as_array()
        .ok_or("missing raw trace arrays")?;
    if times.len() < 2
        || times.len() != before.len()
        || times.len() != after.len()
        || times.len() > 65_536
    {
        return Err("unaligned or oversized raw traces".into());
    }
    let Some(x) = finite_values(times) else {
        return Err("invalid raw trace value".into());
    };
    let Some(y0) = finite_values(before) else {
        return Err("invalid raw trace value".into());
    };
    let Some(y1) = finite_values(after) else {
        return Err("invalid raw trace value".into());
    };
    if x[0] != 0.0 || x.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("invalid common time axis".into());
    }
    let title_json = json!({"kind":"figure","figure":{
        "title":title,
        "x":{"label":"Time (ms)","scale":"linear","min":0,"max":times[times.len()-1]},
        "y":{"label":units,"scale":"linear","min":null,"max":null},
        "y2":null,
        "series":[
            {"name":"Baseline","x":x,"y":y0,"color":"#2864b4","width":2.0,"dash":"solid","visible":true,"y_axis":0},
            {"name":"Candidate","x":x,"y":y1,"color":"#c56816","width":2.0,"dash":"solid","visible":true,"y_axis":0}
        ],"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
    },"tab":null});
    Ok(DiagnosticBlock::CaptureChart(title_json))
}

pub(super) fn capture_early_reflections_blocks(
    view: &Value,
) -> Result<Vec<DiagnosticBlock>, String> {
    if view["method"] != "bandlimited_early_reflection_table_v1"
        || !numeric_array_equals(&view["band_hz"], &[1000.0, 8000.0])
        || finite(&view["threshold_dbfs"]) != Some(-15.0)
        || !["pre_direct_sample", "post_direct_sample"]
            .into_iter()
            .all(|key| view[key].as_u64().is_some())
    {
        return Err("invalid early reflection analysis contract".into());
    }
    let scope = view["scope"]
        .as_str()
        .ok_or("invalid early reflection analysis contract")?;
    let direct_reference = view["direct_reference"]
        .as_str()
        .ok_or("invalid early reflection analysis contract")?;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, Subheading, Table};
    let mut blocks = vec![
        Heading("Early reflection candidates (1–8 kHz)".into()),
        Paragraph(scope.into()),
        Paragraph(format!(
            "{direct_reference}; reflections below −15 dB relative to direct are omitted. Filtered direct samples: baseline {}, candidate {}; table times are relative to each direct peak.",
            view["pre_direct_sample"].as_u64().unwrap_or_default(),
            view["post_direct_sample"].as_u64().unwrap_or_default(),
        )),
    ];
    for (key, label, color) in [
        ("pre", "Baseline", "#2864b4"),
        ("post", "Candidate", "#c56816"),
    ] {
        let events = view[key]
            .as_array()
            .filter(|events| events.len() <= 64)
            .ok_or("invalid early reflection event list")?;
        let mut last_time = 0.0;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for event in events {
            if !event.is_object() {
                return Err("invalid early reflection event".into());
            }
            let gain = finite(&event["gain_dbfs"]).ok_or("invalid early reflection values")?;
            let time = finite(&event["time_ms"]).ok_or("invalid early reflection values")?;
            let distance =
                finite(&event["distance_cm"]).ok_or("invalid early reflection values")?;
            let first_dip =
                finite(&event["first_dip_hz"]).ok_or("invalid early reflection values")?;
            let ripple = if event["ripple_db"].is_null() {
                None
            } else {
                Some(finite(&event["ripple_db"]).ok_or("invalid early reflection values")?)
            };
            if time <= last_time
                || time > 15.0
                || gain < -15.0
                || distance <= 0.0
                || first_dip <= 0.0
                || ripple.is_some_and(|value| value < 0.0)
            {
                return Err("invalid early reflection values".into());
            }
            last_time = time;
            x.extend([time, time, time]);
            y.extend([json!(-40.0), json!(gain), Value::Null]);
        }
        blocks.push(Subheading(format!("{label} ({} candidates)", events.len())));
        if !events.is_empty() {
            let figure = json!({
                "kind":"figure","figure":{
                    "title":format!("{label}: early-reflection candidates"),
                    "x":{"label":"Time after direct peak (ms)","scale":"linear","min":0,"max":15},
                    "y":{"label":"Level relative to direct (dB)","scale":"linear","min":-40,"max":3},
                    "y2":null,
                    "series":[{"name":label,"x":x,"y":y,"color":color,"width":2.0,"dash":"solid","visible":true,"y_axis":0}],
                    "hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
                },"tab":null
            });
            blocks.push(CaptureChart(figure));
        }
        let rows = events
            .iter()
            .enumerate()
            .map(|(index, event)| {
                let ripple = finite(&event["ripple_db"])
                    .map(|value| format!("{value:.2}"))
                    .unwrap_or_else(|| "unbounded".into());
                let gain = finite(&event["gain_dbfs"]).unwrap_or_default();
                let time = finite(&event["time_ms"]).unwrap_or_default();
                let distance = finite(&event["distance_cm"]).unwrap_or_default();
                let dip = finite(&event["first_dip_hz"]).unwrap_or_default();
                vec![
                    (index + 1).to_string(),
                    format!("{gain:.2}"),
                    format!("{time:.2}"),
                    format!("{distance:.1}"),
                    format!("{dip:.1}"),
                    ripple,
                ]
            })
            .collect();
        blocks.push(Table(ReportTable {
            title: String::new(),
            note: String::new(),
            columns: [
                "Reflection",
                "Gain (dB re direct)",
                "Time (ms)",
                "Extra path (cm)",
                "First dip (Hz)",
                "Comb ripple (dB p-p)",
            ]
            .map(str::to_owned)
            .to_vec(),
            rows,
        }));
    }
    Ok(blocks)
}

pub(super) fn capture_early_late_blocks(view: &Value) -> Result<Vec<DiagnosticBlock>, String> {
    let band = view["valid_band_hz"].as_array();
    if view["method"] != "incoherent_band_energy"
        || view["reference"] != "full_peak_band"
        || view["smoothing"] != "third_octave"
        || finite(&view["split_ms"]) != Some(20.0)
        || !matches!(
            view["direct_reference"].as_str(),
            Some("broadband envelope peak" | "120 Hz lowpass envelope peak")
        )
        || band.is_none_or(|band| {
            band.len() != 2
                || finite(&band[0]).is_none_or(|value| value <= 0.0)
                || finite(&band[1]).is_none_or(|value| value <= finite(&band[0]).unwrap_or(0.0))
        })
        || view["scope"].as_str().is_none_or(str::is_empty)
    {
        return Err("invalid capture early/late analysis contract".into());
    }
    let band = band.unwrap();
    let scope = view["scope"].as_str().unwrap_or_default();
    let direct_reference = view["direct_reference"].as_str().unwrap_or_default();
    let mut common_freq: Option<Vec<f64>> = None;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, Subheading};
    let mut blocks = vec![
        Heading("Captured IR early and late energy".into()),
        Paragraph(scope.into()),
        Paragraph(format!(
            "20 ms split from {direct_reference}; full, early, and late use one peak-band reference within each capture. Baseline and candidate levels have separate references."
        )),
    ];
    for (side, label) in [("pre", "Baseline"), ("post", "Candidate")] {
        let record = &view[side];
        if record["direct_sample"].as_u64().is_none() {
            return Err("invalid capture early/late direct sample".into());
        }
        let curves = ["full", "early", "late"].map(|key| &record[key]);
        if curves.iter().any(|curve| !curve.is_object()) {
            return Err("missing capture early/late curves".into());
        }
        let frequencies = curves[0]["freq"]
            .as_array()
            .ok_or("invalid capture early/late band support")?;
        if frequencies.len() < 2 || frequencies.len() > 21 {
            return Err("invalid capture early/late band support".into());
        }
        let freq = finite_values(frequencies).ok_or("invalid capture early/late band support")?;
        if freq.iter().any(|value| *value <= 0.0)
            || freq.windows(2).any(|pair| pair[0] >= pair[1])
            || freq.iter().any(|value| {
                value / 2.0_f64.powf(1.0 / 6.0) < finite(&band[0]).unwrap_or_default() - 1e-6
                    || value * 2.0_f64.powf(1.0 / 6.0) > finite(&band[1]).unwrap_or_default() + 1e-6
            })
            || common_freq.as_ref().is_some_and(|old| old != &freq)
        {
            return Err("invalid capture early/late band support".into());
        }
        common_freq = Some(freq.clone());
        let mut levels = Vec::new();
        for curve in curves {
            if curve["freq"] != Value::Array(frequencies.clone()) {
                return Err("invalid capture early/late levels".into());
            }
            let values = curve["spl"]
                .as_array()
                .ok_or("invalid capture early/late levels")?;
            let values = finite_values(values).ok_or("invalid capture early/late levels")?;
            if values.len() != freq.len()
                || values.iter().any(|value| !(-120.01..=0.01).contains(value))
            {
                return Err("invalid capture early/late levels".into());
            }
            levels.push(values);
        }
        if levels[0]
            .iter()
            .zip(&levels[1])
            .any(|(full, early)| *full + 1e-6 < *early)
            || levels[0]
                .iter()
                .zip(&levels[2])
                .any(|(full, late)| *full + 1e-6 < *late)
        {
            return Err(
                "capture early/late full level below a part: incoherent energy sum violated".into(),
            );
        }
        blocks.push(Subheading(label.into()));
        blocks.push(Paragraph(format!(
            "Direct sample: {}.",
            record["direct_sample"].as_u64().unwrap_or_default()
        )));
        let colors = ["#202020", "#2864b4", "#c56816"];
        let names = ["Full", "Early", "Late"];
        let series = names.iter().enumerate().map(|(index, name)| json!({
            "name":name,"x":freq,"y":levels[index],"color":colors[index],"width":2.0,"dash":"solid","visible":true,"y_axis":0
        })).collect::<Vec<_>>();
        let figure = json!({"kind":"figure","figure":{
            "title":format!("{label}: early vs late energy"),
            "x":{"label":"Frequency (Hz)","scale":"log","min":null,"max":null},
            "y":{"label":"Level vs full peak band (dB)","scale":"linear","min":null,"max":null},"y2":null,
            "series":series,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
        },"tab":null});
        blocks.push(CaptureChart(figure));
        let early_late = freq
            .iter()
            .zip(&levels[1])
            .zip(&levels[2])
            .filter_map(|((frequency, early), late)| {
                (1000.0..=8000.0)
                    .contains(frequency)
                    .then_some(early - late)
            })
            .collect::<Vec<_>>();
        if freq[0] <= 1000.0 && *freq.last().unwrap_or(&0.0) >= 8000.0 && early_late.len() >= 2 {
            let ratio = early_late.iter().sum::<f64>() / early_late.len() as f64;
            if ratio.is_finite() {
                blocks.push(Paragraph(format!("1–8 kHz mean early minus late: {ratio:+.2} dB (arithmetic mean of third-octave differences).")));
            }
        } else {
            blocks.push(Paragraph(
                "1–8 kHz early/late ratio unavailable: full band support is missing.".into(),
            ));
        }
    }
    Ok(blocks)
}

pub(super) fn capture_octave_t60_blocks(view: &Value) -> Result<Vec<DiagnosticBlock>, String> {
    let centers = [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000];
    let band = view["valid_band_hz"]
        .as_array()
        .filter(|values| values.len() == 2)
        .ok_or("invalid octave T60 analysis contract")?;
    let lo = finite(&band[0]).ok_or("invalid octave T60 analysis contract")?;
    let hi = finite(&band[1]).ok_or("invalid octave T60 analysis contract")?;
    let threshold = finite(&view["min_r2"]).ok_or("invalid octave T60 analysis contract")?;
    if view["method"] != "octave_schroeder_t30_t20_v1"
        || !(0.0..=1.0).contains(&threshold)
        || threshold == 0.0
        || lo <= 0.0
        || hi <= lo
    {
        return Err("invalid octave T60 analysis contract".into());
    }
    for side in ["pre", "post"] {
        let rows = view[side]
            .as_array()
            .filter(|rows| rows.len() == centers.len())
            .ok_or("incomplete octave T60 bands")?;
        for (center, row) in centers.iter().zip(rows) {
            let valid = row["valid"]
                .as_bool()
                .ok_or("invalid octave T60 fit quality")?;
            let r2 = finite(&row["r2"]).ok_or("invalid octave T60 fit quality")?;
            let value = finite(&row["t60_s"]);
            let reason = row["reason"].as_str();
            if row["centre_hz"].as_i64() != Some(*center as i64)
                || !(0.0..=1.0).contains(&r2)
                || (valid
                    && (value.is_none_or(|value| value <= 0.0)
                        || !matches!(row["fit_range"].as_str(), Some("T20" | "T30"))
                        || r2 < threshold
                        || reason.is_none_or(|reason| !reason.is_empty())))
                || (!valid && (!row["t60_s"].is_null() || reason.is_none_or(str::is_empty)))
            {
                return Err(if valid {
                    "invalid accepted octave T60 fit"
                } else {
                    "invalid rejected octave T60 fit"
                }
                .into());
            }
        }
    }
    let scope = view["scope"]
        .as_str()
        .ok_or("invalid octave T60 analysis contract")?;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, Table};
    let mut blocks = vec![
        Heading("Capture IR octave T60 diagnostic".into()),
        Paragraph(scope.into()),
        Paragraph(format!(
            "Declared supported band: {}–{} Hz; minimum fit R²: {}. No invalid or EDT-only band is plotted; gaps are unavailable fits.",
            format_compact_number(&band[0]),
            format_compact_number(&band[1]),
            format_compact_number(&view["min_r2"]),
        )),
    ];
    let valid_values = ["pre", "post"].iter().any(|side| {
        view[*side]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["valid"] == true))
    });
    if valid_values {
        let mut series = Vec::new();
        for (side, label, color) in [
            ("pre", "Baseline", "#3089c5"),
            ("post", "Candidate", "#c56816"),
        ] {
            let rows = view[side].as_array().unwrap();
            let octave_edges = (0..centers.len())
                .map(|index| {
                    if index == 0 {
                        centers[index] as f64 / 2.0_f64.sqrt()
                    } else {
                        ((centers[index - 1] * centers[index]) as f64).sqrt()
                    }
                })
                .chain(std::iter::once(
                    centers[centers.len() - 1] as f64 * 2.0_f64.sqrt(),
                ))
                .collect::<Vec<_>>();
            let mut x = Vec::with_capacity(rows.len() * 2);
            let mut y = Vec::with_capacity(rows.len() * 2);
            for (index, row) in rows.iter().enumerate() {
                let value = if row["valid"] == true {
                    row["t60_s"].clone()
                } else {
                    Value::Null
                };
                x.extend([json!(octave_edges[index]), json!(octave_edges[index + 1])]);
                y.extend([value.clone(), value]);
            }
            series.push(json!({"name":label,"x":x,"y":y,"color":color,"width":2.0,"dash":"solid","visible":true,"y_axis":0}));
        }
        blocks.push(CaptureChart(json!({"kind":"figure","figure":{"title":"Baseline: measured octave-band T60","x":{"label":"Frequency (Hz)","scale":"log","min":20,"max":20000},"y":{"label":"T60 (s)","scale":"linear","min":0,"max":null},"y2":null,"series":series,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true},"tab":null})));
    }
    let rows = centers
        .iter()
        .enumerate()
        .map(|(index, center)| {
            let pre = &view["pre"][index];
            let post = &view["post"][index];
            let cell = |row: &Value| {
                if row["valid"] == true {
                    format!("{:.3}", finite(&row["t60_s"]).unwrap_or_default())
                } else {
                    format!("n/a: {}", row["reason"].as_str().unwrap_or_default())
                }
            };
            let fit = |row: &Value| {
                format!(
                    "{}; R²={:.3}",
                    row["fit_range"].as_str().unwrap_or("n/a"),
                    finite(&row["r2"]).unwrap_or_default(),
                )
            };
            vec![
                center.to_string(),
                cell(pre),
                cell(post),
                fit(pre),
                fit(post),
            ]
        })
        .collect();
    blocks.push(Table(ReportTable {
        title: "Per-band T30/T20 estimates from matched IR captures".into(),
        note: String::new(),
        columns: [
            "Hz",
            "Baseline T60 (s)",
            "Candidate T60 (s)",
            "Baseline fit",
            "Candidate fit",
        ]
        .map(str::to_owned)
        .to_vec(),
        rows,
    }));
    Ok(blocks)
}

pub(super) fn capture_room_mean_t60_blocks(
    groups: &[(String, String, Value)],
) -> Vec<DiagnosticBlock> {
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, Table};
    let mut blocks = Vec::new();
    let mut keys = Vec::<String>::new();
    for (key, _, _) in groups {
        if !keys.contains(key) {
            keys.push(key.clone());
        }
    }
    let centers = [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000];
    for key in keys {
        let entries = groups
            .iter()
            .filter(|(candidate, _, _)| *candidate == key)
            .collect::<Vec<_>>();
        let sources = entries
            .iter()
            .map(|(_, source, _)| source.clone())
            .collect::<std::collections::BTreeSet<_>>();
        if sources.len() < 2 || sources.len() != entries.len() {
            continue;
        }
        let mut averages = [[(None, 0usize); 9]; 2];
        for (side_index, average_side) in averages.iter_mut().enumerate() {
            let side = if side_index == 0 { "pre" } else { "post" };
            for band_index in 0..9 {
                let values = entries
                    .iter()
                    .filter_map(|(_, _, view)| {
                        let row = &view[side][band_index];
                        (row["valid"] == true)
                            .then(|| finite(&row["t60_s"]))
                            .flatten()
                    })
                    .collect::<Vec<_>>();
                if !values.is_empty() {
                    let mean = values.iter().map(|v| *v / values.len() as f64).sum::<f64>();
                    average_side[band_index] = (Some(mean), values.len());
                }
            }
        }
        let seat = key.split('|').next().unwrap_or_default();
        let kind = key.split('|').nth(1).unwrap_or_default();
        let rate = key.split('|').nth(4).unwrap_or("0");
        blocks.push(Heading(format!(
            "Capture room mean octave T60: {}",
            seat.trim_matches('"')
        )));
        blocks.push(Paragraph(format!(
            "{}; {} distinct sources with matching declared settings, {rate} Hz sample rate, and capture band ({}). Means include accepted T30/T20 fits only. Counts vary by band. This advisory average does not establish a passive-room damping change.",
            kind.trim_matches('"'), sources.len(), sources.iter().cloned().collect::<Vec<_>>().join(", "),
        )));
        if averages.iter().flatten().any(|(value, _)| value.is_some()) {
            let mut series = Vec::new();
            for (side_index, label, color) in
                [(0, "Baseline", "#2864b4"), (1, "Candidate", "#c56816")]
            {
                series.push(json!({"name":label,"x":centers,"y":averages[side_index].iter().map(|(v,_)| v.map(Value::from).unwrap_or(Value::Null)).collect::<Vec<_>>(),"color":color,"width":2.0,"dash":"solid","visible":true,"y_axis":0}));
            }
            blocks.push(CaptureChart(json!({"kind":"figure","figure":{"title":"Capture room mean octave T60","x":{"label":"Frequency (Hz)","scale":"log","min":null,"max":null},"y":{"label":"T60 (s)","scale":"linear","min":null,"max":null},"y2":null,"series":series,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true},"tab":null})));
        }
        let rows = centers
            .iter()
            .enumerate()
            .map(|(index, center)| {
                let (pre, pre_n) = averages[0][index];
                let (post, post_n) = averages[1][index];
                let pre = pre
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "n/a".into());
                let post = post
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "n/a".into());
                vec![
                    center.to_string(),
                    pre,
                    pre_n.to_string(),
                    post,
                    post_n.to_string(),
                ]
            })
            .collect();
        blocks.push(Table(ReportTable {
            title: "Accepted source fits; n is the number of contributing sources".into(),
            note: String::new(),
            columns: [
                "Hz",
                "Baseline mean (s)",
                "Baseline n",
                "Candidate mean (s)",
                "Candidate n",
            ]
            .map(str::to_owned)
            .to_vec(),
            rows,
        }));
    }
    blocks
}

pub(super) fn capture_decay_blocks(
    view: &Value,
    graph: &str,
) -> Result<Vec<DiagnosticBlock>, String> {
    if view["provenance"]["graph_identity"] != graph
        || view["method"] != "finite_window_octave_schroeder_v1"
    {
        return Err("decay graph identity or analysis method mismatch".into());
    }
    let bands = view["bands"]
        .as_array()
        .filter(|bands| !bands.is_empty())
        .ok_or("missing decay bands")?;
    let scope = view["scope"].as_str().ok_or("invalid decay scope")?;
    use DiagnosticBlock::{Heading, Paragraph};
    let mut blocks = vec![
        Heading("Matched octave decay".into()),
        Paragraph(scope.into()),
        Paragraph(format!(
            "Finite-window T20 slope extrapolation, not passive-room RT. Noise-window and fit budgets are operator declarations: {}",
            serde_json::to_string(&view["settings"]).unwrap_or_else(|_| "null".into())
        )),
    ];
    for band in bands {
        let center = finite(&band["center_hz"]).ok_or("unsupported decay octave")?;
        if ![63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0].contains(&center) {
            return Err("unsupported decay octave".into());
        }
        let trace = json!({"times_ms":band["times_ms"],"pre_decay":band["pre_db"],"post_decay":band["post_db"]});
        blocks.push(capture_trace_figure(
            &trace,
            "decay",
            "dB relative to the same baseline-band integrated energy",
            &format!(
                "Common-reference decay {} Hz",
                format_compact_number(&band["center_hz"])
            ),
        )?);
        if !band["post_normalized_db"].is_null() {
            let normalized = json!({"times_ms":band["times_ms"],"pre_decay":band["pre_normalized_db"],"post_decay":band["post_normalized_db"]});
            blocks.push(capture_trace_figure(
                &normalized,
                "decay",
                "dB relative to each capture’s own initial band energy",
                &format!("Normalized decay {} Hz", format_compact_number(&band["center_hz"])),
            )?);
        } else {
            blocks.push(Paragraph(
                "Candidate normalized decay unavailable: no nonzero energy reference.".into(),
            ));
        }
        for prefix in ["pre", "post"] {
            let fit = &band[format!("{prefix}_fit")];
            if fit.is_null() {
                let reason = band[format!("{prefix}_fit_unavailable")]
                    .as_str()
                    .unwrap_or("unspecified");
                blocks.push(Paragraph(format!("{prefix} fit unavailable: {reason}")));
            } else {
                let seconds = finite(&fit["extrapolated_60_db_seconds"])
                    .filter(|v| *v > 0.0)
                    .ok_or("invalid decay fit")?;
                let r2 = finite(&fit["r_squared"])
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or("invalid decay fit")?;
                blocks.push(Paragraph(format!("{prefix} finite-window extrapolation: {seconds:.4} s; R²={r2:.4}; fit diagnostics: {}", display_value(fit))));
            }
        }
    }
    Ok(blocks)
}

pub(super) fn capture_waterfall_blocks(view: &Value) -> Result<Vec<DiagnosticBlock>, String> {
    if view["method"] != "hann_stft_waterfall_v1"
        || view["reference"] != "each_full_grid_peak"
        || finite(&view["window_ms"]) != Some(32.0)
        || finite(&view["hop_ms"]) != Some(2.0)
        || finite(&view["post_ms"]) != Some(500.0)
    {
        return Err("invalid capture waterfall contract".into());
    }
    let band = view["valid_band_hz"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or("invalid capture waterfall contract")?;
    let lo = finite(&band[0]).ok_or("invalid capture waterfall contract")?;
    let hi = finite(&band[1]).ok_or("invalid capture waterfall contract")?;
    if lo <= 0.0 || hi <= lo {
        return Err("invalid capture waterfall contract".into());
    }
    let scope = view["scope"]
        .as_str()
        .ok_or("invalid capture waterfall scope")?;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, Subheading, Table};
    let mut blocks = vec![
        Heading("Captured IR waterfall and resonance decay".into()),
        Paragraph(scope.into()),
        Paragraph(format!(
            "Declared supported band: {}–{} Hz. Each grid is referenced to its own full-grid peak; colors and levels do not compare absolute output between captures.",
            format_compact_number(&band[0]),
            format_compact_number(&band[1]),
        )),
    ];
    for (side, label) in [("pre", "Baseline"), ("post", "Candidate")] {
        let grid = &view[side]["grid"];
        let times = grid["times_ms"]
            .as_array()
            .ok_or("invalid capture waterfall samples")?;
        let freqs = grid["freqs_hz"]
            .as_array()
            .ok_or("invalid capture waterfall samples")?;
        let rows = grid["mags_db"]
            .as_array()
            .ok_or("invalid capture waterfall samples")?;
        if times.len() < 2
            || times.len() > 100
            || freqs.len() < 2
            || freqs.len() > 64
            || rows.len() != times.len()
        {
            return Err("invalid capture waterfall samples".into());
        }
        let t = finite_values(times).ok_or("invalid capture waterfall samples")?;
        let f = finite_values(freqs).ok_or("invalid capture waterfall samples")?;
        let mut z = Vec::new();
        for row in rows {
            let values = row
                .as_array()
                .filter(|v| v.len() == f.len())
                .and_then(|v| finite_values(v))
                .ok_or("invalid capture waterfall samples")?;
            if values.iter().any(|v| !(-100.01..=0.01).contains(v)) {
                return Err("invalid capture waterfall samples".into());
            }
            z.push(row.clone());
        }
        if t.windows(2).any(|p| p[0] >= p[1])
            || f.windows(2).any(|p| p[0] >= p[1])
            || t[0] < -5.01
            || *t.last().unwrap() > 500.01
            || f.iter().any(|v| *v < lo || *v > hi)
        {
            return Err("invalid capture waterfall samples".into());
        }
        let resonances = view[side]["resonances"]
            .as_array()
            .filter(|v| v.len() <= 64)
            .ok_or("invalid capture resonance list")?;
        for r in resonances {
            let rf = finite(&r["freq_hz"]).ok_or("invalid capture resonance values")?;
            let level = finite(&r["level_db"]).ok_or("invalid capture resonance values")?;
            if rf < f[0]
                || rf > *f.last().unwrap()
                || !(-100.01..=0.01).contains(&level)
                || (!r["decay_time_s"].is_null()
                    && finite(&r["decay_time_s"]).is_none_or(|v| v <= 0.0))
            {
                return Err("invalid capture resonance values".into());
            }
        }
        let mut ranked = resonances.iter().enumerate().collect::<Vec<_>>();
        ranked.sort_by(|(_, left), (_, right)| {
            let rank = |row: &Value| {
                (
                    !row["decay_time_s"].is_null(),
                    finite(&row["decay_time_s"]).unwrap_or(0.0),
                    finite(&row["level_db"]).unwrap_or(0.0),
                )
            };
            let left = rank(left);
            let right = rank(right);
            right
                .0
                .cmp(&left.0)
                .then_with(|| right.1.total_cmp(&left.1))
                .then_with(|| right.2.total_cmp(&left.2))
        });
        let highlights = ranked
            .iter()
            .take(2)
            .filter_map(|(_, row)| {
                let frequency = finite(&row["freq_hz"])?;
                f.iter()
                    .enumerate()
                    .min_by(|(_, left), (_, right)| {
                        (*left - frequency)
                            .abs()
                            .total_cmp(&(*right - frequency).abs())
                    })
                    .map(|(index, _)| json!(index))
            })
            .collect::<Vec<_>>();
        let highlight_series = ranked.iter().take(2).map(|(_, row)| {
            let frequency = finite(&row["freq_hz"]).unwrap_or_default();
            json!({"name":format!("{frequency:.1} Hz"),"x":[],"y":[],"color":format!("#{:06x}", resonance_color(frequency)),"width":2.0,"dash":"solid","visible":true,"y_axis":0})
        }).collect::<Vec<_>>();
        let grid_figure = json!({
            "kind":"grid",
            "figure":{
                "title":"Captured IR waterfall",
                "x":{"label":"Frequency (Hz)","scale":"log","min":freqs[0],"max":if *f.last().unwrap_or(&20000.0) > 20000.0 { json!(20000) } else { freqs[freqs.len()-1].clone() }},
                "y":{"label":"Time from broadband peak (ms)","scale":"linear","min":if t[0] < -1.0 { json!(-1) } else { times[0].clone() },"max":times[times.len()-1]},
                "y2":null,"series":highlight_series,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
            },
            "grid":{"x":freqs,"y":times,"z":z,"surface":true,"zmin":-60,"zmax":0,"highlights":highlights,"colormap":"turbo","show_surface":false,"show_contours":true},
            "tab":null
        });
        blocks.push(Subheading(label.into()));
        blocks.push(CaptureChart(grid_figure));
        let rows = resonances
            .iter()
            .map(|resonance| {
                let freq = finite(&resonance["freq_hz"]).unwrap_or_default();
                let level = finite(&resonance["level_db"]).unwrap_or_default();
                let decay = finite(&resonance["decay_time_s"])
                    .map(|value| format_significant(value, 3))
                    .unwrap_or_else(|| "unavailable".into());
                vec![format_significant(freq, 3), format!("{level:.2}"), decay]
            })
            .collect();
        blocks.push(Table(ReportTable {
            title: "Detected 60 ms peaks and fitted 20–200 ms decay".into(),
            note: String::new(),
            columns: [
                "Frequency (Hz)",
                "Level (dB re own grid peak)",
                "Fitted decay (s)",
            ]
            .map(str::to_owned)
            .to_vec(),
            rows,
        }));
        if !ranked.is_empty() {
            blocks.push(Paragraph("Highlighted: up to two longest fitted decays, then strongest 60 ms peak. Curves retain the full-grid peak reference; no fitted intercept is exported, so no extrapolated fit line is invented.".into()));
            let selected = ranked.iter().take(2).map(|(_, row)| {
                let frequency = finite(&row["freq_hz"]).unwrap_or_default();
                let label = finite(&row["decay_time_s"])
                    .map(|decay| format!("{frequency:.1} Hz — T60 {decay:.3} s"))
                    .unwrap_or_else(|| format!("{frequency:.1} Hz"));
                let color = format!("#{:06x}", resonance_color(frequency));
                let index = f.iter().enumerate().min_by(|(_, left), (_, right)| {
                    (*left - frequency).abs().total_cmp(&(*right - frequency).abs())
                }).map(|(index, _)| index).unwrap_or_default();
                let values = z
                    .iter()
                    .map(|row| json!(finite(&row[index]).unwrap_or_default()))
                    .collect::<Vec<_>>();
                json!({"name":label,"x":t,"y":values,"color":color,"width":2.0,"dash":"solid","visible":true,"y_axis":0})
            }).collect::<Vec<_>>();
            let figure = json!({"kind":"figure","figure":{"title":format!("{label}: decay of highlighted resonances"),"x":{"label":"Time from broadband peak (ms)","scale":"linear","min":0,"max":500},"y":{"label":"Level relative to full grid peak (dB)","scale":"linear","min":-60,"max":0},"y2":null,"series":selected,"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true},"tab":null});
            blocks.push(CaptureChart(figure));
        }
    }
    Ok(blocks)
}

pub(super) fn capture_wavelet_blocks(view: &Value) -> Result<Vec<DiagnosticBlock>, String> {
    if view["method"] != "complex_morlet_three_cycle_v1"
        || view["reference"] != "each_full_grid_peak"
        || finite(&view["cycles"]) != Some(3.0)
        || finite(&view["freqs_per_octave"]) != Some(6.0)
        || finite(&view["hop_ms"]) != Some(1.0)
        || !numeric_array_equals(&view["display_range_db"], &[-30.0, 0.0])
    {
        return Err("invalid capture wavelet contract".into());
    }
    let band = view["valid_band_hz"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or("invalid capture wavelet contract")?;
    let lo = finite(&band[0]).ok_or("invalid capture wavelet contract")?;
    let hi = finite(&band[1]).ok_or("invalid capture wavelet contract")?;
    if lo <= 0.0 || hi <= lo {
        return Err("invalid capture wavelet contract".into());
    }
    let scope = view["scope"]
        .as_str()
        .ok_or("invalid capture wavelet scope")?;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph};
    let mut blocks = vec![
        Heading("Captured IR three-cycle wavelet".into()),
        Paragraph(scope.into()),
        Paragraph("Blue = −30 dB, red = 0 dB relative to each capture’s own full wavelet-grid peak. Colors do not compare absolute output levels.".into()),
    ];
    for (side, _label) in [("pre", "Baseline"), ("post", "Candidate")] {
        let grid = &view[side];
        let freqs = grid["freqs_hz"]
            .as_array()
            .ok_or("invalid capture wavelet samples")?;
        let times = grid["times_ms"]
            .as_array()
            .ok_or("invalid capture wavelet samples")?;
        let rows = grid["mags_db"]
            .as_array()
            .ok_or("invalid capture wavelet samples")?;
        if freqs.len() < 2
            || freqs.len() > 64
            || times.len() < 2
            || times.len() > 100
            || rows.len() != freqs.len()
        {
            return Err("invalid capture wavelet samples".into());
        }
        let f = finite_values(freqs).ok_or("invalid capture wavelet samples")?;
        let t = finite_values(times).ok_or("invalid capture wavelet samples")?;
        let mut z = Vec::new();
        for row in rows {
            let v = row
                .as_array()
                .filter(|v| v.len() == t.len())
                .and_then(|v| finite_values(v))
                .ok_or("invalid capture wavelet samples")?;
            if v.iter().any(|x| !(-30.01..=0.01).contains(x)) {
                return Err("invalid capture wavelet samples".into());
            }
            z.push(v);
        }
        if f.windows(2).any(|p| p[0] >= p[1])
            || t.windows(2).any(|p| p[0] >= p[1])
            || f.iter().any(|v| *v < lo || *v > hi)
            || t[0] < -5.01
            || *t.last().unwrap() > 500.01
        {
            return Err("invalid capture wavelet samples".into());
        }
        let early_count = t
            .iter()
            .filter(|time| **time >= -1.0 && **time <= 15.0)
            .count();
        blocks.push(Paragraph(format!("Three-cycle wavelet; first 15 ms ({early_count} exported time samples). Log-frequency x-axis, time y-axis. Colours retain the full-grid peak reference. The cyan dashed ridge marks peak energy arrival time per frequency. Display cells reflect the exported sampling; zoom cannot restore omitted samples.")));
        let time_major = (0..times.len())
            .map(|time| {
                (0..freqs.len())
                    .map(|frequency| rows[frequency][time].clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let grid_figure = json!({
            "kind":"grid",
            "figure":{
                "title":"Captured three-cycle wavelet heatmap",
                "x":{"label":"Frequency (Hz)","scale":"log","min":freqs[0],"max":freqs[freqs.len()-1]},
                "y":{"label":"Time from broadband peak (ms)","scale":"linear","min":if t[0] < -1.0 { json!(-1) } else { times[0].clone() },"max":15},
                "y2":null,"series":[],"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true
            },
            "grid":{"x":freqs,"y":times,"z":time_major,"surface":false,"zmin":-30,"zmax":0,"highlights":[]},
            "tab":null
        });
        blocks.push(CaptureChart(grid_figure));
    }
    Ok(blocks)
}

pub(super) fn capture_noise_blocks(
    view: &Value,
    graph: &str,
) -> Result<Vec<DiagnosticBlock>, String> {
    let analysis = &view["analysis"];
    if analysis["method"] != "periodic_hann_welch_pressure_v1"
        || analysis["spectrum"]["provenance"]["graph_identity"] != graph
        || !matches!(
            view["evidence_kind"].as_str(),
            Some("synthetic_noise_capture" | "operator_declared_recorded_noise_capture")
        )
    {
        return Err("noise graph, evidence kind, or analysis method mismatch".into());
    }
    let freqs = analysis["bin_freqs_hz"]
        .as_array()
        .ok_or("invalid calibrated noise PSD")?;
    let powers = analysis["pressure_psd_pa2_per_hz"]
        .as_array()
        .ok_or("invalid calibrated noise PSD")?;
    if freqs.is_empty() || freqs.len() != powers.len() || freqs.len() > 32768 {
        return Err("invalid calibrated noise PSD".into());
    }
    let x = finite_values(freqs).ok_or("invalid calibrated noise PSD")?;
    let p = finite_values(powers).ok_or("invalid calibrated noise PSD")?;
    if x.iter().any(|v| *v <= 0.0)
        || x.windows(2).any(|w| w[0] >= w[1])
        || p.iter().any(|v| *v < 0.0)
    {
        return Err("invalid calibrated noise PSD".into());
    }
    let kind = view["evidence_kind"]
        .as_str()
        .ok_or("invalid calibrated noise evidence")?;
    let conditions = view["conditions"]
        .as_str()
        .ok_or("invalid calibrated noise conditions")?;
    let scope = analysis["scope"]
        .as_str()
        .ok_or("invalid calibrated noise scope")?;
    use DiagnosticBlock::{CaptureChart, Heading, Paragraph, PreformattedDisclosure, Table};
    let mut blocks = vec![
        Heading("Calibrated ambient noise".into()),
        Paragraph(format!("{kind}; {conditions}")),
        Paragraph(scope.into()),
        Paragraph(format!(
            "Observation: {} s; bin spacing: {} Hz; Hann ENBW: {} Hz. Bin spacing is not resolving power. No self-noise subtraction.",
            display_value(&analysis["duration_seconds"]),
            display_value(&analysis["bin_spacing_hz"]),
            display_value(&analysis["window_enbw_hz"]),
        )),
        PreformattedDisclosure {
            title: "Numeric calibration and acquisition limitations".into(),
            text: serde_json::to_string_pretty(&analysis["calibration"]).unwrap_or_default(),
        },
    ];
    let levels = p
        .iter()
        .map(|v| {
            if *v > 0.0 {
                Some(10.0 * (v.log10() - (20e-6_f64.powi(2)).log10()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let positive = levels.iter().any(Option::is_some);
    if positive {
        let figure = json!({"kind":"figure","figure":{"title":"Calibrated ambient pressure PSD","x":{"label":"Frequency (Hz)","scale":"log","min":null,"max":null},"y":{"label":"dB re (20 µPa)²/Hz","scale":"linear","min":null,"max":null},"y2":null,"series":[{"name":"Pressure PSD","x":x,"y":levels,"color":"#2864b4","width":2.0,"dash":"solid","visible":true,"y_axis":0}],"hlines":[],"vlines":[],"xranges":[],"annotations":[],"legend":true},"tab":null});
        blocks.push(CaptureChart(figure));
    } else {
        blocks.push(Paragraph("No finite noise SPL: all estimated supported powers are zero. This is not proof of a noiseless room.".into()));
    }
    let spectrum = &analysis["spectrum"];
    let centers = spectrum["freqs"]
        .as_array()
        .ok_or("invalid noise octave arrays")?;
    let db = spectrum["noise_spl_db"]
        .as_array()
        .ok_or("invalid noise octave arrays")?;
    let edges = analysis["octave_edges_hz"]
        .as_array()
        .ok_or("invalid noise octave arrays")?;
    let bins = analysis["octave_bin_centers_hz"]
        .as_array()
        .ok_or("invalid noise octave arrays")?;
    if centers.len() != db.len()
        || centers.len() != edges.len()
        || centers.len() != bins.len()
        || centers.len() > 10
    {
        return Err("invalid noise octave arrays".into());
    }
    let mut rows = Vec::new();
    for i in 0..centers.len() {
        let level = finite(&db[i]).ok_or("invalid noise octave arrays")?;
        let edge = edges[i]
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or("invalid noise octave support")?;
        let extent = bins[i]
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or("invalid noise octave support")?;
        let elo = finite(&edge[0]).ok_or("invalid noise octave support")?;
        let ehi = finite(&edge[1]).ok_or("invalid noise octave support")?;
        let blo = finite(&extent[0]).ok_or("invalid noise octave support")?;
        let bhi = finite(&extent[1]).ok_or("invalid noise octave support")?;
        if finite(&centers[i]).is_none_or(|c| c <= 0.0)
            || elo <= 0.0
            || elo >= ehi
            || blo < elo
            || blo > bhi
            || bhi >= ehi
        {
            return Err("invalid noise octave support".into());
        }
        rows.push(vec![
            format_significant(finite(&centers[i]).unwrap_or_default(), 6),
            format!("{}–{}", format_significant(elo, 4), format_significant(ehi, 4)),
            format!("{}–{}", format_significant(blo, 4), format_significant(bhi, 4)),
            format_significant(level, 4),
        ]);
    }
    blocks.push(Table(ReportTable {
        title: "FFT-bin-summed nominal octave levels, unweighted dB SPL re 20 µPa; not certified octave filters".into(),
        note: String::new(),
        columns: ["Center (Hz)", "Nominal band (Hz)", "Summed bin centers (Hz)", "dB SPL"].map(str::to_owned).to_vec(),
        rows,
    }));
    if let Some(unavailable) = analysis["unavailable_bands"].as_object() {
        for (band, reason) in unavailable {
            blocks.push(Paragraph(format!(
                "Noise {band} Hz unavailable: {}",
                display_value(reason)
            )));
        }
    }
    Ok(blocks)
}
