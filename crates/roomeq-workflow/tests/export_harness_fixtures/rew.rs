//! Generate actual filter sheets and native coefficients for the REW consumer test.

// Rust guideline compliant 2026-10-09
use super::{serial_filter_cases, serial_filter_graph};
use roomeq_workflow::export_formats::{ExportFormat, render_dsp_graph};
use serde_json::{Value, json};

#[test]
fn emit_rew_generic_filter_sheets() {
    let (dir, _temp) = super::fixture_dir();
    let cases = serial_filter_cases();
    let mut rendered = Vec::new();
    for rate in [44_100, 48_000, 96_000] {
        for (id, graph) in &cases {
            let sheet = render_dsp_graph(graph, ExportFormat::Rew, f64::from(rate)).unwrap();
            let coefficients =
                render_dsp_graph(graph, ExportFormat::BiquadCoefficients, f64::from(rate)).unwrap();
            rendered.push(json!({
                "id": id, "rate": rate, "sheet": sheet,
                "coefficients": serde_json::from_str::<Value>(&coefficients).unwrap(),
            }));
        }
    }
    std::fs::write(
        dir.join("rew-generic.json"),
        serde_json::to_vec_pretty(&rendered).unwrap(),
    )
    .unwrap();
}

#[test]
fn rew_reopened_preset_reproduces_the_stock_gui_impulse() {
    let reference: Value = serde_json::from_str(include_str!("rew_generic_48k.json")).unwrap();
    let rate = reference["rate_hz"].as_f64().unwrap();
    let (_, graph) = serial_filter_cases()
        .into_iter()
        .find(|(id, _)| *id == "three-filters-and-preamp")
        .unwrap();
    let sheet = render_dsp_graph(&graph, ExportFormat::Rew, rate).unwrap();
    assert!(
        sheet.split_whitespace().eq(reference["input_sheet"]
            .as_str()
            .unwrap()
            .split_whitespace())
    );

    // REW's filter impulse excludes the separate preamp printed on the sheet.
    let expected: [f64; 8] =
        serde_json::from_value(reference["first_eight_float32"].clone()).unwrap();
    let mut impulse = [0.0_f64; 8];
    impulse[0] = 1.0;
    let filters = &graph.channels["left"].plugins[1].parameters["filters"];
    for f in filters.as_array().unwrap() {
        let filter_type = roomeq_workflow::export_formats::parse_biquad_filter_type(
            f["filter_type"].as_str().unwrap(),
        )
        .unwrap();
        // REW's fixed Generic LS/HS shelves use S = 1 (Q = 1/sqrt(2)).
        let q = match filter_type {
            math_audio_iir_fir::BiquadFilterType::Lowshelf
            | math_audio_iir_fir::BiquadFilterType::Highshelf => std::f64::consts::FRAC_1_SQRT_2,
            _ => f["q"].as_f64().unwrap(),
        };
        let mut filter = math_audio_iir_fir::Biquad::new(
            filter_type,
            f["freq"].as_f64().unwrap(),
            rate,
            q,
            f["db_gain"].as_f64().unwrap(),
        );
        filter.process_block(&mut impulse);
    }
    for (i, (native, observed)) in impulse.into_iter().zip(expected).enumerate() {
        assert!(
            (native - observed).abs() < f64::from(f32::EPSILON),
            "sample {i}: native {native}, REW {observed}"
        );
    }
}

#[test]
fn rew_refuses_an_unavailable_slot_or_frequency_before_export() {
    let filter = json!({"filter_type":"peak", "freq":1000.0, "db_gain":-3.0, "q":1.0});
    let last_slot = serial_filter_graph(&vec![filter.clone(); 22], 0.0);
    let full = render_dsp_graph(&last_slot, ExportFormat::Rew, 48_000.0).unwrap();
    assert!(full.lines().last().unwrap().starts_with("Filter 22: ON PK"));
    let overflow = serial_filter_graph(&vec![filter; 23], 0.0);
    let refusal = render_dsp_graph(&overflow, ExportFormat::Rew, 48_000.0).unwrap_err();
    assert!(refusal.to_string().contains("requires 23"));
    let refusal = render_dsp_graph(&last_slot, ExportFormat::Rew, 2000.0).unwrap_err();
    assert!(refusal.to_string().contains("below Nyquist"), "{refusal}");
}
