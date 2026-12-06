
use super::effective_optimize_polarity;
use super::helpers::{
    coherence_average_gd_realisations, corrected_realisation_to_gd_input,
    gd_phase_response_for_curve, interpolate_optional_array_log,
};
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use ndarray::Array1;
use roomeq_model::Curve;

#[path = "tests/helpers.rs"]
mod helpers;

#[test]
fn missing_coherence_gates_polarity_off_in_both_gd_paths() {
    // The IIR path gates polarity inline; the FIR path (and any future path)
    // must apply the same rule through the shared helper so the
    // `missing_coherence_delay_only` advisory is honest.
    assert!(effective_optimize_polarity(true, false));
    assert!(!effective_optimize_polarity(true, true));
    assert!(!effective_optimize_polarity(false, false));
    assert!(!effective_optimize_polarity(false, true));
}

#[test]
fn interpolate_optional_array_log_preserves_flat_values() {
    let freq_in = Array1::from_vec(vec![10.0, 100.0, 1000.0]);
    let freq_out = Array1::from_vec(vec![10.0, 100.0, 1000.0]);
    let values = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let out = interpolate_optional_array_log(&freq_out, &freq_in, &values);
    assert_eq!(out.len(), 3);
    assert!((out[0] - 1.0).abs() < 1e-3);
    assert!((out[1] - 2.0).abs() < 1e-3);
    assert!((out[2] - 3.0).abs() < 1e-3);
}

#[test]
fn coherence_average_gd_realisations_uses_circular_phase_mean() {
    let make_input = |phase_deg: f64| roomeq_engine::gd_opt::ChannelMeasurementInput {
        freq: Array1::from_vec(vec![100.0]),
        spl: Array1::from_vec(vec![80.0]),
        phase: Array1::from_vec(vec![phase_deg.to_radians()]),
        coherence: Array1::from_vec(vec![1.0]),
        resolution: None,
    };
    let realisations = vec![vec![make_input(179.0)], vec![make_input(-179.0)]];

    let averaged = coherence_average_gd_realisations(&realisations).unwrap();
    assert_eq!(averaged.len(), 1);
    assert!((averaged[0].spl[0] - 80.0).abs() < 1e-12);
    assert!(
        (averaged[0].phase[0].abs() - std::f64::consts::PI).abs() < 1e-12,
        "wrapped phases should average around ±180°, got {} rad",
        averaged[0].phase[0]
    );
}

#[test]
fn gd_phase_response_for_curve_delay_only() {
    let freqs = Array1::from_vec(vec![20.0, 50.0, 100.0]);
    let response = gd_phase_response_for_curve(&freqs, 1.0, false, &[], 48000.0);
    assert_eq!(response.len(), 3);
    // Delay of 1 ms gives unit magnitude and non-zero phase at non-zero frequencies.
    for h in &response {
        assert!((h.norm() - 1.0).abs() < 1e-9);
    }
    assert!(response[1].arg().abs() > 0.0);
}

#[test]
fn gd_phase_response_for_curve_polarity_inverts_phase() {
    let freqs = Array1::from_vec(vec![100.0]);
    let response_normal = gd_phase_response_for_curve(&freqs, 0.0, false, &[], 48000.0);
    let response_inverted = gd_phase_response_for_curve(&freqs, 0.0, true, &[], 48000.0);
    assert!((response_normal[0] + response_inverted[0]).norm() < 1e-9);
}

#[test]
fn gd_phase_response_for_curve_with_allpass() {
    let freqs = Array1::from_vec(vec![80.0, 100.0, 120.0]);
    let ap = Biquad::new(BiquadFilterType::AllPass, 100.0, 48000.0, 2.0, 0.0);
    let response = gd_phase_response_for_curve(&freqs, 0.0, false, &[ap], 48000.0);
    assert_eq!(response.len(), 3);
    for h in &response {
        assert!((h.norm() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn corrected_and_averaged_gd_inputs_keep_original_resolution() {
    let raw = Curve {
        freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 200.0]),
        spl: Array1::from_elem(5, 80.0),
        phase: Some(Array1::zeros(5)),
        coherence: Some(Array1::ones(5)),
        ..Default::default()
    };
    let dense = autoeq_core::interpolate_response(&Array1::linspace(20.0, 200.0, 128), &raw);
    let first = corrected_realisation_to_gd_input(&raw, &dense, &dense).unwrap();
    assert_eq!(
        first.resolution.as_ref().unwrap().width_octaves(80.0),
        Some(2.0)
    );
    let mut second = first.clone();
    second.resolution = first
        .resolution
        .as_ref()
        .unwrap()
        .with_smoothing(vec![(20.0, 4.0), (200.0, 4.0)]);
    let averaged = coherence_average_gd_realisations(&[vec![first], vec![second]]).unwrap();
    assert_eq!(
        averaged[0].resolution.as_ref().unwrap().width_octaves(80.0),
        Some(4.0)
    );
}
