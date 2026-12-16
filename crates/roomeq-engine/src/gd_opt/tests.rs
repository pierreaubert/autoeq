use super::compute::compute_sum_gd;
use super::compute::compute_sum_gd_rms;
use super::gd_opt_config::GdOptConfig;
use super::gd_opt_config::param_count;
use super::helpers::derive_band;
use super::optimize::optimize_group_delay;
use super::types::ChannelMeasurementInput;
use ndarray::Array1;
use std::f64::consts::PI;

mod helpers;
mod make;

use helpers::log_freq_grid;
use make::make_delayed_channel;

#[test]
fn test_derive_band() {
    let (lo, hi) = derive_band(20.0, 80.0);
    assert!((lo - 20.0).abs() < 1e-10);
    assert!((hi - 160.0).abs() < 1e-10);

    let (lo2, hi2) = derive_band(30.0, 80.0);
    assert!((lo2 - 30.0).abs() < 1e-10); // max(30, 80*0.25=20) = 30
    assert!((hi2 - 160.0).abs() < 1e-10);
}

#[test]
fn test_two_channel_delay_recovery() {
    // Synthetic test: two channels with known delays (2 ms and 4 ms).
    // Wide band [20, 5000] Hz forces the optimiser to align tightly:
    // for GD to be flat across this band, the first comb-filter null
    // (at 1/(2Δτ)) must be above 5000 Hz, i.e. Δτ < 0.1 ms.
    let freq = log_freq_grid(20.0, 5000.0, 500);

    let ch0 = make_delayed_channel(&freq, 2.0, 0.98);
    let ch1 = make_delayed_channel(&freq, 4.0, 0.98);

    let channels = vec![ch0, ch1];
    let band = (20.0, 5000.0);

    let config = GdOptConfig {
        sample_rate: 48000.0,
        max_delay_ms: 10.0,
        ap_per_channel: 0, // no AP filters for this test
        optimize_polarity: false,
        max_iter: 5000,
        popsize: 30,
        tol: 1e-12,
        seed: Some(42),
        ..Default::default()
    };

    let result = optimize_group_delay(&channels, band, &config).unwrap();

    // The optimiser should align the channels by finding delays that
    // equalise their contribution. The relative delay difference should
    // be recovered: |τ0 - τ1| ≈ 2 ms (or the complement within max_delay).
    let d0 = result.per_channel[0].delay_ms;
    let d1 = result.per_channel[1].delay_ms;

    // After optimisation, the effective delays should be equal:
    // Original: ch0 has 2ms, ch1 has 4ms → difference = 2ms.
    // Optimiser adds ~2ms to ch0 (d0 ≈ 2ms, d1 ≈ 0ms).
    let effective_delay_0 = 2.0 + d0;
    let effective_delay_1 = 4.0 + d1;
    let residual_diff = (effective_delay_0 - effective_delay_1).abs();

    assert!(
        residual_diff < 0.1,
        "Delay recovery failed: residual difference = {:.3} ms (expected < 0.1 ms). \
             d0={:.3}, d1={:.3}, effective: {:.3} vs {:.3}",
        residual_diff,
        d0,
        d1,
        effective_delay_0,
        effective_delay_1,
    );

    // Improvement should be >= 6 dB
    assert!(
        result.improvement_db >= 6.0,
        "Improvement too low: {:.1} dB (expected >= 6.0 dB). \
             pre_rms={:.3} ms, post_rms={:.3} ms",
        result.improvement_db,
        result.sum_gd_pre_rms_ms,
        result.sum_gd_post_rms_ms,
    );
}

#[test]
fn test_band_derivation_respects_min_freq() {
    // When min_freq > crossover*0.25, band_lo should be min_freq
    let (lo, _) = derive_band(50.0, 100.0);
    assert!((lo - 50.0).abs() < 1e-10);

    // When min_freq < crossover*0.25, band_lo should be crossover*0.25
    let (lo2, _) = derive_band(10.0, 100.0);
    assert!((lo2 - 25.0).abs() < 1e-10);
}

#[test]
fn test_coherence_weighting() {
    // Two channels with same delay mismatch but different coherence.
    // Low-coherence bins should contribute less to the loss.
    let freq = log_freq_grid(20.0, 300.0, 100);

    // Channel 0: flat, no delay
    let ch0 = make_delayed_channel(&freq, 0.0, 0.95);

    // Channel 1: 10ms delay, but with low coherence in the first half
    let n = freq.len();
    let spl = Array1::zeros(n);
    let delay_s = 10.0e-3;
    let phase = freq.mapv(|f| -2.0 * PI * f * delay_s);
    let mut coherence = Array1::from_elem(n, 0.95);
    // Set low coherence for first half of band
    for i in 0..n / 2 {
        coherence[i] = 0.1;
    }
    let ch1 = ChannelMeasurementInput {
        freq: freq.clone(),
        spl,
        phase,
        coherence,
        resolution: None,
    };

    let channels = vec![ch0, ch1];
    let band_indices: Vec<usize> = (0..n).collect();

    // Compute loss with coherence weighting
    let identity = vec![0.0; param_count(2, &GdOptConfig::default())];
    let rms = compute_sum_gd_rms(&channels, &identity, &band_indices, &GdOptConfig::default());

    // RMS should be non-zero (there's a delay mismatch)
    assert!(rms > 0.0, "RMS should be non-zero with delay mismatch");

    // Now make all coherence high and verify RMS is larger
    // (low coherence was suppressing contribution from misaligned bins)
    let ch1_high_coh = make_delayed_channel(&freq, 10.0, 0.95);
    let channels_high_coh = vec![make_delayed_channel(&freq, 0.0, 0.95), ch1_high_coh];
    let rms_high = compute_sum_gd_rms(
        &channels_high_coh,
        &identity,
        &band_indices,
        &GdOptConfig::default(),
    );

    assert!(
        rms_high > rms,
        "High-coherence RMS ({:.3}) should exceed low-coherence RMS ({:.3})",
        rms_high,
        rms,
    );
}

#[test]
fn test_sum_gd_last_band_bin_uses_in_band_backward_difference() {
    let freq = Array1::from_vec(vec![20.0, 30.0, 40.0, 1000.0]);
    let channel = ChannelMeasurementInput {
        freq,
        spl: Array1::zeros(4),
        phase: Array1::from_vec(vec![0.0, -0.1, -0.2, -10.0]),
        coherence: Array1::from_elem(4, 0.95),
        resolution: None,
    };
    let channels = vec![channel];
    let band_indices = vec![0, 1, 2];
    let identity = vec![0.0; param_count(1, &GdOptConfig::default())];

    let gd = compute_sum_gd(&channels, &identity, &band_indices, &GdOptConfig::default());

    assert_eq!(gd.len(), band_indices.len());
    assert!(
        (gd[2] - gd[1]).abs() < 1e-9,
        "last in-band GD should use backward difference; got {:?}",
        gd
    );
}

