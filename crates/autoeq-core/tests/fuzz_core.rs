//! Deterministic seeded fuzz tests for `autoeq-core`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::auditory_frequency::{
    erb_rate, erb_rate_cell_widths, erb_rate_weighted_percentile, erb_rate_weighted_rms,
    try_erb_rate_cell_widths,
};
use autoeq_core::curve_transforms::{
    interpolate_log_space, interpolate_log_space_hold_edges, mean_over_log_frequency,
    normalize_response, regression_slope_per_octave_in_range, smooth_gaussian,
    smooth_one_over_n_octave,
};
use autoeq_core::erb_roex::{erb_hz, freq_from_erb_rate, smooth_erb_power_curve};
use autoeq_core::evidence::EvidenceEnvelope;
use autoeq_core::fir_response::fir_response_at;
use autoeq_core::iso226::{iso226_hearing_threshold_db, iso226_spl_for_phon};
use autoeq_core::measurement_quality::assess_measurement_quality;
use autoeq_core::phase_utils::{
    compute_excess_phase, estimate_delay_from_excess_phase, reconstruct_minimum_phase,
    unwrap_phase_degrees,
};
use autoeq_core::response::{
    try_apply_complex_response, try_compute_fir_complex_response, try_compute_peq_complex_response,
};
use autoeq_core::serialized_plugins::PluginConfigWrapper;
use autoeq_core::x2peq::{peq2x, try_x2spl, x2peq};
use autoeq_core::{Curve, PeqModel};
use ndarray::Array1;
use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xC0AE_F005_0000_0001);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adversarial_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..16) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => f64::INFINITY,
        4 => f64::NEG_INFINITY,
        5 => f64::MIN_POSITIVE,
        6 => -f64::MIN_POSITIVE,
        7 => 1e-308,
        8 => 1e308,
        9 => -1e308,
        10 => rng.random_range(-1000.0..1000.0),
        11 => rng.random_range(0.001..100_000.0),
        12 => -rng.random_range(0.001..1000.0),
        13 => 20.0,
        14 => 20_000.0,
        _ => rng.random_range(-20.0..20.0),
    }
}

fn adversarial_vec(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<f64> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| adversarial_f64(rng)).collect()
}

fn adversarial_curve(rng: &mut ChaCha8Rng, max_len: usize) -> Curve {
    let len = rng.random_range(0..=max_len);
    let mut freq: Vec<f64> = (0..len).map(|_| adversarial_f64(rng)).collect();
    if rng.random_bool(0.5) {
        // Half the time use sorted positive frequencies with adversarial SPL
        freq = (0..len)
            .map(|i| 10.0 + (i as f64) * rng.random_range(1.0..200.0))
            .collect();
    }
    let spl: Vec<f64> = (0..len).map(|_| adversarial_f64(rng)).collect();
    let phase = if rng.random_bool(0.5) {
        Some(Array1::from_vec(
            (0..len).map(|_| adversarial_f64(rng)).collect(),
        ))
    } else {
        None
    };
    Curve {
        freq: Array1::from_vec(freq),
        spl: Array1::from_vec(spl),
        phase,
        ..Default::default()
    }
}

fn random_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_curve_transforms_and_smoothing_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let curve = adversarial_curve(&mut rng, 40);
        let out_grid = Array1::from_vec(adversarial_vec(&mut rng, 24));

        // interpolate_log_space requires sorted finite positive input frequencies
        let is_sorted_pos = curve.freq.iter().all(|v| v.is_finite() && *v > 0.0)
            && curve
                .freq
                .as_slice()
                .is_some_and(|s| s.windows(2).all(|w| w[1] > w[0]));
        if is_sorted_pos && curve.freq.len() >= 2 {
            let _ = interpolate_log_space(&out_grid, &curve);
            let _ = interpolate_log_space_hold_edges(&out_grid, &curve);
        }
        let _ = normalize_response(&curve, adversarial_f64(&mut rng), adversarial_f64(&mut rng));
        let _ = smooth_one_over_n_octave(&curve, rng.random_range(0..=24));
        let _ = smooth_gaussian(&curve.spl, adversarial_f64(&mut rng));
        let _ = smooth_erb_power_curve(&curve, 1.0);
        let _ = mean_over_log_frequency(
            &curve.freq,
            &curve.spl,
            adversarial_f64(&mut rng),
            adversarial_f64(&mut rng),
        );
        let _ = regression_slope_per_octave_in_range(
            &curve.freq,
            &curve.spl,
            adversarial_f64(&mut rng),
            adversarial_f64(&mut rng),
        );
        let _ = assess_measurement_quality(&curve);
    }
}

#[test]
fn fuzz_peq_fir_and_response_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let models = [
        PeqModel::Pk,
        PeqModel::HpPk,
        PeqModel::HpPkLp,
        PeqModel::LsPk,
        PeqModel::LsPkHs,
        PeqModel::FreePkFree,
        PeqModel::Free,
    ];
    for _ in 0..iters {
        let model = models[rng.random_range(0..models.len())];
        let x = adversarial_vec(&mut rng, 24);
        let freqs = Array1::from_vec(adversarial_vec(&mut rng, 20));
        let srate = adversarial_f64(&mut rng);

        // Unrestricted adversarial vector into fallible try_x2spl
        if let Ok(spl) = try_x2spl(&freqs, &x, srate, model) {
            assert_eq!(spl.len(), freqs.len());
        }

        // Valid topology slots for x2peq / peq2x, adversarial freq/Q/gain
        if srate.is_finite() && srate > 100.0 && srate < 1e7 {
            let mut x_topo = x.clone();
            if matches!(model, PeqModel::Free | PeqModel::FreePkFree) {
                for chunk in x_topo.as_chunks_mut::<4>().0 {
                    chunk[0] = rng.random_range(0.0..11.99);
                }
            }
            let peq = x2peq(&x_topo, srate, model);
            let _ = peq2x(&peq, model);
            let biquads: Vec<_> = peq.iter().map(|(_, b)| b.clone()).collect();
            let _ = try_compute_peq_complex_response(&biquads, &freqs, srate);
        }

        let taps = adversarial_vec(&mut rng, 32);
        let _ = fir_response_at(&taps, adversarial_f64(&mut rng), srate);
        let _ = try_compute_fir_complex_response(&taps, &freqs, srate);

        let curve = adversarial_curve(&mut rng, 16);
        let resp: Vec<Complex64> = (0..rng.random_range(0..=16))
            .map(|_| Complex64::new(adversarial_f64(&mut rng), adversarial_f64(&mut rng)))
            .collect();
        let _ = try_apply_complex_response(&curve, &resp);
    }
}

#[test]
fn fuzz_phase_erb_iso226_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let f = adversarial_f64(&mut rng);
        let p = adversarial_f64(&mut rng);
        let _ = erb_rate(f);
        let _ = erb_hz(f);
        let _ = freq_from_erb_rate(f);
        let _ = iso226_hearing_threshold_db(f);
        let _ = iso226_spl_for_phon(f, p);

        let curve = adversarial_curve(&mut rng, 32);
        let _ = try_erb_rate_cell_widths(&curve.freq);
        if curve.freq.len() >= 2
            && curve.freq.iter().all(|v| v.is_finite() && *v > 0.0)
            && curve
                .freq
                .as_slice()
                .is_some_and(|s| s.windows(2).all(|w| w[1] > w[0]))
        {
            let _ = erb_rate_cell_widths(&curve.freq);
            let _ = erb_rate_weighted_rms(&curve.freq, curve.spl.as_slice().unwrap_or(&[]));
            let _ =
                erb_rate_weighted_percentile(&curve.freq, curve.spl.as_slice().unwrap_or(&[]), p);
        }

        let min_p = reconstruct_minimum_phase(&curve.freq, &curve.spl);
        let phase = curve
            .phase
            .unwrap_or_else(|| Array1::zeros(curve.freq.len()));
        let unwrapped = unwrap_phase_degrees(&phase);
        if unwrapped.len() == min_p.len() {
            let excess = compute_excess_phase(&unwrapped, &min_p);
            let _ = estimate_delay_from_excess_phase(&curve.freq, &excess);
        }
    }
}

#[test]
fn fuzz_serialized_dsp_chain_json_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let bytes = random_bytes(&mut rng, 512);
        let _ = serde_json::from_slice::<PluginConfigWrapper>(&bytes);
        let _ = serde_json::from_slice::<EvidenceEnvelope>(&bytes);
        let _ = serde_json::from_slice::<Curve>(&bytes);
    }
}
