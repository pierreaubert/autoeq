//! Deterministic seeded fuzz tests for `autoeq-optim`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::PeqModel;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use autoeq_optim::constraints::{
    project_min_spacing, viol_ceiling_from_spl, viol_min_gain_from_xs, viol_spacing_from_xs,
};
use autoeq_optim::loss::{
    AsymmetricLossConfig, CrossoverType, DriverMeasurement, DriversLossData, LossType,
    compute_drivers_combined_response, flat_loss, flat_loss_asymmetric, weighted_mse_asymmetric,
};
use autoeq_optim::optim::compute::{
    compute_detailed_fitness, compute_fitness_penalties_ref,
    compute_sorted_freqs_and_adjacent_octave_spacings,
};
use autoeq_optim::optim::fir_admm::{
    FirAdmmConfig, fastl_zwicker_backward_mask_amp, solve_fir_admm,
};
use autoeq_optim::optim::registry;
use autoeq_optim::optim::{ObjectiveData, ObjectiveDataBuilder};
use ndarray::Array1;
use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x0971_F005_0000_0003);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adv_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..14) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => f64::INFINITY,
        4 => f64::NEG_INFINITY,
        5 => f64::MIN_POSITIVE,
        6 => 1e308,
        7 => -1e308,
        8 => rng.random_range(-50.0..50.0),
        9 => rng.random_range(1.0..5.0),
        _ => rng.random_range(-10.0..10.0),
    }
}

fn adv_vec(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<f64> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| adv_f64(rng)).collect()
}

#[test]
fn fuzz_losses_and_constraints_no_panic() {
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
        let n = rng.random_range(0..=32);
        let freqs = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let err = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let _ = flat_loss(&freqs, &err, adv_f64(&mut rng), adv_f64(&mut rng));
        let cfg = AsymmetricLossConfig {
            peak_weight: adv_f64(&mut rng),
            dip_weight: adv_f64(&mut rng),
            ..Default::default()
        };
        let _ = flat_loss_asymmetric(&freqs, &err, adv_f64(&mut rng), adv_f64(&mut rng), None);
        let _ = weighted_mse_asymmetric(
            &freqs,
            &err,
            adv_f64(&mut rng),
            adv_f64(&mut rng),
            &cfg,
            None,
        );

        let model = models[rng.random_range(0..models.len())];
        let mut xs = adv_vec(&mut rng, 20);
        if matches!(model, PeqModel::Free | PeqModel::FreePkFree) {
            for chunk in xs.as_chunks_mut::<4>().0 {
                chunk[0] = rng.random_range(0.0..11.99);
            }
        }
        let _ = viol_ceiling_from_spl(&err, adv_f64(&mut rng), model);
        let _ = viol_min_gain_from_xs(&xs, model, adv_f64(&mut rng));
        let _ = viol_spacing_from_xs(&xs, model, adv_f64(&mut rng));
        let _ = compute_sorted_freqs_and_adjacent_octave_spacings(&xs, model);

        let lo = vec![1.0; xs.len()];
        let hi = vec![4.5; xs.len()];
        let _ = project_min_spacing(&xs, &lo, &hi, model, adv_f64(&mut rng));
    }
}

#[test]
fn fuzz_objective_evaluation_and_drivers_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let freqs = create_log_frequency_grid(32, 20.0, 20_000.0);
    let target = Array1::zeros(32);
    let dev = Array1::from_elem(32, 3.0);
    let obj: ObjectiveData = ObjectiveDataBuilder::new(
        freqs.clone(),
        target,
        dev,
        48_000.0,
        PeqModel::Pk,
        LossType::SpeakerFlat,
    )
    .build()
    .expect("valid ObjectiveData");

    for _ in 0..iters {
        let x = adv_vec(&mut rng, 18);
        let _ = compute_fitness_penalties_ref(&x, &obj);
        let _ = compute_detailed_fitness(&x, &obj);
    }

    let d1 = DriverMeasurement::new(freqs.clone(), Array1::from_elem(32, 85.0), None);
    let d2 = DriverMeasurement::new(freqs, Array1::from_elem(32, 85.0), None);
    let drivers = DriversLossData::new(vec![d1, d2], CrossoverType::LinkwitzRiley4);
    for _ in 0..iters {
        let gains = [adv_f64(&mut rng), adv_f64(&mut rng)];
        let xovers = [adv_f64(&mut rng)];
        let _ = compute_drivers_combined_response(&drivers, &gains, &xovers, None, 48_000.0);
    }
}

#[test]
fn fuzz_fir_admm_and_registry_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let _ = fastl_zwicker_backward_mask_amp(adv_f64(&mut rng));
        let n_bins = rng.random_range(0..=33);
        let target: Vec<Complex64> = (0..n_bins)
            .map(|_| Complex64::new(adv_f64(&mut rng), adv_f64(&mut rng)))
            .collect();
        let weights: Vec<f64> = (0..n_bins).map(|_| adv_f64(&mut rng)).collect();
        let max_mag: Vec<f64> = (0..n_bins).map(|_| adv_f64(&mut rng)).collect();
        let cfg = FirAdmmConfig {
            num_taps: rng.random_range(0..=32),
            main_tap_index: rng.random_range(0..=32),
            sample_rate: 48_000.0,
            rho: adv_f64(&mut rng),
            energy_reg: adv_f64(&mut rng),
            max_iter: 4,
        };
        let _ = solve_fir_admm(&target, &weights, &max_mag, &cfg);

        let name_len = rng.random_range(0..=32);
        let name: String = (0..name_len)
            .map(|_| (rng.random_range(32_u8..127_u8)) as char)
            .collect();
        let _ = registry::resolve(&name);
    }
}
