//! Time per objective evaluation for flat vs score losses.
//!
//! Run with: `cargo run --release -p autoeq-objective --example score_path_timing`

use autoeq_core::PeqModel;
use autoeq_objective::optim::{ObjectiveDataBuilder, compute_fitness_penalties_ref};
use autoeq_optim_types::LossType;
use ndarray::Array1;
use std::time::Instant;

fn build(loss: LossType) -> autoeq_objective::optim::ObjectiveData {
    let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 512);
    let n = freqs.len();
    let target = Array1::from_elem(n, 85.0);
    let deviation = freqs.mapv(|f| (f.log10() * 3.0).sin() * 4.0);
    let mut builder =
        ObjectiveDataBuilder::new(freqs, target, deviation, 48_000.0, PeqModel::Pk, loss)
            .min_spacing_oct(0.5)
            .max_db(12.0)
            .min_db(0.0)
            .freq_range(20.0, 20_000.0)
            .smoothing(false, 0);
    if loss == LossType::HeadphoneScore {
        builder = builder.headphone_score_data(autoeq_objective::HeadphoneLossData::new(false, 0));
    }
    builder.build().expect("valid objective")
}

fn main() {
    let x = [500.0_f64.log10(), 1.0, 3.0, 2000.0_f64.log10(), 1.4, -2.0];
    for loss in [LossType::SpeakerFlat, LossType::HeadphoneScore] {
        let data = build(loss);
        let iterations = 20_000;
        // Warm up prepared kernels/caches.
        let _ = compute_fitness_penalties_ref(&x, &data);
        let start = Instant::now();
        let mut total = 0.0;
        for _ in 0..iterations {
            total += compute_fitness_penalties_ref(&x, &data);
        }
        let elapsed = start.elapsed();
        println!(
            "{loss:?}: {:.1} ns/eval over {iterations} evaluations (checksum {total:.3})",
            elapsed.as_nanos() as f64 / iterations as f64
        );
    }
}
