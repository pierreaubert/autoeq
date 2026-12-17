//! RME ADI-2 DAC RoomEQ engine bridge and joint stereo Bass/Treble fitting.

pub use autoeq_optim::optim::rme_adi2::{
    adi2_dac_bass_treble_profile, adi2_dac_profile_5band, adi2_dac_profile_7band,
    adi2_max_positive_gain_db, adi2_state_from_mono_biquads, adi2_state_from_stereo_biquads,
    adi2_state_to_biquads,
};

use autoeq_core::Curve;
use autoeq_core::iir::{Biquad, BiquadFilterType, peq_spl};
use autoeq_optim::loss::{flat_loss, flat_loss_asymmetric};
use ndarray::Array1;
use roomeq_model::OptimizerConfig;

/// Apply a list of biquad filters to a frequency-response curve (adding their dB transfer).
pub fn apply_biquads_to_curve(curve: &Curve, filters: &[Biquad], sample_rate: f64) -> Curve {
    if filters.is_empty() {
        return curve.clone();
    }
    let weighted: Vec<(f64, Biquad)> = filters.iter().map(|b| (1.0, b.clone())).collect();
    let delta = peq_spl(&curve.freq, &weighted);
    let _ = sample_rate;
    Curve {
        freq: curve.freq.clone(),
        spl: &curve.spl + &delta,
        phase: curve.phase.clone(),
        ..Default::default()
    }
}

fn eval_stereo_bt_loss(
    left_target_residual: &Curve,
    right_target_residual: &Curve,
    bass: &Biquad,
    treble: &Biquad,
    min_freq: f64,
    max_freq: f64,
    asymmetric: bool,
) -> f64 {
    let weighted = vec![(1.0, bass.clone()), (1.0, treble.clone())];
    let bt_l = peq_spl(&left_target_residual.freq, &weighted);
    let bt_r = peq_spl(&right_target_residual.freq, &weighted);
    let err_l: Array1<f64> = &left_target_residual.spl + &bt_l;
    let err_r: Array1<f64> = &right_target_residual.spl + &bt_r;
    if asymmetric {
        0.5 * (flat_loss_asymmetric(&left_target_residual.freq, &err_l, min_freq, max_freq, None)
            + flat_loss_asymmetric(&right_target_residual.freq, &err_r, min_freq, max_freq, None))
    } else {
        0.5 * (flat_loss(&left_target_residual.freq, &err_l, min_freq, max_freq)
            + flat_loss(&right_target_residual.freq, &err_r, min_freq, max_freq))
    }
}

/// Fit the RME ADI-2 DAC shared stereo Bass (`20..=150 Hz`, `Q 0.5..=1.5`) and
/// Treble (`3000..=10000 Hz`, `Q 0.5..=1.5`) shelves jointly across `left` and
/// `right` deviation curves (measured minus target, centered around 0 dB).
///
/// Uses exact discrete coordinate descent over the ADI-2 wire grid (`0.5 dB` gain,
/// `0.1` Q, `1 Hz` Bass / `10 Hz` Treble frequency steps), making it deterministic,
/// fast, and guaranteed wire-exact.
pub fn fit_shared_stereo_bass_treble(
    left_deviation: &Curve,
    right_deviation: &Curve,
    config: &OptimizerConfig,
    sample_rate: f64,
    initial: Option<(Biquad, Biquad)>,
) -> Vec<Biquad> {
    let min_freq = config.min_freq.max(20.0);
    let max_freq = config.max_freq.min(20_000.0);
    let min_half_db = (config.min_db.max(-12.0) * 2.0).ceil() as i32;
    let max_half_db = (config.max_db.min(12.0) * 2.0).floor() as i32;
    let min_q_t = (config.min_q.max(0.5) * 10.0).ceil() as i32;
    let max_q_t = (config.max_q.min(1.5) * 10.0).floor().max(min_q_t as f64) as i32;

    let (mut bass_f, mut bass_q, mut bass_g) = match &initial {
        Some((b, _)) => (
            (b.freq.round() as i32).clamp(20, 150),
            ((b.q * 10.0).round() as i32).clamp(min_q_t, max_q_t),
            ((b.db_gain * 2.0).round() as i32).clamp(min_half_db, max_half_db),
        ),
        None => (85, 7.clamp(min_q_t, max_q_t), 0.clamp(min_half_db, max_half_db)),
    };
    let (mut treb_f, mut treb_q, mut treb_g) = match &initial {
        Some((_, t)) => (
            (((t.freq / 10.0).round() as i32) * 10).clamp(3_000, 10_000),
            ((t.q * 10.0).round() as i32).clamp(min_q_t, max_q_t),
            ((t.db_gain * 2.0).round() as i32).clamp(min_half_db, max_half_db),
        ),
        None => (
            6_500,
            7.clamp(min_q_t, max_q_t),
            0.clamp(min_half_db, max_half_db),
        ),
    };

    let mk_bass = |f: i32, q: i32, g: i32| {
        Biquad::new(
            BiquadFilterType::Lowshelf,
            f64::from(f),
            sample_rate,
            f64::from(q) * 0.1,
            f64::from(g) * 0.5,
        )
    };
    let mk_treb = |f: i32, q: i32, g: i32| {
        Biquad::new(
            BiquadFilterType::Highshelf,
            f64::from(f),
            sample_rate,
            f64::from(q) * 0.1,
            f64::from(g) * 0.5,
        )
    };

    let asym = config.asymmetric_loss;
    let mut best_loss = eval_stereo_bt_loss(
        left_deviation,
        right_deviation,
        &mk_bass(bass_f, bass_q, bass_g),
        &mk_treb(treb_f, treb_q, treb_g),
        min_freq,
        max_freq,
        asym,
    );

    // Coarse-to-fine discrete coordinate descent over Bass & Treble parameters.
    let bass_f_steps: &[i32] = &[20, 10, 5, 2, 1];
    let treb_f_steps: &[i32] = &[1_000, 500, 200, 50, 10];
    let g_steps: &[i32] = &[4, 2, 1];
    let q_steps: &[i32] = &[2, 1];

    for _sweep in 0..4 {
        let mut improved = false;

        // Optimize Bass gain, freq, Q
        for &step in g_steps {
            loop {
                let mut moved = false;
                for dir in [-1, 1] {
                    let cand = (bass_g + dir * step).clamp(min_half_db, max_half_db);
                    if cand == bass_g {
                        continue;
                    }
                    let loss = eval_stereo_bt_loss(
                        left_deviation,
                        right_deviation,
                        &mk_bass(bass_f, bass_q, cand),
                        &mk_treb(treb_f, treb_q, treb_g),
                        min_freq,
                        max_freq,
                        asym,
                    );
                    if loss + 1e-9 < best_loss {
                        best_loss = loss;
                        bass_g = cand;
                        moved = true;
                        improved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
        }
        if bass_g != 0 {
            for &step in bass_f_steps {
                loop {
                    let mut moved = false;
                    for dir in [-1, 1] {
                        let cand = (bass_f + dir * step).clamp(20, 150);
                        if cand == bass_f {
                            continue;
                        }
                        let loss = eval_stereo_bt_loss(
                            left_deviation,
                            right_deviation,
                            &mk_bass(cand, bass_q, bass_g),
                            &mk_treb(treb_f, treb_q, treb_g),
                            min_freq,
                            max_freq,
                            asym,
                        );
                        if loss + 1e-9 < best_loss {
                            best_loss = loss;
                            bass_f = cand;
                            moved = true;
                            improved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
            }
            for &step in q_steps {
                loop {
                    let mut moved = false;
                    for dir in [-1, 1] {
                        let cand = (bass_q + dir * step).clamp(min_q_t, max_q_t);
                        if cand == bass_q {
                            continue;
                        }
                        let loss = eval_stereo_bt_loss(
                            left_deviation,
                            right_deviation,
                            &mk_bass(bass_f, cand, bass_g),
                            &mk_treb(treb_f, treb_q, treb_g),
                            min_freq,
                            max_freq,
                            asym,
                        );
                        if loss + 1e-9 < best_loss {
                            best_loss = loss;
                            bass_q = cand;
                            moved = true;
                            improved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
            }
        }

        // Optimize Treble gain, freq, Q
        for &step in g_steps {
            loop {
                let mut moved = false;
                for dir in [-1, 1] {
                    let cand = (treb_g + dir * step).clamp(min_half_db, max_half_db);
                    if cand == treb_g {
                        continue;
                    }
                    let loss = eval_stereo_bt_loss(
                        left_deviation,
                        right_deviation,
                        &mk_bass(bass_f, bass_q, bass_g),
                        &mk_treb(treb_f, treb_q, cand),
                        min_freq,
                        max_freq,
                        asym,
                    );
                    if loss + 1e-9 < best_loss {
                        best_loss = loss;
                        treb_g = cand;
                        moved = true;
                        improved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
        }
        if treb_g != 0 {
            for &step in treb_f_steps {
                loop {
                    let mut moved = false;
                    for dir in [-1, 1] {
                        let cand = (treb_f + dir * step).clamp(3_000, 10_000);
                        if cand == treb_f {
                            continue;
                        }
                        let loss = eval_stereo_bt_loss(
                            left_deviation,
                            right_deviation,
                            &mk_bass(bass_f, bass_q, bass_g),
                            &mk_treb(cand, treb_q, treb_g),
                            min_freq,
                            max_freq,
                            asym,
                        );
                        if loss + 1e-9 < best_loss {
                            best_loss = loss;
                            treb_f = cand;
                            moved = true;
                            improved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
            }
            for &step in q_steps {
                loop {
                    let mut moved = false;
                    for dir in [-1, 1] {
                        let cand = (treb_q + dir * step).clamp(min_q_t, max_q_t);
                        if cand == treb_q {
                            continue;
                        }
                        let loss = eval_stereo_bt_loss(
                            left_deviation,
                            right_deviation,
                            &mk_bass(bass_f, bass_q, bass_g),
                            &mk_treb(treb_f, cand, treb_g),
                            min_freq,
                            max_freq,
                            asym,
                        );
                        if loss + 1e-9 < best_loss {
                            best_loss = loss;
                            treb_q = cand;
                            moved = true;
                            improved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
            }
        }

        if !improved {
            break;
        }
    }

    let mut out = Vec::new();
    if bass_g != 0 {
        out.push(mk_bass(bass_f, bass_q, bass_g));
    }
    if treb_g != 0 {
        out.push(mk_treb(treb_f, treb_q, treb_g));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn shared_stereo_bass_treble_recovers_broadband_shelves() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        // True inverse of a +4.0 dB bass bump at 80 Hz and -3.0 dB treble droop at 6 kHz.
        let true_bass = Biquad::new(BiquadFilterType::Lowshelf, 80.0, 48_000.0, 0.8, 4.0);
        let true_treb = Biquad::new(BiquadFilterType::Highshelf, 6_000.0, 48_000.0, 0.9, -3.0);
        let bump = peq_spl(&freqs, &vec![(1.0, true_bass), (1.0, true_treb)]);
        let dev_l = Curve {
            freq: freqs.clone(),
            spl: bump.clone(),
            phase: None,
            ..Default::default()
        };
        let dev_r = Curve {
            freq: freqs,
            spl: bump,
            phase: None,
            ..Default::default()
        };
        let mut cfg = OptimizerConfig::default();
        cfg.min_freq = 20.0;
        cfg.max_freq = 20_000.0;
        cfg.min_db = -12.0;
        cfg.max_db = 12.0;
        cfg.asymmetric_loss = false;

        let shelves = fit_shared_stereo_bass_treble(&dev_l, &dev_r, &cfg, 48_000.0, None);
        assert_eq!(shelves.len(), 2);
        assert_eq!(shelves[0].filter_type, BiquadFilterType::Lowshelf);
        assert!((shelves[0].db_gain - (-4.0)).abs() <= 0.51, "bass={:?}", shelves[0]);
        assert_eq!(shelves[1].filter_type, BiquadFilterType::Highshelf);
        assert!((shelves[1].db_gain - 3.0).abs() <= 0.51, "treb={:?}", shelves[1]);
    }
}
