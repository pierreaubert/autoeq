use super::helpers::apply_known_eq;
use super::helpers::xorshift64;
use super::types::CardioidSyntheticScenario;
use super::types::DbaSyntheticScenario;
use super::types::ModalRoomScenario;
use super::types::MultiSubSyntheticScenario;
use super::types::SyntheticScenario;
use crate::synthetic::Curve;
use crate::synthetic::error::{AutoeqError, Result};
use math_audio_iir_fir::Biquad;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::Array1;

/// Generate a flat curve at 0 dB SPL with log-spaced frequency points.
///
/// Invalid grid parameters return an empty curve; use
/// [`try_generate_flat_curve`] when the caller can propagate errors.
pub fn generate_flat_curve(min_freq: f64, max_freq: f64, n_points: usize) -> Curve {
    if let Err(error) = validate_synthetic_grid(min_freq, max_freq, n_points, "flat curve") {
        log::warn!("Synthetic flat-curve generation skipped: {error}");
        return Curve::default();
    }
    let log_min = min_freq.log10();
    let log_max = max_freq.log10();
    let freq: Vec<f64> = (0..n_points)
        .map(|i| 10.0_f64.powf(log_min + (log_max - log_min) * i as f64 / (n_points - 1) as f64))
        .collect();

    Curve {
        freq: Array1::from(freq),
        spl: Array1::zeros(n_points),
        phase: None,
        ..Default::default()
    }
}

/// Generate a Harman-style tilt curve (-0.8 dB/octave from 200 Hz reference).
///
/// Invalid grid parameters return an empty curve; use
/// [`try_generate_harman_tilt_curve`] when the caller can propagate errors.
pub fn generate_harman_tilt_curve(min_freq: f64, max_freq: f64, n_points: usize) -> Curve {
    if let Err(error) = validate_synthetic_grid(min_freq, max_freq, n_points, "Harman tilt curve") {
        log::warn!("Synthetic Harman-tilt generation skipped: {error}");
        return Curve::default();
    }
    let tilt_db_per_octave = -0.8;
    let reference_freq = 200.0;

    let log_min = min_freq.log10();
    let log_max = max_freq.log10();
    let freq: Vec<f64> = (0..n_points)
        .map(|i| 10.0_f64.powf(log_min + (log_max - log_min) * i as f64 / (n_points - 1) as f64))
        .collect();

    let spl: Vec<f64> = freq
        .iter()
        .map(|&f| tilt_db_per_octave * (f / reference_freq).log2())
        .collect();

    Curve {
        freq: Array1::from(freq),
        spl: Array1::from(spl),
        phase: None,
        ..Default::default()
    }
}

/// Generate a speaker-like rolloff curve: 0 dB above `crossover_freq`, rolling off
/// at `slope_db_per_oct` dB/octave below it (negative slope = highpass rolloff).
///
/// Models a real main speaker that is flat in-band but loses output below its
/// low-frequency limit. Log-spaced frequency points.
pub fn generate_speaker_rolloff_curve(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    crossover_freq: f64,
    slope_db_per_oct: f64,
) -> Curve {
    if let Err(error) = validate_rolloff_parameters(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
        "speaker rolloff curve",
    ) {
        log::warn!("Synthetic speaker-rolloff generation skipped: {error}");
        return Curve::default();
    }
    let log_min = min_freq.log10();
    let log_max = max_freq.log10();
    let freq: Vec<f64> = (0..n_points)
        .map(|i| 10.0_f64.powf(log_min + (log_max - log_min) * i as f64 / (n_points - 1) as f64))
        .collect();

    let spl: Vec<f64> = freq
        .iter()
        .map(|&f| {
            if f >= crossover_freq {
                0.0
            } else {
                // octaves below crossover (negative value)
                slope_db_per_oct * (crossover_freq / f).log2()
            }
        })
        .collect();

    Curve {
        freq: Array1::from(freq),
        spl: Array1::from(spl),
        phase: None,
        ..Default::default()
    }
}

/// Generate a subwoofer-like rolloff curve: 0 dB below `crossover_freq`, rolling off
/// at `slope_db_per_oct` dB/octave above it (negative slope = lowpass rolloff).
///
/// Models a real subwoofer that is flat in its passband but loses output above its
/// upper limit. Log-spaced frequency points.
pub fn generate_subwoofer_rolloff_curve(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    crossover_freq: f64,
    slope_db_per_oct: f64,
) -> Curve {
    if let Err(error) = validate_rolloff_parameters(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
        "subwoofer rolloff curve",
    ) {
        log::warn!("Synthetic subwoofer-rolloff generation skipped: {error}");
        return Curve::default();
    }
    let log_min = min_freq.log10();
    let log_max = max_freq.log10();
    let freq: Vec<f64> = (0..n_points)
        .map(|i| 10.0_f64.powf(log_min + (log_max - log_min) * i as f64 / (n_points - 1) as f64))
        .collect();

    let spl: Vec<f64> = freq
        .iter()
        .map(|&f| {
            if f <= crossover_freq {
                0.0
            } else {
                // octaves above crossover (negative value)
                slope_db_per_oct * (f / crossover_freq).log2()
            }
        })
        .collect();

    Curve {
        freq: Array1::from(freq),
        spl: Array1::from(spl),
        phase: None,
        ..Default::default()
    }
}

/// Checked variant of [`generate_flat_curve`].
pub fn try_generate_flat_curve(min_freq: f64, max_freq: f64, n_points: usize) -> Result<Curve> {
    validate_synthetic_grid(min_freq, max_freq, n_points, "flat curve")?;
    Ok(generate_flat_curve(min_freq, max_freq, n_points))
}

/// Checked variant of [`generate_harman_tilt_curve`].
pub fn try_generate_harman_tilt_curve(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
) -> Result<Curve> {
    validate_synthetic_grid(min_freq, max_freq, n_points, "Harman tilt curve")?;
    Ok(generate_harman_tilt_curve(min_freq, max_freq, n_points))
}

/// Checked variant of [`generate_speaker_rolloff_curve`].
pub fn try_generate_speaker_rolloff_curve(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    crossover_freq: f64,
    slope_db_per_oct: f64,
) -> Result<Curve> {
    validate_rolloff_parameters(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
        "speaker rolloff curve",
    )?;
    Ok(generate_speaker_rolloff_curve(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
    ))
}

/// Checked variant of [`generate_subwoofer_rolloff_curve`].
pub fn try_generate_subwoofer_rolloff_curve(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    crossover_freq: f64,
    slope_db_per_oct: f64,
) -> Result<Curve> {
    validate_rolloff_parameters(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
        "subwoofer rolloff curve",
    )?;
    Ok(generate_subwoofer_rolloff_curve(
        min_freq,
        max_freq,
        n_points,
        crossover_freq,
        slope_db_per_oct,
    ))
}

fn validate_synthetic_grid(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    context: &str,
) -> Result<()> {
    if n_points < 2 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("{context} requires at least two points, got {n_points}"),
        });
    }
    if !min_freq.is_finite() || !max_freq.is_finite() || min_freq <= 0.0 || max_freq <= min_freq {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "{context} requires finite positive ordered frequency bounds, got {min_freq}..{max_freq}"
            ),
        });
    }
    Ok(())
}

fn validate_rolloff_parameters(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    crossover_freq: f64,
    slope_db_per_oct: f64,
    context: &str,
) -> Result<()> {
    validate_synthetic_grid(min_freq, max_freq, n_points, context)?;
    if !crossover_freq.is_finite() || crossover_freq <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "{context} requires a finite positive crossover frequency, got {crossover_freq}"
            ),
        });
    }
    if !slope_db_per_oct.is_finite() {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("{context} requires a finite rolloff slope"),
        });
    }
    Ok(())
}

/// Add Gaussian noise (in dB domain) with configurable RMS and deterministic seed.
///
/// Uses a simple xorshift64 PRNG with Box-Muller transform for reproducibility
/// without requiring an external random crate.
pub fn add_noise(curve: &Curve, noise_db_rms: f64, seed: u64) -> Curve {
    let noise = generate_gaussian_noise(curve.spl.len(), noise_db_rms, seed);
    let spl = &curve.spl + &Array1::from(noise);

    Curve {
        freq: curve.freq.clone(),
        spl,
        phase: curve.phase.clone(),
        ..Default::default()
    }
}

/// Build a complete test scenario: target → +noise1 → +room_modes → +noise2
pub fn generate_scenario(
    name: &str,
    target: &Curve,
    modes: &[Biquad],
    pre_noise_rms: f64,
    post_noise_rms: f64,
    seed: u64,
    sample_rate: f64,
) -> SyntheticScenario {
    // Step 1: Add pre-mode noise to represent measurement imprecision
    let after_pre_noise = if pre_noise_rms > 0.0 {
        add_noise(target, pre_noise_rms, seed)
    } else {
        target.clone()
    };

    // Step 2: Apply room modes
    let after_modes = if !modes.is_empty() {
        apply_known_eq(&after_pre_noise, modes, sample_rate)
    } else {
        after_pre_noise
    };

    // Step 3: Add post-mode noise (represents measurement noise)
    let degraded = if post_noise_rms > 0.0 {
        add_noise(&after_modes, post_noise_rms, seed.wrapping_add(1000))
    } else {
        after_modes
    };

    SyntheticScenario {
        name: name.to_string(),
        perfect_curve: target.clone(),
        degraded_curve: degraded,
        known_modes: modes.to_vec(),
        pre_noise_rms_db: pre_noise_rms,
        post_noise_rms_db: post_noise_rms,
    }
}

/// Generate a bass-range curve with simulated propagation delay phase.
///
/// Creates a log-spaced curve from `min_freq` to `max_freq` with flat SPL
/// and linear phase corresponding to a propagation delay.
pub fn generate_sub_curve_with_phase(
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    delay_ms: f64,
) -> Curve {
    let base = generate_flat_curve(min_freq, max_freq, n_points);
    let delay_s = delay_ms / 1000.0;

    // Linear phase from propagation delay: φ = -360 * f * τ degrees
    let phase: Vec<f64> = base.freq.iter().map(|&f| -360.0 * f * delay_s).collect();

    Curve {
        freq: base.freq,
        spl: base.spl,
        phase: Some(Array1::from(phase)),
        ..Default::default()
    }
}

/// Build a multi-sub synthetic scenario.
///
/// Each subwoofer gets:
/// - The same shared room modes (common room resonances)
/// - Unique per-sub modes (simulates different sub placement exciting different modes)
/// - Different propagation delay (simulates different distance to listening position)
/// - Independent measurement noise (different seed per sub)
///
/// # Arguments
/// * `name` - Scenario name
/// * `n_subs` - Number of subwoofers
/// * `shared_modes` - Room modes applied to all subs
/// * `per_sub_modes` - Per-sub unique modes (len must equal n_subs, or empty for none)
/// * `delays_ms` - Per-sub propagation delay in ms (len must equal n_subs)
/// * `noise_rms` - Measurement noise RMS in dB
/// * `seed` - Base seed for deterministic generation
/// * `sample_rate` - Sample rate for biquad computation
#[allow(clippy::too_many_arguments)]
pub fn generate_multisub_scenario(
    name: &str,
    n_subs: usize,
    shared_modes: &[Biquad],
    per_sub_modes: &[Vec<Biquad>],
    delays_ms: &[f64],
    noise_rms: f64,
    seed: u64,
    sample_rate: f64,
) -> MultiSubSyntheticScenario {
    assert_eq!(delays_ms.len(), n_subs);
    assert!(per_sub_modes.is_empty() || per_sub_modes.len() == n_subs);

    let min_freq = 20.0;
    let max_freq = 200.0;
    let n_points = 100;

    let perfect = generate_flat_curve(min_freq, max_freq, n_points);

    let mut sub_curves = Vec::with_capacity(n_subs);
    let mut all_per_sub = Vec::with_capacity(n_subs);

    for i in 0..n_subs {
        // Start with flat curve + propagation delay phase
        let base = generate_sub_curve_with_phase(min_freq, max_freq, n_points, delays_ms[i]);

        // Apply shared room modes
        let after_shared = if !shared_modes.is_empty() {
            apply_known_eq(&base, shared_modes, sample_rate)
        } else {
            base
        };

        // Apply per-sub unique modes
        let unique = if !per_sub_modes.is_empty() {
            &per_sub_modes[i]
        } else {
            &vec![]
        };
        let after_unique = if !unique.is_empty() {
            apply_known_eq(&after_shared, unique, sample_rate)
        } else {
            after_shared
        };

        // Add measurement noise (unique seed per sub)
        let noisy = if noise_rms > 0.0 {
            add_noise(&after_unique, noise_rms, seed.wrapping_add(i as u64 * 1000))
        } else {
            after_unique
        };

        sub_curves.push(noisy);
        all_per_sub.push(unique.clone());
    }

    MultiSubSyntheticScenario {
        name: name.to_string(),
        perfect_curve: perfect,
        sub_curves,
        n_subs,
        shared_modes: shared_modes.to_vec(),
        per_sub_modes: all_per_sub,
    }
}

/// Generate a synthetic cardioid subwoofer scenario.
///
/// The front and rear subs share the same room modes but have different
/// propagation delays (rear delay = separation / 343 m/s). Both get
/// independent measurement noise.
pub fn generate_cardioid_scenario(
    name: &str,
    shared_modes: &[Biquad],
    separation_meters: f64,
    noise_rms: f64,
    seed: u64,
    sample_rate: f64,
) -> CardioidSyntheticScenario {
    let min_freq = 20.0;
    let max_freq = 200.0;
    let n_points = 100;

    let perfect = generate_flat_curve(min_freq, max_freq, n_points);
    let rear_delay_ms = separation_meters / 343.0 * 1000.0;

    // Front sub: 0 ms delay
    let front_base = generate_sub_curve_with_phase(min_freq, max_freq, n_points, 0.0);
    let front_eq = if !shared_modes.is_empty() {
        apply_known_eq(&front_base, shared_modes, sample_rate)
    } else {
        front_base
    };
    let front = if noise_rms > 0.0 {
        add_noise(&front_eq, noise_rms, seed)
    } else {
        front_eq
    };

    // Rear sub: delay from physical separation
    let rear_base = generate_sub_curve_with_phase(min_freq, max_freq, n_points, rear_delay_ms);
    let rear_eq = if !shared_modes.is_empty() {
        apply_known_eq(&rear_base, shared_modes, sample_rate)
    } else {
        rear_base
    };
    let rear = if noise_rms > 0.0 {
        add_noise(&rear_eq, noise_rms, seed.wrapping_add(1000))
    } else {
        rear_eq
    };

    CardioidSyntheticScenario {
        name: name.to_string(),
        perfect_curve: perfect,
        front_curve: front,
        rear_curve: rear,
        separation_meters,
    }
}

/// Generate a synthetic DBA scenario.
///
/// Front subs are at ~0 ms delay, rear subs are delayed (simulating room depth).
#[allow(clippy::too_many_arguments)]
/// Both arrays share room modes but get independent noise.
pub fn generate_dba_scenario(
    name: &str,
    n_front: usize,
    n_rear: usize,
    shared_modes: &[Biquad],
    rear_delay_ms: f64,
    noise_rms: f64,
    seed: u64,
    sample_rate: f64,
) -> DbaSyntheticScenario {
    let min_freq = 20.0;
    let max_freq = 200.0;
    let n_points = 100;

    let perfect = generate_flat_curve(min_freq, max_freq, n_points);

    let mut front_curves = Vec::with_capacity(n_front);
    for i in 0..n_front {
        let delay = i as f64 * 0.5; // slight spread within front array
        let base = generate_sub_curve_with_phase(min_freq, max_freq, n_points, delay);
        let after_eq = if !shared_modes.is_empty() {
            apply_known_eq(&base, shared_modes, sample_rate)
        } else {
            base
        };
        let noisy = if noise_rms > 0.0 {
            add_noise(&after_eq, noise_rms, seed.wrapping_add(i as u64 * 100))
        } else {
            after_eq
        };
        front_curves.push(noisy);
    }

    let mut rear_curves = Vec::with_capacity(n_rear);
    for i in 0..n_rear {
        let delay = rear_delay_ms + i as f64 * 0.5;
        let base = generate_sub_curve_with_phase(min_freq, max_freq, n_points, delay);
        let after_eq = if !shared_modes.is_empty() {
            apply_known_eq(&base, shared_modes, sample_rate)
        } else {
            base
        };
        let noisy = if noise_rms > 0.0 {
            add_noise(
                &after_eq,
                noise_rms,
                seed.wrapping_add(500 + i as u64 * 100),
            )
        } else {
            after_eq
        };
        rear_curves.push(noisy);
    }

    DbaSyntheticScenario {
        name: name.to_string(),
        perfect_curve: perfect,
        front_curves,
        rear_curves,
    }
}

/// Generate a full-range degraded channel curve from a base target.
///
/// Applies channel-specific room modes, propagation delay phase, and noise.
/// Useful for generating per-speaker synthetic measurements in multi-channel layouts.
pub fn generate_channel_curve(
    base: &Curve,
    channel_modes: &[Biquad],
    delay_ms: f64,
    noise_rms: f64,
    seed: u64,
    sample_rate: f64,
) -> Curve {
    // Add phase from propagation delay
    let delay_s = delay_ms / 1000.0;
    let phase: Vec<f64> = base.freq.iter().map(|&f| -360.0 * f * delay_s).collect();
    let with_phase = Curve {
        freq: base.freq.clone(),
        spl: base.spl.clone(),
        phase: Some(Array1::from(phase)),
        ..Default::default()
    };

    // Apply room modes
    let after_eq = if !channel_modes.is_empty() {
        apply_known_eq(&with_phase, channel_modes, sample_rate)
    } else {
        with_phase
    };

    // Add noise
    if noise_rms > 0.0 {
        add_noise(&after_eq, noise_rms, seed)
    } else {
        after_eq
    }
}

/// Generate Gaussian noise samples using Box-Muller transform.
fn generate_gaussian_noise(n: usize, rms: f64, seed: u64) -> Vec<f64> {
    let mut state = seed;
    if state == 0 {
        state = 0xdeadbeef;
    }
    let mut samples = Vec::with_capacity(n);

    while samples.len() < n {
        // Generate two uniform [0,1) samples
        let u1 = (xorshift64(&mut state) as f64) / (u64::MAX as f64);
        let u2 = (xorshift64(&mut state) as f64) / (u64::MAX as f64);

        // Box-Muller transform
        let u1_clamped = u1.max(1e-15); // avoid log(0)
        let r = (-2.0 * u1_clamped.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;

        samples.push(r * theta.cos() * rms);
        if samples.len() < n {
            samples.push(r * theta.sin() * rms);
        }
    }

    samples.truncate(n);
    samples
}

/// Fixed modal-room acoustics: (frequency_hz, peak_gain_db, q) resonances an
/// optimizer should correct, plus one SBIR cancellation notch it must not
/// boost into.
const MODAL_ROOM_PEAKS: [(f64, f64, f64); 3] =
    [(45.0, 9.0, 6.0), (78.0, 7.0, 8.0), (129.0, 5.0, 5.0)];
const MODAL_ROOM_NOTCH: (f64, f64, f64) = (167.0, -12.0, 9.0);
const MODAL_ROOM_SAMPLE_RATE: f64 = 48_000.0;

/// Generate a modal-room scenario modelling a measured in-room speaker.
///
/// The perfect curve is a smooth downward tilt. Each seat adds the same modal
/// peaks and SBIR notch frequencies with seat-dependent depths (peaks scale
/// 0.7..1.3, notch depth 0.5..1.2 of nominal) plus deterministic measurement
/// noise, so a test can assert that correction targets shared peaks while
/// leaving the position-dependent null alone.
pub fn generate_modal_room_scenario(
    name: &str,
    min_freq: f64,
    max_freq: f64,
    n_points: usize,
    seed: u64,
    seat_count: usize,
) -> Result<ModalRoomScenario> {
    validate_synthetic_grid(min_freq, max_freq, n_points, "modal room scenario")?;
    if seat_count < 2 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "modal room scenario requires at least two seats (training + held-out), got {seat_count}"
            ),
        });
    }
    let tilt = generate_harman_tilt_curve(min_freq, max_freq, n_points);
    let mut seats = Vec::with_capacity(seat_count);
    for seat in 0..seat_count {
        let mut state = seed
            .wrapping_add((seat as u64).wrapping_mul(0x9E37_79B9))
            .max(1);
        let mut unit = || xorshift64(&mut state) as f64 / u64::MAX as f64;
        let mut filters = Vec::with_capacity(MODAL_ROOM_PEAKS.len() + 1);
        for (frequency, gain_db, q) in MODAL_ROOM_PEAKS {
            let scale = 0.7 + 0.6 * unit();
            filters.push(Biquad::new(
                BiquadFilterType::Peak,
                frequency,
                MODAL_ROOM_SAMPLE_RATE,
                q,
                gain_db * scale,
            ));
        }
        let notch_scale = 0.5 + 0.7 * unit();
        filters.push(Biquad::new(
            BiquadFilterType::Peak,
            MODAL_ROOM_NOTCH.0,
            MODAL_ROOM_SAMPLE_RATE,
            MODAL_ROOM_NOTCH.2,
            MODAL_ROOM_NOTCH.1 * notch_scale,
        ));
        let roomy = apply_known_eq(&tilt, &filters, MODAL_ROOM_SAMPLE_RATE);
        seats.push(add_noise(&roomy, 0.3, seed.wrapping_add(seat as u64)));
    }
    Ok(ModalRoomScenario {
        name: name.to_string(),
        perfect_curve: tilt,
        seats,
        correctable_peak_hz: MODAL_ROOM_PEAKS.map(|peak| peak.0).to_vec(),
        non_correctable_notch_hz: vec![MODAL_ROOM_NOTCH.0],
    })
}
