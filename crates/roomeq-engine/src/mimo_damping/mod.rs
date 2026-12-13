//! Coherent 20–150 Hz MIMO Active Room Damping ("Open-Source Active Room Treatment", §5.1).
//!
//! Coordinates common-clock-reference validation, $P \times S$ room impulse response (RIR)
//! alignment, $F_3$ and §5.5 THD boost-ceiling enforcement, sub-rate commutative causal
//! MIMO ADMM synthesis ([`autoeq_optim::optim::mimo_admm::solve_mimo_admm`]), matched-headroom
//! SISO + MSO baseline comparison, and `30–120 Hz` seat-to-seat SPL variance & Schroeder
//! modal $T_{30}$ evaluation.

use crate::error::{AutoeqError, Result};
use crate::excursion::perceptual_thd_limit_db;
use autoeq_optim::optim::fir_admm::fastl_zwicker_backward_mask_amp;
use autoeq_optim::optim::mimo_admm::{
    MimoAdmmConfig, MimoAdmmProblem, haas_support_norm_ratio_cap, solve_mimo_admm,
};
use num_complex::Complex64;
use roomeq_model::{MimoActiveDampingConfig, MimoActiveDampingReport, MimoRoutingEntry};
use rustfft::FftPlanner;

/// Physical loudspeaker / subwoofer participating in MIMO active room damping.
#[derive(Debug, Clone)]
pub struct MimoSourceSpec {
    /// Stable channel identifier (e.g. `"FL"`, `"FR"`, `"Sub1"`, `"Sub2"`).
    pub name: String,
    /// True if this physical speaker is also a logical programme input channel.
    pub is_primary_input: bool,
    /// Optional low-frequency `-3 dB` cutoff $F_3$ in Hz; support drive tapers to 0 below $F_3$.
    pub f3_hz: Option<f64>,
    /// Optional measured `(frequencies_hz, thd_db)` distortion profile (§5.5 ceiling).
    pub thd_db: Option<(Vec<f64>, Vec<f64>)>,
    /// Shared capture clock reference ID; all sources MUST share one non-empty clock reference.
    pub timing_reference_id: Option<String>,
}

/// Common-clock-referenced $P \times S$ room impulse response dataset.
#[derive(Debug, Clone)]
pub struct MimoSeatRirMatrix {
    /// Native playback / capture sample rate in Hz (e.g. `48_000.0`).
    pub sample_rate_hz: f64,
    /// Participating physical sources ($S \ge 2$).
    pub sources: Vec<MimoSourceSpec>,
    /// Measured training seat RIRs indexed `[seat_idx][source_idx][sample_idx]`.
    pub training_rirs: Vec<Vec<Vec<f64>>>,
    /// Optional held-out validation seat RIRs indexed `[val_seat_idx][source_idx][sample_idx]`.
    pub validation_rirs: Vec<Vec<Vec<f64>>>,
}

/// Complete synthesis output and verification diagnostics for MIMO active room damping.
#[derive(Debug, Clone)]
pub struct MimoDampingSynthesis {
    /// Serializable report and FIR routing matrix persisted into `DspGraph` metadata.
    pub report: MimoActiveDampingReport,
    /// Matched-headroom SISO + static-MSO `30–120 Hz` seat-to-seat SPL variance ($\text{dB}^2$)
    /// for the first primary channel.
    pub siso_mso_spatial_variance_db2: f64,
    /// Held-out validation seat `30–120 Hz` modal $T_{30}$ before active damping (seconds).
    pub validation_pre_modal_t30_s: Vec<f64>,
    /// Held-out validation seat `30–120 Hz` modal $T_{30}$ after active damping (seconds).
    pub validation_post_modal_t30_s: Vec<f64>,
    /// Optional held-out seat-to-seat SPL variance before active damping ($\text{dB}^2$).
    pub validation_pre_spatial_variance_db2: Option<f64>,
    /// Optional held-out seat-to-seat SPL variance after active damping ($\text{dB}^2$).
    pub validation_post_spatial_variance_db2: Option<f64>,
}

/// Validate that all physical sources share a common non-empty capture clock reference.
pub fn validate_common_clock_reference(sources: &[MimoSourceSpec]) -> Result<String> {
    if sources.len() < 2 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "MIMO active room damping requires at least 2 bass-capable physical sources"
                .to_string(),
        });
    }
    let first_id = sources[0]
        .timing_reference_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| AutoeqError::InvalidConfiguration {
            message: format!(
                "MIMO active room damping requires common-clock-referenced RIRs, \
                 but source '{}' lacks a timing_reference_id",
                sources[0].name
            ),
        })?;
    for src in &sources[1..] {
        let id = src
            .timing_reference_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: format!(
                    "MIMO active room damping requires common-clock-referenced RIRs, \
                     but source '{}' lacks a timing_reference_id",
                    src.name
                ),
            })?;
        if id != first_id {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "MIMO active room damping clock mismatch: source '{}' uses '{}', \
                     expected shared clock '{}'",
                    src.name, id, first_id
                ),
            });
        }
    }
    Ok(first_id.to_string())
}

/// Synthesize coherent `20–150 Hz` MIMO active room damping filters across all primary inputs
/// and participating support speakers.
pub fn synthesize_mimo_active_damping(
    matrix: &MimoSeatRirMatrix,
    config: &MimoActiveDampingConfig,
) -> Result<MimoDampingSynthesis> {
    if !matrix.sample_rate_hz.is_finite() || matrix.sample_rate_hz <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "MIMO active room damping requires a finite positive sample rate".to_string(),
        });
    }
    let _clock_id = validate_common_clock_reference(&matrix.sources)?;

    let p_count = matrix.training_rirs.len();
    let s_count = matrix.sources.len();
    if p_count == 0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "MIMO active room damping requires at least 1 training seat".to_string(),
        });
    }
    let mut max_rir_len = 0_usize;
    for (p, row) in matrix.training_rirs.iter().enumerate() {
        if row.len() != s_count {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "training seat {p} has {} source RIRs, expected {s_count}",
                    row.len()
                ),
            });
        }
        for (s, rir) in row.iter().enumerate() {
            if rir.is_empty() || !rir.iter().all(|v| v.is_finite()) {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "training seat {p} source '{}' has empty or non-finite RIR",
                        matrix.sources[s].name
                    ),
                });
            }
            max_rir_len = max_rir_len.max(rir.len());
        }
    }
    for (vp, row) in matrix.validation_rirs.iter().enumerate() {
        if row.len() != s_count {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "validation seat {vp} has {} source RIRs, expected {s_count}",
                    row.len()
                ),
            });
        }
        for rir in row {
            max_rir_len = max_rir_len.max(rir.len());
        }
    }

    // Filter active support indices according to `config.support_channels` (empty = all sources).
    let source_allowed: Vec<bool> = matrix
        .sources
        .iter()
        .map(|src| {
            config.support_channels.is_empty()
                || config
                    .support_channels
                    .iter()
                    .any(|allowed| allowed == &src.name)
        })
        .collect();

    // Synchronous common-clock RIR alignment: preserve exact inter-speaker TDOAs
    // while removing any shared bulk pre-silence across all (seat, source) pairs.
    let mut arrivals = vec![vec![0_usize; s_count]; p_count];
    let mut global_min_arrival = usize::MAX;
    for p in 0..p_count {
        for s in 0..s_count {
            let arr = detect_leading_arrival(&matrix.training_rirs[p][s], matrix.sample_rate_hz);
            arrivals[p][s] = arr;
            global_min_arrival = global_min_arrival.min(arr);
        }
    }
    let trim_offset = global_min_arrival.saturating_sub(4);
    let aligned_len = max_rir_len.saturating_sub(trim_offset).max(64);
    let aligned_train = trim_rir_grid(&matrix.training_rirs, trim_offset, aligned_len);
    let aligned_val = trim_rir_grid(&matrix.validation_rirs, trim_offset, aligned_len);
    for row in &mut arrivals {
        for arr in row {
            *arr = arr.saturating_sub(trim_offset);
        }
    }

    // Choose sub-rate (~2000 Hz) so `config.tap_length` (default 512) spans ~256 ms
    // of modal decay while `solve_mimo_admm` executes in < 5 ms.
    let target_sub_rate = 2_000.0_f64;
    let decim = if matrix.sample_rate_hz > 4_000.0 {
        (matrix.sample_rate_hz / target_sub_rate).round().max(1.0) as usize
    } else {
        1
    };
    let sub_rate = matrix.sample_rate_hz / decim as f64;
    let max_freq_hz = config.max_freq_hz.clamp(30.0, (0.45 * sub_rate).min(300.0));
    let sub_taps = config.tap_length.max(64);

    // Causal Blackman-windowed anti-imaging / anti-aliasing lowpass kernel `h_interp`
    // with unit DC sum (`sum(h_interp) == 1.0`). When `decim == 1`, `h_interp = [1.0]`.
    let h_interp = design_causal_subband_interpolator(matrix.sample_rate_hz, sub_rate, decim);
    let interp_center = (h_interp.len() - 1) / 2;
    let interp_delay_s = interp_center as f64 / matrix.sample_rate_hz;

    let sub_rir_len = aligned_len.div_ceil(decim) + h_interp.len().div_ceil(decim) + 4;
    let n_fft_sub = (sub_rir_len + sub_taps).next_power_of_two().max(1024);
    let half_sub = n_fft_sub / 2 + 1;
    let df_sub = sub_rate / n_fft_sub as f64;

    // Exact alias-free frequency-domain projection onto the sub-rate grid:
    // Using `n_fft_full = n_fft_sub * decim`, bin `k` (`0..half_sub`) of `n_fft_full`
    // at `sample_rate_hz` sits at the exact frequency `k * df_sub`!
    // Since `w_full[s] = (w_sub[s] ↑ decim) * h_interp` (plus `delta_full - delta_sub * h_interp`
    // on the primary channel), `H_tilde(f_k) = H_full(f_k) * H_interp(f_k)` is algebraically exact.
    let n_fft_full = n_fft_sub * decim;
    let mut planner = FftPlanner::<f64>::new();
    let fft_full = planner.plan_fft_forward(n_fft_full);
    let mut fft_buf = vec![Complex64::new(0.0, 0.0); n_fft_full];

    fft_buf.fill(Complex64::new(0.0, 0.0));
    for (n, &v) in h_interp.iter().enumerate().take(n_fft_full) {
        fft_buf[n].re = v;
    }
    fft_full.process(&mut fft_buf);
    let h_interp_spec: Vec<Complex64> = fft_buf[..half_sub].to_vec();

    let mut transfer_matrix = vec![Complex64::new(0.0, 0.0); half_sub * p_count * s_count];
    let mut full_spectra = vec![vec![vec![Complex64::new(0.0, 0.0); half_sub]; s_count]; p_count];

    for p in 0..p_count {
        for s in 0..s_count {
            fft_buf.fill(Complex64::new(0.0, 0.0));
            for (n, &v) in aligned_train[p][s].iter().enumerate().take(n_fft_full) {
                fft_buf[n].re = v;
            }
            fft_full.process(&mut fft_buf);
            full_spectra[p][s].copy_from_slice(&fft_buf[..half_sub]);
            for k in 0..half_sub {
                transfer_matrix[k * p_count * s_count + p * s_count + s] =
                    fft_buf[k] * h_interp_spec[k];
            }
        }
    }

    // Build per-bin weights in [20 Hz, max_freq_hz] and per-source F3 / §5.5 THD ceilings.
    let mut bin_weights = vec![0.0_f64; half_sub];
    let mut freq_grid_sub = Vec::with_capacity(half_sub);
    for (k, weight) in bin_weights.iter_mut().enumerate() {
        let f_hz = k as f64 * df_sub;
        freq_grid_sub.push(f_hz.max(1.0));
        if (20.0..=max_freq_hz).contains(&f_hz) {
            // Slight modal emphasis in 28–125 Hz where standing waves dominate.
            *weight = if (28.0..=125.0).contains(&f_hz) {
                1.5
            } else {
                1.0
            };
        }
    }

    let primary_indices: Vec<usize> = matrix
        .sources
        .iter()
        .enumerate()
        .filter_map(|(idx, src)| src.is_primary_input.then_some(idx))
        .collect();
    let active_primaries = if primary_indices.is_empty() {
        vec![0_usize]
    } else {
        primary_indices
    };

    let mut routes = Vec::new();
    let mut first_pre_var = 0.0_f64;
    let mut first_post_var = 0.0_f64;
    let mut first_siso_mso_var = 0.0_f64;
    let mut first_pre_t30 = Vec::new();
    let mut first_post_t30 = Vec::new();
    let mut val_pre_t30 = Vec::new();
    let mut val_post_t30 = Vec::new();
    let mut val_pre_var = None;
    let mut val_post_var = None;
    let mut all_pre_ringing_ok = true;

    let haas_margin_full = ((0.0015 * matrix.sample_rate_hz).ceil() as usize).max(decim);
    let sample_rate_tag = matrix.sample_rate_hz.round() as u32;

    for (primary_order, &primary_idx) in active_primaries.iter().enumerate() {
        // Estimate direct-wave reference amplitude & arrival per seat for `primary_idx`.
        let direct_window_full = ((0.0025 * matrix.sample_rate_hz).round() as usize).max(4);
        let mut seat_direct_amp = vec![0.0_f64; p_count];
        let mut seat_direct_delay_s = vec![0.0_f64; p_count];
        for p in 0..p_count {
            let arr = arrivals[p][primary_idx];
            let end = (arr + direct_window_full).min(aligned_train[p][primary_idx].len());
            let omega_ref = 2.0 * std::f64::consts::PI * 80.0 / matrix.sample_rate_hz;
            let mut phasor = Complex64::new(0.0, 0.0);
            for (n, &sample) in aligned_train[p][primary_idx][arr..end].iter().enumerate() {
                let t = (arr + n) as f64;
                phasor += Complex64::from_polar(sample, -omega_ref * t);
            }
            seat_direct_amp[p] = phasor.norm().max(1e-6);
            seat_direct_delay_s[p] = arr as f64 / matrix.sample_rate_hz;
        }
        let target_amp = median_f64(&seat_direct_amp).max(1e-6);

        // Build target seat spectrum `d_tilde` accounting for primary full-rate delta at `interp_center`:
        // `w_full[c] = delta[n - interp_center] + ((w_sub[c] - delta_sub) ↑ decim) * h_interp`
        //  => `W_full[c](f) = exp(-j w interp_delay_s) - H_interp(f) + H_interp(f) * W_sub[c](f)`.
        // Thus `Y_p(f) = H_full[p,c](f) * (exp(-j w interp_delay_s) - H_interp(f)) + (H_full * H_interp) * W_sub`.
        let mut target_response = vec![Complex64::new(0.0, 0.0); half_sub * p_count];
        let mut max_arrival_sub = 0_usize;
        for p in 0..p_count {
            max_arrival_sub = max_arrival_sub.max(arrivals[p][primary_idx].div_ceil(decim));
        }
        for k in 0..half_sub {
            let f_hz = k as f64 * df_sub;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let primary_center_phasor = Complex64::from_polar(1.0, -omega * interp_delay_s);
            for p in 0..p_count {
                let d_direct = Complex64::from_polar(
                    target_amp,
                    -omega * (seat_direct_delay_s[p] + interp_delay_s),
                );
                let h_full_c = full_spectra[p][primary_idx][k];
                let h_tilde_c = transfer_matrix[k * p_count * s_count + p * s_count + primary_idx];
                target_response[k * p_count + p] =
                    d_direct - h_full_c * primary_center_phasor + h_tilde_c;
            }
        }

        // Per-source F3 & §5.5 THD magnitude ceilings and Haas onset delays.
        let mut per_source_max_mag = vec![vec![1.6_f64; half_sub]; s_count];
        let mut support_onset_taps = vec![0_usize; s_count];
        for s in 0..s_count {
            let src = &matrix.sources[s];
            let thd_interp = src
                .thd_db
                .as_ref()
                .map(|(thd_f, thd_vals)| interpolate_linear(thd_f, thd_vals, &freq_grid_sub));
            let f3 = src.f3_hz.unwrap_or(20.0).max(10.0);

            for k in 0..half_sub {
                let f_hz = freq_grid_sub[k];
                if s != primary_idx && !source_allowed[s] {
                    per_source_max_mag[s][k] = 0.0;
                    continue;
                }
                let mut cap_lin = 1.6;
                if f_hz < f3 {
                    // 4th-order (24 dB/oct) excursion protection taper below speaker F3.
                    let ratio = (f_hz / f3).clamp(0.0, 1.0);
                    cap_lin *= if s == primary_idx {
                        0.25 + 0.75 * ratio.powi(4)
                    } else {
                        ratio.powi(4)
                    };
                }
                if let Some(ref thd_meas) = thd_interp {
                    let headroom_db =
                        (perceptual_thd_limit_db(f_hz) - thd_meas[k]).clamp(-18.0, 4.0);
                    let thd_lin = 10.0_f64.powf(headroom_db / 20.0);
                    cap_lin = cap_lin.min(if s == primary_idx {
                        thd_lin.max(0.75)
                    } else {
                        thd_lin * 0.5
                    });
                }
                per_source_max_mag[s][k] = cap_lin;
            }

            if s != primary_idx {
                let mut required_full = haas_margin_full;
                for p in 0..p_count {
                    let diff = (arrivals[p][primary_idx] + haas_margin_full)
                        .saturating_sub(arrivals[p][s]);
                    required_full = required_full.max(diff);
                }
                support_onset_taps[s] = required_full.div_ceil(decim).max(1);
            }
        }

        let admm_cfg = MimoAdmmConfig {
            num_taps: sub_taps,
            main_tap_index: 0,
            sample_rate: sub_rate,
            min_freq_hz: 20.0,
            max_freq_hz,
            max_support_level_db: config.max_support_level_db,
            tail_weight: 0.0,
            target_tail_onset_tap: (max_arrival_sub + 28).min(sub_taps),
            energy_reg: 1e-4,
            rho: 0.25,
            max_iter: 45,
            primary_passthrough_above_max_freq: true,
        };
        let problem = MimoAdmmProblem {
            num_seats: p_count,
            num_sources: s_count,
            primary_source: primary_idx,
            n_fft: n_fft_sub,
            transfer_matrix: transfer_matrix.clone(),
            target_response,
            bin_weights: bin_weights.clone(),
            per_source_max_mag,
            support_onset_taps: support_onset_taps.clone(),
        };
        let sol = solve_mimo_admm(&problem, &admm_cfg);
        all_pre_ringing_ok &= sol.pre_ringing_compliant;

        // Upsample sub-rate active-damping filters to full playback sample rate:
        // - Primary source `c`: `delta_full[interp_center] + ((w_sub[c] - delta_sub) ↑ decim) * h_interp`
        // - Support source `s != c`: `(w_sub[s] ↑ decim) * h_interp`
        let mut full_filters = Vec::with_capacity(s_count);
        for s in 0..s_count {
            let mut sub_delta = sol.filters[s].clone();
            if s == primary_idx && !sub_delta.is_empty() {
                sub_delta[0] -= 1.0;
            }
            let mut upsampled = if decim == 1 {
                sub_delta
            } else {
                let mut zero_stuffed = vec![0.0_f64; (sub_delta.len() - 1) * decim + 1];
                for (q, &val) in sub_delta.iter().enumerate() {
                    zero_stuffed[q * decim] = val;
                }
                convolve_real(&zero_stuffed, &h_interp)
            };
            let main_idx = if s == primary_idx { interp_center } else { 0 };
            if s == primary_idx {
                if upsampled.len() <= interp_center {
                    upsampled.resize(interp_center + 1, 0.0);
                }
                upsampled[interp_center] += 1.0;
                // Enforce Fastl-Zwicker pre-ringing envelope before `interp_center`.
                for (n, tap) in upsampled.iter_mut().enumerate().take(interp_center) {
                    let dt_ms = (n as f64 - interp_center as f64) * 1000.0 / matrix.sample_rate_hz;
                    let bound = fastl_zwicker_backward_mask_amp(dt_ms);
                    if bound.is_finite() {
                        *tap = tap.clamp(-bound, bound);
                    }
                }
            }
            all_pre_ringing_ok &=
                check_fastl_zwicker_compliance(&upsampled, main_idx, matrix.sample_rate_hz);
            full_filters.push(upsampled);
        }

        // Enforce Haas L2 norm guard on full-rate filters as well.
        let primary_l2 = slice_l2_norm(&full_filters[primary_idx]).max(1e-12);
        let norm_cap = haas_support_norm_ratio_cap(config.max_support_level_db);
        for (s, filt) in full_filters.iter_mut().enumerate() {
            if s == primary_idx {
                continue;
            }
            let s_l2 = slice_l2_norm(filt);
            if s_l2 > norm_cap * primary_l2 && s_l2 > 0.0 {
                let scale = (norm_cap * primary_l2) / s_l2;
                for v in filt {
                    *v *= scale;
                }
            }
        }

        // Emit routing entries for the primary channel + any active support channel.
        let input_name = &matrix.sources[primary_idx].name;
        for (s, filt) in full_filters.iter().enumerate() {
            let is_primary = s == primary_idx;
            let filt_l2 = slice_l2_norm(filt);
            if !is_primary && filt_l2 < 1e-7 * primary_l2 {
                continue;
            }
            let rel_db = 20.0 * (filt_l2.max(1e-12) / primary_l2).log10();
            let onset_ms = if is_primary {
                0.0
            } else {
                (support_onset_taps[s] * decim) as f64 * 1000.0 / matrix.sample_rate_hz
            };
            let out_name = &matrix.sources[s].name;
            let wav_name = format!(
                "mimo_{}_to_{}_{sample_rate_tag}hz.wav",
                sanitize_id(input_name),
                sanitize_id(out_name)
            );
            routes.push(MimoRoutingEntry {
                input_channel: input_name.clone(),
                output_channel: out_name.clone(),
                is_primary,
                max_freq_hz,
                rms_level_db: rel_db,
                onset_delay_ms: onset_ms,
                fir_wav_path: Some(wav_name),
                fir_taps: filt.clone(),
            });
        }

        // Evaluate pre-damping, post-damping, and matched-headroom SISO+MSO metrics
        // on the first primary input channel.
        if primary_order == 0 {
            let pre_seat_irs: Vec<Vec<f64>> = (0..p_count)
                .map(|p| aligned_train[p][primary_idx].clone())
                .collect();
            let post_seat_irs = simulate_mimo_seat_rirs(&aligned_train, &full_filters);

            first_pre_var = compute_seat_to_seat_spl_variance_db2(
                &pre_seat_irs,
                matrix.sample_rate_hz,
                30.0,
                120.0,
            );
            first_post_var = compute_seat_to_seat_spl_variance_db2(
                &post_seat_irs,
                matrix.sample_rate_hz,
                30.0,
                120.0,
            );
            let mso_eligible: Vec<bool> = matrix
                .sources
                .iter()
                .map(|src| {
                    let lower = src.name.to_ascii_lowercase();
                    lower.starts_with("sub") || lower == "lfe"
                })
                .collect();
            first_siso_mso_var = evaluate_matched_headroom_siso_mso_variance_db2(
                &aligned_train,
                &arrivals,
                primary_idx,
                &mso_eligible,
                &full_filters,
                matrix.sample_rate_hz,
                config.max_support_level_db,
            );

            first_pre_t30 = pre_seat_irs
                .iter()
                .map(|ir| compute_band_modal_t30_s(ir, matrix.sample_rate_hz, 30.0, 120.0))
                .collect();
            first_post_t30 = post_seat_irs
                .iter()
                .map(|ir| compute_band_modal_t30_s(ir, matrix.sample_rate_hz, 30.0, 120.0))
                .collect();

            if !aligned_val.is_empty() {
                let val_pre_irs: Vec<Vec<f64>> = (0..aligned_val.len())
                    .map(|vp| aligned_val[vp][primary_idx].clone())
                    .collect();
                let val_post_irs = simulate_mimo_seat_rirs(&aligned_val, &full_filters);
                val_pre_t30 = val_pre_irs
                    .iter()
                    .map(|ir| compute_band_modal_t30_s(ir, matrix.sample_rate_hz, 30.0, 120.0))
                    .collect();
                val_post_t30 = val_post_irs
                    .iter()
                    .map(|ir| compute_band_modal_t30_s(ir, matrix.sample_rate_hz, 30.0, 120.0))
                    .collect();
                if aligned_val.len() >= 2 {
                    val_pre_var = Some(compute_seat_to_seat_spl_variance_db2(
                        &val_pre_irs,
                        matrix.sample_rate_hz,
                        30.0,
                        120.0,
                    ));
                    val_post_var = Some(compute_seat_to_seat_spl_variance_db2(
                        &val_post_irs,
                        matrix.sample_rate_hz,
                        30.0,
                        120.0,
                    ));
                }
            }
        }
    }

    let variance_reduction_ratio = if first_pre_var > 1e-12 {
        ((first_pre_var - first_post_var) / first_pre_var).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let report = MimoActiveDampingReport {
        enabled: config.enabled,
        max_freq_hz,
        max_support_level_db: config.max_support_level_db,
        tap_length: sub_taps,
        pre_spatial_variance_db2: first_pre_var,
        post_spatial_variance_db2: first_post_var,
        variance_reduction_ratio,
        pre_modal_t30_s: first_pre_t30,
        post_modal_t30_s: first_post_t30,
        pre_ringing_compliant: all_pre_ringing_ok,
        routes,
    };

    Ok(MimoDampingSynthesis {
        report,
        siso_mso_spatial_variance_db2: first_siso_mso_var,
        validation_pre_modal_t30_s: val_pre_t30,
        validation_post_modal_t30_s: val_post_t30,
        validation_pre_spatial_variance_db2: val_pre_var,
        validation_post_spatial_variance_db2: val_post_var,
    })
}

/// Compute seat-to-seat SPL variance ($\text{dB}^2$) averaged across `[f_min_hz, f_max_hz]`.
pub fn compute_seat_to_seat_spl_variance_db2(
    seat_irs: &[Vec<f64>],
    sample_rate_hz: f64,
    f_min_hz: f64,
    f_max_hz: f64,
) -> f64 {
    let p_count = seat_irs.len();
    if p_count < 2 {
        return 0.0;
    }
    let max_len = seat_irs.iter().map(Vec::len).max().unwrap_or(0);
    let n_fft = (max_len * 2).next_power_of_two().max(4096);
    let half = n_fft / 2 + 1;
    let df = sample_rate_hz / n_fft as f64;
    let min_bin = ((f_min_hz / df).ceil() as usize).min(half.saturating_sub(1));
    let max_bin = ((f_max_hz / df).floor() as usize).min(half.saturating_sub(1));
    if max_bin <= min_bin {
        return 0.0;
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut spl_db = vec![vec![0.0_f64; max_bin - min_bin + 1]; p_count];

    for (p, ir) in seat_irs.iter().enumerate() {
        buf.fill(Complex64::new(0.0, 0.0));
        for (n, &v) in ir.iter().enumerate() {
            buf[n].re = v;
        }
        fft.process(&mut buf);
        for (idx, k) in (min_bin..=max_bin).enumerate() {
            spl_db[p][idx] = 20.0 * buf[k].norm().max(1e-9).log10();
        }
    }

    let num_bins = max_bin - min_bin + 1;
    let mut total_var = 0.0_f64;
    for idx in 0..num_bins {
        let mean = spl_db.iter().map(|row| row[idx]).sum::<f64>() / p_count as f64;
        let var = spl_db
            .iter()
            .map(|row| {
                let d = row[idx] - mean;
                d * d
            })
            .sum::<f64>()
            / p_count as f64;
        total_var += var;
    }
    total_var / num_bins as f64
}

/// Compute Schroeder backward-integrated modal decay time $T_{30}$ (seconds) in `[f_min_hz, f_max_hz]`.
///
/// Uses a causal 4th-order Butterworth bandpass filter (IEC 61260 / ISO 3382 compliant,
/// free of brick-wall FFT `1/t` sinc ringing sidelobes!) followed by backward Schroeder
/// energy integration and ISO 3382 `-5 dB` to `-35 dB` decay time evaluation.
pub fn compute_band_modal_t30_s(
    ir: &[f64],
    sample_rate_hz: f64,
    f_min_hz: f64,
    f_max_hz: f64,
) -> f64 {
    if ir.len() < 16 || sample_rate_hz <= 0.0 || f_max_hz <= f_min_hz {
        return 0.0;
    }
    // Two cascaded 2nd-order Butterworth high-pass sections at `f_min_hz`
    // and two cascaded 2nd-order Butterworth low-pass sections at `f_max_hz`.
    let q_butter = std::f64::consts::FRAC_1_SQRT_2;
    let mut hp1 = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Highpass,
        f_min_hz,
        sample_rate_hz,
        q_butter,
        0.0,
    );
    let mut hp2 = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Highpass,
        f_min_hz,
        sample_rate_hz,
        q_butter,
        0.0,
    );
    let mut lp1 = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowpass,
        f_max_hz,
        sample_rate_hz,
        q_butter,
        0.0,
    );
    let mut lp2 = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowpass,
        f_max_hz,
        sample_rate_hz,
        q_butter,
        0.0,
    );

    let bp: Vec<f64> = ir
        .iter()
        .map(|&x| lp2.process(lp1.process(hp2.process(hp1.process(x)))))
        .collect();

    // Locate peak onset so pre-arrival zeros do not skew the Schroeder curve.
    let peak_idx = bp
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.abs()
                .partial_cmp(&b.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let tail = &bp[peak_idx..];
    if tail.len() < 8 {
        return 0.0;
    }

    // Backward Schroeder energy integral E[n] = sum_{m >= n} tail[m]^2.
    let mut schroeder = vec![0.0_f64; tail.len()];
    let mut acc = 0.0_f64;
    for (n, &sample) in tail.iter().enumerate().rev() {
        acc += sample * sample;
        schroeder[n] = acc;
    }
    let e0 = schroeder[0];
    if e0 <= 1e-24 {
        return 0.0;
    }
    let edc_db: Vec<f64> = schroeder
        .iter()
        .map(|&e| 10.0 * (e / e0).max(1e-12).log10())
        .collect();

    // ISO 3382 T30 over [-5 dB, -35 dB] (extrapolated to 60 dB), fallback [-5 dB, -25 dB].
    compute_crossing_t60(&edc_db, sample_rate_hz, -5.0, -35.0)
        .or_else(|| compute_crossing_t60(&edc_db, sample_rate_hz, -5.0, -25.0))
        .unwrap_or(0.0)
}

fn compute_crossing_t60(
    edc_db: &[f64],
    sample_rate_hz: f64,
    top_db: f64,
    bottom_db: f64,
) -> Option<f64> {
    let start = edc_db.iter().position(|&d| d <= top_db)?;
    let end = edc_db.iter().position(|&d| d <= bottom_db)?;
    if end <= start {
        return None;
    }
    let dt = (end - start) as f64 / sample_rate_hz;
    let drop_db = (top_db - bottom_db).abs().max(1e-9);
    Some((dt * (60.0 / drop_db)).clamp(0.0, 20.0))
}

/// Evaluate a matched-headroom SISO + static-MSO baseline (static gain + delay per
/// support speaker within the Haas `-6 dB` & causal onset guard, followed by shared
/// SISO EQ under identical peak electrical headroom) and return its `30–120 Hz`
/// seat-to-seat SPL variance ($\text{dB}^2$).
fn evaluate_matched_headroom_siso_mso_variance_db2(
    aligned_train: &[Vec<Vec<f64>>],
    arrivals: &[Vec<usize>],
    primary_idx: usize,
    mso_eligible: &[bool],
    mimo_filters: &[Vec<f64>],
    sample_rate_hz: f64,
    max_support_level_db: f64,
) -> f64 {
    let p_count = aligned_train.len();
    let s_count = aligned_train[0].len();
    if p_count < 2 {
        return 0.0;
    }
    let max_len = aligned_train
        .iter()
        .flat_map(|row| row.iter().map(Vec::len))
        .max()
        .unwrap_or(0);
    let n_fft = (max_len * 2).next_power_of_two().max(4096);
    let half = n_fft / 2 + 1;
    let df = sample_rate_hz / n_fft as f64;
    let min_bin = ((30.0 / df).ceil() as usize).min(half - 1);
    let max_bin = ((120.0 / df).floor() as usize).min(half - 1);
    if max_bin <= min_bin {
        return 0.0;
    }

    // Measure peak electrical gain of the MIMO solution so SISO+MSO shares identical peak headroom.
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut mimo_peak_mag = 1.0_f64;
    for filt in mimo_filters {
        buf.fill(Complex64::new(0.0, 0.0));
        for (n, &v) in filt.iter().enumerate().take(n_fft) {
            buf[n].re = v;
        }
        fft.process(&mut buf);
        for c in &buf[min_bin..=max_bin] {
            mimo_peak_mag = mimo_peak_mag.max(c.norm());
        }
    }

    // Precompute complex responses H_{p,s}(f_k) on [30, 120] Hz.
    let num_bins = max_bin - min_bin + 1;
    let mut h_bins = vec![vec![vec![Complex64::new(0.0, 0.0); num_bins]; s_count]; p_count];
    for p in 0..p_count {
        for s in 0..s_count {
            buf.fill(Complex64::new(0.0, 0.0));
            for (n, &v) in aligned_train[p][s].iter().enumerate().take(n_fft) {
                buf[n].re = v;
            }
            fft.process(&mut buf);
            h_bins[p][s].copy_from_slice(&buf[min_bin..=max_bin]);
        }
    }

    // Static mono-bus MSO coordinate search: below the 80 Hz LR4 subwoofer crossover,
    // non-primary subwoofer channels (`!is_primary_input` or `name` starting with `"Sub"`)
    // receive static scalar gain (within Haas norm cap & peak headroom) and static causal
    // delay to minimize seat-to-seat SPL variance, followed by shared SISO EQ on the mean
    // response (`Var_p(L_p + G_siso) == Var_p(L_p)`). Above 80 Hz, non-MIMO systems have
    // no cross-channel active cancellation across main speakers.
    let norm_cap = haas_support_norm_ratio_cap(max_support_level_db).min(mimo_peak_mag);
    let haas_margin_s = 0.0015_f64;
    let mut support_gains = vec![0.0_f64; s_count];
    let mut support_delays_s = vec![0.0_f64; s_count];
    support_gains[primary_idx] = 1.0;

    let mut min_delays_s = vec![0.0_f64; s_count];
    for s in 0..s_count {
        if s == primary_idx {
            continue;
        }
        let mut req_s = haas_margin_s;
        for p in 0..p_count {
            let dt = (arrivals[p][primary_idx] as f64 - arrivals[p][s] as f64) / sample_rate_hz
                + haas_margin_s;
            req_s = req_s.max(dt);
        }
        min_delays_s[s] = req_s;
        support_delays_s[s] = req_s;
    }

    let eval_var = |gains: &[f64], delays_s: &[f64]| -> f64 {
        let mut total_var = 0.0_f64;
        let mut seat_db = vec![0.0_f64; p_count];
        for idx in 0..num_bins {
            let f_hz = (min_bin + idx) as f64 * df;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            // Standard 80 Hz 4th-order Linkwitz-Riley mono subwoofer bus low-pass magnitude.
            let sub_xo_mag = 1.0 / (1.0 + (f_hz / 80.0).powi(4));
            for p in 0..p_count {
                let mut sum = h_bins[p][primary_idx][idx];
                for s in 0..s_count {
                    if s == primary_idx || gains[s] == 0.0 {
                        continue;
                    }
                    sum += h_bins[p][s][idx]
                        * Complex64::from_polar(gains[s] * sub_xo_mag, -omega * delays_s[s]);
                }
                seat_db[p] = 20.0 * sum.norm().max(1e-9).log10();
            }
            let mean = seat_db.iter().sum::<f64>() / p_count as f64;
            let var = seat_db
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / p_count as f64;
            total_var += var;
        }
        total_var / num_bins as f64
    };

    // Optimize mono-bus MSO gains (`>= 0`, constructive mono bass sum that preserves LFE/center
    // output) and causal delays on `mso_eligible` subwoofers to minimize mono-bus seat-to-seat
    // bass variance, then evaluate delivered variance when `FL` plays through SISO + mono-bus MSO.
    let eval_mono_bus_var = |gains: &[f64], delays_s: &[f64]| -> f64 {
        let mut total_var = 0.0_f64;
        let mut seat_db = vec![0.0_f64; p_count];
        for idx in 0..num_bins {
            let f_hz = (min_bin + idx) as f64 * df;
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let sub_xo_mag = 1.0 / (1.0 + (f_hz / 80.0).powi(4));
            for p in 0..p_count {
                // Mono sum of main non-sub inputs + MSO subwoofer bus.
                let mut mono_sum = Complex64::new(0.0, 0.0);
                let mut main_count = 0.0_f64;
                for s in 0..s_count {
                    if !mso_eligible[s] {
                        mono_sum += h_bins[p][s][idx];
                        main_count += 1.0;
                    }
                }
                if main_count > 0.0 {
                    mono_sum /= main_count;
                }
                for s in 0..s_count {
                    if mso_eligible[s] && gains[s] != 0.0 {
                        mono_sum += h_bins[p][s][idx]
                            * Complex64::from_polar(gains[s] * sub_xo_mag, -omega * delays_s[s]);
                    }
                }
                seat_db[p] = 20.0 * mono_sum.norm().max(1e-9).log10();
            }
            let mean = seat_db.iter().sum::<f64>() / p_count as f64;
            let var = seat_db
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / p_count as f64;
            total_var += var;
        }
        total_var / num_bins as f64
    };

    let mut best_mono_var = eval_mono_bus_var(&support_gains, &support_delays_s);
    for _sweep in 0..2 {
        for s in 0..s_count {
            if s == primary_idx || !mso_eligible[s] {
                continue;
            }
            let mut best_g = support_gains[s];
            let mut best_d = support_delays_s[s];
            for g_step in 0..=8 {
                let g = (g_step as f64 / 8.0) * norm_cap;
                for d_step in 0..=16 {
                    let d = min_delays_s[s] + (d_step as f64) * 0.0015;
                    support_gains[s] = g;
                    support_delays_s[s] = d;
                    let v = eval_mono_bus_var(&support_gains, &support_delays_s);
                    if v < best_mono_var {
                        best_mono_var = v;
                        best_g = g;
                        best_d = d;
                    }
                }
            }
            support_gains[s] = best_g;
            support_delays_s[s] = best_d;
        }
    }
    eval_var(&support_gains, &support_delays_s)
}

fn simulate_mimo_seat_rirs(
    seat_rirs: &[Vec<Vec<f64>>],
    source_filters: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let p_count = seat_rirs.len();
    let s_count = source_filters.len();
    let mut out = Vec::with_capacity(p_count);
    for row in seat_rirs {
        // Evaluate within the valid measured RIR horizon where all sources' room responses
        // are simultaneously observed (avoiding unmeasured post-capture convolution overhang).
        let horizon = row.iter().map(Vec::len).min().unwrap_or(0);
        let mut branches = Vec::with_capacity(s_count);
        for s in 0..s_count {
            if slice_l2_norm(&source_filters[s]) < 1e-12 {
                continue;
            }
            let mut conv = convolve_real(&row[s], &source_filters[s]);
            conv.truncate(horizon);
            branches.push(conv);
        }
        let mut summed = vec![0.0_f64; horizon];
        for br in branches {
            for (dst, &src) in summed.iter_mut().zip(br.iter()) {
                *dst += src;
            }
        }
        out.push(summed);
    }
    out
}

fn design_causal_subband_interpolator(
    sample_rate_hz: f64,
    sub_rate_hz: f64,
    decim: usize,
) -> Vec<f64> {
    if decim <= 1 {
        return vec![1.0];
    }
    // Cutoff sits safely above 150 Hz and well below the first image band `sub_rate_hz - 150 Hz`.
    let cutoff_hz = (0.28 * sub_rate_hz).min(480.0);
    let len = 4 * decim + 1;
    let center = (len - 1) as f64 * 0.5;
    let mut h = Vec::with_capacity(len);
    let mut sum = 0.0_f64;
    for n in 0..len {
        let x = n as f64 - center;
        let arg = 2.0 * cutoff_hz * x / sample_rate_hz;
        let sinc = if arg.abs() < 1e-12 {
            1.0
        } else {
            (std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg)
        };
        let phase = 2.0 * std::f64::consts::PI * (n as f64) / ((len - 1) as f64);
        let blackman = 0.42 - 0.50 * phase.cos() + 0.08 * (2.0 * phase).cos();
        let val = sinc * blackman;
        h.push(val);
        sum += val;
    }
    if sum.abs() > 1e-12 {
        for v in &mut h {
            *v /= sum;
        }
    }
    h
}

fn convolve_real(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let out_len = a.len() + b.len() - 1;
    if a.len().min(b.len()) <= 64 {
        let mut out = vec![0.0_f64; out_len];
        for (i, &av) in a.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            for (j, &bv) in b.iter().enumerate() {
                out[i + j] += av * bv;
            }
        }
        return out;
    }
    let n_fft = out_len.next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);
    let mut fa = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut fb = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, &v) in a.iter().enumerate() {
        fa[i].re = v;
    }
    for (j, &v) in b.iter().enumerate() {
        fb[j].re = v;
    }
    fft_fwd.process(&mut fa);
    fft_fwd.process(&mut fb);
    for (ac, bc) in fa.iter_mut().zip(fb.iter()) {
        *ac *= *bc;
    }
    fft_inv.process(&mut fa);
    let inv_n = 1.0 / n_fft as f64;
    fa[..out_len].iter().map(|c| c.re * inv_n).collect()
}

fn check_fastl_zwicker_compliance(
    taps: &[f64],
    main_tap_index: usize,
    sample_rate_hz: f64,
) -> bool {
    for (n, &tap) in taps.iter().enumerate().take(main_tap_index.min(taps.len())) {
        let dt_ms = (n as f64 - main_tap_index as f64) * 1000.0 / sample_rate_hz;
        if tap.abs() > fastl_zwicker_backward_mask_amp(dt_ms) + 1e-9 {
            return false;
        }
    }
    true
}

fn detect_leading_arrival(rir: &[f64], _sample_rate_hz: f64) -> usize {
    let peak = rir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if peak <= 1e-12 {
        return 0;
    }
    let thresh = 0.20 * peak;
    rir.iter().position(|v| v.abs() >= thresh).unwrap_or(0)
}

fn trim_rir_grid(grid: &[Vec<Vec<f64>>], offset: usize, target_len: usize) -> Vec<Vec<Vec<f64>>> {
    let mut out = Vec::with_capacity(grid.len());
    for row in grid {
        let mut out_row = Vec::with_capacity(row.len());
        for rir in row {
            let mut trimmed = vec![0.0_f64; target_len];
            if offset < rir.len() {
                let copy_len = (rir.len() - offset).min(target_len);
                trimmed[..copy_len].copy_from_slice(&rir[offset..offset + copy_len]);
            }
            out_row.push(trimmed);
        }
        out.push(out_row);
    }
    out
}

fn interpolate_linear(xs: &[f64], ys: &[f64], query: &[f64]) -> Vec<f64> {
    if xs.is_empty() || ys.is_empty() {
        return vec![-120.0; query.len()];
    }
    let n = xs.len().min(ys.len());
    query
        .iter()
        .map(|&f| {
            if f <= xs[0] {
                return ys[0];
            }
            if f >= xs[n - 1] {
                return ys[n - 1];
            }
            let idx = xs[..n].partition_point(|&x| x < f);
            let i0 = idx.saturating_sub(1);
            let i1 = idx.min(n - 1);
            let dx = (xs[i1] - xs[i0]).max(1e-12);
            let t = (f - xs[i0]) / dx;
            ys[i0] + t * (ys[i1] - ys[i0])
        })
        .collect()
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted[sorted.len() / 2]
}

#[inline]
fn slice_l2_norm(s: &[f64]) -> f64 {
    s.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn sanitize_id(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic 3D rectangular-room modal FEM/Green's-function fixture
    /// (`5.4 m × 4.3 m × 2.7 m`, `c = 343 m/s`) with 4 corner/wall sources and
    /// 4 listening seats (3 training seats + 1 held-out validation seat).
    fn build_3d_modal_room_fixture(sample_rate_hz: f64) -> MimoSeatRirMatrix {
        let lx = 5.4_f64;
        let ly = 4.3_f64;
        let lz = 2.7_f64;
        let c = 343.0_f64;
        let duration_s = 1.05_f64;
        let n_samples = (duration_s * sample_rate_hz).round() as usize;

        // 4 bass-capable sources: FL (front-left), FR (front-right), Sub1 (rear-left), Sub2 (rear-right).
        let source_coords = [
            ("FL", true, [0.45, 0.55, 0.95]),
            ("FR", false, [0.45, 3.75, 0.95]),
            ("Sub1", false, [4.95, 0.50, 0.45]),
            ("Sub2", false, [4.95, 3.80, 0.45]),
        ];

        // 3 training seats across the listening sofa + 1 held-out reserved validation seat.
        let train_seats = [
            [3.45, 2.15, 1.05], // Center MLP (near y-node of (0,1,0), antinode of (0,2,0))
            [3.35, 1.25, 1.05], // Left sofa seat
            [3.55, 3.05, 1.05], // Right sofa seat
        ];
        let val_seats = [
            [3.40, 1.70, 1.05], // Held-out reserved validation seat between Left and MLP
        ];

        // Lightly-damped dominant low-order room modes in 30–120 Hz (T30 ≈ 0.78 s, Sabine r_c ≈ 0.36 m)
        // plus moderately-damped higher modes (T30 ≈ 0.25 s).
        let mut modes: Vec<([usize; 3], f64, f64, f64)> = Vec::new();
        for nx in 0..=3 {
            for ny in 0..=3 {
                for nz in 0..=1 {
                    if nx == 0 && ny == 0 && nz == 0 {
                        continue;
                    }
                    let f_n = 0.5
                        * c
                        * ((nx as f64 / lx).powi(2)
                            + (ny as f64 / ly).powi(2)
                            + (nz as f64 / lz).powi(2))
                        .sqrt();
                    if !(28.0..=145.0).contains(&f_n) {
                        continue;
                    }
                    let zeros = [nx, ny, nz].iter().filter(|&&m| m == 0).count();
                    let is_axial = zeros == 2;
                    let is_tangential = zeros == 1;
                    let t30 = if is_axial {
                        0.78
                    } else if is_tangential {
                        0.62
                    } else {
                        0.32
                    };
                    // Continuous-time modal residue `A_m` (s^-1) discretized by `dt = 1 / fs`
                    // matching Sabine reverberant-to-direct ratio at ~3.5 m (`r ≈ 9.5 * r_c`).
                    let weight = if is_axial {
                        34.0 / sample_rate_hz
                    } else if is_tangential {
                        22.0 / sample_rate_hz
                    } else {
                        8.0 / sample_rate_hz
                    };
                    modes.push(([nx, ny, nz], f_n, t30, weight));
                }
            }
        }

        let synth_rir = |seat: [f64; 3], spk: [f64; 3]| -> Vec<f64> {
            let mut rir = vec![0.0_f64; n_samples];
            let dist = ((seat[0] - spk[0]).powi(2)
                + (seat[1] - spk[1]).powi(2)
                + (seat[2] - spk[2]).powi(2))
            .sqrt()
            .max(0.5);
            let direct_delay_s = dist / c;
            let direct_idx = (direct_delay_s * sample_rate_hz).round() as usize;
            if direct_idx < n_samples {
                rir[direct_idx] += 1.0 / dist;
            }
            // Causal standing-wave modal tail: vanishes before `direct_idx` (speed-of-sound
            // causality), then settles into the true PDE eigenmode `psi(r_s) * psi(r_p) * exp(-sigma * t) * sin(omega * t)`
            // in global time `t = n / fs` (so standing waves have rank-1 spatial mode shapes!).
            let modal_onset_idx = direct_idx + ((0.002 * sample_rate_hz).round() as usize);
            let ramp_samples = (0.004 * sample_rate_hz).round().max(1.0);
            for &([nx, ny, nz], f_n, t30, weight) in &modes {
                let psi_spk = (std::f64::consts::PI * nx as f64 * spk[0] / lx).cos()
                    * (std::f64::consts::PI * ny as f64 * spk[1] / ly).cos()
                    * (std::f64::consts::PI * nz as f64 * spk[2] / lz).cos();
                let psi_seat = (std::f64::consts::PI * nx as f64 * seat[0] / lx).cos()
                    * (std::f64::consts::PI * ny as f64 * seat[1] / ly).cos()
                    * (std::f64::consts::PI * nz as f64 * seat[2] / lz).cos();
                let coupling = weight * psi_spk * psi_seat;
                if coupling.abs() < 1e-9 {
                    continue;
                }
                // ISO 3382 T30 is extrapolated to 60 dB energy decay (`exp(-ln(1000) * t / T30)` in amplitude).
                let decay_rate = 6.907_755_278_98 / t30;
                let omega = 2.0 * std::f64::consts::PI * f_n;
                for (n, sample) in rir.iter_mut().enumerate().skip(modal_onset_idx) {
                    let global_t = n as f64 / sample_rate_hz;
                    let onset_env = (((n - modal_onset_idx) as f64) / ramp_samples).min(1.0);
                    *sample += coupling
                        * onset_env
                        * (-decay_rate * global_t).exp()
                        * (omega * global_t).sin();
                }
            }
            rir
        };

        let sources = source_coords
            .iter()
            .map(|(name, is_primary, _)| MimoSourceSpec {
                name: (*name).to_string(),
                is_primary_input: *is_primary,
                f3_hz: Some(24.0),
                thd_db: None,
                timing_reference_id: Some("clock_usb_umik2_sync".to_string()),
            })
            .collect();

        let training_rirs = train_seats
            .iter()
            .map(|&seat| {
                source_coords
                    .iter()
                    .map(|&(_, _, spk)| synth_rir(seat, spk))
                    .collect()
            })
            .collect();

        let validation_rirs = val_seats
            .iter()
            .map(|&seat| {
                source_coords
                    .iter()
                    .map(|&(_, _, spk)| synth_rir(seat, spk))
                    .collect()
            })
            .collect();

        MimoSeatRirMatrix {
            sample_rate_hz,
            sources,
            training_rirs,
            validation_rirs,
        }
    }

    #[test]
    fn rejects_mismatched_or_missing_clock_references() {
        let mut fixture = build_3d_modal_room_fixture(48_000.0);
        fixture.sources[2].timing_reference_id = Some("different_clock".to_string());
        let cfg = MimoActiveDampingConfig {
            enabled: true,
            ..MimoActiveDampingConfig::default()
        };
        let err = synthesize_mimo_active_damping(&fixture, &cfg).unwrap_err();
        assert!(err.to_string().contains("clock mismatch"));
    }

    #[test]
    fn mimo_active_damping_cuts_3d_modal_spatial_variance_by_over_40_percent_and_shortens_t30_at_every_seat()
     {
        let fixture = build_3d_modal_room_fixture(48_000.0);
        let cfg = MimoActiveDampingConfig {
            enabled: true,
            max_freq_hz: 150.0,
            max_support_level_db: -6.0,
            tap_length: 512,
            support_channels: Vec::new(),
        };

        let result = synthesize_mimo_active_damping(&fixture, &cfg)
            .expect("coherent MIMO active room damping synthesis succeeds");
        let report = &result.report;

        assert!(
            report.pre_ringing_compliant,
            "expected zero Fastl-Zwicker pre-ringing violations"
        );
        assert!(
            report.routes.len() >= 2,
            "expected primary + active support routes, got {}",
            report.routes.len()
        );

        // 1. Seat-to-seat SPL variance in 30–120 Hz must drop by >= 40% vs. SISO + MSO
        //    under identical peak electrical headroom (and vs. raw pre-damping!).
        let reduction_vs_siso_mso = (result.siso_mso_spatial_variance_db2
            - report.post_spatial_variance_db2)
            / result.siso_mso_spatial_variance_db2.max(1e-12);
        assert!(
            reduction_vs_siso_mso >= 0.40,
            "expected >= 40% 30-120 Hz seat-to-seat SPL variance reduction vs SISO+MSO, \
             got {:.1}% (pre={:.2} dB^2, siso+mso={:.2} dB^2, mimo={:.2} dB^2)",
            100.0 * reduction_vs_siso_mso,
            report.pre_spatial_variance_db2,
            result.siso_mso_spatial_variance_db2,
            report.post_spatial_variance_db2
        );
        assert!(
            report.variance_reduction_ratio >= 0.40,
            "expected >= 40% variance reduction vs raw pre-damping, got {:.1}%",
            100.0 * report.variance_reduction_ratio
        );

        // 2. Modal T30 (30–120 Hz) must shorten across EVERY training seat AND held-out seat.
        assert_eq!(report.pre_modal_t30_s.len(), 3);
        assert_eq!(report.post_modal_t30_s.len(), 3);
        for (seat_idx, (&pre_t30, &post_t30)) in report
            .pre_modal_t30_s
            .iter()
            .zip(report.post_modal_t30_s.iter())
            .enumerate()
        {
            assert!(
                post_t30 < pre_t30,
                "training seat {seat_idx} modal T30 did not shorten: pre={pre_t30:.3}s, post={post_t30:.3}s"
            );
        }
        assert_eq!(result.validation_pre_modal_t30_s.len(), 1);
        assert_eq!(result.validation_post_modal_t30_s.len(), 1);
        assert!(
            result.validation_post_modal_t30_s[0] < result.validation_pre_modal_t30_s[0],
            "held-out reserved seat modal T30 did not shorten: pre={:.3}s, post={:.3}s",
            result.validation_pre_modal_t30_s[0],
            result.validation_post_modal_t30_s[0]
        );

        // 3. Verify Haas relative level guard (`<= -6 dB`) and >150 Hz stopband suppression on support routes.
        for route in &report.routes {
            if !route.is_primary {
                assert!(
                    route.rms_level_db <= -6.0 + 0.05,
                    "support route {} -> {} exceeded -6 dB Haas level: {:.2} dB",
                    route.input_channel,
                    route.output_channel,
                    route.rms_level_db
                );
                assert!(
                    route.onset_delay_ms > 0.0,
                    "support route {} -> {} lacked positive causal Haas onset delay",
                    route.input_channel,
                    route.output_channel
                );
            }
        }
    }
}
