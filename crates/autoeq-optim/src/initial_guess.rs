//! Smart initial guess generation for filter optimization
//!
//! This module provides intelligent initialization strategies for filter parameters
//! based on frequency response analysis.

use ndarray::Array1;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Smart initialization configuration
#[derive(Debug, Clone)]
pub struct SmartInitConfig {
    /// Number of different initial guesses to generate
    pub num_guesses: usize,
    /// Smoothing strength expressed as bands per octave for constant-octave smoothing.
    /// Values are rounded to the nearest integer and clamped to at least 1.
    pub smoothing_sigma: f64,
    /// Minimum peak/dip height to consider
    pub min_peak_height: f64,
    /// Minimum distance between peaks/dips (in frequency points)
    pub min_peak_distance: usize,
    /// Critical frequencies to always consider (Hz)
    pub critical_frequencies: Vec<f64>,
    /// Random variation factor for guess diversification
    pub variation_factor: f64,
    /// Seed for guess diversification (`None` selects [`crate::DEFAULT_SEED`]).
    pub seed: Option<u64>,
    /// Pre-detected frequency problems as `(frequency_hz, q, gain_db)`
    /// triples, typically produced by a higher-level analysis
    /// (e.g. roomeq's SSIR / decomposed-correction mode detection).
    ///
    /// When this list is **non-empty**, `create_smart_initial_guesses`
    /// uses these triples as the canonical "problems to correct"
    /// instead of running its own naive `find_peaks` over the
    /// smoothed deviation. This prevents the optimizer from placing
    /// filters at invented frequencies while the real room modes
    /// (typically detected with far better Q / prominence than
    /// find_peaks can infer) go unused.
    ///
    /// Order matters: the list is treated as "most important first"
    /// so when there are fewer filters than problems the top entries
    /// are the ones kept.
    ///
    /// Defaults to empty (old behaviour — auto-detect from the
    /// smoothed deviation).
    pub pre_detected_problems: Vec<(f64, f64, f64)>,
}

impl Default for SmartInitConfig {
    fn default() -> Self {
        Self {
            num_guesses: 5,
            smoothing_sigma: 2.0,
            min_peak_height: 1.0,
            min_peak_distance: 10,
            critical_frequencies: vec![100.0, 300.0, 1000.0, 3000.0, 8000.0, 16000.0],
            variation_factor: 0.1,
            seed: None,
            pre_detected_problems: Vec::new(),
        }
    }
}

/// Frequency problem descriptor for smart initialization
#[derive(Debug, Clone)]
struct FrequencyProblem {
    /// Frequency in Hz
    frequency: f64,
    /// Magnitude of the problem (positive = boost needed, negative = cut needed)
    magnitude: f64,
    /// Suggested Q factor for this frequency
    q_factor: f64,
    /// Ranking priority (room-mode peaks outrank narrow deep room-cancellation nulls)
    priority: f64,
}

/// Estimate the local half-prominence octave width around an extremum `idx` in `smoothed`.
fn estimate_extremum_width_octaves(smoothed: &Array1<f64>, freq_grid: &Array1<f64>, idx: usize) -> f64 {
    let n = smoothed.len().min(freq_grid.len());
    if idx >= n || n < 3 {
        return 0.5;
    }
    let center_f = freq_grid[idx].max(1.0);
    let val = smoothed[idx];
    // Half-height level toward 0 dB target residual.
    let half = 0.5 * val;
    let is_positive = val >= 0.0;

    let mut f_lo = center_f * std::f64::consts::FRAC_1_SQRT_2;
    let mut found_lo = false;
    for j in (0..idx).rev() {
        let crossed = if is_positive {
            smoothed[j] <= half
        } else {
            smoothed[j] >= half
        };
        if crossed {
            f_lo = freq_grid[j].max(1.0);
            found_lo = true;
            break;
        }
        if (center_f / freq_grid[j].max(1.0)).log2() > 1.5 {
            f_lo = freq_grid[j].max(1.0);
            found_lo = true;
            break;
        }
    }
    if !found_lo {
        f_lo = freq_grid[0].max(1.0).min(center_f * 0.84);
    }

    let mut f_hi = center_f * std::f64::consts::SQRT_2;
    let mut found_hi = false;
    for j in (idx + 1)..n {
        let crossed = if is_positive {
            smoothed[j] <= half
        } else {
            smoothed[j] >= half
        };
        if crossed {
            f_hi = freq_grid[j].max(f_lo * 1.01);
            found_hi = true;
            break;
        }
        if (freq_grid[j].max(1.0) / center_f).log2() > 1.5 {
            f_hi = freq_grid[j].max(f_lo * 1.01);
            found_hi = true;
            break;
        }
    }
    if !found_hi {
        f_hi = freq_grid[n - 1].max(center_f * 1.19);
    }

    (f_hi / f_lo.max(1.0)).log2().clamp(0.08, 2.5)
}

fn q_from_octave_width(width_oct: f64) -> f64 {
    let half_bw = 0.5 * width_oct.clamp(0.08, 2.5) * std::f64::consts::LN_2;
    let denom = 2.0 * half_bw.sinh();
    if denom > 1e-6 {
        (1.0 / denom).clamp(0.5, 8.0)
    } else {
        2.0
    }
}

/// Smooth response on a log-frequency grid using constant-octave windows.
fn smooth_problem_response(freq_grid: &Array1<f64>, data: &Array1<f64>, sigma: f64) -> Array1<f64> {
    let curve = crate::Curve {
        freq: freq_grid.clone(),
        spl: data.clone(),
        phase: None,
        ..Default::default()
    };
    let bands_per_octave = sigma.max(1.0).round() as usize;
    crate::read::smooth_one_over_n_octave(&curve, bands_per_octave).spl
}

/// Find local peaks sorted by height descending and spaced in octaves,
/// restricted to `[min_freq, max_freq]`.
///
/// Sorting by prominence/height descending avoids letting a minor ripple at a
/// lower bin mask an adjacent major room mode, and octave spacing keeps peak
/// selection invariant to frequency-grid density.
fn find_peaks_in_band(
    data: &Array1<f64>,
    freq_grid: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
    min_height: f64,
    min_spacing_oct: f64,
) -> Vec<usize> {
    let n = data.len().min(freq_grid.len());
    if n < 3 {
        return Vec::new();
    }

    let mut candidates: Vec<usize> = (1..n - 1)
        .filter(|&i| {
            let f = freq_grid[i];
            f >= min_freq
                && f <= max_freq
                && data[i].is_finite()
                && data[i] > data[i - 1]
                && data[i] > data[i + 1]
                && data[i] >= min_height
        })
        .collect();

    // Strongest extrema first (deterministic tie-break by lower index).
    candidates.sort_by(|&a, &b| {
        data[b]
            .total_cmp(&data[a])
            .then_with(|| a.cmp(&b))
    });

    let mut selected: Vec<usize> = Vec::new();
    for idx in candidates {
        let f = freq_grid[idx];
        let too_close = selected
            .iter()
            .any(|&other| (f / freq_grid[other]).log2().abs() < min_spacing_oct);
        if !too_close {
            selected.push(idx);
        }
    }
    selected
}

/// Create smart initial guesses for filter optimization
///
/// Analyzes the target frequency response to identify problematic frequencies
/// (peaks that need cuts and dips that need boosts) and generates initial
/// filter parameter guesses targeting these problems.
///
/// # Arguments
/// * `target_response` - Target frequency response to analyze
/// * `freq_grid` - Frequency grid corresponding to the response
/// * `num_filters` - Number of filters to optimize
/// * `bounds` - Parameter bounds for validation
/// * `config` - Smart initialization configuration
/// * `peq_model` - PEQ model to determine parameter layout
///
/// # Returns
/// Vector of initial guess parameter vectors
pub fn create_smart_initial_guesses(
    target_response: &Array1<f64>,
    freq_grid: &Array1<f64>,
    num_filters: usize,
    bounds: &[(f64, f64)],
    config: &SmartInitConfig,
    peq_model: crate::PeqModel,
) -> Vec<Vec<f64>> {
    // Unspecified never means nondeterministic: unseeded runs use the shared
    // default seed so they reproduce bit-for-bit instead of drawing entropy.
    let mut main_rng = StdRng::seed_from_u64(config.seed.unwrap_or(crate::DEFAULT_SEED));
    let params_per_filter = crate::param_utils::params_per_filter(peq_model);
    if config.num_guesses == 0 {
        return Vec::new();
    }
    if num_filters == 0 || params_per_filter == 0 || bounds.len() < num_filters * params_per_filter {
        return vec![Vec::new(); config.num_guesses];
    }
    let freq_offset = if params_per_filter == 4 { 1 } else { 0 };
    let grid_lo = freq_grid
        .first()
        .copied()
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(20.0);
    let grid_hi = freq_grid
        .last()
        .copied()
        .filter(|f| f.is_finite() && *f > grid_lo)
        .unwrap_or((grid_lo * 100.0).max(20_000.0));
    // Derive active frequency search window from parameter bounds so out-of-band
    // peaks are never selected and clamped onto the band edge.
    let (band_min_freq, band_max_freq) = {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..num_filters {
            let idx = i * params_per_filter + freq_offset;
            if let Some(&(b_lo, b_hi)) = bounds.get(idx) {
                lo = lo.min(10.0_f64.powf(b_lo));
                hi = hi.max(10.0_f64.powf(b_hi));
            }
        }
        if lo.is_finite() && hi.is_finite() && hi >= lo && lo > 0.0 {
            (lo, hi)
        } else {
            (grid_lo, grid_hi)
        }
    };
    let mut problems: Vec<FrequencyProblem> = if !config.pre_detected_problems.is_empty() {
        // Caller already ran a higher-quality analysis (e.g. SSIR
        // room-mode detection) and handed us the problems explicitly.
        // Use those verbatim — they're almost certainly better than
        // anything `find_peaks` over a smoothed curve could recover.
        config
            .pre_detected_problems
            .iter()
            .map(|&(frequency, q, gain_db)| FrequencyProblem {
                frequency,
                magnitude: gain_db,
                q_factor: q,
                priority: gain_db.abs(),
            })
            .collect()
    } else if freq_grid.len() < 3 || target_response.len() < 3 {
        Vec::new()
    } else {
        // Legacy path: smooth the response and locate peaks/dips
        // ourselves. Used when the caller has no upstream analysis.
        let smoothed = smooth_problem_response(freq_grid, target_response, config.smoothing_sigma);
        let min_spacing_oct = 0.25;

        // The deviation curve is `target - normalized_measurement`.
        // Positive deviation = measurement below target → PEQ should boost.
        // Negative deviation = measurement above target → PEQ should cut.
        // Peaks in the deviation are boost targets; dips are cut targets.
        let peaks = find_peaks_in_band(
            &smoothed,
            freq_grid,
            band_min_freq,
            band_max_freq,
            config.min_peak_height,
            min_spacing_oct,
        );
        let inverted = -&smoothed;
        let dips = find_peaks_in_band(
            &inverted,
            freq_grid,
            band_min_freq,
            band_max_freq,
            config.min_peak_height,
            min_spacing_oct,
        );

        let mut auto_problems = Vec::new();

        // Add peaks in deviation (measurement below target → need boost).
        // Deep narrow acoustic cancellation nulls (positive deviation > 6 dB, narrow width)
        // cannot be filled by EQ boost without amplifier clipping and spatial blow-up:
        // cap their initial boost suggestion and down-weight their ranking priority relative
        // to genuine room-mode peaks (negative deviation → cuts).
        for &peak_idx in &peaks {
            if peak_idx < freq_grid.len() {
                let raw_boost = smoothed[peak_idx];
                let width_oct = estimate_extremum_width_octaves(&smoothed, freq_grid, peak_idx);
                let is_suspected_null = raw_boost > 6.0 && width_oct < 0.35;
                let (suggested_gain, q_factor, priority) = if is_suspected_null {
                    (
                        raw_boost.min(3.0),
                        q_from_octave_width(width_oct).min(1.5),
                        raw_boost.abs() * 0.35,
                    )
                } else {
                    (raw_boost, 0.7, raw_boost.abs())
                };
                auto_problems.push(FrequencyProblem {
                    frequency: freq_grid[peak_idx],
                    magnitude: suggested_gain,
                    q_factor,
                    priority,
                });
            }
        }

        // Add dips in deviation (measurement above target → acoustic peak needing cut).
        for &dip_idx in &dips {
            if dip_idx < freq_grid.len() {
                let raw_cut = smoothed[dip_idx];
                let width_oct = estimate_extremum_width_octaves(&smoothed, freq_grid, dip_idx);
                let q_factor = if raw_cut < -6.0 && width_oct < 0.35 {
                    q_from_octave_width(width_oct)
                } else {
                    1.0
                };
                auto_problems.push(FrequencyProblem {
                    frequency: freq_grid[dip_idx],
                    magnitude: raw_cut,
                    q_factor,
                    priority: raw_cut.abs(),
                });
            }
        }

        auto_problems
    };

    // Sort by priority (most important problem first). For pre-detected problems
    // priority == |gain_db|, preserving exact sorting invariants.
    problems.sort_by(|a, b| {
        b.priority
            .partial_cmp(&a.priority)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Generate initial guesses
    let mut initial_guesses = Vec::new();
    let sample_lo = band_min_freq.max(1.0);
    let sample_hi = band_max_freq.max(sample_lo * 1.001);

    for _guess_idx in 0..config.num_guesses {
        let mut guess = Vec::with_capacity(num_filters * params_per_filter);
        let mut used_problems = problems.clone();

        // Fill with critical frequencies inside the active optimization band if not enough problems found
        while used_problems.len() < num_filters {
            for &critical_freq in &config.critical_frequencies {
                if critical_freq >= band_min_freq && critical_freq <= band_max_freq {
                    used_problems.push(FrequencyProblem {
                        frequency: critical_freq,
                        magnitude: 0.5,
                        q_factor: 1.0,
                        priority: 0.5,
                    });
                }
                if used_problems.len() >= num_filters {
                    break;
                }
            }

            // Fill remaining with random frequencies strictly inside the active band if needed
            while used_problems.len() < num_filters {
                let rand_freq = if sample_hi > sample_lo {
                    main_rng.random_range(sample_lo..sample_hi)
                } else {
                    sample_lo
                };
                used_problems.push(FrequencyProblem {
                    frequency: rand_freq,
                    magnitude: main_rng.random_range(-2.0..2.0),
                    q_factor: 1.0,
                    priority: 0.1,
                });
            }
        }

        // Create parameter vector for this guess
        for i in 0..num_filters {
            let problem = &used_problems[i % used_problems.len()];

            // Add some randomization to diversify guesses
            let freq_scale = if config.variation_factor > 0.0 {
                1.0 + main_rng.random_range(-config.variation_factor..config.variation_factor)
            } else {
                1.0
            };
            let freq_var = problem.frequency * freq_scale;
            let gain_var = problem.magnitude * (1.0 + main_rng.random_range(-0.2..0.2));
            let q_var = problem.q_factor * (1.0 + main_rng.random_range(-0.3..0.3));

            // Convert to log10(freq) and constrain to bounds based on model
            match peq_model {
                crate::PeqModel::Pk
                | crate::PeqModel::HpPk
                | crate::PeqModel::HpPkLp
                | crate::PeqModel::LsPk
                | crate::PeqModel::LsPkHs
                | crate::PeqModel::PkLsHs => {
                    // Fixed filter types: [freq, Q, gain]
                    let base_idx = i * 3;
                    let log_freq = freq_var
                        .log10()
                        .max(bounds[base_idx].0)
                        .min(bounds[base_idx].1);
                    let q_constrained = q_var
                        .max(bounds[base_idx + 1].0)
                        .min(bounds[base_idx + 1].1);
                    let gain_constrained = gain_var
                        .max(bounds[base_idx + 2].0)
                        .min(bounds[base_idx + 2].1);
                    guess.extend_from_slice(&[log_freq, q_constrained, gain_constrained]);
                }
                crate::PeqModel::FreePkFree | crate::PeqModel::Free => {
                    // Free filter types: [type, freq, Q, gain]
                    let base_idx = i * 4;
                    let filter_type = 0.0; // Default to Peak filter
                    let log_freq = freq_var
                        .log10()
                        .max(bounds[base_idx + 1].0)
                        .min(bounds[base_idx + 1].1);
                    let q_constrained = q_var
                        .max(bounds[base_idx + 2].0)
                        .min(bounds[base_idx + 2].1);
                    let gain_constrained = gain_var
                        .max(bounds[base_idx + 3].0)
                        .min(bounds[base_idx + 3].1);
                    guess.extend_from_slice(&[
                        filter_type,
                        log_freq,
                        q_constrained,
                        gain_constrained,
                    ]);
                }
            }
        }

        initial_guesses.push(guess);
    }

    initial_guesses
}

/// Generate integrality constraints for filter optimization
///
/// In the AutoEQ parameter encoding:
/// - Parameter 1 (frequency index): integer (when using frequency indexing)
/// - Parameter 2 (Q factor): continuous
/// - Parameter 3 (gain): continuous
///
/// # Arguments
/// * `num_filters` - Number of filters
/// * `use_freq_indexing` - Whether frequency is encoded as integer index (true) or continuous log10(Hz) (false)
///
/// # Returns
/// Vector of boolean values: true for integer parameters, false for continuous
pub fn generate_integrality_constraints(num_filters: usize, use_freq_indexing: bool) -> Vec<bool> {
    let mut constraints = Vec::with_capacity(num_filters * 3);

    for _i in 0..num_filters {
        // constraints.push(true);  // Filter type - integer, not yet implemented
        constraints.push(use_freq_indexing); // Frequency - integer if indexing, continuous if log10(Hz)
        constraints.push(false); // Q factor - continuous
        constraints.push(false); // Gain - continuous
    }

    constraints
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn test_generate_integrality_constraints() {
        let constraints = generate_integrality_constraints(2, true);
        // 2 filters × 3 params each = 6 total params
        // Pattern: [true, false, false] repeated (freq indexed, Q continuous, gain continuous)
        assert_eq!(constraints.len(), 6);
        assert_eq!(
            constraints.capacity(),
            constraints.len(),
            "integrality constraints should reserve exactly the emitted three parameters per filter"
        );
        assert!(constraints[0]); // Frequency (indexed)
        assert!(!constraints[1]); // Q factor (continuous)
        assert!(!constraints[2]); // Gain (continuous)

        // Second filter
        assert!(constraints[3]); // Frequency (indexed)
        assert!(!constraints[4]); // Q factor (continuous)
        assert!(!constraints[5]); // Gain (continuous)

        // Test continuous frequency case
        let constraints_continuous = generate_integrality_constraints(2, false);
        assert_eq!(constraints_continuous.len(), 6);
        assert!(!constraints_continuous[0]); // Frequency (continuous)
        assert!(!constraints_continuous[1]); // Q factor (continuous)
        assert!(!constraints_continuous[2]); // Gain (continuous)
        assert!(!constraints_continuous[3]); // Frequency (continuous)
        assert!(!constraints_continuous[4]); // Q factor (continuous)
        assert!(!constraints_continuous[5]); // Gain (continuous)
    }

    #[test]
    fn test_create_smart_initial_guesses() {
        use crate::PeqModel;

        // Create a simple test case with a peak and dip
        let target_response = Array1::from(vec![0.0, 3.0, 0.0, -2.0, 0.0]);
        let freq_grid = Array1::from(vec![100.0, 200.0, 400.0, 800.0, 1600.0]);
        let bounds = vec![
            (100.0_f64.log10(), 1600.0_f64.log10()), // log10(freq)
            (0.5, 3.0),                              // Q
            (-6.0, 6.0),                             // Gain
        ];
        let config = SmartInitConfig::default();

        let guesses = create_smart_initial_guesses(
            &target_response,
            &freq_grid,
            1,
            &bounds,
            &config,
            PeqModel::Pk,
        );

        assert_eq!(guesses.len(), config.num_guesses);
        for guess in &guesses {
            assert_eq!(guess.len(), 3); // 1 filter × 3 params
            // Check bounds
            assert!(guess[0] >= bounds[0].0 && guess[0] <= bounds[0].1);
            assert!(guess[1] >= bounds[1].0 && guess[1] <= bounds[1].1);
            assert!(guess[2] >= bounds[2].0 && guess[2] <= bounds[2].1);
        }
    }

    #[test]
    fn test_create_smart_initial_guesses_stable_across_grid_density() {
        use crate::PeqModel;

        let coarse_freq_grid = Array1::from(vec![100.0, 300.0, 1000.0, 3000.0, 10000.0]);
        let coarse_response = Array1::from(vec![0.0, 0.0, 6.0, 0.0, 0.0]);

        let dense_freq_grid = Array1::logspace(10.0, 100.0_f64.log10(), 10_000.0_f64.log10(), 81);
        let dense_response = dense_freq_grid.mapv(|f| {
            let distance_oct = (f / 1000.0).log2();
            6.0 * (-0.5 * (distance_oct / 0.15).powi(2)).exp()
        });

        let bounds = vec![
            (100.0_f64.log10(), 10_000.0_f64.log10()),
            (0.5, 3.0),
            (-6.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 1,
            variation_factor: 0.0,
            seed: Some(42),
            ..SmartInitConfig::default()
        };

        let coarse_guess = create_smart_initial_guesses(
            &coarse_response,
            &coarse_freq_grid,
            1,
            &bounds,
            &config,
            PeqModel::Pk,
        )[0][0];
        let dense_guess = create_smart_initial_guesses(
            &dense_response,
            &dense_freq_grid,
            1,
            &bounds,
            &config,
            PeqModel::Pk,
        )[0][0];

        let coarse_freq = 10.0_f64.powf(coarse_guess);
        let dense_freq = 10.0_f64.powf(dense_guess);

        assert!(coarse_freq > 700.0 && coarse_freq < 1400.0);
        assert!(dense_freq > 700.0 && dense_freq < 1400.0);
        assert!((dense_freq / coarse_freq).log2().abs() < 0.2);
    }

    #[test]
    fn test_create_smart_initial_guesses_with_pre_detected_problems() {
        use crate::PeqModel;
        let target_response = Array1::from(vec![0.0, 0.0, 0.0]);
        let freq_grid = Array1::from(vec![100.0, 1000.0, 10000.0]);
        let bounds = vec![
            (100.0_f64.log10(), 10000.0_f64.log10()),
            (0.5, 3.0),
            (-6.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 1,
            pre_detected_problems: vec![(500.0, 5.0, -3.0)],
            variation_factor: 0.0,
            seed: Some(42),
            ..SmartInitConfig::default()
        };
        let guesses = create_smart_initial_guesses(
            &target_response,
            &freq_grid,
            1,
            &bounds,
            &config,
            PeqModel::Pk,
        );
        assert_eq!(guesses.len(), 1);
        let freq = 10.0_f64.powf(guesses[0][0]);
        assert!(
            (freq - 500.0).abs() < 10.0,
            "should use pre-detected problem frequency, got {freq}"
        );
    }

    #[test]
    fn test_create_smart_initial_guesses_empty_response() {
        use crate::PeqModel;
        let target_response = Array1::from(vec![0.0, 0.0, 0.0]);
        let freq_grid = Array1::from(vec![100.0, 1000.0, 10000.0]);
        // 2 filters * 3 params = 6 bounds entries
        let bounds = vec![
            (100.0_f64.log10(), 10000.0_f64.log10()),
            (0.5, 3.0),
            (-6.0, 6.0),
            (100.0_f64.log10(), 10000.0_f64.log10()),
            (0.5, 3.0),
            (-6.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 1,
            variation_factor: 0.0,
            seed: Some(42),
            ..SmartInitConfig::default()
        };
        let guesses = create_smart_initial_guesses(
            &target_response,
            &freq_grid,
            2,
            &bounds,
            &config,
            PeqModel::Pk,
        );
        assert_eq!(guesses.len(), 1);
        assert_eq!(guesses[0].len(), 6); // 2 filters * 3 params
        // All values should be within bounds
        for (i, &val) in guesses[0].iter().enumerate() {
            let (lo, hi) = bounds[i];
            assert!(
                val >= lo && val <= hi,
                "param {i} = {val} out of bounds [{lo}, {hi}]"
            );
        }
    }

    #[test]
    fn unseeded_initial_guesses_are_reproducible() {
        use crate::PeqModel;
        let target_response = Array1::from(vec![0.0, 0.0, 0.0]);
        let freq_grid = Array1::from(vec![100.0, 1000.0, 10000.0]);
        let bounds = vec![
            (100.0_f64.log10(), 10000.0_f64.log10()),
            (0.5, 3.0),
            (-6.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 2,
            seed: None,
            ..SmartInitConfig::default()
        };
        let run = || {
            create_smart_initial_guesses(
                &target_response,
                &freq_grid,
                1,
                &bounds,
                &config,
                PeqModel::Pk,
            )
        };
        assert_eq!(run(), run());
        // None selects the shared default seed exactly.
        let explicit = SmartInitConfig {
            seed: Some(crate::DEFAULT_SEED),
            ..config.clone()
        };
        assert_eq!(
            run(),
            create_smart_initial_guesses(
                &target_response,
                &freq_grid,
                1,
                &bounds,
                &explicit,
                PeqModel::Pk
            )
        );
    }

    #[test]
    fn smart_init_picks_strongest_in_band_peak_not_adjacent_ripple() {
        use crate::PeqModel;
        let freq_grid = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let response = freq_grid.mapv(|f| {
            let minor = 1.5 * (-0.5 * ((f / 60.0).log2() / 0.05).powi(2)).exp();
            let major = -14.0 * (-0.5 * ((f / 72.0).log2() / 0.05).powi(2)).exp();
            let oob_treble = 20.0 * (-0.5 * ((f / 12_000.0).log2() / 0.05).powi(2)).exp();
            minor + major + oob_treble
        });
        let bounds = vec![
            (20.0_f64.log10(), 500.0_f64.log10()),
            (0.5, 10.0),
            (-15.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 1,
            variation_factor: 0.0,
            seed: Some(42),
            ..SmartInitConfig::default()
        };
        let guesses =
            create_smart_initial_guesses(&response, &freq_grid, 1, &bounds, &config, PeqModel::Pk);
        let picked_hz = 10.0_f64.powf(guesses[0][0]);
        assert!(
            (picked_hz - 72.0).abs() < 12.0,
            "expected major 72 Hz in-band mode, got {picked_hz:.1} Hz"
        );
    }

    #[test]
    fn smart_init_prioritizes_room_mode_peak_over_deep_narrow_cancellation_null() {
        use crate::PeqModel;
        let freq_grid = Array1::logspace(10.0, 20.0_f64.log10(), 500.0_f64.log10(), 160);
        // Deviation = target - measurement:
        // +18 dB narrow peak in deviation at 95 Hz = deep -18 dB room cancellation null (uncorrectable).
        // -9 dB broader dip in deviation at 58 Hz = +9 dB room mode resonance peak (must be cut!).
        let deviation = freq_grid.mapv(|f: f64| {
            let null_dip = 18.0 * (-0.5 * ((f / 95.0).log2() / 0.04).powi(2)).exp();
            let mode_peak = -9.0 * (-0.5 * ((f / 58.0).log2() / 0.14).powi(2)).exp();
            null_dip + mode_peak
        });
        let bounds = vec![
            (20.0_f64.log10(), 300.0_f64.log10()),
            (0.5, 10.0),
            (-15.0, 6.0),
        ];
        let config = SmartInitConfig {
            num_guesses: 1,
            variation_factor: 0.0,
            seed: Some(42),
            ..SmartInitConfig::default()
        };
        let guesses = create_smart_initial_guesses(
            &deviation,
            &freq_grid,
            1,
            &bounds,
            &config,
            PeqModel::Pk,
        );
        let picked_hz = 10.0_f64.powf(guesses[0][0]);
        assert!(
            (picked_hz - 58.0).abs() < 10.0,
            "expected 58 Hz room-mode peak cut to outrank 95 Hz cancellation null, got {picked_hz:.1} Hz"
        );
        assert!(guesses[0][2] < 0.0, "expected negative cut gain, got {}", guesses[0][2]);

        // Degenerate / empty grid must never panic.
        let empty_guesses = create_smart_initial_guesses(
            &Array1::zeros(0),
            &Array1::zeros(0),
            2,
            &[
                (20.0_f64.log10(), 200.0_f64.log10()),
                (0.5, 4.0),
                (-6.0, 6.0),
                (20.0_f64.log10(), 200.0_f64.log10()),
                (0.5, 4.0),
                (-6.0, 6.0),
            ],
            &config,
            PeqModel::Pk,
        );
        assert_eq!(empty_guesses.len(), 1);
        assert_eq!(empty_guesses[0].len(), 6);
    }
}
