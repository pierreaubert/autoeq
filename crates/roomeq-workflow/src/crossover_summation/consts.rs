
use super::helpers::grids_match;
use super::helpers::main_sum_retention;
use super::helpers::usable_phase;
use super::types::SeatSummationInput;
use roomeq_engine::Curve;
use roomeq_engine::summation_search::SearchGrid;
use std::f64::consts::PI;

/// Version pin for [`CrossoverSummationReport`].
pub const CROSSOVER_SUMMATION_VERSION: &str = "workflow-xover-sum-v1";

/// Minimum main-sum retention before this single-composite search refuses cancellation.
///
/// This preserves the existing half-amplitude cancellation guard, not a
/// capture-quality or audibility threshold. It cannot establish shared timing:
/// synchronized captures can cancel, and unrelated captures can look coherent.
pub const MIN_MAIN_SUM_RETENTION: f64 = 0.5;

/// Overlap-band half-width around the crossover frequency in octaves.
pub const OVERLAP_BAND_HALF_OCTAVES: f64 = 1.0;

/// Summation-search span in seconds (nonnegative sub-lag frame; advances
/// reach causal absolutes through the [`DelayLedger`]).
pub const SUMMATION_SEARCH_MAX_DELAY_S: f64 = 0.030;

pub const SUMMATION_SEARCH_DELAY_STEP_S: f64 = 0.0005;

/// Gain span around the optimizer gain in dB.
pub const SUMMATION_SEARCH_GAIN_HALF_SPAN_DB: f64 = 6.0;

pub const SUMMATION_SEARCH_GAIN_STEP_DB: f64 = 0.5;

/// Adoption margin on the normalized band error: the search replaces the
/// optimizer candidate only on strict improvement. Ties keep the
/// previously emitted numbers (status-quo bias) and fp noise near a tie
/// never flips the selection.
pub const SUMMATION_ADOPT_MARGIN: f64 = 1e-9;

/// Floor magnitude in dB for a fully cancelled coherent bin. Such bins
/// carry no phase information; the floor keeps them finite without
/// contributing energy to the selection.
pub const COHERENT_MAGNITUDE_FLOOR_DB: f64 = -240.0;

/// Build the MLP selection input from measured mains and sub.
///
/// The main side is the coherent (complex) average of the mains after
/// the explicit capture-reference check; magnitude averaging would discard the
/// phase the search must align against. Nonfinite magnitudes or
/// frequencies are refused; fully cancelled bins fall back to
/// [`COHERENT_MAGNITUDE_FLOOR_DB`] at zero phase.
/// The caller must validate `timing_reference_id` against every input capture;
/// this numerical adapter cannot recover provenance from the supplied curves.
///
/// # Errors
///
/// Returns a reason for missing mains, grid mismatch, missing phase,
/// a degenerate band, no common phase reference, or nonfinite entries.
#[allow(clippy::too_many_arguments)]
pub fn select_main_sub_alignment(
    mains: &[&Curve],
    sub: &Curve,
    crossover_freq_hz: f64,
    optimizer_gain_db: f64,
    seat_id: &str,
    timing_reference_id: Option<&str>,
) -> Result<(SeatSummationInput, SearchGrid, [f64; 2]), String> {
    if timing_reference_id.is_none_or(|reference| reference.trim().is_empty()) {
        return Err("crossover selection refused: no declared common timing reference".into());
    }
    if mains.is_empty() {
        return Err(String::from(
            "crossover selection needs at least one measured main",
        ));
    }
    for main in mains {
        if !grids_match(main, sub) {
            return Err(String::from(
                "crossover selection needs mains and sub on one shared grid; resample explicitly first",
            ));
        }
        if usable_phase(main).is_none() {
            return Err(String::from(
                "crossover selection refused: main phase missing or nonfinite",
            ));
        }
    }
    if usable_phase(sub).is_none() {
        return Err(String::from(
            "crossover selection refused: sub phase missing or nonfinite",
        ));
    }
    if !crossover_freq_hz.is_finite() || crossover_freq_hz <= 0.0 {
        return Err(String::from(
            "crossover selection needs a finite positive crossover frequency",
        ));
    }
    if !optimizer_gain_db.is_finite() {
        return Err(String::from(
            "crossover selection needs a finite optimizer gain center",
        ));
    }
    if mains[0].freq.is_empty() {
        return Err(String::from(
            "crossover selection refused: measurement grid is empty",
        ));
    }
    let grid_min = mains[0].freq.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    let grid_max = mains[0]
        .freq
        .iter()
        .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    let band_hz = [
        (crossover_freq_hz / 2.0_f64.powf(OVERLAP_BAND_HALF_OCTAVES)).max(grid_min),
        (crossover_freq_hz * 2.0_f64.powf(OVERLAP_BAND_HALF_OCTAVES)).min(grid_max),
    ];
    if band_hz[1] <= band_hz[0] {
        return Err(String::from(
            "crossover selection found no overlap band inside the measurement grid",
        ));
    }
    let coherence = main_sum_retention(mains, band_hz)?;
    if coherence < MIN_MAIN_SUM_RETENTION {
        return Err(format!(
            "crossover selection refused: main-sum cancellation (retention {coherence:.3} < {MIN_MAIN_SUM_RETENTION}); capture timing is a separate check"
        ));
    }
    let count_mains = mains.len() as f64;
    let mut main_mag_db = Vec::with_capacity(mains[0].freq.len());
    let mut main_phase_deg = Vec::with_capacity(mains[0].freq.len());
    for (index, freq) in mains[0].freq.iter().enumerate() {
        if !freq.is_finite() || *freq <= 0.0 {
            return Err(String::from(
                "crossover selection refused: nonfinite measurement frequency",
            ));
        }
        let mut real = 0.0;
        let mut imag = 0.0;
        for main in mains {
            let magnitude = main.spl[index];
            if !magnitude.is_finite() {
                return Err(String::from(
                    "crossover selection refused: nonfinite main magnitude",
                ));
            }
            let amplitude = 10.0_f64.powf(magnitude / 20.0);
            let radians = main
                .phase
                .as_ref()
                .map_or(0.0, |phase| phase[index] * PI / 180.0);
            real += amplitude * radians.cos();
            imag += amplitude * radians.sin();
        }
        real /= count_mains;
        imag /= count_mains;
        let magnitude = (real * real + imag * imag).sqrt();
        main_mag_db.push(
            20.0 * magnitude
                .max(10.0_f64.powf(COHERENT_MAGNITUDE_FLOOR_DB / 20.0))
                .log10(),
        );
        main_phase_deg.push(imag.atan2(real) * 180.0 / PI);
    }
    let sub_phase = usable_phase(sub).expect("sub phase checked above");
    let seat = SeatSummationInput {
        seat_id: seat_id.to_string(),
        is_mlp: true,
        freqs: mains[0].freq.iter().copied().collect(),
        main_mag_db,
        main_phase_deg,
        sub_mag_db: sub.spl.iter().copied().collect(),
        sub_phase_deg: sub_phase.iter().take(sub.freq.len()).copied().collect(),
    };
    if !sub.spl.iter().take(sub.freq.len()).all(|v| v.is_finite()) {
        return Err(String::from(
            "crossover selection refused: nonfinite sub magnitude",
        ));
    }
    let mut delays_s = Vec::new();
    let mut delay = 0.0;
    while delay <= SUMMATION_SEARCH_MAX_DELAY_S + 1e-12 {
        delays_s.push(delay);
        delay += SUMMATION_SEARCH_DELAY_STEP_S;
    }
    let mut gains_db = Vec::new();
    let mut gain = optimizer_gain_db - SUMMATION_SEARCH_GAIN_HALF_SPAN_DB;
    while gain <= optimizer_gain_db + SUMMATION_SEARCH_GAIN_HALF_SPAN_DB + 1e-12 {
        gains_db.push(gain);
        gain += SUMMATION_SEARCH_GAIN_STEP_DB;
    }
    let grid = SearchGrid {
        delays_s,
        gains_db,
        include_polarity_inversion: true,
    };
    Ok((seat, grid, band_hz))
}
