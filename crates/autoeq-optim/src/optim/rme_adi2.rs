//! RME ADI-2 DAC hardware profile builders and `Biquad <-> Adi2EqState` mapper.
//!
//! Bridges `autoeq-core`'s generic [`HardwareEqProfile`] / [`Biquad`] types with
//! `sotf-midi`'s wire-exact [`Adi2EqState`].

use autoeq_core::PeqModel;
use autoeq_core::hardware_eq::{FreqQuantization, HardwareBandSpec, HardwareEqProfile};
use autoeq_core::iir::{Biquad, BiquadFilterType};
use sotf_audio_player_midi::profiles::rme_adi2::{
    Adi2Band, Adi2Band1Type, Adi2Band5Type, Adi2BassTreble, Adi2ChannelEq, Adi2EqState,
    quantize_freq_hz, quantize_gain_half_db, quantize_q_tenths,
};

fn adi2_freq_grid() -> FreqQuantization {
    FreqQuantization::PiecewiseLinear(vec![(2_000.0, 1.0), (20_000.0, 10.0)])
}

fn peq_band_spec(
    slot: usize,
    allowed_types: Vec<BiquadFilterType>,
    variable_shelf_q: bool,
) -> HardwareBandSpec {
    let (freq_min_hz, q_max) = match slot {
        1..=3 => (20.0, 9.9),
        4..=5 => (200.0, 5.0),
        _ => unreachable!("ADI-2 PEQ slot must be 1..=5"),
    };
    HardwareBandSpec {
        label: format!("ADI-2 Band {slot}"),
        allowed_types,
        freq_min_hz,
        freq_max_hz: 20_000.0,
        freq_quantization: adi2_freq_grid(),
        q_min: 0.5,
        q_max,
        q_step: Some(0.1),
        gain_min_db: -12.0,
        gain_max_db: 12.0,
        gain_step_db: Some(0.5),
        variable_shelf_q,
    }
}

fn bass_band_spec() -> HardwareBandSpec {
    HardwareBandSpec {
        label: "ADI-2 Bass".into(),
        allowed_types: vec![BiquadFilterType::Lowshelf],
        freq_min_hz: 20.0,
        freq_max_hz: 150.0,
        freq_quantization: FreqQuantization::PiecewiseLinear(vec![(150.0, 1.0)]),
        q_min: 0.5,
        q_max: 1.5,
        q_step: Some(0.1),
        gain_min_db: -12.0,
        gain_max_db: 12.0,
        gain_step_db: Some(0.5),
        variable_shelf_q: true,
    }
}

fn treble_band_spec() -> HardwareBandSpec {
    HardwareBandSpec {
        label: "ADI-2 Treble".into(),
        allowed_types: vec![BiquadFilterType::Highshelf],
        freq_min_hz: 3_000.0,
        freq_max_hz: 10_000.0,
        freq_quantization: FreqQuantization::PiecewiseLinear(vec![(10_000.0, 10.0)]),
        q_min: 0.5,
        q_max: 1.5,
        q_step: Some(0.1),
        gain_min_db: -12.0,
        gain_max_db: 12.0,
        gain_step_db: Some(0.5),
        variable_shelf_q: true,
    }
}

/// 7-band RME ADI-2 DAC hardware profile: 5 PEQ Peak bands + Bass LowShelf + Treble HighShelf
/// (mapped onto [`PeqModel::PkLsHs`]).
#[must_use]
pub fn adi2_dac_profile_7band() -> HardwareEqProfile {
    HardwareEqProfile {
        id: "rme-adi2-dac-7band".into(),
        peq_model: PeqModel::PkLsHs,
        bands: vec![
            peq_band_spec(1, vec![BiquadFilterType::Peak], false),
            peq_band_spec(2, vec![BiquadFilterType::Peak], false),
            peq_band_spec(3, vec![BiquadFilterType::Peak], false),
            peq_band_spec(4, vec![BiquadFilterType::Peak], false),
            peq_band_spec(5, vec![BiquadFilterType::Peak], false),
            bass_band_spec(),
            treble_band_spec(),
        ],
    }
}

/// 5-band RME ADI-2 DAC PEQ-only hardware profile (leaving Bass/Treble untouched,
/// or used per-channel in stereo Dual EQ mode).
///
/// Supported PEQ models: `pk`, `ls-pk`, `ls-pk-hs`, `hp-pk`, `hp-pk-lp`.
pub fn adi2_dac_profile_5band(peq_model: PeqModel) -> Result<HardwareEqProfile, String> {
    let (b1, b5, var_shelf) = match peq_model {
        PeqModel::Pk => (vec![BiquadFilterType::Peak], vec![BiquadFilterType::Peak], false),
        PeqModel::LsPk => (
            vec![BiquadFilterType::Lowshelf],
            vec![BiquadFilterType::Peak],
            true,
        ),
        PeqModel::LsPkHs => (
            vec![BiquadFilterType::Lowshelf],
            vec![BiquadFilterType::Highshelf],
            true,
        ),
        PeqModel::HpPk => (
            vec![BiquadFilterType::HighpassVariableQ],
            vec![BiquadFilterType::Peak],
            false,
        ),
        PeqModel::HpPkLp => (
            vec![BiquadFilterType::HighpassVariableQ],
            vec![BiquadFilterType::Lowpass],
            false,
        ),
        other => {
            return Err(format!(
                "RME ADI-2 DAC 5-band PEQ does not support peq_model '{other}'; use pk, ls-pk, ls-pk-hs, hp-pk, or hp-pk-lp"
            ));
        }
    };
    Ok(HardwareEqProfile {
        id: format!("rme-adi2-dac-5band-{peq_model}"),
        peq_model,
        bands: vec![
            peq_band_spec(1, b1, var_shelf),
            peq_band_spec(2, vec![BiquadFilterType::Peak], false),
            peq_band_spec(3, vec![BiquadFilterType::Peak], false),
            peq_band_spec(4, vec![BiquadFilterType::Peak], false),
            peq_band_spec(5, b5, var_shelf),
        ],
    })
}

/// 2-band RME ADI-2 DAC shared stereo Bass/Treble profile (`PeqModel::PkLsHs` with 2 filters:
/// index 0 = Bass LowShelf `20..=150 Hz`, index 1 = Treble HighShelf `3000..=10000 Hz`).
#[must_use]
pub fn adi2_dac_bass_treble_profile() -> HardwareEqProfile {
    HardwareEqProfile {
        id: "rme-adi2-dac-bass-treble".into(),
        peq_model: PeqModel::PkLsHs,
        bands: vec![bass_band_spec(), treble_band_spec()],
    }
}

fn is_bass_shelf_candidate(b: &Biquad) -> bool {
    b.filter_type == BiquadFilterType::Lowshelf
        && (20.0 - 1e-3..=150.0 + 1e-3).contains(&b.freq)
        && (0.5 - 1e-3..=1.5 + 1e-3).contains(&b.q)
}

fn is_treble_shelf_candidate(b: &Biquad) -> bool {
    b.filter_type == BiquadFilterType::Highshelf
        && (3_000.0 - 1e-3..=10_000.0 + 1e-3).contains(&b.freq)
        && (0.5 - 1e-3..=1.5 + 1e-3).contains(&b.q)
}

fn biquad_to_adi2_band(
    b: &Biquad,
    f_min: u16,
    f_max: u16,
    q_min_tenths: u8,
    q_max_tenths: u8,
) -> Result<Adi2Band, String> {
    if !b.freq.is_finite() || !b.q.is_finite() || !b.db_gain.is_finite() {
        return Err("non-finite biquad parameter cannot be mapped to RME ADI-2 DAC".into());
    }
    if b.freq < f64::from(f_min) - 1e-3 || b.freq > f64::from(f_max) + 1e-3 {
        return Err(format!(
            "filter frequency {:.2} Hz is outside ADI-2 slot range {f_min}..={f_max} Hz",
            b.freq
        ));
    }
    if b.q < f64::from(q_min_tenths) * 0.1 - 1e-3 || b.q > f64::from(q_max_tenths) * 0.1 + 1e-3 {
        return Err(format!(
            "filter Q {:.3} is outside ADI-2 slot range {:.1}..={:.1}",
            b.q,
            f64::from(q_min_tenths) * 0.1,
            f64::from(q_max_tenths) * 0.1,
        ));
    }
    let is_pass = matches!(
        b.filter_type,
        BiquadFilterType::Highpass
            | BiquadFilterType::HighpassVariableQ
            | BiquadFilterType::Lowpass
    );
    if !is_pass && (b.db_gain < -12.0 - 1e-3 || b.db_gain > 12.0 + 1e-3) {
        return Err(format!(
            "filter gain {:+.2} dB is outside ADI-2 range -12.0..=+12.0 dB",
            b.db_gain
        ));
    }
    let freq_hz = quantize_freq_hz(b.freq, f_min, f_max);
    let q_tenths = quantize_q_tenths(b.q, q_min_tenths, q_max_tenths);
    let gain_half_db = if is_pass {
        0
    } else {
        quantize_gain_half_db(b.db_gain)
    };
    Ok(Adi2Band::new(freq_hz, q_tenths, gain_half_db))
}

fn map_peq5_biquads(filters: &[Biquad]) -> Result<Adi2ChannelEq, String> {
    if filters.len() > 5 {
        return Err(format!(
            "RME ADI-2 DAC PEQ supports at most 5 bands per channel, got {}",
            filters.len()
        ));
    }

    let mut band1: Option<(Adi2Band1Type, &Biquad)> = None;
    let mut band5: Option<(Adi2Band5Type, &Biquad)> = None;
    let mut peaks: Vec<&Biquad> = Vec::new();

    for f in filters {
        match f.filter_type {
            BiquadFilterType::Peak | BiquadFilterType::PeakMatched => peaks.push(f),
            BiquadFilterType::Lowshelf => {
                if band1.is_some() {
                    return Err("RME ADI-2 DAC PEQ supports at most one LowShelf (Band 1)".into());
                }
                band1 = Some((Adi2Band1Type::LowShelf, f));
            }
            BiquadFilterType::Highpass | BiquadFilterType::HighpassVariableQ => {
                if band1.is_some() {
                    return Err("RME ADI-2 DAC PEQ supports at most one HighPass (Band 1)".into());
                }
                band1 = Some((Adi2Band1Type::HighPass, f));
            }
            BiquadFilterType::Highshelf => {
                if band5.is_some() {
                    return Err("RME ADI-2 DAC PEQ supports at most one HighShelf (Band 5)".into());
                }
                band5 = Some((Adi2Band5Type::HighShelf, f));
            }
            BiquadFilterType::Lowpass => {
                if band5.is_none() && f.freq >= 200.0 - 1e-3 && f.q <= 5.0 + 1e-3 {
                    band5 = Some((Adi2Band5Type::HighCut, f));
                } else if band1.is_none() {
                    band1 = Some((Adi2Band1Type::HighCut, f));
                } else {
                    return Err("RME ADI-2 DAC PEQ supports LowPass only on Band 1 or Band 5".into());
                }
            }
            other => {
                return Err(format!(
                    "RME ADI-2 DAC PEQ does not support filter type '{other:?}'"
                ));
            }
        }
    }

    // Sort peaks ascending by frequency so low-frequency / high-Q peaks land in Bands 1..3
    // and >= 200 Hz, Q <= 5.0 peaks land in Bands 4..5.
    peaks.sort_by(|a, b| a.freq.total_cmp(&b.freq));

    // Place peaks into remaining slots.
    let mut eq = Adi2ChannelEq::default();
    let mut slots: [Option<&Biquad>; 5] = [None; 5];
    if let Some((t1, b)) = band1 {
        eq.band1_type = t1;
        slots[0] = Some(b);
    } else {
        eq.band1_type = Adi2Band1Type::Peak;
    }
    if let Some((t5, b)) = band5 {
        eq.band5_type = t5;
        slots[4] = Some(b);
    } else {
        eq.band5_type = Adi2Band5Type::Peak;
    }

    // Assign peaks that REQUIRE Bands 1..3 (freq < 200 Hz or Q > 5.0) first,
    // then fill remaining slots left-to-right.
    let mut low_required = Vec::new();
    let mut flexible = Vec::new();
    for p in peaks {
        if p.freq < 200.0 - 1e-3 || p.q > 5.0 + 1e-3 {
            low_required.push(p);
        } else {
            flexible.push(p);
        }
    }

    for p in low_required {
        let free = (0..3).find(|&idx| slots[idx].is_none()).ok_or_else(|| {
            format!(
                "more than 3 filters require Bands 1..3 (freq < 200 Hz or Q > 5.0); cannot place {:.1} Hz Q={:.2}",
                p.freq, p.q
            )
        })?;
        slots[free] = Some(p);
    }

    for p in flexible {
        let free = (0..5).find(|&idx| slots[idx].is_none()).ok_or_else(|| {
            "RME ADI-2 DAC PEQ exceeded 5 band slots".to_string()
        })?;
        slots[free] = Some(p);
    }

    for (i, maybe_b) in slots.iter().enumerate() {
        if let Some(b) = maybe_b {
            let (f_min, q_max) = if i < 3 { (20, 99) } else { (200, 50) };
            eq.bands[i] = biquad_to_adi2_band(b, f_min, 20_000, 5, q_max)?;
        } else {
            // Keep default neutral 0 dB band in unused slot.
            if i == 0 {
                eq.band1_type = Adi2Band1Type::Peak;
            } else if i == 4 {
                eq.band5_type = Adi2Band5Type::Peak;
            }
        }
    }

    eq.validate().map_err(|e| e.to_string())?;
    Ok(eq)
}

fn extract_optional_bt(
    filters: &[Biquad],
    use_bass_treble: bool,
) -> Result<(Vec<Biquad>, Option<Adi2BassTreble>), String> {
    if !use_bass_treble {
        return Ok((filters.to_vec(), None));
    }
    let mut bass_idx = None;
    let mut treble_idx = None;
    // Prefer trailing shelves (as emitted by PeqModel::PkLsHs), searching from the back.
    for (idx, f) in filters.iter().enumerate().rev() {
        if treble_idx.is_none() && is_treble_shelf_candidate(f) {
            treble_idx = Some(idx);
        } else if bass_idx.is_none() && is_bass_shelf_candidate(f) {
            bass_idx = Some(idx);
        }
    }

    // Only peel off Bass/Treble when >5 filters are present OR at least one B/T shelf was found
    // with non-zero gain.
    let has_bt = bass_idx.is_some() || treble_idx.is_some();
    if !has_bt {
        return Ok((filters.to_vec(), None));
    }

    let mut bt = Adi2BassTreble::default();
    let mut active = false;
    if let Some(bi) = bass_idx {
        bt.bass = biquad_to_adi2_band(&filters[bi], 20, 150, 5, 15)?;
        if bt.bass.gain_half_db != 0 {
            active = true;
        }
    }
    if let Some(ti) = treble_idx {
        bt.treble = biquad_to_adi2_band(&filters[ti], 3_000, 10_000, 5, 15)?;
        if bt.treble.gain_half_db != 0 {
            active = true;
        }
    }
    bt.enabled = active;
    let remaining: Vec<Biquad> = filters
        .iter()
        .enumerate()
        .filter(|(idx, _)| Some(*idx) != bass_idx && Some(*idx) != treble_idx)
        .map(|(_, f)| f.clone())
        .collect();
    Ok((remaining, Some(bt)))
}

/// Convert a single-channel/linked biquad list into an [`Adi2EqState`].
pub fn adi2_state_from_mono_biquads(
    filters: &[Biquad],
    use_bass_treble: bool,
) -> Result<Adi2EqState, String> {
    let (peq_filters, bass_treble) = extract_optional_bt(filters, use_bass_treble)?;
    let left = map_peq5_biquads(&peq_filters)?;
    let state = Adi2EqState {
        eq_enabled: true,
        dual_eq: false,
        left,
        right: None,
        bass_treble,
    };
    state.validate().map_err(|e| e.to_string())?;
    Ok(state)
}

/// Convert a stereo `(left, right)` biquad pair into an [`Adi2EqState`].
///
/// - If both channels carry identical Bass/Treble shelves, they are mapped to the
///   hardware's shared stereo Bass/Treble block.
/// - If L and R carry *different* Bass/Treble shelves when >5 filters are present,
///   an explicit error is returned because ADI-2 DAC Bass/Treble is stereo-shared.
/// - Sets `dual_eq = false` when Left and Right PEQ are identical, `true` otherwise.
pub fn adi2_state_from_stereo_biquads(
    left_filters: &[Biquad],
    right_filters: &[Biquad],
) -> Result<Adi2EqState, String> {
    let want_bt = left_filters.len() > 5
        || right_filters.len() > 5
        || left_filters.iter().any(|f| is_bass_shelf_candidate(f) || is_treble_shelf_candidate(f))
            && right_filters
                .iter()
                .any(|f| is_bass_shelf_candidate(f) || is_treble_shelf_candidate(f));

    let (left_peq_biquads, left_bt) = extract_optional_bt(left_filters, want_bt)?;
    let (right_peq_biquads, right_bt) = extract_optional_bt(right_filters, want_bt)?;

    let shared_bt = match (left_bt, right_bt) {
        (None, None) => None,
        (Some(l), Some(r)) if l == r => Some(l),
        (Some(l), Some(r)) => {
            // If both channels fit inside 5 PEQ bands without B/T, fall back to pure 5-band PEQ.
            if left_filters.len() <= 5 && right_filters.len() <= 5 {
                let left = map_peq5_biquads(left_filters)?;
                let right = map_peq5_biquads(right_filters)?;
                let dual_eq = left != right;
                let state = Adi2EqState {
                    eq_enabled: true,
                    dual_eq,
                    left,
                    right: dual_eq.then_some(right),
                    bass_treble: None,
                };
                state.validate().map_err(|e| e.to_string())?;
                return Ok(state);
            }
            return Err(format!(
                "RME ADI-2 DAC Bass/Treble is stereo-shared and cannot differ between Left ({:?}) and Right ({:?})",
                l, r
            ));
        }
        _ => {
            if left_filters.len() <= 5 && right_filters.len() <= 5 {
                let left = map_peq5_biquads(left_filters)?;
                let right = map_peq5_biquads(right_filters)?;
                let dual_eq = left != right;
                let state = Adi2EqState {
                    eq_enabled: true,
                    dual_eq,
                    left,
                    right: dual_eq.then_some(right),
                    bass_treble: None,
                };
                state.validate().map_err(|e| e.to_string())?;
                return Ok(state);
            }
            return Err(
                "RME ADI-2 DAC Bass/Treble is stereo-shared and must match on both Left and Right channels"
                    .into(),
            );
        }
    };

    let left = map_peq5_biquads(&left_peq_biquads)?;
    let right = map_peq5_biquads(&right_peq_biquads)?;
    let dual_eq = left != right;
    let state = Adi2EqState {
        eq_enabled: true,
        dual_eq,
        left,
        right: dual_eq.then_some(right),
        bass_treble: shared_bt,
    };
    state.validate().map_err(|e| e.to_string())?;
    Ok(state)
}

fn channel_eq_to_biquads(
    eq: &Adi2ChannelEq,
    bt: Option<Adi2BassTreble>,
    sample_rate: f64,
) -> Vec<Biquad> {
    let mut out = Vec::with_capacity(7);
    for (i, band) in eq.bands.iter().enumerate() {
        let ftype = match i {
            0 => match eq.band1_type {
                Adi2Band1Type::Peak => BiquadFilterType::Peak,
                Adi2Band1Type::LowShelf => BiquadFilterType::Lowshelf,
                Adi2Band1Type::HighPass => BiquadFilterType::HighpassVariableQ,
                Adi2Band1Type::HighCut => BiquadFilterType::Lowpass,
            },
            4 => match eq.band5_type {
                Adi2Band5Type::Peak => BiquadFilterType::Peak,
                Adi2Band5Type::HighShelf => BiquadFilterType::Highshelf,
                Adi2Band5Type::HighCut => BiquadFilterType::Lowpass,
            },
            _ => BiquadFilterType::Peak,
        };
        let is_pass = matches!(
            ftype,
            BiquadFilterType::HighpassVariableQ | BiquadFilterType::Lowpass
        );
        if is_pass || band.gain_half_db != 0 {
            out.push(Biquad::new(
                ftype,
                f64::from(band.freq_hz),
                sample_rate,
                band.q(),
                band.gain_db(),
            ));
        }
    }
    if let Some(bt) = bt
        && bt.enabled
    {
        if bt.bass.gain_half_db != 0 {
            out.push(Biquad::new(
                BiquadFilterType::Lowshelf,
                f64::from(bt.bass.freq_hz),
                sample_rate,
                bt.bass.q(),
                bt.bass.gain_db(),
            ));
        }
        if bt.treble.gain_half_db != 0 {
            out.push(Biquad::new(
                BiquadFilterType::Highshelf,
                f64::from(bt.treble.freq_hz),
                sample_rate,
                bt.treble.q(),
                bt.treble.gain_db(),
            ));
        }
    }
    out
}

/// Convert an [`Adi2EqState`] back into `(left_biquads, right_biquads)` at `sample_rate`.
#[must_use]
pub fn adi2_state_to_biquads(state: &Adi2EqState, sample_rate: f64) -> (Vec<Biquad>, Vec<Biquad>) {
    let left = channel_eq_to_biquads(&state.left, state.bass_treble, sample_rate);
    let right = channel_eq_to_biquads(state.effective_right(), state.bass_treble, sample_rate);
    (left, right)
}

/// Compute the peak composite positive EQ gain (dB) across 20..=20000 Hz for L and R.
///
/// Because RME ADI-2 DAC has no preamp field inside its EQ block, callers should
/// advise keeping DAC volume at or below `-adi2_max_positive_gain_db(...)` dBFS.
#[must_use]
pub fn adi2_max_positive_gain_db(state: &Adi2EqState, sample_rate: f64) -> f64 {
    let (left, right) = adi2_state_to_biquads(state, sample_rate);
    let max_hz = (sample_rate * 0.49).min(20_000.0);
    let n = 512usize;
    let log_lo = 20.0_f64.ln();
    let log_hi = max_hz.max(25.0).ln();
    let mut peak = 0.0_f64;
    for ch in [&left, &right] {
        for k in 0..n {
            let t = k as f64 / (n - 1) as f64;
            let f = (log_lo + t * (log_hi - log_lo)).exp();
            let sum_db: f64 = ch.iter().map(|b| b.log_result(f)).sum();
            if sum_db.is_finite() && sum_db > peak {
                peak = sum_db;
            }
        }
    }
    peak
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptimParams;
    use crate::optim::hardware_polish::polish_quantized_candidate;
    use crate::optim::params::setup_bounds;
    use crate::optim::ObjectiveDataBuilder;
    use ndarray::Array1;

    #[test]
    fn setup_bounds_respects_adi2_7band_asymmetric_limits() {
        let mut params = OptimParams::from(&autoeq_core::optim_types::OptimizationConfig::speaker_defaults());
        params.num_filters = 7;
        params.peq_model = PeqModel::PkLsHs;
        params.min_freq = 20.0;
        params.max_freq = 20_000.0;
        params.min_q = 0.5;
        params.max_q = 9.9;
        params.min_db = -12.0;
        params.max_db = 12.0;
        params.hardware_eq = Some(adi2_dac_profile_7band());
        params.quiet = true;

        let (lo, hi) = setup_bounds(&params);
        assert_eq!(lo.len(), 21);
        // Band 4 (index 3) & Band 5 (index 4): freq >= 200 Hz, Q <= 5.0
        for idx in [3usize, 4] {
            let f_lo = 10f64.powf(lo[idx * 3]);
            assert!(f_lo >= 200.0 - 1e-6, "Band {} f_lo={f_lo}", idx + 1);
            assert!(hi[idx * 3 + 1] <= 5.0 + 1e-9, "Band {} q_hi={}", idx + 1, hi[idx * 3 + 1]);
        }
        // Bass (index 5): 20..150 Hz, variable Q 0.5..1.5
        assert!((10f64.powf(lo[15]) - 20.0).abs() < 1e-6);
        assert!((10f64.powf(hi[15]) - 150.0).abs() < 1e-6);
        assert!((lo[16] - 0.5).abs() < 1e-9);
        assert!((hi[16] - 1.5).abs() < 1e-9);
        // Treble (index 6): 3000..10000 Hz, variable Q 0.5..1.5
        assert!((10f64.powf(lo[18]) - 3_000.0).abs() < 1e-6);
        assert!((10f64.powf(hi[18]) - 10_000.0).abs() < 1e-6);
        assert!((lo[19] - 0.5).abs() < 1e-9);
        assert!((hi[19] - 1.5).abs() < 1e-9);
    }

    #[test]
    fn discrete_polish_beats_or_matches_naive_quantization() {
        let profile = adi2_dac_profile_5band(PeqModel::Pk).unwrap();
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 160);
        // Synthesize a target deviation from 2 overlapping continuous peaks off-grid
        // inside Band 1 (20..79 Hz) and Band 2 (20..317 Hz) progressive boxes.
        let target_b1 = Biquad::new(BiquadFilterType::Peak, 62.4, 48_000.0, 2.34, -4.27);
        let target_b2 = Biquad::new(BiquadFilterType::Peak, 92.6, 48_000.0, 1.87, -2.74);
        let dev: Vec<f64> = freqs
            .iter()
            .map(|&f| -(target_b1.log_result(f) + target_b2.log_result(f)))
            .collect();
        let obj = ObjectiveDataBuilder::new(
            freqs.clone(),
            Array1::zeros(freqs.len()),
            Array1::from_vec(dev),
            48_000.0,
            PeqModel::Pk,
            crate::LossType::SpeakerFlat,
        )
        .freq_range(20.0, 20_000.0)
        .min_db(-12.0)
        .max_db(12.0)
        .build()
        .unwrap();

        let mut params = OptimParams::from(&autoeq_core::optim_types::OptimizationConfig::speaker_defaults());
        params.num_filters = 5;
        params.peq_model = PeqModel::Pk;
        params.min_freq = 20.0;
        params.max_freq = 20_000.0;
        params.min_q = 0.5;
        params.max_q = 9.9;
        params.min_db = -12.0;
        params.max_db = 12.0;
        params.hardware_eq = Some(profile.clone());
        params.quiet = true;
        let (lo, hi) = setup_bounds(&params);

        // Continuous slightly-off-grid candidate inside [lo, hi].
        let x_cont = vec![
            62.4_f64.log10(),
            2.34,
            4.27,
            92.6_f64.log10(),
            1.87,
            2.74,
            450.0_f64.log10(),
            1.0,
            0.0,
            1_800.0_f64.log10(),
            1.0,
            0.0,
            8_000.0_f64.log10(),
            1.0,
            0.0,
        ];
        let x_naive = profile.quantize_x(&x_cont);
        let naive_loss = crate::optim::compute_base_fitness(&x_naive, &obj);
        let (x_polished, polished_loss) = polish_quantized_candidate(&x_cont, &lo, &hi, &profile, &obj);
        assert!(
            polished_loss <= naive_loss + 1e-12,
            "polished {polished_loss} should be <= naive {naive_loss}"
        );
        profile.validate_x(&x_polished, 48_000.0).unwrap();
    }

    #[test]
    fn stereo_mapper_extracts_shared_bass_treble_and_detects_dual_eq() {
        let bt_bass = Biquad::new(BiquadFilterType::Lowshelf, 80.0, 48_000.0, 0.9, 3.0);
        let bt_treble = Biquad::new(BiquadFilterType::Highshelf, 6_500.0, 48_000.0, 0.7, -1.5);
        let left = vec![
            Biquad::new(BiquadFilterType::Peak, 62.0, 48_000.0, 5.5, -6.5),
            Biquad::new(BiquadFilterType::Peak, 140.0, 48_000.0, 2.2, -3.0),
            Biquad::new(BiquadFilterType::Peak, 420.0, 48_000.0, 1.5, 2.0),
            Biquad::new(BiquadFilterType::Peak, 1_800.0, 48_000.0, 2.0, -2.5),
            Biquad::new(BiquadFilterType::Peak, 7_200.0, 48_000.0, 1.4, 1.5),
            bt_bass.clone(),
            bt_treble.clone(),
        ];
        let right = vec![
            Biquad::new(BiquadFilterType::Peak, 58.0, 48_000.0, 6.2, -8.0),
            Biquad::new(BiquadFilterType::Peak, 165.0, 48_000.0, 2.0, -2.0),
            Biquad::new(BiquadFilterType::Peak, 500.0, 48_000.0, 1.2, 1.5),
            Biquad::new(BiquadFilterType::Peak, 2_100.0, 48_000.0, 1.8, -1.0),
            Biquad::new(BiquadFilterType::Peak, 8_000.0, 48_000.0, 1.2, 1.0),
            bt_bass,
            bt_treble,
        ];
        let state = adi2_state_from_stereo_biquads(&left, &right).unwrap();
        assert!(state.dual_eq);
        assert!(state.bass_treble.unwrap().enabled);
        assert_eq!(state.bass_treble.unwrap().bass.freq_hz, 80);
        assert_eq!(state.bass_treble.unwrap().treble.freq_hz, 6_500);
        // Round-trip back to biquads preserves count (7 per channel).
        let (l_back, r_back) = adi2_state_to_biquads(&state, 48_000.0);
        assert_eq!(l_back.len(), 7);
        assert_eq!(r_back.len(), 7);

        // Identical L and R produces dual_eq = false.
        let linked = adi2_state_from_stereo_biquads(&left, &left).unwrap();
        assert!(!linked.dual_eq);

        // Conflicting Bass/Treble when >5 filters is refused.
        let mut bad_right = right.clone();
        bad_right[5] = Biquad::new(BiquadFilterType::Lowshelf, 90.0, 48_000.0, 0.9, 2.0);
        assert!(adi2_state_from_stereo_biquads(&left, &bad_right).is_err());
    }
}
