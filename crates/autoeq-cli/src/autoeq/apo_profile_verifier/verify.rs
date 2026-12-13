use super::helpers::MAX_VERIFIED_TEXT_BYTES;
use super::helpers::core_coefficients;
use super::helpers::emitted_kind;
use super::helpers::is_shelf;
use super::helpers::max_transfer_delta_db;
use super::helpers::response_magnitude;
use super::helpers::source_shelf_coefficients;
use super::parse::parse_filter;
use super::parse::parse_preamp;
use super::types::SourceShelfCheck;
use super::types::VerifiedApoFilterFields;
use super::types::VerifiedApoText;
use autoeq::iir::{Biquad, DEFAULT_Q_HIGH_LOW_PASS};
use autoeq::workflow::{
    PROFILED_APO_SHELF_COEFFICIENT_EPSILON_MULTIPLIER, PROFILED_APO_SHELF_MAX_TRANSFER_DELTA_DB,
};

/// Verifies emitted APO text against the caller-approved serialized filters.
///
/// The parser accepts only the formatter subset checked for profiled output. It
/// does not claim to be an Equalizer APO parser or to verify installation,
/// device selection, channel routing, or runtime behavior. Routing is inherited
/// from the surrounding Equalizer APO configuration. Shelf output uses only
/// LSC/HSC at 12 dB/octave and is checked against equations from the frozen
/// Equalizer APO source revision. This is a local source-derived verification,
/// not a check with the consumer parser or runtime.
pub(in super::super) fn verify_emitted_apo_text(
    contents: &[u8],
    sample_rate_hz: f64,
    expected_filters: &[Biquad],
    expected_preamp_db: f64,
    frequencies_hz: &[f64],
) -> Result<VerifiedApoText, String> {
    if contents.len() > MAX_VERIFIED_TEXT_BYTES {
        return Err("profiled APO text exceeds the 1 MiB verification limit".into());
    }
    if !contents.ends_with(b"\n") || contents.contains(&b'\r') {
        return Err("profiled APO text must use the emitted LF line format".into());
    }
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err("profiled APO verification sample rate must be finite and positive".into());
    }
    if !expected_preamp_db.is_finite() || expected_preamp_db > 0.0 {
        return Err("profiled APO preamp must be finite and non-positive".into());
    }
    if frequencies_hz.is_empty() {
        return Err("profiled APO transfer comparison requires frequencies".into());
    }
    for &frequency_hz in frequencies_hz {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 || frequency_hz >= sample_rate_hz / 2.0
        {
            return Err("profiled APO transfer comparison has an invalid frequency".into());
        }
    }

    let text = std::str::from_utf8(contents)
        .map_err(|_| "profiled APO text must be valid UTF-8".to_string())?;
    let mut parsed_preamp = None;
    let mut parsed_filters = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.trim() != line {
            return Err(format!(
                "profiled APO line {} has non-canonical surrounding whitespace",
                line_index + 1
            ));
        }
        if line.starts_with("Preamp:") {
            if parsed_preamp.is_some() || !parsed_filters.is_empty() {
                return Err("profiled APO text must have one preamp before all filters".into());
            }
            parsed_preamp = Some(parse_preamp(line)?);
            continue;
        }
        if line.starts_with("Filter ") {
            if parsed_preamp.is_none() {
                return Err("profiled APO filter appears before its explicit preamp".into());
            }
            let filter = parse_filter(line)?;
            parsed_filters.push(filter);
            continue;
        }
        return Err(format!(
            "profiled APO line {} contains an unsupported command or routing directive",
            line_index + 1
        ));
    }

    let parsed_preamp = parsed_preamp.ok_or_else(|| {
        "profiled APO text must contain one explicit preamp before its filters".to_string()
    })?;
    if parsed_preamp > 0.0 || parsed_preamp != expected_preamp_db {
        return Err("emitted APO preamp does not match the approved profile value".into());
    }
    if parsed_filters.len() != expected_filters.len() {
        return Err("emitted APO filter count does not match the approved profile".into());
    }

    let mut expected = expected_filters.to_vec();
    expected.sort_by(|left, right| left.freq.total_cmp(&right.freq));
    let mut realized_filters = Vec::with_capacity(parsed_filters.len());
    let mut emitted_filters = Vec::with_capacity(parsed_filters.len());
    let mut max_shelf_scaled_coefficient_delta = 0.0_f64;
    let mut max_shelf_source_transfer_delta_db = 0.0_f64;
    let mut previous_frequency_hz = 0.0;
    for (index, (parsed, approved)) in parsed_filters.iter().zip(&expected).enumerate() {
        if parsed.index != index + 1 {
            return Err("emitted APO filter numbers must be contiguous and start at one".into());
        }
        if parsed.frequency_hz < previous_frequency_hz {
            return Err("emitted APO filters are not ordered by ascending frequency".into());
        }
        previous_frequency_hz = parsed.frequency_hz;

        let (expected_kind, expected_has_gain, expected_has_q, expected_slope) =
            emitted_kind(approved)?;
        if parsed.kind != expected_kind
            || parsed.frequency_hz != approved.freq
            || parsed.gain_db.is_some() != expected_has_gain
            || parsed.q.is_some() != expected_has_q
            || parsed.slope_db_per_octave != expected_slope
        {
            return Err(format!(
                "emitted APO filter {} does not match the approved profile fields",
                index + 1
            ));
        }
        if !approved.srate.is_finite()
            || (approved.srate - sample_rate_hz).abs()
                > approved.srate.abs().max(sample_rate_hz.abs()) * 1e-12
            || !approved.freq.is_finite()
            || approved.freq <= 0.0
            || approved.freq >= sample_rate_hz / 2.0
            || !approved.q.is_finite()
            || approved.q <= 0.0
            || !approved.db_gain.is_finite()
        {
            return Err(format!(
                "approved APO filter {} is invalid at the verification sample rate",
                index + 1
            ));
        }

        let realized_gain_db = match parsed.gain_db {
            Some(value) if value == approved.db_gain => value,
            None if approved.db_gain == 0.0 => 0.0,
            _ => {
                return Err(format!(
                    "emitted APO filter {} gain does not match the approved profile",
                    index + 1
                ));
            }
        };
        let realized_q = match parsed.q {
            Some(value) if value == approved.q => value,
            None if is_shelf(approved.filter_type)
                && (approved.q - DEFAULT_Q_HIGH_LOW_PASS).abs() <= f64::EPSILON =>
            {
                DEFAULT_Q_HIGH_LOW_PASS
            }
            None if approved.q == DEFAULT_Q_HIGH_LOW_PASS => approved.q,
            _ => {
                return Err(format!(
                    "emitted APO filter {} Q does not match the approved profile",
                    index + 1
                ));
            }
        };
        let realized_filter = Biquad::new(
            approved.filter_type,
            parsed.frequency_hz,
            sample_rate_hz,
            realized_q,
            realized_gain_db,
        );
        if expected_slope.is_some() {
            let check = verify_source_shelf_semantics(
                expected_kind,
                parsed.frequency_hz,
                realized_gain_db,
                sample_rate_hz,
                &realized_filter,
                frequencies_hz,
            )?;
            max_shelf_scaled_coefficient_delta =
                max_shelf_scaled_coefficient_delta.max(check.scaled_coefficient_delta);
            max_shelf_source_transfer_delta_db =
                max_shelf_source_transfer_delta_db.max(check.max_transfer_delta_db);
        }
        emitted_filters.push(VerifiedApoFilterFields {
            kind: parsed.kind.clone(),
            frequency_hz: parsed.frequency_hz,
            gain_db: parsed.gain_db,
            q: parsed.q,
            slope_db_per_octave: parsed.slope_db_per_octave,
            frequency_convention: expected_slope.map(|_| "center_frequency_fc"),
        });
        realized_filters.push(realized_filter);
    }

    let max_transfer_delta_db = max_transfer_delta_db(
        frequencies_hz,
        &realized_filters,
        &expected,
        parsed_preamp,
        expected_preamp_db,
    )?;
    if max_transfer_delta_db != 0.0 {
        return Err(format!(
            "emitted APO transfer differs from the approved profile by {max_transfer_delta_db} dB"
        ));
    }

    Ok(VerifiedApoText {
        #[cfg(test)]
        filters: realized_filters,
        emitted_filters,
        preamp_db: parsed_preamp,
        sample_rate_hz,
        max_transfer_delta_db,
        max_shelf_scaled_coefficient_delta,
        max_shelf_source_transfer_delta_db,
    })
}

pub(super) fn verify_source_shelf_semantics(
    kind: &str,
    frequency_hz: f64,
    gain_db: f64,
    sample_rate_hz: f64,
    core_filter: &Biquad,
    comparison_frequencies_hz: &[f64],
) -> Result<SourceShelfCheck, String> {
    let source = source_shelf_coefficients(kind, frequency_hz, gain_db, sample_rate_hz)?;
    let core_coefficients = core_coefficients(core_filter);
    if core_coefficients.iter().any(|value| !value.is_finite()) {
        return Err("profiled APO core shelf coefficients are non-finite".into());
    }
    let scale = source
        .iter()
        .chain(core_coefficients.iter())
        .fold(1.0_f64, |maximum, value| maximum.max(value.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return Err("profiled APO shelf coefficient scale is invalid".into());
    }
    let max_coefficient_delta = source
        .iter()
        .zip(core_coefficients)
        .map(|(source, core)| (source - core).abs())
        .fold(0.0_f64, f64::max);
    let scaled_coefficient_delta = max_coefficient_delta / scale;
    let coefficient_limit =
        f64::EPSILON * f64::from(PROFILED_APO_SHELF_COEFFICIENT_EPSILON_MULTIPLIER);
    if !scaled_coefficient_delta.is_finite() || scaled_coefficient_delta > coefficient_limit {
        return Err(format!(
            "profiled APO {kind} shelf coefficients exceed the source-derived bound: scaled delta {scaled_coefficient_delta:e}, limit {coefficient_limit:e}"
        ));
    }

    let mut max_transfer_delta_db = 0.0_f64;
    for &frequency in comparison_frequencies_hz {
        let source_magnitude = response_magnitude(&source, frequency, sample_rate_hz)?;
        let core_magnitude = response_magnitude(&core_coefficients, frequency, sample_rate_hz)?;
        let delta_db = (20.0 * core_magnitude.log10() - 20.0 * source_magnitude.log10()).abs();
        if !delta_db.is_finite() {
            return Err("profiled APO source shelf response difference is non-finite".into());
        }
        max_transfer_delta_db = max_transfer_delta_db.max(delta_db);
    }
    if max_transfer_delta_db > PROFILED_APO_SHELF_MAX_TRANSFER_DELTA_DB {
        return Err(format!(
            "profiled APO {kind} shelf sampled source transfer delta {max_transfer_delta_db:e} dB exceeds {:.1e} dB",
            PROFILED_APO_SHELF_MAX_TRANSFER_DELTA_DB
        ));
    }
    Ok(SourceShelfCheck {
        scaled_coefficient_delta,
        max_transfer_delta_db,
    })
}
