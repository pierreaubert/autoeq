//! Workflow-owned WAV decoding helpers.

use std::path::Path;

#[derive(Debug)]
pub(crate) struct DecodedMonoWav {
    pub(crate) samples: Vec<f32>,
    pub(crate) sample_rate: u32,
}

const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

struct RiffWaveHeader<'a> {
    is_ieee_float: bool,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    data: &'a [u8],
}

fn parse_riff_wave<'a>(path: &Path, bytes: &'a [u8]) -> Result<Option<RiffWaveHeader<'a>>, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Ok(None);
    }

    let mut fmt_chunk: Option<&[u8]> = None;
    let mut data_chunk: Option<&[u8]> = None;
    let mut offset = 12usize;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let payload_start = offset + 8;
        let Some(payload_end) = payload_start.checked_add(chunk_size) else {
            return Err(format!(
                "WAV '{}' has a malformed chunk size",
                path.display()
            ));
        };
        if payload_end > bytes.len() {
            return Err(format!("WAV '{}' has a truncated chunk", path.display()));
        }
        if chunk_id == b"fmt " {
            fmt_chunk = Some(&bytes[payload_start..payload_end]);
        } else if chunk_id == b"data" && data_chunk.is_none() {
            data_chunk = Some(&bytes[payload_start..payload_end]);
        }
        offset = payload_end.saturating_add(chunk_size & 1);
    }

    let Some(fmt) = fmt_chunk else {
        return Ok(None);
    };
    if fmt.len() < 16 {
        return Err(format!("WAV '{}' has an invalid fmt chunk", path.display()));
    }

    let format_tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
    let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);

    let is_ieee_float = format_tag == WAVE_FORMAT_IEEE_FLOAT
        || (format_tag == WAVE_FORMAT_EXTENSIBLE
            && fmt.len() >= 40
            && fmt[24..40] == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);

    let Some(data) = data_chunk else {
        return Ok(None);
    };

    Ok(Some(RiffWaveHeader {
        is_ieee_float,
        channels,
        sample_rate,
        block_align,
        bits_per_sample,
        data,
    }))
}

fn decode_ieee_f64_first_channel(
    path: &Path,
    header: &RiffWaveHeader<'_>,
) -> Result<DecodedMonoWav, String> {
    let channels = usize::from(header.channels);
    if channels == 0 || header.sample_rate == 0 {
        return Err(format!("WAV '{}' has an invalid format", path.display()));
    }
    let expected_block_align = channels
        .checked_mul(8)
        .ok_or_else(|| format!("WAV '{}' has an invalid channel count", path.display()))?;
    if usize::from(header.block_align) != expected_block_align {
        return Err(format!(
            "WAV '{}' has an invalid 64-bit float block alignment",
            path.display()
        ));
    }
    if header.data.is_empty() {
        return Err(format!("WAV '{}' contains no samples", path.display()));
    }
    if !header.data.len().is_multiple_of(expected_block_align) {
        return Err(format!(
            "WAV '{}' has truncated 64-bit float frame data",
            path.display()
        ));
    }

    let frame_count = header.data.len() / expected_block_align;
    let mut samples = Vec::with_capacity(frame_count);
    for frame in header.data.chunks_exact(expected_block_align) {
        let mut ch0 = None;
        for (ch_idx, sample_bytes) in frame.as_chunks::<8>().0.iter().enumerate() {
            let sample = f64::from_le_bytes(*sample_bytes);
            if !sample.is_finite() {
                return Err(format!(
                    "WAV '{}' contains non-finite float samples",
                    path.display()
                ));
            }
            let sample_f32 = sample as f32;
            if !sample_f32.is_finite() {
                return Err(format!(
                    "WAV '{}' contains float sample overflowing f32",
                    path.display()
                ));
            }
            if ch_idx == 0 {
                ch0 = Some(sample_f32);
            }
        }
        samples.push(ch0.expect("channels > 0 guarantees first channel"));
    }

    Ok(DecodedMonoWav {
        samples,
        sample_rate: header.sample_rate,
    })
}

/// Decode the first channel of a WAV resource as normalized `f32` samples.
pub(crate) fn decode_first_channel(path: &Path) -> Result<DecodedMonoWav, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Failed to open WAV '{}': {error}", path.display()))?;
    if let Some(header) = parse_riff_wave(path, &bytes)?
        && header.is_ieee_float
    {
        if header.bits_per_sample == 64 {
            return decode_ieee_f64_first_channel(path, &header);
        }
        if header.bits_per_sample != 32 {
            return Err(format!(
                "WAV '{}' has unsupported float bit depth {}",
                path.display(),
                header.bits_per_sample
            ));
        }
    }

    let reader = hound::WavReader::new(std::io::Cursor::new(&bytes))
        .map_err(|error| format!("Failed to open WAV '{}': {error}", path.display()))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 || spec.sample_rate == 0 || spec.bits_per_sample == 0 {
        return Err(format!("WAV '{}' has an invalid format", path.display()));
    }

    let frame_capacity = reader.len() as usize / channels;
    let mut samples = Vec::with_capacity(frame_capacity);
    match spec.sample_format {
        hound::SampleFormat::Float => {
            let mut ch_idx = 0usize;
            let mut frame_ch0 = 0.0_f32;
            for sample_res in reader.into_samples::<f32>() {
                let sample = sample_res.map_err(|error| {
                    format!("Failed to decode WAV '{}': {error}", path.display())
                })?;
                if !sample.is_finite() {
                    return Err(format!(
                        "WAV '{}' contains non-finite float samples",
                        path.display()
                    ));
                }
                if ch_idx == 0 {
                    frame_ch0 = sample;
                }
                ch_idx += 1;
                if ch_idx == channels {
                    samples.push(frame_ch0);
                    ch_idx = 0;
                }
            }
        }
        hound::SampleFormat::Int => {
            let full_scale = 1_i64
                .checked_shl(u32::from(spec.bits_per_sample - 1))
                .ok_or_else(|| format!("WAV '{}' has unsupported bit depth", path.display()))?;
            let scale = 1.0 / full_scale as f32;
            let mut ch_idx = 0usize;
            let mut frame_ch0 = 0.0_f32;
            for sample_res in reader.into_samples::<i32>() {
                let sample = sample_res.map_err(|error| {
                    format!("Failed to decode WAV '{}': {error}", path.display())
                })?;
                if ch_idx == 0 {
                    frame_ch0 = sample as f32 * scale;
                }
                ch_idx += 1;
                if ch_idx == channels {
                    samples.push(frame_ch0);
                    ch_idx = 0;
                }
            }
        }
    }
    if samples.is_empty() {
        return Err(format!("WAV '{}' contains no samples", path.display()));
    }

    Ok(DecodedMonoWav {
        samples,
        sample_rate: spec.sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_only_the_first_channel() {
        let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(file.path(), spec).unwrap();
        for sample in [0.25_f32, -0.25, 0.5, -0.5] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();

        let decoded = decode_first_channel(file.path()).unwrap();

        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.samples, vec![0.25, 0.5]);
    }

    #[test]
    fn decodes_integer_samples_normalized_to_full_scale() {
        let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(file.path(), spec).unwrap();
        for sample in [0_i16, i16::MAX / 2, -i16::MAX / 2] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();

        let decoded = decode_first_channel(file.path()).unwrap();

        assert_eq!(decoded.samples.len(), 3);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-4);
        assert!((decoded.samples[2] + 0.5).abs() < 1e-4);
    }

    #[test]
    fn missing_file_is_an_error_not_a_panic() {
        let missing = Path::new("/nonexistent/definitely_missing.wav");
        assert!(decode_first_channel(missing).is_err());
    }

    #[test]
    fn empty_wav_is_rejected() {
        let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let writer = hound::WavWriter::create(file.path(), spec).unwrap();
        writer.finalize().unwrap();

        let error = decode_first_channel(file.path()).unwrap_err();
        assert!(
            error.contains("no samples"),
            "empty WAV should be reported as such, got: {error}"
        );
    }

    fn write_raw_float_wav(
        path: &Path,
        extensible: bool,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        data: &[u8],
    ) {
        let fmt_size: u32 = if extensible { 40 } else { 16 };
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * u32::from(block_align);
        let data_size = data.len() as u32;
        let pad = data.len() & 1;
        let riff_size = 4 + (8 + fmt_size) + (8 + data_size + pad as u32);

        let mut bytes = Vec::with_capacity((riff_size + 8) as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");

        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&fmt_size.to_le_bytes());
        let format_tag: u16 = if extensible {
            WAVE_FORMAT_EXTENSIBLE
        } else {
            WAVE_FORMAT_IEEE_FLOAT
        };
        bytes.extend_from_slice(&format_tag.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
        if extensible {
            bytes.extend_from_slice(&22_u16.to_le_bytes());
            bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
            bytes.extend_from_slice(&0_u32.to_le_bytes());
            bytes.extend_from_slice(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
        }

        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_size.to_le_bytes());
        bytes.extend_from_slice(data);
        if pad == 1 {
            bytes.push(0);
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn decodes_64_bit_ieee_float_wav_standard_and_extensible() {
        let samples = [0.25_f64, -0.75, 0.5, -0.125];
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        for extensible in [false, true] {
            let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
            write_raw_float_wav(file.path(), extensible, 2, 96_000, 64, &data);

            let decoded = decode_first_channel(file.path()).unwrap();
            assert_eq!(decoded.sample_rate, 96_000);
            assert_eq!(decoded.samples, vec![0.25_f32, 0.5_f32]);
        }
    }

    #[test]
    fn rejects_non_finite_32_bit_float_samples() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = hound::WavWriter::create(file.path(), spec).unwrap();
            writer.write_sample(0.25_f32).unwrap();
            writer.write_sample(bad).unwrap();
            writer.finalize().unwrap();

            let err = decode_first_channel(file.path()).unwrap_err();
            assert!(err.contains("non-finite"), "got: {err}");
        }
    }

    #[test]
    fn rejects_non_finite_and_overflowing_64_bit_float_samples() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e40_f64] {
            let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
            let data: Vec<u8> = [0.5_f64, bad]
                .iter()
                .flat_map(|s| s.to_le_bytes())
                .collect();
            write_raw_float_wav(file.path(), false, 1, 48_000, 64, &data);

            let err = decode_first_channel(file.path()).unwrap_err();
            assert!(
                err.contains("non-finite") || err.contains("overflowing"),
                "got: {err}"
            );
        }
    }

    #[test]
    fn rejects_unsupported_float_bit_depth() {
        let file = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
        let data = [0_u8; 4];
        write_raw_float_wav(file.path(), false, 1, 48_000, 16, &data);

        let err = decode_first_channel(file.path()).unwrap_err();
        assert!(err.contains("unsupported float bit depth 16"), "got: {err}");
    }
}
