//! CLI value names mapped into export-library domain types.

use clap::builder::{EnumValueParser, TypedValueParser};
use roomeq_workflow::export_formats::ExportFormat;

/// Supported export formats for DSP chain output
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum CliExportFormat {
    /// CamillaDSP YAML configuration
    #[value(name = "camilladsp")]
    CamillaDsp,
    /// Equalizer APO / Peace GUI text format (also works with PipeWire parametric-equalizer module)
    #[value(name = "apo")]
    EqualizerApo,
    /// EasyEffects JSON preset
    #[value(name = "easyeffects")]
    EasyEffects,
    /// Wavelet GraphicEQ text format
    #[value(name = "wavelet")]
    Wavelet,
    /// PipeWire filter-chain SPA-JSON configuration
    #[value(name = "pipewire")]
    PipeWire,
    /// Roon DSP Engine preset (JSON)
    #[value(name = "roon")]
    RoonDsp,
    /// REW Generic EQ reference text for manual entry; REW cannot reload this text.
    #[value(name = "rew")]
    Rew,
    /// Raw normalized biquad coefficients with channel/order metadata
    #[value(name = "coefficients", alias = "biquad-coefficients")]
    BiquadCoefficients,
    /// RME ADI-2 DAC/Pro SysEx (.syx) binary preset / live EQ payload
    #[value(name = "rme-adi2")]
    RmeAdi2,
    /// RME TotalMix FX Room EQ (.tmreq) XML preset (UFX+, UFX II/III, UCX II, 802 FS)
    #[value(name = "rme-totalmix")]
    RmeTotalMix,
}

pub(crate) fn parser() -> impl TypedValueParser<Value = ExportFormat> {
    EnumValueParser::<CliExportFormat>::new().map(|value| match value {
        CliExportFormat::CamillaDsp => ExportFormat::CamillaDsp,
        CliExportFormat::EqualizerApo => ExportFormat::EqualizerApo,
        CliExportFormat::EasyEffects => ExportFormat::EasyEffects,
        CliExportFormat::Wavelet => ExportFormat::Wavelet,
        CliExportFormat::PipeWire => ExportFormat::PipeWire,
        CliExportFormat::RoonDsp => ExportFormat::RoonDsp,
        CliExportFormat::Rew => ExportFormat::Rew,
        CliExportFormat::BiquadCoefficients => ExportFormat::BiquadCoefficients,
        CliExportFormat::RmeAdi2 => ExportFormat::RmeAdi2,
        CliExportFormat::RmeTotalMix => ExportFormat::RmeTotalMix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_spellings_and_coefficient_alias_keep_domain_values() {
        for (name, expected) in [
            ("camilladsp", ExportFormat::CamillaDsp),
            ("apo", ExportFormat::EqualizerApo),
            ("easyeffects", ExportFormat::EasyEffects),
            ("wavelet", ExportFormat::Wavelet),
            ("pipewire", ExportFormat::PipeWire),
            ("roon", ExportFormat::RoonDsp),
            ("rew", ExportFormat::Rew),
            ("coefficients", ExportFormat::BiquadCoefficients),
            ("biquad-coefficients", ExportFormat::BiquadCoefficients),
            ("rme-adi2", ExportFormat::RmeAdi2),
            ("rme-totalmix", ExportFormat::RmeTotalMix),
        ] {
            let command = clap::Command::new("roomeq").arg(
                clap::Arg::new("format")
                    .long("export-format")
                    .value_parser(parser()),
            );
            let matches = command
                .try_get_matches_from(["roomeq", "--export-format", name])
                .unwrap();
            assert_eq!(matches.get_one::<ExportFormat>("format"), Some(&expected));
        }
    }
}
