# roomeq-export

Pure external-format rendering and package construction for RoomEQ DSP graphs.

## Ownership

- Owns CamillaDSP, Equalizer APO, PipeWire, Roon, REW, Wavelet, EasyEffects, coefficient, and sidecar packaging.
- Returns deterministic in-memory package members; it does not perform production filesystem I/O or optimization.

## Testing

Run `just qa-export-portable` for the library and integration tests. Run the receiving processor when changing a format.

To compare presets from two acoustic QA runs, use `roomeq-qa-acoustic verify-identities REPORT.json` on each report alongside its retained bundles. Each row gives the original and current DSP hashes. For a routed case, play both saved presets through the same receiver and compare the signed output from each input. [Commands and 2.1 control](../../qa/pilot/acoustic-baseline-diagnosis.md#when-a-routing-advisory-changes-the-dsp-hash)

| Command | What it checks |
|---|---|
| `just qa-export-coefficients` | Plays signed stereo impulses through the CLI’s normalized coefficient files at 44.1, 48 and 96 kHz. A separate phase check recovers unequal fractional delays. Both checks run in `just qa-export-portable`. |
| `just qa-export-camilladsp` | CamillaDSP renders the routed, IIR and FIR fixtures. A stereo-to-sub test checks physical trim, output protection, sign and delay at 44.1, 48 and 96 kHz with separate, simultaneous and cancelling inputs. |
| `just qa-export-camilladsp-stereo-delays <nightly.json>` | Verifies the manifest and frozen source hashes, plays both speakers, and compares magnitude, phase, channel isolation and declared latency at 48 kHz. Both nightly CI workflows run this against their retained acoustic bundles. |
| `just qa-export-pipewire` | A private PipeWire graph plays the emitted filters and channel routes. |
| `just qa-export-easyeffects` | Stock EasyEffects imports the presets and plays signed stereo impulses and tones. Docker supplies the Ubuntu receiver on Linux or macOS. |
| `just qa-export-equalizer-apo-wine` | Equalizer APO 1.4.2 processes stereo and six-channel WAVs in an isolated Wine container. The checks cover three rates, polarity, fractional delay, LR24/LR48 crossovers and two signed stereo-to-LFE mixes with silent mains. |
| `just qa-export-equalizer-apo` | Runs the same sample comparisons with Benchmark.exe on Windows or in the designated Windows UTM guest. |

The EasyEffects run saves the imported presets, receiver versions, signed speaker impulses, three tone readings per side and fault controls under `target/qa/easyeffects/run-*/receiver/`. The stereo cases include a saved two-speaker solve, a gain-only fallback, different band counts and either speaker using all 32 slots while its partner has none. The controls remove the active equalizer, alter shelf Q, swap the two filter banks, reverse balance and erase a small stereo trim. Failed audio comparisons retain the complete speaker recording. The adjacent `stock-delay/timing.json` records a separate measurement of the distribution's delay effect. [Receiver and stimulus](../../scripts/check_easyeffects_playback.py) · [Frozen two-speaker processing](tests/harness_fixtures/easyeffects_dense_stereo.json)

The coefficient run saves its source graphs and presets under `target/qa/biquad-stereo/run-*/`. The adjacent `playback.json` contains diagnostics and per-channel comparisons. The fractional-delay results describe the ideal delay encoded in the file. A receiving device can be measured separately to characterize its interpolation and latency.

The APO run saves the source graph, emitted preset, input WAV, output WAV, benchmark logs and signed sample comparison under `target/qa/equalizer-apo/`. Set `ROOMEQ_EQUALIZER_APO_QA_ROOT` to choose another directory for the Wine results. The Wine lane requires Docker with BuildKit and Linux x64 execution. The image build verifies the stock x64 installer's SHA-256 and extracts the benchmark. For a locally cached copy, set `ROOMEQ_EQUALIZER_APO_INSTALLER` to the path to `EqualizerAPO-x64-1.4.2.exe`. Each playback runs offline in a fresh Wine prefix and streams its two fixture files into the container. [Official release](https://sourceforge.net/projects/equalizerapo/files/1.4.2/) · [How the benchmark exercises the audio engine](https://sourceforge.net/p/equalizerapo/wiki/Developer%20documentation/)
