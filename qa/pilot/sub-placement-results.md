# Does a second subwoofer belong in a different position?

**One room warrants testing the proposed position at the rig. The other warrants keeping the starting position.** With independent gain, delay and one EQ filter per output, the training-selected position reduced the worst reserved microphone’s error from 7.80 to 4.91 dB in the multichannel room (MC). In the listening room (LS), it reduced training error but increased the worst reserved error from 8.81 to 9.73 dB. Both fits had the same digital drive budget. RoomEQ should show the comparison for each protected area and request a check after the move. [Frozen protocol](sub-placement-preregistration.md) · [Authors’ dataset and acquisition paper](https://zenodo.org/records/11098543)

## Decisions in the two rooms

Each comparison keeps source 1. The fixed pair uses source 2 as its partner. The selected partner is chosen on 30 fitting microphone traces. Evaluation uses 150 separately acquired traces per room across two areas and five array positions per area. Positive changes below mean lower error. The endpoint is the maximum, across microphones, of the RMS error over 25 frequencies from 30 to 120 Hz. Each room uses one flat target and one level reference for all settings.

| Room and controller | Selected partner | Training RMS, fixed → selected | Reserved RMS, fixed → selected | Change in area 1 | Change in area 2 |
|---|---:|---:|---:|---:|---:|
| MC, equal gains | 5 | 8.53 → 6.13 | 11.20 → 9.29 | −2.73 | +5.47 |
| MC, shared EQ | 5 | 8.53 → 6.13 | 11.20 → 9.29 | −2.73 | +5.47 |
| MC, independent gains and delay | 5 | 6.00 → 5.25 | 9.03 → 8.88 | +0.15 | +1.85 |
| MC, independent gains, delay and EQ | 8 | 5.64 → 4.43 | 7.80 → 4.91 | +2.88 | +3.43 |
| LS, equal gains | 4 | 10.14 → 9.34 | 10.52 → 11.73 | −1.21 | −1.39 |
| LS, shared EQ | 4 | 10.14 → 9.34 | 10.52 → 11.73 | −1.21 | −1.39 |
| LS, independent gains and delay | 6 | 7.59 → 6.70 | 8.64 → 8.57 | +0.07 | +1.06 |
| LS, independent gains, delay and EQ | 6 | 7.26 → 6.65 | 8.81 → 9.73 | +0.25 | −1.93 |

In MC the selected full controller sent 25% gain to source 1 and 75% to source 8. Source 8 received a 4 ms delay and a −6 dB, Q 1 cut at 90 Hz. The worst single-frequency shortfall fell from 27.92 to 13.61 dB. Median output relative to target moved from −1.79 to +1.69 dB. The largest microphone RMS in each of the five evaluation blocks was **4.91, 4.12, 4.67, 4.34, 4.44 dB** in area 1 and **3.88, 4.37, 4.16, 4.13, 3.99 dB** in area 2. The single-source control gave 8.92 dB worst RMS.

In LS the full controller sent 75% gain to source 1 and 25% to source 6 with the same 90 Hz cut and zero delay. At area 2, position 4, microphone 10, the 120 Hz shortfall reached 42.48 dB. The fixed pair’s largest shortfall was 30.30 dB. Median output moved from −1.96 to −2.23 dB. The five block maxima were **8.25, 7.08, 6.98, 8.56, 6.92 dB** and **7.11, 6.79, 6.33, 9.73, 5.80 dB**. Even the 0.07 dB gain-and-delay improvement left its 8.57 dB worst error above the single-source control’s 8.49 dB. There are no same-position repeatability estimates for these comparisons. A field operator would need repeat takes and a noise measurement to interpret the deep null.

## Can the training data tell the operator which move to try?

The synthetic control pooled microphones and frequencies. A 5 ms delay applied to a spatially identical source then yielded an independence score of 0.477. Computing the angle between source columns separately at each frequency gives zero. The implementation reports both the complex result and the lower bound obtainable from magnitudes. One microphone or a silent source leaves the comparison unassessed. [Analytic regression](../../scripts/test_roomeq_research_controls.py)

For each measured pair, the table gives the median training independence over the 25 frequencies and the reserved RMS benefit of independent settings over shared EQ **on that same pair**. A value near one means the two sources produce strongly different spatial patterns at that frequency. The statistic discards source level. It cannot say which combination has enough output to reach the target.

| Partner | MC complex / magnitude lower bound | MC control benefit (dB) | LS complex / magnitude lower bound | LS control benefit (dB) |
|---|---:|---:|---:|---:|
| 2 | 0.220 / 0.078 | 3.40 | 0.623 / 0.126 | 1.71 |
| 3 | 0.263 / 0.084 | 2.98 | 0.472 / 0.116 | 4.33 |
| 4 | 0.552 / 0.111 | 2.28 | 0.482 / 0.168 | 2.76 |
| 5 | 0.431 / 0.134 | 0.42 | 0.557 / 0.124 | 5.36 |
| 6 | 0.269 / 0.073 | 7.53 | 0.272 / 0.118 | 0.24 |
| 7 | 0.105 / 0.033 | 8.69 | 0.645 / 0.192 | 4.81 |
| 8 | 0.459 / 0.106 | 5.71 | 0.270 / 0.067 | 5.38 |

The seven-pair Spearman correlations were −0.536 in MC and −0.071 in LS. The pairs share the first source, array and target. These results give no basis for ranking placements by the independence statistic alone. Report the best protected-area change, its output cost and the measurement that would reverse the decision. Keep automatic placement selection behind field validation.

## Check what the exported preset plays

The backend regression retains the worst microphone of each full-controller layout. It tests both layouts at both protected microphones in each room, using the same four exported channel chains and eight acoustic comparisons on every run. A second calculation reads the original time samples with SciPy’s polynomial frequency-response evaluator and reconstructs each layout’s worst RMS within 0.00000001 dB. The small checked-in fixture retains source-file hashes, complex transfer values and attribution under CC BY 4.0. CI uses this fixture without downloading the archive. [Fixture](../../crates/roomeq-export/tests/harness_fixtures/sub_placement_48k.json) · [Extractor](../../scripts/freeze_sub_placement_playback.py)

The first CamillaDSP 4.1.3 run failed because the exporter rounded a channel trim to two decimal places. A programmed 0.75 multiplier became 0.7498942. Portable readback also exposed rounding of routed mixer gains at six decimal places. Both emit the stored value. The corrected CamillaDSP test sends separate signed-32-bit impulses to the two channels at 48 kHz and decodes the output samples. Combining those electrical transfers with each measured acoustic path reproduced all eight scores within **0.000011 dB**. Exchanging the two decoded output paths moved at least one protected score by **1.875 dB in MC and 4.588 dB in LS**. This verifies the two output chains in software. The experiment still needs physical connector identification and a new sweep after moving the cabinet. [Actual player test](../../crates/roomeq-export/src/tests/conformance/mixed_playback.rs) · [Rounding fault](../../qa/mutants/camilladsp_gain_precision/manifest.json)

## Reproduce the study

The light archive has MD5 `d15d7bd15695126c6cff32eef7e111fc` and SHA-256 `0638d2c24bf298720eed9e8932e5cc2f197d89dfe92325af19731ef16a882c23`. Credit José Cadavid, Martin Bo Møller, Toon van Waterschoot, Søren Bech and Jan Østergaard. Each used IR contains 12,793 samples at 1.2 kHz. The independent training calculation agreed on all 56 selected controller settings. The fit and evaluation files record every selected setting, input SHA-256, block score and target. [Dataset](https://doi.org/10.5281/zenodo.11098543) · [Implementation](../../scripts/sub_placement_study.py)

```sh
mkdir -p target/research/lf-sfc
study=target/research/lf-sfc
curl -fL https://zenodo.org/records/11098543/files/RIR_LF_SFC_Light.zip -o "$study/RIR_LF_SFC_Light.zip"
python3 scripts/sub_placement_study.py fit "$study/RIR_LF_SFC_Light.zip" --output "$study/frozen.json"
python3 scripts/sub_placement_study.py evaluate "$study/RIR_LF_SFC_Light.zip" --frozen "$study/frozen.json" --output "$study/evaluation.json"
python3 scripts/freeze_sub_placement_playback.py "$study/RIR_LF_SFC_Light.zip" "$study/frozen.json" "$study/evaluation.json" "$study/sub_placement_48k.json"
just qa-roomeq-research-controls
just qa-export-camilladsp
```

The search evaluated 5,306 settings per room, including repeated settings across the four control families. The frozen fit has SHA-256 `aa563dfadb6fcc7e5a2a13204c552715c0b2b8a9d4ed9425d92fa08ddaa7a2f5`. Python 3.11 with NumPy 2.2.6 and SciPy 1.16.0 and Python 3.13 with NumPy 2.5.3 and SciPy 1.18.1 produced byte-identical evaluation reports on this Mac. Their SHA-256 is `e8761f39f0bcb7a84db4c8dfb6b3d0cf926f0920ae33cd21fc4d8a68d503efce`.

The exporter check uses CamillaDSP’s standard-input and standard-output devices. Source 1 and the numbered partner correspond to its two serial output paths. The room sum is calculated for a common programme input. These data compare separately installed subwoofers in two laboratory rooms. A same-cabinet move, independent operator recapture, calibrated output demand and a competent MSO comparison remain open. Neither room contributes to the commissioning pilot’s field count.
