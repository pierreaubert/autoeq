# Measured stereo scoring investigation

The two cases use 20–500 Hz and a 200 Hz bass split. The data are real speaker responses, but the four held-out curves in each case are deterministic perturbations, not independent room seats. Both cases used the same nightly acoustic run at workspace HEAD `2a18442e11bc7d43351ce0bfba265a72714f58e3` with local changes and Rust 1.100. The report identifies its full input inventory as `cdefebde9a249f7856ca1b532d769ac28dccc48137a0c52aa5a06e72ecbc69de`. The saved log SHA-256 is `5a636c2cd2f181075d6d1575ae7f7e74bce6871090781c4e2637f2bf7da9bcc0`. It contains the exact baseline and delivered curves used below. [Scenario definitions](../../data_tests/roomeq/acoustic_corpus/manifest.json) · [Acoustic evaluation](../../crates/roomeq-qa/src/acoustic.rs)

The rescore holds each saved curve pair fixed. It applies the August unweighted independent pre/post centering, the later log-frequency-weighted independent centering, and the current log-frequency-weighted pre-frozen reference. The RMS uses log-frequency weights in all three cases. The p95 pools absolute residual samples. The script rejects mismatched grids and checks the current results against the original QA report. No optimization or held-out selection occurs during this comparison. [Rescore script](../../scripts/roomeq_rescore_frozen.py)

| Case and held-out reference | Post RMS | Median improvement | Post p95 |
| --- | ---: | ---: | ---: |
| 8361A, August independent | 5.0748 dB | 0.8437 dB | 9.4215 dB |
| 8361A, weighted independent | 5.0748 dB | 0.8437 dB | 9.4094 dB |
| 8361A, fixed pre | 5.4409 dB | 0.4776 dB | 10.9286 dB |
| 8361A, identity with fixed pre | 5.9184 dB | 0 dB | 10.4822 dB |
| T7V, August independent | 4.3954 dB | 1.3522 dB | 8.6403 dB |
| T7V, weighted independent | 4.3954 dB | 1.3522 dB | 8.6439 dB |
| T7V, fixed pre | 5.4063 dB | 0.3414 dB | 10.4966 dB |
| T7V, identity with fixed pre | 5.7476 dB | 0 dB | 10.6816 dB |

The delivered 8361A transfer has a worst training cut of 6.128 dB at 299.85 Hz on L and 5.708 dB at 289.62 Hz on R. At those points the uncorrected curves are 1.000 and 1.457 dB above their own weighted band means. The delivered curves are 5.128 and 4.251 dB below those means. The fixed-reference candidate improves median RMS against identity but worsens pooled p95.

The delivered T7V transfer has a worst training cut of 8.553 dB at 53.179 Hz on L and 8.323 dB at 53.363 Hz on R. At those points the uncorrected curves are 18.350 and 18.073 dB above their weighted band means. The delivered curves remain 9.797 and 9.750 dB above those means. The candidate improves median RMS and pooled p95 against identity under the fixed reference. The T7V loss guard nevertheless reports 4.471 and 4.300 dB bass loss RMS on L and R.

The acoustic-corpus release gate supplies `None` as its target argument. The per-seat report now also reads the published target for each graph. In that scorecard, useful-output evidence counts every reduction from the baseline as loss, including reductions at measured peaks. This is a fact about the corpus scoring call, not a statement that the optimizer has no target. The retained 8361A graph identifies the `front_lr_default` profile for both channels. Its saved target sidecars are flat over 20–500 Hz at a relative reference level, and its correction-acceptance metadata includes target-referenced metrics. Those artifacts do not establish calibrated absolute SPL or output capability. Do not waive a safety check on this evidence. [Useful-output calculation](../../crates/roomeq-quality/src/quality.rs)

The historical nightly report used in the table above does not serialize the optimized graph or filter parameters. Its frozen playback payload hashes are `c1475006f249bd71e4c8c7b5d03ceb734132dac428af696b079ec5a4692d69c6` for 8361A and `6a962ab0606760f2a2f673620df47478d34e491ba72845ead195542ccd30b127` for T7V. These identify the saved curves, not the graph. A subsequently retained 8361A preset and its matching report enable the attribution below. An archive search of acoustic reports in the repository and the available `target/qa` history did not find the original August baseline-generation report. The exact original graph, its producing source revision, and its input inventory remain unavailable.

To reproduce with the retained ignored nightly log:

```sh
python3 scripts/roomeq_rescore_frozen.py target/commissioning-dev/acoustic-nightly-after-rew.log measured_stereo_8361a --bass-hz 200
python3 scripts/roomeq_rescore_frozen.py target/commissioning-dev/acoustic-nightly-after-rew.log measured_stereo_t7v --bass-hz 200
python3 -m unittest discover -s scripts -p test_roomeq_rescore_frozen.py -v
```

## Attribution from the retained 8361A preset

`target/commissioning-dev/holdout-intervention/result-original.json` contains a hash-bound graph and the matching playback evidence. The graph bundle SHA-256 is `85f8726bffdb66a721f3556c01fffe074436f10351660b121aa69fedd5b95ce4` and its reported DSP identity is `80b7223bc7fe888fc6e3ca92e7789d95f7cbba9a6dd91429173360106e73328a`. An independent RBJ peak-filter calculation at the 48 kHz scenario rate matches delivered minus baseline at every one of the 93 recorded training bins per channel. The largest discrepancy is 2.26e-10 dB. The common `final_electrical_headroom` gain is -1.53337 dB on each channel and is retained in the structural scoring baseline. It cancels from that comparison. This validates the combined filter response against the saved curves without claiming an independently captured playback measurement. [Baseline construction](../../crates/roomeq-workflow/src/room_optimization/seat_replay.rs) · [Safety-gain handling](../../crates/roomeq-workflow/src/room_optimization/room_optimization_result.rs)

At the L worst-loss bin, 299.85 Hz, the 305.45 Hz peak contributes -5.673 dB and the 104.17 Hz peak contributes -0.458 dB. The other two peaks together contribute +0.004 dB. Their sum gives the observed -6.128 dB. At the R worst-loss bin, 289.62 Hz, the 288.52 Hz peak contributes -5.903 dB, the 94.41 Hz peak contributes +0.344 dB, and the other peaks contribute -0.148 dB. Their sum gives -5.708 dB. At 98.74 Hz, L is -5.803 dB, chiefly from the 104.17 Hz peak at -5.765 dB. R is -3.479 dB, combining the 108.45 Hz peak at -4.534 dB with the 94.41 Hz peak at +1.233 dB and smaller terms.

Reproduce the graph-to-replay check with:

```sh
python3 scripts/roomeq_rescore_frozen.py target/commissioning-dev/holdout-intervention/result-original.json measured_stereo_8361a --graph-sample-rate-hz 48000
```

The retained preset is available under the ignored `target` tree. The script checks the bundle JSON hash before reading its plugins and refuses unsupported plugin types or a mismatch with the recorded playback curves. The historical convention table above remains tied to the earlier nightly report, not to any later training-only report.

## Attribution from the retained T7V preset

The training-only nightly report records the T7V native JSON SHA-256 `e664ebcaafee552fc642e057c2738f86b61486b833fe3f516c1151651dec9511` and DSP SHA-256 `942a68b58f9e37e66e7e840b5d580b5d82f3aeaa658a9d251d79666163c4c335`. We reopened the file named in its receipt and independently calculated its filters’ magnitude response. Across 932 training bins per channel, the largest difference from that report’s delivered-minus-bypass curve was 1.87e-10 dB on L and 1.90e-10 dB on R. A separate comparison with the earlier historical report also agreed to within 1.90e-10 dB. That earlier report identifies only its playback curves.

At 53.179 Hz on L, the 52.51 Hz correction peak contributes -5.035 dB and the 79.79 Hz correction peak contributes -3.910 dB. The 33.16 Hz correction contributes +0.441 dB and spectral headroom contributes -0.054 dB. Together with a +0.005 dB correction, they give the observed -8.553 dB. At 53.363 Hz on R, the 52.59 Hz and 84.39 Hz correction peaks contribute -5.025 and -3.656 dB. The 33.19 Hz correction contributes +0.395 dB, spectral headroom contributes -0.054 dB, and the remaining correction contributes +0.018 dB. They give the observed -8.323 dB. Unlike the 8361A broadband safety gain, this graph's spectral headroom stage is an EQ stage included in the marginal replay response.

The T7V graph also records `front_lr_default` for both channels and target sidecars that are flat over 20–500 Hz at a relative level. Its correction acceptance records target-referenced evidence. The acoustic-corpus scorecard used for the historical comparison passes no target curve. These are different consumers of target information. The scorecard's loss classification does not prove that the optimizer lacked a target.

To check the retained graph against the historical training curves without asserting a report binding:

```sh
python3 scripts/roomeq_rescore_frozen.py target/commissioning-dev/acoustic-nightly-after-rew.log measured_stereo_t7v --graph-sample-rate-hz 48000 --comparison-graph target/qa/roomeq-acoustic-graphs/measured_stereo_t7v-current-HzPGWs/graph.json
```

The historical comparison above is labelled `external_comparison_not_report_bound`. To reproduce the training-only report’s `report_bound` comparison on the same native preset, run the following command.

```sh
python3 scripts/roomeq_rescore_frozen.py target/commissioning-dev/holdout-intervention/nightly-twelve.json measured_stereo_t7v --graph-sample-rate-hz 48000 --flat-target-level-db -2.997382640838623
```

## Same preset and two useful-output calculations

To generate a fresh T7V report, run the release binary on the registered corpus inputs. With the present thresholds the acoustic command exits 1 after writing its JSON and Markdown. The independent check reopens both retained presets and reads each channel’s target at its published level.

```sh
mkdir -p target/qa/stereo-check
cargo build --release -p roomeq-qa --bin roomeq-qa-acoustic
target/release/roomeq-qa-acoustic --tier nightly --scenario measured_stereo_t7v \
  --output target/qa/stereo-check/t7v.json --graph-dir target/qa/stereo-check/graphs \
  --markdown-output target/qa/stereo-check/t7v.md \
  >target/qa/stereo-check/t7v.log 2>&1
python3 scripts/roomeq_rescore_frozen.py target/qa/stereo-check/t7v.json --check-output-loss
```

For the 8361A, use scenario `measured_stereo_8361a` and separate filenames. A downloaded report can be rescored with its graph subdirectory in the same relative location.

The saved target is flat at −30.54829216003418 dB on both 8361A channels and −2.997382640838623 dB on both T7V channels over the evaluated band. These are the native graph’s relative response levels. We applied the same target to the bypass and delivered curves at every position, with zero allowed trim. Each row below uses the same pair of training curves for both calculations. The first loss column counts every cut. The second uses RoomEQ’s target-aware rule, which credits a cut that brings a response closer to target. The final column retains the delivered shortfall below that target, including pre-existing dips.

| System and channel | Gross loss RMS, 20–500 Hz | Target-aware loss RMS, 20–500 Hz | Gross bass loss RMS, 20–200 Hz | Target-aware bass loss RMS, 20–200 Hz | Delivered shortfall RMS, 20–500 Hz |
|---|---:|---:|---:|---:|---:|
| 8361A L | 3.098 dB | 1.627 dB | 2.901 dB | 1.597 dB | 6.295 dB |
| 8361A R | 2.165 dB | 1.212 dB | 1.700 dB | 1.133 dB | 5.763 dB |
| T7V L | 3.906 dB | 2.202 dB | 4.471 dB | 2.392 dB | 5.234 dB |
| T7V R | 3.768 dB | 2.133 dB | 4.300 dB | 2.299 dB | 5.013 dB |

Both cases retain losses below the specified target and a substantial delivered shortfall. The historical `--flat-target-level-db` calculation above uses the playback grid. The production report includes the target’s native frequency knots on the shared support, which changes some T7V estimates by a few thousandths of a decibel. Authorizing a drive-level change requires its own measured output reference. [Independent calculation and controls](../../scripts/test_roomeq_rescore_frozen.py) · [Production useful-output rule](../../crates/roomeq-quality/src/quality/frozen_output_loss.rs)

### Worst positions from the published presets

The 23 November isolated replay verified six source-position pairs per preset, two training and four reserved. The table gives the highest bass loss RMS for each calculation. All four gross held-out maxima select L index 0 after equal transfer losses are tied at one nanodecibel. The highest target-relative held-out loss is L index 1 in all four presets. On these inputs that index identifies the second left-channel perturbation. The 8361A’s actual bass support is 20–197.7 Hz. The T7V extends to 200 Hz.

| System | Preset | Training gross | Training target-relative | Held-out gross | Held-out target-relative |
|---|---|---:|---:|---:|---:|
| 8361A | Current | 2.901 dB | 1.597 dB | 2.901 dB | 1.592 dB |
| 8361A | Candidate | 1.233 dB | 0.483 dB | 1.233 dB | 0.491 dB |
| T7V | Current | 4.470 dB | 2.393 dB | 4.470 dB | 2.347 dB |
| T7V | Candidate | 4.472 dB | 2.397 dB | 4.472 dB | 2.348 dB |

Both current presets failed their release checks. The 8361A candidate passed its numeric quality gate and the corpus classified the reserved positions as deterministic perturbations. The T7V candidate failed its quality gate. Neither earned promotion. The independent checker verifies the native target member hashes, every seat’s scores and frequency bands, the coverage counts, and the identity of each reported maximum. [Per-seat replay check](../../scripts/src/frozen_output_loss.py) · [Corpus definitions](../../data_tests/roomeq/acoustic_corpus/manifest.json)

Three deliberate changes to the T7V report failed independent verification. Substituting gross bass loss for target-relative loss gave 4.470 dB where the replay computed 2.393 dB. Relabelling the worst held-out seat as index 0 failed the source-position check. Substituting the right target’s digest for the left failed the target-file check. Restoring the original values reproduced the report.

For all four presets the DSP digest, every original scorecard useful-output row and the complete release-gate object matched the archived twelve-case run. The new scores therefore describe the same preset and release decision for each comparison.
