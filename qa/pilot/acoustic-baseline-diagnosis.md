# Acoustic corpus baseline diagnosis

## Which runs used the reserved positions

Runs through `2a18442e` supplied the reserved curves to the optimizer’s seed runs and final acceptance checks. Changing only those curves could change the graph that was scored. Those reports support debugging of historical behavior. Their reserved-seat scores use inputs the finalizer had already consulted.

The 8361A control used the same training files, configuration, five seeds and code in each arm. The intervention negated SPL in the four evaluation CSVs while keeping the frequencies and phase. Those deliberately altered sweeps test data isolation. They have no interpretation as another measured room.

| Runner and input | Useful seeds | Selected seed | Training post RMS | Evaluation post RMS |
|---|---:|---:|---:|---:|
| Previous QA, original evaluation | 5/5 | 424283 | 5.449757 dB | 5.440884 dB |
| Previous QA, altered evaluation | 0/5 | 424283 | 5.957475 dB | 5.918450 dB |
| Frozen preset, original evaluation | 5/5 | 424283 | 5.449757 dB | 5.440884 dB |
| Frozen preset, altered evaluation | 5/5 | 424283 | 5.449757 dB | 7.385919 dB |

After the repair the selected current graph had DSP SHA-256 `80b7223bc7fe888fc6e3ca92e7789d95f7cbba9a6dd91429173360106e73328a` in both arms. The challenger also retained the same DSP identity in both arms. Exact native JSON hashes can differ between fresh runs because the file includes run metadata. Reopen the bundle using its own JSON digest. Compare executable DSP hashes when testing if two runs apply the same filters.

The acoustic runner now selects and finalizes on the fitting set, publishes the native bundle, and calculates training and reserved response curves from the verified graph. Replaying a one-tap FIR of amplitude 0.5 after moving the package and removing the original WAV gives the expected −6.0206 dB at every checked bin. Renamed copies of fitting files are refused as reserved inputs. The production API still accepts validation measurements when the operator intends to protect those positions during fitting. [Executable intervention and FIR relocation controls](../../crates/roomeq-qa/src/acoustic/tests.rs) · [Evidence classes and bundle retention](../../data_tests/roomeq/acoustic_corpus/PROVENANCE.md)

Run the regression from the workspace root with `cargo test --profile qa -p roomeq-qa --lib acoustic::`. The original paired run outputs are under `target/commissioning-dev/holdout-intervention/` in this checkout. For the independent filter attribution and the reason the training-only FEM solve retained its structural baseline, see the [stereo scoring investigation](measured-stereo-rescore.md) and [FEM candidate investigation](fem-multiseat-finalization.md).

## Historical PR reproduction

On 22 November 2026, the enforced PR corpus failed on clean commit `2a18442e11bc7d43351ce0bfba265a72714f58e3`. The original run, a current executable repeat, and clean HEAD with Rust 1.100 produced the same three scenario metrics and gate violations. Clean HEAD with Rust 1.98, the toolchain recorded in the committed baseline, reproduced the same values through nine decimal places. Both clean runs used the same input file contents as the original. Their aggregate inventory hash differs because the clean checkout recorded absolute symlink paths. The manifest SHA-256 was `09a25c6252d9bc9cf442ef2a03347e7405cb9f3db8843daa7f15d4d6a0f17b38`. The baseline SHA-256 was `3bd35905c26ebd9f70e7d78fbaa0741dbabd2b3e1188d6227d16fa734606b753`.

| Scenario | Held-out post RMS | Held-out post p95 | Median improvement |
| --- | ---: | ---: | ---: |
| FEM medium multiseat | 5.963612 dB | 11.816901 dB | 0 dB |
| Measured stereo 8361A | 5.440884 dB | 10.928559 dB | 0.477566 dB |
| FEM medium stereo 2.1 | 7.009486 dB | 12.922962 dB | 0.473854 dB |

The multiseat candidate reverted to identity after finalization rejected candidates. The measured stereo case also failed the useful-output and held-out p95 gates. The 2.1 case failed its baseline comparisons. The committed baseline predates several optimizer, finalization, and scoring changes. The historical cause has not been isolated. These runs do not show that a baseline update or a weaker safety gate is warranted.

The focused nightly run `target/release/roomeq-qa-acoustic --tier nightly --scenario measured_stereo_d3v --output target/pilot-acoustic/measured-stereo-d3v.json` also exited 1 with Rust 1.100. It failed the baseline weighted RMS and improvement-margin checks. Its held-out post RMS was 4.571374 dB, p95 was 9.251194 dB, and median improvement was 0.661299 dB. The held-out evidence is labeled deterministic perturbation robustness only. The ignored `target/pilot-acoustic/` directory holds the report and log.

## Full nightly run before the evaluation split

The initial full nightly run reached nine of twelve scenarios before aborting
on the first AsciLab REW input. The CSV classifier interpreted a starred
metadata line as nine data columns. The file declares frequency, SPL and phase
in its REW header and has three numeric columns. The reader now recognizes
that declaration and skips the surrounding metadata. Both original L/R
exports load, and a genuinely ambiguous nine-column input is still refused.
All 249 measurement-library tests passed. A focused replay of
`measured_stereo_ascilab1` then ran to completion. Its gate is report-only.
It records missing held-out evidence and a missing baseline, along with
useful-output loss violations. [Reader regression](../../crates/autoeq-measurements/src/read/read_csv.rs)

With the reader fix, `just qa-roomeq-acoustic-nightly` completed all 12 scenarios on macOS aarch64 with Rust 1.100.0 and returned exit 1. It used the manifest and baseline hashes above and recorded 216 input file entries. Its aggregate input inventory SHA-256 was `cdefebde9a249f7856ca1b532d769ac28dccc48137a0c52aa5a06e72ecbc69de`. All eight enforced scenarios failed at least one threshold. The other four were report-only.

| Enforced scenario | What to investigate first |
|---|---|
| FEM medium and large multiseat, FEM medium home cinema 5.1 | Held-out improvement fell below threshold. RMS, p95 residual, and improvement also missed their historical baselines. Trace the delivered candidate and retained identity before adjusting the scoring. |
| Measured stereo 8361A | Useful output fell and the held-out p95 residual regressed. A change in level convention explains part of the separate RMS baseline comparison. |
| FEM medium stereo 2.1 and measured stereo D3V | Both missed the stored RMS and improvement margins. The 2.1 case also missed its p95 baseline. Re-score the same graph on the same grid and reference level. |
| Measured stereo T7V | Bass and useful output fell and upper-band timbre regressed. Inspect the actual changes in level and response before interpreting the historical roughness, RMS and p95 comparisons. |
| FEM small stereo 2.2 MSO | Held-out improvement fell below threshold and its historical improvement margin. Inspect the per-sub solution and protected-seat response. |

Fidelia and all three AsciLab reports lacked held-out measurements and a corpus baseline. All three AsciLab reports also flagged bass and useful-output loss, and the second and third flagged upper-band timbre. Preserve those observations when selecting the next independent measurements. The clean-commit and two-toolchain comparison above covers the three PR scenarios. The wider nightly result describes the current worktree.

## After freezing the preset

We ran the same 12 scenarios with the same manifest, baseline and input file inventory after removing the reserved sweeps from fitting and finalization. Both the current and challenger presets were saved for each case. All 24 saved JSON files matched their recorded SHA-256 digests. All eight enforced cases still failed. The first seven rows below reproduced the earlier median post RMS through seven decimal places. For home cinema 5.1 the earlier value was 7.281852 dB. The frozen-preset run reduced that to 7.216288 dB and still showed zero median improvement.

| Enforced case | Median reserved post RMS | Median reserved improvement |
|---|---:|---:|
| FEM medium multiseat | 5.963612 dB | 0.000000 dB |
| 8361A | 5.440884 dB | 0.477566 dB |
| FEM medium stereo 2.1 | 7.009486 dB | 0.473854 dB |
| FEM large multiseat 2.1 | 4.166541 dB | 0.000000 dB |
| D3V | 4.571374 dB | 0.661299 dB |
| T7V | 5.406288 dB | 0.341359 dB |
| FEM small stereo 2.2 MSO | 6.213357 dB | 0.000000 dB |
| FEM medium home cinema 5.1 | 7.216288 dB | 0.000000 dB |

All eight enforced cases missed at least one historical comparison. Two passed the current absolute checks, FEM stereo 2.1 and D3V. Investigate the scoring convention and archived graphs first for those two. Four FEM cases also missed the current minimum improvement. The remaining two, 8361A and T7V, triggered current useful-output checks. The 8361A also worsened the upper tail of reserved error. The T7V also triggered the upper-band timbre check.

The four remaining cases still had no reserved rows or historical baselines. Preserve the original August baselines for this comparison. The machine-readable result of this paired rerun is `target/commissioning-dev/holdout-intervention/nightly-twelve.json`. The separate MeshRIR case contributes two physically measured evaluation positions and has its own common-reference result. [MeshRIR results](../../data_tests/roomeq/acoustic_corpus/meshrir_s32/RESULTS.txt)

We exercised explicit recalibration on a separate copy of the macOS baseline. A 1 ms runtime limit refused the update and the copy remained byte-identical. With the ordinary runtime policy, the medium stereo 2.1 case passed its absolute checks, updated its own entry and preserved the other seven. Its recorded evidence identifies seed 424242, 15 input files, two training responses and four reserved responses. Both the native JSON and executing binary matched their stored digests. These checks used the original committed baseline for ordinary comparisons throughout. [Recalibration implementation](../../crates/roomeq-qa/src/acoustic/baseline.rs)

## Home cinema seed reproducibility

The first nightly run with MeshRIR added completed 13 cases. Eight enforced cases failed and five were report-only. All 25 native bundle files matched their own receipts. Of the 24 presets already present in the 12-case frozen run, 22 had identical executable DSP hashes and scored partitions in both runs. The exception was home cinema 5.1, for both the current optimizer and its challenger. All 27 input file records for that case matched.

| Variant | Selected seed in first / second run | Reserved median post RMS in first / second run |
|---|---|---|
| Current 5.1 | 424283 / 424259 | 7.216288 / 7.281852 dB |
| Challenger 5.1 | 424283 / 424259 | 7.267788 / 7.216288 dB |

The first run reported 6.732580902584327 for each of five seed scores. In the second run one score was lower by 1.78 × 10⁻¹⁵. Sorting those scores changed the median seed. The current preset changed the subwoofer inversion, channel delays and output trim. This accounts for the apparent change in 5.1 when comparing these runs. Both reported zero median reserved improvement.

The report and rollback paths summed floating-point channel scores by walking a hash map. A hash map can visit the same six channels in different orders. Finalization and routed score assembly now sum channels by their stable names. The regression supplies six scores whose forward and reverse arithmetic means differ in floating point, then requires identical published means for both iteration orders. It preserves the raw per-channel scores and QA’s median-seed selection rule. [Combined-score regression](../../crates/roomeq-workflow/src/room_optimization/room_optimization_result.rs) · [Final report](../../crates/roomeq-workflow/src/room_optimization/reports/refresh.rs) · [Seed selection](../../crates/roomeq-qa/src/lib.rs)

Two fresh processes ran the five-seed workflow for both 5.1 variants with ordered accumulation. All five scores were exactly 6.732580902584327 in all four evaluations. Both runs selected 424283. The current preset had DSP SHA-256 `a9557fd219c8f14b12d88b1d5c1f8c3147f853c43d49557c7c6af1c7ac25fd9b` and 7.216288 dB median reserved post RMS. The challenger had `64d429e5505399fe288ab1b0af599941c6ed3eba4cf289ea925a2ea1004e8fb3` and 7.267788 dB. Both runs verified the exact JSON bytes of their own saved bundles. Both variants still had zero median improvement. The paired comparison is in `target/commissioning-dev/cinema-seed-order-4cdanzm7/comparison.json` in this checkout.

The final full 13-case nightly reproduced both ordered 5.1 results. Compared with the first 13-case run, the other 23 presets had the same DSP hash, selected seed, training scores and reserved scores where available. All 24 presets shared with the original training-only 12-case run matched on those measures. Independently reading the files verified all 222 input records and all 25 saved native JSON digests. All 25 graph paths resolve relative to the final report. Its 50 reserved channel/seat rows comprise 36 FEM, 12 deterministic perturbations and two separately acquired MeshRIR positions. The run exited 1. Six cases failed a current absolute check and a historical comparison, two failed historical comparisons alone, and five were report-only. The run used the original baseline file, SHA-256 `3bd35905c26ebd9f70e7d78fbaa0741dbabd2b3e1188d6227d16fa734606b753`. Run `just qa-roomeq-acoustic-nightly` to regenerate `target/qa/roomeq-acoustic-nightly.json`.

## Which target belongs to a routed measurement

On 23 November the independent verifier reproduced every source-position result in the full isolated nightly run. Its 13 scenarios produced 25 frozen presets and 167 full-band comparisons, of which 77 were direct channels and 90 were routed Main sums. Bass coverage was 162 of 167. The five remaining rows belonged to MeshRIR, whose configured band starts at 250 Hz. All 25 DSP digests, complete original scorecards and release-gate objects matched both the first isolated run and the archived nightly report produced before these diagnostics were added. Eight scenarios failed enforced gates, five were report-only and no candidate earned promotion. Both acoustic CI workflows now run the independent checker on the saved report, including when a completed corpus run fails an acoustic gate.

For an input such as R in the 2.1 FEM fixture, the seat microphone receives both R and Sub1. The native graph carries a channel target for their combined response and a separate physical-main target for isolated Main correction. The acoustic report reads the combined target from the logical input. It checks the owning Main record and requires the replay to contain exactly the destinations of that source’s frozen route. A dedicated LFE input requires its own reference. The checker also refuses a comparison when a branch is missing. [Native target handoff](../../crates/roomeq-workflow/src/topology/home_cinema.rs) · [Native seat replay](../../crates/roomeq-workflow/src/room_optimization/seat_replay.rs) · [QA observation selection](../../crates/roomeq-qa/src/acoustic/output_loss.rs) · [Routed regression tests](../../crates/roomeq-qa/src/acoustic/output_loss/tests.rs)

In `fem_medium_stereo_21`, the current preset delivered 0.564 dB gross bass loss RMS on R at `synthetic-heldout-2`. Its published logical target accounted for the cut, leaving 0.000 dB target-relative bass loss. The delivered response still had 1.736 dB RMS shortfall below target over 101.075–500 Hz. Substituting the physical subwoofer’s target for this combined signal would report 0.499 dB. The configured assessment starts at 100 Hz. The sampled bass range was 101.075–197.873 Hz. At the same position the candidate reduced gross bass loss to 0.366 dB and raised target-relative bass loss to 0.093 dB. A separate run with one Rayon worker reproduced both preset DSP digests and the complete original scorecards. The test suite also uses a deliberately different physical-main target to detect an accidental substitution. [Independent checker and controls](../../scripts/test_roomeq_rescore_frozen.py)

An exploratory replay of the same held-out FEM curves requested 20–100 Hz. In the medium 2.1 fixture the largest gross losses were 1.816 dB for the current preset and 1.211 dB for its candidate. Both occurred on the first reserved left input. Their target-relative losses were zero on the available 20–97.16 Hz samples. The other three routed fixtures also returned zero target-relative loss on their assessed bins. In the large 2.1 fixture the current replay started at 60 Hz and the candidate started at 20 Hz. A comparison of those two presets below 60 Hz still needs baseline evidence. These are simulated transfers. An acoustic release decision uses the registered evaluation band and other quality checks.

To reproduce that sensitivity check, first run the independent verifier on a retained nightly report. Then run the following from the workspace root. For each routed preset it prints the largest gross and target-relative loss, the contributing reserved position and the actual sampled band.

```sh
python3 scripts/roomeq_rescore_frozen.py target/qa/roomeq-acoustic.json --check-output-loss > /dev/null
PYTHONPATH=scripts python3 - target/qa/roomeq-acoustic.json <<'PY'
import json, sys
from pathlib import Path
from src.frozen_output_loss import read_targets, score_pair, target_observation, worst_positions

report = Path(sys.argv[1])
for case in json.loads(report.read_bytes())["scenarios"]:
    for arm, preset in [("current", case), ("candidate", case.get("candidate"))]:
        if not preset:
            continue
        graph, targets = read_targets(preset["frozen_graph"], report.parent)
        seats = []
        for row in preset["playback_evidence"]:
            if row["partition"] != "held_out" or target_observation(graph, row) != "routed_main_sum":
                continue
            loss = score_pair(row["baseline"], row["delivered"], targets[row["logical_input"]], [20., 100.])
            loss.update({k: row[k] for k in ("logical_input", "seat_index", "seat_label")})
            seats.append(loss)
        if seats:
            worst = worst_positions(seats)
            print(case["id"], arm, worst["gross"], worst["target_relative"])
PY
```

## Why the two routed simulations retained their fallback

Both routed multiseat scenarios reached the solver with each source's fitting sweeps labelled `lp0`, `lp1` and so on. Their configurations omitted the declaration that those positions correspond across sources. The public CLI declined the coherent main/sub correction at both L and R. The Sonium room definitions and CSV writer establish the shared receiver order. We added the five fitting IDs to the small 2.2 MSO configuration and the three fitting IDs to the large 2.1 configuration. All 29 CSV files match the July import. The source model is fast-hybrid and the corpus classifies the evaluation rows as simulated. [Input provenance](../../data_tests/roomeq/acoustic_corpus/PROVENANCE.md)

**Training-only intervention.** For each room we copied its configuration and fitting CSVs into an isolated directory. The directory contained no reserved responses. We ran the release CLI at the seed selected in the archived nightly, with the same solver settings in three arms. The first used the original override, the second added an empty `optimizer.multi_seat` object, and the third gave that object the known seat IDs. The empty object reproduced the original identity refusals on both inputs. The declared IDs removed both refusals in each room. All three arms produced the same final channel processing and routing within each room.

| Training case | What the complete correction did | What the experiment establishes |
|---|---|---|
| Large 2.1, seed 424283, three fitting positions | The first full-strength trial produced 25.061 dB of left main/sub cancellation at 86.298 Hz within the 40–160 Hz comparison band. The configured reference reached 5.363 dB at 82.954 Hz. The trial worsened cancellation by 19.698 dB. | All three configurations evaluated 41 trials. Twenty-four first failed a crossover check. The nominal budget was 3 dB, with 0.05 dB tolerance. The alternative requires more than 0.05 dB improvement over the reference. Both conditions rejected this trial. |
| Small 2.2 MSO, seed 424315, five fitting positions | Without a shared seat map, the first full-strength trial lost 3.331–3.585 dB of band-integrated coherent bass efficiency across the five fitting positions. After the solver could match positions, its first refusal was useful-output loss. L at `lp1` lost 4.044 dB against a 3 dB budget. | Registering the positions increased the search from 63 to 96 trials. Of the 96, 36 first failed correlated bass, 32 first failed useful output, and nine first failed a crossover check. The broader search still retained the structural preset. |

**Electrical control.** Both sub routes in the archived small-room graph leave the route's low-pass field empty. Each subwoofer driver owns an 80 Hz LR24 low-pass filter. We converted that saved graph through the CLI and sent separate signed impulses into stock CamillaDSP 4.1.3 at 48 kHz. After accounting for the per-input trim, both the main and its paired sub measured −6.0206 dB at 80 Hz. Across six frequencies from 20 to 400 Hz, magnitude was within 0.00114 dB of the analytic crossover and the main/sub phase difference stayed below 0.00646°. The other main and sub stayed silent. Changing only the right sub's filter to 160 Hz failed its six comparisons and moved its 80 Hz level by 5.494 dB. The driver filter accounts for the crossover in this frozen preset. [Route ownership](../../crates/roomeq-dsp/src/physical_routing.rs) · [Small-room configuration](../../data_tests/roomeq/generate/fem/small_stereo_2_2_mso/config.json)

The finalization report now retains the rejected crossover's source, frequency, measured cancellation, configured reference and improvement margin. A correlated-bass failure retains a numeric observation for each affected position, including the worst-bin frequency alongside the band-integrated loss. Holding each input configuration and seed fixed reproduced the same sequence of trial decisions before and after the reporting change. Tune the large room on the complete main and sub branch phases around 86 Hz. For the small room, make the main's useful-output budget and the simultaneous L+R bass comparison part of the proposed correction's training score. A challenger must then pass the existing seat and electrical limits at the same source level. [Crossover assessment](../../crates/roomeq-workflow/src/topology/home_cinema.rs) · [Trial report](../../crates/roomeq-workflow/src/room_optimization/finalization.rs) · [Correlated bass evidence](../../crates/roomeq-workflow/src/room_optimization/seat_replay/correlated_bass.rs)

We repeated the complete nightly after adding the fitting-seat declarations, with Rayon set to six and four threads. Each run covered five seeds per preset, 13 scenarios and 25 presets. All selected seeds, DSP hashes, scorecards and gate decisions agreed between the two runs. Both runs verified all 222 input records, 25 native bundles and 63 channel target bindings. Independent scoring reproduced all 167 full-band source/position comparisons and all 162 supported bass comparisons. Relative to the archive, the input inventory changed at exactly the two scenario configuration files. Every scorecard and gate agreed with the archive. Eight scenarios failed enforced gates, five were report-only and no challenger was recommended. [Independent scorer](../../scripts/roomeq_rescore_frozen.py)

| Deployed preset after fitting-seat repair | Selected seed from five starts | Reserved post-correction RMS | Median improvement |
|---|---:|---:|---:|
| Small 2.2 current | 424315 | 6.213 dB | 0.000 dB |
| Small 2.2 challenger | 424315 | 6.213 dB | 0.000 dB |
| Large 2.1 current | 424283 | 4.167 dB | 0.000 dB |
| Large 2.1 challenger | 424283 | 4.214 dB | 0.000 dB |

Reproduce the corpus result with the release `roomeq-qa-acoustic` binary, using `--tier nightly --scenario fem_small_stereo_22_mso` or `--tier nightly --scenario fem_large_multiseat_21`. Supply `--output` and `--graph-dir` to retain the matched report and native presets. In the saved graph open `metadata.stage_outcomes`, find `final_correction_selection`, and decode a rejected trial's `diagnostic` JSON string. Its `gate_checks` carry the readings. The historical A/B used the same configurations with and without `multi_seat.seat_identity` at the seeds above. [Corpus manifest](../../data_tests/roomeq/acoustic_corpus/manifest.json)

### When a routing advisory changes the DSP hash

The large-room challenger at seed 424283 had the same channel processing, reserved scores and mixed output before and after the fitting-seat declarations. Its reported DSP SHA-256 changed from `35d0851c0b6ef52f2b283292e0895502fda4fb6c29e31b7c90e87e1c05b7408d` to `9b791a93a6caec0c314412e9e79bba23ba59832acbea74818946491306eec0b1`. The only difference in the global plugin and channel parameters was `final_channel_levels_realigned_after_safety` in the routing matrix's advisories. Version 1 includes all parameters of that global plugin in the hash. The typed routing projection already excludes advisories. The two fixed-level preset comparisons differed only in the stored candidate hash. [Matrix producer](../../crates/roomeq-dsp/src/output/create.rs) · [Identity calculation](../../crates/roomeq-export/src/identity.rs)

Version 2 removes the advisory list and the stereo routing search's candidate list and selection explanation from the generated bass matrix before hashing. It preserves the selected routing and the executable routes stored inside older matrix metadata. The two archived challengers now share `4f0faa90fc55c337094ba7ac5f8048f11a89e5121225bd8624e97147528e2647`. The large room’s current preset has `8469ac4609637894d3e74946ba68668614fe095f0e92c1119c5bd8e8705b5c02`. The offline verifier reproduced every original version 1 digest in both archived nightlies, 25 presets apiece. All 25 corresponding version 2 digests agreed across the archives. The original reports retain their exact native-file and version 1 hashes. [Verifier](../../crates/roomeq-qa/src/acoustic/identities.rs) · [Matrix and legacy-route tests](../../crates/roomeq-export/src/tests/identity.rs)

We verified the exact native bytes, exported each preset and replayed a signed impulse per input through stock CamillaDSP 4.1.3 at 48 kHz. The two challengers produced identical YAML and all 393,216 PCM32 samples matched across two inputs and three outputs. Switching from the current preset to the challenger changed 9,796 samples on the driven mains and sub, with the opposite mains silent. These controls exercise the saved presets, receiver and stimuli. To repeat them, keep each report beside its graph directory and give the comparison command a fresh output directory. [Receiver comparison](../../scripts/compare_frozen_routed_playback.py)

```sh
target/release/roomeq-qa-acoustic verify-identities "$earlier_report"
target/release/roomeq-qa-acoustic verify-identities "$new_report"
python3 scripts/compare_frozen_routed_playback.py "$earlier_report" "$new_report" \
  fem_large_multiseat_21 "$new_comparison_directory" \
  --reference-variant candidate --trial-variant candidate --roomeq target/release/roomeq
```

For the preset-change control, use the same report on both sides, choose `--reference-variant current --trial-variant candidate` and use another output directory. The comparison writes the per-output differences and exits with status 1 when samples differ.

The checked-in 2.1 fixture retains the archived channels, matrix, bass routes and fallback decision. Its CamillaDSP YAML and all 393,216 samples matched the full archived challenger. Run `cargo test --locked --release -p roomeq-qa --test acoustic_identity_receipts` to reproduce the two original version 1 hashes and the shared version 2 hash using this fixture. The same executable test target checks a moved bundle, a changed target sidecar, a wrong version and a wrong digest. [Reduced simulated-room graph](../../crates/roomeq-qa/tests/fixtures/fem_large_21_identity.json) · [Archive checks](../../crates/roomeq-qa/tests/acoustic_identity_receipts.rs)

In the first full version 2 nightly the verifier reopened all 25 new receipts and reproduced the current-version digest from each corresponding archived preset. The five-seed fits reproduced the prior seed outcomes, scorecards, fixed-level comparisons and recommendation decisions. All 222 input records and 63 target bindings verified. Independent scoring reproduced 77 direct-channel and 90 routed Main results, including 162 supported bass comparisons. Eight cases failed enforced acoustic gates and five were report-only. All 28 registered faults, including the advisory regression, failed their owning tests after the healthy tests passed. [Independent output scoring](../../scripts/roomeq_rescore_frozen.py) · [Fault inventory](../registry/escaped-defects.json)

### Moving the large room’s subwoofer 24 samples earlier

The 2.1 structural preset delays both main-to-sub routes by 18 ms. We exported that preset from seed 424283 and sent separate signed impulses through stock CamillaDSP 4.1.3 at 48 kHz. For each of three fitting positions we multiplied the electrical outputs by the corresponding complex main and subwoofer responses, then added them. This answers what each position receives with the structural preset. The solver's 25.061 dB reading above concerns a different graph, the rejected full-strength EQ.

We registered 98 settings before fitting. Both routes shared one delay from 0 to 24 ms in 0.5 ms steps and one polarity. The gains, crossovers and input levels stayed fixed. At each fitting position we checked L and R separately for cancellation from 40 to 160 Hz, measured against the louder branch. A position exceeding 3.05 dB had to improve by more than 0.05 dB over its own reference. We also limited bass output loss to 3 dB RMS for L, R and coherent L+R at each position. This last check uses only level reductions, weighted over log frequency at the original source level. Among settings meeting those conditions, we selected the smallest worst cancellation across all six single-input paths, requiring an improvement above 0.05 dB. [Study and receiver checks](large_room_sub_timing.py)

| Fixed preset comparison | Worst cancellation with 18 ms | With 17.5 ms, original polarity | Worst fixed-source bass loss |
|---|---|---|---|
| Three fitting positions, 40.73–156.11 Hz crossover bins | 33.914 dB, L at `lp0`, 86.298 Hz | 11.864 dB at the same input, position and frequency | 0.707 dB, R at `lp1` |
| Two derived reserved positions, inside the manifest's 100–500 Hz evaluation band. Crossover bins cover 101.08–156.11 Hz. | 0.452 dB, R at position 2, 113.80 Hz | 0.370 dB at the same input, position and frequency | 0.100 dB, R at position 1 |
| Same two positions, separately registered lower-frequency sensitivity check. Crossover bins cover 40.73–156.11 Hz. | 6.369 dB, R at position 1, 86.30 Hz | 5.167 dB at the same input, position and frequency | 0.124 dB, R at position 2 |

Only two settings passed the fitting rules. The other used 2.5 ms with inverted polarity and left 14.503 dB of worst cancellation. Zero delay with the original polarity looked better on the worst-case number alone, 7.035 dB. It worsened L at `lp2` from 1.253 to 7.035 dB and R there from 1.546 to 5.449 dB. All 98 settings exceeded the nominal 3 dB crossover target somewhere. The data support including per-seat timing in the larger search and keeping the per-seat regression check.

We froze the 17.5 ms preset and its receiver output before reading the six reserved responses. Both reserved comparisons used the actual captured samples. Across 98,304 integer output samples, both main channels matched the original and the sub matched a 24-sample advance exactly. Repeating the study with the current preset published by the final nightly reproduced all 98 training trials, the receiver files and both reserved results. The manifest's registered band excludes the 86 Hz notch. The separate sensitivity result describes that frequency. The reserved responses derive from simulated inputs. The usual acoustic release gate, headroom checks and physical commissioning still apply. [How the reserved responses were generated](../../data_tests/roomeq/acoustic_corpus/PROVENANCE.md#evidence-scope)

To repeat the experiment, set `large_room_graph` to the current preset named in the large 2.1 scenario's `frozen_graph.bundle_path`, relative to its saved report. Set `new_study_directory` to a fresh path. The script reads nine fitting CSVs, writes the selection and receiver file hashes, then reads the optional reserved manifest.

```sh
python3 qa/pilot/large_room_sub_timing.py "$large_room_graph" \
  data_tests/roomeq/generate/fem/large_multi_seat_2_1 "$new_study_directory" \
  --roomeq target/release/roomeq \
  --reserved-manifest data_tests/roomeq/acoustic_corpus/manifest.json
```

### Which timing settings clear final correction selection?

Neither of the two settings that qualified in the 98-setting search cleared the production correction checks. The 17.5 ms setting removed 22.05 dB of left main/sub cancellation at the worst fitting position. At 86.3 Hz it still had 11.864 dB of cancellation. The configured reference had 5.363 dB of worst cancellation over the same splice band. The finalizer accepts an absolute result within 3.05 dB or an improvement of more than 0.05 dB over that reference. Advancing the sub missed both conditions.

We reproduced the acoustic nightly's current preset at seed 424283 in an isolated directory with the two configuration files and nine fitting CSVs. The control's version 2 DSP digest was `8469ac4609637894d3e74946ba68668614fe095f0e92c1119c5bd8e8705b5c02`. Each proposal started from that published structural preset. The harness updated the selected physical sub control and both incoming routes, ran the normal candidate rebuild, and submitted the result to the production trial evaluator. Every trial used the same unmodified optimizer result and configured reference. Independent seat, correlated-bass and electrical replays supplied evidence for checks after an early rejection. The ordinary optimizer already tries a 0.5 ms delay on the mains at five correction-strength combinations. Those five corrected presets recorded 10.376–11.199 dB of left crossover cancellation.

| Physical sub setting | Worst receiver cancellation across three fitting positions | Largest fixed-source bass loss vs 18 ms | Production correction decision |
| --- | --- | --- | --- |
| 18 ms, original polarity | 33.914 dB, L at `lp0`, 86.3 Hz | 0 dB | The unchanged control reproduced the fallback. Judged as a correction candidate, it failed the left splice at 33.912 dB. |
| 17.5 ms, original polarity | 11.864 dB, L at `lp0`, 86.3 Hz | 0.707 dB, R at `lp1` | Left splice failed at 11.864 dB. Separate seat replay found 22.047 dB acoustic boost against the 12.5 dB limit. |
| 2.5 ms, inverted | 14.503 dB, R at `lp0`, 68.1 Hz | 2.792 dB, R at `lp0` | Left splice failed at 14.264 dB at 68.1 Hz. Separate seat replay found 33.749 dB acoustic boost and 6.876 ms induced group delay against a 5 ms limit. |
| 0 ms, original polarity | 7.035 dB, L at `lp2`, 70.8 Hz | 2.894 dB, L at `lp2` | The third left fitting position regressed 0.516 dB against a 0.250 dB allowance. Acoustic boost reached 39.755 dB. |

The receiver columns use 59 fitting bins from 20 to 197.87 Hz for output loss and 40–160 Hz for cancellation. They include left, right and summed mono for output loss. Native splice selection can stop on the first failing logical source. That accounts for the left-source rejection alongside a worse right-source receiver result on the inverted trial. Every arm passed correlated-bass replay. Sampled electrical peaks were −3.627 dBFS on L, −4.285 dBFS on R and −2.968 dBFS on Sub1 against a 0 dBFS ceiling. The fixture has no calibrated physical drive envelope. The reported acoustic boost is a change in modeled seat response.

Runs with one and three Rayon workers produced byte-identical native reports. Each rebuilt preset retained its proposed DSP digest and exact CamillaDSP YAML. Stock CamillaDSP 4.1.3 played all four proposals before and after rebuild. Across 786,432 integer sample comparisons per run, both main outputs matched the control and each sub matched its specified signed shift exactly. A one-sample delay error and a reversed sub polarity were each injected into a rebuilt preset with its YAML hash updated. Playback caught both, by 1,100 and 352,654 PCM counts respectively. The three native left-source splice refusals matched independent playback at the same fitting position and frequency within 0.0025 dB. Reducing the logged cancellation by 1 dB with the preset untouched also failed verification. The two timing candidates remain research results. No reserved response entered either run. [Native study](../../crates/roomeq-workflow/src/room_optimization/finalization/routed_timing_study.rs) · [Receiver verification](check_large_room_finalizer.py)

Run from the workspace root with CamillaDSP on `PATH`. The native run writes each preset and `timing-finalization.json`. The receiver writes both source impulses for each preset and `receiver-check.json`.

```sh
study_root=$(mktemp -d "${TMPDIR:-/tmp}/roomeq-timing.XXXXXXXX")
ROOMEQ_TIMING_STUDY_DIR="$study_root/native" RAYON_NUM_THREADS=3 \
  cargo test --profile qa -p roomeq-workflow --lib large_room_structural_timing_finalizer -- --ignored
python3 qa/pilot/check_large_room_finalizer.py "$study_root/native" "$study_root/receiver"
```

The joint study below uses the configured routing as its starting point. It asks whether gain and delay together can improve on that reference at fixed source level.

### Joint gain and delay from the configured routing

The fitting protocol fixes the large 2.1 simulation, the current override, seed 424283, LR24 at 80 Hz, 48 kHz and the same nine training files. Compare the configured 0 dB, 0 ms sub with the published +6 dB, 18 ms structural preset. Both mains feed the configured sub at a linear gain of 0.5. Sweep a common gain from −6 to +6 dB in 1 dB steps, a delay from 0 to 24 ms in 0.5 ms steps and both polarities. This gives 1,274 combinations.

Use stock playback of the configured graph to predict each setting on the three fitting positions. On each L and R splice from 40 to 160 Hz require cancellation within 3.05 dB or an improvement greater than 0.05 dB relative to that source and seat. Require the overall worst cancellation to improve by more than 0.05 dB. At fixed source level allow up to 3 dB RMS bass loss from 20 to 200 Hz on every L, R and summed-mono input relative to the configured graph. Also report loss relative to the published graph. Rank eligible settings by worst-seat then mean flat-target improvement over 60–500 Hz, with each seat's target level fixed from the configured response. Use worst cancellation, output loss and size of the control change to break ties. This ranking supplies proposals. The production finalizer makes the correction decision against its original reference.

Replay every eligible setting through the native candidate rebuild and selection. Run the unmodified configured control through the same path. Check the proposed receiver output against its specified gain, delay and polarity. Remeasure a selected graph after native attenuation and alignment. Keep the fitting selection and graph identities frozen before any reserved response is opened.

**Result on 23 November.** Of 1,274 settings, 32 satisfied the per-seat crossover rule and 683 satisfied the output-loss rule. Twenty-five met every fitting requirement. We submitted all 25 and the unchanged configured control to production correction selection. Every trial was rejected. The study retained the published structural fallback and opened only the nine fitting responses. This result applies to one simulated room, one seed and the stated gain, delay and polarity grid.

The configured graph had 7.613 dB worst cancellation at the third left fitting position at 73.68 Hz. The published structural graph had 33.914 dB at the first left position. These graphs also differ in their main-to-sub sends. An improvement measured against the published graph alone can therefore look much larger than an improvement over the configured setup. The configured and published version 2 DSP hashes are `70dd8b7c802243f1da4d569f78e26472b75a3da1f97208d2533a96f2a1f9cd6b` and `8469ac4609637894d3e74946ba68668614fe095f0e92c1119c5bd8e8705b5c02`.

| Requested sub setting | Worst cancellation before → after output protection | Largest bass output loss after protection | Worst fitting-seat flat-target improvement after protection | Native decision |
| --- | ---: | ---: | ---: | --- |
| Configured 0 dB, 0 ms | 7.613 → 7.613 dB | 0 dB | 0 dB | The first left splice reproduced its configured 5.363 dB deficit. |
| +6 dB, 12 ms | 7.437 → 8.686 dB | 0.946 dB | −0.250 dB | The first left splice improved by 0.035 dB. The native relative gate requires more than 0.050 dB. |
| +2, +1 or 0 dB, 3.5 ms inverted | 7.282, 6.522 or 5.761 → 5.761 dB | 1.638 dB | −0.475 dB | Each exceeded the acoustic boost, induced group-delay and worst-position limits. |
| −1 dB, 3.5 ms inverted | 5.058 → 5.058 dB | 1.983 dB | −0.618 dB | Same three failures. Native worst-position regression reached 2.054 dB against 0.250 dB allowed. |
| −2 dB, 3.5 ms inverted | 4.682 → 4.682 dB | 2.489 dB | −0.751 dB | Native acoustic boost reached 39.233 dB against 12.5 dB allowed. Induced group delay and worst position also failed. |

The +6 dB, 12 ms setting ranked first before protection. Its worst-seat target improvement was 0.136 dB and its mean improvement was 0.415 dB. In all 22 eligible positive-gain trials, the two half-level sends could already sum to full scale. The output ceiling required a cut equal to the proposed boost. Stock CamillaDSP measured the resulting sub gain within 0.000002 dB of the zero-trim control on both inputs. Five settings still satisfied the fitting rules after protection. They all used an inverted sub delayed by 168 samples. Among all 686 zero or negative gain combinations screened, only the three inverted 3.5 ms settings in the table qualified. Every one went through native selection.

The first left splice stopped nine evaluations, including the configured control. Its measured cancellation agreed with receiver playback within 0.00015 dB in all nine, at the same frequency. The other 17 trials reached final seat replay. All 17 failed acoustic boost and worst-position checks, and five also failed induced group delay. For these 17 aligned graphs we compared the native complex response with the independent receiver sum for six input/seat pairs at 82 frequencies. All 8,364 comparisons agreed within 0.00042 dB and 0.0025 degrees.

When comparing safety scores, read the accompanying reference. For 0, +1 and +2 dB at 3.5 ms inverted, the delivered left response at the first seat was 45.733 dB at 82.954 Hz in all three trials. The native before levels were 45.991, 45.291 and 44.616 dB respectively. Native seat replay applies each trial's protection to its pre-correction reference. The table's fixed-source loss and flat-target columns use one configured reference throughout. Both measurements matter when evaluating a proposed preset switch. [Native reference and delivered replay](../../crates/roomeq-workflow/src/room_optimization/seat_replay.rs) · [Independent receiver measurement](large_room_configured_sub.py)

The runs with one and three Rayon workers produced identical native decisions, receiver evidence and empty selections. Removing the post-sum output cut from a correctly rehashed preset failed by 233,360 signed PCM counts. Altering one native fitting bin by 0.1 dB failed the complex-response comparison. The original refusal record, which contained only text after an alignment rollback, failed the numeric-evidence check. The repair preserved all 26 decisions. A regular workflow test exercises the failed realignment, verifies the graph rollback and checks the surviving measurement. [Alignment regression](../../crates/roomeq-workflow/src/room_optimization/finalization.rs) · [Native study harness](../../crates/roomeq-workflow/src/room_optimization/finalization/routed_timing_study/configured_gain_delay.rs)

Reproduce the fitting result with Python 3.10 or newer and CamillaDSP 4.1.3 on `PATH`. The test creates fresh inputs, captures both signed inputs, rebuilds the eligible presets and verifies each saved processing stage. Read `screen.json` for the complete grid, `native-selection.json` for the native limits and measured curves, and `receiver-check/frozen-selection.json` for the independent playback and selection.

```sh
study_root=$(mktemp -d "${TMPDIR:-/tmp}/roomeq-configured-sub.XXXXXXXX")
ROOMEQ_GAIN_DELAY_STUDY_DIR="$study_root/native" RAYON_NUM_THREADS=3 \
  cargo test --profile qa -p roomeq-workflow --lib large_room_configured_gain_delay -- --ignored
```

### Independent main-to-sub sends (25 November 2026)

The same screen was rerun with one redistribution parameter instead of the
common gain: realized sends `0.5 + tick/16` (L) and `0.5 - tick/16` (R) for
tick −6..6, sum fixed at the configured total, tick 0 reproducing the
configured preset byte for byte. Five of the same 1,274 settings were
eligible before finalization, all at 168 samples inverted (ticks −2..+2).
We submitted all five and the configured control to the same native
finalizer. Every trial was rejected on per-seat regression budgets: the
worst training regression moved only between 1.995 dB (tick −2) and
2.205 dB (tick +1) against 2.119 dB at tick 0, all far beyond the 0.250 dB
allowance. No proposal reached reserved-seat scoring.

Receiver verification now also plants two faults in copies of the
captures: swapping the L/R sub sends and moving the left send gain onto
the common sub bus. Both fail the per-role signed-sub check on every
nonzero-tick trial; the mono sum alone cannot detect the swap. At the
post-alignment stage the L/R sub ratio moves only with the per-input
alignment trims (residual drift below 4 × 10⁻⁶ dB). Symmetry controls
cover the arithmetic in both languages: zero redistribution is identity,
negating the tick swaps the sides, the configured total is preserved,
and a metric tie retains equal sends. [Screen and mutations](large_room_configured_sub.py) · [Native study](../../crates/roomeq-workflow/src/room_optimization/finalization/routed_timing_study/configured_gain_delay.rs)

**Close-out.** The extra degree of freedom does not pay for itself on this
room: the binding limits are the per-seat regression budgets (and, in the
common-gain arm, the output ceiling consuming every positive boost), not
the send split. Retain the existing routing. The production solver already
optimizes per-source sub trims independently, so no constant-sum parameter
is added; adopt the existing per-source parameterization and reopen this
range only with a new explanation that predicts a different binding limit.
Reproduce with `ROOMEQ_SEND_STUDY_DIR=<fresh> cargo test --release -p
roomeq-workflow --lib large_room_independent_send_delay -- --ignored`.

## Historical comparison contract

`git log -- data_tests/roomeq/acoustic_corpus/baseline.json` identifies `fa4e3633f5b286266ecf198afe10c17b15a9b451` as the last commit changing the stored baseline. The file records macOS aarch64 and Rust 1.98. It does not record the generating source revision, input inventory, seed, or command. The commit that stores the file therefore establishes an upper bound on its source age, not the exact producing revision.

The metric contract subsequently changed. At `fa4e3633`, `evaluate_partition` centered each pre and post residual separately using an unweighted sample mean before calculating log-frequency-weighted RMS. Commit `7b4ca69f` changed the centering to use the frequency-weighted mean. Commit `f05aa2496814b8cf4b927487fec42746560e48b4` changed the reference again: pre and post now share the level fitted to the pre curve, with explicitly permitted gain accounted for. The commit also changed finalization and optimizer behavior. These changes make the old stored metric and the current metric different comparison contracts. The August file is still the file used for the enforced comparison.

For `measured_stereo_8361a`, the current clean-HEAD report gives four held-out post RMS values of 5.90122, 5.89229, 4.96986, and 4.98947 dB. It records mean post-minus-pre level changes of -2.36469, -2.36469, -1.51915, and -1.51915 dB on the corresponding reported bands. As a diagnostic, assuming the same aligned grids and log-frequency weights, independently recentering the current residuals gives a median post RMS of 5.074780 dB instead of 5.440884 dB, using `sqrt(post_rms² - mean_change²)` per seat. The stored baseline is 5.096657 dB. This calculation explains the sign and approximate size of this case's weighted-RMS baseline comparison under the later, frequency-weighted independent-centering contract. It is not a historical replay or a reconstruction of the August unweighted centering. The separately reported useful-output loss and p95 failures remain. Re-centering the output loss away is not a proposed fix.

For the FEM multiseat case, the current candidate reverted to identity and every recorded mean post-minus-pre change is zero. Independent recentering therefore cannot account for its current 1.438585 dB weighted-RMS baseline gap. Its stored baseline has 1.438872 dB improvement and 2.903892 dB maximum boost. This establishes a changed delivered candidate or an earlier scoring difference, but the available baseline file alone does not identify which change first caused it. The original generating report and exact source/input identities are needed for a decisive historical comparison.
