# FEM multiseat finalization investigation

Investigated 22 November 2026 at `2a18442e11bc7d43351ce0bfba265a72714f58e3`, with a dirty working tree. The frozen corpus is synthetic FEM data, not an acoustic recapture or hardware qualification. The original QA receipt `target/qa/roomeq-acoustic.json` and `/private/tmp/roomeq-acoustic-head.log` predate the separate fix to keep reserved sweeps out of optimizer/finalizer decisions. Do not treat their held-out rows as independent validation of that run.

## Reproduction and finding

The original receipt records seeds 424242, 424259, 424283, 424315 and 424351. Each has topology score 5.16964848 before and after, `safe_fallback`, and `no_candidate_within_electrical_acoustic_limits`. The exported structural fallback is not literally all-unity: it retains R input-level alignment -0.145546 dB and final channel-level alignment -1.078485 dB. Its runtime report explicitly says `baseline_structural_alignment_changes_response`. Do not infer that its calibrated output is identical to the original inputs.

An independent training-only public CLI run used only `left_lp0..2.csv` and `right_lp0..2.csv` from the frozen config, with no reserved sweeps supplied to the command:

```sh
cargo build --profile qa -p roomeq-cli --bin roomeq
RUST_LOG=roomeq_workflow::room_optimization::room_optimization_result=debug,roomeq_workflow::room_optimization::finalization=info \
  target/qa/roomeq --config data_tests/roomeq/generate/fem/medium_multi_seat/config.json \
  --override-config data_tests/roomeq/acoustic_corpus/qa_optimizer_de_multiseat.json \
  --output /private/tmp/fem-training-only-424242-current.json
```

It completed successfully and also delivered the structural fallback. It evaluated 31 candidates: zero-strength passed as an identity candidate, then final selection chose the baseline with `no_candidate_with_meaningful_improvement`. This is evidence for this training-only run, not a counterfactual for every corpus seed or the corrected QA runner.

The full-strength representative intermediate correction is useful before finalization: channel target-weighted RMS 3.8044→3.6083 dB (L), 3.7829→3.5960 dB (R); the runtime multiseat median is 4.7095→3.7262 dB, p95 10.5905→8.0200 dB, worst 9.8531 dB, worst-position improvement 0.9733 dB. It has 5.2261 dB maximum boost and realization discrepancy approximately 1.4e-14 dB. These representative/pre-final numbers are not the final delivered graph or an independent protected-seat acceptance.

## Final candidate boundaries

The optimizer uses 20–500 Hz, DE seed 424242, up to seven filters, configured `max_iter = 3000` and minimax multi-measurement. The graph records each adaptive search and refinement separately. The runtime policy allows 12 dB boost, −12 dB minimum headroom and 0.25 dB worst-position regression. Finalization assumes unit peak input, a 0 dBFS electrical ceiling, at most 12 dB of static attenuation, at most 3 dB of unexplained main useful-output loss and at least 0.25 dB primary improvement. The full-strength graph requests 6.26425 dB (L) and 4.86220 dB (R) attenuation before alignment. The half-strength graph requests 3.22648 and 1.93249 dB, and the quarter-strength graph 1.62509 and 0.39143 dB.

Rerunning the CLI command above with numerical refusal records identified the left output at **65.6503 Hz** in each of the following five trials. The right output stayed within the ceiling. Each trial evaluated 8,206 frequencies with the declared unit peak inputs. The test bounds sampled digital sine waves. Determining speaker or amplifier capacity would require a calibrated physical-drive measurement.

| Output attenuation trial strength | Left peak after alignment, ceiling 0 dBFS |
|---:|---:|
| 1.000 | +1.4020 dBFS |
| 0.875 | +1.3838 dBFS |
| 0.750 | +1.3639 dBFS |
| 0.625 | +0.8834 dBFS |
| 0.500 | +0.1028 dBFS |

The saved graph records the output, contributing inputs, frequency, linear amplitude and ceiling in the failing trial’s `gate_checks` under `final_correction_selection`. This run again selected the structural fallback with `no_candidate_with_meaningful_improvement`. [Final selection and electrical check](../../crates/roomeq-workflow/src/room_optimization/finalization.rs)

The full-strength common attenuation trial loses 6.94–9.53 dB of useful output across training seats against the 3 dB limit; 0.5 strength still loses 3.006–4.515 dB. At 0.375 strength the output trial is closer but R seat 0 loses 3.34580 dB. These are training seats, not reserved sweeps. The 0.25 output and common trials pass earlier selection boundaries but fail frozen configured EPA spectral-flatness non-regression: L seat 0 rises 6.532818→6.609887 dB (+0.077069), R seat 0 rises 7.121179→7.235124 dB (+0.113945), against a 1e-9 dB rounding tolerance. At 0.125 output/common the configured whole-playback improvement is 0.144967 dB, below 0.25 dB. The 0.0625 and 0.03125 output trials yield 0.074695 and 0.037887 dB, respectively. These checks come from `final_correction_selection` in the saved training-only graph.

The EPA diagnostics record a frozen target and baseline on a shared 200-point grid, separate sample hashes, normalized-to-pre and level offsets -0.0000349/-0.0000512 dB. Their full measured-curve evaluation band is 20–20,000 Hz, wider than the optimizer's 20–500 Hz correction band; the scorecard records common usable overlap 20–777.323 Hz. This is a material objective mismatch to investigate, not proof that either target alignment or its broader full-spectrum guard is incorrect. The raw CSV files extend to 20 kHz; overlap reflects the evaluated seat evidence, not missing file endpoints. No gate was relaxed to make this fixture pass.

## Runtime history and limitations

The baseline corpus warning diagnostics repeatedly report p95 16.59360 dB, worst 28.31313 dB and `runtime_policy_violation_reverted` even where the eventual replay has different measurements. This is not sufficient to call those values fresh measurements of each final candidate. `room_optimization_result.rs` preserves original refusal checks before rolling correction back and attaches refreshed quality; `finalization.rs` deliberately retains stage refusal evidence and `seat_replay.rs` reevaluates runtime evidence after replay. In the training-only 0.5 spectral trial, the stored checks include both the inherited 16.59360/28.31313 values and a separately recorded 12.52263/15.2473 refusal; the current representative runtime pre-p95 is 10.5905. Runtime residual limits are conditional on regression, so a post-p95 above 6 dB alone does not prove a veto. The inherited report complicates interpretation and may make a historical refusal appear beside a later graph; this investigation does not establish that clearing it would admit a safe nonidentity graph.

The command above regenerates the training-only selection and refusal records. This checkout also retains the repeat in `target/commissioning-dev/fem-electrical-receipt-dvougqfo/graph.json`. The corpus has three training positions and two reserved positions per channel. The following experiments use only the former. [Partition and replay protocol](acoustic-baseline-diagnosis.md#after-freezing-the-preset)

## Where the quarter-strength correction misses the target

The public CLI reproduced all 31 selection verdicts with the same parameters, observed values and limits. For the two refused seats, the new detail partitions the same 200 samples without moving a target, changing the playback level, resampling the grid, or fitting a new offset within either band. The 82 samples from 20 to 500 Hz carry 24.46% of the full-grid ERB integration weight. The other 118 samples lie above 500 Hz and carry 75.54%. These percentages describe this fixture's spectral integration. They give each seat its own comparison.

| Training seat and frequency range | RMS against frozen reference, before → after | Spectral-shape RMS using full-grid centering, before → after |
|---|---:|---:|
| L seat 0, 20–500 Hz | 9.662 → 10.854 dB | 11.076 → 11.121 dB |
| L seat 0, above 500 Hz | 5.704 → 4.456 dB | 4.095 → 4.218 dB |
| R seat 0, 20–500 Hz | 10.076 → 10.493 dB | 11.840 → 11.946 dB |
| R seat 0, above 500 Hz | 6.539 → 6.217 dB | 4.662 → 4.805 dB |

For both seats the delivered quarter-strength trial increased target error **inside the fitting band** on the frozen reference. The spectral-shape score used by the gate also worsened on both sides of 500 Hz. The wider scoring band alone therefore cannot explain either refusal. On this pure-ERB configuration the weighted sum of the two squared shape RMS values reproduces the squared full score on each seat. Keeping the same references matters here. For L seat 0 the full-grid ERB mean shifts from 2.1754 to 0.3609 dB, so its shape change above 500 Hz has a different sign from the level-sensitive change there.

To reproduce, open the `correction_strength_0.25000_sub_0.25000_output` check under the `final_correction_selection` stage. Decode the check’s JSON diagnostic, then read `erb_error_by_correction_band` from the JSON diagnostic of each failed seat in `gate_checks`. The new run’s channel chains and every earlier selection observation, diagnostic and verdict matched the published arm after excluding this optional breakdown. [Spectral comparison](../../crates/roomeq-engine/src/output/epa_flatness.rs) · [Reference and stage semantics](../../docs/ROOMEQ_MANUAL.md#frozen-spectral-target-error)

## Training-only filter gain experiment

The first intervention tests whether permitting positive PEQ gains during fitting costs the selected preset its electrical margin. Compare the published override with a copy that changes only `optimizer.max_db` from `12.0` to `0.0`. Keep the same six training sweeps, seed 424242, filter count, iteration limit, alignment, and all finalization criteria. Use a fresh output directory for each arm. A per-filter limit bounds the proposed PEQs. The deployment check still measures the complete output after channel alignment.

Select the cut-only arm for reserved-seat replay only if the training finalizer accepts a nonidentity preset that meets the existing minimum benefit and all protected-seat and output limits. If both arms retain the same structural preset, compare their delivered DSP and refusal records and leave the reserved sweeps closed. This one-seed diagnostic decides whether to pursue this intervention on the multi-seed corpus. It cannot qualify a new default.

| Training result | Published ±12 dB PEQs | Cut-only PEQs from −12 to 0 dB |
|---|---:|---:|
| Recorded optimizer evaluations across both channels and all passes | 140,767 | 106,896 |
| Finalization candidates evaluated | 31 | 11 |
| First full-strength output refusal | Left output +1.4020 dB above the digital ceiling | Runtime policy refusal with retained p95 and worst residual checks |
| Quarter-strength output refusal | Frozen spectral shape regressed on L and R seat 0 | Whole-playback improvement 0.097597 dB, minimum 0.25 dB |
| One-eighth-strength whole-playback improvement | 0.144967 dB | 0.054568 dB |
| Delivered correction | Structural fallback | Same structural fallback |

Both CLI processes exited successfully. Their delivered channels and global stages compare equal, including the two R alignment gains. The SHA-256 is `572255142d3a70540589a4cea17a8dcca4c14a75e8e81ca357e7aa42d26e1417` for the compact UTF-8 JSON object containing `channels` and `global_plugins` (empty when absent), with sorted keys. The complete files include the different optimizer settings and diagnostics. The optimizer stopped each fitting pass according to its configured rules, so actual work differed. No reserved sweep was opened for this experiment.

Reproduce both arms with the public CLI command above, once with the published override and once with a copy whose `optimizer.max_db` is zero. Read `metadata.optimizer_evidence.runs_by_channel` for the evaluation counts and the `final_correction_selection` stage for the individual refusals. The experiment rules out a blanket ban on positive filter gains as a sufficient fix for this case and seed. A fit that explicitly prices the *complete* channel transfer after relative alignment remains a separate hypothesis.

## Fit PEQ gains against the aligned outputs

**Protocol fixed before evaluating the new candidates.** Start from the published seven-filter search on the six training sweeps, seed 424242, at 48 kHz. Keep each emitted peak's frequency and Q. Fit two independent coefficients to the gains in dB. Scale positive gains by one of 0, 0.125, 0.25, 0.5, 0.75 and 1. Scale negative gains by one of 0.125, 0.25, 0.5, 0.75 and 1. Include zero correction as a separate control. This gives 31 candidates. The published search also evaluated 31 candidates on this input, including its three attenuation modes. The challenger spends its evaluations on the balance between peaks and cuts, using the existing per-output attenuation mode throughout.

For every point, run the native graph preparation, electrical attenuation, final relative alignment, and training-seat checks. Rank only feasible, nonidentity candidates using the native delivered score. Require the existing 0.25 dB whole-playback benefit, every seat’s benefit and spectral checks, useful output, electrical ceiling, and final alignment. Preserve the first candidate on numerical ties within 1e-9 dB, visiting smaller boost factors first and then smaller cut factors. The diagonal full- and quarter-strength controls must reproduce the public run's electrical and spectral refusals. Freeze a winning preset and its training record before opening reserved data. If no candidate qualifies, retain the structural preset and leave the reserved sweeps closed.

The 31-point training run produced one passing control, the structural preset. Thirteen alternatives first failed electrical replay, ten reached a runtime-policy refusal, four missed the primary improvement floor, two failed a seat or useful-output check, and one failed frozen spectral shape. The 0.25-boost, 0.125-cut alternative reached 0.2427 dB against the required 0.25 dB. Its later checks were not reached. All six diagonal controls matched the public CLI’s emitted verdict, score or full refusal diagnostic.

**Follow-up fixed before comparison.** Compare two searches with 256 additional complete graph evaluations each. The first gives all cuts a common factor. The second fits separate cut factors for octave bands centered at 15.625, 31.25, 62.5, 125, 250 and 500 Hz. Both keep the fitted frequencies and Q values. Both sample positive gain factors from 0 to 0.5, a range chosen because a number of stronger candidates exceeded the output ceiling. Cut factors span 0 to 1. Use the same deterministic Halton sequence starting at index 1. Base 2 supplies the boost factor, scaled by 0.5. Square the coordinates for cuts to sample smaller corrections more densely. Use base 3 for the common cut and successive prime bases 3 through 17 for the six octave cuts. Apply the same hard native checks and training score to both searches. Compare feasible counts at equal evaluations. Freeze the lowest-scoring feasible graph across these searches, keeping the common-cut arm on a numerical tie. Only that graph is eligible for reserved-seat replay.

**Reserved-seat comparison specified before opening the responses.** The training search selected the octave-cut graph with playback SHA-256 `1a4a43673f9bac523912d105e9040ae1e9332a833096d0f2e7a3860d17814134`. Compare that exact graph with the stock preset for the same seed. The stock preset and the zero-strength *trial* differ by 0.0525 dB in their final R alignment. Use the preset the CLI delivers. Verify both identities before scoring. Apply the corpus's existing 20–500 Hz normalized quality calculation, its 200 Hz modal transition, absolute gate and five configured perturbations. Report all four source-position pairs, the median error and the worst individual change. Record output loss independently of the normalized shape result. This is the evaluation set for this experiment. Further tuning requires fresh evaluation data.

## Training selection and reserved-seat results

Two independent fits reproduced the same 543 trial records, chosen gains and playback digest. Each fit used copies of two configuration files and six training sweeps in an isolated directory. The six shared strength settings reproduced the public CLI's pass or refusal, score and full numerical diagnostic. A fresh CLI run also reproduced the delivered channels of the stock comparison preset, whose playback SHA-256 is `30d65103a263f923fc3c24e3b749cff6954d9da0e38d80d46485e7caac234c52`.

| Training search | Graphs | Eligible corrections | Electrical ceiling | Runtime policy | Primary benefit floor | Seat or useful output | Frozen spectral shape | Zero benefit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coarse gain grid, including zero | 31 | 0 | 13 | 10 | 4 | 2 | 1 | 1 |
| One common cut factor | 256 | 15 | 39 | 76 | 76 | 41 | 9 | 0 |
| Separate octave cut factors | 256 | 5 | 27 | 57 | 58 | 89 | 8 | 12 |

The refusal columns count the first boundary reached. Twelve octave trials passed the native trial as zero-benefit results. The best common-cut and octave-cut corrections improved the configured training score by 0.3563 and 0.4176 dB respectively. The chosen trial kept seven left and six right peaks. Each of its six training-seat improvement lower bounds was positive, ranging from 0.186 to 0.746 dB. The more flexible search found the best individual result and fewer eligible corrections at the same budget.

| Source and reserved position | Shipped preset RMS | EQ with candidate trims held on both sides | Candidate RMS referenced to the shipped preset | Improvement on switching presets |
|---|---:|---:|---:|---:|
| Left, position 1 | 6.073 dB | 4.939 dB | 5.839 dB | 0.234 dB |
| Left, position 2 | 5.855 dB | 4.768 dB | 5.695 dB | 0.160 dB |
| Right, position 1 | 6.138 dB | 5.198 dB | 5.930 dB | 0.208 dB |
| Right, position 2 | 5.849 dB | 4.909 dB | 5.679 dB | 0.170 dB |

**What the fitted EQ contributes.** The standard 20–500 Hz corpus replay holds each preset's electrical attenuation and channel alignment on both sides of its comparison. Under that convention median reserved RMS fell from 5.964 to 4.924 dB. The least improved source-position pair gained 0.940 dB. The pooled 95th-percentile absolute residual fell from 11.817 to 9.789 dB. Reserved unexplained output loss was 1.920 dB RMS on the left and 1.283 dB on the right. In bass alone it was 2.255 and 1.498 dB respectively. Across the five configured noise perturbations the largest increase relative to the candidate's nominal RMS was 0.0021 dB.

The candidate passed the current absolute quality gate on this marginal comparison. The structural preset missed its required reserved-seat benefit. The candidate still missed the stored macOS historical comparisons by 0.399 dB on weighted RMS, 0.722 dB on p95 residual and 0.399 dB on improvement. Preserve the historical baseline. [Selection checks](../../crates/roomeq-workflow/src/room_optimization/finalization/delivered_peq_study.rs) · [Corpus scoring](../../crates/roomeq-qa/src/acoustic.rs)

**What changes when the listener switches presets.** A follow-up calculation kept both frozen graphs, the four reserved sweeps and the playback level fixed. It used the output of the shipped preset as the reference and the output of the selected preset as the candidate. Median RMS fell from 5.964 to 5.767 dB. The worst pair improved by 0.160 dB. The pooled p95 residual rose from 11.817 to 12.242 dB. Full-band output loss reached 3.713 dB RMS on the left and 3.197 dB on the right. Bass loss reached 4.024 and 3.358 dB respectively. The native scorer flagged full-band loss, bass loss, p95 regression and upper-band regression. An independent Python receiver evaluated every serialized peak and gain on the raw CSV grids. It reproduced 18 seat and aggregate values within 2 × 10⁻¹¹ dB. Both assessments use the same preset and seats. The difference comes from which playback baseline defines the source level. [Matched-safety baseline](../../crates/roomeq-workflow/src/room_optimization/seat_replay.rs) · [Independent receiver](../../scripts/check_fem_preset_comparison.py)

### Could the fitting sweeps have caught the problem?

Yes. We repeated the original 543 proposals using the same staged six training sweeps and two configuration files. Every trial that passed the original electrical, acoustic and configured-improvement checks entered a second comparison. We saved its native preset, reopened it, and compared its delivered response with the shipped structural preset at the same source level. The follow-up used fixed limits of 0.25 dB minimum median training improvement, 0.25 dB maximum p95 regression, 0.5 dB maximum upper-band regression and 3 dB maximum full-band or bass output loss. The first threshold borrows the numerical value of the existing configured mean improvement requirement and applies it to the fixed-level median. These limits serve an engineering comparison within this case. The reserved-seat results had already been seen when we designed the follow-up. [Training implementation](../../crates/roomeq-workflow/src/room_optimization/finalization/delivered_peq_study.rs) · [Training score and policy](../../crates/roomeq-quality/src/preset_switch.rs)

| Fitting-seat result | Observed across the 20 eligible presets |
|---|---:|
| Previously eligible common-cut and octave-cut trials | 15 and 5 |
| Median change on switching | −0.218 to +0.126 dB improvement |
| Shipped p95 absolute error | 14.778 dB |
| Candidate p95 absolute error | 16.272 to 16.760 dB |
| Missed median, p95 and upper-band limits | All 20 missed each limit |
| Exceeded full-band output-loss budget | 7 |
| Exceeded bass output-loss budget | 6 |
| Qualified replacements | 0 |

Two separate fits produced the same original training receipt, the same 20 candidate DSP hashes, and identical fixed-level metrics and decisions. The independent receiver read each published candidate and the six staged CSVs. It reproduced 520 numerical results within 5.3 × 10⁻¹¹ dB and checked all 80 full-band loss, bass loss, median-improvement and p95 decisions. The ordinary acoustic QA command now reports fitting-seat and reserved-seat comparisons for registered challengers. In the public FEM scenario both registered configurations deliver the same fallback. On the 8361A fixture the registered configurations deliver different graphs and the switch regresses the p95 and upper-band metrics. Its derived positions retain their perturbation evidence class. [Independent receiver](../../scripts/check_fem_preset_comparison.py) · [Acoustic QA](../../crates/roomeq-qa/src/acoustic/preset_comparison.rs)

**Decision.** Retain the shipped structural preset on this case. The extra gain search produced zero qualifying replacements. On fresh rooms and seeds, compare the current selector, a simple common-gain search, and octave-cut fitting at equal graph evaluations. Measure wall time, eligible rate, worst-seat error and output loss. Carry the useful-output policy for isolated mains and the operator’s authorized trims into a routed study before proposing a new default.

The public PR-tier QA command also exercised the ordinary routing path. Its stereo-plus-sub FEM challenger increased median error by 0.161 dB on fitting sweeps and 0.155 dB on reserved sweeps. Seat replay validates the saved bass-management matrix against the routed graph and applies the routes once. A mismatched matrix or an additional global crosstalk-cancellation stage leaves the whole-preset comparison unavailable. The Markdown report shows fitting and reserved changes and the worst bass loss for each evaluated pair. [Routing validation](../../crates/roomeq-workflow/src/electrical_headroom.rs) · [QA report](../../crates/roomeq-qa/src/acoustic.rs)

We repeated the fit after the DSP identity algorithm changed. The historical winner retains version 1 digest `1a4a43673f9bac523912d105e9040ae1e9332a833096d0f2e7a3860d17814134`. The new training receipt reports version 2 digest `29bec5210d2ff51856e4c9c300b140e30fc5e90514e41eb81cb9f7d5c8c51a56` for that same processing. Before scoring the reserved positions, Rust checks each saved preset under its recorded version and verifies the selected graph against the original preregistration. Independent replay reproduced all 520 fitting measurements, 80 gate flags and 18 reserved comparisons under both versions. The worst reserved bass loss was 4.024 dB in both. Substituting the wrong version on the selected preset failed verification. Earlier training archives that omit the trial bundles can still support the two-preset reserved comparison when both end presets are present. [Reserved replay](../../crates/roomeq-qa/src/acoustic/tests.rs) · [Independent comparison](../../scripts/check_fem_preset_comparison.py)

To reproduce, start from the workspace root and use a fresh study directory. The first test writes the original training receipt, the structural and selected presets, all eligible candidate bundles under `switch-candidates/`, and the fixed-level training results in `training-switch.json`. The first Python invocation reads only fitting data. The second Rust test binds the historical winner, reopens both presets and writes the reserved-seat comparison. The last command checks those four source-position pairs independently.

```sh
study_parent="$(mktemp -d)"
export ROOMEQ_PEQ_STUDY_DIR="$study_parent/evidence"
cargo test --profile qa -p roomeq-workflow --lib \
  room_optimization::finalization::delivered_peq_study::fem_delivered_peak_gain_fit -- --exact --ignored
python3 scripts/check_fem_preset_comparison.py --training-only "$ROOMEQ_PEQ_STUDY_DIR"
cargo test --profile qa -p roomeq-qa --lib \
  acoustic::tests::replay_frozen_fem_gain_study -- --exact --ignored
python3 scripts/check_fem_preset_comparison.py "$ROOMEQ_PEQ_STUDY_DIR"
```

## Old and new ranks for the same 20 proposals (25 November 2026)

The switch receipt now joins every eligible proposal to its old
configured-reference score and ranks the frozen proposals under both
scorers (`old_rank`/`new_rank`, 1 = best, lower score wins), with the first
gate violation as `rejection_reason` and a worst-seat ranking record. The
independent checker recomputes all 20 rank rows, the identity control
(incumbent scored against itself: exactly zero change), and a cut-removed
control: deleting trial 49's tagged safety cut (4.991 dB across both
channels) moved the delivered level by 3.102 dB, reproduced independently
from the retained mutant bundle.

The scorers agree on the top two proposals and on rejecting all 20, but
only 3 of 20 ranks coincide overall. The old scorer's ranks 4 and 5
(trials 49 and 283) fall to new ranks 20 and 19 once the switch is priced
at fixed source level; both fail on unexplained bass output loss with the
largest worst-seat regressions (+0.243 and +0.198 dB). Old rank 17
(trial 135) rises to new rank 4. Rejection-only agreement validates the
diagnostic; it does not yet earn a production promotion, because no
proposal on this case is a useful switch under either scorer.

## Production fitting scorer (opt-in, 25 November 2026)

`finalization.protected_preset_scoring` (default off) re-ranks accepted
candidates inside selection: the structural incumbent is frozen once,
the best eight accepted candidates are replayed at the fitting seats and
scored as fixed-level preset switches ordered by worst protected seat,
and a candidate that does not beat the incumbent is not delivered. On
this stereo case the CLI delivered the same safe fallback with the flag
on and off; the single shortlisted (identity) candidate was recorded
infeasible with its incumbent playback hash. On the 5.1 case no trial
reaches acceptance, so the scorer is vacuous there and the delivered DSP
identity is unchanged (`c3f451d2…`). Fixture tests cover both directions:
a harmful switch is rejected and a useful 1 kHz cut is delivered. Keep
the flag off by default until a case produces a useful winner the old
ranking missed.
