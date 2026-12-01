# Playback matrix and acoustic-failure triage (S8, 2026-12-01)

First-Ten rows 1 and 3 of `next-20261121.md`, executed under
`docs/EXECUTION_PROTOCOL.md` on main. Evidence is typed honestly:
**Observed (S8)** = lane actually run in this step on this host
(macOS aarch64, CamillaDSP 4.1.3, no PipeWire daemon);
**Recorded** = strongest prior observation in
`format_observations()` (`crates/roomeq-export/src/export_format.rs`),
not re-run here. A row must never be quoted at a stronger level than
its column says.

## 1. Routing layouts (48 kHz unless stated)

Layouts and matrices come from `scripts/check_routed_playback.py`
(unity diagonal on mains; sub feeds as listed; every PCM sample checked
against the matrix, tolerance 8 counts s32):

| Layout | Inputs → outputs | Sub feeds (per input, in order) | PipeWire | CamillaDSP |
|---|---|---|---|---|
| `stereo_2.1` | FL FR → FL FR + sub | .5 .25 | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `2.1` | FL FR LFE → FL FR LFE | .5 .25 .125 | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `2.2` | FL FR LFE → FL FR LFE LFE2 | .5 .25 .125 / .25 .125 .0625 | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `5.1` | FL FR FC SL SR LFE → same | .5 .25 .125 .0625 .03125 .015625 | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `height_surround` | FL FR TFL TFR SL SR → same + sub | six feeds as above | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `all_aux` | AUX10–13 AUX0 AUX63 → same + AUX14 | six feeds as above | Recorded PCM 1.0.5/1.4.2 | PCM contracts observed (S8) |
| `height_aux` (mixed) | FL FR TFL TFR AUX0 AUX63 | — | **Refused at export** | Plays (recorded 4.1.3) |

Notes:

- The six supported layouts are homogeneous per endpoint. The mixed
  `height_aux` layout is refused for PipeWire in
  `crates/roomeq-export/src/conformance/validate.rs`: "PipeWire 1.0.5
  and 1.4.2 silence the auxiliary signals. Use CamillaDSP to preserve
  this layout…". This surfaces at target selection through
  `query_export_capabilities_at_sample_rate`, before solving.
- PipeWire playback evidence is **48 kHz only** (the runner asserts the
  daemon clock via `pw-metadata`). It was not re-run in S8 (no daemon on
  this host); requalify via `scripts/run-pipewire-export-tests.sh` on
  Linux before advertising beyond the recorded scope.
- "PCM contracts observed (S8)" for CamillaDSP = 12 ignored PCM tests
  executed against the stock 4.1.3 binary in this step (fixed shelves at
  44.1/48/96 kHz, polarity/delay, routed channel matrix, Linkwitz-Riley
  gain, FIR/IIR mix, shared-sub branches, measured sub placement), plus
  `tool_contract_camilladsp_routed_export_can_be_validated_locally`
  (`--check`). Full exported-config replay per layout remains the
  recorded `scripts/run_camilladsp_backend_contracts.py` lane, which is
  currently blocked at base (see §3).

## 2. Formats: strongest observation, and what S8 actually ran

| Format | Strongest scope (recorded) | Ran in S8 |
|---|---|---|
| CamillaDSP | PCM playback, 4.1.3, routed/serial contracts 44.1/48/96 | **Yes**: 167-test portable lane, 23-test camilladsp filter, 12 PCM contracts, `test-cli` 65 |
| PipeWire | PCM playback, daemons 1.0.5 + 1.4.2, six layouts, 48 kHz | No (Linux-only) — recorded |
| Biquad coefficients | Typed receiver, 44.1/48/96 kHz | **Yes** (in portable): 3 stereo presets + 3 fractional-delay comparisons pass, one-sample shift recovered per rate |
| Wavelet | Serialized 127-band values; Android playback pending | **Yes**: lane passes at 44.1/48/96 (≤0.05 dB at published bands) |
| EasyEffects | Stock playback 7.1.6 at 48 kHz | No (docker lane not run) |
| Equalizer APO | Stock 1.4.2 under Wine 44.1/48/96; native Windows pending | No |
| REW Generic | Typed impulses 44.1/48/96 + GUI reopen | Portable harness rows only; live-API lane needs a REW instance |
| Roon DSP | Syntax-only; private-zone run pending | No |

Named mutation-sensitive checks (registry `qa/registry/escaped-defects.json`,
30 defects): slope — `pipewire_fixed_shelf`, `apo_fixed_shelf`,
`rew_shelf_controls`; resonance — `pipewire_pass_resonance`; sub
assignment — `camilladsp_second_sub_swap`, `pipewire_sub_position_case`,
`pipewire_mixed_aux_silence`. Their healthy regression tests passed
inside the S8 portable/camilladsp runs; the mutant-injection lane
(`just qa-roomeq-escaped-defects`) itself is blocked by the base defect
in §3, so "changed X fails a named check" is recorded evidence, not
re-executed mutation evidence in S8.

## 3. Base defect found by S8 (blocks two lanes, not fixed here)

`roomeq-workflow` **lib test target fails to compile at base** under the
feature/profile combinations used by `scripts/run_camilladsp_backend_contracts.py`
and `scripts/check_escaped_defects.py` (802 errors, cannot-find-type
class in r2factor-extracted test modules). Library targets and the
nextest lanes above are unaffected. Candidate fixes exist in the parked
batch's workflow test edits; importing them wholesale is an S7-scope
decision. Until fixed, `just qa-export-camilladsp` and
`just qa-roomeq-escaped-defects` cannot complete on main.

## 4. The eight acoustic failures — triage

Fresh S8 run: `just qa-roomeq-acoustic-pr` on main reproduced all three
PR scenarios failing (12 violations, 0 promotions). The other five rows
carry the recorded nightly values from
`qa/pilot/acoustic-baseline-diagnosis.md` (frozen-preset rerun).
"First violated" lists the current absolute check before historical
baseline comparisons.

| # | Case (owner) | First violated condition | Competing explanation | Smallest distinguishing intervention |
|---|---|---|---|---|
| 1 | FEM medium multiseat (engine) | Held-out improvement below threshold: median 0.000 dB, useful rate 0/5, candidate reverts to identity | Finalization rejects every candidate vs scoring-contract change (recentering cannot explain it: mean level changes are 0) | Trace first rejected candidate's gate in the frozen graph's `stage_outcomes`; name the binding gate |
| 2 | FEM large multiseat 2.1 (engine) | Min improvement 0.000 dB; crossover splice cancellation 25.061 dB @86.3 Hz vs 3 dB budget (reference 5.363 dB); 24/41 trials die there first | Sub timing (17.5 ms cuts worst to 11.864 dB but then fails acoustic boost 22.0 vs 12.5 dB) vs search never scores complete branch phase | Joint per-seat timing search that must clear splice **and** boost simultaneously on fitting seats |
| 3 | FEM small stereo 2.2 MSO (engine) | Min improvement 0.000 dB; after seat-map repair, first failures: useful-output 4.044 vs 3 dB (L@lp1), then correlated bass (36/96), useful-output (32/96), crossover (9/96) | Training score omits simultaneous L+R bass and useful-output, so search walks into refusable region | Add both quantities to the training score, replay same seed/grid |
| 4 | FEM home cinema 5.1 (engine) | Min improvement 0.000 dB; zero feasible candidates reach delivery | Binding finalization constraints evaluated too late waste the evaluation budget (boost backstop, per-seat regression) | Record first-failed check per stage (already instrumented on parked branch); test a cheaper in-search binding signal |
| 5 | Measured stereo 8361A (quality/DSP) | Unexplained useful-output loss (fresh worst 3.098 dB RMS; mean level change −2.365 dB) and held-out p95 regressed (+1.881 dB vs baseline) | Level/centering convention explains most of the RMS baseline delta (+0.344 fresh) but **not** output loss or p95 | Fixed-level per-seat replay separating target-accounted cut from unexplained loss at the worst seat |
| 6 | Measured stereo T7V (quality/DSP) | Bass/useful output fell; upper-band timbre regressed (recorded; improvement 0.341 dB) | Historical roughness/RMS conventions vs an actual delivered-level/response change | Inspect actual level and response deltas first (inventory §), before any historical comparison |
| 7 | FEM medium stereo 2.1 (QA, historical) | Absolute checks pass; historical only: RMS +1.635, p95 +3.158, improvement −1.519 dB (fresh) | Metric-contract change (centering commits `7b4ca69f`, `f05aa249`) vs a changed delivered candidate | Re-score the same frozen graph under both centering contracts on the same grid/reference |
| 8 | Measured stereo D3V (QA, historical) | Absolute checks pass; historical RMS + improvement margins missed (recorded 4.571 dB / 0.661 dB) | Same metric-contract question as #7 | Same dual-contract re-score as #7 |

Decision rule for the first review (plan L36): advertise only the six
homogeneous PipeWire layouts and CamillaDSP for mixed; no solver change
is justified by cases 7–8 until the dual-contract re-score runs; cases
1–4 justify at most one engine experiment at a time (S7/S10), cases 5–6
need the fixed-level replay before any gate or baseline moves. No
baseline was updated and no gate was weakened in S8.

## 5. Lanes run in S8 (logs in the session archive)

`just qa-export-portable` exit 0 (coefficients + 167 export tests) ·
ignored CamillaDSP PCM contracts 12/12 · camilladsp nextest filter
23/23 · `just qa-export-wavelet` exit 0 · `just test-cli` 65/65 ·
`just qa-roomeq-acoustic-pr` exit 1 by design (enforced failures above,
report at `target/qa/roomeq-acoustic-pr.json`) ·
`just qa-export-camilladsp` and `just qa-roomeq-escaped-defects` blocked
by §3. PipeWire daemon, EasyEffects docker, APO/Wine, REW live API and
Roon lanes were not run on this host.
