# Changelog

## Unreleased

- Added `optimizer.finalization.protected_preset_scoring` (default `false`, omitted from serialized form while off).

- Added `DspIdentityVersion` for persisted DSP hash receipts. New producers use `CURRENT`. Unversioned archives use version 1 and unknown version numbers fail decoding.
- Playback summaries identify training checks by input and position. A stereo assessment at one position reports both routes and their individual results.
- Measured IR declarations support distinct sessions, seats and repeated takes per physical output. A primary take selects the displayed response when several are available. Legacy declarations remain readable.

## 0.5.18

- `FilterVetoVerdict` carries an explicit `LoudnessBasis`
  (level-matched shape) so serialized verdicts cannot be read as
  absolute-loudness measurements. Schema baselines regenerated.

## 0.5.17

- Validation now rejects non-finite/out-of-range numeric policy fields
  by name across the optimizer config tree (programmatic configs could
  previously smuggle NaN past ordered comparisons), documents the
  scalar-loss units of the adaptive filter thresholds, accepts an
  optional explicit `search_budget` policy with consistency checks
  against the legacy fields, and reports resolved filter thresholds
  with their unit in the perceptual policy report. Schema baselines
  regenerated.

## 0.5.16

- `QaSeedOutcome` gains optional `elapsed_millis` and
  `optimizer_evaluations` (serde-defaulted, absent when unrecorded), so QA seed
  records carry per-seed wall time and evaluation totals.

- Introduce the breaking RoomEQ 3.0.0 configuration contract: derive logical
  stereo inputs from `L`/`R`, add canonical implicit home-cinema `LFE`, and
  describe measured subwoofers as ordered physical `subwoofers.outputs` with a
  `strategy`. Reject legacy stereo `LFE` mappings, invalid output references,
  duplicate output IDs, and crossover/output count mismatches.

- Record the crossover-safety-restoration basis on accepted bass source routes (`BassManagementSourceReport.safety_restored`).

- Add backward-compatible classified stage checks to RoomEQ stage outcomes and output metadata.
- Reject crossover frequency ranges that are non-finite, non-positive, or not strictly increasing.
- Resolve file-backed target paths and validate required target files, excursion bounds, CTC robustness, continuous-area priors, height references, supporting-source names, and duplicate subwoofer mappings.
- Leave filesystem-backed acoustic validation pending for the workflow adapter
  and include inline CSV fallbacks in resolved-resource validation.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.5.14

- Add backward-compatible serialized `speech_transmission` results for measured channel and physical-driver impulse responses, including full-STI modulation values, octave MTI and capture warnings.

## 0.4.51

- Established `roomeq-model` as the canonical owner of RoomEQ configuration and DSP contracts.
