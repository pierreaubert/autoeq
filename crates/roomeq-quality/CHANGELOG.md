# Changelog

## Unreleased

- The field retake decision (seat, arm, reason) is now computed here as `field_retake_needs` and saved by the CLI; report clients present it without re-deriving. Preset-switch scoring gained a worst-protected-seat ranking (`preset_switch_ranking`).

- Acoustic baseline recalibration records the DSP identity version alongside the frozen graph digest. Baselines that predate this field use the original hash algorithm.
- Added per-seat fixed-level output loss with matched frequency support for gross cuts, loss relative to a supplied target, and delivered target shortfall.

- A training-only preset comparison scores the delivered outputs on the original level reference and checks median error, p95, upper-band error and output loss.

- Acoustic baselines can retain per-scenario provenance for the replayed preset, inputs, selected seed, executable, scoring protocol and training and reserved-seat results. Existing reference files still load.

- Added versioned field decisions with calibrated paired seat errors, independent-repeat variation, protected seats, out-of-band change and output limits. Paired clean and noisy scenarios in the larger inventories and retained listening conditions through trial import.

## 0.5.63

- `plan_abx_trials` sizes ABX studies under the exact binomial rule
  and returns an explicit `Impractical` plan (estimated requirement,
  exact cap, minimum detectable effect and achieved power at cap)
  instead of a silently clamped, underpowered trial count.

## 0.4.53

- Keep non-regressing corrections when the uncorrected room already exceeds
  absolute residual limits, while preserving runtime rejection for genuine
  residual regressions.

## 0.4.52

- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `roomeq-quality` as the canonical owner of RoomEQ metrics and acceptance policy.
