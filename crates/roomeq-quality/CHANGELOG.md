# Changelog

## Unreleased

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
