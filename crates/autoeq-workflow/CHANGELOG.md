# Changelog

## Unreleased

## 0.5.7

- Raw configs are structurally validated before policy adaptation, so
  explicit non-finite policy values fail by name instead of being
  overwritten by preset defaults. Checkpoint state can carry the
  best candidate's detailed physical evaluation (additive).

- Add a smoothness-aware multi-driver crossover workflow while preserving the existing compatibility entry point.
- Added an explicit-cache-root speaker workflow entry point and inherited the
  workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-workflow` as the application boundary for speaker and headphone optimization.
