# Changelog

## Unreleased

- Command help now directs users setting up mains, subs or several listening seats to the RoomEQ stereo and 2.1 examples.

## 0.5.5

- Speaker benchmark stages share one root evaluation allowance
  (enabling refinement no longer doubles the budget); a local stage
  refused for lack of remaining allowance is a skip, exact ties keep
  the global candidate, and evidence summaries report per-stage and
  validation counts. Runs log the resolved preset/backend/seed/budget.

## 0.5.4

- Fix CLI integration-test binary resolution in per-target build layouts:
  `ProcessBinaryRunner` now resolves the `autoeq`/`roomeq` executables via
  Cargo's compile-time `CARGO_BIN_EXE_<name>` path, falling back to walking
  up from the test executable, instead of assuming a `deps/` directory.
  Every binary-spawning test in the `test-cli` lane failed with NotFound
  under `build/<crate>/<hash>/out` artifact layouts.

- Forward CLI smoothness-penalty settings into multi-driver crossover optimization.
- Inherited the workspace policy forbidding unsafe Rust code; cache-path tests
  now use explicit roots instead of mutating the process environment.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-cli` as the thin command-line boundary over AutoEQ workflows.
