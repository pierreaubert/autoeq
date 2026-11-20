# Changelog

## Unreleased

## 0.5.11

- Regenerated schema baselines for the search-budget policy, filter
  threshold reporting, and threshold unit documentation.

## 0.5.10

- Regenerated input/output schema baselines: `QaSeedOutcome` elapsed and
  evaluation fields, plus the previously stale `time_budget_seconds`
  optimizer field.

- Include inline CSV fallback paths in dry-run resource reporting.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.5.9

- Support the measured-IR STI report contract and require the updated RoomEQ workflow, model, engine and export crates.

## 0.4.51

- Established `roomeq-cli` as the thin command-line boundary over RoomEQ workflows.
