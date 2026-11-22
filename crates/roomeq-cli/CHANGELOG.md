# Changelog

## Unreleased

## 0.5.12

- Run-log appends are checked: destination and assets-directory
  containment are validated before writing (symlink/non-file
  destinations refused), existing content is appended with one
  checked write and a separator repair, never read-modify-rewritten,
  and failures propagate instead of warning silently. Schema
  baselines regenerated (loudness basis).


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
