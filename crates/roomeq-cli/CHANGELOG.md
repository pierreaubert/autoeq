# Changelog

## Unreleased

- Wavelet target advice and standalone conversion explain that the Android importer normalizes the profile. Absolute playback level is set on the device.
- Repeated default conversion retains the previous targets’ files, including APO, Wavelet and REW text presets. The executable regression reopens all eight outputs.
- Standalone `--convert` preserves the native graph when the target also uses JSON. The CLI rejects export destinations that name the graph or lie in its support directory.
- `--convert` and `--verification-graph` validate managed presets, including read-only copies. Verification and prediction use the same FIR bytes. A changed graph, missing manifest or mismatched measurement stops the operation before publication.
- Added resumable baseline capture, candidate freeze, calibrated IR CSV conversion, deployment evidence and paired field decisions. Reopening a session identifies stale dependencies and missing source/seat takes. Pre-solve advice uses the shared export capability rules.
- A multi-source session binds each report to the selected source’s frozen protocol. Reopening a report preserves its original source.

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
