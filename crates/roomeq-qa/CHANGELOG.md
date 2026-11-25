# Changelog

## Unreleased

- `roomeq-qa-acoustic verify-identities REPORT.json` checks all retained preset bytes and DSP hashes and prints their current-version equivalents. New reports record version 2. Archived receipts without a version use version 1 during replay and baseline recalibration.
- The small simulated 2.2 and large 2.1 acoustic cases declare the shared fitting positions used by their simulator. Corpus tests check the seat IDs against each source's CSVs.
- Acoustic JSON and Markdown identify the largest gross and target-relative losses by source, position and frequency band. Direct channels and routed Main/subwoofer sums use their own published targets. Retained presets support an independent replay of the results for both current and candidate graphs.

- Matched corpus candidates now report the effect of switching the two frozen presets at a common source level. Separate training and combined checks expose changed output level, upper-band error and tail regressions, and contribute to candidate recommendations.

- Freeze the selected native preset before evaluating corpus holdouts. The acoustic report records the DSP and bundle digests and can retain the bundle for replay. Reserved files duplicating fitting inputs are refused even when renamed.
- Save bundled graph paths relative to the report so a downloaded run can be replayed. Baseline recalibration records the executable, inputs, selected seed, verified preset and per-partition evidence for each changed scenario.
- Acoustic QA can freeze a preset without supplying `--graph-dir`. Its temporary bundle now lives outside the optimizer's source assets. The FEM research replay reports both marginal EQ benefit and the fixed-level change between two frozen presets at the reserved positions.

## 0.5.71

- Public-workflow registry fixtures use one complete DE search unit
  (64 evaluations) instead of budgets that relied on silent overspend.

## 0.5.70

- Cross-mode curve comparison aligns by log-frequency interpolation
  on the common support and refuses empty/disjoint comparisons
  instead of reporting perfect (0 dB) agreement; coverage and the
  compared band are reported.

## 0.5.69

- Seed selection records per-seed wall time and total optimizer evaluations
  for every attempt, rejected and failed seeds included (unknown totals stay
  absent rather than partial sums). The generated-data integration runner
  asserts finite pre/post scores for every seed and reports per-seed elapsed
  time, evaluations, and delivered decision next to each score.

- Migrate generated and measured RoomEQ fixtures to input format 3.0.0 and add
  coverage for stereo physical-subwoofer outputs, implicit home-cinema `LFE`,
  topology diagnostics, serialized candidate replay, and matrix-aware acoustic
  and electrical-headroom checks.

- Exempt documented safety-restoring bass acceptances from the per-source regression gate and accept legitimately EQ-less hybrid correction blocks.

- Add stage-contract, pairwise-parameter, escaped-defect, generated-fixture, and independent serialized-replay gates, plus blocking four-mode KEF, Genelec, and Fidelia measured canaries.
- Keep the randomized five-seed quality fuzzer in nightly/weekly schedules;
  blocking PR CI now uses deterministic measured-mode, quick safety,
  multi-seat, and perceptual contracts.
- Synchronize quick home-cinema safety expectations with nested acceptance
  validation so declared safe reversions are classified consistently.
- Classify safety, functional, and quality gates explicitly; allow safe
  reversion only for the safety tier, add bounded `--maxeval` and single-seed PR
  quality contracts while retaining five-seed convergence runs, enforce
  registry-runner workflow reachability, and target mutation QA at realization,
  crossover-role, and acceptance semantics.

- Retune the multi-seat phase-control guard with non-proportional seat responses so it verifies a genuinely beneficial all-pass solution.
- Add strict measured Genelec cross-mode and redirected-bass metadata coverage.
- Validate post-DSP input calibration separately from optimizer-owned route gain metadata.
## 0.4.53

- Corrected convergence validation for minimax and variance-penalized
  multi-measurement runs, safety-reverted excursion and target-tilt cases, and
  bounded parallel optimizer drift.
- Added realistic group-delay fixtures and export/report checks for missing
  coherence, fixed and adaptive all-pass, phase-linear FIR, and mixed-phase
  processing.

## 0.4.52

- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `roomeq-qa` as the canonical owner of RoomEQ QA matrices and runners.
