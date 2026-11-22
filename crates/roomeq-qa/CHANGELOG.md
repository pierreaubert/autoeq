# Changelog

## Unreleased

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
