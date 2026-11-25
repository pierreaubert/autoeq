# Changelog

## Unreleased

- Adaptive EQ search records per-pass observation checkpoints (cumulative evaluations, elapsed time, retained-best fingerprint, binding constraint with distance, distinct candidates) and exposes a would-stop counterfactual replay; live stopping is unchanged. Delay-removed phase interpolation is available as a compared alternative to shortest-arc (exact on pure delays, ambiguity-flagged on wide gaps); the production default is unchanged. The next-microphone-position selector ranks candidates by band uncertainty plus a declared exploration slope per unit travel.

- On a frozen spectral-error refusal, report the target error inside and outside the correction band on the same frequency grid and level reference.
- Added independent delay and crossover controls for sparse seat measurements, including an experiment that compares interpolation against a dense time-referenced response.

## 0.5.86

- The per-filter loudness proxy is labelled as a level-matched shape
  comparison everywhere (types, verdicts, status docs): broadband
  level changes cancel by construction and deltas are never absolute
  loudness. Enforcement stays experimental/report-only by default.

## 0.5.85

- Adaptive filter-count search caps cumulative work at the sum of the
  existing per-step schedule (later pass budgets shrink as earlier
  passes spend), stages get their scheduled quota under explicit
  controls, a first stall gets one bounded cold alternative start
  funded from the same pass quota, and per-pass checkpoints record
  loss/improvement/threshold/noise-floor/evaluations for later
  physical-metric stopping. The adapter publishes the resolved
  search budget.

- Separate logical programme sources from physical subwoofer outputs throughout
  bass routing and replay. Add correlated-peak-safe `0.5L + 0.5R` mono feeds,
  explicit stereo 2.2 routing matrices, per-output response reconstruction and
  headroom accounting, and logical-source ownership of pre-chain processing.

- Share one crossover-safety-restoration predicate between route acceptance and source-report evidence.

## 0.5.83

- Initialize the new measured-IR STI report field as absent for synthesized channel responses and require the updated RoomEQ model contract.

## 0.5.71

- Fix: fractional delay edge gain error.


## 0.5.70

- Align mismatched response grids at routing boundaries, keep route gain ownership singular, and prioritize candidates that restore hard crossover-underfill safety over softer quality scores.
- Add the canonical serialized-DSP transfer evaluator with explicit convolution
  sidecar injection, complete crossover/mixed/warped/Kautz realization, and
  fail-closed plugin validation; type main/sub crossover optimizer roles to
  prevent positional reversal.

- Apply optimized phase-linear FIR polarity, honor resolved hybrid optimizers, align modeled crossover responses with configured families, realize second-order aliases, preserve parallel-driver acoustic bands and fixed-frequency pre-scores, validate mixed-phase depth lengths safely, and report home-cinema auto-type fallbacks.
- Report delivered CTC isolation in the headline residual, preserve resolved smoothness/Schroeder precedence, use target-referenced pre-scores, and never override cuts-only low-frequency policy for target shapes.
- Canonicalize direct single-channel objectives to the RoomEQ hybrid grid so fixed-seed filters are sampling-invariant.
- Preserve absolute FIR target levels, full-band hybrid preference EQ, route-before-main-EQ bass taps, and single ownership of mixed-phase correction.
- Correct EPA objective refresh, excursion filter sections, all-pass identity candidates, height residual delays, and supporting-source anchoring.
- Preserve and retune multi-seat/continuous-area optimization with validated weights, seeded Sobol sampling, real worst-case search, and average-strategy dispatch.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `roomeq-engine` as the canonical owner of prepared-input RoomEQ execution.
