# 0.5.1

- Detailed objective evaluations: `compute_detailed_fitness` /
  `compute_detailed_response_fitness` return named physical components
  (pre-deadband ERB residual RMS/P95/worst, per-band and per-seat
  residuals, feasibility, penalty breakdown, preference score) with
  scalar parity to the existing entry points. Run control gains a
  separate validation allowance (`with_validation_budget`) counted
  outside the search cap.

# 0.5.0

- Initial extraction from `autoeq-optim` (refactor-20261025
  Phase 3c): objective data/builders, loss computations and
  strategies, prepared objectives, evaluation budgets, and
  evaluation-only constraints. `autoeq-optim` re-exports every
  moved module, so public paths and objective values are unchanged.
