# Changelog

## Unreleased

- Pareto filter-count entries carry a physical re-score against the recorded target, and physical RMS (same target identity only) participates in non-dominated extraction. Removed the superseded single-guess warm-start helper in favor of diverse seed selection.

## 0.5.67

- DE seed pool is injected into the solver's initial population via
  math-optimisation 0.5.16 `seed_candidates` (workspace pin bumped
  to d974e7f), plateau windows map to the solver's typed plateau
  termination, and `DECompletion` carries the typed stop reason and
  placed seed count.


## 0.5.66

- Rerank exact ties break on the candidates' physical residual when
  both carry one; run evidence records backend stop units in the
  resolved search budget.

## 0.5.65

- One root run control per `perform_optimization` invocation: global
  search and local refinement share the advertised allowance, with
  finalization rescored on the validation stage; refinement now
  requires strict improvement (exact ties keep the global chain).
  Run descriptor schema v2 records resolved backend/seed, the search
  budget, and admitted search/validation counts. Progress updates
  name generations and evaluations separately.
- DE: diverse seed-pool selection (warm start first, greedy max-min
  over smart + Halton candidates, generation capped at the seed
  quota), ordinary-path budget preflight that shrinks the population
  or refuses explicitly instead of overspending, optional plateau
  window replacing the speaker-score convergence floor, and
  high-precision budgets skip the adaptive tolerance relaxation.
- CMA-ES no longer silently inflates `maxeval` to `lambda + 1`;
  smaller budgets are refused explicitly. Evidence can carry the
  effective resolved search budget; shortlist candidates can carry a
  detailed physical evaluation (additive).

- Rebuild configured objective strategies after mutations, report EPA progress from the unmasked input curve, and apply smoothness penalties to driver objectives.
- Tighten optimizer/config validation used by RoomEQ multi-measurement and continuous-area workflows.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-optim` as the canonical owner of AutoEQ objectives and optimizer backends.
