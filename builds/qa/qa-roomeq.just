# ----------------------------------------------------------------------
# QA ROOMEQ
# ----------------------------------------------------------------------

alias qa-roomeq := qa-roomeq-all

# Registry-driven tiers. The scenario inventory, claims, and expectations live
# in crates/roomeq-qa/src/registry.json; recipes only select cost tier.
[group('qa-roomeq')]
qa-roomeq-pr:
	just qa-roomeq-quickstart
	just qa-roomeq-research-controls
	just qa-roomeq-roundtrip
	just qa-roomeq-audit-20261018
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --tier pr
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --pr
	just qa-roomeq-acoustic-pr
	python3 -m unittest scripts.test_dsp
	just qa-roomeq-stage-contracts
	just qa-roomeq-parameters-pr
	just qa-roomeq-escaped-defects

# Execute the instructions and files users receive in the portable download.
[group('qa-roomeq')]
qa-roomeq-quickstart $backend="":
	#!/usr/bin/env bash
	set -euo pipefail
	{{cargo}} build --profile qa -p roomeq-cli --bin roomeq
	target_dir=$({{cargo}} metadata --no-deps --format-version 1 | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
	set --
	if [ -n "$backend" ]; then
	  backend_path=$(command -v "$backend")
	  set -- --camilladsp "$backend_path"
	fi
	python3 scripts/check_roomeq_quickstart.py --roomeq "$target_dir/qa/roomeq" "$@"

# Numerical placement, bandwidth and field-intake checks use local fixtures.
[group('qa-roomeq')]
qa-roomeq-research-controls:
	PYTHONPATH=scripts:. python3 -m unittest scripts.test_measured_bandwidth_control scripts.test_meshrir_measured_study scripts.test_coupled_rooms_study scripts.test_sub_placement_study scripts.test_roomeq_rescore_frozen scripts.test_roomeq_research_controls scripts.test_roomeq_pilot_inventory scripts.test_roomeq_field_replay scripts.test_fem_cinema_stage_playback scripts.test_large_room_sends
	python3 -m unittest discover -s data_tests/roomeq/acoustic_corpus/meshrir_s32 -p test_common_reference.py

# Fail-fast ideal+deformation round-trips: each case starts from a known-perfect
# response, deforms it with a few parametric peaks plus light noise, runs the
# production optimizer once with a fixed seed (no median-seed search), and
# asserts the corrected response reconstructs the ideal. ~10s, runs first.
# Cost split measured 2026-11-19 (nextest execution): generator half
# (roomeq-synthetic roundtrip) 0.059s vs optimizer half (roomeq-qa
# synthetic::roundtrip) 10.9s — fixture generation is noise; do not
# cache fixtures or trim generator coverage to speed this lane up.
[group('qa-roomeq')]
qa-roomeq-roundtrip:
	#!/usr/bin/env bash
	set -euo pipefail
	# Fixture generation and optimizer work are timed separately:
	# optimization dominates this lane by orders of magnitude, and a
	# combined wall time must never be read as generator cost.
	now() { python3 -c 'import time; print(time.time())'; }
	start=$(now)
	{{cargo}} test --release -p roomeq-synthetic roundtrip --lib
	python3 -c "import sys, time; print(f'fixture_generation_seconds={time.time() - float(sys.argv[1]):.3f}')" "$start"
	start=$(now)
	{{cargo}} test --release -p roomeq-qa synthetic::roundtrip --lib
	python3 -c "import sys, time; print(f'optimizer_seconds={time.time() - float(sys.argv[1]):.3f}')" "$start"

# Audit composition contracts: a safe fallback cannot satisfy the accepted
# correction fixture. Both physical DBA cardinalities survive serialized export.
[group('qa-roomeq')]
qa-roomeq-audit-20261018:
	{{cargo}} nextest run --release -p roomeq-workflow --test joint_home_cinema --test dba_physical_outputs --no-tests fail
	{{cargo}} nextest run --release -p roomeq-engine --lib --no-tests fail -E 'test(/joint_dispatch_uses_and_validates_configured_primary_seat|joint_dispatch_preserves_aligned_arrays_with_flat_and_zero_slope_targets|joint_dispatch_tilt_is_invariant_to_common_spl_calibration|broadband_alignment_is_feasible_for_every_sub_order|complex_renderer_matches_independent_polar_sum_on_irregular_grid|joint_budget_and_array_cancellation_are_enforced_before_shared_eq|strict_search_budgets_do_not_grow_to_fit_a_population|shared_search_control_stops_between_objectives/)'
	{{cargo}} nextest run --release -p autoeq-optim --lib --no-tests fail -E 'test(/scalar_telemetry_reports_remaining_stage_quota/)'
	{{cargo}} nextest run --release -p roomeq-engine --lib --no-tests fail -E 'test(/correlated_routes::tests|magnitude_fir_modes_export_their_designer_delay|mixed_crossover_returns_required_path_free_sidecar|split_fir_preserves_the_full_channel_level_reference/)'
	{{cargo}} nextest run --release -p roomeq-quality --lib --no-tests fail -E 'test(/induced_group_delay|unresolved_phase_intervals/)'
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/final_serialized_routes_reject_opposed_correlated_bass_at_every_seat|lfe_target::tests|fir_latency::tests|native_lfe_detects_correction_changes|replay_scorecard_temporal_carries_branch_fir_latency_prior|opt_in_zero_strength_capture|redirected_physical_lowpass_does_not_add_the_compatibility_lfe_filter|hybrid_parts::tests|joint_room_eq_path_folds_channel_gain_into_ctc_solve|ctc_with_room_seat_captures_goes_through_final_seat_selection/)'
	{{cargo}} nextest run --release -p roomeq-qa --lib --no-tests fail -E 'test(/coverage::evidence_tests|coverage::test_result::tests|safe_adjusted_baseline_is_reported_as_reverted|safe_fallback_needs_no_stage_reversion/)'
	python3 -m unittest scripts.test_measure_subwoofer_resources scripts.test_audit_oct18_mutations

# Scheduled audit evidence; each resource sample uses a fresh OS process.
[group('qa-roomeq')]
qa-roomeq-audit-resources samples="3":
	python3 scripts/measure_subwoofer_resources.py --samples {{samples}}

[group('qa-roomeq')]
qa-roomeq-audit-mutants:
	python3 scripts/audit_oct18_mutations.py

qa-roomeq-stage-contracts:
	just qa-roomeq-pruning-conditions
	python3 -m unittest scripts.test_per_driver_fir
	{{cargo}} test --release -p roomeq-engine per_driver_fir --lib
	{{cargo}} test --release -p roomeq-workflow per_driver --lib
	{{cargo}} test --release -p roomeq-qa stage_contracts --lib
	{{cargo}} test --release -p roomeq-workflow final_safety_gate_enforces_canonical_realization_error --lib
	{{cargo}} test --release -p roomeq-engine dsp_realization --lib
	python3 -m unittest scripts.test_dsp

# Stage 1 cumulative pruning across seat/programme/level conditions. Experimental
# proxy behavior only; these rows do not establish perceptual inaudibility.
[group('qa-roomeq')]
qa-roomeq-pruning-conditions:
	{{cargo}} test --release -p roomeq-model qa_roomeq_pruning_conditions --lib
	{{cargo}} test --release -p roomeq-analysis qa_roomeq_pruning_conditions --lib
	{{cargo}} test --release -p roomeq-engine qa_roomeq_pruning_conditions --lib
	{{cargo}} test --release -p roomeq-engine audibility_veto_tests --lib
	{{cargo}} test --release -p roomeq-engine veto_drops_previously_emitted_inaudible_filters --lib

qa-roomeq-parameters-pr:
	python3 scripts/test_parameter_signal_contract.py
	python3 scripts/test_parameter_crossover_contract.py
	python3 scripts/check_parameter_matrix.py
	{{cargo}} test --release -p roomeq-qa parameter_matrix --lib
	{{cargo}} build -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release
	python3 scripts/test_roomeq_synthetic_exit.py

qa-roomeq-escaped-defects:
	python3 scripts/check_escaped_defects.py --execute --evidence target/qa/escaped-defects/regressions.json

qa-roomeq-escaped-defect-mutants:
	python3 scripts/run_escaped_defect_mutations.py

[group('qa-roomeq')]
qa-roomeq-nightly:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --tier nightly
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --full-matrix
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-features --no-default-features --release
	just qa-roomeq-acoustic-nightly
	{{cargo}} run -p roomeq-qa --bin roomeq-fuzzer --release -- -n 200 --seed 42 --skip-kautz-modal
	just qa-roomeq-audit-mutants
	just qa-roomeq-audit-resources 1

# Weekly keeps the full five-seed distribution and metamorphic replays.
# Case-level parallelism defaults to 2: each case pins its optimizer to a
# single thread, so jobs add throughput without rayon oversubscription,
# while the large multi-seat cases still bound peak memory. Override
# with `just qa-roomeq-weekly jobs=N` on larger machines.
[group('qa-roomeq')]
qa-roomeq-weekly jobs="2":
        {{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --tier weekly --jobs {{jobs}}
        {{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release -- --jobs {{jobs}}
        {{cargo}} test --release -p roomeq-qa --test roomeq_generated_data_test -- --ignored --test-threads=1
        {{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --full-matrix
        {{cargo}} run -p roomeq-qa --bin roomeq-qa-features --no-default-features --release
        just qa-roomeq-acoustic-nightly
        {{cargo}} run -p roomeq-qa --bin roomeq-fuzzer --release -- -n 1000 --seed 42 --skip-kautz-modal
        just qa-roomeq-audit-mutants
        just qa-roomeq-audit-resources

[group('qa-roomeq')]
qa-roomeq-all: qa-roomeq-weekly

# Memory-capped convergence run. The `--jobs` default in
# `roomeq-qa-quality` is `num_cpus/2` so each outer test case still gets
# parallel CMA-ES evaluators without OOM'ing the machine when 70+ cases are
# scheduled. Override with `just qa-roomeq-convergence jobs=N` or run the
# binary directly.
[group('qa-roomeq')]
qa-roomeq-convergence jobs="":
	#!/usr/bin/env bash
	set -euo pipefail
	if [ -n "{{jobs}}" ]; then
	  {{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release -- --jobs {{jobs}}
	else
	  {{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release
	fi

[group('qa-roomeq')]
qa-roomeq-small-stereo-20: ensure-venv
	@for method in iir fir mixed; do \
	  for algo in fem; do \
	      mkdir -p ./data_generated/roomeq/generated/$algo/small_stereo_2_0; \
	      {{cargo}} run -p roomeq-cli --bin roomeq --release -- \
	        --config       ./data_tests/roomeq/generate/$algo/small_stereo_2_0/config.json \
		    --override-config ./data_tests/roomeq/generate/optimiser-config/small_stereo_2_0/optimiser-$method.json \
		    --output       ./data_generated/roomeq/generated/$algo/small_stereo_2_0/dsp_$method.json; \
		  ./venv/bin/python3 ./ui/display-roomeq \
		                   ./data_generated/roomeq/generated/$algo/small_stereo_2_0/dsp_$method.json \
		                   --base-config ./data_tests/roomeq/generate/$algo/small_stereo_2_0/config.json; \
	  done \
	done


[group('qa-roomeq')]
qa-roomeq-small-stereo-21: ensure-venv
	@for method in iir fir mixed; do \
	  for algo in fem; do \
	    mkdir -p ./data_generated/roomeq/generated/$algo/small_stereo_2_1; \
	    {{cargo}} run -p roomeq-cli --bin roomeq --release -- \
	        --config       ./data_tests/roomeq/generate/$algo/small_stereo_2_1/config.json \
		    --override-config ./data_tests/roomeq/generate/optimiser-config/small_stereo_2_1/optimiser-$method.json \
		    --output       ./data_generated/roomeq/generated/$algo/small_stereo_2_1/dsp_$method.json; \
		./venv/bin/python3 ./ui/display-roomeq \
		                   ./data_generated/roomeq/generated/$algo/small_stereo_2_1/dsp_$method.json \
		                   --base-config ./data_tests/roomeq/generate/$algo/small_stereo_2_1/config.json; \
	  done \
	done


[group('qa-roomeq')]
qa-roomeq-small-stereo-22: ensure-venv
	@for method in iir fir mixed; do \
	  for algo in fem; do \
	    mkdir -p ./data_generated/roomeq/generated/$algo/small_stereo_2_2_group; \
	    {{cargo}} run -p roomeq-cli --bin roomeq --release -- \
	        --config       ./data_tests/roomeq/generate/$algo/small_stereo_2_2_group/config.json \
		    --override-config ./data_tests/roomeq/generate/optimiser-config/small_stereo_2_2_group/optimiser-$method.json \
		    --output       ./data_generated/roomeq/generated/$algo/small_stereo_2_2_group/dsp_$method.json; \
		./venv/bin/python3 ./ui/display-roomeq \
		                   ./data_generated/roomeq/generated/$algo/small_stereo_2_2_group/dsp_$method.json \
		                   --base-config ./data_tests/roomeq/generate/$algo/small_stereo_2_2_group/config.json; \
	  done \
	done

[group('qa-roomeq')]
qa-roomeq-small-stereo-51: ensure-venv
	@for method in iir fir mixed; do \
	  for algo in fem; do \
	    mkdir -p ./data_generated/roomeq/generated/$algo/medium_surround_5_1; \
	    {{cargo}} run -p roomeq-cli --bin roomeq --release -- \
	        --config       ./data_tests/roomeq/generate/$algo/medium_surround_5_1/config.json \
		    --override-config ./data_tests/roomeq/generate/optimiser-config/medium_surround_5_1/optimiser-$method.json \
		    --output       ./data_generated/roomeq/generated/$algo/medium_surround_5_1/dsp_$method.json; \
		./venv/bin/python3 ./ui/display-roomeq \
		                   ./data_generated/roomeq/generated/$algo/medium_surround_5_1/dsp_$method.json \
		                   --base-config ./data_tests/roomeq/generate/$algo/medium_surround_5_1/config.json; \
	  done \
	done

# ----------------------------------------------------------------------
# QA ROOMEQ — Multi-Measurement
# Tests every generated FEM scenario across all multi-measurement strategies,
# then exercises focused home-cinema and height-channel feature configurations.
# Requires generated data (run `just generate-roomeq-data` first).
# ----------------------------------------------------------------------

[group('qa-roomeq-multi')]
qa-roomeq-multi-measurement: ensure-venv
	#!/usr/bin/env bash
	set -euo pipefail
	scenario_root="./data_tests/roomeq/generate/fem"
	override_root="./data_tests/roomeq/generate/optimiser-config/multi_measurement"
	output_root="./data_generated/roomeq/generated/fem"
	shopt -s nullglob
	configs=("$scenario_root"/*/config.json)
	if (( ${#configs[@]} == 0 )); then
	  echo "No FEM RoomEQ scenarios found under $scenario_root" >&2
	  exit 1
	fi
	for config in "${configs[@]}"; do
	  scenario="$(basename "$(dirname "$config")")"
	  scenario_output="$output_root/$scenario"
	  mkdir -p "$scenario_output"
	  for strategy in minimax weighted_sum variance_penalized; do
	    output="$scenario_output/dsp_iir_multi_$strategy.json"
	    echo "=== Multi-measurement $strategy (fem) $scenario ==="
	    {{cargo}} run -p roomeq-cli --bin roomeq --release -- \
	      --config "$config" \
	      --override-config "$override_root/$strategy.json" \
	      --output "$output"
	    ./venv/bin/python3 ./ui/display-roomeq "$output" --base-config "$config"
	  done
	done
	echo "=== Correctness-gated home-cinema feature matrix ==="
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --home-cinema

[group('qa-roomeq-multi')]
qa-roomeq-home-cinema-configs:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --home-cinema

# Exhaustive offline cinema QA. The Sonium corpus covers 5.1.2, 7.1.2,
# 7.4.4, 7.1.6, 9.1.6, and 9.8.6 (five seats, up to eight physical subs).
# This is intentionally a scheduled/local gate rather than a PR gate; allow up
# to 12 hours on a typical development workstation.
[group('qa-roomeq')]
qa-roomeq-cinema-full jobs="4" maxeval="600000":
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --home-cinema --jobs {{jobs}} --maxeval {{maxeval}}
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --full-matrix
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-features --no-default-features --release
	# Acoustic baseline regression is a separate cross-product gate:
	# `just qa-roomeq-acoustic-nightly`.

# New comprehensive QA using roomeq-qa-full binary
[group('qa-roomeq')]
qa-roomeq-coverage: prod-autoeq
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release

# Acoustic & physical invariant gate replacing the hard 90% line-coverage floor.
# Exercises psychoacoustic invariants, canonical DSP realization, safety gates,
# and physical routing contracts across the core libraries and QA suite.
[group('qa-roomeq')]
qa-roomeq-acoustic-invariant-gate:
	{{cargo}} test --profile qa -p autoeq-core --lib psycho_fast
	{{cargo}} test --profile qa -p autoeq-measurements --lib psycho_fast
	{{cargo}} test --profile qa -p autoeq-optim --lib psycho_fast
	{{cargo}} test --profile qa -p roomeq-model --lib psycho_fast
	{{cargo}} test --profile qa -p roomeq-engine --lib psycho_fast
	{{cargo}} test --profile qa -p roomeq-engine --lib dsp_realization
	{{cargo}} test --profile qa -p roomeq-workflow --lib final_safety_gate_enforces_canonical_realization_error
	{{cargo}} test --profile qa -p roomeq-workflow --test joint_home_cinema --test dba_physical_outputs
	{{cargo}} test --profile qa -p autoeq-qa --lib psycho_fast
	{{cargo}} test --profile qa -p autoeq-qa --lib stage_contracts

[group('qa-roomeq')]
qa-roomeq-quick: ensure-venv
	# Bounded smoke suite; strict registry quality gates run in qa-roomeq-pr/nightly.
	# `cargo run` builds the actual roomeq-qa-coverage runner; the old
	# prod-autoeq prerequisite also built three unrelated AutoEQ
	# executables (refactor-20261025 Phase 1).
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --quick --maxeval 200
	python3 -m unittest scripts.test_dsp

# Fast iteration lane for local development: fail-fast round-trips, then
# the PR coverage tier in its deterministic single-seed form (no
# median-of-five search, no metamorphic replays) with streamed evidence.
# This is a development loop, not a release gate: nightly and weekly
# retain the full convergence distribution. Reproduce one case with
# `roomeq-qa-coverage --tier pr --case <substring> --jobs 1`.
[group('qa-roomeq')]
qa-roomeq-fast jobs="4":
	just qa-roomeq-roundtrip
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --tier pr --jobs {{jobs}} --json target/qa/roomeq-coverage-pr.json --junit target/qa/roomeq-coverage-pr.xml
	python3 -m unittest scripts.test_dsp

[group('qa-roomeq')]
qa-roomeq-list:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --list

[group('qa-roomeq')]
qa-roomeq-matrix:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --matrix

[group('qa-roomeq')]
qa-roomeq-synthetic:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release

[group('qa-roomeq')]
qa-roomeq-multiseat-guards:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --multiseat-guards-only

[group('qa-roomeq')]
qa-roomeq-home-cinema:
	{{cargo}} test --release -p roomeq-model --lib -- --nocapture
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture

[group('qa-roomeq')]
qa-roomeq-all-channel-multiseat:
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture

[group('qa-roomeq')]
qa-roomeq-bass-management:
	{{cargo}} test --release -p roomeq-model --lib -- --nocapture
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture

[group('qa-roomeq')]
qa-roomeq-dsp-consistency:
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture

[group('qa-roomeq')]
qa-roomeq-phase-critical:
	{{cargo}} test --release -p roomeq-analysis --lib -- --nocapture
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --multiseat-guards-only

[group('qa-roomeq')]
qa-roomeq-perceptual:
	# nextest's explicit no-test failure prevents stale filters from producing a false-green QA run.
	{{cargo}} nextest run --release -p autoeq-objective --lib --no-tests fail -E 'test(/loss::epa::/)'
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/generate_validation_bundle_report_creates_json|validation_bundle_matches_final_pipeline_playback_evidence|rejected_final_seat_validation_does_not_publish_validation_bundle|correction_report_(rejected_guardrails|failed_constraints_and_null_advisory)/)'
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/home_cinema_(no_sub|with_sub)_multiseat_rejection_reports|run_channel_via_generic_path_multiseat_rejected_recovers|all_channel_multiseat_acceptance_rejects_subs/)'
	{{cargo}} nextest run --release -p roomeq-qa --lib --no-tests fail -E 'test(/scorecard_/)'

[group('qa-roomeq')]
qa-roomeq-gd:
	{{cargo}} test --release -p roomeq-engine --lib -- --nocapture
	{{cargo}} test --release -p roomeq-workflow --lib -- --nocapture

[group('qa-roomeq')]
qa-roomeq-features:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-features --no-default-features --release

# Supporting-source room compensation QA: integration test + targeted lib tests.
[group('qa-roomeq')]
qa-roomeq-supporting-source:
	{{cargo}} test --release -p roomeq-workflow --test roomeq_supporting_source -- --nocapture
	{{cargo}} test --release -p roomeq-workflow supporting_source --lib -- --nocapture

# Deterministic PR contract plus small safety/functional coverage subsets.
# The five-seed randomized quality fuzzer remains in nightly/weekly recipes:
# its convergence distribution is intentionally too expensive and stochastic
# for the blocking PR path. The coverage quick subset keeps each scenario's
# tuned optimizer (bare local-optimizer runs cannot improve the FEM corpus and
# are rejected by the final safety gate).
[group('qa-roomeq')]
qa-roomeq-contract-pr maxeval="600000":
	mkdir -p "${ROOMEQ_QA_DIR:-target/qa}"
	rm -f "${ROOMEQ_QA_DIR:-target/qa}/public-workflow-contracts.json" "${ROOMEQ_QA_DIR:-target/qa}/public-workflow-contracts.log"
	{{cargo}} test --release -p roomeq-engine dsp_realization --lib
	{{cargo}} test --release -p roomeq-engine main_sub_optimizer_matches --lib
	{{cargo}} test --release -p roomeq-workflow ctc --lib
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/channel_matching_is_applied_to_the_complete_routed_source|routed_finalization_and_replay_reject_unowned_channel_stages/)'
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/(best_effort_snapshot|splice_replay)_checks_every_unaccepted_source|best_effort_records_each_accepted_residual_source|splice_replay_reverts_later_source_after_accepted_residual/)'
	{{cargo}} test --release -p roomeq-qa registry --lib
	{{cargo}} test --release -p autoeq-qa --test qa_contract public_workflows::public_workflow_contract_runner -- --exact --nocapture
	{{cargo}} test --release -p autoeq-qa --test oracle_engine -- wolfram_re23_ctc_regularized::
	{{cargo}} test --release -p autoeq-qa --test oracle_engine -- wolfram_re18_dba_sum::
	{{cargo}} test --release -p roomeq-qa quality_maxeval --lib
	{{cargo}} test --release -p roomeq-qa quality_seed_runs --lib
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release -- --case "Cross-Mode measured Genelec 5.1.4" --jobs 1 --maxeval {{maxeval}} --seed-runs 1
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release -- --case "Cross-Mode measured KEF 5.1" --jobs 1 --maxeval {{maxeval}} --seed-runs 1
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-quality --release -- --case "Cross-Mode measured Fidelia 2.0" --jobs 1 --maxeval {{maxeval}} --seed-runs 1
	python3 -m unittest scripts.test_check_roomeq_qa_reachability

[group('qa-roomeq')]
qa-roomeq-ci:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-coverage --release -- --quick
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --release -- --multiseat-guards-only
	# Leaf-crate unit coverage is enforced by the preceding CI matrix job.
	just qa-roomeq-perceptual

# Audibility-first PR gate: deterministic, offline, and bounded. The synthetic
# easy matrix exercises representative layouts while the nightly recipe owns
# the exhaustive combinatorics.
[group('qa-roomeq')]
qa-audibility-pr:
	{{cargo}} test --release -p autoeq-core --doc
	{{cargo}} nextest run --release -p autoeq-core --lib --no-tests fail -E 'test(/measurement_quality::/)'
	{{cargo}} nextest run --release -p roomeq-quality --lib --no-tests fail -E 'test(/acoustic_qa_pr_/)'
	{{cargo}} nextest run --release -p roomeq-quality --lib --no-tests fail -E 'test(/acceptance::tests::correction_acceptance/)'
	{{cargo}} nextest run --release -p roomeq-workflow --lib --no-tests fail -E 'test(/final_safety_gate/)'
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --pr
	just qa-roomeq-acoustic-pr

# Repository-backed real/FEM corpus with calibrated blocking quality gates.
[group('qa-roomeq')]
qa-roomeq-acoustic-pr:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-acoustic --release -- --tier pr --output target/qa/roomeq-acoustic-pr.json --graph-dir target/qa/roomeq-acoustic-graphs

# Closed-loop 5-room physical field recapture & blind A/B/X preference gate (§5.7).
[group('qa-roomeq')]
qa-roomeq-field:
	{{cargo}} run -p autoeq-qa --bin roomeq-qa-field --release -- --output target/qa/roomeq-field.json

[group('qa-roomeq')]
qa-roomeq-acoustic-nightly:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-acoustic --release -- --tier nightly --output target/qa/roomeq-acoustic-nightly.json --graph-dir target/qa/roomeq-acoustic-graphs

# Human + machine report, trend history, and explicit PR resource budgets.
[group('qa-roomeq')]
qa-roomeq-acoustic-report $baseline="":
	#!/usr/bin/env bash
	set -euo pipefail
	set --
	if [ -n "$baseline" ]; then
	  set -- --baseline "$baseline"
	fi
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-acoustic --release -- --tier pr "$@" --output target/qa/roomeq-acoustic.json --graph-dir target/qa/roomeq-acoustic-graphs --markdown-output target/qa/roomeq-acoustic.md --history target/qa/roomeq-acoustic-history.ndjson --max-runtime-ms 900000 --max-peak-rss-kib 4194304

# Deterministically replace paired snapshots after an intentional quality change.
[group('qa-roomeq')]
qa-roomeq-acoustic-recalibrate:
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-acoustic --release -- --tier nightly --recalibrate-baseline --output target/qa/roomeq-acoustic-recalibration.json --graph-dir target/qa/roomeq-acoustic-graphs

# Acoustic invariant gate (replaces per-subsystem line-coverage floors).
[group('qa-roomeq')]
qa-roomeq-subsystem-coverage:
	just qa-roomeq-acoustic-invariant-gate

# Targeted mutation contracts for realization, crossover roles, and QA gate
# purpose. The regular unit tests must kill loss of polarity, LR-family/order
# hardcoding, main/sub role reversal, and accepting a safe revert for
# functional or quality gates.
[group('qa-roomeq')]
qa-roomeq-mutation-smoke:
	mkdir -p target/qa
	{{cargo}} mutants --profile release --package roomeq-engine --file 'crates/roomeq-engine/src/dsp_realization.rs' --file 'crates/roomeq-engine/src/crossover.rs' --re 'plugin_response|plugin_chain_response|optimize_main_sub_crossover' --baseline skip --timeout 120 -j 4 -o target/qa/roomeq-mutants-engine
	{{cargo}} mutants --profile release --package roomeq-qa --file 'crates/roomeq-qa/src/registry.rs' --re 'ScenarioExpect::accepts_safe_revert' --baseline skip --timeout 120 -j 2 -o target/qa/roomeq-mutants-gate-purpose
	{{cargo}} mutants --profile release --package roomeq-engine --file 'crates/roomeq-engine/src/spectral_align' --file 'crates/roomeq-engine/src/bass_management' --re 'passband|grid|gain|route' --baseline skip --timeout 120 -j 4 -o target/qa/roomeq-mutants-escaped-defects
	{{cargo}} mutants --profile release --package roomeq-workflow --file 'crates/roomeq-workflow/src/room_optimization' --re 'revert|refresh|mixed_phase|passband' --baseline skip --timeout 120 -j 4 -o target/qa/roomeq-mutants-workflow-boundaries
	python3 scripts/check_mutation_results.py target/qa/roomeq-mutants-gate-purpose

# Exhaustive mutation testing for canonical realization, crossover roles, and
# registry acceptance contracts.
[group('qa-roomeq')]
qa-roomeq-mutation:
	{{cargo}} mutants --profile release --package roomeq-engine --file 'crates/roomeq-engine/src/dsp_realization.rs' --file 'crates/roomeq-engine/src/crossover.rs'
	{{cargo}} mutants --profile release --package roomeq-qa --file 'crates/roomeq-qa/src/registry.rs'

# Unit contracts for privacy-safe REW MDAT conversion.
[group('qa-roomeq')]
qa-roomeq-mdat:
	PYTHONPATH=utils python3 tests/test_mdat2csv.py

# Exhaustive layout x sub-topology x processing-mode audibility matrix.
[group('qa-roomeq')]
qa-audibility-nightly:
	just qa-roomeq-convergence
	{{cargo}} run -p roomeq-qa --bin roomeq-qa-synthetic --no-default-features --release -- --full-matrix
	just qa-roomeq-acoustic-nightly
	just qa-roomeq-acoustic-invariant-gate
# Require actual PCM backend execution; missing CamillaDSP is a failure.
qa-roomeq-camilladsp-backend:
    python3 scripts/run_camilladsp_backend_contracts.py
    python3 qa/mutants/camilladsp_sub_swap/check.py --pcm
    python3 qa/mutants/camilladsp_fixed_shelf/check.py --pcm

# Generate the actual selected artifacts, then require every backend replay.
qa-roomeq-matrix-backend: qa-roomeq-parameters-pr
    python3 scripts/test_roomeq_matrix_backend.py
    python3 scripts/run_roomeq_matrix_backend.py
