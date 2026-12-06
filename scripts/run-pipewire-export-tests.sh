#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd -P)"
export ROOMEQ_ROUTED_PLAYBACK_ARTIFACT_DIR="${ROOMEQ_ROUTED_PLAYBACK_ARTIFACT_DIR:-$repo_root/target/qa/pipewire-routes}"

# Use `mbx` when installed, else plain `cargo` (mirrors the justfile).
if [ -z "${CARGO:-}" ]; then
    if command -v mbx >/dev/null 2>&1; then CARGO=mbx; else CARGO=cargo; fi
fi

# `cargo test` treats an empty filter selection as success. Probe the exact
# library selection first so this Linux integration recipe cannot go green if
# the PipeWire tests are renamed or removed. Keep Cargo failures distinct from
# an empty selection, especially when a container's dependency download fails.
test_list="$(mktemp)"
trap 'rm -f "$test_list"' EXIT
if ! $CARGO test --release -p roomeq-workflow --lib pipewire -- --list >"$test_list"; then
    echo "Could not discover PipeWire export tests." >&2
    exit 1
fi
if ! grep -q ': test$' "$test_list"; then
    echo "No PipeWire export tests matched the expected library selection." >&2
    exit 1
fi

$CARGO test --release -p roomeq-workflow --lib pipewire -- --nocapture

routed_test=tests::conformance::tool_contract_pipewire_routed_playback
grep -Fxq "$routed_test: test" "$test_list"
playback_log="$(mktemp)"
trap 'rm -f "$test_list" "$playback_log"' EXIT
dbus-run-session -- $CARGO test --release -p roomeq-workflow --lib "$routed_test" -- --exact --ignored --nocapture | tee "$playback_log"
grep -Fxq "test $routed_test ... ok" "$playback_log"
dbus-run-session -- python3 "$repo_root/scripts/check_routed_playback.py" PipeWire height_aux

filter_artifacts="$ROOMEQ_ROUTED_PLAYBACK_ARTIFACT_DIR/filters"
mkdir -p "$filter_artifacts/fixtures"
fixture_test=pipewire::emit_pipewire_filter_playback
ROOMEQ_EXPORT_FIXTURE_DIR="$filter_artifacts/fixtures" \
    $CARGO test --release -p roomeq-workflow --test harness_fixtures "$fixture_test" -- --exact | tee "$playback_log"
grep -Fxq "test $fixture_test ... ok" "$playback_log"
dbus-run-session -- python3 "$repo_root/scripts/check_pipewire_filters.py" \
    "$filter_artifacts/fixtures" "$filter_artifacts/local"
