# --------------------------------------------------------- -*- just -*-
# QA ROOMEQ EXPORT
# ----------------------------------------------------------------------

# Ensure Python venv exists and has dependencies installed
[group('setup')]
ensure-venv:
	#!/usr/bin/env bash
	set -euo pipefail
	if [ ! -f ./venv/bin/python3 ]; then
		echo "Creating Python venv..."
		python3 -m venv ./venv
	fi
	if ! ./venv/bin/python3 -c "import numpy" 2>/dev/null; then
		echo "Installing Python dependencies..."
		./venv/bin/pip install -r ./scripts/requirements.txt
	fi

[group('setup')]
export-test-systems-help:
	@echo "RoomEQ external-export validator setup"
	@echo "======================================"
	@echo
	@echo "Portable export checks:"
	@echo "  cargo test --release -p roomeq-export"
	@echo "  just qa-export-portable    # portable filter and preset checks"
	@echo "  just qa-export-coefficients # play serialized stereo biquads at three rates"
	@echo
	@echo "Consumer checks:"
	@echo "  just qa-export-camilladsp  # routed configuration and actual PCM playback"
	@echo "  just qa-export-camilladsp-stereo-delays <nightly.json>  # replay frozen stereo timing"
	@echo "  just qa-export-pipewire    # runs PipeWire validation in Docker"
	@echo "  just qa-export-easyeffects # import presets and capture stereo audio on Ubuntu 24.04"
	@echo "  just qa-export-rew         # compare emitted sheets with an isolated REW Generic equaliser"
	@echo "  just qa-export-equalizer-apo-wine # stock x64 APO benchmark in an offline playback container"
	@echo "  just qa-export-all         # portable and platform-specific consumer checks"
	@echo "  just qa-export-equalizer-apo  # native Windows, or a Windows UTM VM on macOS"
	@echo "  just qa-export-roon-setup  # one-time private macOS Roon/BlackHole setup"
	@echo "  just qa-export-roon-app    # licensed interactive macOS Roon smoke test"
	@echo
	@echo "Install helper:"
	@echo "  just install-export-test-systems"
	@echo
	@echo "Optional validator environment variables:"
	@echo "  ROOMEQ_CAMILLADSP_VALIDATE_CMD"
	@echo "  ROOMEQ_EQUALIZER_APO_VALIDATE_CMD"
	@echo "  ROOMEQ_EQUALIZER_APO_UTM_VM"
	@echo "  ROOMEQ_REW_QA_URL  # dedicated, empty loopback instance"
	@echo "  ROOMEQ_EASYEFFECTS_VALIDATE_CMD"
	@echo "  ROOMEQ_WAVELET_VALIDATE_CMD"
	@echo "  ROOMEQ_PIPEWIRE_VALIDATE_CMD"
	@echo "  ROOMEQ_ROON_VALIDATE_CMD"
	@echo
	@echo "Each command may use {config} or {file} as the generated export path."
	@echo "If no placeholder is present, the path is appended as the final argument."
	@echo
	@echo "Examples:"
	@echo "  ROOMEQ_CAMILLADSP_BIN=camilladsp just qa-export-camilladsp"
	@echo "  ROOMEQ_PIPEWIRE_VALIDATE_CMD='path/to/validate-pipewire {config}' cargo test --release -p roomeq-export tool_contract_pipewire"
	@echo "  ROOMEQ_EASYEFFECTS_VALIDATE_CMD='path/to/validate-easyeffects {config}' cargo test --release -p roomeq-export tool_contract_easyeffects"
	@echo
	@echo "Manual/application-backed validators:"
	@echo "  Equalizer APO: install in Windows; macOS defaults to the UTM VM named 'Win11 ARM AutoEQ'."
	@echo "  Set ROOMEQ_EQUALIZER_APO_UTM_VM when the VM has another complete name or UUID."
	@echo "  Wavelet: just qa-export-wavelet writes three import profiles and a numerical comparison for Android playback checks."
	@echo "  Roon: normally manual import/configuration; keep structural JSON tests unless you provide a custom validator script."

[group('setup')]
install-export-test-systems:
	#!/usr/bin/env bash
	set -euo pipefail
	echo "Installing optional RoomEQ export validation tools where this platform supports them."
	echo "These are only needed for env-var-backed smoke tests; structural tests need no extra tools."
	echo
	if command -v cargo >/dev/null 2>&1; then
		echo "Installing CamillaDSP from its official repository..."
		cargo install --git https://github.com/HEnquist/camilladsp.git \
			--rev 05e9cfcdf43c0dfe078ed3feb8af4c8bd701fd74 || {
			echo "cargo install camilladsp failed; install CamillaDSP manually and set ROOMEQ_CAMILLADSP_VALIDATE_CMD."
		}
	else
		echo "cargo not found; install Rust first if you want the CamillaDSP CLI via cargo."
	fi
	case "$(uname -s)" in
		Darwin)
			if command -v brew >/dev/null 2>&1; then
				echo "Installing PipeWire tools with Homebrew..."
				brew install pipewire || true
			else
				echo "Homebrew not found; install PipeWire manually if you want ROOMEQ_PIPEWIRE_VALIDATE_CMD."
			fi
			echo "EasyEffects is primarily a Linux desktop app; skipping automatic macOS install."
			;;
		Linux)
			if command -v apt-get >/dev/null 2>&1; then
				echo "Installing PipeWire and EasyEffects with apt..."
				sudo apt-get update
				sudo apt-get install -y pipewire-bin easyeffects
			elif command -v dnf >/dev/null 2>&1; then
				echo "Installing PipeWire and EasyEffects with dnf..."
				sudo dnf install -y pipewire easyeffects
			elif command -v pacman >/dev/null 2>&1; then
				echo "Installing PipeWire and EasyEffects with pacman..."
				sudo pacman -S --needed pipewire easyeffects
			else
				echo "No supported Linux package manager detected; install pipewire/pw-cli and EasyEffects manually."
			fi
			;;
		*)
			echo "Unsupported OS for automatic installs. Use export-test-systems-help for manual setup."
			;;
	esac
	echo
	echo "Next:"
	echo "  1. Run: just export-test-systems-help"
	echo "  2. Set ROOMEQ_*_VALIDATE_CMD variables for real tool smoke tests."
	echo "  3. Run: cargo test --release -p roomeq-export"

[group('qa-export')]
qa-export-camilladsp:
	#!/usr/bin/env bash
	set -euo pipefail
	validator="${ROOMEQ_CAMILLADSP_BIN:-camilladsp}"
	if ! command -v "$validator" >/dev/null 2>&1; then
		echo "CamillaDSP validator not found: $validator" >&2
		echo "Run 'just install-export-test-systems' or set ROOMEQ_CAMILLADSP_BIN." >&2
		exit 1
	fi
	export ROOMEQ_CAMILLADSP_BIN="$validator"
	{{cargo}} nextest run --release -p roomeq-export --lib --no-tests fail -E 'test(/camilladsp/)'
	python3 scripts/run_camilladsp_backend_contracts.py

[group('qa-export')]
qa-export-camilladsp-stereo-delays $report="target/qa/roomeq-acoustic-nightly.json":
	#!/usr/bin/env bash
	set -euo pipefail
	{{cargo}} build --locked --release -p roomeq-cli --bin roomeq
	target_dir=$({{cargo}} metadata --no-deps --format-version 1 | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
	binary="$target_dir/release/roomeq"
	[[ -f "$binary" ]] || binary="$binary.exe"
	python3 scripts/check_camilladsp_stereo_delays.py "$report" --roomeq "$binary" --camilladsp "${ROOMEQ_CAMILLADSP_BIN:-camilladsp}"

[group('qa-export')]
qa-export-portable: qa-export-coefficients
	# Backend playback and manual fixture dumps opt in with #[ignore].
	{{cargo}} nextest run --release -p roomeq-export --lib --tests --no-tests fail

[group('qa-export')]
qa-export-coefficients:
	#!/usr/bin/env bash
	set -euo pipefail
	{{cargo}} build --locked --profile qa -p roomeq-cli --bin roomeq
	target_dir=$({{cargo}} metadata --no-deps --format-version 1 | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
	binary="$target_dir/qa/roomeq"
	[[ -f "$binary" ]] || binary="$binary.exe"
	python3 scripts/check_biquad_stereo.py --roomeq "$binary" --output "${ROOMEQ_BIQUAD_QA_ROOT:-target/qa/biquad-stereo}"

[group('qa-export')]
qa-export-wavelet:
	#!/usr/bin/env bash
	set -euo pipefail
	root="${ROOMEQ_WAVELET_QA_ROOT:-$PWD/target/qa/wavelet}"
	mkdir -p "$root"
	run=$(mktemp -d "$root/run-XXXXXXXX")
	for rate in 44100 48000 96000; do
	    {{cargo}} run --quiet --profile qa -p roomeq-cli --bin roomeq -- \
	        --convert crates/roomeq-export/tests/harness_fixtures/wavelet_reference_graph.json \
	        --export-format wavelet --sample-rate "$rate" --export-path "$run/profile-$rate.txt"
	done
	python3 scripts/check_wavelet_profiles.py "$run"

[group('qa-export')]
qa-export-easyeffects:
	#!/usr/bin/env bash
	set -euo pipefail
	mkdir -p target/qa/easyeffects
	run=$(mktemp -d "$PWD/target/qa/easyeffects/run-XXXXXXXX")
	ROOMEQ_EXPORT_FIXTURE_DIR="$run" {{cargo}} test --profile qa -p roomeq-export --test harness_fixtures emit_easyeffects_playback_presets -- --exact
	test -s "$run/easyeffects.json"
	mkdir "$run/receiver"
	image=$(docker build --quiet - < builds/qa/Dockerfile.easyeffects)
	echo "EasyEffects receiver evidence in $run/receiver"
	docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
	    --mount "type=bind,source=$run/easyeffects.json,target=/fixtures.json,readonly" \
	    --mount "type=bind,source=$PWD/scripts/check_easyeffects_playback.py,target=/qa/check_easyeffects_playback.py,readonly" \
	    --mount "type=bind,source=$PWD/scripts/src/biquad_reference.py,target=/qa/src/biquad_reference.py,readonly" \
	    "$image" bash -c 'status=0; python3 /qa/check_easyeffects_playback.py /fixtures.json /tmp/receiver >&2 || status=$?; tar -C /tmp/receiver -cf - .; exit "$status"' \
	    | tar -C "$run/receiver" -xf -

[group('qa-export')]
qa-export-rew:
	#!/usr/bin/env bash
	set -euo pipefail
	: "${ROOMEQ_REW_QA_URL:?Start a dedicated empty REW instance with -api and set ROOMEQ_REW_QA_URL to its loopback URL}"
	mkdir -p target/qa/rew
	output=$(mktemp -d "$PWD/target/qa/rew/run-XXXXXXXX")
	ROOMEQ_EXPORT_FIXTURE_DIR="$output" {{cargo}} test --profile qa -p roomeq-export --test harness_fixtures rew::emit_rew_generic_filter_sheets -- --exact
	python3 scripts/check_rew_filter_sheets.py "$output/rew-generic.json" --url "$ROOMEQ_REW_QA_URL" --evidence "$output/results.json"

[group('qa-export')]
qa-export-roon-setup:
	#!/usr/bin/env bash
	set -euo pipefail
	scripts/roon-qa/setup.sh

[group('qa-export')]
qa-export-roon-app:
	#!/usr/bin/env bash
	set -euo pipefail
	scripts/roon-qa/run-app-qa.sh

[group('qa-export')]
qa-export-all: qa-export-portable qa-export-wavelet qa-export-camilladsp qa-export-pipewire qa-export-easyeffects
	#!/usr/bin/env bash
	set -euo pipefail
	case "$(uname -s)" in
		Darwin|MINGW*|MSYS*|CYGWIN*) just qa-export-equalizer-apo ;;
		Linux) just qa-export-equalizer-apo-wine ;;
	esac

[group('qa-export')]
qa-export-equalizer-apo-wine:
	#!/usr/bin/env bash
	set -euo pipefail
	root="${ROOMEQ_EQUALIZER_APO_QA_ROOT:-$PWD/target/qa/equalizer-apo}"
	mkdir -p "$root"
	export ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR
	ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR=$(mktemp -d "$(cd "$root" && pwd)/wine-XXXXXXXX")
	echo "Isolated Equalizer APO playback evidence: $ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR"
	context=$(mktemp -d)
	trap 'rm -rf "$context"' EXIT
	archive=EqualizerAPO-x64-1.4.2.exe
	if [[ -n "${ROOMEQ_EQUALIZER_APO_INSTALLER:-}" ]]; then
	    cp "$ROOMEQ_EQUALIZER_APO_INSTALLER" "$context/$archive"
	else
	    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --retry 2 --max-time 120 \
	        "https://downloads.sourceforge.net/project/equalizerapo/1.4.2/$archive" --output "$context/$archive"
	fi
	export ROOMEQ_EQUALIZER_APO_WINE_IMAGE
	ROOMEQ_EQUALIZER_APO_WINE_IMAGE=$(docker build --quiet --platform linux/amd64 -f builds/qa/Dockerfile.equalizer-apo "$context")
	echo "$ROOMEQ_EQUALIZER_APO_WINE_IMAGE" > "$ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR/receiver-image.txt"
	export ROOMEQ_EQUALIZER_APO_WINE_RUNNER="$PWD/scripts/run-equalizer-apo-wine.sh"
	export ROOMEQ_EQUALIZER_APO_PCM_CMD='bash "$ROOMEQ_EQUALIZER_APO_WINE_RUNNER" "{config}" "{input}" "{output}"'
	{{cargo}} nextest run --release -p roomeq-export --lib --run-ignored only --no-tests fail -E 'test(/equalizer_apo_benchmark_processes_real_pcm/)'

[group('qa-export')]
qa-export-equalizer-apo:
	#!/usr/bin/env bash
	set -euo pipefail
	mkdir -p target/qa/equalizer-apo
	export ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR
	ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR=$(mktemp -d "$PWD/target/qa/equalizer-apo/run-XXXXXXXX")
	echo "Equalizer APO playback evidence: $ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR"
	case "$(uname -s)" in
		Darwin)
			runner="$(pwd)/scripts/run-equalizer-apo-utm.sh"
			ROOMEQ_EQUALIZER_APO_PCM_CMD="bash '$runner' '{config}' '{input}' '{output}'" \
				{{cargo}} nextest run --release -p roomeq-export --lib --run-ignored only --no-tests fail -E 'test(/equalizer_apo_benchmark_processes_real_pcm/)'
			;;
		MINGW*|MSYS*|CYGWIN*)
			benchmark="${ROOMEQ_EQUALIZER_APO_BENCHMARK:-C:\\Program Files\\EqualizerAPO\\Benchmark.exe}"
			if [[ ! -f "$benchmark" ]]; then
				echo "Equalizer APO Benchmark.exe not found: $benchmark" >&2
				echo "Install Equalizer APO on Windows or set ROOMEQ_EQUALIZER_APO_BENCHMARK." >&2
				exit 1
			fi
			runner=$(cygpath -aw scripts/run-equalizer-apo-benchmark.ps1)
			ROOMEQ_EQUALIZER_APO_PCM_CMD="powershell -NoProfile -ExecutionPolicy Bypass -File \"$runner\" -Benchmark \"$benchmark\" -Config \"{config}\" -InputFile \"{input}\" -OutputFile \"{output}\"" \
				{{cargo}} nextest run --release -p roomeq-export --lib --run-ignored only --no-tests fail -E 'test(/equalizer_apo_benchmark_processes_real_pcm/)'
			;;
		*)
			echo "Equalizer APO engine QA requires Windows or macOS with a Windows UTM VM." >&2
			exit 1
			;;
	esac

[group('qa-export')]
qa-export-pipewire:
	#!/usr/bin/env bash
	set -euo pipefail
	if ! command -v docker >/dev/null 2>&1; then
		echo "Docker is required for Linux PipeWire export validation." >&2
		exit 1
	fi
	if ! docker info >/dev/null 2>&1; then
		echo "Docker is installed but its daemon is not available." >&2
		exit 1
	fi
	requested_base_image="${AUTOEQ_PIPEWIRE_BASE_IMAGE:-math-audio-base-linux-arm64:latest}"
	if ! docker image inspect "$requested_base_image" >/dev/null 2>&1; then
		echo "AutoEQ Linux test base image not found: $requested_base_image" >&2
		echo "Set AUTOEQ_PIPEWIRE_BASE_IMAGE to an existing Linux test image." >&2
		exit 1
	fi
	base_image="$requested_base_image"
	# Cargo path dependencies resolve against the pinned sibling checkouts.
	source_root="$(git rev-parse --show-toplevel)"
	common_git_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
	checkout_root="$common_git_dir"
	# Submodule common directories live under .git/modules; ordinary clones
	# use .git. Find the owning pinned checkout without assuming either layout.
	while [[ "$checkout_root" != / && ! -f "$checkout_root/scripts/release/sources.json" ]]; do
		checkout_root="$(dirname "$checkout_root")"
	done
	if [[ ! -f "$checkout_root/scripts/release/sources.json" ]]; then
		echo "PipeWire export QA requires the pinned all_of_sotf sibling checkout." >&2
		exit 1
	fi
	# A task worktree can live elsewhere. Mount its actual sources and resolved
	# math sibling over the canonical layout instead of testing the primary branch.
	math_source="$(cd "$source_root/../math-audio" && pwd -P)"
	toolchain="$(docker run --rm --entrypoint bash "$base_image" -c 'rustup toolchain list | sed -n "s/ (active.*//p" | head -n 1')"
	if [[ -z "$toolchain" ]]; then
		echo "Could not determine the active Rust toolchain in $base_image." >&2
		exit 1
	fi
	if [[ "${AUTOEQ_PIPEWIRE_BASE_READY:-0}" == 1 ]]; then
		# The dedicated release image already has PipeWire; use its immutable ID.
		qa_image="$base_image"
	else
		image_id_file="$(mktemp)"
		trap 'rm -f "$image_id_file"' EXIT
		docker build --build-arg BASE_IMAGE="$base_image" --iidfile "$image_id_file" -f builds/qa/Dockerfile.pipewire .
		qa_image="$(cat "$image_id_file")"
	fi
	docker run --rm \
		-v "$checkout_root":/all_of_sotf \
		-v "$source_root":/all_of_sotf/autoeq \
		-v "$math_source":/all_of_sotf/math-audio \
		-v autoeq-pipewire-cargo-registry:/root/.cargo/registry \
		-v autoeq-pipewire-cargo-git:/root/.cargo/git \
		-v autoeq-pipewire-target:/target \
		-w /all_of_sotf/autoeq \
		-e CARGO_TARGET_DIR=/target \
		-e RUSTUP_TOOLCHAIN="$toolchain" \
		-e CARGO_HTTP_MULTIPLEXING=false \
		-e CARGO_NET_RETRY=10 \
		"$qa_image" \
		bash -c 'ROOMEQ_PIPEWIRE_VALIDATE_CMD="bash scripts/validate-pipewire-config.sh {config}" bash scripts/run-pipewire-export-tests.sh'

# Backend semantic/PCM validation. External backends are mandatory here so a
# release cannot silently skip correctness checks.
[group('qa-export')]
qa-export-equivalence: qa-export-all
