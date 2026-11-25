#!/usr/bin/env bash
# Process one preset and its multichannel WAV with Benchmark.exe in a fresh Wine prefix.
set -euo pipefail
: "${ROOMEQ_EQUALIZER_APO_WINE_IMAGE:?Run just qa-export-equalizer-apo-wine to build the pinned receiver}"
case_dir=$(mktemp -d)
trap 'rm -rf "$case_dir"' EXIT
mkdir "$case_dir/input"
cp "$1" "$case_dir/input/config.txt"
cp "$2" "$case_dir/input/input.wav"

status=0
COPYFILE_DISABLE=1 tar --format ustar -C "$case_dir/input" -cf - config.txt input.wav |
docker run --rm -i --pull=never --platform linux/amd64 --network none --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,exec,nosuid,nodev,size=2300m,mode=1777 \
    --env WINEPREFIX=/tmp/roomeq-prefix --env WINEARCH=win64 --env WINEDEBUG=-all \
    --env 'WINEDLLOVERRIDES=mscoree,mshtml=' --env XDG_RUNTIME_DIR=/tmp/xdg --env XDG_CACHE_HOME=/tmp/roomeq-cache \
    "$ROOMEQ_EQUALIZER_APO_WINE_IMAGE" timeout --kill-after=5s 100s sh -ec '
        mkdir -m 700 "$XDG_RUNTIME_DIR" "$WINEPREFIX" /tmp/case
        tar -C /tmp/case -xf - 2>/tmp/benchmark.stderr
        status=0
        xvfb-run -a sh -ec "$1" >/tmp/benchmark.stdout 2>>/tmp/benchmark.stderr || status=$?
        touch /tmp/output.wav
        tar -C /tmp -cf - benchmark.stdout benchmark.stderr output.wav
        exit "$status"
    ' sh '
        wine --version
        sha256sum /opt/equalizer-apo/Benchmark.exe
        wine reg add "HKLM\\SOFTWARE\\EqualizerAPO" /v ConfigPath /t REG_SZ /d "Z:\\tmp\\case" /f
        wine /opt/equalizer-apo/Benchmark.exe --nopause --verbose --input "Z:\\tmp\\case\\input.wav" --output "Z:\\tmp\\output.wav"
    ' > "$case_dir/result.tar" || status=$?
tar -C "$case_dir" -xf "$case_dir/result.tar" benchmark.stdout benchmark.stderr output.wav
cat "$case_dir/benchmark.stdout"
cat "$case_dir/benchmark.stderr" >&2
if ((status != 0)); then exit "$status"; fi
test -s "$case_dir/output.wav"
cp "$case_dir/output.wav" "$3"
