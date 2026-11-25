"""Replay exported routing fixtures and verify every PCM matrix element."""

import array
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import threading
import time
from contextlib import ExitStack


def pipewire(config, inputs, outputs, samples, *, rate=48000):
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as processes:
        root = Path(tmp)
        env = dict(os.environ, XDG_RUNTIME_DIR=tmp, XDG_STATE_HOME=tmp, LC_ALL="C")
        conf = root / "pipewire.conf.d"
        conf.mkdir()
        shutil.copyfile("/usr/share/pipewire/pipewire.conf", root / "pipewire.conf")
        (conf / "10-qa-clock.conf").write_text(
            f"context.properties = {{ default.clock.rate = {rate} default.clock.allowed-rates = [ {rate} ] }}\n"
        )
        if config is not None:
            shutil.copyfile(config, conf / "90-routing.conf")

        def start(args, **kwargs):
            proc = sp.Popen(args, env=kwargs.pop("env", env), **kwargs)

            def stop():
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

            processes.callback(stop)
            return proc

        start(["pipewire"], env=dict(env, PIPEWIRE_CONFIG_DIR=tmp))

        def wait_for(predicate, description):
            for _ in range(150):
                if predicate():
                    return
                time.sleep(0.04)
            raise RuntimeError(f"timed out waiting for {description}")

        wait_for(lambda: (root / "pipewire-0").is_socket(), "PipeWire socket")
        start(["wireplumber"])

        version = sp.check_output(["pw-cat", "--version"], env=env, text=True)
        match = re.search(r"Compiled with libpipewire (\d+)\.(\d+)", version)
        if match is None:
            raise RuntimeError(f"unknown pw-cat version: {version}")
        spa_json_map = tuple(map(int, match.groups())) >= (1, 4)
        help_text = sp.check_output(["pw-cat", "--help"], env=env, text=True)
        raw_option = ["--raw"] if "--raw" in help_text else []

        def stream(mode, name, positions, **kwargs):
            mapping = json.dumps(positions) if spa_json_map else ",".join(positions)
            return start(["pw-cat", mode, *raw_option, "--target", "0", "-P", f"node.name={name} channelmix.disable=true stream.dont-remix=true",
                          "--rate", str(rate), "--channels", str(len(positions)),
                          "--channel-map", mapping, "--format", "s32", "-"], **kwargs)

        capture = root / "capture.pcm"
        with capture.open("wb") as recorded:
            recorder = stream("-r", "capture_probe", outputs, stdout=recorded)
            player = stream("-p", "input_probe", inputs, stdin=sp.PIPE)

            # The first link may start the graph before the others exist.
            # Keep the raw player supplied until every requested port is wired.
            connected = threading.Event()
            def feed():
                try:
                    with player.stdin as sink:
                        silence = bytes(256 * len(inputs) * 4)
                        while not connected.is_set():
                            sink.write(silence)
                        sink.write(samples)
                except BrokenPipeError:
                    pass  # The child's exit status is checked below.

            writer = threading.Thread(target=feed, daemon=True)
            writer.start()

            def ports(direction):
                return sp.check_output(["pw-link", direction], env=env, text=True, timeout=5).splitlines()

            def link(source, destination, source_positions, destination_positions):
                for position, target in zip(source_positions, destination_positions, strict=True):
                    def port(direction, node, label):
                        return next((p for p in ports(direction) if p.startswith(node + ":")
                                     and p.endswith("_" + label)), None)
                    try:
                        wait_for(lambda: port("-o", source, position) and port("-i", destination, target),
                                 f"{source} -> {destination} ({position})")
                    except RuntimeError as error:
                        raise RuntimeError(f"{error}; outputs={ports('-o')}; inputs={ports('-i')}") from error
                    sp.run(["pw-link", port("-o", source, position), port("-i", destination, target)], env=env, check=True, timeout=5)

            if config is None:
                link("input_probe", "capture_probe", inputs, outputs)
            else:
                link("roomeq_filter_output", "capture_probe", outputs, outputs)
                link("input_probe", "roomeq_filter_input", inputs, inputs)
            settings = sp.check_output(["pw-metadata", "-n", "settings", "0", "clock.rate"],
                                       text=True, env=env, timeout=5)
            if not re.search(rf"key:'clock\.rate'\s+value:'{rate}'", settings):
                raise RuntimeError(f"PipeWire did not confirm the requested {rate} Hz clock: {settings}")
            connected.set()
            player.wait(timeout=10)
            writer.join(timeout=2)
            if player.returncode:
                raise RuntimeError("PipeWire playback failed")
            time.sleep(0.15)
            if recorder.poll() is not None:
                raise RuntimeError(f"PipeWire recorder exited early: {recorder.returncode}")
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=5)
        return capture.read_bytes()


def main(backend, layout, config):
    mains = ["FL", "FR"]
    if layout == "5.1":
        mains += ["FC", "SL", "SR"]
    elif layout == "height_aux":
        mains += ["TFL", "TFR", "AUX0", "AUX63"]
    elif layout == "height_surround":
        mains += ["TFL", "TFR", "SL", "SR"]
    elif layout == "all_aux":
        mains = ["AUX10", "AUX11", "AUX12", "AUX13", "AUX0", "AUX63"]
    has_lfe_input = layout in {"2.1", "2.2", "5.1"}
    inputs = mains + (["LFE"] if has_lfe_input else [])
    outputs = mains + (["Sub1"] if not has_lfe_input and backend == "CamillaDsp" else ["LFE"])
    outputs += ["LFE2"] if layout == "2.2" else []
    if layout == "all_aux":
        outputs = mains + ["AUX14"]
    direct = config is None
    if direct:
        if (backend, layout) != ("PipeWire", "height_aux"):
            raise ValueError("direct probe expects the mixed PipeWire fixture")
        outputs = list(inputs)
    amplitude = 1 << 26
    spacing = 1024
    samples = array.array("i", [0]) * (48000 * len(inputs))
    for i in range(len(inputs)):
        samples[(12000 + i * spacing) * len(inputs) + i] = amplitude
    artifact_root = os.environ.get("ROOMEQ_ROUTED_PLAYBACK_ARTIFACT_DIR")
    directory = None
    if artifact_root:
        directory = Path(artifact_root) / backend / ("direct_mixed" if direct else layout)
        directory.mkdir(parents=True, exist_ok=True)
        saved_config = directory / "routing.conf"
        if config is not None and config.resolve() != saved_config.resolve():
            shutil.copyfile(config, saved_config)
    if backend == "CamillaDsp":
        data = sp.run([os.environ["ROOMEQ_CAMILLADSP_BIN"], config], input=samples.tobytes(),
                      stdout=sp.PIPE, check=True, timeout=10).stdout
    else:
        data = pipewire(config, inputs, outputs, samples.tobytes())
    try:
        if direct:
            try:
                check_pcm(layout, mains, inputs, outputs, data, amplitude, spacing, directory)
                outcome = "all six positions passed; requalify the mixed export on this version"
            except AssertionError:
                check_pcm(layout, mains, inputs, outputs, data, amplitude, spacing, directory,
                          silent_direct={"AUX0", "AUX63"})
                outcome = "both auxiliary positions were silent; all four speaker positions passed"
            print(f"PipeWire direct loopback at 48000 Hz: {outcome}")
            return
        check_pcm(layout, mains, inputs, outputs, data, amplitude, spacing, directory)
    except (AssertionError, ValueError):
        if directory:
            (directory / "capture.s32le").write_bytes(data)
        raise
    print(
        f"{backend} {layout} at 48000 Hz verified PCM for inputs [{', '.join(inputs)}] "
        f"and outputs [{', '.join(outputs)}]"
    )


def check_pcm(layout, mains, inputs, outputs, data, amplitude, spacing, directory=None,
              *, silent_direct=()):
    """Check every decoded output sample against the routed input matrix."""
    pcm = array.array("i", data)
    frames, remainder = divmod(len(pcm), len(outputs))
    if remainder or not frames:
        raise ValueError(f"{layout}: invalid returned PCM length")
    # Transport startup latency is arbitrary. Anchor on the first active frame
    # and retain the relative timing of every subsequent input and output.
    origin = next((f for f in range(frames)
                   if any(abs(v) > 8 for v in pcm[f*len(outputs):(f+1)*len(outputs)])), None)
    if origin is None:
        raise AssertionError(f"{layout}: all outputs silent")
    if origin + spacing * (len(inputs) - 1) >= frames:
        raise AssertionError(f"{layout}: truncated playback")
    six_feeds = [[.5, .25, .125, .0625, .03125, .015625]]
    sub_gains = {
        "stereo_2.1": [[.5, .25]],
        "2.1": [[.5, .25, .125]],
        "2.2": [[.5, .25, .125], [.25, .125, .0625]],
        "5.1": six_feeds,
        "height_aux": six_feeds,
        "height_surround": six_feeds,
        "all_aux": six_feeds,
    }[layout]
    if directory:
        matrix = []
        for i in range(len(inputs)):
            start = (origin + i * spacing) * len(outputs)
            matrix.append(list(pcm[start:start + len(outputs)]))
        (directory / "matrix.json").write_text(json.dumps({
            "sample_rate": 48000, "input_amplitude_s32": amplitude, "spacing_frames": spacing,
            "first_active_frame": origin, "inputs": inputs, "outputs": outputs,
            "samples_by_input": matrix,
        }, indent=2) + "\n")
    for j, destination in enumerate(outputs):
        expected = [0] * frames
        for i, source in enumerate(inputs):
            if j < len(mains):
                gain = int(i == j and source not in silent_direct)
            else:
                gain = sub_gains[j - len(mains)][i]
            f = origin + i * spacing
            expected[f] = round(amplitude * gain)
            actual = pcm[f * len(outputs) + j]
            if abs(actual - expected[f]) > 8:
                raise AssertionError(
                    f"{layout} {source} -> {destination}: expected {expected[f]}, got {actual}"
                )
        for frame, (actual, wanted) in enumerate(zip(pcm[j::len(outputs)], expected)):
            if abs(actual - wanted) > 8:
                raise AssertionError(f"{layout}: stray sample {actual} on {destination} at frame {frame}")


def replay_pipewire(fixtures):
    """Run the same exported bytes on a second daemon without rebuilding RoomEQ."""
    for command in ("pipewire", "wireplumber"):
        print(sp.check_output([command, "--version"], text=True).strip(), flush=True)
    for layout in ("stereo_2.1", "2.1", "2.2", "5.1", "height_surround", "all_aux"):
        main("PipeWire", layout, fixtures / layout / "routing.conf")
    main("PipeWire", "height_aux", None)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--replay-pipewire":
        replay_pipewire(Path(sys.argv[2]))
    elif len(sys.argv) == 4:
        main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1:] == ["PipeWire", "height_aux"]:
        main("PipeWire", "height_aux", None)
    else:
        sys.exit("expected BACKEND LAYOUT PRESET, PipeWire height_aux, or --replay-pipewire FIXTURES")
