"""Replay exported routing fixtures and verify every PCM matrix element."""

import array
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
from contextlib import ExitStack


def pipewire(config, inputs, outputs, samples):
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as processes:
        root = Path(tmp)
        env = dict(os.environ, XDG_RUNTIME_DIR=tmp)
        conf = root / "pipewire.conf.d"
        conf.mkdir()
        shutil.copyfile("/usr/share/pipewire/pipewire.conf", root / "pipewire.conf")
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

        def stream(mode, name, positions, **kwargs):
            return start(["pw-cat", mode, "--target", "0", "-P", f"node.name={name} channelmix.disable=true stream.dont-remix=true",
                          "--rate", "48000", "--channels", str(len(positions)),
                          "--channel-map", ",".join(positions), "--format", "s32", "-"], **kwargs)

        capture = root / "capture.pcm"
        with capture.open("wb") as recorded:
            capture_positions = ["FL", "FR", "FC", "LFE", "SL", "SR"][:len(outputs)]
            recorder = stream("-r", "capture_probe", capture_positions, stdout=recorded)
            player = stream("-p", "input_probe", inputs, stdin=sp.PIPE)

            def ports(direction):
                return sp.check_output(["pw-link", direction], env=env, text=True).splitlines()

            def link(source, destination, source_positions, destination_positions):
                for position, target in zip(source_positions, destination_positions):
                    def port(direction, node, label):
                        return next((p for p in ports(direction) if p.startswith(node + ":")
                                     and p.endswith("_" + label)), None)
                    wait_for(lambda: port("-o", source, position) and port("-i", destination, target),
                             f"{source} -> {destination} ({position})")
                    sp.run(["pw-link", port("-o", source, position), port("-i", destination, target)], env=env, check=True)

            link("roomeq_filter_output", "capture_probe", outputs, capture_positions)
            link("input_probe", "roomeq_filter_input", inputs, inputs)
            player.communicate(samples, timeout=10)
            if player.returncode:
                raise RuntimeError("PipeWire playback failed")
            time.sleep(0.15)
            if recorder.poll() is not None:
                raise RuntimeError(f"PipeWire recorder exited early: {recorder.returncode}")
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=5)
        return capture.read_bytes()


def main(backend, layout, config):
    mains = ["FL", "FR"] if layout != "5.1" else ["FL", "FR", "FC", "SL", "SR"]
    inputs = mains + ["LFE"]
    outputs = inputs + (["LFE2"] if layout == "2.2" else [])
    amplitude = 1 << 26
    spacing = 1024
    samples = array.array("i", [0]) * (48000 * len(inputs))
    for i in range(len(inputs)):
        samples[(12000 + i * spacing) * len(inputs) + i] = amplitude
    if backend == "CamillaDsp":
        data = sp.run([os.environ["ROOMEQ_CAMILLADSP_BIN"], config], input=samples.tobytes(),
                      stdout=sp.PIPE, check=True, timeout=10).stdout
    else:
        data = pipewire(config, inputs, outputs, samples.tobytes())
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
    sub_gains = {
        "2.1": [[.5, .25, .125]],
        "2.2": [[.5, .25, .125], [.25, .125, .0625]],
        "5.1": [[.5, .25, .125, .0625, .03125, .015625]],
    }[layout]
    for j, destination in enumerate(outputs):
        expected = [0] * frames
        for i, source in enumerate(inputs):
            gain = int(i == j) if j < len(mains) else sub_gains[j - len(mains)][i]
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


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
