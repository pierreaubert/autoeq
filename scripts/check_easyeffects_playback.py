#!/usr/bin/env python3
"""Import RoomEQ presets into stock EasyEffects and record its stereo speaker output."""

import argparse
import array
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
import time

from src.biquad_reference import native_impulse, transfer


RATE = 48_000
PULSE_STARTS = (9600, 16800)
PULSE_AMPS = (0.125, -0.0625)
IR_LENGTH = 4096
TONE_START = 24000
TONE_HZ = (250, 1000, 6000)
TONE_AMPS = (0.015625, -0.0078125)
IR_TOLERANCE = 0.0002  # peak error relative to the injected impulse
DB_TOLERANCE = 0.03
# The quiet gain-only stereo fixture differs by 0.010 dB between speakers.
TRIM_DIFFERENCE_TOLERANCE_DB = 0.001
STREAM = "com.github.wwmm.easyeffects.streamoutputs"
EQ = "com.github.wwmm.easyeffects.equalizer:/com/github/wwmm/easyeffects/streamoutputs/equalizer/0/"
SINK = "roomeq_speakers"


def output(*cmd):
    return sp.check_output(cmd, text=True, timeout=8).strip()


def wait_for(description, predicate):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {description}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except sp.TimeoutExpired:
            process.kill()
            process.wait()


def stimulus():
    frames = array.array("f", [0.0]) * (2 * RATE)
    for channel, start in enumerate(PULSE_STARTS):
        frames[2 * start + channel] = PULSE_AMPS[channel]
    for frame in range(14400):
        tone = sum(math.sin(2 * math.pi * hz * frame / RATE) for hz in TONE_HZ)
        for channel, amplitude in enumerate(TONE_AMPS):
            frames[2 * (TONE_START + frame) + channel] = tone * amplitude
    return frames.tobytes()


def record(raw_path, signal):
    options = ["--raw", "--rate=48000", "--channels=2", "--format=float32le", "--latency-msec=150"]
    with raw_path.open("wb") as dest:
        recorder = sp.Popen(["parec", f"--device={SINK}.monitor", *options], stdout=dest)
        try:
            wait_for("speaker monitor recording", lambda: output("pactl", "list", "short", "source-outputs"))
            sp.run(["pacat", "--device=easyeffects_sink", *options], input=signal, check=True, timeout=10)
        finally:
            stop(recorder)
    return array.array("f", raw_path.read_bytes())


def tone_amplitude(samples, hz):
    phase = 2 * math.pi * hz / RATE
    re = sum(x * math.cos(phase * n) for n, x in enumerate(samples))
    im = sum(x * math.sin(phase * n) for n, x in enumerate(samples))
    return 2 * math.hypot(re, im) / len(samples)


def measure(frames, reference, case_dir):
    if len(frames) % 2 or not all(map(math.isfinite, frames)):
        raise ValueError("speaker monitor returned invalid stereo samples")
    channels = [frames[::2], frames[1::2]]
    start = next((i for i, x in enumerate(channels[0]) if abs(x) > 1e-5), None)
    if start is None:
        raise ValueError("no left impulse reached the speaker monitor")
    origin = start - PULSE_STARTS[0]
    tone_offset = origin + TONE_START + 7200
    results = []
    by_speaker = {c["channel"]: c for c in reference["channels"]}
    aliases = {"L": {"L", "left"}, "R": {"R", "right"}}
    if (set(by_speaker) != aliases.keys() or len(reference["channels"]) != 2
            or any(c["source_channel"] not in aliases[s] for s, c in by_speaker.items())):
        raise ValueError("the playback reference must describe one left and one right speaker")
    for ch, (name, speaker) in enumerate((("left", "L"), ("right", "R"))):
        native = by_speaker[speaker]
        gain = 10 ** (native["preamp_gain_db"] / 20)
        impulse = native_impulse(native["sections"], IR_LENGTH)
        begin = origin + PULSE_STARTS[ch]
        clip = channels[ch][begin:begin + IR_LENGTH]
        (case_dir / f"{name}-impulse.f32le").write_bytes(clip.tobytes())
        tones = channels[ch][tone_offset:tone_offset + 4800]
        if len(tones) != 4800 or len(clip) != IR_LENGTH:
            raise ValueError(f"{name} capture ended before the comparison window")
        peak_error = max(abs(y / PULSE_AMPS[ch] - x * gain) for x, y in zip(impulse, clip, strict=True))
        leakage = max(abs(y / PULSE_AMPS[ch]) for y in channels[1 - ch][begin:begin + IR_LENGTH])
        readings = []
        for hz in TONE_HZ:
            expected = 20 * math.log10(abs(transfer(impulse, hz, RATE)) * gain)
            actual = 20 * math.log10(tone_amplitude(tones, hz) / abs(TONE_AMPS[ch]))
            readings.append({"hz": hz, "native_db": expected, "observed_db": actual, "error_db": actual - expected})
        results.append({"channel": name, "impulse_peak_error": peak_error,
                        "other_channel_leakage": leakage, "tones": readings})
    return results


def changed_preset(case, name, edit):
    preset = json.loads(case["preset"])
    edit(preset["output"]["equalizer#0"])
    return {**case, "id": name, "preset": json.dumps(preset)}


def wrong_shelf(eq):
    for side in ("left", "right"):
        eq[side]["band0"]["q"] = 2.0


def swapped_banks(eq):
    eq["left"], eq["right"] = eq["right"], eq["left"]


def active_settings_match(expected):
    return (
        output("gsettings", "get", STREAM, "plugins") == "['equalizer#0']"
        and int(output("gsettings", "get", EQ, "num-bands")) == expected["num-bands"]
        and output("gsettings", "get", EQ, "split-channels") == str(expected["split-channels"]).lower()
        and all(math.isclose(float(output("gsettings", "get", EQ, key)), expected[key],
                             rel_tol=0.0, abs_tol=1e-9) for key in ("input-gain", "output-gain", "balance"))
    )


def characterize_stock_delay(presets, evidence, app_log, raw):
    """Measure the receiver's delay in isolation from RoomEQ's EQ-only export."""
    delay_settings = "com.github.wwmm.easyeffects.delay:/com/github/wwmm/easyeffects/streamoutputs/delay/0/"
    directory = evidence / "stock-delay"
    directory.mkdir()
    pulses = array.array("f", [0.0]) * (2 * RATE)
    for ch, start in enumerate(PULSE_STARTS):
        pulses[2 * start + ch] = PULSE_AMPS[ch]
    signal = pulses.tobytes()
    results = []
    # The seven measured stereo scenarios each had the same timing in both frozen presets.
    for name, left_ms, right_ms in [
        ("zero", 0.0, 0.0), ("whole-sample-delay", 0.0, 0.5),
        ("8361a", 0.19308589189356268, 0.0), ("d3v", 0.1134499358116432, 0.0),
        ("t7v", 0.0, 0.13846762987831718), ("fidelia", 0.0, 0.6633912956023105),
        ("ascilab1", 0.19418058531780913, 0.0), ("ascilab2", 0.22192534881783343, 0.0),
        ("ascilab3", 0.1809521718043534, 0.0),
    ]:
        case = directory / name
        case.mkdir()
        times = {"time-l": left_ms, "time-r": right_ms}
        effect = {**times, "bypass": False, "input-gain": 0.0, "output-gain": 0.0, "dry-l": -100.0,
                  "dry-r": -100.0, "wet-l": 0.0, "wet-r": 0.0, "invert-phase-l": False, "invert-phase-r": False}
        preset = {"output": {"plugins_order": ["delay#0"], "blocklist": [], "delay#0": effect}}
        path = presets / f"probe-delay-{name}.json"
        path.write_text(json.dumps(preset, indent=2) + "\n")
        shutil.copyfile(path, case / "preset.json")
        output("easyeffects", "--load-preset", path.stem)
        wait_for(f"delay import for {name}", lambda: f"successfully loaded preset: {path}" in app_log.read_text())
        wait_for(f"delay controls for {name}", lambda:
                 output("gsettings", "get", STREAM, "plugins") == "['delay#0']"
                 and all(math.isclose(float(output("gsettings", "get", delay_settings, key)), value,
                                      rel_tol=0.0, abs_tol=1e-9) for key, value in times.items()))
        frames = record(raw, signal)
        if len(frames) % 2 or not frames or not all(map(math.isfinite, frames)):
            raise ValueError(f"invalid delay capture for {name}")
        peaks, readings = [], []
        for ch, side in enumerate(("left", "right")):
            lane = frames[ch::2]
            peak = max(range(len(lane)), key=lambda i: abs(lane[i]))
            if peak < 128 or peak + 129 > len(lane) or lane[peak] / PULSE_AMPS[ch] <= 0:
                raise ValueError(f"missing signed {side} delay pulse for {name}")
            (case / f"{side}-impulse.f32le").write_bytes(lane[peak-128:peak+129].tobytes())
            peaks.append(peak)
            readings.append({"channel": side, "peak_gain": lane[peak] / PULSE_AMPS[ch],
                             "max_other_tap": max(abs(x / PULSE_AMPS[ch]) for i, x in enumerate(lane) if i != peak)})
        observed = peaks[1] - peaks[0] - (PULSE_STARTS[1] - PULSE_STARTS[0])
        requested = (right_ms - left_ms) * RATE / 1000
        results.append({"id": name, "requested_right_minus_left_samples": requested,
                        "observed_peak_difference_samples": observed, "channels": readings})
        (directory / "timing.json").write_text(json.dumps({"rate_hz": RATE, "cases": results}, indent=2) + "\n")
        if name in {"zero", "whole-sample-delay"} and (
                observed != requested or any(abs(c["peak_gain"] - 1) > IR_TOLERANCE
                                             or c["max_other_tap"] > IR_TOLERANCE for c in readings)):
            shutil.copyfile(raw, case / "failed-capture.f32le")
            raise ValueError(f"stock delay calibration failed for {name}: expected {requested}, captured {observed}")


def replay(fixtures, evidence, app_log):
    presets = Path(os.environ["XDG_CONFIG_HOME"]) / "easyeffects" / "output"
    packets = json.loads(fixtures.read_text())
    cases = {p["id"]: p for p in packets["presets"]}
    required = {"identity", "gain-only", "last-slot", "three-filters-and-preamp", "band-pass", "all-pass",
                "notch", "low-pass", "high-pass", "variable-high-pass", "low-shelf", "high-shelf", "peak",
                "split-banks", "split-left-empty", "split-right-empty", "split-trims", "split-small-trim",
                "dense-stereo-solve", "fem-multiseat-fallback"}
    refusals = {"routed", "limiter", "delay", "ambiguous", "multichannel", "trim-out-of-range"}
    if not required <= cases.keys() or len(cases) != len(packets["presets"]) or set(packets["refusals"]) != refusals:
        raise ValueError("missing exported fixtures or expected delivery refusals")
    report = {"rate_hz": RATE, "max_impulse_error_allowed": IR_TOLERANCE,
              "max_tone_error_db_allowed": DB_TOLERANCE, "refusals": packets["refusals"], "cases": []}
    report["versions"] = output("dpkg-query", "-W", "easyeffects", "lsp-plugins-lv2", "pipewire", "wireplumber").splitlines()
    report["pipewire_clock"] = output("pw-metadata", "-n", "settings", "0", "clock.rate")
    if "value:'48000'" not in report["pipewire_clock"]:
        raise ValueError(f"unexpected PipeWire clock: {report['pipewire_clock']}")
    raw = Path(os.environ["XDG_RUNTIME_DIR"]) / "capture.f32le"
    broken = json.loads(packets["presets"][0]["preset"])
    del broken["output"]["plugins_order"]
    broken_path = presets / "missing-order.json"
    broken_path.write_text(json.dumps(broken))
    shutil.copyfile(broken_path, evidence / broken_path.name)
    output("easyeffects", "--load-preset", "missing-order")
    wait_for("EasyEffects' missing-order diagnostic", lambda: "key 'plugins_order' not found" in app_log.read_text())
    chain = output("gsettings", "get", STREAM, "plugins")
    if chain != "@as []":
        raise ValueError(f"the broken preset unexpectedly activated {chain}")
    report["missing_order_control"] = {"active_plugins": [], "receiver_reported_missing_key": True}
    signal = stimulus()
    controls = [
        changed_preset(cases["low-shelf"], "wrong-shelf-q", wrong_shelf),
        changed_preset(cases["split-banks"], "swapped-banks", swapped_banks),
        changed_preset(cases["split-trims"], "reversed-balance", lambda eq: eq.update(balance=-eq["balance"])),
        changed_preset(cases["split-small-trim"], "lost-small-trim", lambda eq: eq.update(balance=0.0)),
    ]
    control_names = {case["id"] for case in controls}
    for packet in [*packets["presets"], *controls]:
        name = packet["id"]
        case_dir = evidence / name
        case_dir.mkdir(exist_ok=True)
        preset_path = presets / f"{name}.json"
        preset_path.write_bytes(packet["preset"].encode())
        shutil.copyfile(preset_path, case_dir / "preset.json")
        output("easyeffects", "--load-preset", name)
        wait_for(f"import of {name}", lambda: f"successfully loaded preset: {preset_path}" in app_log.read_text())
        expected_eq = json.loads(packet["preset"])["output"]["equalizer#0"]
        wait_for(f"{name} settings to reach dconf", lambda: active_settings_match(expected_eq))
        frames = record(raw, signal)
        try:
            readings = measure(frames, packet["reference"], case_dir)
        except (ValueError, ArithmeticError):
            shutil.copyfile(raw, case_dir / "failed-capture.f32le")
            raise
        row = {"id": name, "active_plugins": ["equalizer#0"], "active_slots": expected_eq["num-bands"],
               "split_channels": expected_eq["split-channels"], "balance": expected_eq["balance"], "channels": readings}
        impulse_error = max(max(c["impulse_peak_error"], c["other_channel_leakage"]) for c in readings)
        tone_error = max(abs(t["error_db"]) for c in readings for t in c["tones"])
        print(f"{name}: impulse {impulse_error:.7g}, tones {tone_error:.5f} dB", flush=True)
        if name in control_names:
            report[name.replace("-", "_") + "_control"] = row
            passed = all(c["impulse_peak_error"] > IR_TOLERANCE for c in readings)
            if name != "lost-small-trim":
                passed &= all(max(abs(t["error_db"]) for t in c["tones"]) > DB_TOLERANCE for c in readings)
        else:
            report["cases"].append(row)
            passed = impulse_error <= IR_TOLERANCE and tone_error <= DB_TOLERANCE
        if name in {"split-small-trim", "lost-small-trim"}:
            # The two speakers have identical filters, so their tone ratio isolates balance.
            errors = [right["error_db"] - left["error_db"] for left, right in
                      zip(readings[0]["tones"], readings[1]["tones"], strict=True)]
            row["interchannel_error_db"] = errors
            row["interchannel_tolerance_db"] = TRIM_DIFFERENCE_TOLERANCE_DB
            if name == "lost-small-trim":
                passed &= all(abs(e) > TRIM_DIFFERENCE_TOLERANCE_DB for e in errors)
            else:
                passed &= all(abs(e) <= TRIM_DIFFERENCE_TOLERANCE_DB for e in errors)
        (evidence / "playback.json").write_text(json.dumps(report, indent=2) + "\n")
        if not passed:
            shutil.copyfile(raw, case_dir / "failed-capture.f32le")
            raise ValueError(f"{name} failed the receiver check; see {evidence / 'playback.json'}")
    (evidence / "pipewire-links.txt").write_text(output("pw-link", "-lo") + "\n")
    characterize_stock_delay(presets, evidence, app_log, raw)


def session(fixtures, evidence):
    os.environ["DBUS_SYSTEM_BUS_ADDRESS"] = os.environ["DBUS_SESSION_BUS_ADDRESS"]
    runtime = Path(os.environ["XDG_RUNTIME_DIR"])
    config = Path(os.environ["XDG_CONFIG_HOME"])
    # The Noble receiver uses WirePlumber 0.4. A virtual output needs no sound card or login seat.
    for group, monitors in (("main", ("alsa", "v4l2", "libcamera")), ("bluetooth", ("bluez", "bluez_midi"))):
        path = config / "wireplumber" / f"{group}.lua.d"
        path.mkdir(parents=True)
        (path / "80-virtual-outputs.lua").write_text("".join(
            f"if {m}_monitor then {m}_monitor.enabled = false end\n" for m in monitors))
    with ExitStack() as cleanup:
        def launch(command, log_name):
            path = evidence / log_name
            log = cleanup.enter_context(path.open("w"))
            process = sp.Popen(command, stdout=log, stderr=sp.STDOUT)
            cleanup.callback(stop, process)
            return path

        launch(["pipewire"], "pipewire.log")
        wait_for("private PipeWire", lambda: (runtime / "pipewire-0").is_socket())
        launch(["wireplumber"], "wireplumber.log")
        launch(["pipewire-pulse"], "pulse.log")
        wait_for("private Pulse server", lambda: (runtime / "pulse/native").is_socket())
        output("pactl", "load-module", "module-null-sink", f"sink_name={SINK}", "rate=48000", "channels=2")
        wait_for("virtual default output", lambda: sp.run(["pactl", "set-default-sink", SINK],
                 capture_output=True, timeout=5).returncode == 0)
        output("gsettings", "set", STREAM, "use-default-output-device", "false")
        output("gsettings", "set", STREAM, "output-device", SINK)
        app_log = launch(["easyeffects", "--gapplication-service"], "easyeffects.log")
        wait_for("EasyEffects output", lambda: "easyeffects_sink" in output("pactl", "list", "short", "sinks"))
        replay(fixtures, evidence, app_log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--session", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.session:
        session(args.fixtures, args.evidence)
        return
    if sys.platform != "linux" or sys.byteorder != "little" or os.geteuid() == 0:
        parser.error("run as an unprivileged user on little-endian Ubuntu 24.04")
    args.evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="roomeq-ee-") as tmp:
        root = Path(tmp)
        env = {**os.environ, "LC_ALL": "C", "NO_AT_BRIDGE": "1", "G_MESSAGES_DEBUG": "easyeffects",
               "GSETTINGS_BACKEND": "dconf", "PIPEWIRE_REMOTE": "pipewire-0", "PIPEWIRE_RUNTIME_DIR": tmp,
               "PULSE_SERVER": f"unix:{tmp}/pulse/native", "XDG_RUNTIME_DIR": tmp}
        for name in ("config", "cache", "data", "state"):
            (root / name).mkdir()
            env[f"XDG_{name.upper()}_HOME"] = str(root / name)
        sp.run(["dbus-run-session", "--", "xvfb-run", "-a", sys.executable, __file__,
                str(args.fixtures.resolve()), str(args.evidence.resolve()), "--session"], env=env, check=True)


if __name__ == "__main__":
    main()
