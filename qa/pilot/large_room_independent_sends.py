"""Replay a fixed-timing, constant-sum L/R send sweep on the large-room fitting seats."""

import argparse
import cmath
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time

import large_room_configured_sub as study
import large_room_sub_timing as timing


def send_preset(source, left, right):
    # Edit only the checked configured export's two redirected route entries.
    old = "gain: -6.020599913279624"
    for destination, channel, gain in ((1, 0, left), (3, 1, right)):
        lead = (f"    - dest: {destination}\n      mute: false\n      sources:\n"
                f"      - channel: {channel}\n        ")
        if source.count(lead + old) != 1:
            raise ValueError("Configured redirect matrix differs from the registered fixture")
        if gain != 0.5:
            source = source.replace(lead + old, lead + f"gain: {20 * math.log10(gain):.17g}")
    return source


def verify_pcm(directory, preset, receiver, reference, left, right):
    # The configured impulse for R has negative polarity. Normalize by each
    # excitation's actual sign before superposing the two reference captures.
    peaks = {}
    for name, (l_sign, r_sign) in {"L": (1, 0), "R": (0, -1),
                                   "mono": (1, 1), "opposed": (1, -1)}.items():
        if name in timing.INPUT:
            pcm = timing.captured_samples(directory, preset.stem, name)
        else:
            signal = bytearray(timing.FRAMES * 8)
            struct.pack_into("<ii", signal, 0, l_sign * timing.INPUT["L"], r_sign * timing.INPUT["L"])
            recorded = subprocess.run([receiver, preset.name], cwd=directory, input=signal,
                                      capture_output=True, check=True, timeout=60)
            (directory / f"{preset.stem}-{name}.s32le").write_bytes(recorded.stdout)
            pcm = timing.captured_samples(directory, preset.stem, name)
        error = 0
        for i, (actual, l_sample, r_sample) in enumerate(zip(pcm, *reference, strict=True)):
            l_weight, r_weight = (2 * left, 2 * right) if i % 3 == 2 else (1, 1)
            expected = l_sign * l_sample * l_weight - r_sign * r_sample * r_weight
            error = max(error, abs(actual - expected))
        # Two independently rounded reference impulses and the rounded output.
        if error > 3:
            raise ValueError(f"{preset.stem}/{name}: {error} counts differ from the expected routing")
        peaks[name] = error
    return peaks


def matched_timing(session, captures, destination):
    frequencies, curves = study.controls(session)
    receipt = json.loads((captures / "send-screen.json").read_bytes())
    if (receipt["controls_sha256"] != timing.digest(session / "controls.json")
            or receipt["receiver_files_sha256"] != timing.capture_digests(captures)):
        raise ValueError("Fitting files or receiver captures changed")
    configured, published = [timing.read_transfers(captures / f"{name}.yaml", frequencies, captures)
                             for name in ("configured", "published")]
    scores = study.reference_scores(configured, published, curves, frequencies)
    destination.mkdir()
    summary = {}
    for arm in ("common_gain", "independent_sends"):
        started = time.monotonic()
        trials = []
        for half_ms in range(49):
            samples = 24 * half_ms
            phase = [cmath.rect(1, -math.tau * hz * samples / timing.RATE) for hz in frequencies]
            rotated = {k: [v * z for v, z in zip(series, phase, strict=True)]
                       for k, series in configured.items() if k[1] == "sub"}
            for tick in range(-6, 7):
                left, right = ((0.5 + tick / 16, 0.5 - tick / 16) if arm == "independent_sends"
                               else (0.5 * 10 ** (tick / 20),) * 2)
                for inverted in (False, True):
                    gains = {"L": 2 * left, "R": 2 * right}
                    electrical = {**configured, **{k: [v * gains[k[0]] * (-1 if inverted else 1)
                                                       for v in series] for k, series in rotated.items()}}
                    metrics = study.measure(*study.responses(electrical, curves, frequencies), *scores)
                    trials.append({"index": len(trials), "tick": tick, "delay_samples": samples,
                                   "inverted": inverted, "left": left, "right": right, **metrics})
        elapsed = time.monotonic() - started
        eligible = [r["index"] for r in trials if r["eligible"]]
        if arm == "independent_sends":
            for row, played in zip(trials[:26:2], receipt["trials"], strict=True):
                if (row["left"] != played["left"] or row["eligible"] != played["eligible"]
                        or abs(row["worst_cancellation_db"] - played["worst_cancellation_db"]) > 0.01
                        or abs(row["worst_loss_db"] - played["worst_loss_db"]) > 0.01):
                    raise ValueError("Fixed-timing prediction differs from measured transfer")
        study.write_json(destination / f"{arm}.json", trials)
        summary[arm] = {"proposals": len(trials), "eligible_indices": eligible, "elapsed_seconds": elapsed,
                        "trials_sha256": timing.digest(destination / f"{arm}.json")}
    summary["send_screen_sha256"] = timing.digest(captures / "send-screen.json")
    study.write_json(destination / "matched.json", summary)
    return summary


def run(session, destination, receiver):
    frequencies, curves = study.controls(session)
    destination.mkdir()
    configured, published = [study.capture(session / f"{name}.yaml", receiver, frequencies, destination)
                             for name in ("configured", "published")]
    reference = [timing.captured_samples(destination, "configured", role) for role in timing.INPUT]
    scores = study.reference_scores(configured, published, curves, frequencies)
    source = (session / "configured.yaml").read_text()
    rows = []
    for tick in range(-6, 7):
        left, right = 0.5 + tick / 16, 0.5 - tick / 16
        preset = destination / f"send-{tick:+d}.yaml"
        preset.write_text(send_preset(source, left, right))
        played = timing.render_transfers(preset, receiver, frequencies, destination)
        error = verify_pcm(destination, preset, receiver, reference, left, right)
        metrics = study.measure(*study.responses(played, curves, frequencies), *scores)
        if tick == 0 and (preset.read_bytes() != (session / "configured.yaml").read_bytes()
                          or any(error[k] for k in timing.INPUT)):
            raise ValueError("Zero redistribution changed the configured preset or its single-input samples")
        rows.append({"left": left, "right": right, "preset_sha256": timing.digest(preset),
                     "max_pcm_error_counts": error, **metrics})
    report = {"controls_sha256": timing.digest(session / "controls.json"),
              "receiver": subprocess.check_output([receiver, "--version"], text=True).strip(),
              "sample_rate_hz": timing.RATE, "stage": "configured_fitting_screen",
              "receiver_files_sha256": timing.capture_digests(destination), "trials": rows}
    study.write_json(destination / "send-screen.json", report)
    print(f"{sum(row['eligible'] for row in rows)} of {len(rows)} passed the fitting screen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--camilladsp", default="camilladsp")
    parser.add_argument("--timing-from", type=Path, help="compare timing grids from verified fixed-send captures")
    args = parser.parse_args()
    if args.timing_from:
        matched_timing(args.session, args.timing_from, args.destination)
    else:
        backend = shutil.which(args.camilladsp)
        if backend is None:
            parser.error("CamillaDSP executable unavailable")
        run(args.session, args.destination, backend)
