#!/usr/bin/env python3
"""Replay measured stereo presets from a frozen acoustic report through CamillaDSP.

The frozen report determines the qualified rate (48 kHz for the current
corpus); --rate selects the replay rate for reports frozen at other rates.
"""

import argparse
import array
import cmath
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from src.biquad_reference import transfer
from src.frozen_output_loss import read_bound_graph


RATE = 48_000
FRAMES = 65_536
BASE_PROBES = (31.25, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000, 20000, 22080)


def probes_for_rate(rate):
    probes = [hz for hz in BASE_PROBES if hz <= 0.46 * rate]
    if rate > 48_000:
        probes += [0.23 * rate, 0.4554 * rate]
    return tuple(sorted(set(probes)))


PROBES = probes_for_rate(RATE)
MAGNITUDE_LIMIT_DB = 0.01  # published CamillaDSP delay-kernel budget through 0.46 of the rate
PHASE_LIMIT_DEG = 0.1  # electrical replay budget at these twelve frequencies


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, timeout=60, **kwargs)
    if result.returncode:
        raise ValueError(f"{command[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def native_response(channel, hz, padding):
    angle = -2 * math.pi * hz / RATE
    z = cmath.exp(1j * angle)
    delay = channel["delay_ms"] * RATE / 1000
    response = 10 ** (channel["preamp_gain_db"] / 20) * cmath.exp(1j * angle * (padding + delay))
    for c in channel["sections"]:
        response *= (c["b0"] + c["b1"] * z + c["b2"] * z*z) / (1 + c["a1"] * z + c["a2"] * z*z)
    return response


def play(preset, backend, index, amplitude, directory):
    stimulus = bytearray(FRAMES * 8)
    struct.pack_into("<i", stimulus, 4 * index, amplitude)
    raw = run([backend, preset.name], cwd=directory, input=stimulus)
    if len(raw) != len(stimulus):
        raise ValueError(f"{preset}: expected {FRAMES} stereo S32_LE frames")
    (directory / ("left.s32le", "right.s32le")[index]).write_bytes(raw)
    samples = array.array("i", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples[index::2], max(map(abs, samples[1-index::2]))


def replay(native_path, roomeq, backend, directory):
    preset = directory / "preset.yaml"
    reference = directory / "native.json"
    for fmt, dest in [("camilladsp", preset), ("coefficients", reference)]:
        run([roomeq, "--convert", native_path, "--sample-rate", str(RATE), "--export-format", fmt, "--export-path", dest])
    marker = "# roomeq_delay_realization: "
    reports = [json.loads(line[len(marker):]) for line in preset.read_text().splitlines() if line.startswith(marker)]
    if len(reports) != 1 or reports[0]["sample_rate_hz"] != RATE or reports[0]["usable_band_upper_hz"] < max(PROBES):
        raise ValueError(f"{preset}: missing or inconsistent delay realization")
    padding = reports[0]["common_padding_samples"]
    payload = json.loads(reference.read_bytes())
    channels = {c["channel"]: c for c in payload["channels"]}
    if payload["sample_rate_hz"] != RATE or len(payload["channels"]) != 2 or set(channels) != {"L", "R"}:
        raise ValueError(f"{reference}: expected a {RATE} Hz named stereo reference")

    readings = []
    for index, (speaker, amplitude) in enumerate([("L", 1 << 26), ("R", -(1 << 26))]):
        channel = channels[speaker]
        samples, leakage = play(preset, backend, index, amplitude, directory)
        delay = channel["delay_ms"] * RATE / 1000
        for hz in PROBES:
            expected = native_response(channel, hz, padding)
            ratio = transfer(samples, hz, RATE) / (amplitude * expected)
            angle = -2 * math.pi * hz / RATE
            # Ask how the same capture would compare against a rounded or unpadded clock.
            rounded = ratio * cmath.exp(1j * angle * (delay - round(delay)))
            unpadded = ratio * cmath.exp(1j * angle * padding)
            readings.append({"speaker": speaker, "frequency_hz": hz, "opposite_output_peak_pcm32": leakage,
                             "magnitude_error_db": 20 * math.log10(abs(ratio)),
                             "phase_error_deg": math.degrees(cmath.phase(ratio)),
                             "rounded_delay_control_deg": math.degrees(cmath.phase(rounded)),
                             "omitted_padding_control_deg": math.degrees(cmath.phase(unpadded))})
    return {"latency": reports[0], "readings": readings}


def measured_stereo(entry):
    return (entry["provenance"], entry["topology"]) == ("real_measurement", "stereo_2_0")


def validate_inventory(nightly, manifest):
    if nightly["tier"] != "nightly" or hashlib.sha256(manifest).hexdigest() != nightly["manifest_input"]["sha256"]:
        raise ValueError("supply the frozen nightly report and its matching acoustic manifest")
    expected = {(s["id"], variant) for s in json.loads(manifest)["scenarios"] if measured_stereo(s)
                for variant in (["baseline", "candidate"] if s.get("candidate_override_config") else ["baseline"])}
    inventory = [(s["id"], variant) for s in nightly["scenarios"] if measured_stereo(s)
                 for variant in (["baseline", "candidate"] if s.get("candidate") else ["baseline"])]
    if set(inventory) != expected or len(inventory) != len(expected):
        raise ValueError(f"incomplete or repeated measured stereo presets, expected {sorted(expected)}, found {sorted(inventory)}")


def check(report_path, manifest_path, roomeq, backend, directory):
    nightly = json.loads(report_path.read_bytes())
    validate_inventory(nightly, manifest_path.read_bytes())
    results = {"receiver": run([backend, "--version"]).decode().strip(), "manifest_sha256": nightly["manifest_input"]["sha256"],
               "sample_rate_hz": RATE,
               "magnitude_limit_db": MAGNITUDE_LIMIT_DB, "phase_limit_deg": PHASE_LIMIT_DEG, "cases": [], "skipped": []}
    receipt_file = directory / "results.json"
    failures = []
    for scenario in nightly["scenarios"]:
        if not measured_stereo(scenario):
            continue
        if scenario["sample_rate_hz"] != RATE:
            raise ValueError(f"{scenario['id']}: scenario is frozen at {scenario['sample_rate_hz']} Hz, replay requested {RATE} Hz")
        variants = [("baseline", scenario)]
        if scenario.get("candidate"):
            variants.append(("candidate", scenario["candidate"]))
        for variant, entry in variants:
            receipt = entry["frozen_graph"]
            source, graph_bytes = read_bound_graph(receipt, report_path.parent)
            delays = [sum(p["parameters"]["delay_ms"] for p in chain["plugins"] if p["plugin_type"] == "delay") * RATE / 1000
                      for chain in json.loads(graph_bytes)["channels"].values()]
            label = f"{scenario['id']}/{variant}"
            if all(abs(d - round(d)) <= 1e-9 for d in delays):
                results["skipped"].append({"case": label, "reason": "no fractional channel delay"})
                continue
            case = directory / f"case-{len(results['cases'])+1}"
            case.mkdir()
            row = {"case": label, "directory": case.name, "source_path": receipt["bundle_path"],
                   "source_sha256": receipt["bundle_json_sha256"]}
            results["cases"].append(row)
            try:
                row.update(replay(source, roomeq, backend, case))
            except (OSError, ValueError, KeyError, ArithmeticError, subprocess.SubprocessError) as exc:
                row["error"] = str(exc)
                receipt_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
                raise ValueError(f"{label}: {exc}") from exc
            for r in row["readings"]:
                if (abs(r["magnitude_error_db"]) > MAGNITUDE_LIMIT_DB or abs(r["phase_error_deg"]) > PHASE_LIMIT_DEG
                        or r["opposite_output_peak_pcm32"] > 2):
                    failures.append({"case": label, **r})
    results["failures"] = failures
    receipt_file.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    readings = [r for case in results["cases"] for r in case["readings"]]
    if not readings:
        raise ValueError("no measured stereo preset exercised fractional delay")
    if failures:
        raise ValueError(f"{len(failures)} speaker/frequency comparisons failed; first mismatch: {failures[0]}")
    for key in ("rounded_delay_control_deg", "omitted_padding_control_deg"):
        if all(abs(r[key]) <= PHASE_LIMIT_DEG for r in readings):
            raise ValueError(f"the captures did not distinguish {key}")
    print(f"{len(results['cases'])} frozen presets, {len(readings)} phase and magnitude comparisons passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] /
                        "data_tests/roomeq/acoustic_corpus/manifest.json")
    parser.add_argument("--roomeq", type=Path, required=True)
    parser.add_argument("--camilladsp", default="camilladsp")
    parser.add_argument("--rate", type=int, default=RATE,
                        help="replay sample rate; must match the frozen report rate")
    parser.add_argument("--output", type=Path, default=Path("target/qa/camilladsp-stereo-delays"))
    args = parser.parse_args()
    RATE = args.rate
    PROBES = probes_for_rate(RATE)
    backend = shutil.which(args.camilladsp)
    if backend is None:
        parser.error(f"CamillaDSP executable unavailable: {args.camilladsp}")
    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=args.output.resolve(), prefix="run-"))
    print(f"Stereo delay evidence in {output}", flush=True)
    check(args.report.resolve(), args.manifest, args.roomeq.resolve(), str(Path(backend).resolve()), output)
