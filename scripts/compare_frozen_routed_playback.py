"""Compare two frozen routed presets through the same stock CamillaDSP receiver."""

import argparse
import array
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from src.frozen_output_loss import read_bound_graph


FRAMES = 65_536


def load_preset(report, case, variant):
    matches = [s for s in json.loads(report.read_bytes())["scenarios"] if s["id"] == case]
    if len(matches) != 1:
        raise ValueError(f"Expected one {case} scenario in {report}")
    scenario = matches[0]
    arm = scenario if variant == "current" else scenario.get("candidate")
    if not arm:
        raise ValueError(f"{case} has no {variant} in {report}")
    receipt = arm["frozen_graph"]
    path, raw = read_bound_graph(receipt, report.parent)
    routing = (json.loads(raw).get("metadata") or {}).get("bass_management") or {}
    graph = routing.get("routing_graph")
    if not graph or not graph.get("input_channels") or not graph.get("output_channels"):
        raise ValueError("This comparison needs explicit routed input and output order")
    rate = scenario["sample_rate_hz"]
    if rate <= 0 or not float(rate).is_integer():
        raise ValueError("Expected a positive integer sample rate")
    return path, receipt, (int(rate), graph["input_channels"], graph["output_channels"])


def capture(graph, graph_sha256, layout, directory, roomeq, receiver):
    rate, inputs, outputs = layout
    directory.mkdir()
    config = directory / "preset.yaml"
    command = [roomeq, "--convert", graph, "--sample-rate", str(rate), "--export-format", "camilladsp",
               "--export-path", config]
    for attempt in range(5):
        conversion = subprocess.run(command, capture_output=True, text=True, timeout=90)
        if conversion.returncode == 0:
            break
        if "already being read, recovered, or published" not in conversion.stderr or attempt == 4:
            raise ValueError(f"Converting {graph} failed: {conversion.stderr.strip()}")
        time.sleep(0.1 * 2**attempt)
    if hashlib.sha256(graph.read_bytes()).hexdigest() != graph_sha256:
        raise ValueError(f"The bound graph changed during conversion: {graph}")
    return capture_impulses(config, inputs, outputs, receiver)


def capture_impulses(config, inputs, outputs, receiver):
    directory = config.parent
    receipts = []
    for index, name in enumerate(inputs):
        stimulus = bytearray(FRAMES * len(inputs) * 4)
        struct.pack_into("<i", stimulus, index * 4, (1 if index % 2 == 0 else -1) * (1 << 26))
        samples = subprocess.run([receiver, config.name], cwd=directory, input=stimulus,
                                 stdout=subprocess.PIPE, check=True, timeout=90).stdout
        if len(samples) != FRAMES * len(outputs) * 4:
            raise ValueError(f"{name} returned an unexpected number of PCM frames")
        if not any(samples) or any(samples[-128 * len(outputs) * 4:]):
            raise ValueError(f"{name} was silent or the impulse response outlasted the capture")
        pcm = directory / f"input-{index}.s32le"
        pcm.write_bytes(samples)
        receipts.append({"input": name, "pcm_file": pcm.name, "sha256": hashlib.sha256(samples).hexdigest()})
    return {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(), "captures": receipts}


def compare_outputs(left, right, outputs):
    def read_pcm(path):
        samples = array.array("i", path.read_bytes())
        if sys.byteorder != "little":
            samples.byteswap()
        return samples

    a, b = read_pcm(left), read_pcm(right)
    if len(a) != len(b) or len(a) != FRAMES * len(outputs):
        raise ValueError("The receiver captures do not cover the same complete window")
    comparison = {}
    for index, name in enumerate(outputs):
        differences = [abs(x - y) for x, y in zip(a[index::len(outputs)], b[index::len(outputs)])]
        comparison[name] = {"different_samples": sum(x != 0 for x in differences), "max_error_pcm32": max(differences)}
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="first acoustic JSON report")
    parser.add_argument("trial", type=Path, help="second acoustic JSON report")
    parser.add_argument("case", help="same routed scenario ID in both reports")
    parser.add_argument("output", type=Path, help="new directory for presets, PCM and sample comparisons")
    parser.add_argument("--reference-variant", choices=("current", "candidate"), default="current")
    parser.add_argument("--trial-variant", choices=("current", "candidate"), default="current")
    parser.add_argument("--roomeq", default="roomeq")
    parser.add_argument("--camilladsp", default="camilladsp")
    args = parser.parse_args()
    receiver = shutil.which(args.camilladsp)
    if receiver is None:
        parser.error(f"CamillaDSP executable not found: {args.camilladsp}")
    receiver = Path(receiver).resolve()
    reference = load_preset(args.reference, args.case, args.reference_variant)
    trial = load_preset(args.trial, args.case, args.trial_variant)
    layout = reference[2]
    if layout != trial[2]:
        raise ValueError("The routed input order, physical output order or sample rate changed")
    rate, inputs, outputs = layout
    args.output.mkdir(parents=True)
    result = {"case": args.case, "rate_hz": rate, "inputs": inputs, "outputs": outputs, "frames_per_input": FRAMES,
              "receiver": subprocess.check_output([receiver, "--version"], text=True).strip()}
    for name, (path, receipt, _), variant in (("reference", reference, args.reference_variant),
                                              ("trial", trial, args.trial_variant)):
        result[name] = {"variant": variant, "reported_dsp_sha256": receipt["dsp_sha256"],
                        "reported_dsp_identity_version": receipt.get("dsp_identity_version", 1),
                        "bundle_sha256": receipt["bundle_json_sha256"],
                        **capture(path, receipt["bundle_json_sha256"], layout,
                                  args.output / name, args.roomeq, receiver)}
    checks = {}
    for index, name in enumerate(inputs):
        member = f"input-{index}.s32le"
        checks[name] = compare_outputs(args.output / "reference" / member, args.output / "trial" / member, outputs)
    result["per_input"] = checks
    different = sum(row["different_samples"] for by_output in checks.values() for row in by_output.values())
    result["different_samples"] = different
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{different} differing samples across {FRAMES * len(inputs) * len(outputs)} PCM32 comparisons")
    return int(different != 0)


if __name__ == "__main__":
    sys.exit(main())
