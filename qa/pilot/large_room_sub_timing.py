"""Test common subwoofer timing on the large 2.1 simulation's three fitting seats."""

import argparse
import array
import cmath
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from src.biquad_reference import transfer
from src.frozen_output_loss import weights


RATE = 48_000
FRAMES = 16_384
INPUT = {"L": 1 << 27, "R": -(1 << 27)}
REFERENCE_DELAY_MS = 18.0
SEATS = ("lp0", "lp1", "lp2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def captured_samples(directory, preset, role):
    audio = (directory / f"{preset}-{role}.s32le").read_bytes()
    if len(audio) != FRAMES * 3 * 4:
        raise ValueError("Expected interleaved 2-in/3-out S32_LE playback")
    pcm = array.array("i", audio)
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm


def measurement_curves(files, low_hz, high_hz):
    curves, hashes = {}, {}
    grid = None
    for (role, seat), path in files.items():
        hashes[path.name] = digest(path)
        with path.open() as stream:
            rows = [row for row in csv.DictReader(stream) if low_hz <= float(row["freq"]) <= high_hz]
        frequencies = [float(row["freq"]) for row in rows]
        if grid is not None and frequencies != grid:
            raise ValueError(f"Frequency grid differs in {path}")
        grid = frequencies
        curves[role, seat] = [cmath.rect(10 ** (float(row["spl"]) / 20),
                                         math.radians(float(row["phase"]))) for row in rows]
    if not grid or sum(40 <= hz <= 160 for hz in grid) < 2:
        raise ValueError("The measurement grid must support the crossover comparison")
    return grid, curves, hashes


def verified_fitting_curves(directory, recorded_hashes, high_hz):
    files = {(role, seat): directory / f"{stem}_{seat}.csv"
             for role, stem in (("L", "left"), ("R", "right"), ("Sub1", "subwoofer")) for seat in SEATS}
    names = {path.name for path in files.values()} | {"config.json", "qa_optimizer_robust_multiseat.json"}
    if names != {path.name for path in directory.iterdir()} or {
        name: digest(directory / name) for name in names
    } != recorded_hashes:
        raise ValueError("Isolated fitting inputs differ from the recorded inventory")
    frequencies, curves, _ = measurement_curves(files, 20, high_hz)
    if frequencies[0] != 20 or frequencies[-1] < high_hz * 0.95:
        raise ValueError("Incomplete fitting band")
    return frequencies, curves


def read_transfers(config, frequencies, directory):
    electrical = {}
    for index, (role, amplitude) in enumerate(INPUT.items()):
        pcm = captured_samples(directory, config.stem, role)
        if any(pcm[1 - index::3]) or any(pcm[-3 * 128:]):
            raise ValueError(f"{config.name} {role} has opposite-main playback or a truncated tail")
        for destination in (index, 2):
            samples = pcm[destination::3]
            if not any(samples):
                raise ValueError(f"{config.name} {role} has a silent intended output {destination}")
            electrical[role, "main" if destination == index else "sub"] = [
                transfer(samples, hz, RATE) / amplitude for hz in frequencies
            ]
    return electrical


def render_transfers(config, backend, frequencies, directory):
    for index, (role, amplitude) in enumerate(INPUT.items()):
        stimulus = bytearray(FRAMES * 2 * 4)
        struct.pack_into("<i", stimulus, index * 4, amplitude)
        audio = subprocess.run([backend, config.name], cwd=directory, input=stimulus,
                               stdout=subprocess.PIPE, check=True, timeout=60).stdout
        (directory / f"{config.stem}-{role}.s32le").write_bytes(audio)
    return read_transfers(config, frequencies, directory)


def sub_rotation(hz, delay_ms, inverted):
    return cmath.rect(1, -math.tau * hz * (delay_ms - REFERENCE_DELAY_MS) / 1000) * (-1 if inverted else 1)


def sum_at_seats(electrical, curves, frequencies, delay_ms, inverted, seats=SEATS):
    combined, deficits = {}, {}
    for seat in seats:
        for role in INPUT:
            key = f"{role}/{seat}"
            levels, cancellation = [], []
            for i, hz in enumerate(frequencies):
                main = electrical[role, "main"][i] * curves[role, seat][i]
                sub = electrical[role, "sub"][i] * curves["Sub1", seat][i] * sub_rotation(hz, delay_ms, inverted)
                levels.append(main + sub)
                if 40 <= hz <= 160:
                    deficit = 20 * math.log10(max(abs(main), abs(sub)) / abs(main + sub))
                    cancellation.append((max(0, deficit), hz))
            combined[key] = levels
            deficit, hz = max(cancellation, key=lambda pair: pair[0])
            deficits[key] = {"db": deficit, "hz": hz}
        combined[f"L+R/{seat}"] = [a + b for a, b in zip(combined[f"L/{seat}"], combined[f"R/{seat}"])]
    return combined, deficits


def compare(combined, deficits, baseline, reference_deficits, band_weights):
    losses = {}
    for key, response in combined.items():
        drops = [max(0, 20 * math.log10(abs(a) / abs(b))) for a, b in zip(baseline[key], response)]
        losses[key] = math.sqrt(sum(w * d**2 for w, d in zip(band_weights, drops)))
    worst_db = max(x["db"] for x in deficits.values())
    reference_worst = max(x["db"] for x in reference_deficits.values())
    protected = all(x["db"] <= 3.05 or reference_deficits[k]["db"] - x["db"] > 0.05
                    for k, x in deficits.items())
    return {"cancellation": deficits, "fixed_source_loss_db": losses, "worst_cancellation_db": worst_db,
            "worst_loss_db": max(losses.values()), "protected_cancellation": protected,
            "eligible": protected and max(losses.values()) <= 3 and reference_worst - worst_db > 0.05}


def study(electrical, curves, frequencies):
    baseline, reference_deficits = sum_at_seats(electrical, curves, frequencies, REFERENCE_DELAY_MS, False)
    band_weights = weights(frequencies)
    trials = []
    for half_ms in range(49):
        for inverted in (False, True):
            delay_ms = half_ms / 2
            combined, deficits = sum_at_seats(electrical, curves, frequencies, delay_ms, inverted)
            trials.append({"delay_ms": delay_ms, "inverted": inverted,
                           **compare(combined, deficits, baseline, reference_deficits, band_weights)})
    ranked = sorted(trials, key=lambda t: (t["worst_cancellation_db"], t["worst_loss_db"],
                                          abs(t["delay_ms"] - REFERENCE_DELAY_MS), t["inverted"], t["delay_ms"]))
    return reference_deficits, trials, next((t for t in ranked if t["eligible"]), ranked[0])


def replay_setting(stock, backend, frequencies, electrical, trial, directory):
    # The released 2.1 preset realizes the common integer delay after its sub mixer.
    config = stock.read_text()
    delay = "  post_Sub1_delay:\n    type: Delay\n    parameters:\n      delay: 864\n      unit: samples"
    gain = "  post_Sub1_gain:\n    type: Gain\n    parameters:\n      gain: 6\n"
    if config.count(delay) != 1 or config.count(gain) != 1:
        raise ValueError("Expected one 18 ms physical-sub delay and its 6 dB gain in the reference")
    samples = round(trial["delay_ms"] * RATE / 1000)
    config = config.replace(delay, delay.replace("delay: 864", f"delay: {samples}"))
    if trial["inverted"]:
        config = config.replace(gain, gain + "      inverted: true\n")
    selected = directory / "tested.yaml"
    selected.write_text(config)
    actual = render_transfers(selected, backend, frequencies, directory)
    db_error = degree_error = 0
    for (role, branch), values in actual.items():
        for i, hz in enumerate(frequencies):
            expected = electrical[role, branch][i]
            if branch == "sub":
                expected *= sub_rotation(hz, trial["delay_ms"], trial["inverted"])
            ratio = values[i] / expected
            db_error = max(db_error, abs(20 * math.log10(abs(ratio))))
            degree_error = max(degree_error, abs(math.degrees(cmath.phase(ratio))))
    if db_error > 0.01 or degree_error > 0.1:
        raise ValueError(f"Stock playback missed the timing prediction by {db_error} dB, {degree_error} degrees")
    shift = samples - round(REFERENCE_DELAY_MS * RATE / 1000)
    sign = -1 if trial["inverted"] else 1
    return {"magnitude_error_db": db_error, "phase_error_degrees": degree_error,
            **check_sample_shift(directory, stock.stem, selected.stem, shift, sign)}


def check_sample_shift(directory, reference, candidate, shift, sign):
    sample_error = 0
    for role in INPUT:
        before = captured_samples(directory, reference, role)
        after = captured_samples(directory, candidate, role)
        if before[::3] != after[::3] or before[1::3] != after[1::3]:
            raise ValueError("Changing the physical sub delay altered a main output")
        for frame, actual_sample in enumerate(after[2::3]):
            source = frame - shift
            expected = sign * before[source * 3 + 2] if 0 <= source < FRAMES else 0
            sample_error = max(sample_error, abs(actual_sample - expected))
    if sample_error > 1:
        raise ValueError(f"The physical sub output differs from the signed time shift by {sample_error} counts")
    return {"max_error_pcm32": sample_error, "samples_checked": FRAMES * 3 * len(INPUT)}


def capture_digests(directory):
    return {p.name: digest(p) for p in sorted(directory.iterdir()) if p.suffix in (".yaml", ".s32le")}


def check_reserved(manifest, directory):
    scenario = next(s for s in json.loads(manifest.read_bytes())["scenarios"] if s["id"] == "fem_large_multiseat_21")
    rows = scenario["held_out"]
    files = {(row["channel"], row["seat_id"]): manifest.parent / row["path"] for row in rows}
    seats = sorted({seat for _, seat in files})
    roles = ("L", "R", "Sub1")
    if (len(rows) != 6 or len(seats) != 2 or set(files) != {(r, s) for r in roles for s in seats}
            or any(row["evidence_class"] != "fem_generated" for row in rows)):
        raise ValueError("Expected two complete simulated evaluation positions")
    selection = directory / "results.json"
    training = json.loads(selection.read_bytes())
    if not training["replayed_trial"]["eligible"]:
        print("No protected training challenger qualified for reserved scoring.")
        return
    if capture_digests(directory) != training["receiver_files_sha256"]:
        raise ValueError("The saved receiver files differ from the selected training trial")
    result = {"training_result_sha256": digest(selection), "manifest_sha256": digest(manifest),
              "receiver_files_sha256": training["receiver_files_sha256"]}
    for label, (low, high) in (("registered", scenario["evaluation_band_hz"]), ("sensitivity", (20, 200))):
        grid, curves, hashes = measurement_curves(files, max(20, low), min(200, high))
        if set(hashes.values()) & set(training["fitting_sha256"].values()):
            raise ValueError("A reserved response has the same bytes as a fitting response")
        baseline, reference = sum_at_seats(read_transfers(directory / "structural.yaml", grid, directory),
                                           curves, grid, REFERENCE_DELAY_MS, False, seats)
        actual, deficits = sum_at_seats(read_transfers(directory / "tested.yaml", grid, directory),
                                        curves, grid, REFERENCE_DELAY_MS, False, seats)
        result[label] = {"frequency_bins_hz": grid, "reserved_sha256": hashes, "reference_cancellation": reference,
                         **compare(actual, deficits, baseline, reference, weights(grid))}
    (directory / "reserved.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="native structural preset from seed 424283")
    parser.add_argument("fitting_data", type=Path, help="directory with the nine original source/position CSVs")
    parser.add_argument("output", type=Path, help="new directory for captured PCM, exported presets and all 98 trials")
    parser.add_argument("--roomeq", default="roomeq")
    parser.add_argument("--camilladsp", default="camilladsp")
    parser.add_argument("--reserved-manifest", type=Path,
                        help="score two derived positions after writing the selected trial and capturing its playback")
    args = parser.parse_args()
    receiver = shutil.which(args.camilladsp)
    if receiver is None:
        parser.error(f"CamillaDSP executable not found: {args.camilladsp}")
    receiver = Path(receiver).resolve()
    args.output.mkdir(parents=True)
    stock = args.output / "structural.yaml"
    subprocess.run([args.roomeq, "--convert", args.graph, "--sample-rate", str(RATE), "--export-format",
                    "camilladsp", "--export-path", stock], check=True, timeout=60)
    files = {(role, seat): args.fitting_data / f"{stem}_{seat}.csv"
             for role, stem in (("L", "left"), ("R", "right"), ("Sub1", "subwoofer")) for seat in SEATS}
    frequencies, curves, hashes = measurement_curves(files, 20, 200)
    if frequencies[0] != 20 or frequencies[-1] < 190:
        raise ValueError("The fitting inputs must cover the registered bass band")
    electrical = render_transfers(stock, receiver, frequencies, args.output)
    deficits, trials, selected = study(electrical, curves, frequencies)
    replay = replay_setting(stock, receiver, frequencies, electrical, selected, args.output)
    result = {"reference_sha256": digest(args.graph), "fitting_sha256": hashes,
              "backend": subprocess.check_output([receiver, "--version"], text=True).strip(),
              "frequency_bins_hz": frequencies, "reference_cancellation": deficits, "trials": trials,
              "eligible_count": sum(t["eligible"] for t in trials), "replayed_trial": selected,
              "stock_receiver_verification": replay, "receiver_files_sha256": capture_digests(args.output)}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['eligible_count']}/{len(trials)} eligible. Replayed {selected['delay_ms']} ms, "
          f"inverted={selected['inverted']}, worst cancellation {selected['worst_cancellation_db']:.3f} dB")
    if args.reserved_manifest:
        check_reserved(args.reserved_manifest, args.output)


if __name__ == "__main__":
    main()
