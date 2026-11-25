"""Screen common sub gain and delay against the configured large-room fitting responses."""

import argparse
import cmath
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

import large_room_sub_timing as timing


def write_json(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def controls(run):
    record = json.loads((run / "controls.json").read_bytes())
    if (record["scenario"], record["sample_rate_hz"], record["seed"]) != ("fem_large_multiseat_21", 48_000, 424283):
        raise ValueError("Unexpected fitting session")
    for name in ("configured", "published"):
        if timing.digest(run / f"{name}.yaml") != record[name]["yaml_sha256"]:
            raise ValueError(f"{name} receiver preset differs from the native control")
    return timing.verified_fitting_curves(run / "inputs", record["fitting_inputs_sha256"], 500)


def capture(path, receiver, frequencies, destination):
    preset = destination / path.name
    shutil.copyfile(path, preset)
    return timing.render_transfers(preset, receiver, frequencies, destination)


def responses(electrical, curves, frequencies):
    # The supplied transfer already includes all of its sub gain, delay and polarity.
    return timing.sum_at_seats(electrical, curves, frequencies, timing.REFERENCE_DELAY_MS, False)


def band(frequencies, low, high):
    indices = [i for i, hz in enumerate(frequencies) if low <= hz <= high]
    return indices, timing.weights([frequencies[i] for i in indices])


def bass_response(combined, indices):
    return {seat: [values[i] for i in indices] for seat, values in combined.items()}


def flat_errors(combined, indices, weights, anchors=None):
    levels = {k: [20 * math.log10(abs(values[i])) for i in indices]
              for k, values in combined.items() if not k.startswith("L+R/")}
    if anchors is None:
        anchors = {k: sum(w * db for w, db in zip(weights, values)) for k, values in levels.items()}
    errors = {k: math.sqrt(sum(w * (db - anchors[k])**2 for w, db in zip(weights, values)))
              for k, values in levels.items()}
    return anchors, errors


def measure(combined, deficits, references, bass_band, fit_band):
    bass_indices, bass_weights = bass_band
    sub_band = bass_response(combined, bass_indices)
    configured = timing.compare(sub_band, deficits, references["configured_bass"],
                                references["configured_deficits"], bass_weights)
    published = timing.compare(sub_band, deficits, references["published_bass"],
                               references["published_deficits"], bass_weights)
    _, errors = flat_errors(combined, *fit_band, references["anchors"])
    improvement = {k: references["errors"][k] - v for k, v in errors.items()}
    return {**configured, "loss_vs_published_db": published["fixed_source_loss_db"],
            "flat_improvement_db": improvement, "worst_flat_improvement_db": min(improvement.values()),
            "mean_flat_improvement_db": sum(improvement.values()) / len(improvement)}


def reference_scores(configured, published, curves, frequencies):
    bass_band, fit_band = band(frequencies, 20, 200), band(frequencies, 60, 500)
    base, configured_deficits = responses(configured, curves, frequencies)
    stock, published_deficits = responses(published, curves, frequencies)
    anchors, errors = flat_errors(base, *fit_band)
    reference = {"configured_bass": bass_response(base, bass_band[0]), "configured_deficits": configured_deficits,
                 "published_bass": bass_response(stock, bass_band[0]), "published_deficits": published_deficits,
                 "anchors": anchors, "errors": errors}
    return reference, bass_band, fit_band


def send_gains(tick, independent):
    """Per-input sub gains for one screen tick.

    Independent sends redistribute a constant total (0.5 + tick/16 and
    0.5 - tick/16 realized); tick 0 is the configured equal send and
    negating the tick swaps the sides.
    """
    if independent:
        return {"L": 1 + tick / 8, "R": 1 - tick / 8}
    return dict.fromkeys(timing.INPUT, 10**(tick / 20))


def rank_trials(trials):
    """Eligible trials in selection order; ties keep the smaller |tick|,
    so a symmetric case with no asymmetric benefit retains equal sends."""
    return sorted((t for t in trials if t["eligible"]), key=lambda t: (
        -t["worst_flat_improvement_db"], -t["mean_flat_improvement_db"], t["worst_cancellation_db"],
        t["worst_loss_db"], abs(t.get("send_tick", t["gain_db"])), t["delay_samples"], t["inverted"], t["index"]))


def fit(run, receiver, independent=False):
    frequencies, curves = controls(run)
    destination = run / "training-playback"
    destination.mkdir()
    configured, published = [capture(run / f"{name}.yaml", receiver, frequencies, destination)
                             for name in ("configured", "published")]
    ref = reference_scores(configured, published, curves, frequencies)
    trials = []
    for half_ms in range(49):
        samples = 24 * half_ms
        rotation = [cmath.rect(1, -math.tau * hz * samples / timing.RATE) for hz in frequencies]
        delayed = {k: [v * rot for v, rot in zip(values, rotation)]
                   for k, values in configured.items() if k[1] == "sub"}
        for tick in range(-6, 7):
            for inverted in (False, True):
                setting = {"gain_db": 0, "send_tick": tick} if independent else {"gain_db": tick}
                sign = -1 if inverted else 1
                gains = send_gains(tick, independent)
                electrical = {**configured, **{k: [sign * gains[k[0]] * v for v in series]
                                               for k, series in delayed.items()}}
                metrics = measure(*responses(electrical, curves, frequencies), *ref)
                trials.append({"index": len(trials), **setting, "delay_samples": samples,
                               "inverted": inverted, **metrics})
    ranked = rank_trials(trials)
    configured_score = measure(*responses(configured, curves, frequencies), *ref)
    published_score = measure(*responses(published, curves, frequencies), *ref)
    result = {"controls_sha256": timing.digest(run / "controls.json"),
              "receiver": subprocess.check_output([receiver, "--version"], text=True).strip(),
              "receiver_files_sha256": timing.capture_digests(destination), "frequency_bins_hz": frequencies,
              "flat_target_levels_db": ref[0]["anchors"], "configured": configured_score, "published": published_score,
              "trials": trials, "ranked_indices": [t["index"] for t in ranked]}
    write_json(run / "screen.json", result)
    print(f"{len(ranked)} of {len(trials)} training settings qualified for native selection")


def check_signed_sub(configured_pcm, directory, name, setting, sub_cut_db=0.0):
    output_gain = 10**((setting["gain_db"] - sub_cut_db) / 20) * (-1 if setting["inverted"] else 1)
    delay = setting["delay_samples"]
    error = 0
    measured_db = {}
    for role in timing.INPUT:
        direction = 1 if role == "L" else -1
        gain = output_gain * (1 + direction * setting.get("send_tick", 0) / 8)
        before = timing.captured_samples(configured_pcm, "configured", role)
        after = timing.captured_samples(directory, name, role)
        if before[::3] != after[::3] or before[1::3] != after[1::3]:
            raise ValueError("The subwoofer proposal changed a physical main")
        sub_before, sub_after = before[2::3], after[2::3]
        before_energy = sum(v*v for v in sub_before[:len(sub_before) - delay])
        after_energy = sum(v*v for v in sub_after)
        measured_db[role] = 10 * math.log10(after_energy / before_energy)
        for frame, actual in enumerate(sub_after):
            expected = 0 if frame < delay else round(gain * sub_before[frame - delay])
            error = max(error, abs(expected - actual))
    # Both receiver captures were quantized to signed PCM32. The registered
    # gain is at most 6 dB, so rounding the input and output can cost two counts.
    if error > 2:
        raise ValueError(f"Sub PCM differs from the specified signed gain and delay by {error} counts")
    return {"max_pcm32_error": error, "sub_gain_from_pcm_db": measured_db}


def check_simultaneous_inputs(directory, stage, receiver):
    left, right = [timing.captured_samples(directory, stage, role) for role in ("L", "R")]
    errors = {}
    for name, right_sign in (("mono", 1), ("opposed", -1)):
        signal = bytearray(timing.FRAMES * 8)
        struct.pack_into("<ii", signal, 0, timing.INPUT["L"], right_sign * timing.INPUT["L"])
        played = subprocess.run([receiver, f"{stage}.yaml"], cwd=directory, input=signal,
                                capture_output=True, check=True, timeout=60)
        (directory / f"{stage}-{name}.s32le").write_bytes(played.stdout)
        pair = timing.captured_samples(directory, stage, name)
        # R alone was excited with negative polarity.
        errors[name] = max(abs(v - (l - right_sign * r)) for v, l, r in zip(pair, left, right, strict=True))
        if errors[name] > 2:
            raise ValueError(f"{stage}/{name} differs from separate inputs by {errors[name]} PCM32 counts")
    return errors


def check_signed_sub_preserved(directory, reference_stage, stage):
    """Later stages may re-trim channels, but the per-role sub sends must keep
    their delay and polarity, and their L/R ratio may move only by the same
    per-input trim that moved the mains (alignment gains sit pre-route, so
    each input's main and its sub send scale together; measured residual on
    the large-room trials is 0.0000 dB).

    A swapped send inverts the sub ratio without moving the main ratio, so
    the residual ratio drift is the named observation for the delivered graph.
    """
    observed = {}
    for name in (reference_stage, stage):
        energies = {}
        for index, role in enumerate(timing.INPUT):
            pcm = timing.captured_samples(directory, name, role)
            sub = pcm[2::3]
            first = next((i for i, v in enumerate(sub) if v), None)
            peak = max(sub, key=abs) if any(sub) else 0
            energies[role] = (first, peak, sum(v * v for v in sub), sum(v * v for v in pcm[index::3]))
        if energies["L"][0] != energies["R"][0]:
            raise ValueError(f"{name}: sub arrival differs between L and R sends")
        observed[name] = energies
    before, after = observed[reference_stage], observed[stage]
    for role in timing.INPUT:
        if before[role][0] != after[role][0]:
            raise ValueError(f"{stage}: {role} sub arrival moved after {reference_stage}")
        if (before[role][1] > 0) != (after[role][1] > 0) or (before[role][1] < 0) != (after[role][1] < 0):
            raise ValueError(f"{stage}: {role} sub polarity changed after {reference_stage}")
    def ratio_db(energies, slot):
        return 10 * math.log10(energies["L"][slot] / energies["R"][slot])

    sub_drift = ratio_db(after, 2) - ratio_db(before, 2)
    main_drift = ratio_db(after, 3) - ratio_db(before, 3)
    residual = abs(sub_drift - main_drift)
    if residual > 0.01:
        raise ValueError(
            f"{stage}: L/R sub send ratio drifted {sub_drift:.4f} dB against a "
            f"{main_drift:.4f} dB main trim drift after {reference_stage}")
    return {"send_ratio_residual_db": residual, "sub_ratio_drift_db": sub_drift,
            "main_ratio_drift_db": main_drift, "sub_arrival_frame": before["L"][0]}


def check_send_mutations(configured_pcm, directory, stage, setting, sub_cut_db=0.0):
    """Plant swapped-send and common-bus faults in copies of the captures.

    Each mutation must fail the named signed-sub observation. A swapped send
    preserves the mono sum, so only the per-role signed check can catch it.
    """
    import array

    tick = setting.get("send_tick", 0)
    if not tick:
        return {}
    source = {role: timing.captured_samples(directory, stage, role) for role in timing.INPUT}
    detected = {}

    def write_mutation(name, transform):
        folder = directory / "mutations" / name
        folder.mkdir(parents=True)
        for role, samples in source.items():
            mutated = array.array("i", samples)
            transform(role, mutated)
            if mutated.itemsize != 4:
                raise ValueError("PCM32 mutation requires 4-byte samples")
            (folder / f"{stage}-{role}.s32le").write_bytes(mutated.tobytes())
        return folder

    def swap_sends(role, mutated):
        other = "R" if role == "L" else "L"
        mutated[2::3] = source[other][2::3]

    gain_l = 1 + tick / 8
    gain_r = 1 - tick / 8

    def common_bus(role, mutated):
        if role == "R":
            scale = gain_l / gain_r
            mutated[2::3] = array.array(
                "i", (round(v * scale) for v in source["R"][2::3]))

    for name, transform in (("swapped_sends", swap_sends), ("common_bus_gain", common_bus)):
        folder = write_mutation(name, transform)
        try:
            check_signed_sub(configured_pcm, folder, stage, setting, sub_cut_db)
        except ValueError as error:
            detected[name] = str(error)
        else:
            raise ValueError(f"planted {name} mutation escaped the signed sub check")
    return detected


def verify_crossover_checks(trial, measured, reference):
    for check in trial.get("selection_check", {}).get("gate_checks", []):
        if not check["id"].startswith("routed_crossover:"):
            continue
        detail = json.loads(check["diagnostic"])["cancellation"]
        # The reconstruction uses the chain's first fitting capture. The independent
        # screen reports that position as well as the other two for each input.
        key = f"{detail['source_channel']}/lp0"
        actual, configured = measured["cancellation"][key], reference["cancellation"][key]
        for value, expected in ((actual["db"], check["observed"]),
                                (configured["db"], detail["baseline_db"]),
                                (configured["db"] - actual["db"], detail["improvement_db"])):
            if not math.isclose(value, expected, abs_tol=0.01, rel_tol=0):
                raise ValueError(f"{check['id']} differs from receiver cancellation by {value-expected:.3f} dB")
        if actual["hz"] != detail["final_worst_frequency_hz"] or configured["hz"] != detail["baseline_worst_frequency_hz"]:
            raise ValueError(f"{check['id']} receiver found a different worst frequency")


def verify_aligned_seats(records, combined, frequencies):
    expected = {f"{source}/{seat}" for source in timing.INPUT for seat in timing.SEATS}
    if set(records) != expected:
        raise ValueError("Native seat replay did not cover the six fitting responses")
    largest_db, largest_phase = 0.0, 0.0
    for seat, record in records.items():
        observed = record["after"]
        count = len(frequencies)
        if observed["freq"]["data"][:count] != frequencies:
            raise ValueError(f"Native and receiver fitting frequencies differ at {seat}")
        for v, db, phase in zip(combined[seat], observed["spl"]["data"][:count], observed["phase"]["data"][:count], strict=True):
            db_error = abs(db - 20 * math.log10(abs(v)))
            phase_error = abs((phase - math.degrees(cmath.phase(v)) + 180) % 360 - 180)
            if not (db_error <= 0.01 and phase_error <= 0.01):
                raise ValueError(f"Aligned fitting replay at {seat} differs by {db_error:.4f} dB and {phase_error:.4f} degrees")
            largest_db, largest_phase = max(largest_db, db_error), max(largest_phase, phase_error)
    return {"comparisons": len(records) * len(frequencies), "max_db_error": largest_db,
            "max_phase_error_degrees": largest_phase}


def verify(run, receiver, destination):
    frequencies, curves = controls(run)
    screen_path = run / "screen.json"
    native_path = run / "native-selection.json"
    screen, native = [json.loads(p.read_bytes()) for p in (screen_path, native_path)]
    if screen["controls_sha256"] != timing.digest(run / "controls.json") or native["screen_sha256"] != timing.digest(screen_path):
        raise ValueError("Native selection and receiver screen have different control or trial receipts")
    fitting = run / "training-playback"
    if timing.capture_digests(fitting) != screen["receiver_files_sha256"]:
        raise ValueError("The configured or published fitting playback was replaced")
    expected = [12, *screen["ranked_indices"]]
    if [t["setting"]["index"] for t in native["trials"]] != expected:
        raise ValueError("Native selection omitted or repeated a fitting proposal")
    refs = [timing.read_transfers(fitting / f"{name}.yaml", frequencies, fitting)
            for name in ("configured", "published")]
    ref = reference_scores(*refs, curves, frequencies)
    destination.mkdir()
    checked, accepted = [], []
    for trial in native["trials"]:
        setting = trial["setting"]
        index = setting["index"]
        predicted = screen["trials"][index]
        if setting != {k: predicted[k] for k in setting}:
            raise ValueError(f"Native controls differ from the training screen at {index}")
        original_folder = run / f"trial-{index:04d}"
        folder = destination / original_folder.name
        folder.mkdir()
        if trial["status"] not in ("native_accepted", "native_rejected", "final_checks_rejected", "no_correction_approval"):
            raise ValueError("Incomplete native decision")
        if trial["status"] == "native_rejected" and not any(
            not c["passed"] and isinstance(c.get("observed"), (float, int))
            and isinstance(c.get("limit"), (float, int))
            and math.isfinite(c["observed"]) and math.isfinite(c["limit"])
            for c in trial["selection_check"]["gate_checks"]
        ):
            raise ValueError(f"Native refusal lacks a measured check for {index}")
        row = {"index": index, "native_status": trial["status"]}
        stages = ["proposal", "prepared", "after-safety"]
        if ("after-alignment" in trial) != ("seat-replay" in trial):
            raise ValueError(f"{index} completed alignment and fitting replay evidence disagree")
        if "after-alignment" in trial:
            stages.append("after-alignment")
        if trial["status"] == "native_accepted":
            stages.append("delivered")
        for stage in stages:
            path = original_folder / f"{stage}.yaml"
            if timing.digest(path) != trial[stage]["yaml_sha256"]:
                raise ValueError(f"{index} {stage} differs from the recorded native preset")
            electrical = capture(path, receiver, frequencies, folder)
            combined, cancellation = responses(electrical, curves, frequencies)
            metrics = measure(combined, cancellation, *ref)
            row[stage] = metrics
            if "send_tick" in setting:
                metrics["joint_input_error_pcm32"] = check_simultaneous_inputs(folder, stage, receiver)
            if stage == "after-alignment":
                metrics["native_seats"] = verify_aligned_seats(trial["seat-replay"], combined, frequencies)
            if stage in ("after-alignment", "delivered"):
                metrics["signed_sub_preserved"] = check_signed_sub_preserved(
                    folder, "after-safety", stage)
            if stage in ("proposal", "prepared", "after-safety"):
                cut = 0.0
                if stage == "after-safety":
                    cuts = trial[stage]["required_attenuation_db_by_output"]
                    if set(cuts) != {"L", "R", "Sub1"} or max(abs(cuts[name]) for name in ("L", "R")) > 1e-6:
                        raise ValueError(f"{index} output protection unexpectedly also affected a main")
                    cut = cuts["Sub1"]
                metrics.update(check_signed_sub(fitting, folder, stage, setting, cut))
                if stage == "proposal":
                    metrics["send_mutations_detected"] = check_send_mutations(
                        fitting, folder, stage, setting, cut)
            if stage == "proposal":
                for metric in ("fixed_source_loss_db", "loss_vs_published_db", "flat_improvement_db"):
                    if any(not math.isclose(value, predicted[metric][seat], rel_tol=0, abs_tol=0.01)
                           for seat, value in metrics[metric].items()):
                        raise ValueError(f"{index} receiver {metric} differs from the fitting prediction")
                if any(not math.isclose(v["db"], predicted["cancellation"][seat]["db"], rel_tol=0, abs_tol=0.01)
                       for seat, v in metrics["cancellation"].items()):
                    raise ValueError(f"{index} receiver crossover differs from the fitting prediction")
                if metrics["eligible"] != predicted["eligible"]:
                    raise ValueError(f"{index} receiver eligibility differs from the fitting prediction")
        verify_crossover_checks(trial, row.get("after-alignment", row["after-safety"]), screen["configured"])
        if "delivered" in row and row["delivered"]["eligible"]:
            accepted.append((trial["native_objective"], len(checked), index, trial["delivered"]))
        row["receiver_files_sha256"] = timing.capture_digests(folder)
        checked.append(row)
    winner = min(accepted) if accepted else None
    selection = None if winner is None else {"index": winner[2], "native_objective": winner[0], **winner[3]}
    results = {"native_selection_sha256": timing.digest(native_path), "screen_sha256": timing.digest(screen_path),
               "receiver": subprocess.check_output([receiver, "--version"], text=True).strip(),
               "all_checked": checked, "native_and_receiver_eligible": len(accepted), "selected": selection}
    write_json(destination / "frozen-selection.json", results)
    print(f"Checked {len(checked)} rebuilt presets. {len(accepted)} passed native and receiver selection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "fit-sends", "verify"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="fresh directory for independent fitting playback")
    parser.add_argument("--camilladsp", default="camilladsp")
    args = parser.parse_args()
    receiver = shutil.which(args.camilladsp)
    if not receiver:
        parser.error(f"CamillaDSP executable unavailable: {args.camilladsp}")
    if args.phase in ("fit", "fit-sends"):
        fit(args.run, Path(receiver).resolve(), independent=args.phase == "fit-sends")
    else:
        verify(args.run, Path(receiver).resolve(), args.output or args.run / "receiver-check")


if __name__ == "__main__":
    main()
