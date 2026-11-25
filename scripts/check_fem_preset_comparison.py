#!/usr/bin/env python3
"""Check fixed-level FEM comparisons from native presets and the original CSVs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from roomeq_rescore_frozen import peak_response_db, score_rows


def identity_version(receipt, field="dsp_identity_version"):
    version = receipt.get(field, 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"unsupported DSP identity version {version!r}")
    return version


def load_preset(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} differs from the scored bundle")
    graph = json.loads(raw)
    if graph.get("global_plugins") or set(graph["channels"]) != {"L", "R"}:
        raise ValueError("the independent receiver expects direct stereo")
    return graph["channels"]


def delivered_curve(channel, frequencies, unprocessed, rate):
    if channel.get("drivers"):
        raise ValueError("the independent receiver expects a serial EQ chain")
    levels = list(unprocessed)
    for plugin in channel["plugins"]:
        params = plugin["parameters"]
        if plugin["plugin_type"] == "gain":
            levels = [level + params["gain_db"] for level in levels]
        elif plugin["plugin_type"] == "eq":
            for peak in params["filters"]:
                levels = [level + peak_response_db(f, rate, peak) for f, level in zip(frequencies, levels)]
        else:
            raise ValueError(f"unsupported stage {plugin['plugin_type']}")
    return {"freq": {"data": frequencies}, "spl": {"data": levels}}


def replay_rows(before, after, captures, rate):
    rows = []
    for source, label, path in captures:
        with path.open(newline="") as stream:
            samples = [(float(r["freq"]), float(r["spl"])) for r in csv.DictReader(stream)]
        frequencies, raw = zip(*samples)
        rows.append({"logical_input": source, "seat_index": label,
                     "baseline": delivered_curve(before[source], frequencies, raw, rate),
                     "delivered": delivered_curve(after[source], frequencies, raw, rate)})
    return rows


def compare_scores(independent, native, losses, labels):
    if len(labels) != len(set(labels)) or set(labels) != {(r["input"], r["seat"]) for r in independent["seats"]}:
        raise ValueError("mismatched source or position")
    losses = {r["seat_index"]: r for r in losses}
    residuals = {r["curve_index"]: r for r in native["frozen_grid_residual"]}
    if set(residuals) != set(range(len(labels))) or set(losses) != set(residuals):
        raise ValueError("incomplete native RMS or loss evidence")
    pairs = [(independent["post_rms_median_db"], native["post_weighted_rms_median_db"]),
             (independent["post_p95_db"], native["post_p95_abs_residual_db"])]
    for seat in independent["seats"]:
        i = labels.index((seat["input"], seat["seat"]))
        pairs.extend([(seat["pre_rms_db"], residuals[i]["pre_weighted_rms_db"]),
                      (seat["post_rms_db"], residuals[i]["post_weighted_rms_db"]),
                      (seat["unexplained_loss_rms_db"], losses[i]["unexplained_loss_rms_db"]),
                      (seat["bass_loss_rms_db"], losses[i]["bass_unexplained_loss_rms_db"])])
    if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-6) for a, b in pairs):
        raise ValueError(f"independent and native preset replay disagree: {pairs}")
    return len(pairs), max(abs(a - b) for a, b in pairs)


def check(directory):
    report = json.loads((directory / "reserved.json").read_bytes())
    training_bytes = (directory / "training.json").read_bytes()
    if report["training_receipt_sha256"] != hashlib.sha256(training_bytes).hexdigest():
        raise ValueError("reserved comparison refers to a different training receipt")
    training = json.loads(training_bytes)
    version = identity_version(training)
    swap = report["shipped_to_selected_at_fixed_level"]
    for name, role, expected in [
        ("structural", "current", training["structural_playback_sha256"]),
        ("selected", "candidate", training["winner"]["playback_sha256"]),
    ]:
        graph = report["variants"][name]["graph"]
        if (identity_version(graph) != version or identity_version(swap, f"{role}_dsp_identity_version") != version
                or graph["dsp_sha256"] != expected or swap[f"{role}_dsp_sha256"] != expected):
            raise ValueError(f"reserved comparison uses a different {name} DSP identity")
    before, after = [load_preset(directory / f"{name}.json", report["variants"][name]["graph"]["bundle_json_sha256"])
                     for name in ("structural", "selected")]
    corpus = Path(__file__).resolve().parents[1] / "data_tests/roomeq/acoustic_corpus"
    case = next(s for s in json.loads((corpus / "manifest.json").read_bytes())["scenarios"]
                if s["id"] == "fem_medium_multiseat_20")
    if (report["case"], report["sample_rate_hz"], report["evaluation_band_hz"]) != (
            case["id"], case["sample_rate"], case["evaluation_band_hz"]):
        raise ValueError("wrong case, sample rate or evaluation band")
    captures = [(r["channel"], r["seat_id"], corpus / r["path"]) for r in case["held_out"]]
    rows = replay_rows(before, after, captures, case["sample_rate"])
    independent = score_rows(rows, case["evaluation_band_hz"], "fixed_pre", bass_hz=case["schroeder_hz"])
    scorecard = swap["scorecard"]
    labels = [(r["source"], r["seat"]) for r in swap["reserved_order"]]
    if len(labels) != 4:
        raise ValueError("expected four reserved source-position pairs")
    count, difference = compare_scores(independent, scorecard["held_out"],
                                       [r for r in scorecard["useful_output"] if r["partition"] == "held_out"], labels)
    return {"reserved_pairs": len(labels), "metrics_checked": count, "largest_difference_db": difference,
            "fixed_level_improvement_db": independent["improvement_median_db"],
            "largest_bass_loss_db": max(r["bass_loss_rms_db"] for r in independent["seats"])}


def check_training(directory):
    training_bytes = (directory / "training.json").read_bytes()
    training = json.loads(training_bytes)
    switches = json.loads((directory / "training-switch.json").read_bytes())
    if (switches["training_receipt_sha256"] != hashlib.sha256(training_bytes).hexdigest()
            or identity_version(switches) != identity_version(training)
            or switches["reference_dsp_sha256"] != training["structural_playback_sha256"]
            or switches["validation_input_count"] != 0 or training["validation_input_count"] != 0):
        raise ValueError("wrong training receipt, reference preset or partition")
    eligible = {i for i, r in enumerate(training["trials"]) if r["eligible_correction"]}
    evaluated = switches["evaluated"]
    if eligible != {r["trial_index"] for r in evaluated} or len(eligible) != len(evaluated):
        raise ValueError("the training screen did not compare every eligible trial exactly once")
    if not switches.get("reference_bundle_sha256") or any(
            not row.get("bundle") or not row.get("bundle_json_sha256") for row in evaluated):
        raise ValueError("this study did not retain the preset bytes and hashes needed to replay every eligible trial")
    inputs = directory / "inputs"
    for name, digest in training["inputs_sha256"].items():
        if hashlib.sha256((inputs / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed training input {name}")
    captures = [(source, f"lp{i}", inputs / f"{channel}_lp{i}.csv")
                for source, channel in [("L", "left"), ("R", "right")] for i in range(3)]
    labels = [(source, label) for source, label, _ in captures]
    if labels != [tuple(pair) for pair in switches["source_seat_order"]]:
        raise ValueError("unexpected fitting captures")
    before = load_preset(directory / "structural.json", switches["reference_bundle_sha256"])
    count = 0
    largest_difference = 0.0
    for trial in evaluated:
        after = load_preset(directory / trial["bundle"], trial["bundle_json_sha256"])
        rows = replay_rows(before, after, captures, training["sample_rate_hz"])
        band = switches["evaluation_band_hz"]
        score = score_rows(rows, band, "fixed_pre", bass_hz=switches["schroeder_hz"])
        checked, difference = compare_scores(score, trial["training"], trial["useful_output"], labels)
        count += checked
        largest_difference = max(largest_difference, difference)
        before_p95 = score_rows(rows, band, "fixed_pre", identity=True)["post_p95_db"]
        policy = switches["policy"]
        budget = policy["max_unexplained_output_loss_db"]
        checks = {
            "unexplained_useful_output_loss": any(s["unexplained_loss_rms_db"] > budget for s in score["seats"]),
            "unexplained_bass_output_loss": any(s["bass_loss_rms_db"] > budget for s in score["seats"]),
            "training_preset_improvement_below_threshold": score["improvement_median_db"] < switches["min_training_median_improvement_db"],
            "training_preset_p95_residual_regressed": score["post_p95_db"] > before_p95 + policy["max_p95_regression_db"],
        }
        violations = trial["gate"].get("violations", [])
        if any(outcome != (name in violations) for name, outcome in checks.items()):
            raise ValueError(f"independent training gate disagrees for trial {trial['trial_index']}")
    # Old/new scorer ranks: recompute competition ranks from the retained scores.
    old_values = [training["trials"][r["trial_index"]]["score_db"] for r in evaluated]
    new_values = [r["training"]["post_weighted_rms_median_db"] for r in evaluated]
    old_rank = [1 + sum(1 for o in old_values if o < v) for v in old_values]
    new_rank = [1 + sum(1 for o in new_values if o < v) for v in new_values]
    for row, old, expected_old, expected_new in zip(evaluated, old_values, old_rank, new_rank):
        violations = row["gate"].get("violations", [])
        if (row.get("old_score_db") != old or row.get("old_rank") != expected_old
                or row.get("new_rank") != expected_new
                or row.get("rejection_reason") != (violations[0] if violations else None)):
            raise ValueError(f"rank table disagrees for trial {row['trial_index']}")
    # Identity control: incumbent scored against itself must be zero-change.
    identity = switches.get("identity_control")
    if not identity or abs(identity["ranking"]["worst_seat_improvement_db"]) > 1e-9 \
            or abs(identity["ranking"]["median_improvement_db"]) > 1e-9:
        raise ValueError("identity switch control is not zero-change")
    # Cut-removed control: replay the retained mutant bundle independently and
    # confirm the delivered level moved by the recorded amount.
    control = switches.get("cut_removed_control")
    if not control or not control.get("detected"):
        raise ValueError("cut-removed control missing or not detected")
    source = next(r for r in evaluated if r["trial_index"] == control["trial_index"])
    original = load_preset(directory / source["bundle"], source["bundle_json_sha256"])
    mutant = load_preset(directory / control["bundle"], control["bundle_json_sha256"])
    original_rows = replay_rows(before, original, captures, training["sample_rate_hz"])
    mutant_rows = replay_rows(before, mutant, captures, training["sample_rate_hz"])
    difference = max(
        abs(a - b)
        for left, right in zip(original_rows, mutant_rows)
        for a, b in zip(left["delivered"]["spl"]["data"], right["delivered"]["spl"]["data"]))
    if difference <= 0.05 or not math.isclose(
            difference, control["max_level_difference_db"], rel_tol=0, abs_tol=1e-6):
        raise ValueError("independent cut-removed replay disagrees with the native control")
    return {"eligible_trials_checked": len(evaluated), "training_pairs_per_trial": len(captures),
            "metrics_checked": count, "gate_flags_checked": 4 * len(evaluated),
            "rank_rows_checked": len(evaluated),
            "cut_removed_difference_db": difference,
            "largest_difference_db": largest_difference}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_directory", type=Path)
    parser.add_argument("--training-only", action="store_true", help="verify all eligible training presets using only the six fitting sweeps")
    args = parser.parse_args()
    print(json.dumps((check_training if args.training_only else check)(args.study_directory), indent=2))
