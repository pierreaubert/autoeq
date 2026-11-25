"""Independently check the loss and worst seat reported for each retained native preset."""

import bisect
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path, PureWindowsPath


def weights(freq):
    if len(freq) < 2 or any(x <= 0 for x in freq) or any(a >= b for a, b in zip(freq, freq[1:])):
        raise ValueError("frequency grid must be strictly increasing with at least two points")
    w = [math.log(freq[min(i + 1, len(freq) - 1)] / freq[max(0, i - 1)]) for i in range(len(freq))]
    total = sum(w)
    return [x / total for x in w]


def read_bound_graph(receipt, directory):
    if not receipt.get("bundle_path"):
        raise ValueError("rerun the acoustic scenario with --graph-dir to retain the published preset")
    reference = receipt["bundle_path"]
    graph_path = directory / reference
    if "\\" in reference and not graph_path.is_file():
        windows_path = PureWindowsPath(reference)
        if not windows_path.anchor:
            graph_path = directory.joinpath(*windows_path.parts)
    graph_bytes = graph_path.read_bytes()
    if hashlib.sha256(graph_bytes).hexdigest() != receipt["bundle_json_sha256"]:
        raise ValueError("frozen graph bundle hash mismatch")
    return graph_path, graph_bytes


def read_targets(receipt, directory):
    """Return the bound native graph and each channel's verified frequency and level arrays."""
    graph_path, graph_bytes = read_bound_graph(receipt, directory)
    graph = json.loads(graph_bytes)
    assets = graph_path.with_name(graph_path.stem + "_files")
    index_path = assets / "measurements_index.json"
    index = json.loads(index_path.read_bytes())["channels"] if index_path.exists() else {}
    targets = {}
    for channel, chain in graph["channels"].items():
        fields = index.get(channel, {})
        member = fields.get("target_curve_metadata") or fields.get("target_curve")
        inline = chain.get("target_curve")
        if member is None and inline is None:
            continue
        binding = receipt["target_files"].get(channel)
        if binding is None or binding["member"] != member:
            raise ValueError(f"{channel}: target binding differs from the native preset")
        if member is None:
            raw = graph_bytes
        else:
            relative = Path(member)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"{channel}: invalid target member path")
            raw = (assets / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != binding["sha256"]:
            raise ValueError(f"{channel}: target hash mismatch")
        if member is None:
            target = inline
        elif "target_curve_metadata" in fields:
            target = json.loads(raw)
        else:
            rows = list(csv.DictReader(io.StringIO(raw.decode())))
            target = {k: [float(row[k]) for row in rows] for k in ("freq", "spl")}
        targets[channel] = (target["freq"], target["spl"])
    if targets.keys() != receipt["target_files"].keys():
        raise ValueError("recorded target channel set differs from the native preset")
    return graph, targets


def target_observation(graph, row):
    """Identify a direct output or the complete routed Main recorded at this seat."""
    name = row["logical_input"]
    physical = row["physical_outputs"]
    bass = (graph.get("metadata") or {}).get("bass_management") or {}
    routing = bass.get("routing_graph")
    if routing is None:
        return "direct_channel" if physical == [name] else None
    routes = [r for r in routing["routes"] if r["source_channel"] == name]
    owning_main = any(r["route_kind"] == "main_highpass_to_self" and r["destination"] == name for r in routes)
    if not owning_main or graph["channels"].get(name, {}).get("physical_correction_target") is None:
        return None
    destinations = sorted({r["destination"] for r in routes})
    return "routed_main_sum" if sorted(physical) == destinations else None


class InsufficientSupport(ValueError):
    """The curves have fewer than two shared frequencies inside the requested band."""


def score_pair(baseline, delivered, target, band):
    """Compute zero-trim loss on the shared native frequency knots within the requested band."""
    def data(curve):
        return curve["freq"]["data"], curve["spl"]["data"]

    curves = [data(baseline), data(delivered)]
    if target is not None:
        curves.append(target)
    for index, (freq, spl) in enumerate(curves):
        if len(freq) != len(spl) or not all(math.isfinite(v) for v in (*freq, *spl)):
            raise ValueError("invalid curve samples")
        if any(f <= 0 for f in freq) or any(a >= b for a, b in zip(freq, freq[1:])):
            raise ValueError("invalid frequency grid")
        if len(freq) < 2:
            if index == 2:
                raise InsufficientSupport("target has fewer than two frequency samples")
            raise ValueError("playback requires at least two frequency samples")
    lo = max(band[0], *(c[0][0] for c in curves))
    hi = min(band[1], *(c[0][-1] for c in curves))
    freq = sorted({f for grid, _ in curves for f in grid if lo <= f <= hi})
    if len(freq) < 2:
        raise InsufficientSupport("insufficient common frequency support")

    def interpolate(curve, hz):
        grid, db = curve
        i = bisect.bisect_left(grid, hz)
        if grid[i] == hz:
            return db[i]
        fraction = (math.log(hz) - math.log(grid[i-1])) / (math.log(grid[i]) - math.log(grid[i-1]))
        return db[i-1] + fraction * (db[i] - db[i-1])

    pre, post, *targets = [[interpolate(c, hz) for hz in freq] for c in curves]
    bass = bisect.bisect_right(freq, 200.0)
    full_weights = weights(freq)
    bass_weights = weights(freq[:bass]) if bass >= 2 else []

    def rms(values, coeff):
        return math.sqrt(sum(w * x * x for w, x in zip(coeff, values)))

    def losses(values):
        return {"full_band_db": rms(values, full_weights),
                "bass_db": rms(values, bass_weights) if bass_weights else None}

    result = {"gross": losses([max(a-b, 0.) for a, b in zip(pre, post)]),
              "target_relative": None, "delivered_target_shortfall_rms_db": None,
              "evaluated_band_hz": [freq[0], freq[-1]], "sample_count": len(freq),
              "bass_evaluated_band_hz": [freq[0], freq[bass-1]] if bass_weights else None}
    if targets:
        result["target_relative"] = losses([
            max(0., min(a, t) - b) if abs(b-t) > abs(a-t) else 0.
            for a, b, t in zip(pre, post, targets[0])])
        result["delivered_target_shortfall_rms_db"] = rms(
            [max(0., t-b) for t, b in zip(targets[0], post)], full_weights)
    return result


def check_value(expected, observed, path):
    if isinstance(expected, dict):
        if isinstance(observed, dict) and expected.keys() == observed.keys():
            for key, value in expected.items():
                check_value(value, observed[key], f"{path}.{key}")
            return
    elif isinstance(expected, list):
        if isinstance(observed, list) and len(expected) == len(observed):
            for i, value in enumerate(expected):
                check_value(value, observed[i], f"{path}[{i}]")
            return
    elif isinstance(expected, float):
        if type(observed) in (float, int) and math.isclose(expected, observed, rel_tol=0., abs_tol=1e-8):
            return
    elif type(expected) is type(observed) and expected == observed:
        return
    raise ValueError(f"{path}: expected {expected}, reported {observed}")


def worst_positions(rows):
    summary = {"seats": len(rows), "seats_with_target": sum(r["target_relative"] is not None for r in rows),
               "seats_with_bass": sum(r["gross"]["bass_db"] is not None for r in rows),
               "seats_with_target_bass": sum(r["target_relative"] is not None and
                                            r["target_relative"]["bass_db"] is not None for r in rows)}
    for source in ("gross", "target_relative"):
        for field, suffix, band in (("full_band_db", "", "evaluated_band_hz"),
                                    ("bass_db", "_bass", "bass_evaluated_band_hz")):
            choices = [r for r in rows if r[source] is not None and r[source][field] is not None]
            worst = None
            if choices:
                seat = min(choices, key=lambda r: (-math.floor(r[source][field] * 1e9 + 0.5),
                                                   r["logical_input"], r["seat_index"], r["seat_label"] or ""))
                worst = {k: seat[k] for k in ("logical_input", "seat_index", "seat_label")}
                worst.update(band_hz=seat[band], rms_db=seat[source][field])
            summary[source + suffix] = worst
    return summary


def check_output_loss(variant, directory):
    graph, targets = read_targets(variant["frozen_graph"], directory)
    report = variant["fixed_level_output_loss"]
    check_value("published_channel_target_at_saved_relative_level", report["target_reference"], "target reference")
    check_value(0., report["permitted_gain_db"], "permitted gain")
    limited = variant["frozen_graph"].get("global_replay_limitation")
    if limited:
        check_value(limited, report.get("unavailable_reason"), "global limitation")
        check_value([], report["seats"], "unavailable seats")
        check_value({}, report["worst_by_partition"], "unavailable rankings")
        return {"status": "unavailable", "reason": limited}
    if report.get("unavailable_reason"):
        raise ValueError("complete graph was marked unavailable")
    band = variant["scorecard"]["evaluated_band_hz"]
    def identity(row):
        return row["partition"], row["logical_input"], row["seat_index"]

    observed = {identity(row): row for row in report["seats"]}
    expected = {}
    observations = Counter()
    for row in variant["playback_evidence"]:
        key = identity(row)
        if key in expected or key not in observed:
            raise ValueError(f"duplicate or missing seat {key}")
        name = row["logical_input"]
        observation = target_observation(graph, row)
        target = targets.get(name) if observation else None
        try:
            score = score_pair(row["baseline"], row["delivered"], target, band)
        except InsufficientSupport:
            score = score_pair(row["baseline"], row["delivered"], None, band)
        assessed_at = observation if score["target_relative"] is not None else None
        check_value(assessed_at, observed[key].get("target_observation"), f"{key}.target_observation")
        observations[assessed_at or "unavailable"] += 1
        check_value(score["target_relative"] is None, bool(observed[key].get("target_unavailable_reason")),
                    f"{key}.target_unavailable_reason")
        check_value(row["seat_label"], observed[key]["seat_label"], f"{key}.seat_label")
        for field, value in score.items():
            check_value(value, observed[key][field], f"{key}.{field}")
        score.update({k: row[k] for k in ("logical_input", "seat_index", "seat_label")})
        expected[key] = score
    if len(report["seats"]) != len(expected):
        raise ValueError("unexpected output-loss seats")
    partitions = {key[0] for key in expected}
    worst = {p: worst_positions([r for k, r in expected.items() if k[0] == p]) for p in partitions}
    check_value(worst, report["worst_by_partition"], "worst_by_partition")
    return {"status": "verified", "seats": len(expected), "targets": sorted(targets),
            "target_observations": dict(observations),
            "worst_by_partition": worst}


def check_fixture_coverage(scenario, variants):
    """Require the registered stereo and routed fixtures to exercise their published targets."""
    name = scenario["id"]
    if name in ("measured_stereo_8361a", "measured_stereo_t7v"):
        inputs, observation = ("L", "R"), "direct_channel"
    elif name in ("fem_medium_stereo_21", "fem_large_multiseat_21", "fem_small_stereo_22_mso"):
        inputs, observation = ("L", "R"), "routed_main_sum"
    elif name == "fem_medium_home_cinema_51":
        inputs, observation = ("L", "R", "C", "SL", "SR"), "routed_main_sum"
    else:
        return
    if set(variants) != {"current", "candidate"}:
        raise ValueError(f"{name}: missing control preset")
    minimum = {(partition, channel, index) for channel in inputs
               for partition, indices in (("training", (0,)), ("held_out", (0, 1))) for index in indices}
    for arm, checked in variants.items():
        if checked["status"] != "verified" or not set(inputs).issubset(checked["targets"]):
            raise ValueError(f"{name} {arm}: missing published control targets")
        variant = scenario if arm == "current" else scenario["candidate"]
        required = minimum | {(r["partition"], r["logical_input"], r["seat_index"])
                              for r in variant["playback_evidence"] if r["logical_input"] in inputs}
        ready = {(r["partition"], r["logical_input"], r["seat_index"])
                 for r in variant["fixed_level_output_loss"]["seats"]
                 if r.get("target_observation") == observation and (r["target_relative"] or {}).get("bass_db") is not None}
        if not required.issubset(ready):
            raise ValueError(f"{name} {arm}: missing {observation} control positions {sorted(required - ready)}")
