"""Independent replay of a completed field-decision-v1 comparison on its frozen SPL grid."""

import json
import math
from collections import Counter


ERB_MEASURE = "glasberg-moore-erb-rate-1990-v1"
ARMS = ("baseline", "candidate", "baseline_repeat")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)


def difference(a, b):
    return [x - y for x, y in zip(a, b)]


def erb_rms(frequencies, values, indices):
    # Integrate squared dB errors between consecutive ERB coordinates. The
    # common ERB scale factor cancels when dividing by the total bandwidth.
    areas = []
    widths = []
    for lo, hi in zip(indices, indices[1:]):
        width = math.log1p(0.00437 * (frequencies[hi] - frequencies[lo]) / (1 + 0.00437 * frequencies[lo]))
        widths.append(width)
        areas.append(width * (values[lo] ** 2 + values[hi] ** 2) / 2)
    return math.sqrt(math.fsum(areas) / math.fsum(widths))


def verify_capture_records(data, files):
    """Bind the claimed endpoint, ceiling measurement and takes to original operator records."""
    graph_hash, protocol_hash = data["graph_sha256"], data["protocol_sha256"]
    require(json.loads(files[graph_hash].read_text(encoding="utf-8")) == data["native_graph"],
            "saved graph differs from the original preset")
    take_hashes = {take["content_digest"] for seat in data["seat_inputs"] for arm in ARMS if (take := seat.get(arm))}
    records = {}
    for digest, path in files.items():
        if digest in take_hashes or digest in (graph_hash, protocol_hash):
            continue
        try:
            with path.open("rb") as stream:
                first = stream.read(512)
                while first and not first.lstrip():
                    first = stream.read(512)
                if not first.lstrip().startswith(b"{"):
                    continue
                stream.seek(0)
                record = json.load(stream)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and record.get("version") in (
                "roomeq.operator-playback-check/v1", "roomeq.field-capture-handoff/v1"):
            records.setdefault(record["version"], []).append(record)
    p, observation = data["protocol"], data["provenance"]
    operator = observation.get("operator_id")
    require(isinstance(operator, str) and operator.strip(), "missing acquisition operator")
    observed = {"graph_id": data["candidate_graph"], "operator_id": operator, "endpoint": observation["endpoint"],
                "sample_rate_hz": observation["sample_rate_hz"], "output_assignments": observation["output_assignments"],
                "observed_output_dbfs": observation["observed_output_dbfs"]}
    require(any(r.get("playback_and_routing_observed") is True and all(r.get(k) == v for k, v in observed.items())
                for r in records.get("roomeq.operator-playback-check/v1", [])), "original playback observation differs or is missing")
    setup = {"operator_id": operator, "rig_id": p["rig_id"], "stimulus_hash": data["stimulus_hash"],
             "calibration_id": p["calibration_id"], "level_reference_id": p["level_reference_id"],
             "sample_rate_hz": observation["sample_rate_hz"]}
    handoffs = [r for r in records.get("roomeq.field-capture-handoff/v1", []) if all(r.get(k) == v for k, v in setup.items())]
    require(len(handoffs) == 1, "original field capture handoff differs or is missing")
    attested = Counter((t["source"], t["seat"], t["graph_id"], t["file_sha256"]) for t in handoffs[0]["takes"]
                       if t.get("evidence_class") == "independent_measured")
    for seat in data["seat_inputs"]:
        for arm in ARMS:
            take = seat[arm]
            require(attested[(data["source_id"], seat["seat_id"], take["graph_id"], take["content_digest"])] == 1,
                    f"{seat['seat_id']}: {arm} has no unique independent capture attestation")


def replay_decision(data, files, raw_levels=None):
    """Compare original protocol, calibrated curves and saved decision; return recomputed seat results."""
    policy = data["protocol"]
    frozen = json.loads(files[data["protocol_sha256"]].read_text(encoding="utf-8"))
    provenance = data["provenance"]
    rate = provenance.get("sample_rate_hz")
    require(frozen.get("version") == "roomeq.field-session-protocol/v1" and frozen.get("protocol") == policy
            and frozen.get("stimulus_hash") == data["stimulus_hash"] and frozen.get("sample_rate_hz") == rate,
            "saved protocol, stimulus or sample rate differs from the frozen protocol file")
    require(policy["version"] == "field-decision-v1" and policy.get("candidate_frozen_before_held_out") is True,
            "field protocol or held-out freeze is unsupported")
    decision = data["measured_decision"]
    require(decision.get("auditory_frequency_measure") == ERB_MEASURE, "unknown auditory frequency measure")
    grid, target = policy["frequencies_hz"], policy["target_db"]
    require(finite(rate) and rate > 0 and len(grid) == len(target) and len(grid) >= 2
            and all(finite(f) and 0 < f < rate / 2 for f in grid)
            and all(a < b for a, b in zip(grid, grid[1:])) and all(map(finite, target)), "invalid target or frequency grid")
    low, high = policy["band_hz"]
    inside = [i for i, f in enumerate(grid) if low <= f <= high]
    outside = [[i for i, f in enumerate(grid) if f < low], [i for i, f in enumerate(grid) if f > high]]
    require(finite(low) and finite(high) and grid[0] <= low < high <= grid[-1] and len(inside) >= 2,
            "decision band needs two supported frequencies")
    limit = policy.get("max_out_of_band_change_db")
    require(limit is None or (finite(limit) and limit >= 0 and any(outside) and all(len(i) != 1 for i in outside)),
            "unsupported out-of-band limit")
    minimum, multiplier, uncertainty = (policy[k] for k in ("minimum_improvement_db", "repeat_multiplier",
                                                              "calibration_uncertainty_db"))
    require(all(finite(v) and v >= 0 for v in (minimum, multiplier, uncertainty)), "invalid improvement or repeat limit")
    peak = provenance.get("observed_output_dbfs")
    require(finite(peak) and finite(policy["max_output_dbfs"]), "missing observed output demand or ceiling")
    failures = ["output demand exceeds its limit"] if peak > policy["max_output_dbfs"] else []
    training = policy["training_seat_ids"]
    seats = policy["seats"]
    require(isinstance(training, list) and training and all(isinstance(s, str) and s.strip() for s in training)
            and any(s["held_out"] is True for s in seats) and any(s["protected"] is True for s in seats),
            "missing training, held-out or protected seat")
    inputs = {s["seat_id"]: s for s in data["seat_inputs"]}
    reported = {s["seat_id"]: s for s in decision["seats"]}
    ids = {s["seat_id"] for s in seats}
    require(len(inputs) == len(data["seat_inputs"]) == len(seats) == len(ids) == len(decision["seats"])
            and ids == inputs.keys() == reported.keys(), "saved decision seat inventory differs from the protocol")
    rows = []
    for seat in seats:
        name = seat["seat_id"]
        require(type(seat["held_out"]) is bool and type(seat["protected"]) is bool
                and not (seat["held_out"] and name in training)
                and finite(seat["max_regression_db"]) and seat["max_regression_db"] >= 0, f"{name}: invalid seat policy")
        takes = [inputs[name][arm] for arm in ARMS]
        require(all(t["frequencies_hz"] == grid and len(t["spl_db"]) == len(grid) and all(map(finite, t["spl_db"]))
                    for t in takes), f"{name}: capture grid or calibrated level differs")
        base, cand, repeat = ([t["spl_db"] for t in takes] if raw_levels is None
                              else [raw_levels[name, arm] for arm in ARMS])
        residual = difference(cand, target)
        before = erb_rms(grid, difference(base, target), inside)
        after = erb_rms(grid, residual, inside)
        improvement = before - after
        variation = erb_rms(grid, difference(base, repeat), inside)
        # The producer retains the last equal maximum on the ordered grid.
        worst_bin = max(inside, key=lambda i: (abs(residual[i]), i))
        if raw_levels is not None:
            # Direct transforms may shift the last bit of a tied maximum.
            saved_frequency = reported[name].get("candidate_worst_frequency_hz")
            ties = [i for i in inside if grid[i] == saved_frequency and close(abs(residual[i]), abs(residual[worst_bin]))]
            if ties:
                worst_bin = ties[0]
        threshold = minimum + multiplier * variation + 2 * uncertainty if seat["held_out"] else None
        band_changes = [{"band_hz": [grid[indices[0]], grid[indices[-1]]],
                         "change_rms_db": erb_rms(grid, difference(cand, base), indices)}
                        for indices in outside if len(indices) >= 2]
        if seat["protected"] and improvement < -seat["max_regression_db"]:
            failures.append(f"{name}: protected-seat regression")
        if threshold is not None and improvement <= threshold:
            failures.append(f"{name}: held-out improvement did not clear the repeat and calibration bound")
        if limit is not None and any(b["change_rms_db"] > limit for b in band_changes):
            failures.append(f"{name}: out-of-band change")
        values = {"baseline_residual_db": before, "candidate_residual_db": after, "improvement_db": improvement,
                  "baseline_repeat_difference_db": variation, "required_improvement_db": threshold,
                  "candidate_worst_abs_residual_db": abs(residual[worst_bin]), "candidate_worst_frequency_hz": grid[worst_bin]}
        saved = reported[name]
        for key, value in values.items():
            require(key in saved and (saved[key] is None if value is None else close(saved[key], value)),
                    f"{name}: saved {key} {saved.get(key)!r} differs from replay {value!r}")
        bands = saved["out_of_band"]
        require(len(bands) == len(band_changes) and all(
            a["band_hz"] == b["band_hz"] and close(a["change_rms_db"], b["change_rms_db"])
            for a, b in zip(bands, band_changes)), f"{name}: out-of-band result differs from replay")
        rows.append({"seat_id": name, **values, "out_of_band": band_changes})
    protected = {s["seat_id"] for s in seats if s["protected"]}
    worst = min((s for s in rows if s["seat_id"] in protected), key=lambda s: s["improvement_db"])
    # Two integrations of the same curves can change the last bit of a tied minimum.
    named = next((s for s in rows if s["seat_id"] == decision.get("worst_protected_seat") and s["seat_id"] in protected), None)
    require(named and close(named["improvement_db"], worst["improvement_db"])
            and close(decision.get("worst_protected_improvement_db"), named["improvement_db"]),
            f"worst protected result differs from replay at {worst['seat_id']}")
    outcome = "retain_baseline" if failures else "accept"
    require(decision.get("decision") == outcome,
            f"saved decision {decision.get('decision')!r} disagrees with replay {outcome!r}: {', '.join(failures)}")
    return {"decision": outcome, "worst_protected_seat": named["seat_id"],
            "worst_protected_improvement_db": named["improvement_db"], "seats": rows, "reasons": failures}
