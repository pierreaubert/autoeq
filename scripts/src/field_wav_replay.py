"""Replay the acquisition settings and original impulse responses for a saved field report."""

import hashlib
import io
import json
import struct
from pathlib import Path

from .field_replay import ARMS, close, finite, replay_decision, require
from .field_report import _session_file


def artifact_matches(artifact, digest, registered):
    return (isinstance(artifact, dict) and artifact.get("sha256") == digest
            and (artifact.get("path"), digest) in registered)


def indexed(items, index, name):
    require(type(index) is int and 0 <= index < len(items), f"missing registered {name}")
    return items[index]


def report_revision(session, report_path, report_hash, data, registered, files):
    require(session.get("version") == "roomeq.commissioning-session/v1"
            and session.get("baseline_graph") == data["baseline_graph"], "session version or baseline graph differs")
    matches = [(revision, entry) for revision in session["revisions"]
               if revision["candidate_graph"] == data["candidate_graph"]
               and artifact_matches(revision["graph"], data["graph_sha256"], registered)
               for entry in revision.get("field_reports", [])
               if entry["artifact"] == {"path": report_path.name, "sha256": report_hash}]
    require(len(matches) == 1, "this report's filename and SHA-256 are not uniquely registered on its preset revision")
    revision, entry = matches[0]
    protocol = indexed(revision["field_protocols"], entry["protocol_index"], "field protocol")
    require(artifact_matches(protocol, data["protocol_sha256"], registered), "session registered a different protocol")
    deployment = indexed(revision["deployments"], entry["deployment_index"], "deployment")
    observed = data["provenance"]
    keys = ("operator_id", "endpoint", "sample_rate_hz", "output_assignments", "observed_output_dbfs")
    readback = deployment.get("readback", {})
    require(deployment.get("evidence_kind") == "operator_observed" and deployment.get("graph_id") == data["candidate_graph"]
            and all(deployment.get(k) == observed[k] for k in keys)
            and artifact_matches(readback, readback.get("sha256"), registered), "registered deployment or observation differs")
    record = json.loads(files[readback["sha256"]].read_text(encoding="utf-8"))
    require(record.get("version") == "roomeq.operator-playback-check/v1" and record.get("playback_and_routing_observed") is True
            and record.get("graph_id") == deployment["graph_id"] and all(record.get(k) == observed[k] for k in keys),
            "registered playback record differs from the observed deployment")
    return revision


def capture_offset(settings, band, take):
    require(settings["method"] == "full_ir_dtft_v1" and settings["calibration_id"] == take["calibration_id"]
            and finite(settings["magnitude_offset_db"]), "missing or incompatible IR acquisition settings")
    grid = take["frequencies_hz"]
    require(len(band) == 2 and all(map(finite, band)) and 0 < band[0] <= grid[0] < grid[-1] <= band[1],
            "WAV acquisition band does not cover the frozen grid")
    return settings["magnitude_offset_db"]


def acquisition_offsets(session, revision, seat, repeat_id, stimulus, registered, root):
    baseline, candidate, repeat = (seat[k] for k in ARMS)
    source, name = candidate["source_id"], seat["seat_id"]
    candidate_hash, baseline_hash = candidate["content_digest"], baseline["content_digest"]
    pairs = set()
    for take in revision["takes"]:
        entry = take["entry"]
        analysis = entry.get("ir_analysis") or {}
        reference = analysis.get("baseline") or {}
        if (entry["source"], entry["seat"], entry["graph_id"], entry["stimulus_hash"],
                analysis.get("file_sha256"), reference.get("file_sha256")) != (
                    source, name, candidate["graph_id"], stimulus, candidate_hash, baseline_hash):
            continue
        require(entry.get("synthetic") is False and reference.get("synthetic") is False
                and (reference["source"], reference["seat"], reference["graph_id"], reference["stimulus_hash"])
                == (source, name, baseline["graph_id"], stimulus), f"{name}: candidate baseline identity differs")
        candidate_path = _session_file(root, entry["path"])
        relative = Path(reference["path"])
        require(candidate_path is not None and not relative.is_absolute(), f"{name}: invalid candidate or paired baseline path")
        baseline_path = (candidate_path.parent / relative).resolve(strict=True)
        require(baseline_path.is_relative_to(root), f"{name}: paired baseline is outside the session")
        pair = {(entry["path"], candidate_hash), (baseline_path.relative_to(root).as_posix(), baseline_hash)}
        dependencies = {(dep["path"], dep["sha256"]) for dep in take["dependencies"]}
        require(pair <= registered and pair <= dependencies, f"{name}: candidate or paired baseline path differs")
        pairs.add((capture_offset(reference["settings"], reference["valid_band_hz"], baseline),
                   capture_offset(analysis["settings"], analysis["valid_band_hz"], candidate)))
    require(len(pairs) == 1, f"{name}: missing or ambiguous acquisition settings for the registered capture pair")
    repeats = [t for t in session["baseline"]["takes"] if (t["source"], t["seat"], t["repeat_id"]) == (source, name, repeat_id)]
    require(len(repeats) == 1 and repeats[0].get("synthetic") is False
            and artifact_matches(repeats[0]["artifact"], repeat["content_digest"], registered),
            f"{name}: baseline repeat differs from the preregistered WAV")
    return (*pairs.pop(), capture_offset(repeats[0]["settings"], repeats[0]["valid_band_hz"], repeat))


def waveform_levels(path, digest, rate, grid, offset):
    try:
        import numpy as np
        from scipy.io import wavfile
    except ImportError as error:
        raise ValueError("WAV replay requires NumPy and SciPy in this Python environment") from error
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, f"{path.name}: WAV changed during replay")
    try:
        actual_rate, samples = wavfile.read(io.BytesIO(content))
    except (ValueError, EOFError, struct.error) as error:
        raise ValueError(f"{path.name}: cannot decode the registered WAV") from error
    require(actual_rate == rate and samples.ndim == 1, f"{path.name}: expected a mono WAV at {rate} Hz")
    require(0 < len(samples) <= 1_048_576 and len(samples) * len(grid) <= 16_777_216,
            f"{path.name}: unsupported full-IR length or frequency count")
    dtype = samples.dtype
    signal = samples.astype(np.float64)
    if dtype.kind == "i" and dtype.itemsize <= 4:
        signal /= 2 ** (8 * dtype.itemsize - 1)  # SciPy left-justifies 24-bit PCM in int32.
    elif dtype.kind == "u" and dtype.itemsize == 1:
        signal = (signal - 128) / 128
    else:
        require(dtype.kind == "f" and dtype.itemsize == 4, f"{path.name}: unsupported WAV sample encoding")
    require(np.isfinite(signal).all(), f"{path.name}: non-finite WAV samples")
    phase = (-2.0 * np.pi / rate) * np.arange(signal.size)
    magnitudes = np.array([abs(np.dot(signal, np.exp(1j * frequency * phase))) for frequency in grid])
    require(np.isfinite(magnitudes).all() and (magnitudes > 0).all(), f"{path.name}: undefined magnitude on the frozen grid")
    return (20 * np.log10(magnitudes) + offset).tolist()


def replay_wavs(report_path, report_hash, session_path, data, files):
    report_path, session_path = (Path(p).resolve(strict=True) for p in (report_path, session_path))
    root = report_path.parent
    require(root == session_path.parent, "the commissioning session and registered report must share their original directory")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    registered = {(d["path"], d["sha256"]) for d in data["dependencies"]}
    revision = report_revision(session, report_path, report_hash, data, registered, files)
    frozen = json.loads(files[data["protocol_sha256"]].read_text(encoding="utf-8"))
    setup = session["baseline"]["setup"]
    require(all(setup.get(k) == data[k] for k in ("rig_id", "stimulus_hash", "baseline_graph"))
            and all(setup.get(k) == data["protocol"][k] for k in ("calibration_id", "level_reference_id"))
            and setup.get("operator_id") == data["provenance"]["operator_id"]
            and setup.get("sample_rate_hz") == frozen["sample_rate_hz"], "baseline setup differs from the report")
    calibration = setup.get("calibration") or {}
    require(artifact_matches(calibration, calibration.get("sha256"), registered), "registered calibration artifact differs or is missing")
    levels, max_delta = {}, 0.0
    for seat in data["seat_inputs"]:
        name = seat["seat_id"]
        offsets = acquisition_offsets(session, revision, seat, frozen["baseline_repeat_id"], data["stimulus_hash"], registered, root)
        for arm, offset in zip(ARMS, offsets):
            take = seat[arm]
            digest = take["content_digest"]
            measured = waveform_levels(files[digest], digest, frozen["sample_rate_hz"], take["frequencies_hz"], offset)
            for freq, saved, actual in zip(take["frequencies_hz"], take["spl_db"], measured):
                require(close(saved, actual), f"{name} {arm} at {freq} Hz: saved {saved} dB differs from WAV replay {actual} dB")
                max_delta = max(max_delta, abs(actual - saved))
            levels[name, arm] = measured
    replay = replay_decision(data, files, raw_levels=levels)
    return dict(replay, basis="recorded_impulse_responses", recordings_replayed=len(levels), max_abs_level_difference_db=max_delta)


def review_receipt(row, reviewer_id):
    evidence = row.get("evidence")
    require(evidence and row["replay"]["basis"] == "recorded_impulse_responses", "review needs a completed replay of the WAVs")
    if reviewer_id is not None:
        require(isinstance(reviewer_id, str) and reviewer_id.strip() and reviewer_id == reviewer_id.strip(),
                "reviewer ID must be a nonempty pseudonym without surrounding spaces")
        require(reviewer_id != evidence["acquisition_operator_id"].strip(), "independent review requires a different operator")
    return {"version": "roomeq.field-replay/v1", "reviewer_id": reviewer_id, "evidence": evidence, "result": row["replay"]}


def same_result(expected, supplied):
    if isinstance(expected, dict):
        return isinstance(supplied, dict) and expected.keys() == supplied.keys() and all(
            same_result(value, supplied[key]) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(supplied, list) and len(expected) == len(supplied) and all(
            same_result(a, b) for a, b in zip(expected, supplied))
    if isinstance(expected, float):
        return close(expected, supplied)
    return type(expected) is type(supplied) and expected == supplied


def check_review(path, row):
    supplied = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(supplied, dict) and supplied.get("reviewer_id") is not None, "missing reviewing operator")
    expected = review_receipt(row, supplied["reviewer_id"])
    require(supplied.get("version") == expected["version"] and supplied.get("evidence") == expected["evidence"],
            "review belongs to a different report, source, operator or playback setup")
    require(same_result(expected["result"], supplied.get("result")), "review result differs from the local WAV replay")
    return expected["reviewer_id"]
