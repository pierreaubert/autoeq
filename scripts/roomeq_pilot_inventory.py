#!/usr/bin/env python3
"""Summarize offline pilot tasks without promoting diagnostics into field results."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.field_replay import replay_decision, verify_capture_records
from src.field_report import _bound_payload, read_field_report, verified_field_files
from src.field_wav_replay import check_review, replay_wavs

VERSION = "roomeq.pilot-intake/v1"
ELIGIBILITY = {"eligible", "ineligible", "unresolved"}
STATES = {"started", "abandoned", "failed", "baseline_retained", "completed"}


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def measured_outcome(path, rig, endpoint, source, reserved_seats, session_path=None):
    """Return the source decision and the recording identities eligible for pilot credit."""
    def result(outcome, reason, setup=None, recordings=None):
        return {"source_id": source, "outcome": outcome, "reason": reason, "setup": setup}, recordings or {}

    try:
        root, report, report_hash = read_field_report(path)
        data = _bound_payload(report)
        if data is None:
            return result("insufficient_or_stale", "report binding or version is invalid")
        p = data.get("protocol", {})
        d = data.get("measured_decision", {})
        if (p.get("version") != "field-decision-v1" or d.get("version") != p.get("version")
                or p.get("rig_id") != rig or data.get("rig_id") != rig
                or not nonempty(data.get("baseline_graph")) or data.get("candidate_graph") == data.get("baseline_graph")
                or p.get("candidate_graph_id") != data.get("candidate_graph")
                or p.get("baseline_graph_id") != data.get("baseline_graph")
                or p.get("source_id") != source or data.get("source_id") != source
                or not nonempty(data.get("stimulus_hash"))):
            return result("insufficient_or_stale", "protocol identity differs or is incomplete")
        inputs = data.get("seat_inputs")
        if not isinstance(inputs, list):
            return result("insufficient_or_stale", "seat inputs are missing")
        takes = [seat.get(arm) for seat in inputs if isinstance(seat, dict)
                 for arm in ("baseline", "candidate", "baseline_repeat") if seat.get(arm) is not None]
        if any(isinstance(t, dict) and t.get("evidence_class") == "synthetic_or_derived" for t in takes):
            return result("generated_evidence", "report includes synthetic or derived takes")
        if any(not isinstance(t, dict) or t.get("evidence_class") != "independent_measured" for t in takes):
            return result("insufficient_or_stale", "take provenance is unknown")
        try:
            files = verified_field_files(root, data)
        except ValueError as error:
            return result("insufficient_or_stale", str(error))
        if any(t.get("content_digest") not in files for t in takes):
            return result("insufficient_or_stale", "take is absent from dependencies")
        seats = p.get("seats")
        if not isinstance(seats, list) or not seats:
            return result("insufficient_or_stale", "seat policy is missing")
        held = {s.get("seat_id") for s in seats if isinstance(s, dict) and s.get("held_out") is True}
        if not reserved_seats or held != set(reserved_seats):
            return result("insufficient_or_stale", "reserved seats differ from task")
        by_seat = {seat.get("seat_id"): seat for seat in inputs if isinstance(seat, dict)}
        policy_ids = {s.get("seat_id") for s in seats if isinstance(s, dict)}
        if (len(by_seat) != len(inputs) or set(by_seat) != policy_ids or len(policy_ids) != len(seats)
                or not all(nonempty(seat_id) for seat_id in policy_ids)):
            return result("insufficient_or_stale", "seat inventory differs from protocol")
        recordings = {}
        take_ids = set()
        for seat_id, seat in by_seat.items():
            for arm in ("baseline", "candidate", "baseline_repeat"):
                take = seat.get(arm)
                if not isinstance(take, dict):
                    return result("insufficient_or_stale", f"{seat_id} is missing its {arm} take")
                graph = data["candidate_graph"] if arm == "candidate" else data["baseline_graph"]
                if (take.get("rig_id") != rig or take.get("source_id") != source or take.get("seat_id") != seat_id
                        or take.get("graph_id") != graph or take.get("calibration_id") != p.get("calibration_id")
                        or take.get("level_reference_id") != p.get("level_reference_id") or not nonempty(take.get("take_id"))):
                    return result("insufficient_or_stale", f"{arm} take at {seat_id} differs from the registered measurement")
                digest = take["content_digest"]
                if digest in recordings or take["take_id"] in take_ids:
                    return result("insufficient_or_stale", f"{arm} take at {seat_id} reused a recording or take identity")
                recordings[digest] = (rig, source, seat_id, graph)
                take_ids.add(take["take_id"])
        provenance = data.get("provenance", {})
        if provenance.get("operator_observed") is not True:
            return result("insufficient_or_stale", "playback was not operator-observed")
        if not nonempty(endpoint) or provenance.get("endpoint") != endpoint:
            return result("insufficient_or_stale", "observed endpoint differs from target")
        setup = {"graph_sha256": data.get("graph_sha256"), "candidate_graph": data.get("candidate_graph"),
                 "baseline_graph": data.get("baseline_graph"), "stimulus_hash": data.get("stimulus_hash"),
                 "level_reference_id": p.get("level_reference_id"), "calibration_id": p.get("calibration_id"),
                 "sample_rate_hz": provenance.get("sample_rate_hz"), "output_assignments": provenance.get("output_assignments")}
        if any(not nonempty(setup[k]) for k in ("level_reference_id", "calibration_id")) or not setup["sample_rate_hz"]:
            return result("insufficient_or_stale", "level setup is incomplete")
        if not isinstance(setup["output_assignments"], dict) or not setup["output_assignments"]:
            return result("insufficient_or_stale", "observed output assignments are missing")
        if d.get("decision") not in ("accept", "retain_baseline"):
            return result("insufficient_or_stale", "measured decision is incomplete or insufficient", setup)
        try:
            verify_capture_records(data, files)
            replay = replay_decision(data, files)
            replay["basis"] = "saved_calibrated_levels"
            if session_path is not None:
                replay = replay_wavs(path, report_hash, session_path, data, files)
        except (OSError, KeyError, IndexError, AttributeError, TypeError, ValueError, ArithmeticError) as error:
            return result("insufficient_or_stale", f"field decision replay failed: {error}", recordings=recordings)
        outcome = "verified_improvement" if replay["decision"] == "accept" else "baseline_retained"
        row, _ = result(outcome, "", setup)
        row["replay"] = replay
        if session_path is not None:
            row["evidence"] = {**setup, "report_sha256": report_hash, "protocol_sha256": data["protocol_sha256"],
                               "source_id": source, "rig_id": rig, "endpoint": endpoint,
                               "acquisition_operator_id": provenance["operator_id"]}
        return row, recordings
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return result("insufficient_or_stale", "report cannot be read")


def summarize_usability(sessions):
    if not isinstance(sessions, list):
        raise ValueError("usability_sessions must be a list")
    participants = set()
    for session in sessions:
        if not isinstance(session, dict) or not nonempty(session.get("participant_id")):
            raise ValueError("usability session needs a participant_id")
        participant = session["participant_id"]
        if participant in participants:
            raise ValueError(f"duplicate usability session for {participant}")
        participants.add(participant)
        completed = session.get("completed_without_help")
        if completed is not None and not isinstance(completed, bool):
            raise ValueError(f"{participant}: completed_without_help must be true, false or null")
        if session.get("interpretation") not in ("correct", "incorrect", "not_assessed"):
            raise ValueError(f"{participant}: unknown interpretation")
        blocked = session.get("first_blocked_step")
        if blocked is not None and not isinstance(blocked, str):
            raise ValueError(f"{participant}: first_blocked_step must be text or null")
        elapsed = session.get("elapsed_seconds")
        if elapsed is not None and (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                                    or not 0 <= elapsed < 1e9):
            raise ValueError(f"{participant}: invalid elapsed_seconds")

    unassisted = [s for s in sessions if s.get("completed_without_help") is True]
    return {"participants": len(sessions), "completed_without_help": len(unassisted),
            "completed_without_help_and_interpreted_correctly": sum(s["interpretation"] == "correct" for s in unassisted),
            "interpretation": dict(Counter(s["interpretation"] for s in sessions)), "sessions": sessions}


def summarize(intake, base):
    if intake.get("version") != VERSION or not isinstance(intake.get("attempts"), list):
        raise ValueError("unsupported intake format")
    groups = {}
    for attempt in intake["attempts"]:
        rig, target, origin, task = (attempt.get(k) for k in ("rig_id", "target", "origin", "task_id"))
        if not all(nonempty(x) for x in (rig, target, task)) or origin not in {"field", "generated"}:
            raise ValueError("each attempt needs a rig, target, task, and field or generated origin")
        room = attempt.get("room_id")
        if room is not None and not nonempty(room):
            raise ValueError("room_id must be a nonempty pseudonym or null")
        scope = attempt.get("scope")
        if scope is not None:
            if not isinstance(scope, dict) or scope.get("kind") not in {"rig", "source"}:
                raise ValueError("scope kind must be rig or source")
            sources = scope.get("sources")
            if not isinstance(sources, list) or any(not isinstance(s, dict) or not nonempty(s.get("source_id"))
                    or not isinstance(s.get("reserved_seats"), list)
                    or not all(nonempty(seat) for seat in s["reserved_seats"])
                    or len(set(s["reserved_seats"])) != len(s["reserved_seats"]) for s in sources):
                raise ValueError("invalid task sources or reserved seats")
            if len({s["source_id"] for s in sources}) != len(sources):
                raise ValueError("duplicate source in task scope")
        if not isinstance(attempt.get("history"), list) or not attempt["history"]:
            raise ValueError("each attempt needs at least one history entry")
        key = (origin, rig, target, task)
        spec = {"endpoint": attempt.get("endpoint"), "scope": scope, "room_id": room}
        if key in groups and groups[key]["spec"] != spec:
            raise ValueError("task preregistration differs between retries")
        group = groups.setdefault(key, {"spec": spec, "history": {}})
        for event in attempt["history"]:
            seq = event.get("sequence")
            if (not isinstance(seq, int) or isinstance(seq, bool) or seq < 1
                    or event.get("target_eligibility") not in ELIGIBILITY
                    or event.get("state") not in STATES):
                raise ValueError("history needs a positive sequence, eligibility, and state")
            reports = event.get("reports", [])
            if not isinstance(reports, list) or any(not isinstance(r, dict) or not nonempty(r.get("source_id")) or not nonempty(r.get("path")) for r in reports):
                raise ValueError("invalid source report")
            if any(key in report and not nonempty(report[key]) for report in reports for key in ("session", "review")):
                raise ValueError("optional session and review paths must be nonempty")
            if len({r["source_id"] for r in reports}) != len(reports):
                raise ValueError("duplicate source report")
            if seq in group["history"] and group["history"][seq] != event:
                raise ValueError("conflicting history entries have the same sequence")
            group["history"][seq] = event
    usability = summarize_usability(intake.get("usability_sessions", []))
    results = []
    recording_uses = defaultdict(list)
    for (origin, rig, target, task), group in sorted(groups.items()):
        history, spec = group["history"], group["spec"]
        event = history[max(history)]
        scope = spec["scope"] or {}
        sources = scope.get("sources", [])
        reports = {r["source_id"]: r for r in event.get("reports", [])}
        unregistered = set(reports) - {s["source_id"] for s in sources}
        rows = []
        for name in sorted(unregistered):
            row, _ = measured_outcome(base / reports[name]["path"], rig, spec["endpoint"], name, [])
            if origin == "field" and row["outcome"] == "generated_evidence":
                raise ValueError(f"{rig}/{target}/{task}: generated evidence cannot be admitted as field")
            rows.append({"source_id": name, "outcome": "insufficient_or_stale", "reason": "source is not registered in task", "setup": None})
        for source in sources:
            name = source["source_id"]
            if name in reports:
                report = reports[name]
                session = base / report["session"] if "session" in report else None
                row, recordings = measured_outcome(base / report["path"], rig, spec["endpoint"], name, source["reserved_seats"], session)
                if "review" in report:
                    try:
                        reviewer = check_review(base / report["review"], row)
                        row["review"] = {"reviewer_id": reviewer, "verified": True}
                    except (OSError, ValueError, TypeError) as error:
                        row["review"] = {"verified": False, "reason": str(error)}
                if origin == "field":
                    for digest, identity in recordings.items():
                        recording_uses[digest].append((identity, spec["room_id"], row))
            else:
                row = {"source_id": name, "outcome": "insufficient_or_stale", "reason": "report is missing", "setup": None}
            if origin == "field" and row["outcome"] == "generated_evidence":
                raise ValueError(f"{rig}/{target}/{task}: generated evidence cannot be admitted as field")
            rows.append(row)
        results.append({"origin": origin, "rig_id": rig, "target": target, "task_id": task,
                        "endpoint": spec["endpoint"], "scope": scope, "room_id": spec["room_id"],
                        "target_eligibility": event["target_eligibility"], "state": event["state"],
                        "source_results": rows, "history_entries": len(history),
                        "history": [history[seq] for seq in sorted(history)]})

    for digest, uses in recording_uses.items():
        if len({identity for identity, _, _ in uses}) > 1 or len({room for _, room, _ in uses if room is not None}) > 1:
            locations = sorted({"/".join((room or "unknown room", *identity)) for identity, room, _ in uses})
            for _, _, row in uses:
                row.update(outcome="insufficient_or_stale", setup=None,
                           reason=f"recording {digest[:12]} is reused across {' and '.join(locations)}")
                if "review" in row:
                    row["review"] = {"verified": False, "reason": row["reason"]}

    for attempt in results:
        rows = attempt["source_results"]
        scope = attempt["scope"]
        sources = scope.get("sources", [])
        enough = ((scope.get("kind") == "rig" and len(sources) >= 2)
                  or (scope.get("kind") == "source" and len(sources) == 1))
        setups = [r["setup"] for r in rows if r["setup"] is not None]
        matching = bool(setups) and all(s == setups[0] for s in setups)
        if attempt["origin"] == "generated":
            outcome, reason = "generated_test", ""
        elif any(r["outcome"] == "baseline_retained" for r in rows):
            outcome, reason = "baseline_retained", "at least one source retained baseline"
        elif setups and not matching:
            differences = [k for k in setups[0] if any(s[k] != setups[0][k] for s in setups[1:])]
            outcome, reason = "insufficient_or_stale", f"source reports disagree on {', '.join(differences)}"
        elif (enough and matching and len(setups) == len(sources)
              and all(r["outcome"] == "verified_improvement" for r in rows)
              and attempt["target_eligibility"] == "eligible" and attempt["state"] == "completed"):
            outcome, reason = "verified_improvement", ""
        else:
            outcome, reason = "insufficient_or_stale", "task scope, source evidence, setup, eligibility, or completion is incomplete"
        reviews = [r["review"]["reviewer_id"] for r in rows if r.get("review", {}).get("verified")]
        reproduced = (attempt["origin"] == "field" and enough and matching and len(rows) == len(sources)
                      and len(reviews) == len(rows) and len(set(reviews)) == 1
                      and all(r["outcome"] in ("verified_improvement", "baseline_retained") for r in rows)
                      and attempt["target_eligibility"] == "eligible"
                      and (attempt["state"] == "completed" or attempt["state"] == outcome == "baseline_retained"))
        attempt.update(outcome=outcome, reason=reason,
                       independently_reproduced=reproduced,
                       baseline_retained=attempt["state"] == "baseline_retained" or outcome == "baseline_retained")
    field = [r for r in results if r["origin"] == "field"]
    def counts(rows):
        return {"attempted_rigs": len({r["rig_id"] for r in rows}), "tasks": len(rows),
                "known_attempted_rooms": len({r["room_id"] for r in rows if r["room_id"] is not None}),
                "unknown_room_tasks": sum(r["room_id"] is None for r in rows),
                "verified_rooms": len({r["room_id"] for r in rows if r["room_id"] is not None and r["outcome"] == "verified_improvement"}),
                "verified_rig_wide_rooms": len({r["room_id"] for r in rows if r["room_id"] is not None and r["outcome"] == "verified_improvement" and r["scope"].get("kind") == "rig"}),
                "independently_reproduced_tasks": sum(r["independently_reproduced"] for r in rows),
                "independently_reproduced_rigs_in_known_rooms": len({r["rig_id"] for r in rows if r["room_id"] is not None
                                                                    and r["scope"].get("kind") == "rig" and r["independently_reproduced"]}),
                "independently_reproduced_rig_wide_rooms": len({r["room_id"] for r in rows if r["room_id"] is not None
                                                                and r["scope"].get("kind") == "rig" and r["independently_reproduced"]}),
                "verified_tasks_unknown_room": sum(r["room_id"] is None and r["outcome"] == "verified_improvement" for r in rows),
                "baseline_retained_tasks": sum(r["baseline_retained"] for r in rows),
                "tasks_with_insufficient_or_stale": sum(
                    r["outcome"] == "insufficient_or_stale" or
                    any(s["outcome"] == "insufficient_or_stale" for s in r["source_results"])
                    for r in rows),
                "target_eligibility_tasks": {key: sum(r["target_eligibility"] == key for r in rows)
                                             for key in ("eligible", "ineligible", "unresolved")},
                "outcomes_by_task": {key: sum(r["outcome"] == key for r in rows)
                                     for key in ("verified_improvement", "baseline_retained", "insufficient_or_stale")},
                "verified_rig_wide": len({r["rig_id"] for r in rows if r["outcome"] == "verified_improvement" and r["scope"].get("kind") == "rig"}),
                "verified_source_scoped_tasks": sum(r["outcome"] == "verified_improvement" and r["scope"].get("kind") == "source" for r in rows)}
    return {"version": "roomeq.pilot-inventory/v1", "field": counts(field),
            "by_rig": {r: counts([x for x in field if x["rig_id"] == r]) for r in sorted({x["rig_id"] for x in field})},
            "by_target": {t: counts([x for x in field if x["target"] == t]) for t in sorted({x["target"] for x in field})},
            "generated_test_attempts": sum(r["origin"] == "generated" for r in results),
            "usability": usability, "attempts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intake", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(json.loads(args.intake.read_text(encoding="utf-8")), args.intake.parent)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
