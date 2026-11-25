"""Measure the six fitting responses through each captured FEM 5.1 finalization stage."""

import argparse
import array
import cmath
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import large_room_sub_timing as timing
from compare_frozen_routed_playback import capture, capture_impulses


STAGES = ("configured-reference", "optimized-pre-finalization", "full-strength-output-prepared",
          "full-strength-output-post-safety-pre-alignment", "full-strength-output-post-alignment",
          "finalization-result")
FILES = {"L": "left", "R": "right", "C": "center", "SL": "surround_left",
         "SR": "surround_right", "Sub1": "subwoofer"}


def select_curves(trace, receipt):
    fitting = trace / "fitting"
    hashes = {p.name: timing.digest(p) for p in fitting.iterdir()}
    if hashes != receipt["fitting_sha256"]:
        raise ValueError("Fitting inputs changed after graph capture")
    curves = {}
    for output, stem in FILES.items():
        with (fitting / f"{stem}_lp0.csv").open() as stream:
            curves[output] = {
                float(row["freq"]): cmath.rect(10 ** (float(row["spl"]) / 20),
                                               math.radians(float(row["phase"])))
                for row in csv.DictReader(stream)
            }
    return curves


def measured_response(pcm_path, amplitude, outputs, role, record, curves, rate):
    pcm = array.array("i", pcm_path.read_bytes())
    if sys.byteorder != "little":
        pcm.byteswap()
    target = record["target_curve"]
    targets = dict(zip(target["freq"]["data"], target["spl"]["data"], strict=True))
    lo, hi = record["scorecard"]["evaluated_band_hz"]
    # Omit synthetic band-edge samples. Compare stages on exactly the same measured bins.
    grid = [hz for hz in curves["Sub1"] if lo <= hz <= hi and hz in targets]
    response = [0j] * len(grid)
    for index, output in enumerate(outputs):
        samples = pcm[index::len(outputs)]
        last = next((n for n, v in enumerate(reversed(samples)) if v), None)
        if last is None:
            continue
        if output not in (role, "Sub1"):
            raise ValueError(f"Unexpected {role} playback on {output}")
        impulse = [x / amplitude for x in samples[:len(samples) - last]]
        for i, hz in enumerate(grid):
            response[i] += timing.transfer(impulse, hz, rate) * curves[output][hz]
    spl = [20 * math.log10(abs(z)) for z in response]
    residual = [v - targets[hz] for hz, v in zip(grid, spl, strict=True)]
    worst = max(range(len(grid)), key=lambda i: abs(residual[i]))
    return {"frequencies_hz": grid, "spl_db": spl, "phase_deg": [math.degrees(cmath.phase(z)) for z in response],
            "target_rms_db": math.sqrt(sum(w * v ** 2 for w, v in zip(timing.weights(grid), residual))),
            "worst_frequency_hz": grid[worst], "worst_signed_residual_db": residual[worst]}


TRIAL_EVENTS = ("full-strength-output-prepared", "full-strength-output-required-attenuation",
                "full-strength-output-post-safety-pre-alignment",
                "full-strength-output-post-alignment", "full-strength-output-useful-output-replay")


def load_event(stages, name):
    return json.loads((stages / f"{name}.json").read_bytes())


def verify_trial_chain(stages):
    """Every captured stage of the target trial must describe the same proposal.

    The descriptor joins the stages; the playback-graph hashes join prepared to
    required-attenuation (protection does not change the graph yet) and
    post-safety to post-alignment to the replayed graph to the attempted graph
    named by the finalization result.
    """
    events = {name: load_event(stages, name) for name in TRIAL_EVENTS}
    final = load_event(stages, "finalization-result")
    descriptor = events[TRIAL_EVENTS[0]].get("trial_descriptor")
    if descriptor is None:
        raise ValueError("prepared stage carries no trial_descriptor")
    for name, event in events.items():
        if event.get("trial_descriptor") != descriptor:
            raise ValueError(f"{name}: trial_descriptor differs from the prepared stage")
    if final.get("attempted_target_trial_descriptor") != descriptor:
        raise ValueError("finalization-result attempted descriptor differs from the trial stages")

    def playback(name):
        return events[name].get("playback_graph_sha256")

    links = [
        ("prepared==required-attenuation",
         playback("full-strength-output-prepared"),
         playback("full-strength-output-required-attenuation")),
        ("post-safety==post-alignment",
         playback("full-strength-output-post-safety-pre-alignment"),
         playback("full-strength-output-post-alignment")),
        ("post-alignment==replayed",
         playback("full-strength-output-post-alignment"),
         events["full-strength-output-useful-output-replay"].get("replayed_playback_graph_sha256")),
        ("post-alignment==attempted-final",
         playback("full-strength-output-post-alignment"),
         final.get("attempted_target_post_alignment_playback_graph_sha256")),
    ]
    for label, left, right in links:
        if left is None or right is None or left != right:
            raise ValueError(f"playback hash chain broken: {label} ({left!r} != {right!r})")
    return {
        "trial_descriptor": descriptor,
        "attempted_equals_final": final.get("attempted_target_graph_equals_final_playback_graph"),
        "final_playback_graph_sha256": final.get("playback_graph_sha256"),
        "attempted_playback_graph_sha256": final.get(
            "attempted_target_post_alignment_playback_graph_sha256"),
    }


def stage_limits(stages, stage):
    """Active limits and first failed check recorded on a stage event."""
    event = load_event(stages, stage)
    limits = []
    attenuation = event.get("required_attenuation_db_by_output") or {}
    for output, db in sorted(attenuation.items()):
        if db:
            limits.append({"kind": "output_ceiling_attenuation", "output": output,
                           "required_attenuation_db": db,
                           "ceiling_dbfs": event.get("output_ceiling_dbfs")})
    outcome = event.get("alignment_outcome") or {}
    for check in outcome.get("checks") or []:
        if not check.get("passed", True):
            limits.append({"kind": "alignment_check", "check": check})
    return limits


def transition_table(result, stages):
    """One row per consecutive stage transition and logical input.

    ``change_db`` is destination minus source playback target RMS, so a
    positive value is a regression introduced by that transition. The limiting
    input of a transition is the one with the largest regression; the first
    transition whose mean improvement over the configured reference falls is
    where the apparent improvement is first lost.
    """
    replay = load_event(stages, "full-strength-output-useful-output-replay")
    validation_error = replay.get("validation_error")
    rows = []
    mean_improvement = {}
    for stage in STAGES:
        values = [row["improvement_vs_configured_db"]
                  for row in result["stages"][stage]["rows"].values()]
        mean_improvement[stage] = sum(values) / len(values)
    for source, destination in zip(STAGES, STAGES[1:], strict=False):
        limits = stage_limits(stages, destination)
        first_failed = None
        if destination == "finalization-result" and validation_error:
            first_failed = validation_error
            limits = [{"kind": "seat_replay_validation", "error": validation_error}] + limits
        elif limits:
            first_failed = limits[0]["kind"]
        per_role = {}
        for role, after in result["stages"][destination]["rows"].items():
            before = result["stages"][source]["rows"][role]
            per_role[role] = {
                "from_rms_db": before["target_rms_db"],
                "to_rms_db": after["target_rms_db"],
                "change_db": after["target_rms_db"] - before["target_rms_db"],
                "worst_frequency_hz": after["worst_frequency_hz"],
                "worst_signed_residual_db": after["worst_signed_residual_db"],
            }
        limiting = max(per_role, key=lambda role: per_role[role]["change_db"])
        rows.append({
            "from_stage": source,
            "to_stage": destination,
            "from_stage_sha256": result["stages"][source]["capture"]["stage_sha256"],
            "to_stage_sha256": result["stages"][destination]["capture"]["stage_sha256"],
            "to_playback_graph_sha256": result["stages"][destination].get("playback_graph_sha256"),
            "limiting_input": limiting,
            "limiting_change_db": per_role[limiting]["change_db"],
            "mean_improvement_vs_configured_from_db": mean_improvement[source],
            "mean_improvement_vs_configured_to_db": mean_improvement[destination],
            "active_limits": limits,
            "first_failed_check": first_failed,
            "per_input": per_role,
        })
    first_lost = next(
        (row for row in rows
         if row["mean_improvement_vs_configured_to_db"]
         < row["mean_improvement_vs_configured_from_db"] - 0.05),
        None)
    return rows, first_lost


def run(trace, directory, renderer, roomeq, receiver):
    receipt = json.loads((trace / "receipt.json").read_bytes())
    curves = select_curves(trace, receipt)
    stages = trace / "stages"
    replay = json.loads((stages / "full-strength-output-useful-output-replay.json").read_bytes())
    records = {r["logical_input"]: r for r in replay["replay_records"]
               if r["baseline_kind"] == "pre_finalization_optimized_graph_without_eq_correction"
               and r["partition"] == "training" and r["seat_index"] == 0}
    directory.mkdir()
    result = {"trace": receipt, "stages": {}, "receiver": subprocess.check_output(
        [receiver, "--version"], text=True).strip(),
        "trial_chain": verify_trial_chain(stages)}
    for stage in STAGES:
        event = json.loads((stages / f"{stage}.json").read_bytes())
        graph = event["result"]["dsp_graph"]
        routing = graph["metadata"]["bass_management"]["routing_graph"]
        inputs, outputs = routing["input_channels"], routing["output_channels"]
        if set(inputs) != set(records) or set(outputs) != set(FILES):
            raise ValueError("Incomplete fitting inputs or physical outputs")
        folder = directory / stage
        folder.mkdir()
        preset = folder / "preset.yaml"
        source = stages / f"{stage}.json"
        subprocess.run([renderer, "--render-stage", source, preset], check=True, timeout=90)
        playback = capture_impulses(preset, inputs, outputs, receiver)
        playback["stage_sha256"] = timing.digest(source)
        rows = {}
        for i, item in enumerate(playback["captures"]):
            role = item["input"]
            rows[role] = measured_response(folder / item["pcm_file"], (-1)**i * (1 << 26),
                                           outputs, role, records[role], curves, receipt["sample_rate"])
        result["stages"][stage] = {"capture": playback, "rows": rows,
                                   "playback_graph_sha256": event.get("playback_graph_sha256"),
                                   "required_attenuation_db": event.get("required_attenuation_db_by_output")}
    delivered = trace / "delivered.json"
    layout = (receipt["sample_rate"], inputs, outputs)
    published = capture(delivered, timing.digest(delivered), layout, directory / "published", roomeq, receiver)
    result["published"] = published
    if published["captures"] != result["stages"][STAGES[-1]]["capture"]["captures"]:
        raise ValueError("Final-trial playback differs from the exported pipeline return value")
    for trial in result["stages"].values():
        for role, row in trial["rows"].items():
            for label, stage in (("configured", STAGES[0]), ("published", STAGES[-1])):
                reference = result["stages"][stage]["rows"][role]
                row[f"improvement_vs_{label}_db"] = reference["target_rms_db"] - row["target_rms_db"]
    aligned = result["stages"][STAGES[-2]]["rows"]
    for role, row in aligned.items():
        reference = records[role]["delivered_curve"]
        native = dict(zip(reference["freq"]["data"], reference["spl"]["data"], strict=True))
        errors = [abs(level - native[hz]) for hz, level in zip(row["frequencies_hz"], row["spl_db"], strict=True)]
        row["max_native_magnitude_difference_db"] = max(errors)
    transitions, first_lost = transition_table(result, stages)
    result["transitions"] = transitions
    result["first_lost_improvement"] = (
        None if first_lost is None else {
            "from_stage": first_lost["from_stage"], "to_stage": first_lost["to_stage"],
            "limiting_input": first_lost["limiting_input"],
            "limiting_change_db": first_lost["limiting_change_db"],
            "first_failed_check": first_lost["first_failed_check"],
        })
    (directory / "stage-playback.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for row in transitions:
        print(f"{row['from_stage']} -> {row['to_stage']}: limiting {row['limiting_input']} "
              f"{row['limiting_change_db']:+.3f} dB, mean improvement vs configured "
              f"{row['mean_improvement_vs_configured_from_db']:+.3f} -> "
              f"{row['mean_improvement_vs_configured_to_db']:+.3f} dB, "
              f"first failed: {row['first_failed_check']}")
    for role, row in aligned.items():
        if row["max_native_magnitude_difference_db"] > 0.05:
            raise ValueError(f"{role}: native and receiver differ by {row['max_native_magnitude_difference_db']:.3f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--renderer", type=Path, required=True, help="fem_cinema_trace example binary")
    parser.add_argument("--roomeq", type=Path, required=True, help="production exporter for the delivered graph")
    parser.add_argument("--camilladsp", default="camilladsp")
    args = parser.parse_args()
    binary = shutil.which(args.camilladsp)
    if not binary:
        parser.error("CamillaDSP executable unavailable")
    run(args.trace.resolve(), args.destination.resolve(), args.renderer.resolve(), args.roomeq.resolve(), binary)
