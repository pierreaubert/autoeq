#!/usr/bin/env python3
"""Compare historical level references on the same acoustic QA playback curves."""

import argparse
import cmath
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from .src.frozen_output_loss import check_output_loss, check_fixture_coverage, read_bound_graph, weights
else:
    from src.frozen_output_loss import check_output_loss, check_fixture_coverage, read_bound_graph, weights


def percentile(values, q):
    values = sorted(values)
    if not values:
        raise ValueError("no score samples")
    if q == 0.5 and len(values) % 2 == 0:
        i = len(values) // 2
        return (values[i - 1] + values[i]) / 2
    return values[math.ceil((len(values) - 1) * q)]


def score_rows(rows, band, convention, identity=False, bass_hz=200.0, flat_target_db=None):
    if flat_target_db is not None and not math.isfinite(flat_target_db):
        raise ValueError("target level must be finite")
    pre_rms, post_rms, post_abs, details = [], [], [], []
    for row in rows:
        before, after = row["baseline"], row["delivered"]
        freq = before["freq"]["data"]
        if freq != after["freq"]["data"]:
            raise ValueError("baseline and delivered grids differ; do not compare by index")
        a, b = before["spl"]["data"], after["spl"]["data"]
        if len(a) != len(freq) or len(b) != len(freq):
            raise ValueError("invalid curve dimensions")
        indices = [i for i, f in enumerate(freq) if band[0] <= f <= band[1]]
        fs = [freq[i] for i in indices]
        raw_pre = [a[i] for i in indices]
        raw_post = [a[i] if identity else b[i] for i in indices]
        if not all(math.isfinite(x) for x in fs + raw_pre + raw_post):
            raise ValueError("nonfinite samples")
        w = weights(fs)
        weighted_mean = lambda xs: sum(x * wi for x, wi in zip(xs, w))
        if convention == "august_unweighted_independent":
            ref_pre, ref_post = sum(raw_pre) / len(raw_pre), sum(raw_post) / len(raw_post)
        elif convention == "weighted_independent":
            ref_pre, ref_post = weighted_mean(raw_pre), weighted_mean(raw_post)
        elif convention == "fixed_pre":
            ref_pre = ref_post = weighted_mean(raw_pre)
        else:
            raise ValueError("unknown convention")
        pre = [x - ref_pre for x in raw_pre]
        post = [x - ref_post for x in raw_post]
        rms = lambda xs: math.sqrt(sum(wi * x * x for wi, x in zip(w, xs)))
        pr, po = rms(pre), rms(post)
        pre_rms.append(pr)
        post_rms.append(po)
        post_abs.extend(abs(v) for v in post)
        delta = [v - u for u, v in zip(raw_pre, raw_post)]
        losses = [max(0.0, -v) for v in delta]
        bass = [i for i, f in enumerate(fs) if f <= bass_hz]
        bw = weights([fs[i] for i in bass]) if len(bass) >= 2 else []
        bass_loss = math.sqrt(sum(wi * losses[i] ** 2 for wi, i in zip(bw, bass))) if bw else None
        k = max(range(len(losses)), key=losses.__getitem__)
        details.append({"input": row["logical_input"], "seat": row["seat_index"], "pre_rms_db": pr,
                        "post_rms_db": po, "mean_change_db": weighted_mean(delta),
                        "unexplained_loss_rms_db": rms(losses), "bass_loss_rms_db": bass_loss,
                        "worst_loss_db": losses[k], "worst_loss_hz": fs[k],
                        "delta_at_samples": {str(hz): delta[min(range(len(fs)), key=lambda i: abs(fs[i] - hz))] for hz in (30, 60, 100, 200, 400)}})
        if flat_target_db is not None:
            # Match the target-aware useful-output policy with zero authorized
            # trim. Use the same declared level in both arms and at every seat.
            losses_to_target = [
                max(0.0, min(a, flat_target_db) - b)
                if abs(b - flat_target_db) > abs(a - flat_target_db) else 0.0
                for a, b in zip(raw_pre, raw_post)
            ]
            shortfall = [max(0.0, flat_target_db - b) for b in raw_post]
            details[-1]["flat_target_output"] = {
                "reference_level_db": flat_target_db,
                "permitted_gain_db": 0.0,
                "unexplained_loss_rms_db": rms(losses_to_target),
                "bass_unexplained_loss_rms_db": (
                    math.sqrt(sum(wi * losses_to_target[i] ** 2 for wi, i in zip(bw, bass)))
                    if bw else None
                ),
                "post_shortfall_rms_db": rms(shortfall),
            }
    return {"pre_rms_median_db": percentile(pre_rms, 0.5), "post_rms_median_db": percentile(post_rms, 0.5),
            "improvement_median_db": percentile(pre_rms, 0.5) - percentile(post_rms, 0.5),
            "post_p95_db": percentile(post_abs, 0.95), "seats": details}


def rescore(report, scenario_id, bass_hz=200.0, flat_target_db=None):
    scenario = next(s for s in report["scenarios"] if s["id"] == scenario_id)
    band = scenario["scorecard"]["evaluated_band_hz"]
    frozen = scenario["playback_evidence"]
    serialized = json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    result = {"scenario": scenario_id, "input_inventory_sha256": report.get("input_inventory_sha256"),
              "frozen_playback_sha256": hashlib.sha256(serialized).hexdigest(),
              "graph_identity": None, "band_hz": band, "bass_band_high_hz": bass_hz, "held_out_evidence_status": scenario.get("held_out_evidence_status"),
              "source_rustc": report.get("rustc_version"), "partitions": {}}
    for partition in ("training", "held_out"):
        rows = [r for r in frozen if r["partition"] == partition]
        if not rows:
            continue
        result["partitions"][partition] = {
            convention: score_rows(rows, band, convention, bass_hz=bass_hz)
            for convention in ("august_unweighted_independent", "weighted_independent")
        }
        for name, identity in (("fixed_pre", False), ("identity_fixed_pre", True)):
            result["partitions"][partition][name] = score_rows(
                rows, band, "fixed_pre", identity=identity, bass_hz=bass_hz,
                flat_target_db=flat_target_db,
            )
        observed = scenario["scorecard"].get(partition)
        if observed is not None:
            current = result["partitions"][partition]["fixed_pre"]
            for actual, recorded in (("pre_rms_median_db", "pre_weighted_rms_median_db"),
                                     ("post_rms_median_db", "post_weighted_rms_median_db"),
                                     ("post_p95_db", "post_p95_abs_residual_db")):
                if not math.isclose(current[actual], observed[recorded], rel_tol=0.0, abs_tol=1e-8):
                    raise ValueError(f"{partition} {actual}: independent score does not match QA report")
    return result



def peak_response_db(frequency, sample_rate, filt):
    if filt.get("filter_type") != "peak":
        raise ValueError("unsupported EQ filter in graph")
    center, q, gain = filt["freq"], filt["q"], filt["db_gain"]
    if not (0 < frequency < sample_rate / 2 and 0 < center < sample_rate / 2 and q > 0):
        raise ValueError("invalid peak filter frequency or Q")
    amp = 10 ** (gain / 40)
    omega = 2 * math.pi * center / sample_rate
    alpha = math.sin(omega) / (2 * q)
    z = cmath.exp(-2j * math.pi * frequency / sample_rate)
    numerator = (1 + alpha * amp) - 2 * math.cos(omega) * z + (1 - alpha * amp) * z * z
    denominator = (1 + alpha / amp) - 2 * math.cos(omega) * z + (1 - alpha / amp) * z * z
    return 20 * math.log10(abs(numerator / denominator))


def attribute_graph(report, scenario_id, sample_rate, comparison_graph=None, report_directory=Path(".")):
    scenario = next(s for s in report["scenarios"] if s["id"] == scenario_id)
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("graph sample rate must be positive and finite")
    recorded_rate = scenario.get("sample_rate_hz")
    if recorded_rate is not None and recorded_rate != sample_rate:
        raise ValueError(f"graph sample rate differs from the recorded {recorded_rate:g} Hz")
    if comparison_graph is None:
        binding = scenario.get("frozen_graph")
        if not isinstance(binding, dict):
            raise ValueError("report does not contain a frozen graph binding")
        _, raw = read_bound_graph(binding, report_directory)
        provenance = "report_bound"
    else:
        raw = comparison_graph.read_bytes()
        binding = {"bundle_path": str(comparison_graph), "bundle_json_sha256": hashlib.sha256(raw).hexdigest()}
        provenance = "external_comparison_not_report_bound"
    graph = json.loads(raw)
    low, high = scenario["scorecard"]["evaluated_band_hz"]
    output = []
    for row in scenario["playback_evidence"]:
        if row["partition"] != "training":
            continue
        freq = row["baseline"]["freq"]["data"]
        if freq != row["delivered"]["freq"]["data"]:
            raise ValueError("baseline and delivered grids differ")
        channel = row["logical_input"]
        plugins = graph["channels"][channel]["plugins"]
        gains, filters = [], []
        for plugin in plugins:
            kind, params = plugin["plugin_type"], plugin["parameters"]
            if kind == "eq":
                filters.extend(dict(f, plugin_label=params.get("label")) for f in params["filters"])
            elif kind == "gain":
                if params.get("room_eq_safety_gain") is True or params.get("label") in ("post_dsp_output_headroom_safety", "final_channel_level_alignment"):
                    gains.append({"label": params.get("label"), "gain_db": params["gain_db"], "in_baseline": True})
                elif params.get("room_eq_correction_gain") is True:
                    gains.append({"label": params.get("label"), "gain_db": params["gain_db"], "in_baseline": False})
                else:
                    raise ValueError("unclassified gain; inspect replay baseline before attributing")
            elif kind == "delay":
                if params.get("mix") != 1.0 or params.get("feedback") != 0.0 or params.get("lfo_depth_ms") != 0.0:
                    raise ValueError("delay is not a pure unity-magnitude delay")
            else:
                raise ValueError(f"unsupported plugin in graph: {kind}")
        indices = [i for i, f in enumerate(freq) if low <= f <= high]
        pre, post = row["baseline"]["spl"]["data"], row["delivered"]["spl"]["data"]
        correction_gain = sum(g["gain_db"] for g in gains if not g["in_baseline"])
        errors = []
        for i in indices:
            expected = correction_gain + sum(peak_response_db(freq[i], sample_rate, f) for f in filters)
            errors.append(abs(expected - (post[i] - pre[i])))
        mismatch = max(errors)
        if mismatch > 1e-5:
            raise ValueError(f"{channel} graph does not match recorded playback: {mismatch} dB")
        worst = max(indices, key=lambda i: pre[i] - post[i])
        points = []
        selected = sorted({worst, *(min(indices, key=lambda i: abs(freq[i] - hz)) for hz in (53, 100))})
        for i in selected:
            contributions = [{"plugin_label": f.get("plugin_label"), "center_hz": f["freq"], "filter_gain_db": f["db_gain"],
                              "response_db": peak_response_db(freq[i], sample_rate, f)} for f in filters]
            points.append({"frequency_hz": freq[i], "observed_change_db": post[i] - pre[i],
                           "correction_gain_db": correction_gain, "peak_filter_contributions": contributions})
        output.append({"channel": channel, "gains": gains, "points": points,
                       "max_grid_mismatch_db": mismatch, "validated_bins": len(indices)})
    return {"graph": binding, "provenance": provenance, "sample_rate_hz": sample_rate, "channels": output}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="acoustic JSON or log containing a JSON report")
    parser.add_argument("scenario", nargs="?", help="scenario ID; omit with --check-output-loss to check the full report")
    parser.add_argument("--bass-hz", type=float, default=200.0)
    parser.add_argument("--flat-target-level-db", type=float,
                        help="compare output against this fixed flat target on the input level scale, with zero permitted trim")
    parser.add_argument("--graph-sample-rate-hz", type=float)
    parser.add_argument("--comparison-graph", type=Path, help="compare an external graph without claiming report identity")
    parser.add_argument("--check-output-loss", action="store_true",
                        help="verify all per-seat loss metrics and worst seats against each retained preset")
    args = parser.parse_args()
    text = args.report.read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):
        content = text.lstrip()
    else:
        start = re.search(r"^\{\s*$", text, re.MULTILINE)
        if start is None:
            raise ValueError("no JSON report found")
        content = text[start.start():]
    report, _ = json.JSONDecoder().raw_decode(content)
    if args.check_output_loss:
        if any(v is not None for v in (args.comparison_graph, args.flat_target_level_db, args.graph_sample_rate_hz)) or args.bass_hz != 200.0:
            parser.error("--check-output-loss uses the retained graph, target, and 200 Hz bass split")
        scenarios = report.get("scenarios", [])
        if not scenarios or report.get("scenario_count") != len(scenarios):
            parser.error("output-loss verification requires a complete acoustic corpus report")
        results = {}
        for scenario in scenarios:
            name = scenario["id"]
            if args.scenario and name != args.scenario:
                continue
            if name in results:
                parser.error(f"duplicate scenario {name}")
            if "fixed_level_output_loss" not in scenario:
                parser.error("this report predates fixed-level output loss; rerun the scenario with --graph-dir")
            variants = {"current": check_output_loss(scenario, args.report.parent)}
            if scenario.get("candidate") is not None:
                variants["candidate"] = check_output_loss(scenario["candidate"], args.report.parent)
            check_fixture_coverage(scenario, variants)
            results[name] = variants
        if not results:
            parser.error(f"scenario {args.scenario} is missing")
        print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))
        return
    if args.scenario is None:
        parser.error("provide a scenario ID for historical level or graph attribution")
    result = rescore(report, args.scenario, args.bass_hz, args.flat_target_level_db)
    if args.comparison_graph is not None and args.graph_sample_rate_hz is None:
        parser.error("--comparison-graph requires --graph-sample-rate-hz")
    if args.graph_sample_rate_hz is not None:
        result["graph_attribution"] = attribute_graph(
            report, args.scenario, args.graph_sample_rate_hz, args.comparison_graph, args.report.parent
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
