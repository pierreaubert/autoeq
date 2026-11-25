"""Play the native timing proposals and rebuilt presets against the three fitting positions."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

import large_room_sub_timing as timing


ARMS = (("control", 864, False), ("advance_24_samples", 840, False),
        ("inverted_2_5_ms", 120, True), ("zero_delay_control", 0, False))


def check_refusal(trial, response):
    if trial["selection_passed"] or not trial["selection_reason"]:
        raise ValueError(f"{trial['arm']} lost its recorded correction refusal")
    checks = {c["id"]: c for c in trial["selection_reason"]["gate_checks"] if not c["passed"]}
    if trial["arm"] == "zero_delay_control":
        seat = checks.get("worst_position_regressed")
        if not seat or not seat["observed"] < seat["limit"] or response["protected_cancellation"]:
            raise ValueError("The adverse control must fail seat protection in native and receiver replay")
        return {"gate": seat["id"], "native_observed_db": seat["observed"], "native_limit_db": seat["limit"],
                "receiver_protected_cancellation": response["protected_cancellation"]}

    check = checks.get("routed_crossover:L")
    if not check:
        raise ValueError(f"Missing left-source splice refusal for {trial['arm']}")
    detail = json.loads(check["diagnostic"])
    native = detail["cancellation"]
    receiver = response["cancellation"]["L/lp0"]
    # The native splice uses this reference position. The receiver report also
    # keeps the worst of all positions, which can be on the opposite source.
    if (native["source_channel"] != "L" or native["accepted"]
        or not math.isclose(native["final_db"], receiver["db"], rel_tol=0, abs_tol=0.01)
        or not math.isclose(native["final_worst_frequency_hz"], receiver["hz"], rel_tol=0, abs_tol=1e-6)):
        raise ValueError(f"Native splice evidence differs from receiver playback for {trial['arm']}")
    improvement = native["baseline_db"] - receiver["db"]
    if not (receiver["db"] > check["limit"] and improvement <= detail["baseline_improvement_alternative"]["limit"]):
        raise ValueError(f"Receiver playback does not support the recorded splice refusal for {trial['arm']}")
    return {"gate": check["id"], "source_seat": "L/lp0", "frequency_hz": receiver["hz"],
            "native_cancellation_db": native["final_db"], "receiver_cancellation_db": receiver["db"],
            "configured_reference_db": native["baseline_db"]}


def check(run, destination, receiver):
    report_path = run / "timing-finalization.json"
    report = json.loads(report_path.read_bytes())
    if (report["scenario"], report["variant"], report["sample_rate_hz"], report["seed"],
        report["reserved_responses_read"]) != ("fem_large_multiseat_21", "current", timing.RATE, 424283, 0):
        raise ValueError("Unexpected scenario, preset, sample rate, seed or partition")
    if [(t["arm"], t["sub_delay_samples"], t["sub_polarity_inverted"]) for t in report["trials"]] != list(ARMS):
        raise ValueError("Expected the control, both timing proposals and the zero-delay control")
    frequencies, curves = timing.verified_fitting_curves(run / "inputs", report["fitting_inputs_sha256"], 200)
    destination.mkdir(parents=True)
    checks = []
    for suffix, digest_field in (("", "camilladsp_yaml_sha256"), ("-prepared", "prepared_camilladsp_yaml_sha256")):
        reference = None
        for trial in report["trials"]:
            name = trial["arm"] + suffix
            preset = destination / f"{name}.yaml"
            shutil.copyfile(run / preset.name, preset)
            if timing.digest(preset) != trial[digest_field]:
                raise ValueError(f"{preset.name} differs from the finalizer receipt")
            transfer = timing.render_transfers(preset, receiver, frequencies, destination)
            # Playback already includes the native sub delay. Apply no further rotation.
            combined, deficits = timing.sum_at_seats(transfer, curves, frequencies, timing.REFERENCE_DELAY_MS, False)
            if trial["arm"] == "control":
                reference = combined, deficits
            response = timing.compare(combined, deficits, *reference, timing.weights(frequencies))
            sign = -1 if trial["sub_polarity_inverted"] else 1
            pcm = timing.check_sample_shift(destination, "control" + suffix, name, trial["sub_delay_samples"] - 864, sign)
            refusal = check_refusal(trial, response) if suffix else None
            checks.append({"preset": name, "selection_passed": trial["selection_passed"],
                           "checked_native_refusal": refusal, **pcm, **response})
    result = {
        "native_report_sha256": timing.digest(report_path),
        "receiver": subprocess.check_output([receiver, "--version"], text=True).strip(),
        "fitting_bins_hz": frequencies,
        "checks": checks,
        "receiver_files_sha256": timing.capture_digests(destination),
    }
    (destination / "receiver-check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed native finalizer study")
    parser.add_argument("output", type=Path, help="fresh directory for PCM and the receiver report")
    parser.add_argument("--camilladsp", default="camilladsp")
    args = parser.parse_args()
    receiver = shutil.which(args.camilladsp)
    if not receiver:
        parser.error(f"CamillaDSP executable unavailable: {args.camilladsp}")
    result = check(args.run, args.output, Path(receiver).resolve())
    for trial in result["checks"]:
        print(f"{trial['preset']}  {trial['worst_cancellation_db']:.3f} dB worst cancellation"
              f"  {trial['worst_loss_db']:.3f} dB worst bass loss  {trial['max_error_pcm32']} counts error")


if __name__ == "__main__":
    main()
