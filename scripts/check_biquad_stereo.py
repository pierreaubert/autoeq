#!/usr/bin/env python3
"""Play the CLI's normalized stereo preset and compare it with the original filter specifications."""

import argparse
import cmath
import copy
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

from src.biquad_reference import native_impulse, transfer


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/roomeq-export/tests/harness_fixtures/biquad_stereo_graph.json"
PORTS = {"left": "L", "right": "R"}
LEVELS = {"left": 0.375, "right": -0.625}
RATES = (44_100, 48_000, 96_000)
FRAMES = 8192
PROBES_HZ = (61, 375, 735, 1277, 2300, 3300, 7703, 16_001)
SAMPLE_TOL = 2e-11
COMPLEX_TOL = 2e-10
TIMING_TOL_MS = 1e-9
TIMING_PROBES_HZ = (730, 740)
EXTRA_DELAY_MS = {"left": 0.013, "right": 0.031}
CONVENTION = "H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def delayed(samples, milliseconds, rate):
    frames = milliseconds * rate / 1000
    require(math.isfinite(frames) and 0 <= frames < len(samples)
            and abs(frames - round(frames)) < 1e-9, "fixture requires a whole-sample total delay")
    count = round(frames)
    return [0.0] * count + samples[:len(samples) - count]


def reference_filter(samples, spec, rate):
    """Integrate the prewarped second-order prototype using two trapezoidal integrators."""
    kind = spec["filter_type"]
    require(kind in ("lowpass", "highpass", "allpass", "peak"), f"unsupported reference filter {kind}")
    g = math.tan(math.pi * spec["freq"] / rate)
    amplitude = 10 ** (spec["db_gain"] / 40) if kind == "peak" else 1.0
    damping = 1 / (spec["q"] * amplitude)
    scale = 1 / (1 + g * (g + damping))
    state_band = state_low = 0.0
    for i, x in enumerate(samples):
        band = scale * (state_band + g * (x - state_low))
        low = state_low + g * band
        state_band = 2 * band - state_band
        state_low = 2 * low - state_low
        if kind == "lowpass":
            samples[i] = low
        elif kind == "highpass":
            samples[i] = x - damping * band - low
        elif kind == "allpass":
            samples[i] = x - 2 * damping * band
        else:
            samples[i] = x + (amplitude ** 2 - 1) * damping * band


def reference_chain(chain, rate):
    samples = [1.0] + [0.0] * (FRAMES - 1)
    delay_ms = 0.0
    for plugin in chain["plugins"]:
        kind, params = plugin["plugin_type"], plugin["parameters"]
        if kind == "eq":
            for spec in params["filters"]:
                reference_filter(samples, spec, rate)
        elif kind == "gain":
            scale = 10 ** (params["gain_db"] / 20)
            samples = [x * scale for x in samples]
        elif kind == "delay":
            delay_ms += params["delay_ms"]
        else:
            raise ValueError(f"unsupported reference stage {kind}")
    return samples, delay_ms


def read_channels(document, rate):
    require(document["format"] == "roomeq_normalized_biquad_coefficients"
            and document["version"] == 1 and document["sample_rate_hz"] == rate
            and document["coefficient_convention"] == CONVENTION, "wrong coefficient header")
    channels = document["channels"]
    require(sorted(ch["channel"] for ch in channels) == sorted(PORTS.values())
            and sorted(ch["source_channel"] for ch in channels) == sorted(PORTS),
            "preset does not bind both stereo ports exactly once")
    playback = {}
    for ch in channels:
        sections = ch["sections"]
        for index, section in enumerate(sections):
            require(section["section_index"] == index and section["order"] == 2
                    and section["a0"] == 1 and all(math.isfinite(section[key])
                    for key in ("a1", "a2", "b0", "b1", "b2")), "invalid normalized section")
        samples = native_impulse(sections, FRAMES)
        preamp = 10 ** (ch["preamp_gain_db"] / 20)
        samples = [x * preamp for x in samples]
        require(all(map(math.isfinite, samples)), "receiver produced nonfinite PCM")
        playback[ch["channel"]] = (ch["source_channel"], samples, ch["delay_ms"])
    return playback


def measure(document, references, rate):
    playback = {port: (source, delayed(samples, milliseconds, document["sample_rate_hz"]))
                for port, (source, samples, milliseconds) in read_channels(document, rate).items()}
    paths = {}
    for stimulus, level in LEVELS.items():
        for source, output in PORTS.items():
            input_port, samples = playback[output]
            actual = [v * (level if input_port == stimulus else 0.0) for v in samples]
            expected = [v * (level if source == stimulus else 0.0) for v in references[source]]
            errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
            worst = max(range(FRAMES), key=errors.__getitem__)
            tones = [(transfer(actual, f, rate), transfer(expected, f, rate)) for f in PROBES_HZ]
            worst_tone = max(range(len(tones)), key=lambda i: abs(tones[i][0] - tones[i][1]))
            measured, reference = tones[worst_tone]
            paths[f"{stimulus}->{output}"] = {
                "max_sample_error": errors[worst], "worst_frame": worst,
                "actual_sample": actual[worst], "reference_sample": expected[worst],
                "first_nonzero_frame": next((i for i, x in enumerate(actual) if x != 0.0), None),
                "max_complex_error": abs(measured - reference), "worst_probe_hz": PROBES_HZ[worst_tone],
                "actual_complex": [measured.real, measured.imag], "reference_complex": [reference.real, reference.imag],
                "max_magnitude_error": max(abs(abs(a) - abs(b)) for a, b in tones),
            }
    return paths


def matches(path):
    return path["max_sample_error"] <= SAMPLE_TOL and path["max_complex_error"] <= COMPLEX_TOL


def mutations(document):
    changed = copy.deepcopy(document)
    right = next(ch for ch in changed["channels"] if ch["channel"] == "R")
    right["sections"][0]["a1"] *= -1
    yield "feedback-sign", changed, {"right->R"}

    changed = copy.deepcopy(document)
    left, right = sorted(changed["channels"], key=lambda ch: ch["channel"])
    for key in ("preamp_gain_db", "delay_ms", "sections"):
        left[key], right[key] = right[key], left[key]
    yield "swapped-chains", changed, {"left->L", "right->R"}

    changed = copy.deepcopy(document)
    right = next(ch for ch in changed["channels"] if ch["channel"] == "R")
    for key in ("b0", "b1", "b2"):
        right["sections"][0][key] *= -1
    yield "reversed-polarity", changed, {"right->R"}


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def convert(binary, graph, rate, destination):
    return subprocess.run([binary, "--convert", graph, "--export-format", "coefficients",
                           "--sample-rate", str(rate), "--export-path", destination],
                          capture_output=True, text=True, timeout=60)


def delay_phase(document, references, rate):
    """Use ideal delay phase at the probes without assuming a receiver interpolation kernel."""
    errors, measured_delays = {}, {}
    for output, (source, samples, ms) in read_channels(document, rate).items():
        require(PORTS[source] == output, "fractional-delay preset changed port identity")
        reference, base_ms = references[source]
        expected_ms = base_ms + EXTRA_DELAY_MS[source]
        deviations = []
        timing = []
        for f in (*PROBES_HZ, *TIMING_PROBES_HZ):
            radians_per_ms = -math.tau * f / 1000
            actual = transfer(samples, f, rate) * cmath.exp(1j * radians_per_ms * ms)
            filter_only = transfer(reference, f, rate)
            expected = filter_only * cmath.exp(1j * radians_per_ms * expected_ms)
            deviations.append(abs(actual - expected))
            if f in TIMING_PROBES_HZ:
                timing.append(actual / filter_only)
        errors[output] = max(deviations)
        # A 10 Hz separation resolves delays within ±50 ms, covering the complete fixture.
        delta_hz = TIMING_PROBES_HZ[1] - TIMING_PROBES_HZ[0]
        measured_delays[output] = -1000 * cmath.phase(timing[1] / timing[0]) / (math.tau * delta_hz)
    return {"max_complex_error": errors, "measured_delay_ms": measured_delays,
            "common_delay_ms": min(measured_delays.values()),
            "left_minus_right_ms": measured_delays["L"] - measured_delays["R"]}


def verify_rate(binary, directory, graph, rate):
    preset = directory / f"stereo-{rate}.biquads.json"
    result = convert(binary, directory / "stereo.json", rate, preset)
    require(result.returncode == 0, result.stderr)
    document = json.loads(preset.read_bytes())
    chains = {name: reference_chain(chain, rate) for name, chain in graph["channels"].items()}
    references = {name: delayed(samples, ms, rate) for name, (samples, ms) in chains.items()}
    healthy = measure(document, references, rate)
    require(all(map(matches, healthy.values())), f"{rate} Hz preset disagrees with reference: {healthy}")
    for channel in document["channels"]:
        source, port = channel["source_channel"], channel["channel"]
        filters = [band for plugin in graph["channels"][source]["plugins"] if plugin["plugin_type"] == "eq"
                   for band in plugin["parameters"]["filters"]]
        expected_order = [(f["filter_type"], f["freq"], f["q"], f["db_gain"]) for f in filters]
        listed = [(s["filter_type"], s["frequency_hz"], s["q"], s["gain_db"]) for s in channel["sections"]]
        require(listed == expected_order, f"{source} stage descriptions changed order or settings")
        for stimulus in LEVELS:
            expected_frame = round(chains[source][1] * rate / 1000) if source == stimulus else None
            require(healthy[f"{stimulus}->{port}"]["first_nonzero_frame"] == expected_frame,
                    f"{stimulus}->{port} expected first signal at {expected_frame} at {rate} Hz")

    reordered = {**document, "channels": list(reversed(document["channels"]))}
    require(measure(reordered, references, rate) == healthy, "receiver used array order for channel identity")
    controls = {}
    for name, changed, expected_failures in mutations(document):
        path = directory / f"{name}-{rate}.biquads.json"
        write_json(path, changed)
        paths = measure(json.loads(path.read_bytes()), references, rate)
        failures = {key for key, trace in paths.items() if not matches(trace)}
        require(failures == expected_failures, f"{name} at {rate} Hz changed unexpected paths: {paths}")
        for key in failures:
            require(paths[key]["max_sample_error"] > 0.001 and paths[key]["max_complex_error"] > 0.01,
                    f"{name} had no clear signed error on {key}")
        if name == "reversed-polarity":
            require(paths["right->R"]["max_magnitude_error"] < COMPLEX_TOL,
                    "polarity control changed the magnitude response")
        controls[name] = paths
    require(set(controls) == {"feedback-sign", "swapped-chains", "reversed-polarity"},
            "missing a required stereo PCM control")
    return {"preset": preset.name, "preset_sha256": hashlib.sha256(preset.read_bytes()).hexdigest(),
            "paths": healthy, "controls": controls, "ideal_delay_phase": verify_delays(binary, directory, chains, rate)}


def verify_delays(binary, directory, chains, rate):
    fractional = directory / f"fractional-{rate}.biquads.json"
    result = convert(binary, directory / "fractional.json", rate, fractional)
    require(result.returncode == 0, result.stderr)
    document = json.loads(fractional.read_bytes())
    # Phase probes alone cannot distinguish delays a whole number of cycles apart.
    for channel in document["channels"]:
        source = channel["source_channel"]
        expected_ms = chains[source][1] + EXTRA_DELAY_MS[source]
        require(abs(channel["delay_ms"] - expected_ms) <= TIMING_TOL_MS,
                f"{source} expected {expected_ms} ms in the fractional preset")
    phase = delay_phase(document, chains, rate)
    require(all(e <= COMPLEX_TOL for e in phase["max_complex_error"].values()), f"fractional delay changed: {phase}")
    for source, port in PORTS.items():
        require(abs(phase["measured_delay_ms"][port] - (chains[source][1] + EXTRA_DELAY_MS[source])) <= TIMING_TOL_MS,
                f"measured {port} delay differs from the source at {rate} Hz: {phase}")
    changed = copy.deepcopy(document)
    left = next(ch for ch in changed["channels"] if ch["channel"] == "L")
    left["delay_ms"] = round(left["delay_ms"] * rate / 1000) * 1000 / rate
    rounded = directory / f"rounded-delay-{rate}.biquads.json"
    write_json(rounded, changed)
    rounding = delay_phase(json.loads(rounded.read_bytes()), chains, rate)
    require(rounding["max_complex_error"]["L"] > 0.01 and rounding["max_complex_error"]["R"] <= COMPLEX_TOL,
            f"rounding escaped the delay-phase check at {rate} Hz: {rounding}")

    for channel in document["channels"]:
        channel["delay_ms"] += 1000 / rate
    shifted = directory / f"common-delay-{rate}.biquads.json"
    write_json(shifted, document)
    common = delay_phase(json.loads(shifted.read_bytes()), chains, rate)
    require(abs(common["left_minus_right_ms"] - phase["left_minus_right_ms"]) <= TIMING_TOL_MS
            and abs(common["common_delay_ms"] - phase["common_delay_ms"] - 1000 / rate) <= TIMING_TOL_MS,
            f"a one-sample common shift escaped the timing check at {rate} Hz: {common}")
    return {"preset": fractional.name, "preset_sha256": hashlib.sha256(fractional.read_bytes()).hexdigest(),
            "added_delay_ms": EXTRA_DELAY_MS, "reference_comparison": phase,
            "rounded_left": rounding, "one_sample_common_shift": common}


def verify_refusals(binary, directory, graph, preset):
    # Each attempt targets the actual working stereo file from the healthy run.
    previous = preset.read_bytes()
    refusals = {}
    for name, stage, parameters, count, diagnostic in (
        ("limiter", "limiter", {}, 1, "runtime sub-output limiter"),
        ("section-overflow", "eq", {"filters": [
            {"filter_type": "peak", "freq": 750, "q": 1e-310, "db_gain": -6.25}]}, 1, "section 0"),
        ("gain-overflow", "gain", {"gain_db": 1e308}, 2, "gain_db"),
        ("delay-overflow", "delay", {"delay_ms": 1e308}, 2, "delay_ms"),
    ):
        changed = copy.deepcopy(graph)
        changed["channels"]["left"]["plugins"] = [{"plugin_type": stage, "parameters": parameters}] * count
        source = directory / f"refused-{name}.json"
        write_json(source, changed)
        result = convert(binary, source, 48_000, preset)
        # The normal CLI log names the input file, which also contains the case name.
        _, _, message = result.stderr.partition("Error: ")
        message = message.strip()
        require(result.returncode != 0 and diagnostic in message and preset.read_bytes() == previous,
                f"{name} must refuse and preserve {preset.name}: {result.stderr}{result.stdout}")
        refusals[name] = {"exit_code": result.returncode, "diagnostic": message}
    return refusals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roomeq", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "target/qa/biquad-stereo")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
    print(f"Coefficient playback evidence in {directory}", flush=True)
    binary = args.roomeq.resolve(strict=True)
    version = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True, timeout=60)
    source = FIXTURE.read_bytes()
    (directory / "stereo.json").write_bytes(source)
    graph = json.loads(source)
    fractional_graph = copy.deepcopy(graph)
    for source_name, ms in EXTRA_DELAY_MS.items():
        fractional_graph["channels"][source_name]["plugins"].append(
            {"plugin_type": "delay", "parameters": {"delay_ms": ms}})
    write_json(directory / "fractional.json", fractional_graph)
    rates = {rate: verify_rate(binary, directory, graph, rate) for rate in RATES}
    refusals = verify_refusals(binary, directory, graph, directory / rates[48_000]["preset"])
    write_json(directory / "playback.json", {
        "roomeq_version": version.stdout.strip(), "source_sha256": hashlib.sha256(source).hexdigest(),
        "frames_per_impulse": FRAMES, "stimulus_amplitude": LEVELS, "probe_frequencies_hz": PROBES_HZ,
        "sample_tolerance": SAMPLE_TOL, "complex_tolerance": COMPLEX_TOL,
        "timing_probes_hz": TIMING_PROBES_HZ, "timing_tolerance_ms": TIMING_TOL_MS,
        "rates": rates, "refusals": refusals,
    })
    print(f"{len(rates)} stereo PCM presets and {len(rates)} fractional-delay phase comparisons passed. "
          f"Detected {sum(len(r['controls']) for r in rates.values())} PCM controls and {len(rates)} "
          f"rounded delays. Recovered a one-sample common shift at each rate. "
          f"All {len(refusals)} refusals preserved the previous preset.")


if __name__ == "__main__":
    main()
