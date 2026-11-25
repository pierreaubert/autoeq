"""Pack the published RoomEQ examples or exercise exactly what the user downloads."""

import argparse
import difflib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from check_roomeq_example_report import check_visible_scores
from roomeq_quickstart_report import PLACEMENT, render as render_example_report


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples" / "roomeq"
DOWNLOAD = ROOT / "examples" / "roomeq.zip"
CHANNELS = {"stereo": {"left", "right"}, "2.1": {"L", "R", "Sub1"}}

# The receiver check ships with the example and also exercises the wizard's exports.
sys.path.insert(0, str(SOURCE))
from check_playback import IMPULSE_AMPLITUDE, check_playback


def source_files():
    # Build from a fixed inventory so a user's local solve cannot enter the download.
    names = ["README.md", "stereo.json", "2.1.json", "results.html", "reference-2.1.yaml", "check_playback.py"]
    names.extend(f"measurements/{speaker}.csv" for speaker in ("left", "right", "sub"))
    return {f"roomeq/{name}": (SOURCE / name).read_bytes() for name in sorted(names)}


def pack():
    with tempfile.TemporaryDirectory(dir=DOWNLOAD.parent) as temp:
        staged = Path(temp) / DOWNLOAD.name
        with ZipFile(staged, "w") as archive:
            for name, data in source_files().items():
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED)
        staged.replace(DOWNLOAD)


def run(program, args, cwd, expected=0):
    result = subprocess.run(
        [str(program), *args], cwd=cwd, text=True, capture_output=True, timeout=180
    )
    if result.returncode != expected:
        raise RuntimeError(
            f"{program.name} {shlex.join(args)} exited {result.returncode}\n"
            f"{result.stdout[-1500:]}\n{result.stderr[-3000:]}"
        )
    return result.stdout + result.stderr


def read_commands(guide):
    commands = []
    for block in re.findall(r"^```sh\n(.*?)^```$", guide, re.MULTILINE | re.DOTALL):
        for line in block.strip().splitlines():
            name, *args = shlex.split(line)
            if name != "roomeq" and (name, args) != ("python3", ["check_playback.py"]):
                raise ValueError(f"unexpected command in quick-start instructions: {line}")
            commands.append((name, args))
    return commands


def check_graph(graph_path, layout):
    graph = json.loads(graph_path.read_text())
    if set(graph["channels"]) != CHANNELS[layout]:
        raise AssertionError(f"{layout}: wrong physical outputs")
    acceptance = graph["metadata"]["correction_acceptance"]
    if not acceptance["accepted"] or acceptance["outcome"] != "accepted":
        raise AssertionError(f"{layout}: generated reference case lost its accepted correction")
    if not acceptance["acoustic_quality"]["final_seats"]:
        raise AssertionError(f"{layout}: missing seat results")
    if layout == "2.1":
        routes = graph["metadata"]["bass_management"]["routing_graph"]["routes"]
        mappings = {(r["source_channel"], r["destination"]) for r in routes}
        required = {("L", "L"), ("R", "R"), ("L", "Sub1"), ("R", "Sub1")}
        if not required <= mappings:
            raise AssertionError(f"2.1: missing routes {required - mappings}")
    inputs = sorted(row["logical_input"] for row in acceptance["acoustic_quality"]["final_seats"])
    headline = " ".join(graph["metadata"]["playback_summary"]["headlines"])
    if "2/2 training input/position checks" not in headline or any(f"{name} 1/1" not in headline for name in inputs):
        raise AssertionError(f"{layout}: the one-position stereo example lost its per-input coverage: {headline}")
    return graph


def compare_reference_playback(reference, fresh):
    # Absolute sample error relative to the input impulse. Compare every output and the full tail.
    for source, (recorded, current) in enumerate(zip(reference, fresh, strict=True)):
        for index, (actual, expected) in enumerate(zip(recorded, current, strict=True)):
            for destination, (a, b) in enumerate(zip(actual, expected, strict=True)):
                if abs(a - b) > 0.0001 * IMPULSE_AMPLITUDE:
                    raise AssertionError(f"Distributed 2.1 preset differs from fresh solve on input {source + 1}, "
                                         f"output {destination + 1}, frame {index}: {a} vs {b}")


def refresh_preview(binary, backend):
    with tempfile.TemporaryDirectory(prefix="roomeq-preview-") as temp:
        directory = Path(temp)
        shutil.copyfile(SOURCE / "2.1.json", directory / "2.1.json")
        shutil.copytree(SOURCE / "measurements", directory / "measurements")
        run(binary, ["--config", "2.1.json", "--output", "2.1-dsp.json"], directory)
        graph = check_graph(directory / "2.1-dsp.json", "2.1")
        run(binary, ["--convert", "2.1-dsp.json", "--export-format", "camilladsp",
                     "--export-path", "reference-2.1.yaml"], directory)
        preset = directory / "reference-2.1.yaml"
        run(backend, ["--check", preset.name], directory)
        check_playback(backend, preset, "2.1")
        data = preset.read_bytes()
        report = render_example_report(graph, json.loads((directory / "2.1.json").read_text()), data)
        check_visible_scores(report, graph, PLACEMENT)
        (SOURCE / preset.name).write_bytes(data)
        (SOURCE / "results.html").write_text(report, encoding="utf-8")
        pack()


def check_incomplete_handoff(binary, directory, export_args):
    graph = directory / export_args[export_args.index("--convert") + 1]
    preset = directory / export_args[export_args.index("--export-path") + 1]
    assets = graph.with_name(f"{graph.stem}_files")
    verify = [
        "--verification-graph", graph.name, "--baseline-graph", "1111111111111111",
        "--calibration-id", "quickstart", "--stimulus-hash", "test-impulse",
        "--verification-seats", "test-seat", "--verification-bundle",
    ]
    run(binary, [*verify, "intact-verification"], directory)
    original_preset = preset.read_bytes()

    def expect_refusal(reason):
        export_error = run(binary, list(export_args), directory, expected=1)
        verification_error = run(binary, [*verify, "refused-verification"], directory, expected=2)
        for diagnostic in (export_error, verification_error):
            if reason not in diagnostic:
                raise AssertionError(f"expected {reason!r} in {diagnostic}")
        if preset.read_bytes() != original_preset or (directory / "refused-verification").exists():
            raise AssertionError("an incomplete handoff changed the preset or published a verification plan")

    moved = assets.rename(directory / "detached-support")
    expect_refusal("missing artifact bundle manifest")
    moved.rename(assets)

    graph_bytes = graph.read_bytes()
    edited = json.loads(graph_bytes)
    edited["channels"]["left"]["plugins"].append({"plugin_type": "gain", "parameters": {"gain_db": -1.0}})
    graph.write_text(json.dumps(edited))
    expect_refusal("graph failed bundle integrity validation")
    graph.write_bytes(graph_bytes)

    # Even a valid graph must travel with the measurements that produced its report.
    curve = next(assets.glob("*__initial.csv"))
    curve_bytes = curve.read_bytes()
    curve.write_bytes(curve_bytes + b"\n")
    expect_refusal(curve.name)
    curve.write_bytes(curve_bytes)
    run(binary, list(export_args), directory)
    print("Stereo conversion and verification refused missing support, edited DSP and a changed measurement.")


def check_native_sub_protection(graph_path):
    channels = json.loads(graph_path.read_text())["channels"]
    if set(channels) != CHANNELS["2.1"]:
        raise AssertionError(f"{graph_path.name}: expected L, R and Sub1, found {list(channels)}")
    limiters = [
        (name, index == len(channel["plugins"]) - 1, plugin["parameters"].get("room_eq_stage"))
        for name, channel in channels.items()
        for index, plugin in enumerate(channel["plugins"])
        if plugin["plugin_type"] == "limiter"
    ]
    if limiters != [("Sub1", True, "post_route")]:
        raise AssertionError(f"{graph_path.name}: expected terminal protection on Sub1, found {limiters}")


def check_wizard_run(directory, backend):
    """Play the ordinary desktop preset and inspect the files from the protected run."""
    summary = json.loads((directory / "summary.json").read_text())
    passed = {case["name"] for case in summary["scenarios"] if case["status"] == "passed"}
    required = {"roomeq-import-mains-sub", "roomeq-import-protected", "roomeq-import-wavelet"}
    if required - passed:
        raise AssertionError(f"missing passing wizard scenarios: {sorted(required - passed)}")
    ordinary = directory / "roomeq-import-mains-sub" / "qa"
    preset = ordinary / "qa-room_eq_cdsp.yaml"
    run(backend, ["--check", preset.name], ordinary)
    check_playback(backend, preset, "2.1")
    protected = directory / "roomeq-import-protected" / "qa"
    if (protected / preset.name).exists():
        raise AssertionError("protected wizard run published an external preset")
    check_native_sub_protection(protected / "qa-room-eq-export.json")
    print("Protected 2.1 wizard export retained the terminal sub limiter on native recovery.")


def check_protected_handoff(binary, directory, active_graph, active_preset):
    """Try the same 2.1 rig with required protection, then recover using native playback."""
    config = json.loads((directory / "2.1.json").read_text())
    config["optimizer"].setdefault("finalization", {})["subwoofer_limiter"] = True
    protected = directory / "protected.json"
    protected.write_text(json.dumps(config))
    inputs = ["--config", protected.name]
    external = ["--export-format", "camilladsp", "--export-path", active_preset.name]
    publish = [*inputs, "--output", active_graph.name, *external]

    # A refused replacement must preserve the operator's previous working bundle.
    support = active_graph.with_name(f"{active_graph.stem}_files")

    def active_files():
        files = [active_graph, active_preset, *support.rglob("*")]
        return {path: path.read_bytes() for path in files if path.is_file()}

    before = active_files()
    advice = run(binary, [*publish, "--dry-run"], directory)
    if "native playback with protection" not in advice:
        raise AssertionError(f"2.1: preflight missed the protected native option: {advice}")
    manifests_before = set(directory.rglob("manifest.json"))
    refusal = run(binary, publish, directory, expected=1)
    new_manifests = [
        json.loads(path.read_text())
        for path in set(directory.rglob("manifest.json")) - manifests_before
    ]
    failed = [
        manifest for manifest in new_manifests
        if manifest.get("status") == "partial" and manifest.get("export_status") == "failed"
    ]
    if len(failed) != 1 or (directory / failed[0]["export_path"]).resolve() != active_preset.resolve():
        raise AssertionError(f"2.1: expected one partial manifest for the refused target: {new_manifests}")
    retained = directory / failed[0]["native_graph"]
    if retained.parent.name not in refusal or "cannot preserve the mandatory runtime sub-output limiter" not in refusal:
        raise AssertionError(f"2.1: refusal omitted the reason or recovery path: {refusal}")
    if active_files() != before:
        raise AssertionError("2.1: refused external delivery changed the existing preset or its support files")

    recovered = directory / "protected-native.json"
    run(binary, [*inputs, "--output", recovered.name], directory)
    for graph_path in (retained, recovered):
        check_native_sub_protection(graph_path)
    recovered_manifest = json.loads((directory / "protected-native_files" / "manifest.json").read_text())
    if recovered_manifest["status"] != "complete":
        raise AssertionError("2.1: native recovery did not produce a complete manifest")
    fresh_preset = directory / "protected.yaml"
    run(binary, ["--convert", recovered.name, "--export-format", "camilladsp",
                 "--export-path", fresh_preset.name], directory, expected=1)
    if fresh_preset.exists():
        raise AssertionError("2.1: converting the protected native graph left a deployable external preset")
    print("Protected 2.1 preserved the previous bundle, refused CamillaDSP, and kept the native sub limiter.")


def check_download(binary, backend, archive_path=DOWNLOAD):
    with tempfile.TemporaryDirectory(prefix="roomeq-quickstart-") as work:
        work = Path(work)
        with ZipFile(archive_path) as archive:
            expected = source_files()
            if sorted(archive.namelist()) != sorted(expected):
                raise AssertionError("unexpected download inventory")
            for name, data in expected.items():
                if archive.read(name) != data:
                    raise AssertionError(f"{archive_path.name} has different bytes for {name} than this release")
            archive.extractall(work)

        directory = work / "roomeq"
        commands = read_commands((directory / "README.md").read_text())
        if ("python3", ["check_playback.py"]) not in commands:
            raise AssertionError("The quick start needs its playback command")
        saved_exports = {}
        validated = set()
        solved_graphs = {}
        for name, args in commands:
            if name == "python3":
                if backend:
                    output = run(Path(sys.executable), [*args, "--camilladsp", str(backend)], directory)
                    if "Verified reference-2.1.yaml at the software outputs." not in output:
                        raise AssertionError(f"The downloaded playback command lost its result\n{output}")
                continue
            log = run(binary, args, directory)
            if "--config" in args:
                layout = Path(args[args.index("--config") + 1]).stem
                graph = directory / args[args.index("--output") + 1]
                if "--dry-run" in args:
                    if graph.exists() or "All checks passed" not in log:
                        raise AssertionError(f"{layout}: dry-run did not validate cleanly")
                    validated.add(layout)
                else:
                    checked = check_graph(graph, layout)
                    solved_graphs[graph] = layout
                    if layout == "2.1":
                        expected = render_example_report(checked, json.loads((directory / "2.1.json").read_text()),
                                                         (directory / "reference-2.1.yaml").read_bytes())
                        published = (directory / "results.html").read_text(encoding="utf-8")
                        check_visible_scores(published, checked, PLACEMENT)
                        if published != expected:
                            diff = difflib.unified_diff(published.splitlines(), expected.splitlines(),
                                                        fromfile="published result", tofile="fresh result", n=1)
                            raise AssertionError("The distributed example report differs from the solved graph, "
                                                 "preset or placement study\n" + "\n".join(diff))
            elif "--convert" in args:
                graph = directory / args[args.index("--convert") + 1]
                output = directory / args[args.index("--export-path") + 1]
                saved_exports[tuple(args)] = (solved_graphs[graph], output.read_bytes())
        exported = {layout for layout, _ in saved_exports.values()}
        if validated != CHANNELS.keys() or exported != CHANNELS.keys():
            raise AssertionError("both layouts need dry-run, solve, and saved-graph export")
        for args, (layout, _) in saved_exports.items():
            if layout == "2.1" and args[args.index("--export-format") + 1] == "camilladsp":
                graph = directory / args[args.index("--convert") + 1]
                preset = directory / args[args.index("--export-path") + 1]
                check_protected_handoff(binary, directory, graph, preset)

        old = json.loads((directory / "2.1.json").read_text())
        old["system"]["subwoofers"] = {"config": "single", "sub": "L", "crossover": "bass_xo"}
        (directory / "obsolete.json").write_text(json.dumps(old))
        args = ["--config", "obsolete.json", "--output", "unused.json", "--dry-run"]
        diagnostic = run(binary, args, directory, expected=1)
        if "unknown field `config`" not in diagnostic or "outputs" not in diagnostic:
            raise AssertionError(f"obsolete configuration lost its migration diagnostic: {diagnostic}")
        if (directory / "unused.json").exists():
            raise AssertionError("invalid quick start produced a graph")

        relocated = work / "moved session"
        directory.rename(relocated)
        # Only the delivered graph and assets should be needed by --convert.
        shutil.rmtree(relocated / "measurements")
        for args, (layout, first) in saved_exports.items():
            output = relocated / args[args.index("--export-path") + 1]
            output.unlink()
            run(binary, list(args), relocated)
            if output.read_bytes() != first:
                raise AssertionError(f"relocation changed {output.name}")
            if layout == "stereo":
                check_incomplete_handoff(binary, relocated, args)
            if backend:
                run(backend, ["--check", output.name], relocated)
                fresh = check_playback(backend, output, layout)
                if layout == "2.1":
                    packaged = relocated / "reference-2.1.yaml"
                    run(backend, ["--check", packaged.name], relocated)
                    compare_reference_playback(check_playback(backend, packaged, layout), fresh)
    print("Both published layouts passed dry-run, solve, graph checks, export, and relocation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pack", action="store_true", help="rebuild the distributable zip")
    action.add_argument("--refresh-preview", type=Path, metavar="ROOMEQ", help="solve, play and repack the worked example")
    action.add_argument("--roomeq", type=Path, help="test the archive with this binary")
    action.add_argument("--wizard-run", type=Path, help="check outputs of the desktop import/export suite")
    parser.add_argument("--camilladsp", type=Path, help="CamillaDSP executable for playback checks")
    parser.add_argument("--archive", type=Path, help="with --roomeq, verify this downloaded ZIP against the release")
    args = parser.parse_args()
    if args.archive is not None and args.roomeq is None:
        parser.error("--archive requires --roomeq")
    if args.pack:
        pack()
    elif args.refresh_preview is not None:
        if args.camilladsp is None:
            parser.error("--refresh-preview requires --camilladsp to verify the distributed preset")
        refresh_preview(args.refresh_preview.resolve(), args.camilladsp.resolve())
    elif args.wizard_run is not None:
        if args.camilladsp is None:
            parser.error("--wizard-run requires --camilladsp")
        check_wizard_run(args.wizard_run.resolve(), args.camilladsp.resolve())
    else:
        check_download(args.roomeq.resolve(), args.camilladsp.resolve() if args.camilladsp else None,
                       args.archive.resolve() if args.archive is not None else DOWNLOAD)


if __name__ == "__main__":
    main()
