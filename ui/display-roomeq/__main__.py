#!/usr/bin/env python3
"""
Display roomeq optimization results as an HTML report.

Reads a roomeq-generated JSON file and creates an HTML file with interactive
plots comparing initial (without EQ) and final (with EQ) frequency response
curves for each channel.

Usage:
    # Single result
    python ui/display-roomeq <output.json> [output.html]

    # Compare multiple modes (IIR vs FIR vs Hybrid vs MixedPhase)
    python ui/display-roomeq --compare iir.json fir.json hybrid.json [output.html]
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.src.loaders import load_roomeq_json
from scripts.src.report import create_html_report, create_comparison_html_report


def config_diff_paths(base, effective, prefix=""):
    """Return leaf paths changed by an effective override config."""
    if isinstance(base, dict) and isinstance(effective, dict):
        changed = []
        for key in sorted(set(base) | set(effective)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in base or key not in effective:
                changed.append(path)
            else:
                changed.extend(config_diff_paths(base[key], effective[key], path))
        return changed
    if base != effective:
        return [prefix]
    return []


def infer_mode_name(filepath: Path) -> str:
    """Infer processing mode name from filename or parent directory.

    The order matters: longer / more specific names must come first
    so that e.g. `iir_epa.json` resolves to `iir_epa` rather than
    being collapsed to `iir` by an earlier substring match.
    """
    known_modes = (
        "mixed_phase_auto_all",
        "iir_auto_filters",
        "iir_auto_bounds",
        "iir_auto_all",
        "iir_gd_safety_gate",
        "iir_gd_adaptive_allpass",
        "iir_gd_fixed_allpass",
        "iir_gd_delay_only",
        "fir_gd_phase_linear",
        "mixed_phase_gd",
        "mixed_phase_epa",
        "mixed_phase",
        "hybrid_epa",
        "hybrid",
        "fir_epa",
        "fir",
        "iir_epa",
        "iir",
    )
    stem = filepath.stem.lower()
    for mode in known_modes:
        if mode in stem:
            return mode
    # Try parent directory name
    parent = filepath.parent.name.lower()
    for mode in known_modes:
        if mode in parent:
            return mode
    return stem


def main():
    parser = argparse.ArgumentParser(
        description="Display roomeq optimization results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python ui/display-roomeq output.json
    python ui/display-roomeq output.json result.html
    python ui/display-roomeq --compare iir.json fir.json hybrid.json
    python ui/display-roomeq --compare iir.json fir.json -o comparison.html
""",
    )
    parser.add_argument(
        "output_json",
        type=Path,
        nargs="?",
        help="Path to roomeq output JSON file (single-file mode)",
    )
    parser.add_argument(
        "html_output",
        type=Path,
        nargs="?",
        help="Path for HTML output (default: <input>_plots.html)",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs="+",
        metavar="JSON",
        help="Compare 2 or more roomeq output JSONs (e.g., --compare iir.json fir.json hybrid.json). The report layout adapts to the number of modes.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output HTML path (alternative to positional arg)",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        help="Base RoomEQ config; prints its diff against metadata.effective_config",
    )
    parser.add_argument(
        "--smoothed-octave",
        type=float,
        default=1.0,
        help="Fractional-octave smoothing for the Section 2 smoothed-response "
        "overlays (default: 1.0 per reviews/feat-report.md)",
    )

    parser.add_argument(
        "--capture-verification", type=Path, metavar="JSON",
        help="Include bound capture diagnostics with an optimization result, or render them alone with -o",
    )
    parser.add_argument(
        "--field-report", type=Path, metavar="JSON",
        help="Show a commissioning session's paired seat measurements on the matching native preset",
    )
    args = parser.parse_args()
    if args.field_report:
        if args.compare:
            parser.error("A field report applies to a single candidate preset")
        if args.output_json is None:
            from scripts.src.field_report import saved_graph_path
            try:
                args.output_json = saved_graph_path(args.field_report)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            if args.output is None:
                args.output = args.field_report.with_name(args.field_report.stem + "_field.html")

    if args.capture_verification and args.compare:
        parser.error("--capture-verification cannot be combined with --compare")

    if args.capture_verification and args.output_json is None:
        if args.html_output or args.base_config:
            parser.error("standalone --capture-verification uses -o and no base config")
        from scripts.src.capture_views import create_capture_report
        destination = args.output or args.capture_verification.with_name(args.capture_verification.stem + "_captures.html")
        create_capture_report(args.capture_verification, destination)
        print(f"Capture diagnostics written to: {destination}")
        return

    # --- Comparison mode ---
    if args.compare:
        if len(args.compare) < 2:
            print("Error: --compare requires at least 2 JSON files")
            sys.exit(1)

        mode_datasets: list[tuple[str, dict]] = []
        for json_path in args.compare:
            if not json_path.exists():
                print(f"Error: File not found: {json_path}")
                sys.exit(1)
            mode_name = infer_mode_name(json_path)
            data = load_roomeq_json(json_path)
            mode_datasets.append((mode_name, data))
            channels = data.get("channels", {})
            print(f"  Loaded {mode_name}: {len(channels)} channel(s)")

        html_output = args.output or args.html_output
        if html_output is None:
            html_output = args.compare[0].with_name("comparison_plots.html")

        create_comparison_html_report(mode_datasets, html_output)
        return

    # --- Single-file mode ---
    if args.output_json is None:
        parser.print_help()
        sys.exit(1)

    output_json_path = args.output_json
    if not output_json_path.exists():
        print(f"Error: Output JSON file not found: {output_json_path}")
        sys.exit(1)

    html_output_path = args.output or args.html_output
    if html_output_path is None:
        html_output_path = output_json_path.with_name(f"{output_json_path.stem}_plots.html")

    print(f"Loading output JSON: {output_json_path}")
    data = load_roomeq_json(output_json_path, field_report_path=args.field_report)
    if args.base_config is not None:
        if not args.base_config.exists():
            print(f"Error: Base config not found: {args.base_config}")
            sys.exit(1)
        with args.base_config.open("r", encoding="utf-8") as handle:
            base_config = json.load(handle)
        effective_config = (data.get("metadata") or {}).get("effective_config")
        if effective_config is None:
            print("Error: output metadata has no effective_config; rerun with --override-config")
            sys.exit(1)
        changed = config_diff_paths(base_config, effective_config)
        print(f"Effective config differs at {len(changed)} path(s):")
        for path in changed:
            print(f"  {path}")

    channels = data.get("channels", {})
    if not channels:
        print("Error: No channels found in the output JSON file")
        sys.exit(1)

    print(f"Found {len(channels)} channel(s): {', '.join(channels.keys())}")

    bass_management = (data.get("metadata") or {}).get("bass_management") or {}
    routing_graph = bass_management.get("routing_graph") or {}
    routes = routing_graph.get("routes") or []
    if routes:
        outputs = sorted(
            {
                route.get("destination")
                for route in routes
                if route.get("route_kind")
                in {"redirected_bass_lowpass_to_sub", "lfe_lowpass_to_sub"}
                and route.get("destination")
            }
        )
        print(
            "Bass management routing: "
            f"{len(routes)} route(s), physical bass outputs={', '.join(outputs) or 'none'}"
        )

    has_curves = False
    for name, ch in channels.items():
        initial = ch.get("initial_curve")
        final = ch.get("final_curve")
        if initial or final:
            has_curves = True
            print(
                f"  {name}: initial={'yes' if initial else 'no'}, final={'yes' if final else 'no'}"
            )

    if not has_curves:
        print("Warning: No curve data found. The JSON may not contain frequency response data.")

    create_html_report(
        data, html_output_path, output_json_path,
        smoothed_octaves=args.smoothed_octave,
        capture_verification=(json.loads(args.capture_verification.read_text(encoding="utf-8"))
                              if args.capture_verification else None),
    )


if __name__ == "__main__":
    main()
