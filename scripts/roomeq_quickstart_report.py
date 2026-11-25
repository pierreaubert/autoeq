"""Render the offline worked example from the shipped graph and the frozen placement study."""

from hashlib import sha256
from html import escape
from pathlib import Path
import json
import re


PLACEMENT = (Path(__file__).resolve().parents[1] / "crates/roomeq-export/tests"
             / "harness_fixtures/sub_placement_48k.json")


def location_name(location):
    area, position, mic = re.fullmatch(r"A(\d+)_P(\d+)_M(\d+)", location).groups()
    return f"Area {area}, position {position}, mic {mic}"


def render(graph, config, preset):
    metadata = graph["metadata"]
    quality = metadata["correction_acceptance"]["acoustic_quality"]
    seats = sorted(quality["final_seats"], key=lambda row: row["logical_input"])
    if [(s["logical_input"], s["partition"], s["seat_index"]) for s in seats] != [
        ("L", "training", 0), ("R", "training", 0)
    ]:
        raise ValueError("Review the example's single-position description against the delivered graph")
    bass = metadata["bass_management"]
    fit_band = config["optimizer"]
    target = escape(fit_band["target_response"]["shape"].capitalize())
    crossover = f'{bass["crossover_frequency_hz"]:g} Hz {escape(bass["crossover_type"])}'
    low, high = quality["evaluated_band_hz"]
    upper = {tuple(s["band_improvement_db"]["upper_band_hz"]) for s in seats}
    if len(upper) != 1:
        raise ValueError("The example routes need separate upper-band labels")
    upper_low, upper_high = upper.pop()
    least_upper = min(s["band_improvement_db"]["upper_improvement_db"] for s in seats)
    upper_note = (f"The largest upper-band regression was {-least_upper:.2f} dB." if least_upper < 0
                  else f"Both routes held or improved their upper-band fit. The smaller benefit was {least_upper:.2f} dB.")
    rows = []
    for seat in seats:
        path = " + ".join(map(escape, seat["physical_outputs"]))
        rows.append(f'<tr><th scope="row">{escape(seat["logical_input"])} → {path}</th>'
                    f'<td>{seat["pre_weighted_rms_db"]:.2f}</td><td>{seat["post_weighted_rms_db"]:.2f}</td>'
                    f'<td>{seat["improvement_db"]:+.2f}</td>'
                    f'<td>{seat["band_improvement_db"]["upper_improvement_db"]:+.2f}</td></tr>')

    study = json.loads(PLACEMENT.read_text(encoding="utf-8"))
    room = next(room for room in study["rooms"] if room["name"] == "LS")
    starting, proposed = room["layouts"]
    before, after = starting["expected_rms_db"], proposed["expected_rms_db"]
    if max(after) <= max(before):
        raise ValueError("Review the recommendation against the frozen listening-room results")
    protected = []
    for mic, original, candidate in zip(room["microphones"], before, after, strict=True):
        protected.append(f'<tr><th scope="row">{location_name(mic["location"])}</th>'
                         f'<td>{original:.2f}</td><td>{candidate:.2f}</td>'
                         f'<td>{original - candidate:+.2f}</td></tr>')
    worst = location_name(room["microphones"][after.index(max(after))]["location"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoomEQ · Mains and subwoofer results</title>
<style>
* {{ box-sizing: border-box }}
body {{ margin: 0 auto; padding: 1.6rem clamp(.85rem, 4vw, 2.5rem); max-width: 52rem; color: #202a25;
  background: #fff; font: 1rem/1.45 Inter, system-ui, sans-serif }}
h1, h2 {{ line-height: 1.15; margin: .5em 0 .35em }} h1 {{ font-size: clamp(1.75rem, 4vw, 2.5rem) }}
h2 {{ font-size: 1.28rem }} p {{ margin: .55rem 0 }} section {{ border-top: 1px solid #aab6ad; margin-top: 1.1rem; padding-top: .35rem }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; margin: .7rem 0 }}
th, td {{ padding: .36em .5em; text-align: right; border-bottom: 1px solid #d7dfd9 }}
th:first-child {{ text-align: left }} thead {{ background: #ebf2ec }}
caption {{ text-align: left; padding-bottom: .32em; font-weight: 600 }}
a {{ color: #125735; text-underline-offset: .12em }} a:focus-visible {{ outline: 2px solid currentColor; outline-offset: 2px }}
footer {{ margin-top: 1rem; color: #3a4b40; font-size: .82rem }} code {{ overflow-wrap: anywhere }}
@media (max-width: 32rem) {{ th, td {{ padding: .35em .18em; font-size: .84rem }} }}
@media print {{ @page {{ margin: 13mm }} body {{ max-width: none; padding: 0; font: 10pt/1.3 sans-serif }}
  h1 {{ font-size: 20pt }} h2 {{ font-size: 13pt }} section, table {{ break-inside: avoid }} }}
</style></head><body><main>
<h1>Mains and subwoofer results</h1>
<p>The example preset was evaluated at one modelled listening position. A new sweep at a reserved seat is the next step on a real system.</p>
<section aria-labelledby="demo"><h2 id="demo">The 2.1 preset in this download</h2>
<p>The left and right inputs feed two mains and Sub1 through a {crossover} crossover.
The <a href="2.1.json">configuration</a> requests a {target} target with EQ from {fit_band["min_freq"]:g} to {fit_band["max_freq"]:g} Hz.
CamillaDSP played the <a href="reference-2.1.yaml">included preset</a> at 48 kHz through its software inputs and outputs.
Both inputs fed Sub1. Equal inputs added there and opposite inputs cancelled.</p>
<table><caption>Predicted target error at the fitting position, {low:.0f}–{high:.0f} Hz (dB RMS)</caption>
<thead><tr><th scope="col">Input → outputs</th><th scope="col">Before EQ</th><th scope="col">With EQ</th><th scope="col">Benefit</th>
<th scope="col">Benefit at<br>{upper_low:.0f}–{upper_high:.0f} Hz</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>Positive benefit means lower error. {upper_note}
Both rows use generated responses at the same position. This exercise has zero independently measured seats and no estimate of repeat variation.</p>
</section><section aria-labelledby="placement"><h2 id="placement">When to keep the starting subwoofer pair</h2>
<p>A separate study replayed two settings against measured responses from an Aalborg listening room.
Both kept source 1 and used a flat target. The proposed setting changed its partner from source {starting["partner"]} to source {proposed["partner"]}.
These two reserved microphones include each setting’s worst result in the full evaluation.</p>
<table><caption>Target error at reserved microphones, {study["frequencies_hz"][0]:g}–{study["frequencies_hz"][-1]:g} Hz (dB RMS)</caption>
<thead><tr><th scope="col">Listening-room position</th><th scope="col">Starting pair</th><th scope="col">Proposed pair</th><th scope="col">Benefit</th>
</tr></thead><tbody>{"".join(protected)}</tbody></table>
<p><strong id="placement-choice">Keep the starting pair.</strong> The worst error rose from
<span id="worst-starting-error">{max(before):.2f}</span> to <span id="worst-proposed-error">{max(after):.2f}</span> dB.
<span id="limiting-microphone">{worst}</span> had the largest proposed error. Repeat the sweep at that position before committing to a move.
This comparison uses archived room responses. A physical recheck and repeatability estimate are still needed.</p>
</section></main><footer>
<p>To check the three software outputs, run <code>python3 check_playback.py</code>. <a href="README.md">Playback and solve instructions</a>.
Preset SHA-256 <code>{sha256(preset).hexdigest()}</code>.</p>
<p>Placement results calculated from José Cadavid, Martin Bo Møller, Toon van Waterschoot, Søren Bech and Jan Østergaard,
<cite>Spatial Sampling versus Acquisition Time of Room Impulse Responses for Low-Frequency Sound Zones</cite> (2024).
<a href="{escape(study["dataset"], quote=True)}">Measurement dataset</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>
</footer></body></html>
"""
