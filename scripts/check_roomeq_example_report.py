"""Check the visible numbers in the downloadable report against independent references."""

import json
import math
from html.parser import HTMLParser


class ReportReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.in_body = False
        self.cell = None
        self.findings = {}
        self.field = None

    def handle_starttag(self, tag, attrs):
        if tag in ("strong", "span") and (field := dict(attrs).get("id")):
            if field in self.findings:
                raise AssertionError(f"Repeated report field {field}")
            self.field = field
            self.findings[field] = ""
        elif tag == "tbody":
            self.in_body = True
        elif self.in_body and tag == "tr":
            self.rows.append([])
        elif self.in_body and tag in ("th", "td"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.field is not None:
            self.findings[self.field] += data

    def handle_endtag(self, tag):
        if tag in ("strong", "span"):
            self.field = None
        elif tag == "tbody":
            self.in_body = False
        elif tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None


def placement_error(mic, layout, target_db):
    # Sum the complex acoustic paths at this microphone before measuring target error.
    electrical = layout["expected_electrical"]
    paths = mic["transfers"]
    reference = 10 ** (target_db / 20)
    squared = []
    for a, b, ha, hb in zip(*electrical, paths["1"], paths[str(layout["partner"])], strict=True):
        pressure = complex(*a) * complex(*ha) + complex(*b) * complex(*hb)
        squared.append((20 * math.log10(max(abs(pressure) / reference, 1e-15))) ** 2)
    return math.sqrt(math.fsum(squared) / len(squared))


def check_visible_scores(html, graph, placement_file):
    expected = {}
    for row in graph["metadata"]["correction_acceptance"]["acoustic_quality"]["final_seats"]:
        label = row["logical_input"] + " → " + " + ".join(row["physical_outputs"])
        before, after = row["pre_weighted_rms_db"], row["post_weighted_rms_db"]
        expected[label] = [before, after, before - after, row["band_improvement_db"]["upper_improvement_db"]]

    rooms = json.loads(placement_file.read_text(encoding="utf-8"))["rooms"]
    room = next(r for r in rooms if r["name"] == "LS")
    positions = {}
    for mic in room["microphones"]:
        area, position, microphone = (int(field[1:]) for field in mic["location"].split("_"))
        label = f"Area {area}, position {position}, mic {microphone}"
        before, after = [placement_error(mic, layout, room["target_db"]) for layout in room["layouts"]]
        expected[label] = [before, after, before - after]
        positions[label] = (before, after)

    reader = ReportReader()
    reader.feed(html)
    reader.close()
    for label, *cells in reader.rows:
        wanted = expected.pop(label, None)
        if wanted is None or len(cells) != len(wanted):
            raise AssertionError(f"Unexpected or repeated example report row: {label!r} {cells!r}")
        for column, (text, value) in enumerate(zip(cells, wanted, strict=True), 1):
            if not math.isclose(float(text), value, rel_tol=0, abs_tol=0.00500001):
                raise AssertionError(f"Example report row {label!r}, column {column}: printed {text}, expected {value:.5f}")
    if expected:
        raise AssertionError(f"Missing example report rows: {sorted(expected)}")

    worst_start = max(start for start, _ in positions.values())
    limiting = max(positions, key=lambda label: positions[label][1])
    worst_proposed = positions[limiting][1]
    if worst_proposed <= worst_start:
        raise AssertionError("The archived adverse case no longer supports retaining the starting pair")
    decision = {"placement-choice": "Keep the starting pair.", "limiting-microphone": limiting,
                "worst-starting-error": f"{worst_start:.2f}", "worst-proposed-error": f"{worst_proposed:.2f}"}
    for field, value in decision.items():
        if reader.findings.get(field) != value:
            raise AssertionError(f"Example report field {field} printed {reader.findings.get(field)!r}, expected {value!r}")
