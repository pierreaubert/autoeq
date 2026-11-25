"""Transition-table and trial-chain checks for the FEM 5.1 stage playback."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qa" / "pilot"))
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "fem_cinema_stage_playback", ROOT / "qa" / "pilot" / "fem_cinema_stage_playback.py")
assert SPEC is not None and SPEC.loader is not None
playback = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(playback)

DESCRIPTOR = {"trial": "full_strength_output", "correction_strength": 1.0}


def write_event(stages, name, **fields):
    event = {"event": name, "trial_descriptor": DESCRIPTOR}
    event.update(fields)
    (stages / f"{name}.json").write_text(json.dumps(event))


def make_stages(root, *, break_hash=False, validation_error="seat regressed"):
    stages = root / "stages"
    stages.mkdir()
    write_event(stages, "full-strength-output-prepared", playback_graph_sha256="a")
    write_event(stages, "full-strength-output-required-attenuation",
                playback_graph_sha256="a",
                required_attenuation_db_by_output={"Sub1": 3.0, "L": 0.0},
                output_ceiling_dbfs=0.0)
    write_event(stages, "full-strength-output-post-safety-pre-alignment",
                playback_graph_sha256="b",
                required_attenuation_db_by_output={"Sub1": 3.0})
    write_event(stages, "full-strength-output-post-alignment",
                playback_graph_sha256="X" if break_hash else "b",
                alignment_outcome={"checks": [{"id": "spread", "passed": True}]})
    write_event(stages, "full-strength-output-useful-output-replay",
                replayed_playback_graph_sha256="b", validation_error=validation_error)
    (stages / "finalization-result.json").write_text(json.dumps({
        "attempted_target_trial_descriptor": DESCRIPTOR,
        "attempted_target_post_alignment_playback_graph_sha256": "b",
        "attempted_target_graph_equals_final_playback_graph": False,
        "playback_graph_sha256": "fallback",
    }))
    for name in playback.STAGES:
        path = stages / f"{name}.json"
        if not path.exists():
            path.write_text(json.dumps({"event": name}))
    return stages


def make_result():
    rms = {
        "configured-reference": {"L": 6.0, "C": 5.0},
        "optimized-pre-finalization": {"L": 6.0, "C": 5.0},
        "full-strength-output-prepared": {"L": 4.0, "C": 4.5},
        "full-strength-output-post-safety-pre-alignment": {"L": 4.2, "C": 4.5},
        "full-strength-output-post-alignment": {"L": 4.2, "C": 4.5},
        "finalization-result": {"L": 6.0, "C": 5.0},
    }
    result = {"stages": {}}
    for stage, rows in rms.items():
        result["stages"][stage] = {
            "capture": {"stage_sha256": f"sha-{stage}"},
            "playback_graph_sha256": None,
            "rows": {role: {"target_rms_db": value, "worst_frequency_hz": 100.0,
                            "worst_signed_residual_db": 1.0,
                            "improvement_vs_configured_db": rms["configured-reference"][role] - value}
                     for role, value in rows.items()},
        }
    return result


class FemCinemaStagePlaybackTests(unittest.TestCase):
    def test_chain_accepts_joined_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            chain = playback.verify_trial_chain(make_stages(Path(directory)))
        self.assertIs(chain["attempted_equals_final"], False)
        self.assertEqual(chain["attempted_playback_graph_sha256"], "b")

    def test_chain_rejects_broken_playback_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            stages = make_stages(Path(directory), break_hash=True)
            with self.assertRaisesRegex(ValueError, "hash chain broken"):
                playback.verify_trial_chain(stages)

    def test_transition_table_names_limiting_input_and_first_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, first_lost = playback.transition_table(
                make_result(), make_stages(Path(directory)))
        self.assertEqual([row["to_stage"] for row in rows], list(playback.STAGES[1:]))
        prepared = rows[1]
        self.assertEqual(prepared["limiting_input"], "C")
        self.assertAlmostEqual(prepared["per_input"]["L"]["change_db"], -2.0)
        # Protection costs L 0.2 dB: first transition where mean improvement falls.
        self.assertEqual(first_lost["to_stage"],
                         "full-strength-output-post-safety-pre-alignment")
        self.assertEqual(first_lost["first_failed_check"], "output_ceiling_attenuation")
        self.assertEqual(first_lost["active_limits"][0]["output"], "Sub1")
        final = rows[-1]
        self.assertEqual(final["first_failed_check"], "seat regressed")
        self.assertAlmostEqual(final["limiting_change_db"], 1.8)


if __name__ == "__main__":
    unittest.main()
