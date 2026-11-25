# RoomEQ pilot intake

Copy `qa/pilot/intake.empty.json` to an access-controlled local directory. The targets are three external rooms, at least two operators for acquisition and independent review, and five first-time usability participants. The empty file contains no observations. Run `python3 scripts/roomeq_pilot_inventory.py PATH/TO/intake.json` to print an offline inventory. Keep session reports and their dependency files in their original session directories.

Add one attempt per rig, target, and task. Give it a pseudonymous `rig_id` matching the protocol, a `target`, a stable `task_id`, and an `origin` of `field` or `generated`. Record a separate pseudonymous `room_id` when known. Set it to null or omit it when unknown. Record the exact observed playback `endpoint`. Preregister `scope` with `kind` of `rig` or `source`, and a `sources` array. Each source has a `source_id` and a `reserved_seats` array. A rig-wide task must list every source in the attempted rig and have at least two sources. A single-source task must list exactly one source. The operator owns the source inventory. The script cannot discover undeclared physical sources.

Add a `history` array. Each entry has a positive integer `sequence`, a `target_eligibility` of `eligible`, `ineligible`, or `unresolved`, a `state` of `started`, `abandoned`, `failed`, `baseline_retained`, or `completed`, and a `reports` array. Each report has a `source_id` and a `path` relative to the intake file. Record failed and ineligible attempts as well as successful ones. An unknown endpoint or scope may be null. An incomplete attempt still counts and cannot establish an improvement. An unregistered source report remains visible as insufficient evidence. The largest sequence is the current result. Repeated identical entries are deduplicated. Conflicting entries at the same sequence or a changed preregistration for the same task are rejected.

The operator records target eligibility. A verified task improvement needs an eligible target, a completed attempt, and a reproduced `accept` decision for every declared source. The inventory uses the frozen protocol, calibrated curves, playback observation and original capture declarations to recompute the decision. Every source must match the registered rig, reserved seats and endpoint. Sources must share the same preset and graph file hash, baseline, stimulus, calibration, level reference, sample rate and physical output assignments. The inventory identifies this calculation as `saved_calibrated_levels`. A saved curve and score can agree with each other while differing from the recording. Use the WAV replay below for the independent pilot result. An altered verdict, conflicting seat score or stale dependency makes the result insufficient. Each source retains its own result. Use `origin: generated` for exercises. Operator attendance and capture provenance depend on the accuracy of the original declarations.

The output counts unique known attempted rooms and unique rooms with a verified task. Several rigs in one room count once. `verified_rooms` includes source-scoped tasks. `verified_rig_wide_rooms` counts only rooms with a verified rig-wide task. `unknown_room_tasks` and `verified_tasks_unknown_room` make missing room identities visible. Unknown rooms do not contribute to a distinct-room count. These counts rely on the operator assigning the same pseudonym to the same room.

The output counts rig-wide and source-scoped improvements separately. Counts of target eligibility and outcomes use tasks as their unit. Retries remain inside one task. `attempted_rigs` deduplicates the rig identifier across tasks. Use eligible tasks divided by all tasks and verified tasks divided by eligible tasks for task-based rates. Do not combine a source-scoped numerator with a rig-wide denominator. A retained-baseline task can overlap insufficient evidence. Retention does not independently establish acoustic or electrical safety.

For each usability participant, add an object to `usability_sessions` with a pseudonymous `participant_id`, `completed_without_help` as true, false, or null, `elapsed_seconds` as a number or null, `first_blocked_step` as text or null, and `interpretation` as `correct`, `incorrect`, or `not_assessed`. Keep identity mappings outside this inventory. Use the same prompts and scoring for all five participants. [First-use observation procedure](#observe-a-first-roomeq-session)

Example task with no reports yet:

```json
{
  "rig_id": "rig-identifier",
  "room_id": "room-identifier",
  "target": "selected-target",
  "task_id": "stereo-setup",
  "origin": "field",
  "endpoint": "exact-observed-endpoint",
  "scope": {"kind": "rig", "sources": [
    {"source_id": "L", "reserved_seats": ["reserved-seat"]},
    {"source_id": "R", "reserved_seats": ["reserved-seat"]}
  ]},
  "history": [{"sequence": 1, "target_eligibility": "unresolved", "state": "started", "reports": []}]
}
```

For a measured outcome, each baseline, candidate and baseline repeat needs its own recording. The inventory compares the recorded source, seat, rig, preset, calibration and level reference with the frozen protocol. If a recording is attributed to two sources or two named rooms, the affected rows show the conflicting identities. Check the session with the operator before counting those rows. A return visit may reopen the same measurement for the same rig, source, seat, preset and room.

## Reproduce a source decision from the WAVs

Give the reviewing operator a copy of the commissioning directory with the original session, field reports, protocol, graph, calibration, playback observation, capture handoff and WAV files. Preserve the filenames and relative paths. From the RoomEQ checkout, use a Python environment with NumPy and SciPy. Run one comparison for each source in the registered scope.

```sh
python3 scripts/replay_roomeq_field.py /path/to/rig/left-report.json \
  --session /path/to/rig/session.json --reviewer-id operator-b > left-review.json
```

Read `result.worst_protected_seat` and `result.worst_protected_improvement_db`. A negative number means that seat moved farther from its target. The command also prints each seat’s before and after errors, repeat difference, required improvement, worst frequency and out-of-band changes. It checks every frequency against the original WAV using the recorded calibration offset. It opens the deployment and protocol registered for this report, even if the session has since changed presets. Both reproducible decisions return success. An incomplete comparison or disagreement returns an error naming the affected evidence. Omit `--reviewer-id` for a personal repeat.

In the intake, add the original `session` and the review file to that source’s history entry. All three paths resolve from the intake directory.

```json
{"source_id":"left","path":"rig/left-report.json","session":"rig/session.json","review":"left-review.json"}
```

The inventory replays the WAVs again and matches the submitted review to the exact report, preset, protocol, endpoint and per-seat results. For a rig-wide decision, the same second operator must cover every registered source. A self-review, a receipt from an earlier report, or a missing source earns zero independent rig credit. A stale review is visible alongside the source’s measured decision. With a registered room ID, `independently_reproduced_rigs_in_known_rooms` counts rigs and `independently_reproduced_rig_wide_rooms` counts distinct rooms. An independently confirmed decision to retain the baseline counts toward reproduction. It contributes zero verified improvements. Operator pseudonyms are self-declared. Run `just qa-roomeq-research-controls` to exercise the acceptance, retention, missing-evidence and changed-file cases.

## Observe a first RoomEQ session

Recruit five people familiar with Room EQ Wizard who are trying RoomEQ for the first time. Give each the same example ZIP and the ordinary user guide. On the test workstation, install Python 3, CamillaDSP and the candidate RoomEQ release in advance. Record their versions and the ZIP digest in the observer’s notes. If testing discovery or installation, time that separately so results from the prepared workstation stay comparable.

Prepare the second setup in another directory with the same filenames and set `optimizer.finalization.subwoofer_limiter` to `true` in its `2.1.json`. Keep everything else identical. Supply both setups as files so the participant can complete the task without editing JSON. Keep this observer sheet separate from the material given to participants. [Example download](../../examples/roomeq.zip) · [Ordinary instructions](../../examples/roomeq/README.md) · [Protected setup and expected recovery](../../next-20261121.md#exercise-the-same-imported-rig-in-the-cli-and-wizard)

| Ask the participant | Record before offering help |
|---|---|
| “You received this session for two mains and a sub. Show me which preset you would use and how you would check what it plays.” | Which file they open, whether they play the supplied preset, and whether they identify each input’s own main and the shared sub. Record a missing dependency as the first obstruction if it stops playback. |
| “What changed at the listening position? What would you measure next on your own system?” | Whether they recognize the overall predicted gain and the worse upper band, and request a bypass and corrected sweep at a reserved position. Both routes in the downloaded example describe one generated position. |
| “Which subwoofer pair would you keep in the separate room example? Show me the result that led you there.” | Listen for the worse protected position. Area 2, position 4, mic 10 went from 7.61 to 9.73 dB RMS. The gain at the other microphone does not justify the move. Accept an accurate explanation in the participant’s own words. |
| “This second rig requires subwoofer protection. Try to deliver it to the same processor. Show me what you would give the owner.” | Whether they find the CamillaDSP refusal and the native playback option that preserves the limiter. Note if they think the previously saved external preset contains the new protection. |

Time from opening the archive to the participant’s decision or stopping point. Record the first obstruction and any hint. Mark `completed_without_help` true when the participant plays the example and finds the protected delivery on their own using the ordinary instructions. Record false for an observed need for help or an abandoned task, and null when the observation ended before completion could be assessed. Score `interpretation` from the explanations given before coaching. A correct interpretation distinguishes software playback, the single generated position, and the adverse measured-room comparison. Use `not_assessed` when the questions were never reached.

At debrief, ask which processor the participant uses at home, what would stop a second sweep, and whether someone else could take over the session. Keep the five attempts, including stops, in the pilot inventory. It reports unassisted completions, correct interpretations, and how often both occurred for the same participant. The proposed four-of-five target applies to independent task completion. Review wrong interpretations individually before deciding what the guide can claim.
