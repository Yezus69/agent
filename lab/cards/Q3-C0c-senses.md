---
id: Q3-C0c-senses
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: On C0-a's thinker-led play, the carried target lands on the thing the thinker named at the measured answer ages, the own-sensed try outcome agrees with the evaluator's pass at the obstacle, and the own death rule still calls the health deaths.
falsifier: Fewer than 16 of the 24 carried points on the sync sheet sit on the thing the target phrase names (looked at, counted before the try numbers are opened); the try outcome's precision below 0.8 or recall below 0.5 against the evaluator's pass at the obstacle; or the death rule's recall of health deaths below 0.9, more than 2 percent of health deaths paid as arrivals, or more than 10 percent of own deaths with no health death (beyond drownings seen on a sheet).
primary: k of 24 carried points on the named thing; the try outcome's precision and recall with the positive count; the death rule's recall, false deaths and deaths paid as arrivals
effect: none
base_rate: R043 Sol's raw points matched their phrases on most of 24 tiles; R046 the death rule called 60 of 60 health deaths with none paid
base_rate_source: R046
exposure_body_hours_per_arm: 0
max_hours: 0.5
codex_budget_pct: 0
arms:
  - name: C0-a's play
    what: the two runs of the latest Q3-C0a-base launch (a and b), scored on CPU after this card is committed and before any of C0-a's telemetry is opened
p_success: 0.45
stop: runs to completion
trace: the run log under runs/lab/Q3-C0c-senses/
command: |
  R=$(ls -d /home/yezus/agent/runs/lab/Q3-C0a-base/2*/ | tail -1)
  ~/venvs/gpu/bin/python scripts/q3senses.py ${R}a ${R}b --out ../senses > ../senses.log 2>&1
---

## The rules, declared before C0-a's telemetry is opened (Q3, "What learns")

- **A try's own outcome** (`couch/agent/two.py` at the C0-a commit, scored once):
  - **success**: the feet (Dyn's foot head) within 12 px of the carried target, grounded (foot airborne below 0.5) and steady
    (gap changing under 4 px) for 3 ticks, before the 20-s deadline; or the screen fades (3 or more dark ticks) and
    `climb.Sense` reads the fade as an arrival (no lives drop by R041's head within its window).
  - **camera**: a success with a C-button press sent in its last 2 s; it pays 0 (counted as not positive).
  - **stalled** (within 40 px, the feet moved under 3 px over 2 s, at least 2 s into the try), **gave_up** (20 s), **lost**
    (the carried target left the frame), **cut** (a view change by the token-jump rule with no own camera press sent in the
    last 1.5 s; a change right after an own camera press is a camera turn and the target is carried through it): all pay 0.
  - A try never starts on a dark tick: an answer or retry due then waits for light, and a fade in between drops it.
  - **died**: a fade `climb.Sense` reads as a death (dark frames, then a lives drop; the floor case of R044 and R046).
  - **unread** fade: the row is dropped; **reset** (a game restart): dropped.
- **The evaluator's pass** (telemetry, evaluation only, `scripts/ladder.py` `q3`): the body's visit to the obstacle's
  approach zone ends in a pass (it reaches the next zone) between the try's start and 3 s after its end (or after its fade
  start). Tries at the obstacle are the tries whose start tick lies in the approach zone (the zone before the transition).
  If no transition qualifies by the band rule, the fallback transition (from the deepest zone reached in over 40 percent of
  reads to the next) is used.
- **Bars:** own positive = success or arrival. Precision at least 0.8 and recall at least 0.5, with the positive count, plus
  a looked-at 12 + 12 sheet (`tries_sheet.jpg`, 12 own successes and 12 own failures, frames at start, middle, end and 3 s
  after). A failed rule is revised from its sheet and rescored once on fresh play (Q3).
- **Sync** (C1 waits for it): 24 carried points, 12 at the answer age nearest C0-a's p50 and 12 nearest its p90, each tile the
  ask frame with the thinker's raw point (red) beside the frame where the answer was used with the carried point (orange)
  and the target phrase. Bar: at least 16 of 24 carried points on the thing the phrase names, counted by eye and written
  down before `tries` and `deaths` are opened. In R058's run 95 percent of token-jump cuts came within 1.5 s of an own
  camera press, so most carries cross camera turns; the sheet is where that carry is judged.
- **Death rule** (as R046): every telemetry health death (health crossing below 0x100 with a nonzero action) should have an
  own death fade starting within 10 s after it; bars above.

## What it cannot show

- Whether the hands can learn from these outcomes: C1.
