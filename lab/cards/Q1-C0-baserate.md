---
id: Q1-C0-baserate
question: Q1
kind: instrument
author: claude-opus-5-5 (session b16d96a9, C0 for session 60310eeb)
charter: e33685e62074
hypothesis: The frozen evaluator (scripts/landings.py at 25b1beb) scores jumps and raised landings in the pilot's clean run as the film shows them, so its rate there can be Q1's base rate.
falsifier: On a fresh contact sheet (seed 26) of 24 random successes and 24 random failures, looked at after the run, 3 or more of the 48 rows contradict the film (a success that is a slope, a lift ridden without a jump, or a stay under 0.5 s; a failure that shows a jump onto a step or object 60 u up held 0.5 s). Then the definitions are BR and are revised before any C2 arm.
primary: raised landings per attempt (successes / jumps from land, frozen definitions), body-bootstrap CI90; beside it attempts and successes per body-hour, by level, inside vs outside the agent's planned tries
effect: none (a measurement; the provisional figure was 48 of 575 tries = 0.08 [0.05, 0.10])
base_rate: provisional 48 of 575 tries (runs/s5/pilot/RESULT.md), counted from the try's start height without the slope, edge or hold rules
base_rate_source: none yet (this card produces it)
exposure_body_hours_per_arm: 0
max_hours: 1
codex_budget_pct: 0
arms:
  - name: pilot-clean
    what: runs/s5/pilot/clean/run, 20 bodies from power-on, 24,849 ticks each (13.8 body-hours, lock-step), frozen f5 Dyn carrier with the thinker's try families (s5-pilot f398cc8); telemetry for scoring only
p_success: 0.85
stop: runs to completion (offline, about 2 minutes); stop only for a crash
trace: the run log under runs/lab/Q1-C0-baserate/
command: |
  ~/venvs/gpu/bin/python scripts/landings.py /home/yezus/agent/runs/s5/pilot/clean/run --out ../out --sheet 24 --seed 26
---

First launch (17:47, 44a948d) crashed before reading data: in the launch snapshot `runs/` is a real directory (it holds two
tracked files), so `scripts/lab.py launch` does not link it to the main `runs/`, and the relative pilot path was empty.
Commands under `scripts/lab.py launch` must name `runs/` paths absolutely.

Second launch (17:48, 4899414) crashed the same way: `extern/sm64-port` is a submodule the snapshot does not check out,
so the level meshes were missing. `scripts/landings.py` now reads them from the main checkout (static game data).

## What is frozen

`scripts/landings.py` `RULES`, committed at 25b1beb with tests written from the falsifiers (13 tests; each of five injected
bug classes fails at least one). In words:

- **Attempt:** an airborne onset from land (a tick in the airborne action group after a stationary or moving tick). Falls
  (freefall, butt-slide air) and knockbacks are not attempts. Attempts taking off within 300 u of the stake are reported apart.
- **Success:** the first landing lies at least 60 u above the take-off floor and Mario stays grounded at least 60 u above it
  for 5 ticks (0.5 s at 10 Hz), on an object or a step. An object is anything Mario stands on above the level's static
  collision mesh (`extern/sm64-port/levels/*/collision.inc.c`, evaluation only). A step is a flat top (normal y >= 0.94)
  reached across an edge of at least 30 u between two walkable floors. Everything else is ground: slopes, and floor reached
  without such an edge. A hop from a vertically moving object onto an object is a lift hop. A lift ridden without a jump has
  no attempt. Stake landings are reported apart and are never successes.

## How the thresholds were set (before any check sheet)

From the pilot's 492 jumps that landed 60 u or more higher, I looked at calibration sheets by class:
- BoB's dirt pit: jumps onto the moving checkerboard lift, and from the lift up to the grass edge.
- The castle painting room's 102 u checkered floor.
- The courtyard's stone walkways (103-306 u).
- BoB hillsides, the white slope and the cobblestone cannon mound.
- A tree grab, and a moat bank exit.

Changes that looking forced:
- Support allows a moving surface (lift landings were real).
- Pole grabs end the attempt.
- An edge must join two walkable floors (the moat bank's 38 u profile jump came from a 0.19-normal bank).

Then the definitions were frozen and a check sheet was drawn with seed 25 (runs/lab/Q1-C0-base/, a dry run of this
command before the card existed). I looked at all 48 rows: 24 of 24 successes and 24 of 24 failures matched the film.
The successes were 12 painting-room step landings and 12 pit-lift landings. The failures were 21 same-height jumps, a
landing on the lift at floor level before it rose, a 0.1 s touch on the pit's dirt path, and a steep jump on the white
slope. This card's check is a fresh draw (seed 26), so the forecast is not settled by the sheet already seen.

## Limits known before the run

- Only bodies 0-3 (film) and the agent's own try clips have every-tick frames. Both sheets sample from those attempts.
  The courtyard successes (body 8, 29 of 138) were looked at only on one frame per second.
- The base rate is site-dependent (castle painting room versus BoB versus the grounds). A C2 harness that plays elsewhere
  has a different base rate, so its frozen arm must be measured on its own command.
- Support counts 10 Hz telemetry ticks. On the real-time fleet a tick can be longer than 0.1 s; a real-time read must
  convert.
