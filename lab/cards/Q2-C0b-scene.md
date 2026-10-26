---
id: Q2-C0b-scene
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-b, the scene rule revised and rescored once)
charter: e33685e62074
hypothesis: The scene rule revised from R038's sheets (dark is the stored luminance flag where it was written, and the scene just left at each fade counts as visited) passes R038's declared bars on fresh play, with the same constant c = 0.1252 and the same truth.
falsifier: R038's bars on the fresh set - the scene rule's miss above 0.30, read with Q2's cap of 2 when the leak is above 0.25; or under 0.95 of level changes fade; or under 0.90 of health deaths called death; or more than 2 percent of true deaths paid as arrivals; or a paid arrival at no level change that its sheet shows was no change of place.
primary: the scene rule's leak and miss (uncapped and capped at 2), arrivals at no level change, and the fade and death numbers of R038, on fresh play
effect: none (an instrument; it decides whether Q2's learner pays arrivals with or without the cap)
base_rate: R038 on 322 body-h with the old rule - leak 0.37 and miss 0.007 uncapped, leak 0.318 and miss 0.315 capped at 2; 6 arrivals at no level change, 4 of them reader blanks against a wall
base_rate_source: R038
exposure_body_hours_per_arm: 26.6
max_hours: 1
codex_budget_pct: 0
arms:
  - name: fresh set
    what: stores never used to fit c or to revise the rule - R039's a and b (f5_free real time, 32 bodies x 20 min), R037's rt1, rt2a and rt2b (f5_free real time, 48 bodies x 8 min) and Q2-C0c-sol's run (f5 hands with Sol goals, 16 bodies x 60 min paced lock-step); lives from each store's reader_v8 column
p_success: 0.5
stop: runs to completion (CPU)
trace: the run log under runs/lab/Q2-C0b-scene/
command: |
  ~/venvs/gpu/bin/python scripts/senses.py score --c 0.1252 /home/yezus/agent/runs/lab/Q2-C0d-free/20261025-211018/a /home/yezus/agent/runs/lab/Q2-C0d-free/20261025-211018/b /home/yezus/agent/runs/lab/Q2-C0e-restarts/20261025-202045/rt1 /home/yezus/agent/runs/lab/Q2-C0e-restarts/20261025-202045/rt2a /home/yezus/agent/runs/lab/Q2-C0e-restarts/20261025-202045/rt2b /home/yezus/agent/runs/lab/Q2-C0c-sol/20261025-215819/sol --out ..
---

## The revision (scripts/senses.py at d68e60a and c61e7e1; declared before this card opens any fresh telemetry)

Looked at, before revising: R038's sheet of 6 arrivals at no level change and two 12-leak sheets drawn from R038's own scored
set (`senses.py` leak sheet; the sheets' telemetry was R038's).

- **Dark row.** The stored luminance flag (`meter = 255`, which drive.py writes exactly when the frame's mean luminance is below
  24 or above 250), wherever the store has the extra columns and the flag is not 255 on every row. Older stores fall back to
  "all four count values are -1". On R038's sheet, 4 of the 6 arrivals at no level change were rows where reader_v8 read every
  field blank against a close wall (`meter` 0, not dark); in Q2's stores 30-45 percent of all -1 rows are such blanks.
- **The scene just left counts as visited.** At each fade in a life, the mean token of the light rows from a - 25 to a - 5 (the
  mirror of the arrival scene) joins the life's visited scenes before the fade's own arrival is tested. All 24 sheet leaks were
  castle door transitions; 12 of the 22 that fade were returns through a door to the room just left, and the revised rule pays
  none of those 12 on R038's own rows. The other 10 are first entries into rooms that a level id cannot tell apart.
- **Unchanged:** c = 0.1252, every other constant, the death rule, the cap (2 per life when the leak is above 0.25), the truth
  (level ids, so the leak stays an upper bound). Still open: a black screen from the camera inside a dark wall (b12, 13 ticks)
  is luminance-dark and paid; one in about 2,700 arrivals on R038's set.
- **The learner runs the same rule online** (couch/agent/climb.py `Sense`), checked equal to `own()` on four stores (R042).

## How it is read

R038's report on the fresh set, uncapped and capped: fades at level changes, arrival recall and precision, death recall and
precision, deaths paid as arrivals, leak and miss, arrivals at no level change with their sheet, and a 12-leak sheet. Pass:
every R038 bar holds. Then C1 pays arrivals uncapped if the leak is at most 0.25, capped at 2 otherwise.

## What it cannot show

- The fresh lives head's column: these stores hold reader_v8's. R041 rescored the death rule with the new head on 12 bodies; the
  f5_sol base read carries the new head live.
- A finer place truth: telemetry has no area id, so room-level novelty is read on the sheets only.
