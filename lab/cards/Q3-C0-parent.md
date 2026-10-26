---
id: Q3-C0-parent
question: Q3
kind: instrument
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: One REFLECT call by gpt-6.1-sol at medium effort on the frozen D008 brief alone, with no play, writes a time-zero notebook with MAP, CONTROLS and OBJECTIVES and one assignment for each of 16 bodies, and scripts/parent3.py binds it with f5's Dyn, foot and flow, the f5_sol reflex head and fresh chunk and twin heads at weight 0 into the q3_parent checkpoint, frozen by hash (prompt, REFLECT, base and developer instructions, schema, brief, model, effort, cadence, notebook, weights).
falsifier: The call fails or is refused, the notebook lacks MAP, CONTROLS or OBJECTIVES, fewer than 16 assignments come back, the notebook exceeds 1,400 words, the meter rises more than 1 point, or the checkpoint does not load through couch.agent.two (manifest mismatch).
primary: none (an instrument), so the notebook's sections, words, assignments, the names report (R043's rule on the notebook and each assignment), meter before and after, and the manifest hashes
effect: none
base_rate: none (no earlier time-zero notebook; the 10-16 couch player started from an empty one)
base_rate_source: R053
exposure_body_hours_per_arm: 0
max_hours: 0.3
codex_budget_pct: 1
arms:
  - name: parent
    what: scripts/parent3.py with f5's Dyn (runs/hands/f5/dyn.pt), the foot and flow heads under runs/motor/labels, the f5_sol head (runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt, R043), 16 bodies, the adapter's buttons (START is never a hint), one REFLECT call capped at the meter plus 1 point
p_success: 0.9
stop: runs to completion (one call, about a minute)
trace: the run log under runs/lab/Q3-C0-parent/
command: |
  ~/venvs/gpu/bin/python scripts/parent3.py --out ../parent --bodies 16 --points 1 > ../parent.log 2>&1
---

## What it makes

- **The time-zero notebook** (Q3, "The thinker"): before any play, one REFLECT call on the brief alone (`player.reflect_text`
  with an empty notebook, no notes, no decisions, no kept frames; `player.REFLECT` unchanged) writes MAP, CONTROLS, OBJECTIVES
  and each body's assignment from the thinker's prior. Nothing is copied from earlier runs. It is hashed (`two.book_sha`) into
  the checkpoint's manifest; every Q3 arm starts from a copy of it and a read refuses a notebook whose hash differs.
- **The parent** (`parent.pt`): f5's Dyn, foot and flow (frozen, R014), the f5_sol pointer head as the reflex between answers
  (R043, R045), `two.Chunk` heads for the chunk score and its pad-swapped twin with a zero last layer (constant output), w = 0.
  The manifest holds sha256 of the PLAY text (`player.HANDS`), REFLECT, the base and developer instructions, the answer
  schema, the brief (e154275c), the cadence constants, the model (gpt-6.1-sol) and effort (medium), the notebook and each
  weight file. `couch.agent.two.load` refuses a checkpoint whose manifest differs from the code it runs.
- After the result, `q3_parent` in `lab/baselines.json` points at this `parent.pt`.

## How it is read

- `parent.json`: sections found, words, assignments, the names report (course, star, object, R043's declared rule; a report,
  not a gate, since the thinker's knowledge is a prior under H2), meter before and after. I read the notebook and quote its
  OBJECTIVES in the result.

## What it cannot show

- Whether the notebook helps play; C0-a reads the thinker-led play from it.
