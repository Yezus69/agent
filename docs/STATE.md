# State (2026-11-10 late): the "touch" agent walks into the castle in minutes on some seeds; water is the main time sink. Read this, then H1-H7 in AGENTS.md

## The goal and what is fixed (owner, 11-10)

- One agent that learns to beat SM64 (120 stars) from the screen, the pad and a text brief, by its own play; the same code
  must then learn harder games (he named Bloodborne again on 11-10) and be cheap to train. Extreme sample efficiency: what
  a person learns in minutes should cost minutes of play.
- H1-H7 in AGENTS.md are fixed (pixels in and pad out, telemetry for reads only, no human gameplay data, own experience
  only, no savestates or placement, real time at 10 Hz, same code for every game, no LLM in the trained agent). The rest
  of AGENTS.md is history. He wants work that does not stop, blunt reports, play shown with a number, no permission asked.
  The codebase and the problem are ours to shape.

## The idea

A player does not learn to see, decides in things and not in pad presses ("go touch that"), generalises every outcome by
looks, never repeats what led nowhere, and learns his hands from every second of movement. So the agent:
1. **Sees with frozen priors**: DINOv3 patch features (30 x 40 per frame), monocular depth, optical flow. No learning.
2. **Finds itself in 14 s**: taps each button standing still; the pixels that change under every button are "me"; a
   closed-form linear readout on the features then finds the avatar in every later frame.
3. **Learns its controls in about 10 s and keeps learning them** (per-pad motion of the scene relative to the avatar).
4. **Acts by choosing a visible point and going to touch it**, until arrival, loss or block.
5. **Learns what touching does, in closed form**: Bayesian linear heads on the features give value, reachability,
   bad ground and the exploration drive (uncertainty). No reward goes to a gradient learner; no LLM; no per-game code.
6. **Knows which control regime it is in from the picture** (new, 11-10 late). At power-on it records what its first
   button does to its own body (in SM64: a jump arc of 1.4 body heights). Later, where things look unfamiliar, when it
   stalls, and now and then where the controls are believed gone, it presses that button and looks whether its body
   answers the same way. The answer (yes / no) is the label for a linear readout on what surrounds the avatar and how
   the avatar looks, so the regime is afterwards read from a single frame. Where the home controls do not answer
   (water), it explores stick + button pads, fits one stick-linear motion model for them, marks the ground there as bad
   and makes getting to good ground the first priority.
7. **Learns which states lead to harm** (new): a linear readout on the same context predicts harm in the next 6 s from
   the agent's own hurt events; in the regime without home controls, pads are charged for raising it (dives).

## What is measured (one body, lock-step, each run from power-on with nothing learned before)

- Self known after 136 ticks (13.6 s of play); controls after 232 ticks.
- **Castle door from power-on** (old record R558: 1.1 M ticks). Clean entries (no water, no death): 1:47 (b25/s6),
  1:43 (b39/s6), 1:53 (b21/s6), 2:20 (b9/s1), 3:20 (b16/s3), 4:25 (b14/s4), 6:01, 6:03, 6:10, 6:26, 6.7 min. That is
  about one seed in six to eight within 8-10 minutes. Not reliable. Entries after a drowning are not counted (death
  puts Mario back near the castle).
- Funnel, 8-10 minute runs: the bridge is reached by most seeds, usually inside 1-2 minutes (b41: 6 of 6); the porch by
  0-3 per batch; from the porch the door follows in seconds. `scripts/funnel.py <batch>`.
- **Water** (`scripts/water.py <batch>`; out = 20 dry ticks in a row):
  before (b35, b37): 67-70 % of play in water, a stay lasts 343-394 ticks at the median and 2,500-3,300 at the 90th
  percentile. Now (b40, b41): 43 % of play, stays 142-234 ticks median, 718-922 at the 90th percentile; but it falls in
  7-8 times per 10 minutes (before 4-5).
- Regime flag against telemetry: wrong on land in 13-100 % of ticks before (once "dead" it never came back), now 2-17 %;
  right at the water surface in 61-99 % of ticks (b41), first entry recognised after 2-16 s, later entries at once.

## What fails, bluntly

- **The door is found by luck of the walk.** Nothing tells the agent the door matters before it has paid. Exploration
  covers the grounds (150-280 cells of 400 units in 8 min) and the door is one unknown thing among many.
- **It keeps falling into the moat** (7-8 times per 10 min). Seen in film: it walks onto the steep grass banks and
  slides in; it picks points whose straight path passes the water's edge; after an exit it sometimes jumps back in.
  Appearance cannot tell a steep bank from the lawn, and monocular depth shows no cliff.
- **The motion measure is wrong in water.** With the stick only, Mario turns in place and the camera swings; the
  measured "speed" has correlation 0.05-0.35 with true speed. Speed-based tests of "does the stick work" therefore
  fail (three versions tried and dropped: b36-b38). The button-answer test replaced them.
- Half of the "arrived" outcomes in water were false (the camera pan centres the target). Outcome learning there is
  noisy. Exits from water are now judged by the regime flag, not by "arrived".
- Cut-scenes with a moving camera (Lakitu at the bridge) read as "controls gone" until the next test says otherwise.
- The control test costs play: about 7 % of land ticks in the first minutes (one 8-tick test per ~110 ticks).
- Raw feature similarity does not tell kinds apart on this game; fitted linear readouts do.
- No route memory yet, nothing carried between power-ons has been measured, nothing inside the castle is solved.

## Code (all on branch core)

- couch/agent/see.py (Sight: features, depth, flow, HUD mask), me.py (Self), hands.py (Controls: control tables,
  regime readout, stick-linear model; Reach), mind.py (Counters, Memory = the linear heads, Poke = text boxes,
  Tap = the control test, Turn = looking around, Mind = the loop, chooser, harm readout).
- scripts/play.py (one body from power-on; `--trace` writes per-tick trace.npz for reads), batch.py (seeds in
  parallel, `--extra=--trace`), funnel.py, water.py, trail.py / choices.py / clip.py / sheet.py (looking at play).
  scripts/reach.py and probe.py are stale.
- Old learner code (scripts/one.py, couch/agent/world.py, ...) is unused except couch/agent/hud.py (the counter reader).

## How to run

- `~/venvs/gpu/bin/python scripts/play.py --out runs/touch/<name> --minutes 5 --seed 1 --stop-level 6`
  (film.mp4, choices/*.png, log.jsonl, telem.npy, state.pt). One body runs at about 50 ticks/s alone.
- `~/venvs/gpu/bin/python scripts/batch.py --out runs/touch/<name> --seeds 1,2,3,4,5,6 --minutes 8 --stop-level 6`
  then `scripts/funnel.py` and `scripts/water.py` on the batch directory.
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 (cuda:2, the games render there), 128 GB. Never delete under runs/.

## Next

1. Stop the falls: keep a margin from bad ground when choosing and walking, blame the ground walked on before a fall,
   end the jump back in after an exit. 2. Bridge to porch. 3. Carry memory across power-ons and measure the second,
   third, ... trip to the door (the test of "every success makes the next cheaper"); route memory as needed.
   4. Inside the castle: lobby, door, painting. 5. Cheaper control tests (watch presses the agent makes anyway).
