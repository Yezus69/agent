# State (2026-11-10 night): a new agent, "touch", is being built and measured. Read this, then H1-H7 in AGENTS.md

## The goal and what is fixed (owner, 11-10)

- One agent that learns to beat SM64 (120 stars) from the screen, the pad and a text brief, by its own play; the same code
  must then learn harder games. Extreme sample efficiency: what a person learns in minutes should cost minutes of play.
- H1-H7 in AGENTS.md are fixed (pixels in and pad out, telemetry for reads only, no human gameplay data, own experience
  only, no savestates or placement, real time at 10 Hz, same code for every game, no LLM in the trained agent). The rest
  of AGENTS.md is history. He wants work that does not stop, blunt reports, play shown with a number, no permission asked.

## The idea (where a player's sample efficiency comes from, and how the agent gets it)

A player does not learn to see, decides in things and not in pad presses ("go touch that"), generalises every outcome by
looks, never repeats what led nowhere, and learns his hands from every second of movement. So the agent:
1. **Sees with frozen priors**: DINOv3 patch features (30 x 40 per frame), monocular depth, optical flow. No learning.
2. **Finds itself in 14 s**: taps each button standing still; the pixels that change under every button are "me"; a
   closed-form linear readout on the features then finds the avatar in every later frame (98 % within 40 px, also in water
   it had never seen).
3. **Learns its controls in about 10 s and keeps learning them**: for each pad, how the scene moves relative to the avatar
   (a per-pad affine motion, stored in a nearest-neighbour memory keyed by what surrounds the avatar, so land and water
   are learned apart). Steering = pick the pad whose predicted motion closes the distance to a chosen point.
4. **Acts by choosing a visible point and going to touch it** (tracked by flow and features), until arrival, loss or block.
5. **Learns what touching does, in closed form**: every few ticks the features in contact with the avatar are stored with
   what followed (new scene, coin, star, hurt, death, slow going). Bayesian linear heads on the features give value,
   mobility, reachability and - the exploration drive - uncertainty (what it has not touched or seen much), in the 64
   main feature directions; a fast-decaying copy makes what it has just been in contact with boring.
6. **Chooses the target with the best expected gain per unit time.** Nothing here is a reward handed to a gradient
   learner, so there is nothing to farm. No LLM anywhere, no per-game code; the HUD counter reader is the old fitted one.

## What is measured (one body, lock-step, each run from power-on with nothing learned before)

- Self known after 136 ticks (13.6 s of play); controls after 232 ticks (23 s). Then it reaches chosen visible points.
- Old record for the same thing: 1.1 M ticks before a body first walked through the castle door (R558).
- Castle door: once, at 3.5 minutes of play (runs/touch/b4/s1) - but only after a drowning respawned Mario on the castle
  porch, so not a clean result. In all other 5-minute runs so far: no door. A 4 x 20-minute read is in runs/touch/b6.
- It now roams the whole grounds in minutes (120-180 cells of 400 units in 5 min) instead of dithering at the start.

## What fails, bluntly

- **It has no idea what matters before anything has paid.** It explores everything, the moat included (35-70 % of a run
  in water); the door is one unknown thing among many and the bridge is narrow. A person goes there because of what he
  knows about castles and doors. Candidates for that prior, in order of preference: values learned from the first
  events (after one door, doors are known), the brief through a text-image model (OWLv2 called the door a "window"),
  a local VLM as a rare teacher whose picks train the value head (allowed by H7; not built).
- Raw feature similarity does not tell kinds of things apart on this game (same-kind 0.25 vs other 0.03 median);
  fitted linear readouts do. Do not go back to similarity kernels on tokens.
- Monocular depth does not show that the moat is lower than the bank: no visual cliff from it.
- It learned by itself that jumping gets it over fences - and so into the moat. Buttons are used for locomotion only
  where the stick alone has no effect, but a blocked fence looks exactly like that.
- A death respawn looks like a new scene; that credit is now suppressed around a lost life.
- Text boxes, menus, game over: only a crude "nothing responds, tap buttons" fallback, barely exercised yet.

## Code (new, all on branch core)

- couch/agent/see.py (Sight: features, depth, flow, HUD mask), me.py (Self), hands.py (Controls, Reach),
  mind.py (Counters, Memory = the linear heads, Mind = the agent loop and chooser).
- scripts/play.py (one body from power-on, film, choice snapshots, telemetry for reads), batch.py (seeds in parallel),
  reach.py (reach test scored by true positions), trail.py / choices.py / clip.py / sheet.py (looking at play).
- The launcher check in couch/adapter/sm64_process.py is removed: the game starts from any script.
- Old learner code (scripts/one.py, couch/agent/world.py, ...) is unused except couch/agent/hud.py (the counter reader).

## How to run

- `~/venvs/gpu/bin/python scripts/play.py --out runs/touch/<name> --minutes 5 --seed 1 --stop-level 6`
  (film.mp4, choices/*.png, log.jsonl, telem.npy, state.pt). One body runs at about 50 ticks/s (5x real time).
- `scripts/batch.py --out runs/touch/<name> --seeds 1,2,3,4 --minutes 5 --stop-level 6` prints one line per seed.
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 (cuda:2, the games render there), 128 GB. Never delete under runs/.

## Next

1. Read b6 (time to the door by exploration alone). 2. Path danger from the value head (hurt under water) and the
   prior for what matters. 3. Inside the castle: doors, text boxes, the painting; then route memory so the second trip
   is cheap; then Bob-omb Battlefield.
