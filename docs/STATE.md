# State (2026-11-10 night): the "touch" agent walks into the castle from power-on within 8 minutes on 14 of 32 seeds (median 3.3 min); a second trip with the first trip's memory does worse (1 of 16). Read this, then H1-H7 in AGENTS.md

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
4. **Acts by choosing a visible point and going to touch it**, until arrival, loss or block. It keeps one goal: a target
   that was interrupted or lost is picked again by its features when it is back in view (three tries, 15 s out of sight).
5. **Learns what touching does, in closed form**: Bayesian linear heads on the features give value, reachability,
   bad ground and the exploration drive (uncertainty). No reward goes to a gradient learner; no LLM; no per-game code.
6. **Knows which control regime it is in from the picture.** At power-on it records what its first button does to its
   own body (in SM64 a jump arc of 1.4 body heights). Where things look unfamiliar, when it stalls, and now and then
   where the controls are believed gone, it presses that button and looks whether its body answers the same way. Yes
   and no are the labels of a linear readout on what surrounds the avatar and how it looks, so the regime is then read
   from a frame; the readout only schedules tests, tests decide. One "no" where things look like home is a doubt: the
   agent stands still and keeps testing (the presses also page through text boxes); seven in a row mean "other
   controls" (water). There it uses stick + button pads with one stick-linear motion model, marks the ground as bad and
   makes reaching good ground the first priority.
7. **Learns which states lead to harm**: a linear readout on the same context predicts harm in the next 6 s from the
   agent's own hurt events; where home controls are gone, pads are charged for raising it (dives).
8. **Reads the brief without a language model**: the words of the brief that name physical things (WordNet), weighted by
   how often the brief uses them, are looked for on screen by a frozen open-vocabulary detector (OWLv2). A named thing
   keeps a bonus until its kind has been touched. Crude: see failures.
9. **Carries what it learned across power-ons** (`state.pt`): self, controls, heads, scenes, regime and harm readouts.

## What is measured (one body, lock-step, power-on to the castle door, 8-minute limit; old record R558: 1.1 M ticks)

- **First trip, nothing learned before, current code (b78-b81, 32 seeds): 14 doors**, at 1.4 to 7.5 minutes (median
  3.3), none with a death. Before the last change (14 batches b47-b75, 112 seeds): 22 doors. This morning: 1 in 40.
- **What the last change was.** When its control test fails where things look like home, the agent now leans the
  stick left, right, right, left (8 ticks each, half tilt) and looks whether the picture swings with it. In water it
  does (4-19 px a tick), so the verdict "other controls" comes after a median of about 60 ticks instead of 232, and
  the agent starts swimming out instead of floating in doubt. Dry runs now reach the door 11 times in 13, wet runs 3
  in 19 (before: 1 in 78). Cost: about two wrong "other controls" verdicts per run on land (a failed jump followed
  by a stick that does move the picture); each ends with the next jump the agent sees itself make.
- **The door is decided by the water.** Up to b75: first trips that never fall in before the door: 34 of 112, and
  21 of them reach it. First trips that fall in: 78 of 112, and 1 reaches it. Second trips: 31 dry runs with 14 doors, 33 wet
  runs with 1 door. `scripts/dry.py <batch>` prints the split.
- **Where the first fall happens: the lake east of the start in 61 of 78, beside the bridge in 13, elsewhere in 4.**
  At the lake the agent walks down the beach into the water (film). Beside the bridge, 4 of 7 falls looked at were
  the agent's own control test: it pressed jump while still moving and went over the fence or off the deck. The test
  now waits for a standstill (b72-b75): bridge falls 2 of 24 first falls, before 11 of 54.
- Up to b75 it took a median of 232 ticks (23 s) from the first fall to the verdict "other controls" (seven failed
  tests); until then the agent floated without swimming. See the last change above.
- Tried against the falls and without effect on the share of dry runs: a stop-and-step-back reflex before bad ground
  (b68, b69: 6 dry of 16), stopping before ground of a kind never stood on unless it is the target (b70, b71:
  4 of 16, undone), the brief bonus only for things that stand up from the ground (b74, b75: 5 of 16, kept).
- What moved it from 1 in 40 to about 1 in 5: (a) while in doubt about its controls (the Lakitu cut-scene at the bridge) the
  agent stands still and tests instead of choosing new targets, (b) a goal out of sight is kept for 15 s instead of
  being replaced, (c) no camera survey after a text box (it took 15-30 s and ended facing away from the castle).
- **Second trip with the memory of one first trip: worse than a first trip with the current code.** 1 door in 16
  (b82, b83; memories b80/s302 and b81/s318) against 14 in 32 for first trips; I predicted 5 of 8 and 4 of 8. With
  the memory that knows water, 6 of 8 run straight to the bridge in 6 s and are in the water within 2 minutes; with
  the other memory only 2 of 8 reach the bridge at all. Before the swing check the figure was 15 in 64 against
  13 in 64 (b48-b67), and the best single trip is still the straight 42 s walk of b48/s26. So what is carried over
  (spent novelty, value spread over the ground of the whole approach, a regime readout taught under other rules)
  does not make the next trip cheaper, and "every success makes the next one cheaper" is false for this agent today.
- **Route memory: three versions, none works.** (1) After a first-time scene change the targets of the last eight
  options became landmarks worth 5 x 0.8^k: second trips 0 doors in 16 (b53, b54; I predicted 5 of 8). Several
  landmarks were plain grass, so the whole lawn carried value and the agent walked from one green slope to the next.
  (2) Only landmarks that were unfamiliar when chosen, plus a camera look-around when none is in view: 2 of 8 (b58)
  and 2 of 8 (b60). (3) Steps keyed by the whole view and the place in the picture: 0 of 8 (b57). The control without
  any route memory, same memory and seeds: 3 of 8 (b59). So a second trip is at 2-3 in 8 against 9 in 48 for first
  trips, in 2.7-7.8 minutes, and nothing I built for routes adds to that. The code stays behind `TOUCH_ROUTE`
  (none | marks | views | both, default none).
- Water (`scripts/water.py`; out = 20 dry ticks in a row): first trips spend 25-45 % of play in water (67-70 % at the
  start of the day); a stay lasts 230-360 ticks at the median, about 1,000 at the 90th percentile; 5-6 falls per
  10 minutes.
- Regime flag against telemetry (b39-b41): right at the water surface in 61-99 % of ticks, wrong on land in 2-17 %
  (before: wrong on land in 13-100 %, once "controls gone" it never came back).
- Self known after 136 ticks, controls after 232; one body runs at about 45 ticks/s alone, 8 bodies in 7 min per 8-min batch.

## What fails, bluntly

- **More than half of the first trips still fail inside 8 minutes** (18 of 32). A quarter never reach the bridge;
  16 of 19 runs that fall into water do not recover in time.
- **It keeps falling into the moat** (5-6 times per 10 min on a first trip): steep grass banks that look like lawn,
  paths that pass the water's edge, jumps made by the control test. Monocular depth shows no cliff. Not built yet: a
  cliff sense from motion parallax (ground ahead that moves less than the plane under the feet predicts).
- **The motion measure is wrong in water**: with the stick only Mario turns in place and the camera swings; measured
  "speed" correlates 0.05-0.35 with true speed. Three speed-based tests of "does the stick work" were built and
  dropped (b36-b38) before the button-answer test.
- **First time in water costs about 10-18 s before the agent accepts it** (seven failed tests), because a cut-scene with
  a moving camera looks the same to the test as water does. Text boxes are told apart only by the still image.
- **The brief prior is weak.** WordNet keeps 63 words, some useless (place, end, spot), some missing (coin, sign);
  the detector gives "door" 0.3 at 5 m and 0.12 from the lawn; trees score like the castle. It cannot tell what the
  brief wants from what it merely mentions. A training-time teacher that reads (allowed by H7) is not built; the
  local models are in ~/models (Qwen3.6-35B-A3B-FP8, Qwen3.8-27B-FP8, Gemma-4) with a vLLM venv.
- **Value does not point the way.** After a first trip the ground tokens of the whole approach carry value (0.6-0.9
  on lawn and trees), so a second-trip agent that loses sight of the castle wanders; novelty is spent after one trip.
- Control tests cost about 7 % of land ticks in the first minutes and make Mario jump where he stands.
- Half of the "arrived" outcomes in water were false (the camera pan centres the target). Exits are judged by regime.
- **Inside the castle** (three runs seen, b61, b62): it crosses the lobby, climbs the stairs and walks into the
  8-star door and the key door again and again for minutes; each touch opens a text box it cannot read ("It takes
  the power of 8 Stars..."). Doors do carry value after the front door, as intended, but a touch that only brings a
  text box did not wear that value down (changed on 11-10: such a touch now counts as a touch without pay; not
  measured yet). One run walked in and out of the front door 14 times for the 0.3 paid for a known scene (pay removed).
  Rooms behind inner doors have no fade, so the agent does not notice a new place there.
- Nothing inside the castle is solved. No map. Raw feature similarity does not tell kinds apart; fitted readouts do.

## Code (all on branch core)

- couch/agent/see.py (Sight: features, depth, flow, HUD mask), me.py (Self), hands.py (Controls: control tables,
  regime readout, stick-linear model; Reach), mind.py (Counters, Memory = the linear heads and landmarks, Poke = text
  boxes, Tap = the control test, Turn = looking around, Mind = the loop, chooser, goal, harm readout),
  words.py (thing-words of the brief by WordNet, found on screen by OWLv2).
- scripts/play.py (one body from power-on; `--trace` per-tick trace.npz, `--load state.pt`, `--after N` ticks past the
  stop level, `--no-brief`), batch.py (seeds in parallel, `--extra="..."`), funnel.py (bridge / porch / door), water.py,
  trail.py / choices.py / clip.py / sheet.py (looking at play).
- New dependency in ~/venvs/gpu: nltk 3.9.1 with the WordNet corpus (~/nltk_data).
- Old learner code (scripts/one.py, couch/agent/world.py, ...) is unused except couch/agent/hud.py (the counter reader).

## How to run

- `~/venvs/gpu/bin/python scripts/play.py --out runs/touch/<name> --minutes 5 --seed 1 --stop-level 6`
  (film.mp4, choices/*.png, log.jsonl, telem.npy, state.pt).
- `~/venvs/gpu/bin/python scripts/batch.py --out runs/touch/<name> --seeds 1,2,3,4,5,6,7,8 --minutes 8 --stop-level 6 --extra="--after 150"`
  then `scripts/funnel.py` and `scripts/water.py` on the batch directory. A second trip adds `--load <state.pt>` to `--extra`.
- Runs differ between repeats of one seed (GPU arithmetic), so judge on 16+ seeds, not on one batch of 8.
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 (cuda:2, the games render there), 128 GB. Never delete under runs/.

## Next

0. The lake. Three in four first falls are a walk down the east beach into the water, and 16 of 19 wet runs do
   not recover. Wanted: not wading in on the way to something else, and going back to the goal after climbing out.
   Then find out why a loaded memory makes the trip worse (1 of 16): watch b82 films from tick 60 on.
1. A route memory that works. Token landmarks and view-keyed steps both failed; what is missing is knowing where
   things are when they are out of view (a map from own motion, or a way to turn toward a remembered thing).
   2. Stop the falls: cliff sense from motion parallax, margin
   from bad ground, blame the ground walked on before a fall. 3. Something that knows what the brief wants: a
   training-time teacher that points at the next thing, rarely, with calls counted and falling (H7), or better word
   grounding. 4. Inside the castle: notice a new place without a fade (whole-view novelty), give up on doors that only
   talk, jump at targets above the feet with the button whose learned answer lifts the body (paintings); then the
   first star. 5. Cheaper control tests.
