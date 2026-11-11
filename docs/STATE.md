# State (2026-11-11, night): a network trained only on the bodies' own choices now picks what to go for, and later bodies do better for it: the castle door within 8 minutes in 11, 11 and 12 of 24 against 5 of 24 for the hand-set formula in the same session. Past the door nothing changed: no Bob-omb room, no course, no star. The owner asked whether this code can get all stars; the answer given was no (see 'Why a star is not near'). Read this, then H1-H7 in AGENTS.md

## The goal and what is fixed (owner, 11-10)

- One agent that learns to beat SM64 (120 stars) from the screen, the pad and a text brief, by its own play; the same code
  must then learn harder games (he named Bloodborne again on 11-10) and be cheap to train. Extreme sample efficiency: what
  a person learns in minutes should cost minutes of play.
- H1-H7 in AGENTS.md are fixed (pixels in and pad out, telemetry for reads only, no human gameplay data, own experience
  only, no savestates or placement, real time at 10 Hz, same code for every game, no LLM in the trained agent). The rest
  of AGENTS.md is history. He wants work that does not stop, blunt reports, play shown with a number, no permission asked.
  The codebase and the problem are ours to shape.

- 11-11, the owner, three times: he is out of patience with walking to the castle. All 120 stars need complex actions
  (grab and throw, pound, wall kick, cannons, races); "no pointing of LLM or bounding box from LLM will ever achieve
  a star"; do not repeat what was tried (LLM teachers were); think about Bloodborne; do not waste his time.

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
10. **Finds its own moves** (11-11, `TOUCH_MOVES=1`): every short program of its first three buttons, from standing,
    running and mid-air, with what each does to its own body measured in body heights and ticks off the ground.
11. **Tries its buttons on things** (11-11, `TOUCH_TRY=1`): at a thing that stops it, hangs above it or stands up
    where it arrives, it leans on it with or without a button; whether the world answered is learned per action and
    look in closed form, so one answer speaks for all things of that look.
Where this is meant to go (not built): the trials offer the found moves instead of single buttons; a target's
height and distance pick the move whose measured rise and reach cover it; a control state that is new (carrying,
on a pole, in a cannon) starts the button discovery again; harm is learned per action, so that a button pressed
when an enemy looks a certain way is known to avoid a hit. That is the route to grab-and-throw, pounds, gaps and
dodges without anyone pointing, and it is the same for a game with other buttons.

## The learned chooser (11-11 night; couch/agent/choose.py, scripts/choose_fit.py, scripts/deep.py)

- **What it is.** Every "go touch that" choice of every body is kept with what followed, sensed by the agent itself: did it get
  there with its controls still its own, was it hurt, and how much pay followed (a scene its own scene memory calls new since
  power-on 10, a coin 1, a star 100, discounted at 0.998 a tick). One small network (five copies on resampled bodies) is fit on
  all of it and replaces the hand-set chance of arriving and the hand-set value in `Mind.choose`. Its inputs: how the target,
  the way to it, the ground under the feet and the scene look (frozen DINOv3 patches), where the target lies, and what the body
  has done since power-on (how often it chose this from here, new scenes found, times it has come to the place it is in).
  `play.py --chooser <file>` uses it and reloads it every minute of play; `choose_fit.py <batches> --out <file> [--watch 45]` fits it.
- **Measured, 24 fresh bodies each, power-on to the door, 8 minutes** (b97 is the hand-set formula, same session):

  | batch | network trained on | door | dry runs | share of play in water |
  |---|---|---|---|---|
  | b97 | none | 5 | 6 | 0.31 |
  | b98 | 24 bodies, chance of arriving only | 6 | 10 | 0.19 |
  | b99 | 48 bodies, with learned pay | 11 | 18 | 0.09 |
  | b100 | 72 bodies | 11 | 15 | 0.12 |
  | b105 | 192 bodies (b97-b104) | 12 | 16 | 0.11 |

  Doors come at 1.5 to 3 minutes for the first seven. Forecasts made before a choice held on bodies the network never saw
  (forecast 0.85+: got there 0.90; 0.5-0.7: 0.54; under 0.3: 0.30). The hand-set value has no information on what leads to pay
  (AUC 0.50 on held-out bodies; learned 0.75-0.78). It rises from 5 to about 12 of 24 and stops there: the misses are bodies
  wandering the west lawn out of sight of the castle (about half) and bodies that fall off the bridge (the other half; the
  network chooses targets, the walk to them is still the hand-written one).
- **What went wrong on the way, each seen in one batch and fixed:** (1) a button pressed at the thing on arrival, chosen by the
  networks' disagreement, was pressed on a third of all choices and followed by loss of controls 45 % of the time (b101): now off
  by default (`TOUCH_PRESS=1`), and when on only where no body has tried that button on that look and walking is not forecast to
  lose the controls; not run in that form. (2) Bodies inside walked in and out of the front door dozens of times, driven by the old
  hand-set value, and their unpaid crossings taught the pooled network that the door pays nothing, so nobody else got in after
  minute 6 (b102, b103): the learned pay now replaces the hand-set value and the network is told what the body has done since
  power-on (same choices just before a first door: forecast 0.81; told the body has been in already: 0.19). (3) Halving the pay
  for a new scene against the hand-set exploration terms halved the pull to the door (b104: first entries at 5-9 minutes, 9 of
  24 inside in 25 minutes, 42 % of play in water with button trials on); restored. Between b100 and b104 I changed five things
  without a door batch in between; the fall was found only at the end.
- **Not shown:** anything past the door. No 25-minute batch has run with all three fixes. `scripts/deep.py <batch>` reads
  inside / Bob-omb room / course / star.

## Why a star is not near (told to the owner on 11-11)

- Per body the chain is: door (about 1 in 2 within 8 minutes), the Bob-omb room (4 of 33 bodies that got inside, b91-b96),
  the jump into the painting (never done by this agent), then the task in the course (the old network lineage took the
  easiest star about once per learner-hour after about 700 body-hours and with an LLM teacher). No link past the door is learned.
- This agent's only acts are walking to a point and one button on arrival, over hand-written walking; a star needs timed
  actions of several steps. Its pay inside a course is coins and the star itself; nothing tells it what a course asks for.
- Every measurement past the door costs 24 bodies for 25-40 minutes, mostly spent walking there (H4: no return to a reached
  state, even for a diagnostic). That is why work keeps landing on the walk: it is the only stage with enough events to read.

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

## What 11-11 found with the committed agent

- **The door rate is lower than the 14 of 32 measured on 11-10**: the same code gave 3 of 12 (b88, with two small
  changes) and 5 of 24 within 8 minutes (b91). Pooled: 22 of 68, about one in three. Comparisons against "14 of 32"
  below are therefore harsher than they should be.
- **Given 25 minutes (b91, 24 bodies): 6 enter the castle** (at 2.0, 3.0, 3.1, 4.1, 5.3 and 15.5 min), none enters a
  course. Two of the six find the Bob-omb Battlefield room by themselves; one (s608) spends about ten minutes in it
  and stands right in front of the painting (film, tick 8660). It never goes in: entering takes a jump, and the
  agent's only act on a thing is to walk into it. One body went out through the back door into the courtyard.
- **A quarter of the time inside the castle was lost frozen in front of a message** (found 11-11 evening). Standing
  in one place for 30 s or more took 9,491 of 37,543 in-castle ticks in b91 and 14,902 of 61,379 in b95. On film
  (b95/s809) a body stands 23 minutes at the key door under "You need a key to open this door": the bad-ground guard
  cancelled every option on its first tick (3,546 times, the dark message box reads as bad ground), so no pad was
  pushed, and the still-picture counter only ran while a pad was pushed. Fixed in the tree: a picture that has not
  changed for 10 s starts the button poke whatever the agent thought it was doing. Measured in b96: 116 of 18,133
  in-castle ticks standing 30 s or more (0.6 %, before 24-25 %); button pokes outdoors unchanged (1.2 a body
  against 0.8).
- **Move discovery (new, `TOUCH_MOVES=1`, off by default).** After it knows its body, the agent tries every short
  program of its first three buttons (a tap, a hold, one then another, one held with another, again on landing: 22
  programs) from standing, from a run and in the air, and measures what each does to its own body the way it measured
  the first button (rise in body heights, longest time off the ground, ground covered). First body (m1): 68 trials in
  3.2 minutes, none lost, still on dry land. By the game's telemetry (evaluation only) the trials included the backward
  somersault (Z then A standing: 3.19 Mario heights against 1.50 for a jump), the triple jump (A, again on each
  landing, from a run: 3.31 heights and 20 lengths), the high jump on a held A (1.97), the long jump (Z then A from a
  run) and the ground pound. The agent's own numbers follow the game's: correlation 0.86 for rise and 0.91 for
  ground covered over the 68 trials, though its rise saturates for the highest moves (the camera follows).
  Eight more bodies (m2): 3.0 to 3.2 minutes each, 544 trials, none lost, one body ended in water. In 8 of 8 the
  backward somersault (3.2 heights; own "longest time off the ground" 10 ticks against 7 for a jump, every time),
  the long jump (14.0 lengths against 10.5 for running the same time), the high jump (2.0), the ground pound and
  the jump kick; the triple jump, which needs a press timed on each landing, in 4 of 8 (3.2 to 4.3 heights). Own
  measure against the game's per body: rise 0.82-0.91, ground covered 0.79-0.93.
  Nothing uses the moves yet. `scripts/moves.py <run>` prints the table against telemetry.

## What was tried on 11-11 and failed (all batches are first trips from power-on, 8 minutes, judged like the above)

Code of every attempt is kept as a patch beside its runs (`runs/touch/b84/teacher_attempt.patch`,
`runs/touch/b90/tree_1111.patch`); none of it is in the tree.

- **A training-time teacher that points (H7), dropped.** A local VLM (Qwen3.8-27B at 2 s a call; the 3B-active
  Qwen3.6 hallucinated the castle while facing a bare hill) was shown the frame with numbered tags and asked for the
  next thing to go for; its picks became the goal and trained a linear "wanted" head. b84, 8 bodies: door 3
  (1.7, 2.1, 6.3 min), course 0; I had predicted door 6+ and course 3+. 400 calls per body-hour; the agent's own
  head named the teacher's pick in 68 of 286 answers. It read Lakitu's text boxes word for word. The owner rules
  this road out, and he is right that pointing gives no actions.
- **A held far goal with a bearing, approached over stepping stones.** The goal's place in the picture is carried
  while it is out of view by adding up the camera's turn (the depth-independent part of the optical flow), put right
  whenever the goal is seen, and the agent walks over near ground that lies its way. In single runs this took Mario
  from the start to the bridge in 15 s. Batches: far goals of any look (b86, b87): bridge within 2 min for most,
  door 2 of 16 and 3 of 24; the goals were mostly trees, hills and fences, each held 90 s. Far goals only for things
  the brief names (b89): 7 of 12 in the water within 2 min, door 2 of 12. The stones do not see the lake: 8 of 11
  first falls in b89 were a walk down the east beach into plainly visible water toward something across it.
- **Button experiments on things** (lean on a thing reached, or press A, B, Z at it; the world "answers" if the thing
  is gone, the agent is gone, the scene changes, a counter moves or the controls are taken; a ridge head per action on
  the thing's look). First version (b86): 760 of 880 trials "answered", all artefacts of the camera moving. Second
  version (b87): 43 of 940 answered; real ones on film: A at a tree puts Mario on the tree, A at a moat fence
  takes him over it into the water. 16 % of play went into trials, and jumps at edges caused falls. Not kept.
- **Stepping back when the controls stop answering** (b90, 24 bodies): door 2. It rarely gets a swimmer out (he has
  to turn round first), and its false alarms on land marked good ground as bad.
- **Controls where the usual ones are gone start from the home stick map** (instead of a table learned from a
  motion measure that is wrong in water). On film a body swam from the moat beside the bridge round to the east
  beach and out in 45 s. Its effect on the door is not isolated (the control batch b88 with it: door 3 of 12).
- **Worked out offline instead of run** (`runs/touch/b88/s506/motion_check.npy`): the depth-proportional part of
  the flow (parallax) follows true speed no better in water than the old measure (correlation 0.01-0.07 against
  0.06; on land 0.42 against 0.57). So a control table measured in water cannot replace the regime flag.
- **Found on film:** a wrong "other controls" verdict on land (a failed jump on a steep hill, then the stick check
  says the picture moves) puts the agent into its water behaviour on land, and it hops down the hill into the lake
  (b86/s448, tick 1148). The stick check needs a second failed jump before the verdict.

## What fails, bluntly

- **The stack of reflexes is brittle.** Control test, stick check, doubt, poke, hazard stop, flee: each was added for
  one failure seen on film, they interact, and on 11-11 five different additions each made the door rate worse
  (2-3 doors in 12-24 bodies against 14 in 32). That is the opposite of "nothing brittle".
- **Nothing here learns a complex action.** The agent's only act on the world is walking into things.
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
- Box: two RTX 4090 (cuda:0/1), RTX PRO 5000 (cuda:2, the games render there), 128 GB. `batch.py --gpus 3` (default) puts bodies on all three: 24 bodies at about 12 ticks/s each. Never delete under runs/.
- A local VLM server, if ever wanted again: `~/venvs/vllm/bin/vllm serve ~/models/Qwen3.8-27B-FP8 ...` needs `VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0` on this box.

## Next

0. Enter a course. The agent gets to the painting and lacks the jump. `TOUCH_TRY=1` (off by default) adds trials at
   things that stop it or hang above it: lean, or lean and press A, B or Z; the world "answers" if the scene
   changes, a counter moves, the thing is gone while the rest of the picture stays, or the controls are taken;
   one ridge head per action on the thing's look; harm or water within 12 s counts against the action. b92 (24
   bodies, 25 minutes; 4 lost to GPU memory because a second batch ran beside it): no course, against my prediction
   of at least one. One body was in the Bob-omb room for 2 minutes and tried buttons three times, never A at the
   painting: nearly all its options there ended "arrived" (a target less than 2.2 body heights up counts as
   arrived), and trials ran only on "bump" and "under"; also an A trial whose judging needed a control test was
   overwritten by the next trial. Both fixed, and trials widened to every thing that stands up where the agent
   arrives. b93 (24 bodies, 40 minutes): door 3 (3.9, 4.4, 11.9 min), nobody in the Bob-omb room, no course;
   1,846 trials (77 a body), 158 answered, 357 followed by water or harm; 58 % of play in water, 2 deaths. So trials
   at everything cost the walk more than they could give (without them, b91: 6 doors in 25 minutes). On the 210
   options of b91's body in the Bob-omb room the wide trigger would have fired 101 times and the narrow one 3, so
   the trigger has to be wide in that room and silent on the lawn. Not solved; the honest candidates: try buttons
   only on a thing the agent set out for and that did nothing when touched, or only after walking has stopped
   paying in the place it is in.
   b94 (24 bodies, 40 minutes; trials only on things the brief names, 37 a body; plus `TOUCH_BACK=1`: a thing whose
   touch led through a fade to a place where the agent had already spent time loses value in the view it was
   touched from): 8 enter the castle (2.5 to 33.6 min, one within 8), no course, nobody in the Bob-omb room. The
   lead-back memory did the opposite of what it was for: after first entry the bodies spent 19,347 ticks inside
   and 87,997 back outside (before, about a third outside); once a body has gone out and come back in, the front
   door seen from outside carries the penalty and it stays out. So the trials have still not been tested at the
   painting, and three predictions of a course entry in a row were wrong (b92, b93, b94).
   b95 (24 bodies, 40 minutes; trials on brief-named things, no lead-back memory): 8 enter the castle (2.4, 4.4,
   8.5, 11.7, 14.6, 33.1, 34.1, 36.0 min), no course (a fourth wrong prediction; I had said one chance in three),
   6 deaths; one body reached the Bob-omb room 25 s before its run ended.
   b96 (the same with the frozen-picture fix): only 3 of 24 enter the castle (5.8, 31.5, 38.5 min; 60 % of play
   in water), no course; the one body with time inside (27 min) passed doors 31 times, spent 7 min back outside
   and touched the Bob-omb room for 3 s. Over b91-b96, 33 bodies got inside in 25-40 minutes and 4 found the
   Bob-omb room. What stands between the agent and a course, in the order met: the walk (about one body in three
   gets in, and the water decides it), finding the room (about one in eight of those inside), and the jump at the
   painting, which no body has yet tried there.
0b. Use the moves: choose the move whose measured rise and reach cover what a target needs (a ledge above a jump,
   a gap), and offer the moves, not just the three buttons, to the trials on things.
1. One change at a time on top of the committed agent, 24 bodies each (`batch.py` now spreads bodies over three
   GPUs): (a) a second failed jump before "other controls" after a live stick check; (b) the home stick map as
   the first guess where the usual controls are gone; (c) only then held far goals for things the brief names.
2. Complex actions. What the buttons do to things has to be learned the way the agent learns what they do to its
   own body: single presses, closed form, by look. The trial code in the 11-11 patch is a start; it needs an
   answer measure that the camera cannot fake (regime change, counter, scene, the thing gone while the rest of the
   picture stays), no jumps at edges, and a place to be tested (inside a course: Bob-ombs, signs, the boss).
   In a control state that is new (carrying, on a pole, in a cannon) the buttons have to be discovered again.
3. The water: recognise it before the first step into it, and stay out after the first time.
