# Validated findings (distilled 2026-08-11)

The empirical record of the v1/v2 program (2026-08-06 → 2026-08-11),
distilled from the deleted phase reports. Every line was paid for
with compute or live boots. Full reports survive in a git bundle on
the owner's machine
(`C:\Users\Asav\source\repos\agent-history-2026-08-11.bundle`) — not
in this repository, and not needed to build. Dates are when measured.
These bind the current architecture (v3) where cited.

## Perception

- VLM→detector distillation works: 57k VLM labels → detector D-VIS
  .992, live parity exact (2026-08-07). The general recipe for
  turning VLM priors into cheap live perception.
- VLM binding/pointing to real frames: ~0.9 precision, measured
  per-class (one class measured; re-probe for new classes).
- VLM action-picking and single-frame progress ranking: at chance
  (multiple probes). Never put the VLM in the low-level loop.
- Gemma's vision tower is not text-aligned: never compare its
  embeddings across modalities.
- Frozen single-frame DINO is not place identity: near/far place AUC
  ~.61-.64 at 168px and 336px; 64% of nodes smeared; map-geometry
  Spearman ~0 (2026-08-07). Frozen features remain legal as inputs.
- Raw feature distance is pose-dominated — never a reward, progress
  measure, or place signal.
- Tracking is re-detection-first: track half-life ~25 ticks at
  24x24@336. Flow ego-motion refuted (lakitu pan ≠ body turn).
- Self-training on the agent's own stream is the only thing that ever
  moved a substrate number (place codec .547→.832).
- P2 oracle (2026-08-10): a supervised current-FRAME readout over
  cached frozen features recovered navigation-grade 32-cell state
  (.992 acc, .845 coverage); HISTORY added nothing. Single frames
  contain more spatial state than the codecs extracted from them.
- Eye instruments gated and real: E1 death .994 fresh; E2v2 black-cut
  transition 1.00 precision / .915 recall live (door/interior scope
  only — NOT painting ~.41 or menu→world ~.46); E3v3 star glyph
  0 false / 48.6k reads; lives-digit 0 misreads / 34.7k held.
- Screen classifier r3: WORLD .99999, FILE_SELECT .9944 PASS;
  TITLE .9262 / CUTSCENE .9340 FAIL vs .98 bar — usable as a
  WORLD/FILE_SELECT instrument only.

## Control and navigation

- Detector servo on a VISIBLE referent works live: all SL bars,
  .683 vs .317 control, CI-low +.195 (2026-08-08). The only steering
  channel that ever passed live.
- Invisible-target steering refuted across 3 families / 9 instrument
  directions vs movement-matched floors .15-.31. Any navigation claim
  must beat a MOVEMENT-MATCHED null.
- Offline metrics do not predict live behavior — 6 separate
  measurements (pilot offline gain 0.079 nats, null live effect, is
  the canonical case). Promotion decisions cite behavior only.
- The scripted pixel chain works: .800 fresh-boot castle entry
  (16/20), vs .111 budget-matched decoy null, CI-low +.502
  (2026-08-08, 112 boots). This is the standing scripted BASELINE.
- Goal-conditioned behavior never emerges without goal-dependent
  reward/data (5 measurements). A near-deterministic scripted corpus
  carries ~no goal-conditional information.
- Actuator constants (measured): camL −0.21 / camR +0.152 col/press;
  walking-turn 0.5-0.7°/tick; held-C ≈ one camera nudge ~11°;
  40-chunk grammar cannot express timed A re-presses.
- Near-field blindness: castle detector D-VIS drops below operating
  point within ~400-500u of the wall; terminal commits (DOORPUSH) are
  the working answer at contact range.
- Unguarded promotion decays performance (measured in Phase 1).

## Maps (program retired; facts stand)

- Exterior atlas2 + place codec + Bayesian filter passed its deployed
  gates (P-DISP .184, L-SHADOW 99.0% within ½-spacing, 77.5%
  coverage) — outdoors, where it was trained.
- The same construct fails indoors wholesale: interior growth minted
  2 nodes; 81% of interior steps produced confident FOREIGN grounds
  claims; IG-SHADOW .278 vs .90 (2026-08-09). Frozen-appearance
  place identity does not transfer across visual domains.
- Temporal filtering of noisy per-frame evidence into a posterior is
  the proven pattern for unreliable instruments.

## Motor learning (the record the new core must beat)

- pilot2 (GRU chunk policy, BC): offline goal_gain 0.0074 vs 0.10
  bar; never deployed. Cause per the goal-use findings: the corpus
  was scripted/deterministic — a data problem, not proof policies
  can't learn here.
- Session-26 CEM skill factory: 32 practice episodes, 0 terminals,
  0 dense progress, then died on a batch-shape defect in a bitwise
  replay guard. One (aborted) datapoint, not a refutation.
- Nothing else was ever tried. As of 2026-08-11 no learned motor
  policy has ever controlled this game in a deployed run. That is
  the gap v3 exists to close.

## The reasoner-to-policy bridge (2026-08-11, gemma-4-26b-a4b Q4)

The question the program hangs on: the reasoner knows this game and the
policy receives none of it. What follows is what a session of
measurement established about how that knowledge can and cannot be
moved. Numbers are on the agent's OWN frames unless stated.

- **The starting wall.** Undirected RL + count-based novelty produced
  ZERO scene changes: 30 min practice (114k steps, 224 episodes) and
  24k claim decisions over two arms. The agent had never once left the
  first area. Four mechanical causes, all now fixed: a scene change
  paid nothing and truncated silently; the terminal state was
  unmintable (minting was guarded on a phase that already read LOAD);
  a never-visited scene could not jump the mint rate limit; reach
  episodes started anywhere in the shared ring.
- **Throughput is not a constraint.** 0.5-1.8 s/call, 12 images
  included; ~170 ms/frame for a batched yes/no or 0-10 question with a
  warm prefix. It is a cheap labeller, not a scarce oracle. Budget
  designs at thousands of calls, not dozens.
- **It recognises the game unprompted**, 6/6 rounds, from the agent's
  own frames under a template that names no game ("one video game").
  Its AREA identification is unreliable (called castle grounds
  "Whomp's Fortress" on a noisy deck).
- **Open-ended "which of these shows the way onward" is at chance.**
  Five draws on one 8-image deck picked 6/4/4/1/8. This is the
  ranking weakness of the older record in a new guise; never build on
  it. Naming and binding are the operations that work.
- **Grounding is the filter, not a check.** Ask for objectives, then
  bind each against the agent's frames: a hallucinated one binds to
  nothing. Nothing ever has to judge whether the reasoner was RIGHT.
  Consensus-merging candidate objectives is the wrong move and was
  measured to be: merging six plans promoted a hallucinated collectible
  over the one plan that named real structure.
- **Binding cannot yield a POSITION.** A frame's telemetry position is
  where the agent STOOD while LOOKING at the thing. Asked what to head
  for, it said "the castle entrance" and all four admitted finalists
  genuinely show it — from across the lawn. The nominated target was
  worth zero progress. Point targets drawn from binding are dead in
  any run where the agent has not already been at the thing.
- **Per-frame scores are POSE-DOMINATED.** Two frames from one spot,
  camera swung round, score 0.26 and 0.00. Regressing score onto
  abstract position: R^2 0.014-0.067, permutation p 0.03-1.00, across
  three question forms (visible / near / size). Position -> score is
  not a function; camera angle is not in the adapter's state. This is
  the "raw feature distance is pose-dominated" law again, now for VLM
  judgements.
- **Marginalising the pose out by spatial binning FAILS.** Cell sizes
  300-1200 world units: R^2 climbs 0.07 -> 0.74 purely as the cell
  count falls toward the parameter count, and the permutation null is
  never beaten (p 0.087-0.87). Averaging destroys the signal it was
  meant to clean. Do not revive the positional-field idea without a
  new argument.
- **Pose dependence is the signal, not the noise.** A frame where the
  referent is large and centred means the agent is FACING it and near
  it — the same construct as the one steering channel that ever passed
  live here (servo on a visible referent, .683 vs .317). Keep the
  per-frame score and distil it; do not average it.
- **A referent must be BIG to carry a gradient.** Measured on one
  corpus: "Peach's Castle" mean 0.223 / sd 0.256 / 50% nonzero;
  "the large door in the front of the castle" mean 0.026 / sd 0.053;
  "the Star" mean 0.003 / sd 0.017. The reasoner's most PRECISE answer
  is its most useless one — a door is a few pixels from anywhere the
  agent has stood. Selection rule that needs no game knowledge: elicit
  LANDMARK (big, walk-to-able) and TARGET (the specific thing on it)
  separately, then keep whichever candidate's labels actually SPREAD
  (sd >= 0.06, >= 15% nonzero). This rejected the correct answer for
  the right reason, unaided.
- **Distillation of the per-frame score is easy and cheap.** ~250k-param
  CNN on the 96px observation, 1659 labelled frames, 900 steps:
  held-out skill 0.874 vs the predict-the-mean null, Pearson 0.937
  (0.856 / 0.938 on a second, smaller corpus). 4.2 ms per vec-step for
  8 environments on CPU, ~3% of a step. This is the same VLM->detector
  distillation recipe as the 2026-08-07 result, applied to a scalar.
- **Use it as a POTENTIAL, never a reward.** F = gamma*Phi' - Phi
  telescopes, so swinging the camera to and fro earns <= 0; a one-way
  approach earns ~the change in potential. Clip the term (a distilled
  predictor is not noiseless) and suppress it across scene changes
  (two rooms are not two views of one thing).
- **The distilled potential saturates at the corpus.** The reasoner
  rarely scores a distant landmark above 4-5/10, and the CNN cannot
  predict values its labels never contained.

### The with/without comparison, and what it says (2026-08-11)

Matched protocol: one shared 20-min exploration corpus; both arms
resume the SAME checkpoint, load the SAME 23-savestate ring, run the
SAME config for 25 min. One term differs. Metrics were fixed in
`rl/compare.py` before either arm ran.

| | A: no reasoner | B: bridge |
|---|---|---|
| env steps / train steps | 109272 / 1608 | 119256 / 1764 |
| episodes | 96 | 112 |
| **scene advances (PRIMARY)** | **0** | **0** |
| novelty cells | 693 | 318 |
| median radius from centroid | 828 | 433 |
| explored span | 6823 | 4386 |
| mean potential over own frames | 0.044 | 0.076 |
| frames with potential >= .35 | 2.9% | 6.4% |

- **The bridge moved its own construct and not the objective.** Arm B
  looked at the referent about twice as much (its own number, so this
  is not independent evidence) and entered no new scene, same as the
  control. Two-sided binomial on 0 vs 0: p = 1.0. THE NORTH STAR WAS
  NOT REACHED.
- **It bought that by exploring roughly half as much**: novelty cells
  -54%, median radius -48%, span -36%. The shaping term out-competed
  the novelty bonus and the agent stopped covering ground.
- **Why, measured:** the distilled potential carries essentially NO
  positional information at this range. Over 1741 frames,
  |corr(potential, position)| <= 0.095 on every channel, and the
  top-decile-potential frames sit 238 units from the overall centroid
  in a 2000-unit spread. Prominence goes as 1/distance, so a landmark
  thousands of units away has a gradient far smaller than the swing
  from turning the camera. **The policy satisfied the reward with the
  camera instead of its legs, and that was the cheapest correct
  response to the signal it was given.**
- **The differential repair does not rescue it.** Regressing the CHANGE
  in potential on the CHANGE in position along the agent's own
  trajectories (differencing should cancel a shared camera state):
  pooled over 2542 pairs, R^2 = 0.0094, permutation p = 0.0025. Real
  but negligible, and the recovered direction is dominated by ALTITUDE
  (+0.82 on the vertical channel) -- climbing improves the view --
  rather than by approach.
- **The law this generalises to:** a visual-prominence potential has a
  usable gradient only within a neighbourhood of the referent whose
  scale is comparable to the current distance to it. Far outside that,
  it degenerates into an orientation signal, and an agent will satisfy
  it by aiming rather than travelling. Distilled prominence is a
  STEERING signal for a referent already close; it is not a
  navigation signal for one across the map. Anything built on it needs
  a second term that pays for locomotion, or a referent that grows as
  the agent moves.
- **Ring 1 agrees.** Fresh boots, pixels only, 3000 decisions, n=4 per
  arm: both reached the world 4/4, 0 stars, 0 scene changes. Arm B
  moved LESS on a fresh boot too -- median max displacement 1308 vs
  1906, median path 22098 vs 43637 -- which is the practice diagnosis
  showing up in the ring that counts. Cited against the frozen
  scripted BASELINE (.800 castle entry, 2026-08-08), not a re-run.
- **What is NOT refuted:** every stage before the potential worked and
  is reusable — recognition, naming, grounding-as-filter, the
  landmark/target split, spread-based referent selection, and
  distillation at Pearson 0.94 for 4.2 ms per vec-step. The failure is
  specific and located: the quantity chosen for the referent does not
  vary with position at the distances involved.

## Portals: the referent an agent cannot satisfy by aiming (2026-08-11, later)

The law above asked for "a term that pays for LOCOMOTION, or a referent
that grows as the agent moves". This is the first branch, taken
literally, plus three MECHANICAL defects the same measurement exposed.
Numbers here are offline; the fleet run testing them is `runs/v3/portal-1`.

- **The mechanism.** Invert the question. Instead of asking a reasoner
  WHERE TO GO, ask the GAME WHERE IT HAS EVER CHANGED. Whenever the
  adapter's discrete scene channel changes between two decisions -- in
  this run or in any logged experience -- the state one decision earlier
  is a PORTAL. `Phi(s) = -||pos(s) - pos(portal)|| / scale` then has a
  gradient of constant magnitude at EVERY distance, along the ground, and
  the camera cannot move it by one unit. `rl/portals.py`, game-agnostic;
  it needs only the scene channel and the position channels.
- **THE DISTANCES, measured.** Fresh-file spawn is (-1328, 260, 4664),
  identical on every boot (sd 0). The castle door portal is
  (-0.5, 803, -3286.9) -- **8079 world units from spawn**. Two
  independent corpora agree on it to 1.1 units: runs/phase2/campaign
  (n=103) and runs/core/c1 telemetry (n=59), mined separately.
- **The whole scene graph is already in the logs.** 370 in-world scene
  transitions across 114 boot logs + 42 fleet telemetry logs, merged into
  four portals: castle-grounds->interior (n=162), interior->grounds
  (n=114), and **interior->Bob-omb Battlefield (n=4 and n=2, at
  (-5197, 307, -292))**. The chicken-and-egg the previous report named --
  close-ups need approach, approach needs close-ups -- was already broken
  by data on disk. Seeding is an accelerant, never a requirement; every
  seeded record carries its corpus and no claim may credit one.
- **Two guards the mining needs, both generic.** (1) CONTINUITY: the
  decision a scene tears down reports a reset position, so walk back to
  the newest sample whose step from its predecessor is a step a body
  could take. (2) DWELL: a scene occupied for one or two decisions was a
  loading state, not a place. Without (2) the miner produced a portal at
  the coordinate origin (from a (9,2)->(9,1) internal warp) and
  double-counted every transition that crossed a load gap.
- **The landscape is walkable.** Along the straight line spawn->door, at
  39 evenly spaced waypoints, the nearest position anything has ever
  occupied is 167 units away on average, 317 at worst. Gradient descent
  on this potential is not descending into a wall. Over 88 logged
  successful approaches, 59.9% of moving decisions reduced the distance
  (median), path efficiency 0.238 -- that is the scripted chain's
  wandering, not a bound on the potential.

### Three mechanical defects, each measured, each fixed

- **EPISODES WERE STRUCTURALLY TOO SHORT.** `episode_max_ticks` was 600
  for every learned-behaviour experiment ever run here. The scripted
  BASELINE -- the only thing in this repo's record that has ever entered
  the castle -- needed **min 786, median 926 decisions from its first
  in-world tick** over 60 entries (min 788 / median 1083 over the 16
  gate-window entries). No policy could have reached the door inside the
  episode it was given, however good. Now 1200.
- **THE SHAPING TERM PAID FOR STANDING STILL, PROPORTIONALLY TO
  DISTANCE.** `F = g*Phi' - Phi` with `g < 1` and `Phi = -d/scale`
  carries `(1-g)*d/scale`. At the settings every arm ran (gamma .997,
  scale 500) and the real 8079-unit distance that is **+0.048 per
  decision for doing nothing** -- the same size as the entire novelty
  bonus, pointing away from the target. Ng-Harada-Russell invariance
  still holds for an OPTIMAL agent; a learner with a wrong critic and a
  15-step imagination horizon reads it as "far away pays". Fixed by a
  separate `reward_shaping_gamma = 1.0`: the sum then telescopes exactly,
  so a loop is worth precisely zero and standing still is worth nothing.
- **THE REWARD RATIO WAS BACKWARDS.** At scale 500 / weight 1, walking
  straight at a target at ~90 units/decision paid 0.18, against a novelty
  bonus of up to 0.05 and the standing bonus above. Directed travel was
  worth ~2-3x wandering. At scale 100 / novelty .01 it is worth ~100x
  (0.90 vs ~0.01), and a full traverse is worth ~81 against ~5-15 for a
  wanderer.

### The other new generic primitives

- **Displacement ratchet** (`reward_displacement_weight`): pay for each
  new record distance from where this leg of the episode began. Not
  potential-based and it does not need to be -- a quantity that only
  increases within an episode cannot be farmed by pacing. This is the
  cold-start half: it is how an agent finds its first portal.
- **Approach minting** (`rings.py`, provenance `approach`): mint a
  savestate on each new closest approach to the active target. Because an
  approach must beat the record by one novelty cell, the number of such
  mints over a run is bounded by (initial distance / cell) ~= 40, which
  is why it can safely jump the rate limit that protects the fleet. The
  ring becomes a ladder and `sample_near` climbs it.
- **Walk-through, not stop-at** (`terminate_on_new_scene_only`): only the
  FIRST entry into a scene ends the episode. Otherwise every episode
  stops one stride inside the room it just reached and a scene graph can
  never be climbed past its first rung. On a re-entry the episode is
  re-anchored and re-targeted to the new scene's portal, so one episode
  can chain grounds -> castle -> course.
- **Boot-anchor starts** (`spawn_start_fraction`): a share of episodes
  start where ring 1 starts. A ring is a curriculum and the claim ring
  never sees it; without this the policy is trained only on states it
  will never be handed on a fresh boot.
- **Fleet stagger**: only the first episode of instance i is shortened to
  `max*(i+1)/n`, after which the phases never re-align. Eight lockstep
  resets were stalling the fleet on eight simultaneous LOADBs and filling
  the replay buffer with eight copies of the same slice of the run.

### The record to beat (pre-registered, 2026-08-11)

- Closest any v3 policy has ever come to the castle door, over all 5602
  logged frames of the whole v3 record: **5876 units** (bridge-a; the
  experience log samples one frame per 30 vec-steps, so this is an
  undersampled minimum -- the new run's `best_approach` is measured every
  decision and the two are not exactly comparable).
- Scene advances by a learned policy, all time: **0**.
- A 7-minute smoke of the new mechanism (360 train steps) went from 8079
  to 6568 by the approach ratchet. That is not evidence of learning at
  n=1 over 7 minutes; it is the plumbing producing a number.
### portal-1: 5.2 h, and what it actually measured (2026-08-12)

Stopped at 5.2 h of its 15 h budget on a diagnosis, not a schedule.
314 min, 1,109,664 env steps, **17,289 train steps** (10x any previous
arm), 977 episodes, 0 restarts, 0 censored. **0 scene advances.**

- **93% OF THE RUN HAD NO TARGET.** The Director shelved `reach-16-1`
  -- the run's entire objective -- 40 minutes in, under the rule "no
  success in 60 attempts". `weights()` then had nothing in it and every
  episode fell through to EXPLORE, which has no target and therefore no
  shaping. 911 of 977 episodes were unshaped. The portal potential was
  barely tested. A traverse the scripted baseline needs ~926 decisions
  for will not be finished inside 60 episodes by a policy still learning
  to walk -- and `best_distance` was still improving when it was shelved.
  FIXED: shelve on no IMPROVEMENT, not no success.
- **THE INSTRUMENT WENT BLIND WITH IT.** `best_approach` was only
  updated for the target an episode was chasing, so it froze at 5941 and
  read as a flat line for four hours. The agent's own logged frames say
  it actually reached **1783 units** from the door -- against an
  all-time v3 record of 5876 on the same instrument. A progress number
  that goes blank when a mechanism is descheduled is worse than no
  number. FIXED: measure every known target on every played decision,
  whatever is scheduled.
- **AND THE AGENT WAS IN THE MOAT.** All twelve of its closest states
  sit at y = -161: **964 units BELOW the door**, in the water, 1500 out
  in the horizontal. Mean episode return climbed 2.9 -> 26.6 over five
  hours while distance to the door did not move. What it learned to
  maximise was the displacement ratchet.
- **The law, generalised.** An UNDIRECTED LOCOMOTION BONUS IS SATISFIED
  BY THE CHEAPEST LOCOMOTION AVAILABLE, and in a 3D game that is
  FALLING. This is the same shape as "an orientation signal is satisfied
  by aiming" -- the agent takes the cheapest action that moves the
  quantity you paid for. The ratchet pays equally for travel in every
  direction while a target pays for one, and there are many wrong
  directions: running 8000 units the wrong way was worth 30% of walking
  8000 units to the door. FIXED: the displacement term now stands down
  whenever the episode has a target. It is the COLD-START term -- how an
  agent finds its first portal when the scene graph is empty -- and
  nothing else.
- **What survives from portal-1, positively:** undirected locomotion
  plus count-based novelty, at 1200-tick episodes with the shaping-gamma
  fix, took the agent from a 5876-unit record to 1783 units in five
  hours, and 13,163 novelty cells. Exploration is no longer the
  bottleneck; direction is.
- Latent bug found by the test written for the fix: `RingMinter.consider`
  returned from the approach branch BEFORE recording the scene, so a
  scene could look unvisited on a later decision. Bookkeeping now runs
  first, unconditionally.

### portal-2: the mechanism works, and it is aimed at the wrong thing

Relaunched with the three fixes. Stopped by the owner after 22.65 min
on a CEILING argument, not a failure. 1,214 train steps, 67 episodes,
0 restarts.

- **8079 -> 235 units from the castle door, in 22 minutes.** On the
  right surface: the closest logged frames sit at y = +48 to +60
  RELATIVE TO THE DOOR, i.e. on the castle steps; only 1.3% of frames
  were at moat depth at all. portal-1 needed five hours to reach 1783
  and did it 964 units under water. The three fixes are worth roughly a
  factor of 8 in reach and a factor of 14 in time.
- Still **0 scene advances** — it had not yet crossed, and 235 is
  outside even the 150-unit target radius. Whether another hour would
  have carried it through is UNMEASURED and now will not be.

### THE CEILING, which is why this line of work stops here

A scene-transition potential is a SCENE-GRAPH CLIMBER. It carries
exactly zero information about any objective that lives INSIDE a scene,
and the mission's objectives do:

- The first star is at the top of Bob-omb Battlefield's mountain, and
  costs a long climb, then three grab-carry-throw cycles on King
  Bob-omb, then touching the star. **The scene channel is constant
  through all of it.** Phi is flat. There is no gradient to follow
  because nothing about the star is a transition.
- **Portals only exist where something already crossed.** The seeded
  memory has portals out of scene (16,1) and (6,1) and NOTHING out of
  (9,1): the whole 47 GB corpus contains ZERO stars in 3,078,010 rows,
  so no crossing past the painting was ever recorded to mine.
- Worse than empty. Once the agent enters Bob-omb Battlefield and
  leaves once, it observes a (9,1)->(6,1) portal FOR ITSELF, and that
  becomes the only portal out of (9,1). The single thing the mechanism
  would ever pay the agent to walk toward inside the level is **the way
  out.**

So the best case of a perfect portal run is: castle grounds -> castle
-> into the painting -> stand at the bottom of the mountain with a flat
potential and a reward pointing back at the exit. A run whose perfect
outcome still leaves the star unreachable is not worth the machine.

**What is worth keeping.** The portal potential is a correct and
now-demonstrated answer to ONE question: how to cross a threshold you
have a record of crossing. Keep it as the inter-scene term. The open
problem it does not touch — and the one the mission actually hangs on —
is DENSE PROGRESS WITHIN A SCENE toward an objective that emits no
telemetry event until the moment it is achieved. The star counter is
the only channel that fires, and it fires once, at the end, after a
mountain and a boss.

- **The A/B cannot be run concurrently.** `src/sm64rl/backend2.py` takes
  a named singleton mutex (`sm64rl-single-native-process`) per PYTHON
  PROCESS. Eight instances inside one process is fine; two processes is
  refused. So a matched-budget arm costs a second night unless that
  lease is deliberately revisited -- which is a substrate change, and
  was not taken while an unattended run depended on that substrate. Two
  4090s and 76% of the CPU were idle; the lease is the only obstacle.

## Goal conditioning, and a metric that counts DECISIONS (2026-08-12)

The three mechanisms above — prominence, the ratchet, portals — were each
aimed at the obstacle in front of the agent at the time. The shared
defect was not any of the three quantities: it was that THE POLICY HAD NO
GOAL INPUT, so nothing in its observations distinguished one objective
from another and every new objective needed new reward code. What follows
is the offline kill-probe of the replacement, run before any live spend.

### The construction

`Phi(s | g) = -d(s, g) / scale`, where d is a LEARNED REACHABILITY METRIC:
expected DECISIONS from s to g. `rl/reach.py`, game-agnostic — it consumes
the adapter's declared position channels and its opaque scene ids and does
not know what any of them mean.

- **A quasimetric BY CONSTRUCTION.** An encoder into a latent space and an
  Interval Quasimetric Embedding head. d(x,x) = 0, d >= 0, the TRIANGLE
  INEQUALITY, and asymmetry hold at EVERY parameter setting, not only at
  an optimum. Verified numerically: max triangle violation <= 0 over 256
  random triples; mean |d(x,y) - d(y,x)| = 0.56 at init.
- **The only thing the data is asked for is LOCAL:** for consecutive
  decisions, d(s_t, s_t+1) <= 1. The objective then maximises the spread
  of all other pairs under that constraint, and because the triangle
  inequality is architectural, the largest value a pair can take is the
  length of the shortest observed path between them. **Maximising under
  the local constraint recovers SHORTEST-PATH distance from single
  transitions alone.** This is why not regression: the corpus has path
  efficiency 0.238 — it WANDERS — so regressing elapsed decisions onto
  observed gaps learns the wandering. QRL never asks how long anything took.
- **Scene crossings are ordinary one-decision edges** in the same graph
  (the last continuous sample before the tear-down, to the first after).
  So one metric spans a whole scene graph and SUBSUMES the portal
  potential rather than sitting beside it.

### The offline kill-probe (`rl/reach_probe.py`)

267 logs from runs/phase2/campaign + runs/core/c1 -> 1158 contiguous runs,
3,899,672 in-world decisions, 137 scene crossings, scenes (16,1) (6,1)
(9,1) (9,2). Held out BY RUN, never by row: 926 train runs (3,200,437
rows) / 232 held-out runs (699,235). 30,000 QRL steps at batch 1024, ~8
min on one 4090. Goal = the castle-door portal read out of the MINED
portal memory (n=162), never a typed coordinate.

Criteria and thresholds were written down before the numbers came back.

| | criterion | result | mark |
|---|---|---|---|
| C1 | sanity: local mean in [0.3,3.0], spread/local >= 3 | local 0.70, spread 466, ratio 669, d(s,s)=0 exactly | PASS |
| C2 | spearman(d, decisions-to-arrival) >= .50 | **0.687** (n=18,869, 54 arriving runs) | PASS |
| C3 | must beat Euclidean on C2 by >= .05 | 0.687 vs **0.689**, margin **-0.002** | **KILL** |
| C4 | matched moat/level ratio >= 1.5, p < .01 | **2.96**, p = 0.0005 | PASS |
| C5 | monotone fraction >= Euclidean's | 0.634 vs 0.631 | PASS |

**C4, in full, because it is the point.** Held-out states in the castle
grounds within 4000 units of the door, split by height relative to the
door plane and then MATCHED on Euclidean distance to it (2869.7 vs 2862.1
world units — matched to 0.3%; after matching, Euclidean's own ratio is
1.003 BY CONSTRUCTION, so this criterion can only be passed by knowing
something Euclidean does not). n = 5302 per group. Water states (median
1113 units BELOW the door) read **439 decisions**; states level with it
read **148**. Ratio 2.96, permutation p = 0.0005.

### C6: who is actually right — the ground truth (NOT pre-registered)

C4 only shows the metric DISAGREES with Euclidean distance. C6 was written
AFTER C3 failed, and that disclosure is part of the result. It asks the
data who is right, on every held-out state near the castle, matched again
on Euclidean gap (3020.6 vs 3021.5):

- **ZERO of 3000 matched water states were on a trajectory that ever came
  within 300 units of the door.** 3.57% of the matched level states were.
  Permutation p = 0.0005. 74 distinct runs contributed water states and
  81 contributed level ones, so this is not one trajectory's accident.
- Among matched states that DID arrive (a wider match, without the
  near-castle restriction), water states took **697.6** decisions and
  level states **182.0** — a true ratio of 3.83 where Euclidean says 1.00
  and the learned metric says 1.79. **The metric understates the gap; it
  does not invent it.**

This is the same fact portal-1 paid five hours to learn: its twelve
closest states were all 964 units below the door, in the water, and it
never got out. The moat is a trap, and a metric that counts decisions is
the first thing this program has built that can see it before falling in.

### C3, failed as written, and why the criterion could not work

C3 is a real failure to report and a criterion that had no discriminating
power on this corpus. Every held-out state with transit ground truth sits
on the open lawn between spawn and the door — measured earlier in this
file, the straight line between them is walkable, with the nearest
ever-occupied position 167 units away on average. **Where the ground is
open, Euclidean distance IS the truth**, so a comparison restricted to
states that successfully arrived is a comparison on the population where
the thing being tested cannot appear. C7 tried to fix it by restricting to
states below the door plane and returned NOT EVALUABLE for the strongest
possible reason: after the near-castle restriction there are **zero**
held-out states in the water that ever reached the door. There is no
transit to correlate against because the water is a trap.

The honest summary: the learned metric MATCHES Euclidean where Euclidean
is right, and departs from it — correctly, against ground truth — where it
is wrong. That is what a shaping potential needs to do, and it is not what
C3 was written to detect.

### Calibration, cold start, and what is still wrong

- **The metric is monotone but COMPRESSED.** It predicts 141 decisions
  where the truth is 380: calibration slope 0.28, and the mean distance
  over real one-decision transitions is 0.70 rather than 1.0. As a
  potential this only sets the scale constant. As a literal claim about
  "expected decisions" it is out by ~3.5x, and the cause is the soft local
  constraint (mean squared excess 1.14 at the end of training) plus
  insufficient propagation over 3.2M states in 30k steps.
- **COLD START (5% of the runs, 46 runs, 8000 steps): the moat result gets
  STRONGER, not weaker** — ratio 6.57 (p = 0.0005), C2 0.629. C5 fails at
  the small share (0.576 vs 0.631). The mechanism does not need the corpus;
  the corpus is an accelerant.
- A synthetic control is a golden test (`tests/test_rl_reach.py`): two
  points 3.0 units apart with a wall between them and 44 decisions of walk
  around it, against two points 19.2 units apart across open ground. The
  learned metric ranks them the right way round; Euclidean gets it wrong by
  6.4x. The test fails if the metric ever collapses to Euclidean.

### The 60k-step confirmation, and a runaway that only long runs show

Retrained to 60,000 steps on the same split: C4 moat ratio **3.29**
(p = 0.0005), C6 arrival rate **0.0% water vs 3.33% level**, C2 0.688,
C3 margin -0.001. The mechanism strengthens with training. The
CALIBRATION does not:

- **THE QRL DUAL RUNS AWAY WHEN THE TOLERANCE IS UNACHIEVABLE.** At
  `constraint_tolerance = 0.01` the local constraint is never satisfied
  on this corpus, so dual ascent raised the multiplier every step and
  never lowered it: 58 -> 299 between 6k and 48k steps. The penalty then
  dominates the objective and the metric SHRINKS -- mean random-pair
  distance 544 -> 329, mean one-decision distance 1.06 -> 0.59,
  calibration slope 0.28 -> 0.21. **A metric that gets worse the longer
  it trains is a runaway dual, not a modelling failure.** Fixed: the
  tolerance is now an achievable 0.25 and the multiplier is capped. The
  live tripwire is `reach_lambda` sitting at its ceiling while
  `reach_spread` falls.

### Does it work from PIXELS? The claim-time question, measured

A ring-1 claim run has no telemetry, so the reward-side metric above is
illegal there. The same construction was trained on FROZEN DINOv2-S
features instead of coordinates (`rl/reach_probe_visual.py`): 114 boots,
735,324 in-world decisions, held out BY BOOT, scene id WITHHELD (it is
telemetry), PCA to 64 dims fitted on train boots only.

- **The moat is visible from pixels, weakly.** 1385 matched pairs
  (matched to 0.01% on world Euclidean gap): water **41.1** decisions vs
  level **28.5**, ratio **1.44**, p = 0.0005. Raw DINO distance on the
  same pairs gives 1.11 (cosine) / 1.08 (L2). Ground truth on those
  pairs: **0.0% of water frames vs 45.8% of level frames** were on a
  trajectory that later reached the door. Direction right, magnitude
  weak (the telemetry metric gets 2.90 on the same test).
- **THE POSE-DOMINATION LAW DOES NOT TRANSFER TO A LEARNED QUASIMETRIC.**
  Within-place SD / across-place SD over 269 clusters: learned **0.080**,
  raw DINO cosine 0.445, world Euclidean 0.014. This is the first thing
  built on frozen features in this program that is not pose-dominated.
  THE COUNTER-FACT, and it is binding: two frames of ONE SPOT with
  different cameras read **157 decisions apart on average** (p90 836).
  Pose stability holds for distance to a fixed ENSEMBLE of goal frames,
  never for single-frame-to-single-frame distance.
- **It does not beat raw cosine on transit time.** Spearman: learned
  0.529, world Euclidean 0.548, raw DINO cosine 0.512. Margin over the
  free baseline +0.015, against a pre-registered bar of +0.05. On
  below-plane frames the learned metric doubles Euclidean (0.538 vs
  0.239) but raw cosine matches it at 0.520 -- that win belongs to the
  FEATURES, not to the quasimetric.
- **It inverts at cold start.** 5 boots / 30,869 rows: the moat ratio
  goes to **0.13** -- it calls the water 7.6x CLOSER than the steps. The
  pixels-side construction needs far more data than the telemetry side,
  which passed its equivalent.
- The moat effect is BASIS-DEPENDENT (PCA-64 gives 1.44, a seeded random
  projection gives 1.78 with a worse transit correlation), so 1.44 is not
  a stable estimate.

**The ruling.** Do NOT put the visual metric in the loop as a dense
progress signal. It IS good enough for a coarse monotone "am I closer /
have I arrived" judgement (AUC 0.83-0.94 across distance bands) PROVIDED
the goal is a DECK of frames rather than one image. So: the reachability
REWARD stays on ring-2 telemetry inside savestate practice, where it
passed; the claim-time goal advance is a fixed decision budget, with a
pixels-side arrival test over a multi-frame goal deck as the upgrade the
next session can drop in.

### What the first LIVE smoke of the goal loop found (2026-08-12)

Five minutes, 4 instances, 232 train steps. Three defects no offline test
could have produced, all fixed with golden tests:

- **THE ARRIVAL FARM.** The Director offered a goal minted from the
  agent's own recent position; the agent was already inside the arrival
  radius; the bonus fired on the decision the goal was set; the provider
  was asked again. **1409 arrivals in 1508 decisions, mean episode return
  1691.** A goal must be something still to DO. A satisfied goal is now
  refused, a goal already paid for this episode is refused, both refusals
  are counted, and a refused episode is asked again once it has moved.
  Same run after the fix: **mean return 4.29**, 15 goals set, 0 farmed.
  This is the fourth time in this program a dense signal has been
  satisfied by the cheapest available means; it is now the first one
  caught in five minutes instead of five hours.
- **THE METRIC CALLED ITSELF READY AFTER ONE TRAIN STEP**, so the goal
  potential swapped rulers -- world units for decisions -- on a network
  whose mean one-decision distance was 0.10. `ready` now needs a step
  floor (default 2000).
- **GOAL MINTING WAS HANDED NATIVE-RESOLUTION FRAMES** and rejected all
  29 of them, reporting "0 minted" in a way that reads as "the agent
  found nothing worth a goal". The bank holds observation-sized images.
  8 minted after the fix.

### The adversarial review, and the one that would have cost the night

19 agents over the new stack: four reviewers by failure class, then every
candidate finding handed to an independent skeptic told to REFUTE it. 15
candidates, 4 survived with reproductions. The classes were chosen from
this file's own history -- a signal satisfied by the cheapest means, a
blind instrument, a silent degradation to the control arm, a component
that needs history, a boundary leak -- and three of the four survivors
were in those classes.

- **THE ENVIRONMENT'S REWARD WAS DISCARDED BEFORE TRAINING.** The
  learner replaced `reward` and `is_terminal` wholesale for EVERY sampled
  sequence whenever a relabeller was installed, not only for the rows
  hindsight relabelled. The relabeller's reward knew three terms: the
  step cost, goal shaping, the arrival bonus. Everything else was stored
  and thrown away -- the progress counter (on this adapter that is **THE
  STAR**, the only channel the mission's objective ever fires), the death
  penalty, the scene bonus, novelty. Reproduced end to end: an episode
  taking a star at step 5 (+10) and dying at step 7 (-1) was stored as
  return +8.98 with two terminals and reached the learner as **eight
  copies of the step cost with no terminal at all**. The cheapest
  behaviour under the reward the learner actually optimised was to die
  immediately. Fixed by splitting the scalar where the split is known:
  the batch carries the goal's own share, the relabeller mirrors
  `reward - goal_reward` and the environment's terminal, and relabelling
  only ever swaps the goal terms. **Relabelling changes what the agent
  was TRYING to do; it must not change what happened to it.**
- A goal refused for being where the agent already stands left its TARGET
  behind, so the episode was shaped toward a place it never left, paid
  +10 for arriving, and banked a SUCCESS the Director believed.
- Goal minting was gated on the experience log, which stops at
  `frame_log_cap`; minting therefore stopped permanently part-way through
  a long run, with no counter saying why.
- A goal task could never mint an approach savestate, because the runner
  passed `record.target` and a goal task's target is always None.

The A/B arm that had already run 35 minutes to completion on the broken
reward was deleted rather than kept.

### What a goal from a reasoner CAN and CANNOT be (state this before the A/B)

The refuted operation was turning the reasoner's words into a COORDINATE:
a frame's telemetry position is where the agent STOOD WHILE LOOKING at
the thing, so "the castle entrance" bound to four frames taken from
across the lawn and was worth zero progress. A goal-conditioned policy
needs a PICTURE, which is why this line of work is open again -- but the
reward half of a goal is still a position, and it is still the position
the agent stood at.

**So the honest claim for a reasoner-proposed goal is: it selects WHICH
OF THE AGENT'S OWN STATES ARE WORTH RETURNING TO.** It cannot name a
place the agent has never been; that remains refuted and no part of this
design revives it. What the A/B therefore asks is a narrower and
answerable question: does a reasoner pick better places to go back to
than a visit-count heuristic does? Any result must be reported in those
terms and never as "the reasoner directed the agent somewhere new".

Two consequences already visible in the smoke: the goal setter picks,
among the frames that bound, the one with the LARGEST BOX -- apparent
size goes as 1/distance, so that is the nearest place the agent stood
while looking, which is a direct repair of the measured failure. And
because every goal is a place the agent has been, most goal offers are
refused as ALREADY SATISFIED (32 refusals against 15 accepted in a
five-minute smoke). That number is now reported per run, and a goal
source whose proposals are mostly the present is visible rather than
hiding behind a busy queue.

### THE GOAL A/B: does the reasoner's intelligence matter? (2026-08-12)

The comparison this program has owed itself from the start, run at last.
Two 30-minute practice runs, 8 instances, IDENTICAL config except
`goal_selector`. Both seeded with the same trained reachability metric.
Metrics were fixed in `rl/compare.py` before either arm finished, and the
PRIMARY is deliberately a reference NEITHER ARM PRODUCED and neither is
rewarded for approaching: the castle-door portal mined from pre-existing
logs, measured over each arm's own remembered frames.

| | A: novelty (control) | B: reasoner |
|---|---|---|
| env steps / train steps | 88,480 / 1333 | 83,808 / 1260 |
| episodes / successes | 147 / 30 | 139 / 22 |
| **closest to the reference (PRIMARY)** | **5853** | **6122** |
| **scene advances (PRIMARY)** | **0** | **0** (binomial p = 1.0) |
| novelty cells | 917 | **651 (-29%)** |
| explored span | 6789 | **5599 (-18%)** |
| median radius from centroid | 327 | **201 (-39%)** |
| goals banked / set / reached | 96 / 177 / 27 | 80 / 161 / 19 |
| goals refused as already satisfied | 60 | 59 |
| mean episode return | -13.8 | +2.8 |

**THE REASONER ARM DID NOT DO BETTER, AND EXPLORED LESS.** It ended 269
units FARTHER from the reference than the control and covered 29% fewer
novelty cells. Its higher mean return is its own construct, not evidence:
a run that proposes closer goals earns more per episode by definition,
which is exactly why the primary is an external reference.

**The mechanism itself worked.** 140 objectives elicited over the run,
**51 grounded (36%)**, 21 emitted as goals, 7370 VLM calls, no failures.
Grounding-as-filter did its job; the arm was genuinely treated, not
silently degraded to a control (the defect that would have caused that
was found and fixed six hours earlier, and is recorded above).

**What this is NOT.** n = 1 run per arm. Two runs cannot separate a small
effect from noise, and nothing here refutes the reasoner in general. Arm
B also got 5% fewer env steps because the VLM shared the machine -- real,
disclosed, and far too small to explain a 29% exploration gap.

**What it IS.** No evidence that reasoner-selected goals beat the agent's
own visit counts at this budget, with the direction against. And the
exploration collapse REPLICATES the 2026-08-11 prominence A/B exactly --
"it bought that by exploring roughly half as much", novelty cells -54%,
median radius -48%. Twice now, a run given the reasoner's construct has
narrowed its own coverage. That pattern is worth more than either result
on its own, and the next attempt should predict it and control for it.

### The goal-conditioned stack this feeds (built 2026-08-12)

- **A goal is an IMAGE plus the ring-2 state it was captured at plus its
  provenance** (`rl/goals.py`). Only the image half ever reaches the
  policy; `rl.ring2.PolicyObservation` now carries a FIELD WHITELIST and
  every field on it is constructively proven to be a uint8 image and to
  refuse telemetry-shaped values. `rl/learner/` is statically forbidden
  from importing `rl.goals` or `rl.reach`, and from naming "position" or
  "scene" anywhere in its code.
- **The world model stays goal-agnostic.** Dynamics do not change because
  the agent wants something, so ONE world model serves every goal; the
  goal conditions the reward head, the continue head, the critic and the
  actor, and is held constant through an imagination rollout.
- **Hindsight costs no memory.** A relabelled goal is a frame from the
  sampled window itself, so it is a POINTER into the replay's own pixels.
  The learner passes the addresses it sampled to an INJECTED relabeller and
  gets back (which frame is the goal, per-step rewards, where it was
  reached) without ever learning what the numbers mean.
- Golden-tested properties: a loop through the goal potential is worth
  exactly the step cost (it telescopes — the farmability failure that cost
  this program two nights); hindsight produces a usable goal and a dense
  reward from ONE window with an empty bank and no metric, which is the
  cold-start contract.

## REPLAY IS BIT-EXACT: goals ahead of experience exist (2026-08-12)

The binding limitation stated after the goal A/B was that EVERY goal in
the stack is a place the agent has already stood, because a goal minted
from experience or bound to one of the agent's own frames IS one. The
first of the three named ways out was replay-to-savestate, listed as
UNTESTED. It is now tested, and it holds exactly.

- **THE MECHANISM.** The pre-v3 corpora record `(stick_x, stick_y,
  buttons)` for every decision from POWER-ON, and the boot-lineage
  ledger beside them records the UUID the native seed was derived from
  (`derive_native_environment_seed`, then `random_seed((u16)seed)` over
  the wire). Boot a process with that lineage, feed the logged controls
  back at three native frames per decision, and the emulator retraces
  the trajectory. `rl/replay.py`, game-agnostic; the only game-specific
  thing it touches is the adapter's own `history_fields` mapping.
- **THE CENSUS, pre-registered before any number came back.** All 114
  boots of runs/phase2/campaign, 5000 decisions each, **504,002
  decisions replayed**. D1 first divergence (position error > 1 unit):
  **NONE, on any run**. D2 exact-match fraction: **1.000 on every run** --
  not "within tolerance", bit-identical floats. D3 scene agreement:
  **253 scene transitions reproduced at the same decision index**, 0
  mismatches. 0 restarts, 0 missing frames. 662 s of wall clock for the
  whole census on one 12-instance fleet.
- **WHAT IT UNLOCKS, counted.** SAVEB at any tick is a start state and
  the frame at that tick is a goal picture, anywhere a logged trajectory
  ever went. In this corpus: **60 of 114 boots entered the castle
  interior** (161,128 logged decisions there) and **6 REACHED BOB-OMB
  BATTLEFIELD** (10,293 decisions, 465 distinct 200-unit cells in the
  deepest one). No v3 policy has ever been in either. The mission's
  first star is in the second of them.
- **THE DISCLOSURE, which travels with the data.** This is an
  ACCELERANT with the same discipline as a seeded portal: it needs a
  corpus, so on a new game it mints NOTHING and the cold-start path is
  unchanged. Every minted record carries its corpus, run id, tick, seed
  and lineage, and NO CAPABILITY CLAIM MAY CREDIT ONE. A replayed state
  is training data (ring 2/3), never competence. The claim discipline is
  untouched: ring 1 is still fresh boots, pixels only, no savestate.
- Minting is filtered by `--rare-scenes N`, which ranks the corpus's OWN
  scene channel by how few decisions it holds and keeps the rarest.
  Generic (a one-scene game makes it a no-op), and it spends the disk
  where the corpus is thinnest instead of where it already has half a
  million samples.

## THE FRONTIER: why the last A/B could not attribute anything (2026-08-12)

The redesign the null demanded, and the defect it repairs.

- **THE PREVIOUS A/B VARIED TWO THINGS AT ONCE.** The control ranked
  every row of the deck by visit count; the reasoner arm bound
  objectives against a farthest-point spread of the same deck. Different
  candidate sets AND different rules. "The reasoner chooses badly" and
  "the reasoner was handed a different menu" are not separable in that
  design.
- **AND BOTH COULD SELECT BACKWARD.** A deck is dominated by where the
  agent spends its time, which is the middle of what it already covers.
  Nothing structural stopped either arm proposing a goal well inside the
  visited region, and the reasoner arm's coverage fell 29%.
- **THE FIX IS STRUCTURAL, NOT A PROMPT.** `rl/frontier.py` computes ONE
  candidate set from the EDGE of experience and both choosers are handed
  it. Three generic quantities over the adapter's declared channels, in
  the novelty reward's own cells: EXPOSURE (empty axis-neighbours -- the
  hard filter, and the reason selecting backward is unavailable), DEPTH
  (distance from the boot anchor in the learned metric's EXPECTED
  DECISIONS, Euclidean when untrained -- the ranking), RARITY (visit
  count -- the tie-break). `config.goal_supply` picks the supply and
  `config.goal_selector` picks the chooser: two switches, because the
  last A/B moved both.
- **THE FRONTIER MOVES BY ITSELF.** Cells fill in, their neighbours stop
  being empty, and they drop out. Nothing schedules it and nothing is
  re-tuned. This is also the only cold-start-legal source of a distant
  goal: goals get further out exactly as fast as the agent does.
- **THE REASONER'S SEAT IS BINDING, AND IT DEFERS.** `BindingChooser`
  elicits an objective and asks, of each FRONTIER frame and nothing
  else, "is this thing in this picture" -- the ~0.9 operation. It never
  ranks (measured at chance). An objective visible from no frontier
  state produces no goal: the arm falls back to the control's rule over
  the same candidates and COUNTS the deferral. `reasoner_fraction` is
  how much of the arm was actually treated, and a run where it is near
  zero is two control arms and must be readable as one.
- **THE GOAL U-TURN TRIPWIRE, as a number.** Every proposal's mean
  frontier depth is logged, and `summary.json` carries the least-squares
  slope of that series. IT MUST NOT BE NEGATIVE. A goal supply whose
  depth falls is walking the agent home, which is what the last two
  reasoner arms did with nothing in any summary saying so.
- Golden-tested (`tests/test_rl_frontier.py`): interior states are not
  in the candidate set; the frontier moves outward when the agent covers
  ground; both arms provably receive the identical list; the control's
  rule is NOT the frontier's own order (or the "control" would be a
  depth chooser and the A/B would measure nothing); the reasoner defers
  rather than invents; cold start proposes nothing and raises nothing;
  an empty frontier means "no experience", never "fully explored".

## THE MENU BUTTON: the cheapest scene change was never in the game (2026-08-12)

Found by the first LIVE smoke of replayed start states, and it would
have wrecked the long run. It is the fifth instance of this program's own
law -- a signal is satisfied by the cheapest available means -- and the
first where the cheapest means was not a way of playing at all.

- **THE SYMPTOM.** Eight instances seeded into the deepest logged scene
  from replayed savestates: **43 exits back to the shallower scene in 53
  episodes**, 85 logged scene crossings, from positions spread right
  across the level. Episodes were being cut short and coverage with them.
- **THE FIRST HYPOTHESIS WAS WRONG AND IS RECORDED AS SUCH.** START+A
  with a NEUTRAL STICK pauses (109 of 400 decisions) and never exits --
  because a neutral stick cannot move the pause cursor. That probe
  refuted nothing; it just could not reach the menu item.
- **THE DISCRIMINATING ABLATION.** One shared random action stream,
  replayed four times from the same restored savestate with one button
  masked out of each, 600 decisions: everything available -> **left at
  decision 398**; A masked -> **52**; Z masked -> **318**; **START masked
  -> never left, and never paused.** All three exits landed at the same
  interior coordinate (-1020 +/- 20, -50, 700-735), so it is the pause
  menu's exit and not a death or a fall.
- **THE LAW.** A controller has buttons that are not part of the game.
  The RESET SCRIPT needs them -- its whole job is menus -- and the policy
  does not, and leaving one in the policy's action space hands it a way
  to change the world that has nothing to do with playing. Here it was
  the cheapest scene change in the game, available from any position at
  any time, and it undoes every course entry the agent will ever make.
- **THE FIX, generic mechanism / game declaration (rule 7).**
  `GameAdapter.policy_action_mask` says which heads a POLICY may not
  vary; `rl/games/sm64.py` declares `{"Start": 0}`; `rl/vecenv.py` pins
  them in the PLAY branch only, so the reset script keeps the button and
  the batch reports the action that was APPLIED (the world model never
  trains on a press whose effect was silently removed). The head is
  PINNED, not removed: the learner's action geometry is untouched.
  `config.mask_policy_actions=false` is the control arm.
- **THE SAME SMOKE AFTER THE FIX**, 8 minutes: **0 exits, 0 scene
  crossings, 20 episodes all running their full 1200 decisions** -- and
  **1093 novelty cells in 8 minutes against 507 in 10 minutes before,
  2.7x the coverage rate**, because episodes stopped being cut short.

## The frontier goal supply, live (2026-08-12)

Two smokes, 8 and 10 minutes, 8 instances, seeded with the replayed ring
and goal bank. The mechanism runs and its instruments read.

- 23-24 edge states offered per refresh, ranked by DEPTH IN EXPECTED
  DECISIONS from the boot anchor (the learned metric was live, so the
  units are decisions and not world units).
- Depth of proposed goals, per refresh, after the action mask:
  **283, 378, 139, 230, 360 decisions**, `goal_depth.trend` **+40.0**.
  Before the mask, on shorter episodes: 45, 46, 33, 27, 59, 49, trend
  +5.6. The tripwire that must not go negative reads positive in both.
- 96 replayed goals + the run's own minted goals coexist without
  crowding, because the separation rule is SOURCE-SCOPED.
- `runs/v3/reach/probe-*.pt` load RETUNED: a saved metric carries the
  tolerance it was trained with, and the files on disk carry 0.01 --
  measured unachievable. Loading verbatim starts a run with the
  multiplier already pinned at its ceiling. `ReachMetric.load` now
  replaces the DUAL's knobs with the build defaults (0.25) and resets a
  multiplier learned under a constraint that no longer applies;
  `retune=False` reproduces the old behaviour for re-running an
  experiment as it was run.

## THE REVIEW THAT VOIDED THE FIRST LONG A/B (2026-08-12)

An adversarial pass over the day's new code, run AGAINST THE LIVE ARM
rather than against a diff: four reviewers by failure class, then every
candidate handed to an independent skeptic told to REFUTE it. 30
candidates, 15 survived, SIX reproduce on the run's own data. The first
one alone voided the comparison, so both arms were stopped at 31 and 6
minutes and kept as `runs/v3/voided-*`.

**THE PATTERN WORTH KEEPING: review a run WHILE IT RUNS.** Every one of
the six was invisible to the golden suite and visible in the first
thirty minutes of live metrics. The classes that found them are the same
five this file already names, which is why they are worth re-running
every time: cheapest-means, blind instrument, silently-degraded arm,
component that needs history, boundary leak.

- **THE A/B WAS NOT AN A/B.** The goal separation rule is SOURCE-SCOPED,
  and `GoalMinter` emits its own cold-start provenance **"novelty"**
  continuously. A chooser NAMED "novelty" therefore had every pick
  checked against the minter's whole bank and refused; a chooser named
  "reasoner" -- a string the minter never emits -- was checked only
  against its own and was never refused. Live evidence:
  **`refused_too_close: 4, proposed: 0` at EVERY refresh, 0 frontier
  goals banked in 31 minutes**, against a reasoner arm that would have
  run with a working supply. This is the SAME failure this file records
  for the previous session, INVERTED ONTO THE CONTROL. The law: **an
  A/B's two arms must not differ in a STRING.** Fixed by giving the
  setter its own provenance namespace (`frontier-<chooser>`), symmetric
  by construction and golden-tested against every minter label.
- **THE GOAL SUPPLY WAS POINTED AT THE WRONG ROOM.** "The most recently
  DISCOVERED scene is the frontier of the scene graph" is true when an
  agent walks outward and FALSE the moment a savestate ring seeds
  episodes into a deep scene: the seeded scene is discovered at tick ~0,
  so the shallow one the boot anchor reaches is "newer". All five
  proposals of the voided arm went to the castle grounds while **52 of
  84 scene entries** were in the seeded scene. Fixed with round-robin
  over every scene the deck knows enough about -- which removes the
  single point of failure instead of swapping one guess for another.
- **THE EXPOSURE FILTER WAS INERT.** An absolute floor of one empty
  axis-neighbour passes essentially every cell in 3D, because an agent
  walks on surfaces and the cells above and below it are almost never
  occupied: **measured mean exposure 4.5-5.5 out of 6**. The filter is
  now relative to the scene's own exposure distribution and reports
  `exposure_threshold` (4.0 on this corpus). **The header was corrected
  too**: the "cannot select backward" guarantee comes from THE DEPTH
  RANKING AND THE TOP-K CAP -- what a chooser sees is the K deepest
  cells -- not from the neighbour count. A mechanism whose stated
  guarantee rests on the wrong component is a mechanism nobody can
  falsify.
- **THE SEEDED GOALS WERE THE FIRST THING EVICTED.** The bank's FIFO
  spared only `"reasoner"`. At **215 minted goals in 31 minutes** a 512
  bank would have thrown out all 96 replayed goals -- the run's only
  objectives ahead of experience -- inside an hour. Eviction now spares
  everything that was GIVEN rather than minted.
- **THE DECK WOULD HAVE FROZEN TWO HOURS IN.** `frame_log_cap` is 12,000
  and the arm logged **2,912 frames in 31 minutes**. Worse than the
  freeze: a frozen deck makes depth go FLAT, not down, and every
  tripwire watches for down.
- **TWO TRIPWIRES WOULD HAVE MISFIRED.** K3 compared `depth_mean` across
  different scenes (a depth in decisions is measured from that scene's
  own anchor, so a mixed series is not a series) and across degenerate
  1-candidate refreshes -- one is in the arm's own log at depth 0.0. W4
  counted ordinary boot-anchor episode starts as regressions: 32 entries
  over 76 episodes is **0.42 against a 0.5 bar**, on a healthy run. K1
  could not tell a finished arm from a hung one, and `--halt` writes the
  GLOBAL stop file the next arm would start under.

**AND ONE OPERATIONAL TRAP, PAID FOR AGAIN.** Stopping the driver shell
did not stop the driver: it launched its second arm anyway, six minutes
later, on a half-edited tree. This file already says a kill does not
kill a bash tree. A long-run driver needs a SENTINEL FILE it checks each
iteration; `runs/v3/longrun.sh` now aborts on `runs/v3/ABORT`.

## THE FIRST LONG GOAL RUN: 330 minutes, arm A (2026-08-12)

`runs/v3/long-novelty`, the frontier supply with the visit-count
chooser. Ran its full budget, 0 restarts, 0 censored, NO TRIPWIRE EVER
FIRED. **14,676 train steps against a previous longest of 1,333** --
11x, and the first time this stack has been asked a question that
DreamerV3's own results say needs 100k+.

| | 30-min A/B arm (2026-08-12 am) | this run |
|---|---|---|
| train steps | 1,333 | **14,676** |
| env steps | 88,480 | **942,432** |
| episodes | 147 | 804 |
| novelty cells | 917 | **10,187** |
| goals set / reached | 177 / 27 | 873 / 63 |
| **scene advances** | **0** | **0** |

**WHAT WORKED.** The frontier supply is mechanically sound over a long
run: 50 requests, 50 completions, 52 goals proposed, 0 failures, and
depth rising in BOTH scenes even after correcting for the ruler
(slope +61 and +32 per proposal on the scale-corrected series). The
action mask held for 5.5 hours: 207,050 masked presses, **0 course
exits, 770 of 804 episodes ran their full 1,200 decisions**. The
reach metric's dual did its job -- `reach_local` inflated 1.21 -> 3.11
in the first half hour and came back to **1.13** by the end with the
multiplier at 31 of a 100 ceiling, so the inflation was transient
adaptation and not the recorded runaway.

**WHAT DID NOT.** The policy shows NO improvement at the task it was
given, over four quarters of 201 episodes each:

| | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| episodes reaching their goal | 9.5% | 8.0% | 6.5% | 6.5% |
| median closest approach to goal | 1310 | 1865 | 2572 | 1936 |
| mean episode return | 7.81 | 4.07 | 3.14 | 2.24 |

There is a confound pointing the right way -- the frontier proposes
DEEPER goals as the run goes on, so later goals are genuinely harder --
but nothing here is evidence of learning, and the direction is
monotone down across 14,676 train steps.

### THE CURRICULUM DILUTED ITSELF, AND NOTHING COUNTED IT

The sharpest finding, and it is a defect rather than a result. The ring
was seeded with **64 replayed start states inside the deepest logged
scene**. Over the run it took **417 mints into a 192-entry ring**, and
`deque(maxlen=...)` evicts blindly:

- **ZERO of the 64 replayed states survived to the end.**
- The ring finished **164 entries in the shallow scene against 28 in
  the deep one** -- and the 28 were the agent's own mints, not the seed.
- The run therefore spent **525 of its 812 scene entries in the SHALLOW
  scene**, when the entire purpose of the replay work was to practise
  inside the deep one. The seed was gone by roughly the third hour.

This is the SAME defect as the goal bank's FIFO, which was found and
fixed the same morning; the ring was missed because a maxlen deque
evicts silently and no counter would have shown it. Fixed: eviction now
spends the oldest state the agent minted FOR ITSELF and spares anything
GIVEN, and `SavestateRing.scenes()` reports the composition into every
progress row and summary. **The law: an injected curriculum needs a
protected slot AND a counter, or it is a curriculum only at the start.**

Arm B runs the same (unfixed) eviction, so the A/B stays matched and
comparable; the fix lands for the run after it, and both arms' results
must be read as "mostly the shallow scene after the third hour".

## THE FRONTIER A/B, AT A REAL BUDGET (2026-08-12/13)

Two 330-minute arms, 8 instances, **identical except `goal_selector`**,
both drawing from the SAME frontier candidate set, both seeded with the
same 64 replayed savestates and 96 replayed goals, VLM up for both.
Pre-registered in `runs/v3/longrun-preregistration.json` before either
arm that counts. 0 restarts, 0 censored, no tripwire fired in either.

| | A: novelty chooser | B: reasoner chooser |
|---|---|---|
| minutes / train steps | 330.1 / 14,676 | 330.1 / 14,779 |
| env steps / episodes | 942,432 / 804 | 949,024 / 803 |
| **scene advances (PRIMARY)** | **0** | **0** (binomial p = 1.0) |
| **novelty cells** | 10,187 | **13,362 (+31%)** |
| explored span / median radius | 19,846 / 2,765 | 19,752 / 2,860 |
| **closest ever to an EXTERNAL reference** | 1,583 | **429** |
| goals set / reached | 873 / 63 | 878 / 69 |
| goals proposed by the setter | 52 | 74 |
| frontier depth slope, scale-corrected | +57.2 / +31.5 | +55.7 / +28.3 |

**THE PRIMARY IS A NULL.** Zero scene advances in both arms at 14,700
train steps each. The target of record -- a scene advance by the learned
policy -- was not reached, by either chooser, in eleven hours.

**THE PRE-REGISTERED FALSIFICATION TEST PASSED, AND THIS IS THE RESULT
WORTH KEEPING.** The stated criterion was: *novelty cells in arm B below
0.8x arm A means the coverage-collapse signature reappeared DESPITE a
frontier-restricted chooser, which would mean the collapse was never
about the candidate set.* **B came in at 1.31x A.** Twice before, a run
given the reasoner's construct narrowed its own coverage -- **-54%**
(2026-08-11 prominence) and **-29%** (2026-08-12 deck-wide goals). With
the candidate set restricted to the edge of experience the direction
REVERSED. That is the first time a reasoner-treated arm in this program
has not explored less than its control, and it is direct evidence that
the collapse was a property of the CANDIDATE SET, not of the reasoner.

**THE EXTERNAL REFERENCE AGREES, WEAKLY.** Measured on the mined
castle-door portal, which neither arm is rewarded for approaching and
neither produced: A got within 1,583 units, **B within 429**. For scale,
the all-time v3 record before the portal work was 5,876, the previous
goal A/B managed 5,853 / 6,122, and portal-2 reached 235 while being
EXPLICITLY PAID to approach that door. This is a MINIMUM over ~31,600
sampled frames per arm, so it is noisy by construction and n = 1.

**AND THE TREATMENT WAS ONE QUARTER STRENGTH.** `reasoner_fraction`
averaged **0.240**: of 197 picks, **48 were made by binding and 149 were
DEFERRED** to the control's own rule, because the elicited objective was
visible from no frontier state. 14,468 VLM calls, median 295 per
refresh, 0 failures. So arm B is "the control, three quarters of the
time", and a null between it and the control is WEAK evidence about the
reasoner rather than strong evidence against it. The deferral is
deliberate -- the reasoner may only choose among places the agent can
already reach, and naming one it cannot is refuted -- but the price is
that this design dilutes its own treatment, and any future A/B on it
needs either far more n or a frontier that reaches what the reasoner can
see.

**NEITHER ARM LEARNED THE TASK.** Goal-reaching by quarter, A
[9.5, 8.0, 6.5, 6.5]% and B [9.0, 12.0, 6.0, 6.0]%; mean return falls in
both. The confound points the right way (the frontier proposes deeper
goals as the run goes on) but there is no evidence of policy improvement
in either arm over 14,700 train steps.

**BOTH ARMS LOST THEIR SEEDED CURRICULUM.** `ring_scenes` at the end:
A 164 shallow / 28 deep, B 151 / 41, **`given: 0` in both** -- every one
of the 64 replayed deep-scene start states was evicted, by about the
third hour, and both runs therefore spent roughly 62% of their scene
entries in the shallow scene. Arm B ran with `ring_protect_given=false`
ON PURPOSE so that it matched arm A, because a fix landing between two
arms is a second difference between them. Every number above is
therefore from a stack whose deep-scene practice faded after hour three,
and the next long run should be re-taken with the protection on.

## SYSTEM 1 / SYSTEM 2: the verdict on the graft (2026-08-12)

The owner's proposal was a CONTROLLER HEAD GRAFTED ON FROZEN GEMMA: the
reasoner as System 2, a small trained head as System 1. The answer is
that the SPLIT IS ALREADY THIS ARCHITECTURE -- the DreamerV3 policy is
System 1 and the goal setter is System 2 -- and that the GRAFT
specifically is not buildable on this substrate. Four numbers, three of
them measured on this box today:

- **IT DOES NOT FIT FOR BACKPROP.** The served model is
  `gemma-4-26B-A4B-it-Q4_0.gguf`, **14.6 GB of weights** on a **24.5 GB**
  4090, before optimizer state, activations or the vision tower's 0.8 GB
  projector. Training any head THROUGH it is out; training a head ON its
  frozen features is the ordinary distillation case below.
- **IT CANNOT SERVE THE CONTROL LOOP.** The fleet measured today runs
  ~7.4 vec-steps/s at 8 instances = **~59 decisions/s**. The cheapest
  VLM operation in this repo's record is ~170 ms/frame batched with a
  warm prefix, so one decision per instance per step costs **~10 seconds
  of reasoner per wall second** -- an order of magnitude over, on the
  one 4090 the learner is not already using. A cold multi-image call
  measured **9.6 s** today.
- **ITS EMBEDDINGS ARE NOT TEXT-ALIGNED** (findings.md, above): never
  compare them across modalities, so a head reading its vision tower is
  not reading anything the text side means.
- **ITS ACTION-PICKING IS AT CHANCE** (multiple probes). A controller
  head supervised by its action preferences would be supervised by
  noise.

**THE BUILDABLE FORM OF THE SAME IDEA IS DISTILLATION**, and this repo
has already measured the recipe twice: 57k VLM labels -> detector D-VIS
**0.992** with exact live parity (2026-08-07), and a scalar potential at
Pearson **0.937** for **4.2 ms per vec-step** across 8 environments on
CPU (2026-08-11). System 2's CHOICES, amortised into System 1 over time,
at a cost the control loop can pay. Concretely: the reasoner's
frontier-binding picks are (candidate frames -> chosen frame) pairs, and
a small CNN over the 96px observation can learn that map. That is next
session's research IF the frontier A/B gives the reasoner something
worth distilling; a chooser distilled from picks that were not better
than a visit count is a faster way to do nothing.

## The owner's data worry, answered exactly (2026-08-12)

The worry: the old corpus is scripted, and the record says a
near-deterministic scripted corpus carries ~no goal-conditional signal.

- **FOR THE METRIC, IT IS ALREADY ANSWERED AND THE ANSWER IS THE
  OPPOSITE.** Cold start on 5% of the runs makes the moat result
  STRONGER (ratio 6.57 vs 2.96, p = 0.0005). The corpus is an accelerant
  there, never a crutch.
- **FOR THE POLICY / WORLD MODEL, THE REQUESTED ABLATION WAS NOT RUN,
  and prefill is therefore EXCLUDED rather than trusted.** No corpus
  transition is written into the learner's replay buffer in any run of
  this session. Saying so is the point: the gate was "measure before
  trusting", and not trusting it satisfies the gate without the
  measurement, which is a weaker outcome and is reported as one.
- **BUT ONE HALF OF IT IS ANSWERABLE OFFLINE AND WAS MEASURED, and the
  answer is worse than "no goal-conditional signal".** Over all 784,002
  logged decisions in runs/phase2/campaign:
  - every one decodes to a legal learner action (0 rejected), so the
    action side of prefill is unblocked;
  - but there are **28 DISTINCT CONTROLLER TRIPLES IN THE WHOLE CORPUS
    -- 1.40% of the 2000-action space** -- and the joint action entropy
    is **4.25 bits of a possible 10.97**;
  - per head: stick 17/25 categories (3.30 of 4.64 bits), A 2/2 (0.92),
    C 2/5 (0.66), Start 2/2 (0.05), and **B 1/2 and Z 1/2 -- EXACTLY
    ZERO BITS. THE CORPUS NEVER PRESSES B AND NEVER PRESSES Z.**
  A world model is a map from (state, action) to next state. Prefilled
  on this, it has NO EVIDENCE WHATEVER about two of its six action
  heads, and on this game B is the grab/dive button -- the one the first
  star's three grab-carry-throw cycles are made of. The risk is not that
  the corpus teaches nothing; it is that it teaches a confident dynamics
  model over 1.4% of the action space and says nothing about the part
  the objective needs.
  This is an OFFLINE number and this file's own law is that offline
  metrics do not predict live behaviour, so it cannot stand in for the
  ablation. It sizes the risk; it does not settle it.
- **WHAT THE CORPUS IS DOING ON THE POLICY PATH, disclosed.** Two
  things, both DATA and both reported separately in `summary.json`:
  `ring_seeded` (64 replayed savestates the episodes start from) and
  `goals_seeded` (96 replayed goal images). Neither is competence and no
  capability claim may credit either. In particular "the agent reached
  the deep scene" is FALSE of these runs: it was PUT there.
- **WHAT IT WOULD TAKE TO RUN THE ABLATION PROPERLY,** now that replay
  is exact: replay a boot capturing EVERY decision's 96px frame and its
  controller triple (which `decode_native_controller` maps straight to
  the learner's factored indices), write the sequence contiguously into
  one env row of `agent.replay`, and run two matched short arms. The
  reason it is worth doing at all is that the corpus's frames are now
  obtainable as genuine consecutive transitions -- which they were not
  before, because the logged JPEGs are stride-20 and Dreamer needs
  contiguous sequences of 64.

## COUNTERFACTUAL SEMANTIC ADVANTAGE DISTILLATION (2026-08-13)

The bridge between the reasoner's frozen priors and the RL policy, built
end to end. Everything below was measured on this box today unless said
otherwise.

### The grounding argument the design rests on

In two copies of a game whose stick-left and stick-right controller codes
are swapped, a reasoner's pixels, prompt, hidden states and embeddings
are IDENTICAL and the correct controller action is DIFFERENT. Therefore
no static quantity computed from the current frame -- no embedding, no
heatmap, no goal image, no dense per-frame score -- can ever determine a
raw controller action. Action grounding requires ACTION-CONDITIONED
INTERACTION DATA, and that part is information-theoretically
irreducible. This file's record is four separate attempts to get an
action out of a frame anyway, all refuted.

What is NOT irreducible is the SCALE of the experimentation. Blind
episode-scale exploration is replaced by small controlled experiments --
one savestate, K action chunks, K continuations -- whose CONSEQUENCES the
reasoner judges. **Gemma never sees a joystick code; it judges what a
branch did.** Siblings share the fork's history, position and CAMERA
STATE, so the pose domination that killed per-frame scoring (0.26 vs 0.00
from one spot, R^2 0.014-0.067 on position) is common to both branches
and CANCELS in the difference. That is why this is a contextual dueling
problem and not a reward model.

### The engineering budget, measured before anything was built on it

gemma-4-26B-A4B-it-Q4_0 on one 4090, thinking ON (owner directive:
accuracy over speed, every call, no tiering).

- **A COMPLETE thinking call costs ~120 s and ~11,300 generated tokens**
  at 11 images. Decode is ~94 tok/s at one slot and ~22 tok/s per slot at
  eight, i.e. **8-way concurrency buys only ~1.9x aggregate** (~176
  tok/s). GPU utilisation sits at ~32%: this is memory-bandwidth /
  MoE-routing bound, not compute bound.
- **AT max_tokens 3000 AND 6000 THE THOUGHT RUNS PAST THE CAP AND
  `content` COMES BACK EMPTY**, which this file already records for this
  model. The trap underneath it is worse than a wasted call: **the model
  writes "ANSWER: A" INSIDE its own reasoning**, so a scan for an answer
  token finds one in a call that never answered and returns a confident
  logprob from nothing. Measured directly -- the truncated call reported
  **B** where the completed call on the SAME images reported **A**. The
  judge now REFUSES any reply whose finish_reason is "length" and takes
  the LAST answer marker, not the first.
- **BREVITY CANNOT BE PROMPTED OUT OF THE THOUGHT.** "BE BRIEF. Think in
  at most 80 words" at max_tokens 2000 and 3500 produced 2000/2000 and
  3500/3500 tokens, **8 of 8 truncated at both**. With `enable_thinking`
  the reasoning is a separate channel and the user's brevity request
  governs the visible answer only.
- **THE REAL CAP WAS THE SERVER, NOT THE MODEL.** llama-server divides
  `-c` between slots, so `-c 65536 --parallel 8` gives each call **8192
  tokens for prompt AND generation** against a thought that needs
  ~11,300. That is what produced 9 truncations in 16 calls. At
  `-c 96000 --parallel 6` (16,000 per slot) truncation went to zero.
- **THE IMAGE COUNT IS A BUDGET.** Each image is ~256 prompt tokens taken
  out of the slot. Dropping 11 images to 8 (2 context + 3 + 3) also
  shortened the THOUGHT itself, from ~11,300 tokens to **~2,900-6,300**.
  Steady-state on the live labelling run: ~29 tok/s per slot, six slots,
  **~430 s per symmetrised pair, ~50 pairs/hour**.

### THE POSITION BIAS DOMINATES, AND IT CHANGED A RULE

Write `delta_ab = b + s` and `delta_ba = b - s`, with b the model's
preference for whichever continuation is shown FIRST and s the content.
The symmetrisation gives `m = s` exactly and `bias = b`.

- **b IS SEVERAL TIMES LARGER THAN |s|.** Over the first completed pairs
  on real frames: b of **+2.2 to +6.0** against |s| of **0.46 to 1.63**,
  and EVERY pair emitted "A" in both presentation orders. A single
  unsymmetrised call is therefore mostly presentation order, and the
  second call is not optional at any budget.
- **THE LITERAL "SIGN-UNSTABLE => DISCARD" RULE REFUSED 100% OF PAIRS.**
  Sign agreement happens whenever |b| > |s|, which is a fact about how
  biased the model is and NOT about whether the pair carries
  information -- it is exactly the regime the subtraction exists to
  rescue. Among the pairs it would have discarded was a known-answer
  calibration pair the judge got RIGHT (`stand_vs_approach`, truth +1,
  m = +1.63). The rule is now REPORTED rather than enforced;
  `JudgeSettings.refuse_unstable` restores it. The only content-based
  refusal left is a tie.
- Whether the subtraction removes the *non-additive* part of this
  model's bias is not settled by this argument. It is settled by
  calibration, which measures m against known answers on the same calls.

### The mechanism, as built

- **`rl/fork.py`** -- one savestate, K chunks, K continuations. Two
  chunks sampled from the policy (closed loop, realised sequence
  recorded) and two structured temporally-coherent perturbations (hold /
  graft / segments). Game-agnostic; the pool factory and the telemetry
  parser are injectable so the protocol is golden-tested without an
  emulator.
- **`rl/judge.py`** -- two directed calls per pair, symmetrised, answer
  read from the ANSWER-TOKEN LOGPROBS with the truncation and
  last-marker rules above. Every reply cached, refusals included.
- **`rl/advantage.py`** -- A_phi(h, u) on pixels-derived history and the
  raw action chunk, NOTHING ELSE, fitted with Bradley-Terry against
  sigmoid(m). Held out BY FORK, never by pair. A centring term pins the
  gauge the BT loss cannot see, so A is zero-mean over the alternatives
  actually offered and the word "advantage" is earned.
- **`rl/calibrate.py`** -- known-answer pairs mined from the forks
  themselves, and the kill condition as a function.
- **`rl/label.py`** -- the continuous labelling process. It touches no
  emulator, so it is the one part of the loop that can run beside a
  learner (the singleton native lease is per PYTHON PROCESS).
- **`rl/steer.py`** -- chunk-proposal reweighting at act time.

### Three defects the FIRST LIVE SMOKE found, each cheap and each real

264 forks in 3.02 minutes, 87.3 forks/min, 0 refusals, 0 restarts.

- **EVERY PERTURBATION WAS THE SAME KIND.** The fork loop asks for one
  perturbation per branch, so without an offset every branch got kind
  index 0: **528 grafts and 0 holds in 1056 branches**. A graft is a
  near-copy of the policy's own chunk, so a sibling set of grafts has
  almost no behavioural contrast and a two-minute judge call buys "tie".
- **THE POLICY'S OWN ACTIONS WERE NOT MASKED.** `rl.vecenv` pins the
  adapter's declared heads in its PLAY branch; the harvester did not, so
  prefixes pressed the menu button and left the course -- **42 of 264
  forks were in the wrong scene entirely**. Same law as 2026-08-12, new
  surface.
- **FORKS WERE MINTED FROM ALREADY-DYING STATES.** 8 dead branches in
  1056, and **all 8 were in the two forks where ALL FOUR branches died**:
  the death had happened before the fork and no chunk caused it. Those
  forks cost four restores and yield no comparable pair. Now refused.

After the fixes, at horizon 40 (4 s of game time): **606 forks in 10.1
minutes, 59.9/min, 0 restarts**, and the calibration yield went from 20
pairs to **228** -- 163 movement-matched, 58 aim-vs-walk, **7 death**.

### The calibration families, and what this corpus can and cannot power

Pairs are selected out of SIBLING SETS by their measured consequences,
not mined as natural near-forks from the logged corpora. The reason is
this file's own law: two logged trajectories passing near one another do
not share a camera state, and camera state is not in the telemetry, so a
"matched" pair from the corpus is matched on everything except the thing
that dominates the score. A fork's siblings share it exactly.

- **DEATH** (one branch died where a sibling lived) is the only family
  that is both game-native and reference-free, which is why the kill
  condition rests on it -- on a new game with no mined portal it still
  works. **It is under-powered here: 7 pairs from 606 forks.** At four
  seconds a chunk rarely kills.
- **COUNTER** is empty on this corpus by construction (zero progress
  events in 3,078,010 logged rows) and costs nothing to keep.
- **APPROACH_VS_RETREAT** is the movement-matched null this file makes
  binding on navigation claims: equal travel to within 15%, opposite
  direction relative to a MINED reference. 163 pairs.
- **STAND_VS_APPROACH** is the aim-vs-walk control and the one A_phi
  must pass before touching the policy. 58 pairs.
- **85 of 606 forks yield no directional pair at all**, because the deep
  scene has no mined portal out of it -- the fact this file already
  records ("NOTHING out of (9,1)"). The reference is read from
  `rl.portals`, never typed; with no portal memory those families are
  SKIPPED and the skip is counted.

`kill_check` therefore has a THIRD state, `insufficient_strong`, which
this corpus lands in: it reports the directional evidence beside it and
labels it as the weaker claim it is, rather than reporting a pass, a
fail, or a silence.

### The insertion point, and why this one

`q_G(u|h) ~ mu(u|h) * exp(lambda * A_phi(h,u) / tau)`, applied as
CHUNK-PROPOSAL REWEIGHTING at act time rather than as an actor-KL in
imagination. Three reasons, one decisive:

1. **DreamerV3's actor trains entirely in imagination against the native
   reward and never reads the behaviour distribution.** Changing which
   experience is collected is a pure exploration intervention with no
   path into the objective -- no annealing schedule can accidentally
   leave a distilled preference inside the return.
2. A_phi is a function of a CHUNK, because that is the scale at which a
   consequence exists. Folding it into a per-decision KL means either
   marginalising onto the first action, discarding the temporal
   structure that made the judgement semantic, or evaluating A_phi on
   imagined latents, where the pixels it reads do not exist.
3. **The control arm is bit-identical rather than merely similar.** At
   lambda = 0 the module returns the policy's own action and draws no
   random number from numpy or torch. This repo has voided an A/B whose
   arms differed in a STRING; arms differing by an unconsumed RNG draw
   are the same defect and would be invisible in any summary.

**THE mu FACTOR IS WHERE THE CANDIDATES COME FROM, not a term someone
can delete.** The K candidates are drawn by rolling the policy's own
actor through its own world model, so resampling them with weights
proportional to exp(lambda*A/tau) is sampling-importance-resampling from
mu * exp(lambda*A/tau) exactly, and a chunk mu would never propose has
weight zero because it is never in the list. Given that four of this
repo's five dense signals were satisfied by the cheapest available
means, a preference model with no support constraint would be the fifth.

lambda anneals on NATIVE progress events only (counter moves, scene
advances) -- nothing the prior itself produces counts, or it would keep
its own justification alive -- and is shrunk locally by A_phi's own
MC-dropout disagreement, whose fallback is uniform weights over a sample
from mu, i.e. mu.

### THE RESULT: THE JUDGE IS AT CHANCE, AND THE GATE REFUSES

150 pairs judged over 4.6 hours of one 4090, thinking on, both
presentation orders on every pair. **108 usable (72%), 42 refused, 569 s
per symmetrised pair.** The numbers below were produced by
`rl/csad_report.py` against criteria written in
`runs/v3/csad-preregistration.json` before any of them came back.

| | n | accuracy | 95% CI | beats chance |
|---|---|---|---|---|
| all calibration | 93 | **0.527** | [0.425, 0.628] | NO |
| approach_vs_retreat (movement-matched) | 73 | 0.534 | [0.420, 0.649] | NO |
| **stand_vs_approach (aim-vs-walk)** | 20 | **0.500** | [0.281, 0.719] | NO |
| death / counter (the STRONG families) | **0** | -- | -- | unpowerable |

- **THE CONTINUOUS TEST AGREES, AND IT IS THE ONE WITH POWER.** Binary
  accuracy throws away both magnitudes each pair carries. Correlating
  the judgement m against the SIGNED MARGIN (how much closer to the
  reference the true winner ended) over all 93 pairs: **Spearman
  -0.046, permutation p = 0.67**. There is no relationship between how
  strongly the reasoner preferred a branch and how much better that
  branch actually was.
- **THE AIM-VS-WALK CONTROL LANDED ON EXACTLY 0.500** over 20 matched
  pairs -- one branch barely moved, its sibling walked hundreds of units
  toward a mined reference, and the judge could not tell them apart.
  This is the control this program's own law demanded, and it is the
  cleanest single number in the session.
- **A_phi INHERITED WHAT THERE WAS, WHICH WAS NOTHING.** 108 comparisons
  over 81 forks, held out BY FORK: agreement with the judge on held-out
  pairs **0.538 (CI low 0.347)**, Spearman 0.119. A net fitted to noise
  reproduces noise.
- **THE GATE REFUSES.** Held-out `stand_vs_approach` n = 4, and the
  all-pairs figure (0.65, CI [0.44, 0.86]) is measured on pairs A_phi
  was TRAINED on. Steering was not authorised and **no steered arm was
  run.** The verdict A/B in the pre-registration is unspent.

**A GATE THAT WAS TOO WEAK, AND THE CORRECTION IS DISCLOSED.** The first
criterion was "accuracy > 0.5 at n >= 5", which read TRUE at 0.65 with an
interval of [0.44, 0.86] on the training half. A point estimate above a
half, measured on the data it was fitted to, with an interval containing
a half, is not evidence -- it is the shape of every failure in this file.
The criterion is now the 95% CI lower bound above 0.5 on HELD-OUT pairs.
It was tightened AFTER the numbers were seen; it only ever makes the gate
harder to pass, and both the old and new readings now refuse.

### WHAT THIS DOES AND DOES NOT REFUTE

**IT DOES NOT KILL THE PREMISE AS WRITTEN.** The kill sentence names
CLEANLY SEPARABLE pairs, and this substrate cannot supply them: 606
forks at 4 s gave 7 death pairs, 449 at 8 s gave ZERO, and every fork
containing a death had ALL FOUR BRANCHES DEAD. Dying inside eight seconds
here is a property of the STATE, not of the chunk. `kill_check` therefore
returns `insufficient_strong` and the directional evidence is reported as
the weaker claim it is. **The honest statement is: no evidence that this
reasoner reads consequences at these horizons, on the pairs this
substrate can supply, and the strongest test was not runnable.**

**WHAT IS NOT THE EXPLANATION.** Not truncation (42 refusals are counted
and excluded, and the parser refuses a cut-off reply rather than mining
the answer the model rehearses inside its own reasoning). Not thinking
budget (16,000 tokens per slot; complete replies ran 2,900-6,300). Not
presentation order (both orders on every pair, and the bias is reported
separately). Not the null being unfair: the same telemetry ground truth
is what `rl.reach`'s moat probe passed at p = 0.0005.

**THE MOST LIKELY EXPLANATION, AND IT IS TESTABLE.** The judge is being
shown 3 frames of one branch and 3 of another at 160x120, from a camera
the agent does not control, in a world where "closer to the door" is a
few pixels of parallax. The reasoner's measured strengths here are
RECOGNITION and BINDING; its measured weakness is RANKING, at chance, on
every probe this file records -- and comparing two continuations is a
ranking. **This is the fourth ranking task this reasoner has been given
and the fourth it has performed at chance.** The pattern is now strong
enough to be a law rather than a run of bad luck: THIS REASONER NAMES AND
BINDS; IT DOES NOT RANK.

**WHAT SURVIVES, AND IT IS THE SESSION'S DELIVERABLE.** The fork
infrastructure is exact and cheap -- 87 forks/min at 2 s, 60/min at 4 s,
37/min at 8 s, 0 restarts, siblings golden-tested to share their
savestate to the unit. The labelling loop, the calibration families, the
kill condition, the Bradley-Terry distiller and the bit-identical
steering seam are all built, tested and unused. A different judge, or a
different presentation, plugs into the same pipe: the corpus on disk
(`runs/v3/forks/h40`, `runs/v3/forks/h80`, 1,055 forks) is judge-agnostic
and costs nothing to re-label.

**BEFORE SPENDING ANOTHER GPU-DAY ON THIS, CHANGE THE QUESTION, NOT THE
BUDGET.** More pairs at 0.527 buys a tighter interval around chance. The
things that would actually move it: a presentation the reasoner can
succeed at (BINDING -- "is the player closer to X here" per branch --
rather than ranking two branches); larger frames; or a horizon long
enough that the two branches end somewhere visibly different rather than
a few hundred units apart.

### Operational notes added by this session

- **THE VLM SERVER'S CONTEXT MUST BE SIZED PER SLOT, NOT IN TOTAL.**
  `-c N --parallel K` gives each call N/K tokens for prompt AND
  generation. A thinking judge call on this model needs ~12,000-16,000.
  Sized wrong, the symptom is not a short answer, it is an EMPTY one.
- **A pid-only temp filename is not thread-safe.** The judge cache is
  written from six threads of one process; a `pid`-only temp path is the
  same path for all of them and they overwrite each other's
  half-written files. The loss is silent -- the call still returns, the
  cache entry is simply gone -- which on a two-minute call is the most
  expensive kind of silence available.
- **`Executor.map` yields in SUBMISSION order**, so one slow pair holds
  back every row behind it, including the calibration rows that are the
  run's only evidence that the judge works. `as_completed` instead: a
  progress instrument that can go blank while the mechanism runs is this
  file's most-repeated failure.
- **Shard locality is worth minutes.** Fork pixels live in ~50 MB
  compressed shards read under a lock; a queue in random fork order made
  every task decompress a fresh one and the labeller took four minutes
  to get six calls in flight. Sorting the queue by SHARD (not by fork)
  keeps the calibration interleave intact and pays the decompression
  once per shard.

## THE ARCHIVE EXPLORER: return-then-explore, built and through the door (2026-08-15)

The owner's mid-session directive: stop running the stack whose own
record says it does not produce visible competence at this budget, and
build a NEW solution in the hours remaining. What was built is the first
Go-Explore-family agent in this program (`scripts/core/ge/`): an ARCHIVE
of every visually distinct state reached (pixel-only tolerant cells), a
savestate ANCHOR per state worth returning to, carrying the exact action
segment that produced it from its parent; teleport-restore selection;
sticky babble; Gemma biasing WHICH frontier anchors get expanded by
yes/no binding on their frames (never ranking); and a behavioral cloner
distilling the archive's discovery segments into a pixels-only policy
evaluated from genuine fresh boots.

### The result: THE AGENT ENTERED THE CASTLE

At 08:03, after ~7 hours and ~3.0M decisions of its own exploration from
power-on -- no routes, no teacher data, no telemetry in any decision the
agent makes -- an exploration rollout walked the door-height walkway,
stood on the red carpet, opened the front door and entered the lobby.
**The first scene advance by any non-scripted system in this
repository's history** (the prior stack's all-time count, over ~30 hours
of RL practice: zero). The full journey exists as decision-rate footage
(`runs/ge/main/videos/lineage-a6719-d1252.mp4`, 17 discovery hops,
1,252 decisions) because every anchor's lineage is replayable footage by
construction. The door-gap series, evaluator-side, over the night:
3123 -> 2753 -> 2132 -> 1881 -> 1796 -> 1713 -> 604 -> 230 -> ENTERED.

### The campaign, in numbers

- **3,166,802 decisions** across 17 legs at 87-250 dec/s on 10
  instances (~88 hours of game time in ~7.5 wall hours) -- roughly the
  env experience of the prior program's ENTIRE v3 record, in one night.
- Archive: **270,532 cells, 7,067 anchors** (18 GB compressed
  savestates), deepest lineage **2,859 decisions**, 1,474 discovery
  rollouts on disk as (frame, action) footage. 0 fleet halts.
- VLM biaser: 4 binding prompts, hundreds of anchors scored per leg,
  failures 0; a dead server degrades selection to visit statistics.
- FRESH-BOOT policy evals (pixels only, no savestates, median max
  displacement from spawn): babble 3,226 (1500 ticks) / 5,138 (2000);
  BC-t1 (2.2h of archive) 3,786; BC-t2 (3.4h) 2,382; **BC-t3 (5.0h)
  8,731 = 2.7x control**; BC-t4 (7.5h, 2000 ticks) 7,308 with 5 of 6
  boots >= 6,294 where the control spans 2,231-7,784. Both arms brush
  the grounds' ~9k displacement ceiling at 2000 ticks, which compresses
  the late ratio; the t2 dip is what n=4 noise looks like. The cloned
  policy runs at decision rate from 96px pixels and nothing else.

### The laws this run paid for (each cost a stalled hour)

1. **EXACT PIXEL HASHES DO NOT SURVIVE A FREE CAMERA.** Bit-identical
   states collapse perfectly (noise floor 0.000 across 114 deterministic
   boots) but even 12-block quantization splits ~80% of consecutive
   moving frames. Tolerant leader-clustering over pooled-gray vectors
   works, with tau calibrated between the noise floor and the ~1.9
   median of 0.66 s of movement.
2. **NOVELTY YIELD IN VIEW-CELLS CARRIES NO DIRECTION.** Every rollout
   mints dozens of view cells, so cell-yield selection has no gradient
   toward the spatial frontier. The currency that works is NEW ANCHORS
   per expansion.
3. **RADIAL APPROACH HIDES IN VIEW SPACE.** Walking toward a landmark
   only zooms the view: an entire corridor can sit inside existing
   anchors' clearance while being new ground -- and once its cells have
   been minted, a new-cell condition can never anchor it again. The
   repairs, all generic: streak-triggered anchors, revisited-corridor
   anchors (old cells still far from every anchor), launch-heading
   bursts, and novelty momentum (while new cells flow, do not turn).
4. **THE FRONTIER'S FEW DROWN AMONG THE MANY.** At thousands of anchors,
   global draws attempt the critical tip every quarter hour. Elite draws
   (top-64 by weight, top-32 by VLM bias with an unmilked-first
   tie-break, a widened recency stratum) put the door-carpet anchors in
   rotation. The bias-elite is the honest reasoner role stated
   2026-08-12 -- it picks which of the agent's own states are worth
   RETURNING to -- implemented by binding, never ranking.
5. **DISTILLING FRONTIER-WEIGHTED SEGMENTS AMPLIFIES.** The clone
   out-travels its own babble teacher (8,731 vs 3,226 at 1500 ticks):
   cloning only the segments that extended the frontier selects for
   directed locomotion the average rollout does not have.

### Generality ledger, and what is NOT claimed

Nothing in `ge/` names the game: cells are downscaled pixels, babble
reads head sizes and the adapter's declared mask, the biaser's PROMPTS
are a swappable data file, and the explorer consumes the same adapter /
reset plumbing as everything else. Telemetry is read for reset
plumbing, validity/death guards and EVAL reporting only -- never for
cells, selection, or the policy. NOT claimed: no star, no course scene
(9,*) entry yet [the lobby adjoins the painting rooms], and the
fresh-boot evals are goal-free displacement measurements, not task
success. The archive is ring-3 machinery; a claim-grade run of the
cloned policy is ring-1-shaped (fresh boot, pixels only) but scored on
exploration, not stars.

### THE LEARNER, staged and smoked (2026-08-15, final hour)

The owner's ruling after the entry: the archive is search, not the
agent -- the agent is "an active decision-maker learning by interacting
to maximize cumulative reward", and it must not be a rerun of recorded
nulls. `ge/gcsl.py` is the response, built from first principles on the
session's own validated parts: episodes restore archive anchors, the
GOAL is another anchor's IMAGE from a competence-adaptive distance
band, REWARD is the agent's own pixels-only arrival test (the archive's
cell match), every rollout is HINDSIGHT-RELABELLED, and the policy
(BC-initialised, 6-channel obs+goal) trains by iterated goal-conditioned
self-imitation -- GCSL, reward maximization with no farmable shaping
term. Live smoke (8 min, 4 envs): 558 episodes, 5 arrivals (the 2.5%
STARTING competence), 3,430 gradient steps, checkpoints saving, 0
faults. UNTRAINED beyond the smoke; the learning curve is the next
session's first number, `recent_success` in its metrics.jsonl. Tuning
note: the curriculum band opened at [1.5, 2.5] view-units and arrivals
were rare -- start nearer.

### THE 2-HOUR GCSL RUN: a null, a cured collapse, and the law that explains it (2026-08-15)

The owner's mandate: improve the learner, then one 2-hour training run.
Pre-run fix validated by smoke: dense per-step hindsight (4 -> ~90
tuples/episode, 22x measured). The run: hour one pure self-imitation,
hour two warm-started with the mid-run cure.

- **THE VERDICT IS A NULL.** Fixed-pair eval (40 identical start->goal
  pairs, horizon 150): init 0/40, hour-one 0/40, hour-two 0/40.
  Collection-time arrival rates 2-3.4% throughout. No measurable
  goal-reaching was learned in 2 hours by this recipe. Reported as
  found.
- **THE COLLAPSE WAS REAL, MEASURED, AND CURED.** One hour of pure
  self-imitation halved stick entropy (1.12 -> 0.58 nats) and collapsed
  the jump button to 0.07; arrivals froze for 12 minutes. An entropy
  floor (0.03) plus a 20% babble diversity mix re-inflated the
  distribution (stick back to 0.97 within ~8k steps) and arrivals
  resumed. SELF-IMITATION WITHOUT AN ENTROPY FLOOR EATS ITS OWN TAIL --
  now a measured law of this stack, not a textbook warning.
- **THE LIKELY ROOT CAUSE IS THIS FILE'S OLDEST LAW.** Arrival demanded
  matching a single goal FRAME within tau -- a VIEW match. Pose
  domination means an agent standing at the goal's position with the
  camera swung gets no credit, so the effective task was "reproduce
  this exact camera", far harder than "reach this place", and the
  2-3% base rate says exactly that. The recorded fix (2026-08-12
  visual-reach ruling) is a goal DECK -- multiple views of one place --
  and the archive's cells already cluster views for free. That is the
  first change for the next attempt, ahead of any budget increase.

### THE LIVE-HARMONY AGENT: System 2 in the loop, and what it cost (2026-08-15, afternoon)

The owner's directive after the search-vs-agent ruling: one loop, both
systems live and continuous, no isolated modules, no distillation
detours. `ge/agent.py` is that loop and it RUNS: Gemma at ~4.5 calls/s
naming the next thing to walk toward (with memory, so intents chain),
boxing it, re-boxing pursuits, and coaching every ~25 s per env from a
frame strip ("WALK TOWARD THE CASTLE" -- real directives, measured);
the policy pursues at decision rate under one telescoped pressure (the
named thing grows and centers), arrivals pay and hand control back.
`ge/referent.py` carries the first box scoring in this repo's history:
surgical at contact range, unreliable at distance -- the prominence
law's regime split, now measured for boxes.

**The harmony laws, each paid for with a measured smoke:**
- A STALE BOX IS A REWARD LIE: geometry older than the refresh horizon
  pays nothing, masks nothing, draws nothing.
- FRESHNESS IS THE BLOODSTREAM: the coach starved it to 4.5% when given
  priority; re-boxing starving pursuits outranks speeches.
- A MISS IS TRUTHFUL AND BUYS BACKOFF: stalest-first re-boxing is a
  starvation machine that pours the whole call budget into exactly the
  pursuits whose referents are gone.
- A FIXED SCAN ORDER STARVES THE TAIL ENVS (fresh_by_env read
  [.09,.05,0,0] until the scan origin rotated).
- DELIBERATION IS BEHAVIOR: a sprinting searcher outruns every bind
  (~450 units of travel per call); stand and look while System 2
  decides.
- THE PURSUIT POLICY DOES NOT STEER THE CAMERA (48 of 59 pursuits lost
  to view spin before C was pinned like Start).
- ARRIVAL IS JUDGED WHERE THE BOX IS FRESH (at box time, in System 2),
  and one draw suffices on a visible referent (8/8 repeatable).

**SEVEN A2C RUNS, SIX AUTOPSIES, ONE RETIREMENT.** Each 2-h attempt
died of a real, measured disease, fixed in code: (1) value divergence
through its own bootstrap (value -22 on returns bounded by 2.6; clip
returns and bootstraps); (2) std-normalized advantages amplify
zero-signal batches into pure sharpening pressure (a silent batch must
produce a silent gradient); (3) OFF-POLICY CONTAMINATION -- servo and
stand-look overrides stored as the policy's own choices taught the net
to BE the overrides, entropy death by arithmetic (gradient only on own
choices); (4) a lagging pessimistic value makes every silent step read
better-than-expected and self-reinforces habits (center advantages,
never std-scale); (5) an entropy bonus's gradient vanishes exactly at
the saturation it exists to prevent (KL-anchor to the frozen init
binds there); (6) KL(ref||pi) is infinite the moment pi zeroes ref's
support (clamp per sample). After all six the learner was stable
(entropy steady ~0.7) and had still demonstrated no improvement over
its scaffolding, so A2C RETIRED in favour of ARRIVAL-IMITATION --
imitate only the pursuit trails that ended in arrival, the one rule
that improved a policy this session (BC-t3, 2.7x control) -- plus
SCARCE-SCENE STARTS (half of legs from inverse-scene-frequency
anchors; of 7,763 anchors, THREE are castle-interior, so uniform draws
made the paintings structurally unreachable at 0.04% of legs).

**STATUS, honestly: staged, not measured.** The owner stopped the fleet
40 seconds into the first run of that configuration. The live agent
has NOT entered the castle or a painting by its own locomotion; its
on-screen competence so far is scaffolding (servo prior, BC init,
stop-and-look) plus Gemma's intent; no policy-gradient improvement was
ever demonstrated. What is real: the harmony loop itself, its laws,
the referent measurements, and a staged configuration whose learning
rule has already worked once today.

## Operational traps (binding; each cost hours)

- The SM64 title screen ANIMATES: velocity-band in-world detection is
  unfixable. Fixed prologue + START/A-on-static-UI is the working
  menu escape; intro cutscene costs ~200 ticks after file-click.
  Game-over returns to animated title: reprologue guard mandatory.
- UI clicking must happen from a pinned/known cursor position;
  file-select cursor is free-moving, persists on release,
  edge-bounded, full-deflection crossing <20 ticks.
- Windows os.replace fails while a reader holds the file: every
  cross-process write is best-effort try/skip, except durable
  ledgers, which go through the single-writer journal (options.py).
- TaskStop/kill does not kill bash trees; WMI Terminate on
  cmdline-matched processes; always check survivors.
- Never edit a bash script while it runs. Never pipe long jobs
  through grep/tail without `> log 2>&1` to a file first.
- 2080 Ti is the monitor GPU: select 4090s by NAME, always.
- **`CUDA_VISIBLE_DEVICES` DOES NOT USE nvidia-smi's NUMBERING.** CUDA
  orders devices by compute capability by default, nvidia-smi by PCI bus,
  so on this box `CUDA_VISIBLE_DEVICES=2` selects the **2080 Ti** while
  `nvidia-smi` index 2 is a 4090. Cost, measured 2026-08-12: the VLM
  server ran 8.5 hours on the 11.2 GB monitor card with a **14.6 GB**
  model, partially offloaded. It worked while the prompt cache was warm
  and the deck small, then collapsed as the deck grew and the cache
  thrashed -- prompt processing fell to **0.54 tokens/second** and every
  goal proposal hit the client's 300 s timeout. Always export
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` alongside it.
- **AND VERIFY BY PID, NOT BY ASSUMPTION.** The first check of this
  matched a PID from `--query-compute-apps` that had never been confirmed
  to BE the server, and concluded (wrongly) that it was on a 4090 --
  which was then written into a status report. The correct check is two
  commands: take the server's OS pid from `ps -W`, then find THAT pid in
  `nvidia-smi --query-compute-apps=pid,gpu_uuid` and map the uuid through
  `--query-gpu=index,uuid,name`. On Windows/WDDM `memory.used` per GPU is
  also unreliable for attribution; the uuid join is not.
- Placement is worth roughly **1500x** on this workload: single-image
  binding went from a 300 s timeout to **0.20 s**, an 8-image elicit to
  2.3 s, and a full 290-call reasoner refresh from "never finishes" to
  **~1.0 minute** against a ~6 minute refresh interval.
- One native-process lease at a time was the fleet rule; revisit
  deliberately (M0), never accidentally.
- VLM judge sampling: temp 1.0 / top-p .95 / top-k 64 (greedy
  degenerates); thinking budget high; never assert Mario's location
  in a prompt; put map facts as text beside frames.
- Level transitions are ACTIONS (contact-commit), never walkable
  space.
- Live-run discipline: standing STOP file honored by harnesses; no
  live fleet run without Asav's explicit go.
- **`rl/compare.py --out` DEFAULTS TO `runs/v3/bridge/comparison.json`,
  which is ANOTHER EXPERIMENT'S DIRECTORY.** Running it without `--out`
  overwrites that file whatever arms you passed. Done accidentally on
  2026-08-12 and it destroyed the 2026-08-11 prominence A/B's raw
  comparison artifact. Nothing binding was lost -- that comparison's
  full table is in this file, which is why the table is here and not
  only in a JSON -- but the artifact is gone. ALWAYS pass `--out`, and
  prefer a path beside the arms being compared.
- **A `python - <<'PY'` string-replace against a repo file can silently
  do nothing**, because the working tree is CRLF and a heredoc's search
  string is LF. Assert the replacement happened; do not print "ok"
  unconditionally. On 2026-08-12 this masked an edit to a RUNNING bash
  script -- which is itself the trap two lines up -- and the only reason
  it was harmless is that the edit never applied.

## Process lessons (why v3's process section is 10 rules)

- Sessions 24-26 spent their entire budget on ceremony: three FOSC
  attempts died in line-ending validation, commit-shape validation,
  and a preflight guard — zero models trained. Preregistration +
  immutability + audit law consumed the program.
- External-review loops (Sol rounds) without a stopping rule ate
  whole sessions; review is the owner's call, never a standing gate.
- Committing run evidence bloated the repo to 12k tracked JPGs and
  657MB of history. runs/ is local, period.
- Documents accreted law until no action was legal. Docs update by
  replacement; dead law is deleted, not amended.
