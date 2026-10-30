# One learner, one reward: the habit learns from a progress sense the thinker trains (proposal, 10-29 evening)

Written after R218 at the owner's request ("help me plan ... a simpler system always wins"). Nothing here is built. Step 1 decides
whether anything after it is built.

## Where we are (R174-R218)

- The only part that ever made Mario better from its own play is the habit: practice from power-on with +1 per new scene and
  -1 per death, self-imitation and an exact-return critic, world model and actor trained together (castle 1 -> 39 of 48,
  painting room 7 -> 27 of 48; R174-R177). It reward-hacked: 1.6 paid castle arrivals per life by walking out and back in
  (R177), and never learned the painting jump.
- Since then: the habit and the world model frozen (R208, R211), separate hindsight hands that never got better at reaching goals
  (R213, R218: 11-24 percent of goals, flat while the loss fell), a rule-based practice engine, a thinker that picks goals
  (R218: direction yes, frozen play unchanged), wandering (R214, negative). Nothing learns a precise act on an object.

## The plan

**Principle: one learner, one reward. The thinker's only job is to judge progress on the agent's own frames, slowly, never in
real time and never on the pad.**

### Step 0: clean up (code only; every run, weight, store and save stays)

- Rebuild the learner exactly as R177 ran it (commit aad2d05e; the card Q3-squirrel-practice5's command), not today's code minus
  flags: 23 commits since then changed the learner and driver (among them 0b2d02d7, 86c54da3, cb980b47) and the scene sense.
- Delete: the hands and hindsight, the practice engine, goal memory, gates, waypoints and chooser, wander, depth, learning
  progress, novelty, place and frontier drives, look, bored, goals, and their tests.
- Acceptance: R177's checkpoint read frozen on the cleaned code reproduces R177's recorded reads within noise (seed 9001,
  48 bodies x 6 game-min: castle 37 / painting room 27 / course 0 of 48 before a first death, 7 deaths).

### Step 1: ceiling test - can gpt-6.1-terra judge progress from the agent's own frames? (about 2 hours, about 1-2 percent of the
weekly Codex meter)

- Capture: frozen play of the best lineage from power-on with a frame every second saved at 256x192, joined to the evaluator's
  telemetry (evaluation only). Own play rarely goes deep into the course, so the in-course pairs are what it reaches.
- Ask Terra (the 1,615-word brief, the star name the agent saw on the select screen, two frames): which shows more progress
  toward the objective, or equal?
- Pairs: across the hub (grounds, castle, painting room, course); inside Bob-omb Battlefield with a clear gap (further along the
  path, higher up); same-progress pairs (to measure false preferences); lobby-courtyard pairs (the R177 hack); each pair asked in
  both orders.
- Bars, fixed now: hub accuracy at least 0.90; in-course accuracy at least 0.80 on clear-gap pairs; false preference on
  same-progress pairs at most 0.20; the same answer in both orders at least 0.90.
- The priors to beat (docs/FAILED.md "S2 as a dense judge of clip pairs", 10-03): Luna 48 percent coarse, 68 percent false
  preferences, order consistency 54 percent; Sol right 35 of 36 when it committed but abstained on 38-81 percent. The progress
  head distilled from Sol's whole-episode labels ranked progress inside Bob-omb at 0.17 (FAILED.md "Potential-ranked frame goals").
- **If the in-course bar fails, stop.** The plan would not reach past the castle hub, and nothing in Step 2 is built.

### Step 2: build and run (only if Step 1 passes)

- Progress sense: a small network on the world model's state learns Terra's pair judgements (Bradley-Terry).
- Reward per tick = progress(t+1) - progress(t), not discounted, so walking out and back in pays exactly zero; a death forfeits the
  life's progress. Every few minutes Terra re-judges the frames where the current policy earns the most, beside random frames,
  and the sense is retrained: a farmed state stops paying (the record's leaks: reader flicker, star flicker, the pit pole judged as
  the post, the death warp; docs/FAILED.md).
- Learner: R177's, from R177's weights, world model and actor trained together (R211: never freeze one while training the
  other), one objective per network (R208), practice restarts every 6 game-minutes, 32 bodies per arm on all three GPUs.
- Control: identical, with the progress sense trained on Terra's answers shuffled across pairs.
- First window (10 minutes): the sense ranks a looked-at sheet of the newest frames sensibly; paid progress per life is bounded
  by the evaluator's net stage gain (no loop); the learner updates; no telemetry in the loop.
- Bar: Bob-omb Battlefield entries from power-on before a first death at least 12 of 48 per read over the last four checkpoints
  (R177 read 0-5), the control flat, the castle kept; beside it how far into the course and how close to the Chain Chomp's post.

### Step 3: the post (only after Step 2 works)

- The same sense compares frames before and after an act at the post (on top of it, the post lower); supply is the number of
  lives that reach the post area per hour. Precise interaction is the wall in every earlier attempt: condition chains got Mario
  on top of the post in half of lives and freed the Chomp 12 times in about 36 hours, 0 stars (A28, T36); n1 made 776 pounds
  near the post and 2 hits in 33 hours (A33). Nothing in this proposal is shown to solve it.

## Why this is not A31 or A33 again

A31 (10-03/04: Sol reviewed whole episodes, a distilled progress head paid the difference) reached the castle before any death in
263 of 1,401 lives against 5 of 1,164 shuffled, training-time only; A33 (n1, 10-04/06, Sol as reviewer and teacher) went from
power-on to the Chain Chomp. Both ran on a learner with the AWR credit defect (6e84bfb, 10-03 to 10-15), A33 also imitated the
thinker's advised pads, and A31 was deleted as "a ceiling", not refuted. What differs: (1) the learner is the one that measurably
improved a habit (R174-R177); (2) Terra replaces Sol and is measured first (Step 1) where the old head failed, inside the course;
(3) pairwise judgements of frames with an "equal" answer, not per-frame labels; (4) the policy's own high-reward frames are
re-judged, the guard the record's leaks lacked; (5) no advice imitation: the thinker never says what to press.

## Rules against scaffolding (proposed)

1. One learner, one reward. A new part replaces a part; it is never added beside one.
2. Every new part passes a ceiling test on recorded own play, against a bar fixed before scoring, before it is built.
3. Every part shows its effect in an on/off frozen comparison in its first card, or it is deleted.
4. Never freeze one network while training another (R211); never train a second objective through the same network (R208).
5. Every new component runs once on real game frames before a launch (R217).
6. Before building, write how it would reach the Chain Chomp star; if the story needs a part that does not exist, say so first.

## Owner decisions needed

1. The thinker as the agent's progress judge on its own frames: the charter lists "the thinker's judgement of its own clips"
   as a general reward; the owner said on 10-29 that squirrels learn "without any feedback from teacher or judge".
2. Codex: Step 1 about 1-2 percent of the weekly meter; Step 2 measured in Step 1 (the meter stayed at 29 percent after about
   140 thinker calls on 10-29, prompts cached).
3. Delete the code listed in Step 0 (code only).
4. The bars above, fixed before anything is built; no build if Step 1 fails.

## Forecast (author's judgement; kept)

- Step 1 passes in the hub 0.85; inside the course 0.40.
- Step 2, if built: course entries from power-on at least 12 of 48 per read 0.35; the post area from power-on in frozen play 0.15.
- A star from this plan within two weeks: 0.03.
