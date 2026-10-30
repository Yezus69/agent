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

## Owner decisions (made 10-29 21:12, D031 in lab/decisions.jsonl)

1. "thinker is allowed to judge": the thinker may judge the agent's own frames and clips as a reward source; his earlier remark
   about learning without feedback from a teacher or judge is withdrawn.
2. Codex: "just dont use more than 80% of weekly meter" (set every S2 cap to 80).
3. "Yes, you have my permission to delete the Step 0 code" - code only; never runs/, weights, stores or saves.
4. The bars above are fixed; no build if Step 1 fails. He will hold the session to it.

## Execution brief for the next session (do exactly this, in this order)

**0. First reply:** the charter's six-line status, then start. Do not re-plan, re-ask the decisions above, run a workflow or
spawn agents unless the owner asks.

**1. Capture own-play frames for Step 1 (an instrument card, launched first, on the current code, before any deletion).**
- Add a frame capture to scripts/squirrel.py: one frame per body per second at 256x192 (JPEG), tick-aligned with Telem.
  Game frames are RGB; write with cv2 after converting to BGR. Look at 20 captured frames beside their telemetry stage
  (scripts/ladder.py stage) before trusting the join.
- Play that reaches the course most: Q3-chooser4's learn configuration in training mode (it made 27 course entries and 41
  course lives in 100 minutes), 2 x 32 bodies, 60-100 minutes; the weights it learns are thrown away (the run stays on disk).

**2. Step 0 while the capture runs: rebuild R177's learner, delete the add-ons (code only).**
- Read `git diff aad2d05e HEAD -- couch/agent/squirrel.py scripts/squirrel.py couch/agent/climb.py couch/agent/surgery.py
  scripts/squirrel_watch.py` and decide every hunk: keep only bug fixes the R177 path needs; revert the rest.
- Delete: hands and hindsight (hs, hands_pre, dgoal, hs_shuffle, gproj), couch/agent/practice.py and the chooser, wander,
  depth, learning progress, novelty, place, frontier, gate, look, bored, goals, and their tests and flags.
- Acceptance, all four, then commit: ruff F,E9 and couch/tests/test_squirrel.py pass; R177's checkpoint loads (ignore only
  the removed heads' keys); a frozen read of R177 (48 bodies x 6 game-min, seed 9001, lock-step, held presses 0.75) gives
  castle at least 33 and painting room at least 23 of 48 (today's reads: 37 and 27, 0 course, 7 deaths); a 5-minute training
  smoke from R177 shows the learner updating with loss magnitudes like R177's own learn log.

**3. Step 1: score Terra on the captured frames (offline; card kind offline, bars fixed on the card before any call).**
- Pairs, defined from telemetry before scoring (evaluation only): 100 hub pairs from different stages (grounds < castle <
  painting room < course); 100 in-course pairs whose altitudes differ by at least 400 units (higher is further toward the
  summit); 100 same-progress pairs (same stage, within 300 units, different lives); every pair asked in both orders.
- Ask gpt-6.1-terra (medium effort) with the brief and the two frames: A, B or equal, and one sentence. Save every sheet and
  answer. Look at 24 answers against their frames before computing anything.
- Bars: hub accuracy at least 0.90; in-course at least 0.80; false preference on same-progress pairs at most 0.20; the same
  answer in both orders at least 0.90. Record the verdict (R###). **If any bar fails: stop, record it, report. Do not build.**

**4. Step 2 only if Step 1 passes** (the plan above): the progress sense on the world-model state from Terra's pairs; reward =
progress difference per tick, a death forfeits the life's progress; Terra re-judges the frames the policy is paid most for every
few minutes; R177's learner, world model and actor training together; control with shuffled judgements; trace one example end
to end (captured frame, Terra's pair answer, progress label, sense update, written reward, critic target, actor update, changed
choice) before the launch; first-window checks at 10 minutes with a looked-at sheet; bar 12 of 48 course entries per read.

**Mistakes not to repeat (each happened on 10-29 or earlier):**
1. A new component that never ran on real game frames (R217: the thinker saw red and blue swapped; the probe used a BGR file).
2. A number from a join that can be stale (R218: "15 of 16" picks was really 7 of 14; the memory ring had turned over).
3. Changing a card on a training-time number while its frozen reads disagree (R215).
4. Launching an idea that a few minutes of thought against the record would rule out (R214: a random walk in a room with
   camera-relative controls walks back out). Run `scripts/lab.py prior` and write how it reaches the Chomp star first.
5. Adding a part beside the learner instead of replacing one (the whole R205-R218 stack). One learner, one reward.
6. Freezing one network while training another, or training a second objective through one network (R211, R208).
7. Stopping on early frozen reads (R209); not looking at sheets in the first window (how R216/R217 were found).
8. Workflows or agent teams without the owner asking (a 2-agent review stalled 6 minutes on 10-29); writing new code while a
   card runs without being asked.
9. Overclaiming: nulls first, numbers with R ids, odds given and kept.

**Technical traps:** the charter guard blocks inline python whose text names lab.py or AGENTS.md (use Write/Edit or a script
file) and any `; & | $ ( ) < >` in a `scripts/lab.py decide` command; commit everything, results.jsonl included, before
`scripts/lab.py launch`; instrument launches time out at 2 hours; wait on the launcher's PID, never `pgrep -f` from a shell
that contains the pattern; telemetry only in evaluation tools (scripts/reads.py, scripts/supply.py, ladder.py).

## Forecast (author's judgement; kept)

- Step 1 passes in the hub 0.85; inside the course 0.40.
- Step 2, if built: course entries from power-on at least 12 of 48 per read 0.35; the post area from power-on in frozen play 0.15.
- A star from this plan within two weeks: 0.03.
