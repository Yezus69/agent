# State (core, 2026-10-29 07:35): the practice engine is live (Q3-practice2); depth failed offline; hindsight hands work

- Running since 07:24: Q3-practice2 (learn cuda:0, twin cuda:1, frozen reads cuda:2, 100 live minutes). Read with
  `~/venvs/gpu/bin/python <scratchpad>/fw.py runs/lab/Q3-practice2/20261029-072419` (play, learner, surgery, watch rows) or
  runs/lab/Q3-practice2/20261029-072419/watch/watch.jsonl. Graceful stop: touch <arm>/STOP (saves the replay).
- Falsifier: frozen BoB entries before a first death, last four checkpoints pooled, below 12 of 192 (start read 0 of 48 without
  camera buttons); castle forgetting; deaths up.

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## The owner's request (10-29, again) and the answer being tested

- Request: a general super-learner that learns from its own experience with dense signals, no teacher or judge, not curiosity
  alone, no HUD reader as the answer, no long buggy runs, all GPUs, surgery each run, a better Mario in frozen play.
- Answer under test: the dense signal is practice. Every body always holds a goal from its lineage's own memory (a moment an
  earlier life reached 3-30 s after a moment that looks like the body's view now, in the view cluster the fewest distinct lives
  reached), follows that life's route by view-matched waypoints (0.05 per waypoint, 0.5 on arrival, own deaths -1), and its
  hands learn by weighted hindsight on every fresh decision. No pay for scene changes, curiosity, depth or HUD counters.
- Research (workflow wf_ff092dae-8c4, 4 agents): bumblebees do not bridge even one unrewarded step by credit alone (two-step box
  unopened in 36-72 h, Nature 2024); their only unscaffolded multi-step solution composes separately learned pieces by planning
  (Science, 2026-06); insects return to places by goal vectors labelled by their own motion (Bee-Nav, Nature 2026); the only
  restore-free Go-Explore followed waypoints of its own earlier trajectory; competence progress resists the traps that
  prediction progress fell into (MAGELLAN). Full output: the workflow journal.

## Verdicts of 10-29 morning (details in lab/results.jsonl)

- R200 VN: learned depth (10th-percentile time since power-on at which the lineage reached a state) is direction-blind in the
  castle hub: the painting room reads shallower than the castle's back corridor (1.6 vs 2.1 min); water pays.
- R201 VN: as a session ratchet the same depth is mostly a clock (grounds-only sessions pay 2.76 vs BoB sessions 3.33).
- R202 BR, R203 PP: weighted hindsight on R177's own play gives the actor 0.64 nats of goal information at 8 ticks on fresh
  decisions (shuffled-goal control 0.001, untrained -0.27); imagined following cannot be measured (imagined states read far).
- View matching across lives on R177's play: nearest other-body frame at cosine 0.93 lies within 300 u 90 percent of the time
  (castle 91 percent at a median 22 u, painting room 97 percent at 15 u, grounds 82 percent).
- R204 NR: Q3-depth-practice never launched. R205 BR: Q3-practice (stopped at 13 min) rated grounds views rarest because outdoor
  frames never repeat; castle 34 -> 20, water 0.43 -> 0.54. Fixed in Q3-practice2 (distinct lives per view cluster).
- The painting room, R177's last checkpoint: 29 of 48 bodies reach it, about 8 walk the far wall past the painting, 4 jump in.

## Code added 10-29 (all flags off by default)

- couch/agent/practice.py: describe (pooled tokens, 768-d), Practice (goal memory, k-means view cells, distinct-life rarity,
  route choice, view-matched waypoints, pays, prime from a replay, save/load).
- couch/agent/squirrel.py: --hs weighted hindsight (Squirrel.hindsight), --dgoal descriptor goals through gproj, depth head
  (phi, depth_loss), replay fields el/d/Gd with a death-cut depth return; scripts/squirrel.py: --practice, --practice-mem,
  --hands-pre, --depth, --depth-pre; scripts/squirrel_watch.py --practice (arm reads with a frozen goal memory).
- scripts/depth_audit.py, ratchet_audit.py, hands_wgcsl.py (offline instruments); couch/tests/test_squirrel.py plumbing checks.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- Hindsight-trained actor: runs/lab/Q3-hands-wgcsl2/20261029-065624/actor_wgcsl.pt. Depth head values: runs/lab/Q3-depth-audit.
- Q3-practice (stopped) weights, replays and goal memories: runs/lab/Q3-practice/20261029-070915.
