# State (core, 2026-10-29 22:40): one-learner brief - Steps 0 and 1 passed, Step 2 built; Q3-capture ends about 23:10

- Running: Q3-capture (launched 21:26; 2 x 32 bodies of Q3-chooser4's learn setup on its own snapshot, capture on, 100 min).
  Its weights are thrown away; its frames and saved replays are the data: runs/lab/Q3-capture/20261029-212652/{a,b}.
- Step 0 done (R220 SP): R177's learner restored from aad2d05e, add-ons deleted; frozen read 34/23/0/7; smoke like R177.
- Step 1 passed (R221 SP): Terra, three frames per moment, the brief and the star name - hub 0.92, in-course 0.89 (truth =
  3-D distance to the summit plateau, gap 3000, on the owner's go-ahead), false preference 0.035, both orders 0.95; weakest
  lobby vs painting room 23/34. One frame per moment was worse (dev hub 0.83).
- Step 2 built (commit be647b28; cards Q3-onelearner-trace, Q3-onelearner): progress sense (128-unit head on the world model's
  state, Bradley-Terry with ties on Terra's pair answers), reward = its change per tick, a death forfeits the life's positive
  progress, arrivals pay nothing, the replay's old rewards cleared, no stores; Terra re-judges the 16 moments paid most beside
  random own moments every 5 min; control = answers shuffled within chunks. Next when the capture ends: replication of R221 on
  late frames (also the sense's held-out test), 1,000 bootstrap pairs of random own moments (scripts/judge_boot.py into
  runs/lab/Q3-onelearner-boot), the 14-minute trace card, the trace file, then Q3-onelearner (100 min, first window at 10).

Read AGENTS.md and lab/QUESTION.md first. Q3 remains proposed; everything below is a C0 instrument, not a B1 pass.
No learned policy has taken a star. No checkpoint is promoted. All evidence and learned state remain.

## What the system is now (after Step 0)

- One learner: R177's (couch/agent/squirrel.py, scripts/squirrel.py at aad2d05e): a world model and actor trained together
  from own play, +1 per new scene and -1 per death from the fade sense (climb.Sense), exact-return critic, self-imitation 0.05,
  presses held at 0.75, practice restarts every 6 game-minutes. It reward-hacks the new-scene sense (R177: 1.6 paid castle
  arrivals per life) and never learned the painting jump.
- Deleted (code only; every run, weight, store and save stays): hands and hindsight, the practice engine, goal memory, gates,
  waypoints, the chooser, wander, depth, learning progress, novelty, place and frontier drives, look, bored, visual contrast,
  continuation, and their audit scripts. Old code is in git before 67e80323.
- Not carried over, each changes R177's learning (Step 2 decides): the correction of exact returns when a death is written
  after later rewards and the replay's saved event index (0b2d02d7); life boundaries for hindsight goals and reach, held
  actions in imagination (cb980b47); the vectorized reward write-back (ee6c023e); 2 s scene snapshots (10eec3ef).
- Kept on top: the frame capture (--frames), the watcher's retry that no longer deletes a failed read, its course metrics.

## Tonight's evidence

- R219 SP (Q3-capture-check): the capture joins to telemetry on real frames (20 of 20 looked at match their place).
- Frozen read of R177 on the restored code (48 x 6 game-min, seed 9001): castle 34, painting room 23, course 0, 7 deaths
  (R177's own read of the same checkpoint 39/27/3; R218's start read without camera buttons 37/27/0).
- Castle geometry for evaluation: the evaluator's painting-room radius (1500 around -3122, -793) covers the lobby's west
  balcony; the room with the Bob-omb painting is west of x = -3300, the lobby east of x = -3000 (sheets looked at 21:37).
- The star-select screen the agent sees on entering the course reads "BIG BOB-OMB ON THE SUMMIT" (capture b, body 10, tick 6690).

## The evening's earlier verdicts (R214-R218)

- R214 VN: a Levy walk at frontier rests cut training course supply (1.3 vs 3.2 percent per painting-room visit).
- R215 NR, R216 BR, R217 BR (the chooser sheet's colours, fixed), R218 VN: the thinker's direction doubled training course
  entries (3.1 vs 1.5 percent of painting-room visits) but frozen reads did not move (last four 2 vs 4 of 192, bar 12).
- No course life has come within 600 units of the Chain Chomp's post (closest 1,122).

## Next

Plan of record (D031): lab/proposals/2026-10-29-one-learner.md, "Execution brief", in order. Step 2 (progress sense from
Terra's pair judgements, reward = progress difference per tick, a death forfeits the life's progress, re-judging of the
frames the policy is paid most for, shuffled-judgement control) is built only if Step 1 passes every bar.
Evaluation-only tools: scripts/supply.py, scripts/reads.py, scripts/frames.py, scripts/terra_pairs.py.

## Retained states

- Best baseline R177: runs/lab/Q3-squirrel-practice5/20261028-160825/learn/learner.pt (squirrel_practice_castle).
- 10-29 runs (weights, replays, goal memories, telemetry, thinker sheets): runs/lab/Q3-practice*/, Q3-wander/, Q3-chooser*/,
  Q3-capture*/, Q3-onelearner-check/, Q3-terra-judge/.
