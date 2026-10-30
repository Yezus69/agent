# State (core, 2026-10-30 00:30): Step 2 (Q3-onelearner) running since 00:24, ends about 02:05

- Running: Q3-onelearner (runs/lab/Q3-onelearner/20261030-002356): learn (cuda:0) and the shuffled-judgement control (cuda:1),
  32 bodies each, 100 live minutes; frozen reads of every 5-minute checkpoint by the watcher on cuda:2 (watch/watch.jsonl).
  Bar: course entries before a first death at least 48 of 192 over the last four reads, above the control by 6, castle kept 116.
  First window at 10 minutes: scripts/progress_sheet.py on learn (newest frames ranked by the sense, lives' paid by zone).
- Launch gate passed (00:24): the learn arm's pre-trained sense on 179,808 own moments (evaluator zones, evaluation only) ranks a
  course moment above a painting-room moment 0.939, above a castle moment 0.942, castle above grounds 0.974; painting room vs
  castle 0.50 (lost; Terra is weakest there too). Bootstrap runs/lab/Q3-onelearner-boot: chunks 0-4, 4,894 judged pairs.
- Tonight's record: R219 SP capture; R220 SP Step 0; R221 SP Step 1 (hub 0.92, in-course 0.89, false pref 0.035, order 0.95);
  R222 PP replication (in-course 0.796 on smaller gaps); R223 BR first trace (idle learner: ratio; per-tick jitter); R224 SP trace2
  (path end to end; live judge fooled by overpaid grounds views -> generic HUD sentence in the prompt); R225 BR first Step 2 launch
  stopped at its own sense gate (course vs painting room 0.68): too few course comparisons -> chunk 4 (pairs among the sense's top).
- Codex meter 32 percent (cap 80, D031).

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
