# State (core, 2026-10-30 02:50): START HERE - lab/proposals/2026-10-30-next-session-brief.md (owner decisions D032)

- Next session: follow that brief in order - diagnose why R226's curve flattened from its own logs, the judge test with ~30 s of
  history, a death that costs something, frontier probes in the live judge, then a 60-minute card that must show the curve keeps
  rising before any long run. Nothing running. Step 2 done - R226 PP; R227 NR (continuation not run, curve flat).

- R226 PP (Q3-onelearner, runs/lab/Q3-onelearner/20261030-002356): the bar was not met - frozen course entries before a first
  death, last four reads 26 of 192 (bar 48; reads 2, 4, 12, 8), castle 110 (line 116) - but the learner trained by Terra's
  progress sense learned the painting jump where the shuffled control did not: control 1 of 192, R177 5 of 192; training entries
  per painting-room visit 16.6 vs 0.6 percent, rising per block 0 -> 11-16. Minute-85 read 12 of 48 looked at: lives walk from
  power-on to the painting, jump, pass the select screen, play in the course. Deaths 29 of 192 (R177 7): a death forfeits only the
  life's positive progress. Closest to the Chain Chomp's post: frozen 1,122, training 713. Final sense: course above painting room
  0.947, landing area above painting room 0.971, painting room above castle 0.666; control's sense at chance.
- R227 NR: the continuation was not run. The learn arm's training curve had flattened (course entries 11-16 per 6000-tick block
  over the last 30 min; painting-room arrivals about 30 per block from start to end); the learner learned the paid step (the jump,
  about 5 -> 40 percent of painting-room visits) but nothing pays the walk from the lobby to the painting room (sense 0.67; Terra
  itself 23/34, 24/34) and an early death costs nothing (forfeit rule; deaths 29/192 vs R177's 7).
- Proposed next (owner's call, not built): a ceiling test of Terra on lobby-vs-painting-room pairs with about 30 s of history per
  moment (bar fixed before calls, e.g. 0.85); a death that costs something before any progress (a change to the brief's rule);
  then retrain the sense and resume the two R226 arms from their final weights. Step 3 (the post) only after Step 2 passes.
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
