---
id: Q3-wander
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: R213's practice engine, whenever it rests at the frontier (after reaching a rare goal, after losing its route, or finding no route from a rare view), hands the body back to the frozen habit, which walks out of the frontier (in the painting room 28 of 32 bodies never go near the painting) - so the frontier never gains moments nobody has reached; if instead the body wanders there for 20 s (stick directions drawn at random and held for heavy-tailed spans, a Levy walk, with its own policy's buttons) and lives last 15 game-minutes instead of 6, the lineage's own memory gains course entries reached from the frontier, and frozen bodies (habit, hands and a frozen copy of that memory, never wandering) enter Bob-omb Battlefield from power-on more often as practice grows than the identical engine without wandering.
falsifier: In frozen lock-step reads from power-on (the agent with a frozen copy of its goal memory and no wandering, presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints from training minute 30 on, the wander arm's Bob-omb Battlefield entries before a first death pooled are below 1.8 times the control's, or a one-sided Fisher test on the pooled counts is not below 0.05; or its last four checkpoints pooled are below 12 of 192; or its castle entries before a first death pooled over the last four fall below four times the start read's minus 20.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, per checkpoint and arm, pooled from training minute 30 (wander against control) and over the last four checkpoints; beside it castle and painting-room entries, deaths, BoB far and climb, water share. Mechanism (training play, telemetry joined after the run for evaluation only) - course entries per body-hour of practice, and the share of the goal memory's moments that lie in the course, per arm.
base_rate_source: R213
base_rate: 0
effect: R213 (same engine, 6-minute lives, no wandering) - BoB 7 of 192 over its last four checkpoints, 18 of 432 from minute 30 on (control 9 of 384); this card needs about 2x, 18 -> 36 of 432.
exposure_body_hours_per_arm: 90
p_success: 0.3
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, NaN losses, an idle learner, no wandering ticks in the learn arm (or any in the control) in the first 10 minutes, or a constraint breach. Frozen-read numbers before the planned read are not a stop reason (R209).
arms:
  - name: learn
    what: R177 learn's final weights and replay (new-scene pays dropped, deaths kept) with R213's engine - the R177 world model and actor frozen as the habit, separate hands pre-trained 3000 updates by weighted hindsight and trained online, goal memory primed from the replay, goals only where the view's cluster is under the 10th percentile of distinct lives, waypoint routes of earlier lives; plus wandering at the frontier (--practice-wander 200); 32 bodies, game restart every 15 game-minutes, split learner on cuda:0, batch 32 x 64, 30 percent from the stores, presses held at 0.75, no camera buttons
  - name: control
    what: identical on cuda:1 without wandering (--practice-wander 0), so a rest at the frontier hands the body to the habit as in R213
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 learn's final weights read at the start with the same protocol, without a goal memory
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 71 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 15 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --practice 1 --practice-gate 0.1 --wm-freeze 1 --actor-wait 1000000000 --hs 1.0 --hands-pre 3000 --goal-p 0 --no-camera 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --practice-wander 200 --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --practice-wander 0 --ckpt $P/learn/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --practice 1 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R213 (VN) kept the commute with a frozen habit and practised only where few lives had been, but its course entries
stayed near the shuffled-goal control, and its diagnosis was that the lineage's memory almost never holds the painting jump (the
course was among goal candidates from painting-room views in 1-3 percent of cases). Its own log shows why the memory never gains
it: practice set a goal on only 3-10 percent of ticks (share_goal 0.03-0.11), and every rest at the frontier
(couch/agent/practice.py, mode 2 after success, loss or no route) cleared the goal so the frozen habit acted - and the habit, trained
to reach new scenes through doors, walks out of the room. Go-Explore, the one method that solved hard-exploration games without
demonstrations, does the opposite: return to the frontier, then explore from there, and add what is found to the archive. The
lineage already returns (routes of earlier lives, arrival 0.3-0.5 per goal set); this card adds the explore step and gives it
time (lives of 15 game-minutes, so a body that reaches the painting room at 2-3 minutes spends about 12 there or beyond).

**Prior art (scripts/lab.py prior Go-Explore, quasimetric, navigator).** With restores Go-Explore reached the castle (A03, banned
by H4); without restores the archive never expanded (A03, A07, A19, A26, A30), because no learned return worked. What differs here:
return is the R213 engine's learned hands on view-matched routes of earlier lives (measured live), the archive is the 90k-moment
goal memory with distinct-life counts per view cluster, and exploring happens only at frontier views, so the commute stays with the
habit and frozen reads never wander - any gain in a read is in the weights (hands) and the memory, not in random acts at read time.
Nothing is paid for novelty (R182, R193-R198): wandering is a behaviour, not a reward, so there is nothing for the policy to farm.

**What it is not.** Wandering is not hand-written gameplay: no direction, place or object is named; the stick directions are uniform
over the pad's own 25 positions and the segment lengths follow a Pareto law (minimum 0.3 s, alpha 1.5, cap 6 s), the foraging
walk of animals searching an unknown patch. Plumbing checks on fake frames: couch/tests/test_squirrel.py
(test_frontier_rests_wander_in_training_only_and_common_rests_stay_with_the_habit,
test_live_loop_wanders_at_the_frontier_and_stores_segment_starts_as_fresh).
