---
id: Q3-capture
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Two copies of Q3-chooser4's learn configuration in training mode (R218 - 27 course entries and 41 course lives in 100 minutes on 32 bodies), 2 x 32 bodies for 100 minutes with the frame capture on, give enough of the agent's own frames joined to telemetry for Step 1 of lab/proposals/2026-10-29-one-learner.md - 100 hub pairs across stages, 100 in-course pairs with altitudes at least 400 units apart, 100 same-progress pairs from different lives.
falsifier: Among the captured frames joined to the evaluator's telemetry, fewer than 100 in-course pairs from different moments with altitudes at least 400 units apart, or fewer than 20 course lives; or the first window's sheet of 20 captured frames shows a frame whose picture does not match its joined zone.
primary: Captured frames per zone (grounds, door, castle, painting room, course) joined to telemetry, course lives, and in-course frame pairs with an altitude gap of at least 400 units.
p_success: 0.7
codex_budget_pct: 3
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, a broken capture or chooser sheet at the first window (20 captured frames beside their telemetry; the saved thinker sheets in a/sheets/), the Codex meter at the cap, or a constraint breach. The weights it learns are not read, kept as a baseline or used again.
arms:
  - name: a
    what: Q3-chooser4's learn arm (R177's world model and actor frozen as the habit, hindsight hands, the practice engine with the frontier gate at the 10th percentile, the thinker chooser every 60 s), weekly Codex cap 80 percent (D031), seed 71, on cuda:0, frame capture on, no kept checkpoints
  - name: b
    what: the same with seed 72, on cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 6 --keep-min 0 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --practice 1 --practice-gate 0.1 --practice-far 900 --wm-freeze 1 --actor-wait 1000000000 --hs 1.0 --hands-pre 3000 --goal-p 0 --no-camera 1 --chooser 1 --chooser-every 60 --chooser-cap 80 --frames 1 --ckpt $P/learn/learner.pt"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../a $A --seed 71 --device cuda:0 --learn-device cuda:0 > ../a.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../b $A --seed 72 --device cuda:1 --learn-device cuda:1 > ../b.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
---

**Why.** Step 1 of the one-learner plan (D031) asks whether gpt-6.1-terra can judge progress from the agent's own frames, on pairs
whose progress is known from the evaluator's telemetry. Own play rarely enters Bob-omb Battlefield; Q3-chooser4's learn arm in
training mode entered it most (27 entries, 41 course lives in 100 minutes, R218), so two copies of it run here with the frame
capture checked by Q3-capture-check. Only the frames and their telemetry are used; the run's weights are thrown away (the run stays
on disk). Changes from Q3-chooser4's learn arm: the second copy's seed (72), the Codex cap at 80 (D031), no kept checkpoints and no
frozen-read watcher (no read is made), the capture on.
