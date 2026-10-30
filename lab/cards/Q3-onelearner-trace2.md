---
id: Q3-onelearner-trace2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Step 2 of lab/proposals/2026-10-29-one-learner.md runs end to end on real game frames - R177's learner from R177's weights with the replay's old rewards cleared, the progress sense pre-trained on the thinker's judgements of random pairs of the agent's own captured moments, the change of the sense per tick as the only reward, a sensed death forfeiting the life's positive progress, the thinker re-judging the moments the policy was paid most for beside random own moments, and world model, actor, critic and sense updating together.
falsifier: A link missing from this run's logs - no sense pre-training rows or held-out pair accuracy at chance (0.5 or below), no progress writes, no forfeiture at a sensed death, no live judge round with saved sheets, answers and a judged chunk, no sense or actor updates, no trace.json with the policy at a paid state before and after updates - or a crash.
primary: One example walked end to end in lab/cards/Q3-onelearner-trace.trace.md - captured frame, the thinker's answer, progress label, sense update, written reward, critic target, actor update, changed choice; beside it the sense's held-out accuracy and the first window's checks.
p_success: 0.7
codex_budget_pct: 2
max_hours: 0.75
stop: 14 live minutes; earlier only for a crash.
arms:
  - name: learn
    what: Q3-onelearner's learn arm exactly, 32 bodies on cuda:0, for 14 live minutes instead of 100
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  B=/home/yezus/agent/runs/lab/Q3-onelearner-boot
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --clear-rewards 1 --judged-boot $B --ps-pre 400 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1 --ckpt $P/learn/learner.pt"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --minutes 14 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1
---

**Why.** The owner's order for Step 2: build it exactly as written, trace one example end to end, launch, and check the first window
at 10 minutes with a looked-at sheet. This run is the trace: the exact learn command of Q3-onelearner for 14 minutes, which also
gives a first look at the sense on live frames before the 100-minute card.

**Q3-onelearner-trace2 (10-29 23:40): the first trace (R223, BR) found two broken instruments.** The learner never updated - with
no stored play R177's scheduler targets half of its update count, below the updates already in R177's checkpoint - so the ratio is
16, which gives R177's own target (78,521 updates at the start). The per-tick reward was mostly the sense's jitter (about 0.27 per
tick, +7,400 and -7,400 paid per minute), so the paid progress now follows the sense smoothed over about 1 s (factor 0.9) and is
written when it has moved at least 0.5 since the life's last payment; payments still sum to the life's net change, and a retrained
sense is re-anchored at each publish so it pays no jump. The bootstrap also gained chunk 2 (rare own moments beside moments the
chunks 0-1 sense valued highest), because that sense ranked the course below the castle (0.31) and the painting room (0.06) on the
replication pairs. Before the 100-minute card, this run's ps0.pt is scored on the replication pairs (evaluation only); the launch
waits for painting room < course and castle < course at 0.80 or more.
