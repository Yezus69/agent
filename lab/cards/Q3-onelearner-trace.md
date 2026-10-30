---
id: Q3-onelearner-trace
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
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 8 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --clear-rewards 1 --judged-boot $B/c0000.npz --ps-pre 300 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1 --ckpt $P/learn/learner.pt"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --minutes 14 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1
---

**Why.** The owner's order for Step 2: build it exactly as written, trace one example end to end, launch, and check the first window
at 10 minutes with a looked-at sheet. This run is the trace: the exact learn command of Q3-onelearner for 14 minutes, which also
gives a first look at the sense on live frames before the 100-minute card.
