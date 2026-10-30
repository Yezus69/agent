---
id: Q3-onelearner2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Continued for another 100 live minutes from its own final weights, replay and judged pairs, the learn arm of Q3-onelearner (R226 - frozen course entries rising to 12 and 8 of 48 in its last reads, training entries per painting-room visit 16.6 percent) reaches the plan's bar, while its shuffled-judgement control, continued the same way, does not.
falsifier: In frozen lock-step reads from power-on (48 bodies x 6 game-minutes, seed 9001, presses held at 0.75, plan 1) of the 5-minute checkpoints, the learn arm's Bob-omb Battlefield entries before a first death over its last four checkpoints pooled are below 48 of 192, or exceed the control's by fewer than 6, or its castle entries pooled fall below 116 of 192.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, last four checkpoints pooled, learn vs control; beside it castle and painting-room reach, deaths, the closest approach to the Chain Chomp's post, training course entries per painting-room visit, the sense on the capture's own moments.
base_rate_source: R226
base_rate: 0
effect: R226 last four 26 of 192 (2, 4, 12, 8); the bar is 48.
exposure_body_hours_per_arm: 80
p_success: 0.35
codex_budget_pct: 3
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, NaN losses, an idle learner, the Codex meter at 80 percent, or a constraint breach. Frozen reads before the last four are not a stop reason.
arms:
  - name: learn
    what: Q3-onelearner's learn arm resumed from its learner.pt and learner_replay.npz (86,319 online updates), its judged pairs copied (the bootstrap and 19 live rounds), no reward clearing and no sense pre-training; otherwise the same command, on cuda:0
  - name: control
    what: Q3-onelearner's control resumed the same way (shuffled judgements), on cuda:1
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177's read on this code is R220 (34/23/0/7), not repeated
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-onelearner/20261030-002356
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/learner.pt --judged-boot $O/learn/judged --minutes 100 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $O/twin/learner.pt --judged-boot $O/twin/judged --judged-shuffle 1 --minutes 100 --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R226: the bar was not met (26 of 192 in the last four reads, bar 48), but the curve was still rising when the card ended
(course 4, 2, 4, 12, 8 of 48 in the last five reads; training entries per 6,000-tick block 12, 5, 13, 16, 13, 11, 12) and the
control stayed flat. The plan's question is whether this learner reaches the bar; the direct test is more exposure on the same
lineages with nothing changed. The control's judged pairs keep their within-chunk shuffle (Judged shuffles at load, by chunk).
Known weakness carried over, not fixed here: deaths stay above R177's (a death forfeits only positive life progress).
