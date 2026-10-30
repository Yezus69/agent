---
id: Q3-upgrade-trace3
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The median payment runs end to end on real game frames from R226's final learn state - the paid level is the median of the smoothed sense over the last 200 lit ticks (20 s), its change paid up and down in steps of at least 0.5, a sensed death writes minus the life's positive paid progress minus 1.0 at the death row, and the learner, sense and live judge keep updating as in R226 - with far less flicker than R226 and without paying lives for wandering on the castle grounds.
falsifier: A link missing from this run's logs - no repay.json; no progress writes; a death write that is not minus the life's positive paid progress minus 1.0; no live judge round with a judged chunk; no sense or actor updates; no trace.json with the policy at a paid state before and after updates - or gross paid progress, up plus down, per minute not at least 5 times below R226's last 20 minutes (about 1,018 per minute), or lives that never left the castle grounds paid more than 1.0 on average (evaluation only; R226's rule, its last 30 minutes, 1.0 by the offline replay of its logged sense) - or a crash.
primary: One example walked end to end in lab/cards/Q3-upgrade.trace.md - frame, median level, written reward at its row, return, actor update, changed choice; beside it gross and net payments per minute, paid progress per life by deepest zone, deaths and their writes, the learner's update rate.
p_success: 0.75
codex_budget_pct: 1
max_hours: 0.5
stop: 10 live minutes; earlier only for a crash.
arms:
  - name: learn
    what: R226's learn arm resumed from its learner.pt and learner_replay.npz (86,319 online updates) with the replay's old rewards re-paid under the median rule and the death cost from their own stored payments (--repay 1) and its judged pairs copied, paid by the change of the 20-s median (--ps-median 200, theta 0.5) with a death cost of 1.0; the live judge as in R226 (16 pairs every 5 minutes, the last 2 s); 32 bodies on cuda:0
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-onelearner/20261030-002356
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/learner.pt --judged-boot $O/learn/judged --repay 1 --ps-median 200 --death-cost 1.0 --minutes 10 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1
---

**Why.** Q3-upgrade-trace2 (R230, BR) ran the first fix for R226's flicker - pay only a new best level held for 2 s - and showed
it is the wrong rule: a life's best held level is the top of its zone's view-to-view spread, so lives that never left the castle
grounds were paid 3.96 on average against 4.14 for lives that entered the castle. Replayed offline on R226's own logged sense (its
last 264 lives, evaluation only), the change of a 20-s median of the smoothed sense, paid up and down, keeps R226's net meaning and
its zone steps (grounds-only lives 0.08, castle 2.70, painting room 3.07, course 7.61; R226's rule 1.02, 3.24, 3.70, 7.94) with
gross payments 4.0 times the net instead of 38.4. A view must last about 10 s to move the paid level; walking back is paid back.

**What it replaces.** The 1-s smoothed sense paid up and down (R226) becomes the 20-s median of that smoothed sense, paid the same
way; a sensed death writes minus the life's positive paid progress minus 1.0 (owner D032 item 2). The replay's old rows are re-paid
under this rule from their own stored payments (within a life their running sum is the paid level). Plumbing tests
(couch/tests/test_squirrel.py): flicker and a 1-tick spike pay nothing; a step pays its size within one payment step and walking
back pays it back; nothing is paid while dark; a death writes -1.0 with no progress; after re-pay the returns equal the offline
returns.

**Not in this run (R228, D032):** the 30-s history and frontier probes in the live judge, off by default.
