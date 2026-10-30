---
id: Q3-upgrade-trace2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The upgraded payment runs end to end on real game frames from R226's final learn state - progress is paid only when the smoothed sense, held for 2 s, exceeds the life's best held level by 0.5 (never for moving back down, a flicker or a spike), a sensed death writes minus the life's paid progress minus 1.0 at the death row, and the learner, sense and live judge keep updating as in R226.
falsifier: A link missing from this run's logs - no repay.json with old rows re-paid (positive writes and death writes only); no progress writes; any negative write other than at a sensed death; gross paid progress per minute not at least 10 times below R226's last 20 minutes (10,451 up per 20 minutes, about 520 per minute); a death write that is not minus the life's paid progress minus 1.0; no live judge round with a judged chunk; no sense or actor updates; no trace.json with the policy at a paid state before and after updates - or a crash.
primary: One example walked end to end in lab/cards/Q3-upgrade.trace.md - frame, held level, new best, written reward at its row, return, actor update, changed choice; beside it payments per minute, deaths and their writes, the learner's update rate.
p_success: 0.75
codex_budget_pct: 1
max_hours: 0.5
stop: 10 live minutes; earlier only for a crash.
arms:
  - name: learn
    what: R226's learn arm resumed from its learner.pt and learner_replay.npz (86,319 online updates) with the replay's old rewards re-paid under the held best and the death cost from their own stored payments (--repay 1) and its judged pairs copied, paid by the held best (--ps-hold 20, theta 0.5) with a death cost of 1.0; the live judge as in R226 (16 pairs every 5 minutes, the last 2 s); 32 bodies on cuda:0
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-onelearner/20261030-002356
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --judge-every 300 --judge-pairs 16 --frames 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/learner.pt --judged-boot $O/learn/judged --repay 1 --ps-hold 20 --death-cost 1.0 --minutes 10 --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1
---

**Why.** The diagnosis of R226 from its own logs (this session, evaluation only) found the reward was about 95 percent flicker:
over its last 20 minutes the learn arm was paid +10,451 and -9,917 (net 534), the shuffled control as much, rising threefold over
the run as the sense's scale grew. The sense's value moves with the view, so the actor was paid for views - and while it learned
the painting jump its walk slowed: median power-on to castle 78 s to 113 s, to the painting room 152 s to 233 s, while the control's
barely moved (68 to 76 s, 148 to 154 s). Paying only a new best level that the life has held for 2 s removes the flicker by
construction, and standing still or looking around never pays. A death now also costs 1.0 before any progress (owner D032 item 2).
Deaths were not above R177's (R226 last four 29 of 192 = 7.25 per read against R220's 7 of 48; training deaths per power-on
episode fell 0.42 to 0.15), so the death cost is the owner's rule, not a measured bottleneck.

**Plumbing tests (couch/tests/test_squirrel.py, fake frames, no learning judged):** flicker 0/3 every 5 ticks pays nothing under the
held best and pays both ways under R226's rule; a step to 2 held 6 s pays once in 3 writes summing 1.59, no write while dark, no
write for falling back or rising again to the same level; a 1-tick spike pays nothing; a death writes -1.0 at its row with no
progress and resets the life. The judge's observation windows no longer wrap into unwritten replay rows on a fresh replay
(Replay.window), a latent bug the test exposed.

**Q3-upgrade-trace (R229, NR) was stopped while loading the replay:** it cleared the replay's old rewards, leaving about 28k unpaid rows per
body to relearn from (R226 needed about 55 minutes after its own clear). Here the old rows are re-paid under the new rule from their
own stored payments: within a life their running sum is the paid sense level, so the held best and the death cost follow exactly,
with no telemetry and no recomputation of the sense (scripts/squirrel.py repay; plumbing test: old flicker pays nothing, an old step
pays its size once, an old death writes minus the life's paid progress minus 1.0, returns equal the offline returns).

**Not in this run (R228, D032):** the 30-s history and frontier probes in the live judge - the judge did not pass its bars, and
nothing is built around it until the owner decides. The code for both is in scripts/squirrel.py, off by default.
