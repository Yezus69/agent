---
id: Q3-body-learn4
question: Q3
kind: learning
author: claude-opus-5-5 (Q3 build session, started from session 60310eeb)
charter: e33685e62074
hypothesis: Under gpt-6.1-terra's commands, a body that runs constant small experiments with known odds and learns online from their consequences (own senses, 1-2 s), hindsight reach (tokens 1-5 s later) and Terra's verdicts on each step comes to rank the executed chunk of held-out experiments by its outcome better than the same body whose controller labels are shuffled, and its curves rise over 4 hours while the twin's stay flat.
falsifier: learn's held-out within-state Q AUC never beats its shuffled baseline head by 0.05 (n >= 30, >= 5 positives and negatives) at any 15-min check through 4 hours - the words do not yet steer - and its C and R within-state AUCs are no higher than the twin's at the last check.
primary: the gate statistic - held-out within-state Q AUC of learn's head minus the shuffled baseline head, every 15 game-minutes - beside the twin's; with C (airborne in 1 s) and R (reached at 2 s) within-state AUCs, Terra's done share per graded step and per command kind, castle -> painting room passes per visit (evaluator, room = level 6 with x < -3300), deaths per body-minute alive, experiment share, gate, w and points, all per arm and window
effect: Q AUC learn minus shuffled baseline >= 0.05 (the gate); a curve that rises over checkpoints in learn and not in the twin
base_rate: castle -> painting room 0.127 passes per visit at 15.6 visits per body-hour under Sol's pointing (R062, room bounded post hoc); Terra's done share and the within-state AUCs have no base rate before this run
base_rate_source: R062
exposure_body_hours_per_arm: 32
max_hours: 4.5
codex_budget_pct: 30
arms:
  - name: learn
    what: couch.agent.body from runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt (f5 Dyn, foot and flow and the f5_sol reflex frozen; Terra's time-zero notebook, R066), --goals think, learning on, 8 bodies paced lock-step at 10 Hz on cuda:0 with training on cuda:0, fleet on GPU 2, from power-on, restart every 30 game-minutes with saves kept, 240 minutes, seed 36001, the R041 lives head, at most 4 Codex calls in flight across both arms, capped at the meter at launch plus 30 points shared by both arms
  - name: control
    what: the yoked twin - identical (--shuffle 1), except every controller training label (consequences, verdict, did line, reached goal) comes from a random decision of the same arm in its last 30 game-minutes; its thinker sees true outcomes; its head steers exactly when learn's gate is open (--yoke learn's gate.json); on cuda:1; no frozen arm tonight (D025 override), so the verdict rests on frozen real-time reads of learn's and the twin's last checkpoints afterwards
p_success: 0.3
stop: the planned read at 4 hours; earlier only for a broken instrument at the 30-min first window (protocol 4), a constraint breach, or spend (the trace's meter rise projects the cost; the run stops itself at the cap)
trace: lab/cards/Q3-body-learn.trace.md
command: |
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  export BODY_CAP=36
  A="--learner $P --learner-module couch.agent.body --goals think --points 30 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 8 --minutes 240 --restart-every 30 --seed 36001"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $A --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/drive.py --run ../twin $A --shuffle 1 --yoke ../learn/body/gate.json --device cuda:1 --learner-dev cuda:1 > ../twin.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/bodyread.py .. --out ../curves.json > ../curves.log 2>&1
---

## Why (D025, the owner's override)

"Build the experimenting body: constant small experiments with known odds under Terra's commands, learning from consequences,
hindsight reach and Terra's verdicts. Run 8 learning vs 8 shuffled tonight and show me the curves." Every value head here learned
the scene, not the choice, because logged play confounds them (FAILED.md's 10-17 rule; R049, R052): credit here comes from the
body's own uniform experiments, scored within the decision's own candidates, with known propensities.

## The gate, as built

Every 15 game-minutes in each arm, on held-out bodies' (i % 4 == 3) experiments with a done (1) or failed (0) label: the rank of
the executed chunk among its decision's 16 candidates under the head's A scores, AUC against the label, for the head and for a
copy trained in the same process on shuffled labels (the twin's rule). Open when n >= 30 with >= 5 of each, the AUC gain is at
least 0.05, and the 5th percentile of the gain over 500 bootstrap resamples of steps is above 0 (added against a chance opening
at small n; stricter than the brief, never looser). The twin's head steers exactly when learn's gate is open.

## Reads

- First window (30 min, protocol 4): updates run; the head's scores differ across a decision's candidates; experiments press every
  button (A included) at the generator's rates; the death and fade senses read true on a sheet; no telemetry in the agent.
- Every 15 min per arm, then hourly to the owner: the gate statistic, C and R AUCs, Terra's done share by kind, painting-room
  passes per visit (evaluator), deaths per minute, experiment share, gate and w, points. Training-time curves are diagnostics;
  the verdict rests on frozen real-time reads afterwards.

## What it cannot show

- Whether Terra's words steer play: until a gate opens, the words move the body only through the step-1 hint point.
- Generalisation: one arm per condition, one seed; the bodies within an arm share a notebook and a head.

## Relaunch after R068 and R069

- R068 (Q3-body-learn, 6 minutes): the verdict contrast's weights and fades counted as arrivals; fixed before Q3-body-learn2.
- R069 (Q3-body-learn2, 64 minutes): the reach and did-line heads memorized which candidate ran in each training decision without
  using their goal (reach loss 1.27 on seen decisions, 5.14 held-out, chance 2.77; the shuffled-goal copy the same).
- Now: the reach head scores a chunk by the dot product of its features with the goal's embedding centred over the batch, and the
  verdict and did-line head likewise with the words' embedding centred over the batch, so no per-candidate term survives without
  the goal or the words (averaged over goals, every candidate scores 0); each head draws at most 2 uses per row of its pool; dropout
  0.2 and weight decay 1e-2 on every head (C, R, Q, D).
- Every 15-min check row holds a held-out loss for C, R, D and Q beside its chance (ln 16 for R and D, the base-rate cross-entropy
  for Q, a constant predictor for C). A head whose held-out loss is above chance + 0.02 at two consecutive checks is a broken
  instrument and stops the run.
- Codex: the whole D025 effort stays inside the owner's 30 points from the first launch's meter of 6, so this run stops itself at
  the absolute meter 36 (BODY_CAP).
- 30 tests pass; each injected bug class fails a test (a goal-ignoring reach head, an uncentred dot product, a words-ignoring
  verdict head, an unenforced replay ratio, and the earlier ones).
- R070 (Q3-body-learn3, 2 minutes): the training thread died on its first probe (a one-row slice that numpy did not copy); fixed
  with a one-row test, and a dead training thread now writes a crash row and stops the run.
