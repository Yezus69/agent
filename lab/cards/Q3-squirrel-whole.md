---
id: Q3-squirrel-whole
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: The complete squirrel loop - world model with an own-command loss, own-sense rewards (-1 sensed death, +1 sensed arrival in a scene new to the life), curiosity, hindsight goal-reaching through a learned reachability head, a goal memory seeded with the agent's own stored arrivals and pursued one scene deeper than each body's current life, and planning by search over 32 imagined futures per tick - learns within its first window to use its pads, to follow goals in imagination, to sense outcomes and to carry value back before them, while a twin whose reward targets are drawn from a pool independent of its batches does not.
falsifier: On held-out bodies at the last offline surgery (6000 updates), learn-S fails any of - own_command_acc at 8 ticks at least 0.4 (chance 0.2) and action_effect_kl at least 0.05; goal_following dist_end_goal at least 15 percent below dist_end_no_goal; death and arrival AUC at least 0.75 and each 0.10 above the twin's; value 5 ticks before arrivals above random and before deaths below random, the twin's gaps under half of learn's. Live, the first 15 minutes of learn-S must set goals that bodies reach (goals reached above 0) and write sensed events to their replay rows. Failures are named by link; live rates are diagnostics.
primary: Surgery reports on held-out stored bodies every 2000 offline updates and every 5 live minutes; per-minute live logs (sensed deaths, arrivals, paid arrivals, goals set/reached/timed out, life depth, plan gain, press rates); trace.json. Instrument only; it cannot pass a rung.
base_rate_source: R154
base_rate: 0
effect: Instrument thresholds above; no gameplay effect is claimed or sized.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 2
stop: The 2 h cap. Earlier for a crash, NaN losses, a constraint breach, or a first-window surgery with own_command_acc under 0.25 after 6000 updates (the pads still unused); those stop it with the failed link named.
arms:
  - name: learn
    what: squirrel S on cuda:0, seed 11, batch 16 x 64, half of each batch from stored own play (25 percent of those around a sensed event), 6000 warm-start updates, then 16 lock-step bodies rendering on GPU 2 at replay ratio 32, goals on, planning 32 x 10, explore 0.2
  - name: control
    what: the twin on cuda:1, identical except reward targets drawn from a pool of the last 131072 true reward values (independent of the batch) and imagined rewards permuted before the returns
  - name: capacity
    what: learn with the M model on cuda:2
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P="--offline 6000 --old 0.5 --focus 0.25 --surgery-every 2000 --batch 16 --ratio 32 --envs 16 --gpus 2 --minutes 85 --restart-every 30 --marks 1,2,4 --seed 11 --labels $L --plan 32 --goals 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $P --device cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $P --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn_m $P --size M --device cuda:2 > ../learn_m.log 2>&1 &
  wait
---

**Why.** R154 showed the outcome sense and credit learned in 10 minutes from own stored play, but the world model ignored the pads
(action_effect_kl 0.028): the stored pads were held in 2 s chunks, so the next frames are predictable from motion history alone.
The owner asked for the complete system, built before it runs, with surgery that tells within minutes whether it learns.

**What is added since R154.** (1) An own-command loss: from a remembered state, the world model's 8-tick future under the executed
pads must explain the actual future better than under four swapped pad sequences (cross-entropy over five), with a separate
action pathway into the recurrent state. (2) A reachability head trained on every pair of moments in replay (temporal distance
classes 0, 1, 2-3, ..., 32-63, other sequence). (3) Goal-conditioned actor and critic: half of the imagined starts are given a
state the same play reached 4-48 ticks later, and the imagined reward adds progress toward it (drop in predicted distance / 8).
(4) A goal memory of arrival states: up to 200 per depth from the stored own play (depth = how many new scenes that life had
entered) and every live paid arrival; each body pursues a remembered arrival one scene deeper than its own life so far, for at
most 60 s, and explores only past the end of its memory. (5) Planning by search: 32 actor-sampled futures of 10 ticks per body per
tick, scored by imagined reward, goal progress and the critic, the best first press taken (the actor's own sample on 20 percent).
(6) The twin's leak in R154 (within-batch shuffling kept event context, arrival AUC 0.86) is closed by drawing its targets from a
reward pool independent of the batch.

**Not in this build.** The thinker: the stored memories are tokens without images for it to look at, and it can only help once the
hands follow goals, which this card measures first. Signals, senses, prior art and constraints as in Q3-squirrel-sleep (R154);
no telemetry in the loop, no restores, no placement, no human data.
