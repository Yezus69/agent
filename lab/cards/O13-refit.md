---
id: O13-refit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: v12's credit changes reach the agent's own progress sense and imagination when the live learner continues last night's final network on last night's own stored play - with the step rank and event-focused imagination the progress sense rises across verified steps and imagination prefers the press that made the step, more than the same continuation without them (the control), from identical data, weights and seed
falsifier: Read by one_surgery.py (steps read) on each arm against O11-6's net.pt - a crash, NaN or skipped updates; fewer than 5,000 updates per arm; the v12 arm's progress rise across verified steps not above the control's by 0.3 or more; the control arm's step read moving by more than 0.3 from O11-6's (the continuation itself, not v12, would then be the cause)
primary: progress rise across verified steps (3 s window) and the share of steps whose imagined executed press beats standing still, v12 vs control (one_surgery steps_end); beside them the step loss and pairs in learn.jsonl and every other loss term, the surgery's pulls and head reads
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is the two surgeries after 40 minutes of updates per arm
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  TR=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn
  C="--ckpt $TR/net.pt --resume-from $TR --minutes 40 --ratio 0 --seed 701 --keep-min 20"
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/v12 $C --learn-device cuda:0 --step-w 1 --event-starts 1 > $LAB_RUN/v12.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/control $C --learn-device cuda:1 --step-w 0 --event-starts 0 > $LAB_RUN/control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/v12 --start $TR/net.pt --replay $TR/learner_replay.npz --device cuda:0 --out $LAB_RUN/surgery_v12.json > $LAB_RUN/surgery_v12.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/control --start $TR/net.pt --replay $TR/learner_replay.npz --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
---

11-05 midday, after R407/R408. The diagnosis: credit for last night's successes landed in Terra-dependent places and memorised
moments, not in the agent's own progress sense or imagination. v12 (e28479f1) ranks the progress sense by Terra-verified steps and
starts half the imagined roll-outs before events. This card isolates that change: the same learner, the same stored play (replay,
reserve with kept lives, vault with step windows), the same starting weights and seed; only the two loss settings differ. No game,
no Codex. The behaviour read is the next card (O13-frozen): both networks frozen, no LLM, real time, new saves, with own pay on.
Baseline steps read of the night's networks on O11-6's 10 verified steps: progress rise start -0.13, mid +0.01, final +0.78; share
of steps where imagination prefers the executed press 0.4 / 0.6 / 0.8 (in sample for final).
