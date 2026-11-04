---
id: O8-fit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The rebuilt world model (consistency with the trunk's own next states as its main loss, the presses entering every dynamics block, an inverse-dynamics head on the frame encoder, two dynamics heads) fitted for 60 minutes on the agent's own recorded play (O5-trace3, O6-trace2, O7-trace) predicts 0.3 s ahead better than "nothing changes" and tells the executed presses from their opposites, while the new heads (Terra's places, damage from the sensed health, death within 6 s, progress and policy on imagined states) learn
falsifier: On held-out bodies 28-31 of O7-trace's replay, the imagined latent 0.3 s ahead is not closer to the real one than the present latent is (latent_vs_persistence at 0.3 s at or above 1.0), or flipping A, B and Z is not told from the executed presses at 0.3 s (button-edit AUC below 0.6), or the fit hits 50 non-finite updates in a row, or a crash
primary: instrument checks - latent_vs_persistence and button-edit AUC at 0.3, 0.9, 2.1 and 5.1 s on held-out bodies, executed-vs-shuffled AUC, decoded prediction vs persistence, death AUC, value correlation, KL to the stored planner targets, the fit's per-loss values (consistency, inverse dynamics, place, imagination) by minute
max_hours: 2
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned read is the held-out evaluation after 60 minutes of fitting
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  B=/home/yezus/agent/runs/core
  O5=/home/yezus/agent/runs/lab/O5-trace3/20261103-003945/learn
  O6=/home/yezus/agent/runs/lab/O6-trace2/20261103-061201/learn
  O7=/home/yezus/agent/runs/lab/O7-trace/20261103-071659/learn
  ~/venvs/gpu/bin/python scripts/one.py fit --run $LAB_RUN/fit --init $O7/net.pt --replays $O5/learner_replay.npz $O6/learner_replay.npz $O7/learner_replay.npz --pp - - - --pl $B/places/pl_0.npy $B/places/pl_1.npy $B/places/pl_2.npy --minutes 60 --device cuda:1 --lr 2e-4 --warm 500 --kl 0.5 --keep-min 20 > $LAB_RUN/fit.log 2>&1
  ~/venvs/gpu/bin/python scripts/one.py eval --ckpt $LAB_RUN/fit/net.pt --replays $O7/learner_replay.npz --pp - --out $LAB_RUN/eval_fit.json --device cuda:1 --batches 16 --horizons 1,3,7,17 > $LAB_RUN/eval.log 2>&1
---

11-03, the owner's "Build it all": one complete build of every fix the 11-03 audit found (runs/lab/audit-2026-11-03). This card
fits the rebuilt world model and the new heads on the agent's own recorded play, so the live trace starts from a model that already
knows the physics it has seen, instead of a fresh dynamics model. Place labels come from Terra's own canonical places for the place
names it gave in those runs' reviews (scripts/places.py, runs/core/places). Telemetry is not used.
