---
id: O4-fit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Fitted for 100 minutes (about 48k updates, the 2-hour instrument limit) on the agent's own replays (L8, L9, O3-run's two live rings with their own judged, lit, rating and choice rows, and its reserve of important lives), the 122M network predicts the consequences of the agent's own pads on held-out play (R356's learn ring, unseen by both) better than the 28M network that learned live for 4 hours in O3-run, with a value at least as good.
falsifier: M's executed-vs-shuffled AUC at 2.1 or 5.1 s on R356's ring is below O3-run's final S network's, or its value correlation is more than 0.02 below.
primary: executed-vs-shuffled AUC at 0.9 / 2.1 / 5.1 s, prediction vs persistence, value correlation, KL to the stored choices and death AUC on R356's learn ring, M against O3-run's final learn network; M's updates per second
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned read is the two evals
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R3=/home/yezus/agent/runs/lab/O3-run/20261102-160902
  RP=/home/yezus/agent/runs/core/replays
  PP=/home/yezus/agent/runs/core/o1
  H=/home/yezus/agent/runs/lab/O2-trace/20261102-154437/learn/learner_replay.npz
  until [ -f $R3/learn/learner_replay.npz ] && [ -f $R3/control/learner_replay.npz ] && [ -f $R3/learn/reserve.npz ]; do sleep 30; done
  sleep 120
  ~/venvs/gpu/bin/python scripts/one.py fit --run $LAB_RUN/M --size M --minutes 100 --device cuda:0 --replays $RP/L8.npz $RP/L9.npz $R3/learn/learner_replay.npz $R3/control/learner_replay.npz $R3/learn/reserve.npz --pp $PP/pp_L8.npy $PP/pp_L9.npy - - - --held 32 > $LAB_RUN/fit_M.log 2>&1
  ~/venvs/gpu/bin/python scripts/one.py eval --ckpt $LAB_RUN/M/net.pt --out $LAB_RUN/eval_M.json --replays $H --pp - --held 0 --device cuda:0 > $LAB_RUN/eval_M.log 2>&1
  ~/venvs/gpu/bin/python scripts/one.py eval --ckpt $R3/learn/net.pt --out $LAB_RUN/eval_S.json --replays $H --pp - --held 0 --device cuda:0 > $LAB_RUN/eval_S.log 2>&1
---

Session 2 of 11-02. The owner: "we need to scale (scaling laws are real)"; the live learner is replay-ratio-bound at 4.1 updates/s
while S fits at 11.6/s, so a 4090 is a third used. R349: at 75 minutes M (36k updates) lost to S (52k) on every gate, still
improving. M replaces S as the start of the complete system's long run only if it passes here and in a frozen read.
