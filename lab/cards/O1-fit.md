---
id: O1-fit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: One network (frozen DINOv3 tokens, a conv encoder, a causal transformer over 25.6 s of frames, pads and senses, a 0.3-s chunk dynamics trained by unrolling against what really followed, and heads for pay, value, death, pain, senses and choice), fitted for 75 minutes on the agent's own L8 and L9 replays, predicts the consequences of the pads it actually played on held-out bodies better than the 10-24 JEPA world model (executed vs shuffled AUC 0.843, 0.772 and 0.607 at 1, 2 and 5 s), and the 121M-parameter size predicts them better than the 28M size.
falsifier: On held-out bodies 28-31 of both replays the M network's executed-vs-shuffled AUC does not exceed 0.843 at 0.9 s, 0.772 at 2.1 s and 0.607 at 5.1 s, or M does not beat S at two of the three horizons.
primary: held-out executed-vs-shuffled pad AUC at 0.9, 2.1 and 5.1 s (M vs S vs the 10-24 JEPA); beside it prediction error against persistence, death AUC within 3 s, value correlation with returns, and agreement with L9's choices
effect: JEPA 0.843 / 0.772 / 0.607 -> above all three
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (a crash, NaN, a teacher pass that fails); the planned read is the eval after 75 minutes of fitting
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  C=/home/yezus/agent/runs/core/replays
  ~/venvs/gpu/bin/python scripts/one.py teacher --ckpt /home/yezus/agent/runs/core/baselines/l9_habit.pt --replay $C/L9.npz --out $LAB_RUN/pp_L9.npy --device cuda:0 > $LAB_RUN/teacher_L9.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one.py teacher --ckpt /home/yezus/agent/runs/core/baselines/l9_habit.pt --replay $C/L8.npz --out $LAB_RUN/pp_L8.npy --device cuda:1 > $LAB_RUN/teacher_L8.log 2>&1 &
  wait
  R="--replays $C/L9.npz $C/L8.npz --pp $LAB_RUN/pp_L9.npy $LAB_RUN/pp_L8.npy"
  ~/venvs/gpu/bin/python scripts/one.py fit --run $LAB_RUN/M $R --size M --minutes 75 --device cuda:0 > $LAB_RUN/fit_M.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one.py fit --run $LAB_RUN/S $R --size S --minutes 75 --device cuda:1 > $LAB_RUN/fit_S.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/one.py eval --ckpt $LAB_RUN/M/net.pt --out $LAB_RUN/eval_M.json $R --device cuda:0 > $LAB_RUN/eval_M.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one.py eval --ckpt $LAB_RUN/S/net.pt --out $LAB_RUN/eval_S.json $R --device cuda:1 > $LAB_RUN/eval_S.log 2>&1 &
  wait
---

Session 1 of 11-02, the owner's v2 direction (lab/proposals/2026-11-02-one.md): scale, search, a long horizon, everything learning
together. This card fits the new network on the agent's own stored play before it ever acts: it learns the world model and its
heads, and copies L9's choices (the teacher pass reads L9's own choice distribution on every row, with its own memory). Bodies
28-31 are held out. The 10-24 JEPA numbers are R010 (FAILED.md: it planned toward a latent goal distance and steering was null).
The M network's net.pt is the starting point of the live system if the gates pass.
