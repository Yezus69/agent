---
id: O26-dream2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Consolidating the agent's own stored play into act values - a head over the move each decision actually pressed (the practice vocabulary), fitted on the real 5-s return that followed, on the start network's own state, nothing else changed - gives values that know which move pays in a state beyond what the state alone predicts, on a replay held out of the fit (O18-dense), and on its post-top states rank the moves that pound above pressing nothing; the read also shows, before any game compute, what the frozen agent would do differently with them
falsifier: held-out delta R2 of act values over a state-only model with a body-bootstrap 95 percent interval that includes 0; or on held-out post-top states the act values not ranking A+Z or A-then-Z above pressing nothing; a crash or non-finite fit
primary: held-out delta R2 and its interval; the surgery per state class (on the post top, beside it, elsewhere; telemetry for evaluation only) - realised return and 3-s pound and top rates of each executed move, the act values' ranking against them, the trigger rate, and the move mix practice would pick with vs without the act values
max_hours: 1
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read is dream.json
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  L=/home/yezus/agent/runs/lab
  ~/venvs/gpu/bin/python scripts/dream.py feat --out $LAB_RUN --ckpt $S --device cuda:0 --rings $L/O13-train/20261105-122530/learn $L/O16-1/20261105-203008/learn $L/O23-trace/20261106-125205/learn $L/O23-trace4/20261106-142246/learn > $LAB_RUN/feat0.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/dream.py feat --out $LAB_RUN --ckpt $S --device cuda:1 --rings $L/O16-2/20261105-221710/learn $L/O16-3/20261106-000442/learn $L/O16-4/20261106-004331/learn > $LAB_RUN/feat1.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/dream.py feat --out $LAB_RUN --ckpt $S --device cuda:2 --rings $L/O18-dense/20261106-042245/learn $L/O23-trace2/20261106-130929/learn $L/O23-trace3/20261106-132729/learn > $LAB_RUN/feat2.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/dream.py fit --out $LAB_RUN --ckpt $S --hold O18-dense --device cuda:0 > $LAB_RUN/fit.log 2>&1
---

11-06 evening. O26-dream (R442) kept every practice decision but only 2 percent of the rest, and on-top decisions are mostly
the policy's own, so the fit saw 27 on-top decisions in 25,000 held out and could not learn the decisive state. This keeps every
decision within 10 s of one of the same body's own practice decisions (the agent's own behaviour, not telemetry), capped at
200,000 per replay, plus 10,000 others. Same fit, gate and surgery; the frozen read runs only if the surgery predicts a change on
the post top.
