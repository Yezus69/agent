---
id: O73-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The precursor pay path works in the live loop - each lit body's trunk state gives a precursor value, its discounted rise inside a life reaches the closed-form learner as a counter pay, the learner re-solves every 100 ticks from R474's merged statistics, and its fast layer and choices change
falsifier: a crash; no precursor rows in log.jsonl; writer pay that does not grow, no solves, or a fast-layer norm and logit change that stay at the start values; a precursor value outside 0-1 or constant across bodies; ms per tick above 200 beside the chain
primary: plumbing only (log.jsonl precursor and write rows); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.85
stop: the planned end at 6 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v0_trace/precursor.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prec --device cuda:2 --gpus 2 --seed 7401 --frozen 1 --envs 8 --minutes 6 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --precursor $P --precursor-pay 5 --star-window 12000 > $LAB_RUN/prec.log 2>&1
  grep -c Traceback $LAB_RUN/prec.log
  ~/venvs/gpu/bin/python -c "import json,sys; [print({k: r.get(k) for k in ('t', 'precursor', 'write')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/prec/log.jsonl
---
11-08 night, 0 Codex, no teacher, judge or LLM. The trace before any precursor learning card: the exact learner flags with a
provisional precursor fit on O68's first star window alone (in-sample, so its values mean nothing about stars; this card checks
the path, not the sense). 8 bodies on the PRO 5000 beside O68's two processes there, 6 minutes.
