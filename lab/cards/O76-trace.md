---
id: O76-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The precursor-as-progress swap works in the live loop - the frontier stores spots by the precursor sense, bodies pick goals among them and return, practice tries fire only where the sense is high, and with the lost rule off no body is reset
falsifier: a crash; precursor rows without progress true; the frontier holding no spots or giving no goals; any lost reset; ms per tick above 200 beside O74
primary: plumbing only (log.jsonl precursor, front and lost fields); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.8
stop: the planned end at 5 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v2/precursor.pt
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog --device cuda:2 --gpus 2 --seed 7405 --frozen 1 --envs 8 --minutes 5 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --precursor $P --precursor-pay 0 --precursor-progress 1 --lost-s 1000000 > $LAB_RUN/prog.log 2>&1
  grep -c Traceback $LAB_RUN/prog.log
  ~/venvs/gpu/bin/python -c "import json,sys; [print({k: r.get(k) for k in ('precursor', 'front', 'lost')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/prog/log.jsonl
  grep -c '"why": "lost"' $LAB_RUN/prog/events.jsonl
---
11-09 night, 0 Codex, no teacher, judge or LLM. The trace before O76: the agent's progress sense (net.prog) is flat inside
its own star lives (7.34 in the last minute vs 7.32 five or more minutes before, Spearman with nearness 0.13; high for 10
percent of other bodies' states too), while the own-star precursor rises 0.44 to 0.87 and is 0.14 at the 99th percentile
elsewhere. The swap points the practice engine's existing commute-and-practise machinery at where own stars came from.
8 bodies on the PRO 5000 beside O74, 5 minutes, frozen.
