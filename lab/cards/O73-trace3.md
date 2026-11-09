---
id: O73-trace3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The planner's precursor term works in the live loop - every plan scores each of its 64 candidates' imagined rise of the precursor sense over the 3-s plan, the term has a spread across candidates that can be compared with the planner's own score spread, and the shuffled-coefficient control runs the same path
falsifier: a crash; plan_prec spread 0 in the precursor arm or above 0 in an arm without the term; ms per tick above 200 beside the chain
primary: plumbing and scale only (log.jsonl plan_prec against plan_spread and plan_m); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.85
stop: the planned end at 5 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v0_trace/precursor.pt
  L="--frozen 1 --envs 8 --minutes 5 --seed 7403 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plan --device cuda:2 --gpus 2 $L --precursor $P --precursor-pay 0 --precursor-plan 0.1 > $LAB_RUN/plan.log 2>&1 &
  sleep 15
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand --device cuda:2 --gpus 2 $L --precursor $P --precursor-pay 0 --precursor-plan 0.1 --precursor-rand 1 > $LAB_RUN/rand.log 2>&1 &
  wait
  grep -c Traceback $LAB_RUN/plan.log $LAB_RUN/rand.log
  for r in plan rand; do ~/venvs/gpu/bin/python -c "import json,sys; [print(sys.argv[2], {k: r.get(k) for k in ('plans', 'plan_spread', 'plan_m', 'plan_w_max', 'plan_prec', 'precursor')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/$r/log.jsonl $r; done
---
11-08 night, 0 Codex, no teacher, judge or LLM. Retrace after 6daed956: O73-trace2 found imagined states reading lower on the
sense than real ones (the death factor then favoured imagined deaths) and the shuffled control's term 3-4 times wider than the
plan arm's at the same weight. The term is now centred across each body's candidates and read in units of its own running
typical spread, weight 0.1 (about the planner's own spread, plan_m 0.07-0.13), with the same provisional sense (in-sample,
meaningless about stars). Pass: both arms' term spread near 0.1 once the scale settles, the plan arm's pick above zero (it
prefers futures where the sense rises more than its other candidates'), no crash. 8 bodies each on the PRO 5000, 5 minutes.
