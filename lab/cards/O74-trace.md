---
id: O74-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The precursor reward path works in the live loop - each lit tick the learner is paid 0.003 times the precursor sense standardised by its running mean and spread over lit bodies, the pay reaches the closed-form learner (continuing R474's merged statistics), it re-solves every 100 ticks and its choices change; the shuffled-coefficient control runs the same path
falsifier: a crash; writer pay that stays at zero or drifts far from zero mean; no solves; logit change that stays at its start value; ms per tick above 200 beside O73
primary: plumbing only (log.jsonl precursor and write rows); no gameplay claim
max_hours: 0.3
codex_budget_pct: 0
p_success: 0.85
stop: the planned end at 5 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v1/precursor.pt
  L="--frozen 1 --envs 8 --minutes 5 --seed 7404 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --precursor $P --precursor-pay 0 --precursor-reward 0.003"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/phi --device cuda:2 --gpus 2 $L > $LAB_RUN/phi.log 2>&1 &
  sleep 15
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand --device cuda:2 --gpus 2 $L --precursor-rand 1 > $LAB_RUN/rand.log 2>&1 &
  wait
  grep -c Traceback $LAB_RUN/phi.log $LAB_RUN/rand.log
  for r in phi rand; do ~/venvs/gpu/bin/python -c "import json,sys; [print(sys.argv[2], {k: r.get(k) for k in ('precursor', 'write')}) for r in map(json.loads, open(sys.argv[1]))]" $LAB_RUN/$r/log.jsonl $r; done
---
11-09 night, 0 Codex, no teacher, judge or LLM. Why: O73's interim numbers (planning only) showed the planner term does not
move bodies toward the Chomp area (near-post share 1.09x the shuffled control): the sense is high in the Chomp area and almost
flat elsewhere, so a 3-s imagined step far away sees no rise. Paid as a per-tick reward, the sense lets the learner's 33-s
critic spread its value over the approach, and the actor can learn presses that imagination ignores. Centred so death stays
neutral (with a cost, the learner avoided the Chomp, R466/R467). 8 bodies each on the PRO 5000 beside O73, 5 minutes.
