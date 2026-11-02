---
id: O4-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: On one network (O3-run's final learn checkpoint), search on the agent's own scale with every body planning (v3, lab/proposals/2026-11-02-one-v3.md) plays better from power-on than the policy alone, and at least as well as the old fixed-floor search that O3-run's own watch reads on the same checkpoint and seed; 7.5 s of imagination plays at least as well as 3 s.
falsifier: The new search reaches the frontier or the castle before a first death in no more bodies than the policy alone on the same checkpoint and seed; or a read fails.
primary: bodies reaching the frontier (within 300 u of the post or above y 1,600) and castle before a first death, per read (48 bodies x 6 game-minutes, seed 9001) - new search 3 s, new search 7.5 s, policy alone; beside them deaths, within 150 u, stake-top episodes, pounds, plan w_max and typical spread; O3-run's watch_s9001 read of the same checkpoint with the old search
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned read is the three scores
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R3=/home/yezus/agent/runs/lab/O3-run/20261102-160902
  until [ -f $R3/learn/net.pt ] && [ -f $R3/control/net.pt ]; do sleep 30; done
  CK=$R3/learn/net.pt
  W="--envs 48 --minutes 6 --device cuda:1 --gpus 1 --stick 0.75 --reader /home/yezus/agent/runs/core/senses/reader.pt --seed 9001"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --ref "search3=$CK" --extra "--plan all --horizon 10" --out $LAB_RUN/search3 --delay 240 > $LAB_RUN/search3.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --ref "search75=$CK" --extra "--plan all --horizon 25" --out $LAB_RUN/search75 > $LAB_RUN/search75.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py $W --driver one.py --ref "policy=$CK" --extra "--plan off" --out $LAB_RUN/policy > $LAB_RUN/policy.log 2>&1
  for d in search3 search75 policy; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/$d --out $LAB_RUN/$d/grow_read.json > /dev/null 2>&1; done
---

Session 2 of 11-02 (the independent review). The gameplay gate for v3's search: the same network read three ways on one 4090
while O3-run's own frozen reads use the PRO 5000. Selection rule measured offline on R356 (lab/proposals/2026-11-02-one-v3.md):
typical states move 0.09 nats from the policy, pre-death 3.35, pre-pay 4.1 (old floor: 0.002 / 0.22 / 1.0).
