---
id: O56-three
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The closed-form actor-critic's statistics are sums, so experience gathered by several learners from the same start adds exactly (scripts/merge_write.py, test in couch/tests/test_one.py). R473 found its copy frozen after three hours (174 body-h) of its own HUD pays, no teacher, collects 26 percent more coins than the start network. If more own experience keeps paying, three learners continuing the four-hour statistics for an hour each (about 174 more body-h, merged to about 380) give a frozen copy that collects more coins than the start network and at least as many as the three-hour copy
falsifier: over the read hour the merged copy collects coins per body-h at most 10 percent above the start network at seed 9604; or an instrument failure (a crash, a learner not solving from its first window, the merge failing, ms per tick above 120)
primary: coins per body-h over the read hour (the agent's own HUD reads), the merged frozen copy against the start network, seed 9604, lock-step, 32 bodies each, each alone on a 4090. Beside it the merged copy against the three-hour copy (the learning curve), the shuffled learner's three-hour copy, deaths, pound landings on the post and lives with 3 pounds (telemetry for evaluation only), stars, the three learners' own coin rates
max_hours: 2.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned ends at 60 live minutes for the learners and for the read
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  B=/home/yezus/agent/runs/lab/O55-coins-read/20261108-002710/solve
  H3=/home/yezus/agent/runs/lab/O54-hour3/20261107-232414
  L="--frozen 1 --envs 32 --minutes 60 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt"
  for k in 1 2 3; do ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn$k --device cuda:$((k-1)) --gpus $((k-1)) --seed 960$k $L > $LAB_RUN/learn$k.log 2>&1 & sleep 20; done
  wait
  ~/venvs/gpu/bin/python scripts/merge_write.py $LAB_RUN/merged $B/writer.pt $LAB_RUN/learn1,$LAB_RUN/learn2,$LAB_RUN/learn3 --device cuda:0 --write 1000 > $LAB_RUN/merge.log 2>&1
  F="--frozen 1 --envs 32 --minutes 60 --seed 9604 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/merged_read --device cuda:0 --gpus 0 $F --ckpt $LAB_RUN/merged/net.pt > $LAB_RUN/merged_read.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --device cuda:1 --gpus 1 $F --ckpt $S > $LAB_RUN/frozen.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/hour3 --device cuda:2 --gpus 2 $F --ckpt $H3/solve/net.pt > $LAB_RUN/hour3.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled3 --device cuda:2 --gpus 2 $F --ckpt $H3/shuffled/net.pt > $LAB_RUN/shuffled3.log 2>&1 &
  wait
  for r in learn1 learn2 learn3 merged_read frozen hour3 shuffled3; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08 night, 0 Codex, no teacher (the owner, 11-07). The base is O55's continuing learner (four hours, about 208 body-h). The
merge adds each learner's change since that base; the merged solve has no recent states to cap it (the cap was not binding:
logit change 0.49-0.59 against 1.0). Merging one learner reproduces its own fast layer to 1e-8 (checked on O55's learner).
