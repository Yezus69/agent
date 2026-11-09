---
id: O75-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: If the learner paid the precursor sense (O74-learn) learned to go where its own stars came from, its frozen weights - played with no sense, no reward and no learning - spend more course time in the Chain Chomp's area and pound the post more per course body-h than the frozen weights of its twin paid the shuffled sense, on new seeds
falsifier: an instrument failure (a crash, a learned net.pt that does not load, ms per tick above 120), or no difference - pooled over both seeds, the phi copies' post pounds per course body-h against the rand copies' have a 90 percent window-bootstrap CI that includes 1.0 and their share of course time within 1,000 units of the post (telemetry, evaluation only) is at most 1.25 times the rand copies'
primary: post pound landings per course body-h and share of course time within 1,000 and 300 units of the post, phi copies pooled vs rand copies pooled, whole runs (scripts/arm_compare.py); the merged network unchanged (base) beside them; releases, seconds from release to star and HUD stars per body-h as diagnostics
base_rate: course time within 1,000 units 13.5-15 percent, post pounds 0.8-1.0 per course body-h, releases 2-4 per 100 body-h
base_rate_source: R486
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  L=$(ls -d /home/yezus/agent/runs/lab/O74-learn/2* | tail -1)
  for r in phi_a rand_a phi_b rand_b; do test -f $L/$r/net.pt || { echo "missing $L/$r/net.pt"; exit 1; }; done
  F="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --star-window 12000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/phi_a --device cuda:0 --gpus 0 --seed 7431 --archive 1 $F --ckpt $L/phi_a/net.pt > $LAB_RUN/phi_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_a --device cuda:0 --gpus 0 --seed 7431 --archive 1 $F --ckpt $L/rand_a/net.pt > $LAB_RUN/rand_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base --device cuda:1 --gpus 1 --seed 7431 $F --ckpt $B/net.pt > $LAB_RUN/base.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/phi_b --device cuda:2 --gpus 2 --seed 7432 $F --ckpt $L/phi_b/net.pt > $LAB_RUN/phi_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_b --device cuda:2 --gpus 2 --seed 7432 $F --ckpt $L/rand_b/net.pt > $LAB_RUN/rand_b.log 2>&1 &
  wait
  for r in phi_a rand_a base phi_b rand_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_phi_a.json $LAB_RUN/post_read_phi_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_rand_b.json > $LAB_RUN/compare.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_phi_a.json $LAB_RUN/post_read_phi_b.json --b $LAB_RUN/post_read_base.json > $LAB_RUN/compare_base.json 2>&1
---
11-09 night, 0 Codex, no teacher, judge or LLM. The frozen read of O74-learn's four learners: weights only (H7 spirit: what
was learned must play without the reward that taught it), new seeds 7431/7432, each phi copy paired with its rand twin on one
GPU so their speeds match; the merged network unchanged (base, the 4090 alone) as the frozen reference.
