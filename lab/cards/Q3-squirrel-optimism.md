---
id: Q3-squirrel-optimism
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Ranking the search's imagined end states by the 90th percentile of the agent's own remembered returns from similar states (an outcome head trained only on real returns, the best that has followed from here) steers frozen bodies from power-on to the castle door and inside reliably more often than the shuffled-outcome twins with the identical search, at every checkpoint read, where ranking by the critic's mean did so at 2000 updates (R161) but not at 4000.
falsifier: On Q3-squirrel-exact's 8000-update lineages continued for 2000 updates with the outcome head, frozen lock-step reads with search from power-on (32 bodies x 3 game-minutes per checkpoint, seed 9001, evaluator telemetry only) reach the door stage in at most 4 more of 64 learner bodies than of 64 twin bodies, or the castle before a first death in no more.
primary: Door stage and castle before the first death, bodies of 64 per arm (two lineages x 32), search ranked by the 90th percentile; beside it the same checkpoints with search ranked by the critic mean, water share, deaths, sheets; held-out surgery of the outcome head's 90th percentile by lag before arrivals.
base_rate_source: R161
base_rate: 0
effect: R161 2000 updates door 11/32 vs 1/32 (mean ranking); Q3-squirrel-search4k 4000 updates door 1/32 vs 2/32.
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 0.75
stop: The cap; earlier for a crash or NaN losses.
arms:
  - name: learn
    what: Q3-squirrel-exact learn and learn2 (seeds 41, 42) at 8000 updates, 2000 more offline updates with the outcome head (cuda:0), then read with search ranked by the outcome head's 90th percentile and by the critic mean
  - name: control
    what: Q3-squirrel-exact twin and twin2 continued the same way (cuda:1); their returns are pooled, so their outcome heads learn noise
  - name: frozen
    baseline: squirrel_imitate_s
    what: read in Q3-squirrel-exact (actor alone) in the same protocol
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  X=/home/yezus/agent/runs/lab/Q3-squirrel-exact/20261028-062430
  A="--offline 2000 --old 0.5 --focus 0.25 --surgery-every 1000 --keep 1 --batch 16 --labels $L --kappa 0.01 --resume 0"
  for k in learn learn2; do s=41; [ $k = learn2 ] && s=42; ~/venvs/gpu/bin/python scripts/squirrel.py --run ../$k $A --ckpt $X/$k/parent.pt --seed $s --device cuda:0 > ../$k.log 2>&1 & done
  for k in twin twin2; do s=41; [ $k = twin2 ] && s=42; ~/venvs/gpu/bin/python scripts/squirrel.py --run ../$k $A --ckpt $X/$k/parent.pt --seed $s --shuffle 1 --device cuda:1 > ../$k.log 2>&1 & done
  wait
  W="--envs 32 --minutes 3 --seed 9001 --plan 32"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../q90_learn --ref learn=../learn/parent.pt,learn2=../learn2/parent.pt $W --plan-q 0.9 --device cuda:0 --gpus 0 > ../q90_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../q90_twin --ref twin=../twin/parent.pt,twin2=../twin2/parent.pt $W --plan-q 0.9 --device cuda:1 --gpus 1 > ../q90_twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../mean_all --ref learn=../learn/parent.pt,learn2=../learn2/parent.pt,twin=../twin/parent.pt,twin2=../twin2/parent.pt $W --plan-q 0 --device cuda:2 --gpus 2 > ../mean_all.log 2>&1 &
  wait
---

**Why.** R161: search on the learner's critic mean reached the door 11/32 vs twins 1/32 at 2000 updates; at 4000 updates the
same search gave 1/32 vs 2/32. The critic's held-out value 30 s before arrivals sits only 0.05-0.17 above its value on random
ticks and drifts between checkpoints: from most grounds states the stored controllers wandered, so the mean return is diluted
almost flat. The outcome head (couch/agent/squirrel.py `outcome`) learns the distribution of real returns only (two-hot, no
bootstrapping, no imagination), and the search ranks end states by its 90th percentile: the best that has actually followed from
similar states. Offline check on learn u6000 after 600 updates: 90th percentile 0.42 at 15 s and 0.24 at 30 s before held-out
arrivals vs 0.055 on random ticks (mean critic 0.22, 0.17 vs 0.077). The twins' outcome heads learn pooled returns.

Reads are 32 bodies per checkpoint (two lineages per arm, 64 bodies), run on all three GPUs after training (no timing claim:
lock-step instrument reads).
