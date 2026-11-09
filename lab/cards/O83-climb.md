---
id: O83-climb
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Steered by the rarity of where it is - its standardized trunk state, which tells places apart across lives at AUC 0.92 (R505) - the frozen agent's practice engine goes back to the least-visited reachable ground and practises there, so bodies cover more ground, more lives climb above 1,600 after landing and bodies come closer to the summit than with the usual progress-ranked engine or with that rarity yoked to another body
falsifier: an instrument failure (a crash, ms per tick above 150, novelty rows constant or memory not growing, a frontier with no goals, any lost reset), or no effect - state at most the larger of base and yoke on lives peaking above 1,600 after landing AND on closest 3-D approach to the summit AND on 200-unit course cells visited (telemetry, evaluation only)
primary: lives whose highest point after landing is above 1,600 (and 2,000); closest approach to the summit (3,702, 4,193, -3,956); course cells visited and their curve (scripts/climb_read.py); HUD stars as the exam
base_rate: O80 at 30 minutes, 14 course body-h per arm - no life above 1,600 in any arm; closest approach 3,855 (base) and 5,584 (view rarity), cells 1,539-1,577
base_rate_source: R500
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only (first window at 15 live minutes); the planned end at 110 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  F="--frozen 1 --envs 32 --minutes 110 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --lost-s 1000000 --seed 9321 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/state --device cuda:0 --gpus 0 $F --novelty-progress 1 --novelty-space state > $LAB_RUN/state.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base --device cuda:1 --gpus 1 $F > $LAB_RUN/base.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/yoke --device cuda:2 --gpus 2 $F --novelty-progress 1 --novelty-space state --novelty-yoke 1 > $LAB_RUN/yoke.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/state $LAB_RUN/base $LAB_RUN/yoke > $LAB_RUN/climb.json 2>&1
  for r in state base yoke; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 day, owner override D061 (target: Big Bob-omb on the Summit), 0 Codex, no teacher, judge or LLM. O80 steered the same
engine by rarity of the whole-frame view and, by minute 30, moved no body toward the mountain - views alias places (R193).
R505 found that the trunk state itself separates near from far ground across lives at AUC 0.92, so this run measures rarity
there (O82-trace checks the plumbing). Rarity only chooses where bodies go and practise; the policy is frozen and nothing pays
for rarity. The yoked arm runs the same engine on another body's rarity. Lock-step on all three GPUs.
