---
id: O80-climb
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Steered by the rarity of its view across all bodies' past views (go back to the least-seen reachable spot, then practise there), the frozen agent's practice engine pushes bodies onto ground no life has reached - up Bob-omb Battlefield's mountain - so more lives climb above 1,600 after landing and bodies come closer to the summit than with the usual progress-ranked engine or with rarity yoked to another body
falsifier: an instrument failure (a crash, ms per tick above 150, novelty rows constant or memory not growing, a frontier with no goals, any lost reset), or no effect - nov at most the larger of base and yoke on lives peaking above 1,600 after landing AND on closest 3-D approach to the summit (telemetry, evaluation only)
primary: lives whose highest point after landing is above 1,600 (and 2,000), per arm; closest approach to the summit (3,702, 4,193, -3,956); course cells (200 units) visited and their curve over the run (scripts/climb_read.py); HUD stars as the exam
base_rate: lives peaking above 1,600 after landing 0 of 1,284 (start) and 1 of 1,889 (evolve_a) course lives; closest approach 4,343 and 3,874; cells 1,706 and 1,952
base_rate_source: R500
max_hours: 3.5
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only (first window at 15 live minutes); the planned end at 180 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  F="--frozen 1 --envs 32 --minutes 180 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --lost-s 1000000 --seed 9311 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/nov --device cuda:0 --gpus 0 $F --novelty-progress 1 > $LAB_RUN/nov.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base --device cuda:1 --gpus 1 $F > $LAB_RUN/base.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/yoke --device cuda:2 --gpus 2 $F --novelty-progress 1 --novelty-yoke 1 > $LAB_RUN/yoke.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/nov $LAB_RUN/base $LAB_RUN/yoke > $LAB_RUN/climb.json 2>&1
  for r in nov base yoke; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-09 day, 0 Codex, no teacher, judge or LLM; owner override D061 (target: Big Bob-omb on the Summit, stars the only
measure). The first link to the Summit star is reaching the mountain at all: in 204 course body-h of frozen play last night
(O72) no body was above 2,000 after landing and the closest approach to the summit was 3,874. Rarity of the view (1 minus the
mean cosine of the whole-frame embedding to its 16 nearest in a uniform reservoir of 65,536 past views of all bodies, scaled
0-10 by its running 1-99 percent range) replaces the progress sense in the practice engine (O79-trace checks the plumbing).
It steers only where bodies go and practise; the policy is frozen and nothing pays for rarity. The yoked arm runs the same
engine on another body's rarity, so a gain must come from each body steering by what it itself sees. The frontier archive
grows within the run, so the climb curve over the 180 minutes is the agent's own exploration memory at work. Lock-step on all
three GPUs (no real-time pads, so the PRO 5000 is fine).
