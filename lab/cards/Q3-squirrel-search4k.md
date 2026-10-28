---
id: Q3-squirrel-search4k
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: After R161 (2000 updates, door 11/32 vs twins 1/32), with 2000 more offline updates the same search on the 4000-update checkpoints keeps the separation; planning by search with the learned world model turns the learner's 60 s value ramp into steering - holding each of 32 actor-proposed presses for 1 s in imagination (most likely next state each tick, no sampling) and taking the one whose end state the critic values most brings frozen bodies from power-on to the castle door and inside more often than the same weights acting from the actor alone, while the shuffled-outcome twin, whose critic is flat, gains nothing from the same search.
falsifier: On Q3-squirrel-exact's 4000-update checkpoints (both lineages), frozen lock-step reads from power-on (16 bodies x 3 game-minutes, seed 9001, evaluator telemetry only) with search reach the door stage or the castle before a first death in no more learner bodies than the same checkpoints' actor-alone reads (learn 2 + learn2 0 at the door, 0 + 0 in the castle), or the twins gain as much.
primary: Door stage and castle before the first death, bodies of 16 per checkpoint, search vs actor-alone on identical weights; water share of grounds ticks; contact sheets.
base_rate_source: R159
base_rate: 0
effect: Actor-alone reads of the same checkpoints in Q3-squirrel-exact (watch.jsonl, u2000).
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 0.25
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: Q3-squirrel-exact learn and learn2 at 2000 updates, acting by search (plan 32, hold 10 ticks, critic value at the end)
  - name: control
    what: Q3-squirrel-exact twin and twin2 at 2000 updates with the same search (their critics are flat)
  - name: frozen
    baseline: squirrel_imitate_s
    what: actor-alone reads of every checkpoint in Q3-squirrel-exact
command: |
  set -e
  X=/home/yezus/agent/runs/lab/Q3-squirrel-exact/20261028-062430
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref learn=$X/learn/ckpt_u4000.pt,twin=$X/twin/ckpt_u4000.pt,learn2=$X/learn2/ckpt_u4000.pt,twin2=$X/twin2/ckpt_u4000.pt --envs 16 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 32 > ../watch.log 2>&1
---

**Why.** In Q3-squirrel-exact the critic learned a value ramp out to 60 s before held-out arrivals (0.09 at 30 s vs 0.04 on
random ticks at 2000 updates; the twin flat), but the actor alone plays like its stored controllers: self-imitation weights are
normalised by the spread of advantages near events, so the small, consistent gains far from the door barely change it. The old
planner ranked candidates by one sampled rollout each (R160: agreement 0.07 with a 16-rollout mean). The search here is
deterministic: each candidate press is held for 10 ticks, the latent steps through the prior's most likely class, and candidates
are ranked by summed predicted reward plus the critic's value at the end minus 0.01 x ensemble disagreement. The twin is the
control for the search itself.
