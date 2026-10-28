---
id: Q3-squirrel-search2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: With the search fixed so that it values imagined futures the way the agent's real outcomes were valued (latent states sampled as in training, 8 rollouts averaged per candidate, end states scored by the outcome head that learned only from real returns, plus 0.02 x the actor's log-probability of each candidate), frozen learner bodies from power-on reach the castle door and inside more often than the shuffled-outcome twins with the identical search.
falsifier: On Q3-squirrel-optimism's 10000-update checkpoints, frozen lock-step reads with the fixed search from power-on (32 bodies x 3 game-minutes per lineage, two lineages per arm, seed 9001, evaluator telemetry only) reach the door stage in at most 4 more of 64 learner bodies than of 64 twin bodies, or the castle before a first death in no more, under both rankings (outcome mean and its 90th percentile).
primary: Door stage and castle before the first death, bodies of 64 per arm under each ranking; deaths, water share, camera and button press rates (logged every 15 s), sheets.
base_rate_source: R163
base_rate: 0
effect: R163 (same checkpoints, broken search ranked by the inflated critic mean) learners castle 3/64 door 3/64 deaths 12, twins castle 0/64 door 2/64.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 0.6
stop: The cap; earlier for a crash.
arms:
  - name: learn
    what: Q3-squirrel-optimism learn and learn2 at 10000 updates, read with the fixed search ranked by the outcome head's mean and by its 90th percentile
  - name: control
    what: Q3-squirrel-optimism twin and twin2 with the identical searches (pooled returns, outcome-blind replay focus)
  - name: frozen
    baseline: squirrel_imitate_s
    what: read in Q3-squirrel-exact (actor alone) in the same protocol
command: |
  set -e
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  W="--envs 32 --minutes 3 --seed 9001 --plan 32 --kappa 0"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../mean_learn --ref learn=$O/learn/parent.pt,learn2=$O/learn2/parent.pt $W --plan-q 0 --device cuda:0 --gpus 0 > ../mean_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../mean_twin --ref twin=$O/twin/parent.pt,twin2=$O/twin2/parent.pt $W --plan-q 0 --device cuda:1 --gpus 1 > ../mean_twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../q90_all --ref learn=$O/learn/parent.pt,twin=$O/twin/parent.pt,learn2=$O/learn2/parent.pt,twin2=$O/twin2/parent.pt $W --plan-q 0.9 --device cuda:2 --gpus 2 > ../q90_all.log 2>&1 &
  wait
---

**Why (R164, measured offline before this card).** The search of R161/R163 stepped the latent through the prior's most likely
class, a state the critic never trains on: the critic read 0.17 on real states, 1.9 after one imagined step and about 4 after
ten, while the reward head stayed near 0, so the search maximised critic artefacts (live, the learner pressed the first-person
camera on 18 percent of ticks). With sampled latents the critic is still inflated on imagined states (3.8 vs 0.18): it learns
them only from its own bootstrapped returns. The outcome head, trained only on real returns, reads 0.022-0.026 on imagined states
vs 0.021 on real ones. Fixed search on held-out stored states (learn, 10000 updates): two independent 8-rollout evaluations rank
the 32 candidates with correlation 0.56 (old planner 0.07); camera presses picked 3.4 percent vs the actor's own 5.7; the picked
stick differs from the actor's in 57 percent of states.
