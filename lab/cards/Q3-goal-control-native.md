---
id: Q3-goal-control-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The retained pointer lifetime can propose and execute independent alternative goals, align its own objective-advancement observations to complete goal attempts, fit the goal selector, and resume without losing its prior state.
falsifier: No alternative supply, no admitted own outcomes, no changed goal choices, crossed attempt images, frozen old weights change, loss of replay/notebook/save, or a 10Hz controller failure.
primary: Two continuing eight-body four-minute real-time legs; goal supply and choice/update/continuation integrity; gameplay is diagnostic only.
base_rate_source: R134
p_success: 0.55
codex_budget_pct: 2
max_hours: 0.4
stop: Eight game minutes, broken instrument, constraint breach, or absolute Codex meter80. No stopping for poor gameplay.
command: |
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  LIFE=/home/yezus/agent/runs/lab/Q3-point-learn/20261027-043820/learn
  mkdir -p ../sealed
  cp "$LIFE/learner.pt" ../sealed/parent.pt
  cp -a "$LIFE/notebook" ../sealed/notebook
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  CAP=$(~/venvs/gpu/bin/python -c "from couch.agent.s2 import S2; s=S2(model='gpt-6.1-terra'); print(min(80,s.weekly+2)); s.close()")
  ~/venvs/gpu/bin/python scripts/drive.py --run "$LIFE" --learner ../sealed/parent.pt --learner-module couch.agent.body --goals think --goal-select learn --thinker-cap "$CAP" --points 2 --lives "$L" --frozen 0 --resume 1 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --minutes 4 --seed 36001 --xp 0.05,0.05 --device cuda:0 --learner-dev cuda:0 --rt 1 > ../native.log 2>&1
  cp "$LIFE/learner.pt" ../middle.pt
  ~/venvs/gpu/bin/python scripts/drive.py --run "$LIFE" --learner ../sealed/parent.pt --learner-module couch.agent.body --goals think --goal-select learn --thinker-cap "$CAP" --points 2 --lives "$L" --frozen 0 --resume 1 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --minutes 4 --seed 36001 --xp 0.05,0.05 --device cuda:0 --learner-dev cuda:0 --rt 1 > ../resumed.log 2>&1
  cp "$LIFE/learner.pt" ../final.pt
---

Owner authorization in this chat: "80% ceiling — 17 additional points (recommended)". This explicitly extends the original lifetime's cap45 within the absolute80 ceiling; the amendment is logged without discarding any prior state. The cap includes all subsequent training and frozen reads. This instrument uses at most two of those17points; the whole programme remains bounded by80.

The original eight-body pointer lifetime, its notebook, optimizer, replay and ordinary saves continue in the original directory. Its exact pre-extension checkpoint and notebook are copied before continuation. Body/motor/pointer fitting is paused for this isolated goal-choice test, with their full state retained. The motion-practice lifetime remains preserved separately. Nothing is reset or placed; ordinary power-on/restart only.

New alternatives are independent immediate actions, not reordered dependent plan steps. Candidate0 is the same thinker's preferred goal. A25% randomized choice logs its exact propensity. The goal value uses current pooled image tokens, each alternative's text embedding and their interaction; it fits once per admitted attempt outcome. Batch-permuted outcomes train a matched shuffled scorer. The thinker sees exact START/MIDDLE/END frames without arm/scores/propensity, gives separate subgoal-completion and objective-advancement observations, and may answer unknown. Fades and restarts are censored; their coverage must be reported. HUD counters and arrivals do not pay. The scorer and shuffled copy, replay, partial batch and RNG are included in the continuing checkpoint. This is an instrument, not B1 or evidence of a first star.
