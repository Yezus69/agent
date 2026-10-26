---
id: Q2-C0f-smoke
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-f, first live run of couch.agent.climb)
charter: e33685e62074
hypothesis: couch.agent.climb (Q2's learner) runs live in lock-step from a parent checkpoint built by scripts/parent.py. The online senses finalize fades, decisions settle with their pay, the Q and chunk heads update, checkpoints and the replay are written, and scripts/trace_climb.py can walk one paid decision.
falsifier: A traceback; no settled decision, no Q update or no fade in the log; an online fade sequence that differs from scripts/senses.py own() run offline on the same store; a trace whose replay tokens differ from the store rows.
primary: none (an instrument), so the counts of decisions, settled decisions, fades by kind, paid arrivals, Q and chunk-head steps; online-offline fade agreement per body
effect: none
base_rate: none (first live run)
base_rate_source: none
exposure_body_hours_per_arm: 2.7
max_hours: 1
codex_budget_pct: 0
arms:
  - name: climb learn (smoke)
    what: couch.agent.climb from a free-goal parent (scripts/parent.py --goals free --tau 180), learning on, 8 bodies, lock-step unpaced, restart every 10 game-minutes, 20 game-minutes, hands on cuda:1, training on cuda:1, fleet on GPU 2, seed 39001 (outside the read list)
p_success: 0.6
stop: runs to completion; stop for a crash or a breach
trace: the run logs under runs/lab/Q2-C0f-smoke/
command: |
  set -e
  ~/venvs/gpu/bin/python scripts/parent.py --goals free --tau 180 --out ../parent_free.pt > ../parent.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner ../parent_free.pt --learner-module couch.agent.climb --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --hz 0 --restart-every 10 --minutes 20 --device cuda:1 --learner-dev cuda:1 --seed 39001 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --check --out ../equiv.json > ../equiv.log 2>&1 || true
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --out ../trace.json > ../trace.log 2>&1 || true
---

The first live run of the learner, before C0'-f's trace on the chosen parent. Free goals need no Codex and no distilled head.
The online-offline check replays the run's own store through scripts/senses.py own() and compares the fades the learner
logged. The parent here is a smoke parent, not Q2's; nothing from this run is a baseline or a parent.
