---
id: Q2-C0f-trace
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-f)
charter: e33685e62074
hypothesis: Q2's parent checkpoint, run by couch.agent.climb with learning on in lock-step, closes the loop for one goal decision (tokens, goal, chunk, pads, fade, lives window, pay, stored row, target, update, changed choice) with own senses only, and the same checkpoint played frozen in real time meets H5.
falsifier: The trace breaks at any link (replay tokens unlike the store rows, a paid decision with no update, an update whose target is not A plus the discounted Q of the next decision taken); online fades differ from scripts/senses.py own() on the run's store; Route.oracle set; a traceback; or, frozen in real time, more than 2 percent of 10 Hz boundaries held or capture-to-pad p99 above 100 ms in any minute from minute 2.
primary: none (an instrument), so the trace's links, online-offline fade agreement, decisions and Q steps per game body-hour, game body-hours per wall-hour, and H5 per minute
effect: none
base_rate: R042 (the smoke - 8 bodies, f5_free parent, 8.0 game body-h, 63 fades, 4 paid probes, 30-49 ticks/s per body)
base_rate_source: R042
exposure_body_hours_per_arm: 20
max_hours: 2
codex_budget_pct: 0
arms:
  - name: learn (trace)
    what: couch.agent.climb from the parent checkpoint the command builds (f5_sol goals), learning on, 16 bodies lock-step unpaced, restarts every 30 game-minutes, lives from Q2-C0b-lives' head, 25 wall-minutes, hands on cuda:0, training on cuda:1, fleet on GPU 2, seed 33001 (outside the read list)
  - name: frozen real time (H5)
    what: the same parent checkpoint frozen, 16 bodies on the real-time fleet for 6 minutes, cuda:0, seed 33002
p_success: 0.6
stop: runs to completion; stop for a crash or a breach
trace: the run logs under runs/lab/Q2-C0f-trace/
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  ~/venvs/gpu/bin/python scripts/parent.py --goals /home/yezus/agent/runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt --store /home/yezus/agent/runs/lab/Q2-C0d-sol/20261025-230143/a/store --tau 64.4 --out ../parent.pt > ../parent.log 2>&1 || exit 1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner ../parent.pt --learner-module couch.agent.climb --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --hz 0 --restart-every 30 --minutes 25 --device cuda:0 --learner-dev cuda:1 --seed 33001 > ../learn.log 2>&1 || exit 1
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --check --out ../equiv.json > ../equiv.log 2>&1
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --out ../trace.json > ../trace.log 2>&1
  ~/venvs/gpu/bin/python scripts/senses.py score --c 0.1252 /home/yezus/agent/runs/lab/Q2-C0d-sol/20261025-230143/a /home/yezus/agent/runs/lab/Q2-C0d-sol/20261025-230143/b ../learn --out ../senses > ../senses.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../rt --learner ../parent.pt --learner-module couch.agent.climb --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 16 --rt 1 --minutes 6 --device cuda:0 --seed 33002 > ../rt.log 2>&1
---

## What runs

- **The parent** (`scripts/parent.py`): f5's Dyn, foot and flow, the f5_sol head (R043), a zero-output Q head and a fresh chunk
  head in one checkpoint, with beta from the base read's own light states (the median log-prior gap between the head's 1st
  and 5th goals, divided by 0.5), tau from the base read (the median castle-to-frontier gap, Q2's gamma), c = 0.1252, no cap
  (R044: leak 0.12), chunk weight 200 (land.py's default), exploration 0.1 over the parent's top 16 goals.
- **Learning** (lock-step, 16 bodies, restarts every 30 game-minutes, 25 wall-minutes): the online senses with the floor case,
  SARSA over goal decisions (replay ratio 32), the chunk head paid by own paid arrivals. Not C1: one arm, no control, no read.
- **Checks on its output:** `trace_climb.py --check` (online fades against `senses.py own()` on the same store), the end-to-end
  trace of the first paid decision with no death, and `senses.py score` once on fresh play (the f5_sol base read's two runs and
  this learning run) for the floor case of the death rule (R044's falsifier bars).
- **H5:** the same parent frozen through couch.agent.climb on the real-time fleet, 16 bodies, 6 minutes.

## What it cannot show

Whether the learner improves play: that is C1's question, with its control twin and frozen reads.
