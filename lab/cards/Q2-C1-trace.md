---
id: Q2-C1-trace
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, protocol 3 for Q2-C1-learn after the latency and game-over fixes)
charter: e33685e62074
hypothesis: Q2-C1-learn's exact training command (shortened to 20 wall-minutes) runs both arms with the latency fix (12bc74a) and the own-sense game-over restart (7563bfb), and one goal decision of the learn arm can be walked end to end from its log, with online fades equal to the declared rule in both arms.
falsifier: A traceback in either arm; a trace link missing (replay tokens unlike the store rows, a paid decision with no update, a target that is not A plus the discounted Q of the next decision taken); online fades unlike scripts/senses.py own() in either arm; a game-over restart request on a death that is not the floor case, or a restart that relaunches more than the requested game; START pressed by the chunks; a Codex call.
primary: none (an instrument), so the trace's links, online-offline agreement per arm, game-over restarts asked and done, decisions, Q and chunk-head steps, game body-h per wall-hour per arm, and H5 of a 5-minute frozen real-time read
effect: none
base_rate: R046 and R047 (the same learner before the two fixes)
base_rate_source: R047
exposure_body_hours_per_arm: 13
max_hours: 1
codex_budget_pct: 0
arms:
  - name: learn and control (the exact C1 training command, 20 wall-minutes)
    what: couch.agent.climb from q2_parent_sol, --shuffle 0 on cuda:0 and --shuffle 1 on cuda:1, 16 bodies lock-step each, restarts every 30 game-minutes, lives head live, seed 35001
  - name: frozen real time
    what: q2_parent_sol frozen through couch.agent.climb, 16 bodies, 5 minutes, cuda:0, seed 36001 (outside the read list)
p_success: 0.7
stop: runs to completion; stop for a crash or a breach
trace: the run logs under runs/lab/Q2-C1-trace/
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  P=/home/yezus/agent/runs/lab/Q2-C0f-trace/20261025-232251/parent.pt
  T="--learner $P --learner-module couch.agent.climb --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --hz 0 --restart-every 30 --minutes 20 --seed 35001"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $T --shuffle 0 --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../control $T --shuffle 1 --device cuda:1 --learner-dev cuda:1 > ../control.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  for k in learn control; do ~/venvs/gpu/bin/python scripts/trace_climb.py ../$k --ckpt ../$k/learner.pt --check --out ../equiv_$k.json > ../equiv_$k.log 2>&1; done
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --out ../trace.json > ../trace.log 2>&1
  ~/venvs/gpu/bin/python scripts/drive.py --run ../rt --learner $P --learner-module couch.agent.climb --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 16 --rt 1 --minutes 5 --device cuda:0 --seed 36001 > ../rt.log 2>&1
---

The only difference from Q2-C1-learn's training command is `--minutes 20` (C1: 1500, ended by the 600 h checkpoint). Its
logs become the trace C1 cites (`lab/cards/Q2-C1-learn.trace.md` is rewritten from them before launch).
