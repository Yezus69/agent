---
id: Q3-point-trace
question: Q3
kind: instrument
author: claude-opus-5-5 (D026 build)
charter: e33685e62074
hypothesis: The D026 command - the steering body (couch.agent.body with the pointer learned online from Terra's named things) under gpt-6.1-terra, 2 learning and 2 shuffled-pointer bodies paced lock-step from power-on, steering forced on so the link runs without a held-out body - closes every link of one Terra answer (named things, stored labels on the ask tick's tokens, pointer updates, its estimate on later frames, the smoothed steer target, the planner's goal, the sent pads, the step's grade), and steering 8 bodies with re-plans every 3 ticks fits the H5 budget.
falsifier: As an instrument it fails on a traceback; fewer than half of Terra's answers naming 2-3 things; a stored label whose tokens differ from the store row at its ask tick; no pointer update; a steer row whose goal is not the planner's goal at the next decision or re-plan; sent pads that differ from the logged decision or re-plan pads; no step with a target reaching a grade; telemetry read by the agent; the meter rising more than 3 points; or the 8-body bench's observe+act p99 at re-plan period 3 above 28 ms (learn4's frame-to-pad p99 of 22 ms plus this must stay under 50 ms; if it is above, the learning card takes the fastest period whose p99 fits and says so).
primary: none (an instrument), so the walked answer (trace.json), things per answer and the share of steps with a target, pointer updates and checks, steer and re-plan rows, the executed-pad link per arm (bodywindow, closed-loop decisions apart), observe+act p50/p99 per re-plan period with 8 bodies all steering (bench.json), frame-to-pad p99 of both arms, points
effect: none
base_rate: none for the pointer; R067 closed the D025 step trace on the same command without the pointer
base_rate_source: R067
exposure_body_hours_per_arm: 0.33
max_hours: 0.5
codex_budget_pct: 3
arms:
  - name: learn
    what: couch.agent.body from runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt (f5 Dyn, foot, flow and the f5_sol reflex frozen; Terra's time-zero notebook, R066), --goals think, learning on, 2 bodies paced lock-step at 10 Hz on cuda:0 with training on cuda:0, fleet on GPU 2, 10 minutes, seed 36001, the R041 lives head, --steer-force 1 (steering from the first step with a target, with no gate and no threshold; until the pointer has 16 training labels and its first update, its estimate is where an untrained head points; 2 bodies have no held-out body i % 4 == 3, so the gate cannot open), at most 2 Codex calls in flight across both arms, capped at the meter at launch plus 3 points
  - name: control
    what: the same with --shuffle 1 (every controller label and the steering pointer's points from random answers of the same arm in its last 30 game-minutes; its thinker sees true outcomes) and --yoke to learn's gate.json and point_gate.json, on cuda:1
p_success: 0.6
stop: runs to completion (bench about 3 minutes, then 10 minutes of both arms, then the reads); stop for a crash, a breach or the cap; launch only after Q3-body-learn4 is stopped (the bench is a timing measurement and the slots are shared)
trace: the run logs under runs/lab/Q3-point-trace/
command: |
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  ~/venvs/gpu/bin/python scripts/steerbench.py --parent $P --device cuda:0 --envs 8 --ticks 600 --periods 1,2,3,5 --out ../bench.json > ../bench.log 2>&1
  CAP=$(~/venvs/gpu/bin/python -c "from couch.agent.s2 import S2; s = S2(model='gpt-6.1-terra'); print(s.weekly + 3); s.close()") || exit 1
  export BODY_CAP=$CAP
  A="--learner $P --learner-module couch.agent.body --goals think --points 3 --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 2 --minutes 10 --restart-every 30 --seed 36001 --inflight 2 --steer-force 1 --xp 0.05,0.05"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn $A --device cuda:0 --learner-dev cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/drive.py --run ../twin $A --shuffle 1 --yoke ../learn/body/gate.json --device cuda:1 --learner-dev cuda:1 > ../twin.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/bodyread.py .. --out ../curves.json > ../curves.log 2>&1
  ~/venvs/gpu/bin/python scripts/bodywindow.py ../learn > ../window_learn.json 2>&1
  ~/venvs/gpu/bin/python scripts/bodywindow.py ../twin > ../window_twin.json 2>&1
  ~/venvs/gpu/bin/python scripts/pointtrace.py ../learn --out ../trace.json > ../trace.log 2>&1
  ~/venvs/gpu/bin/python scripts/pointsheet.py ../learn --out ../sheets_learn --filmed 2 > ../sheets.log 2>&1
---

## What it walks (D026)

One Terra answer in the learn arm, end to end (scripts/pointtrace.py, trace.json):

1. The ask (frames 15/10/5/0 s) and the answer: 2-3 `things` ({name, x, y} in pixels of the 320x240 NOW frame, origin top left)
   and each step's `target` (`answers.jsonl`, `things.jsonl` kind answer).
2. Stored labels: one per thing on the ask tick's tokens; the stored frame's sha1 equals the store's `tok.bin` row at the ask
   tick (`things.jsonl` kind stored).
3. Pointer updates: the arm head's estimate for that thing on its ask frame before training (the saved initial weights) and
   after (`final.pt`), and the `point` check rows in `learn.jsonl` (held-out n is 0 with 2 bodies).
4. Its estimate on later frames of the step with that target (`steer.jsonl`, every 5 ticks: estimate, confidence).
5. The smoothed steer target (EMA, a jump above 48 px held one tick) in the same rows.
6. The planner's goal: the steered decision's goal and its closed-loop re-plans 3, 6 and 9 ticks later (`steered.jsonl`).
7. The sent pads (`trace.bin`) against the decision's and each re-plan's logged pads.
8. The step's grade on the next ask (`steps.jsonl`).

## H5

`bench.json`: observe + act of the body with 8 bodies all steering to a target on cuda:0, 600 ticks per re-plan period (1, 2,
3, 5, set with the body's `replan` setting), no experiments (so every decision is closed loop, the worst case), and the
pointer training on 3,000 synthetic labels beside it on the same GPU. Not included: the encoder, tokens, HUD reader and the
heads' training. The learning card's first-window frame-to-pad p99 at 8 bodies is the real H5 check (learn4's frame-to-pad p99 was 21.9-22 ms with them,
`runs/lab/Q3-body-learn4/20261026-181654/learn.log`). Not measured at build time because Q3-body-learn4 was live on cuda:0 and
cuda:1 (charter: no timing beside a live run). Prior evidence: couch.agent.two planned 256 candidates every tick for every body
with a goal at 8 bodies with frame-to-pad p99 17.7-18.0 ms (`runs/lab/Q3-C0a-base/20261026-123710/a.log`). Both arms' logs
also give the live frame-to-pad p99 with 2 bodies.
