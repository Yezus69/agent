---
id: Q2-C0f-h5
question: Q2
kind: instrument
author: claude-opus-5-5 (session d5d5e7fd, Q2 C0'-f, the H5 margin of R046)
charter: e33685e62074
hypothesis: With the live loop's disk writes off its critical path and the chunk head reusing the planner's GRU states (12bc74a), Q2's learner played frozen in real time meets H5 at 16 bodies in each of two concurrent processes, the configuration C1's reads use, and its lock-step learning still runs with online senses equal to the declared rule.
falsifier: In any minute from minute 2 of either real-time process, more than 2 percent of 10 Hz boundaries held, cap_99 above 100 ms, or the fleet's rt_latency_p99 above 100 ms. As an instrument it also fails on a traceback, a Codex call, or a learning run whose online fades differ from scripts/senses.py own() on its store.
primary: per-minute held share, cap_99 and rt_latency_p99 from minute 2 in both real-time processes (18 process-minutes); cap_50 beside, since the frame-capture phase shifts it by up to one game frame between runs
effect: none (an instrument; it decides whether C1 reads 16 or 12 bodies per process)
base_rate: R046 - one real-time process of 16 bodies through climb before the fix, rt_latency_p99 100.7 and 101.2 ms in 2 of 4 minutes; R045 - hands only, 2 x 16, rt_latency_p99 up to 99.9 ms
base_rate_source: R046
exposure_body_hours_per_arm: 5.3
max_hours: 1
codex_budget_pct: 0
arms:
  - name: climb frozen, real time
    what: couch.agent.climb loading C0'-f's learning checkpoint (runs/lab/Q2-C0f-trace/20261025-232251/learn/learner.pt, 19.4 body-h of training, so the Q head and the chunk head do real work), frozen, thinker off, lives head live, two concurrent real-time processes of 16 bodies (cuda:0 and cuda:1, fleet on GPU 2), 10 minutes, seeds 34001 and 34002 (outside the read list)
  - name: climb learning, lock-step
    what: the parent q2_parent_sol learning on 8 bodies lock-step for 3 wall-minutes with restarts every 10 game-minutes, seed 34003, then scripts/trace_climb.py --check
p_success: 0.75
stop: runs to completion; stop for a crash or a breach
trace: the run logs under runs/lab/Q2-C0f-h5/
command: |
  L=/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt
  K=/home/yezus/agent/runs/lab/Q2-C0f-trace/20261025-232251/learn/learner.pt
  H="--learner-module couch.agent.climb --lives $L --frozen 1 --resume 0 --point 0 --judge none --sol-audit 0 --film 4 --gpus 2 --envs 16 --rt 1 --minutes 10"
  ~/venvs/gpu/bin/python scripts/drive.py --run ../a --learner $K $H --device cuda:0 --seed 34001 > ../a.log 2>&1 &
  P1=$!
  ~/venvs/gpu/bin/python scripts/drive.py --run ../b --learner $K $H --device cuda:1 --seed 34002 > ../b.log 2>&1 &
  P2=$!
  wait $P1
  wait $P2
  ~/venvs/gpu/bin/python scripts/drive.py --run ../learn --learner /home/yezus/agent/runs/lab/Q2-C0f-trace/20261025-232251/parent.pt --learner-module couch.agent.climb --lives $L --frozen 0 --resume 0 --point 0 --judge none --sol-audit 0 --film 2 --gpus 2 --envs 8 --hz 0 --restart-every 10 --minutes 3 --device cuda:0 --learner-dev cuda:1 --seed 34003 > ../learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/trace_climb.py ../learn --ckpt ../learn/learner.pt --check --out ../equiv.json > ../equiv.log 2>&1
---

## Why

R046 found real-time play through couch.agent.climb at 100.7 and 101.2 ms fleet p99 in 2 of 4 minutes. Measured offline in the
real loop (real encoder, HUD heads, lives head and store, recorded frames, a fake fleet): the learner adds about 2 ms per tick,
but the loop stalled 30-45 ms every few seconds on store appends and every minute on keyframe dumps, all in the main thread,
for the hands too. After 12bc74a the same loop's slowest tick is 32 ms (was 62-69), climb's per-tick p99 24.4 ms against the
hands' 23.3. This card checks the real fleet. If it fails, C1 reads 12 bodies per process (R037's fallback) and this card's
log is that fallback's base line.
