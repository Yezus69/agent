---
id: O95-trace
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The two credit paths added after O93-trace run on real play - lives end and are selected against their peers (write.lives rises once 20 lives exist), the minutes-scale trace forms steps, each path reports its own agreement, and nothing slows or crashes
falsifier: a crash; ms per tick above 150; write.lives at 0 after minute 12 in the learn arm; record pay (pay.up) at zero after the first wave of restarts; agree_long never computed (0.0 on every row after minute 3)
primary: write.lives, write.agree_life, write.agree_long, write.agree, ms per tick (run logs)
base_rate: none - new code paths
base_rate_source: R520
max_hours: 0.5
codex_budget_pct: 0
p_success: 0.8
stop: instrument failures only; the planned end at 14 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  C="--frozen 1 --envs 32 --minutes 14 --restart-every 10 --archive 1 --ev-pay 0 --death-cost 0 --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --write 1000 --write-lam 0.8 --write-cap 3.0 --plan off"
  M="--bout 0.09 --bout-spread 3.3"
  D="--novelty-progress 1 --novelty-space where --novelty-floor 0.25 --novelty-top 100 --write-progress 1 --pay-smooth 0.99"
  W="--write-life 1 --write-long 1800"
  P=~/venvs/gpu/bin/python
  $P scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 --seed 9411 $C $M $D $W > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  $P scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 --seed 9411 $C $M $D $W --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  wait
---
11-09, owner override D062. The short trace of the two credit paths O96-bout adds to O93-trace's command: selection among
whole lives (--write-life) and the minutes-scale trace (--write-long), and the 10-game-minute lives it plays (--restart-every 10:
O93-trace showed bodies under held pads die too rarely to give record pay its 20 peer lives inside an hour). Two arms, 14 minutes.
