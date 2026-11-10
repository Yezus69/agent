---
id: W4-main
question: Q4
kind: instrument
author: claude-fable-5-2
charter: c4e53746f436
hypothesis: Starting as a copy of its own recorded play (the world model fit in W1, the old policy's pads copied into the new actor) and then learning in imagination from what it plays, the agent's play improves against its own start - more of the course reached, more of the mountain path held, more coins and, in time, stars - with one network that is never re-initialised and game saves that persist
falsifier: frozen reads of its checkpoints from power-on show no rise against the read of its start in course time, path height held, coins or stars over a day of play; or the copied behaviour is lost when imagination starts to move the actor (course time collapsing below the start's); or the loop does not hold up (a crash, non-finite losses, a dead part, actors off the published weights)
primary: frozen reads against the start - stars, coins, deaths, course share, path height held, net travel (telemetry, for reads only) with a sheet of frames each time; in training - actor entropy, the pad log-loss on recorded play, curiosity bonus and values, world-model losses, per-part gradients, replayed ticks per played tick
base_rate: W1-world's fit as the start (the old policy copied); frozen play of the old policy holds 1,400 on the mountain path in 5 of 610 course lives and has no star
base_rate_source: R553
max_hours: 240
codex_budget_pct: 0
p_success: 0.5
stop: a crash or a broken part; otherwise it runs until its STOP files are touched (each actor directory and the pool)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=~/venvs/gpu/bin/python
  D=/home/yezus/agent/runs/lab/O103-dump/20261110-043217
  W=/home/yezus/agent/runs/lab/W1-world/20261110-124325/fit/world.pt
  A=/home/yezus/agent/runs/agent/main
  test -f $W || { echo "missing $W"; exit 1; }
  mkdir -p $A/pool $A/saves
  test -f $A/pool/world.pt || cp $W $A/pool/world.pt
  rm -f $A/pool/STOP
  $P scripts/learn.py --out $A/pool --online 1 --tapes $D/b09a $D/b33a --gb 36 --warm 50000 --actor-after 2000 --minutes 14390 --every 1000 --device cuda:2 > $LAB_RUN/learn.log 2>&1 &
  for k in 0 1 2; do
    $P scripts/act.py --run $LAB_RUN/a$k --pool $A/pool --name a$k --saves $A/saves/a$k --envs 24 --minutes 14400 --device cuda:1 --gpus 1 --seed $((31 + k)) --archive $((k == 0)) > $LAB_RUN/a$k.log 2>&1 &
  done
  wait
---
11-10, D065. The agent proper: one network, kept in runs/agent/main/pool and resumed by every later launch, with game
saves kept in runs/agent/main/saves so a star taken stays taken and only a new star is paid. It starts from the world
model fit on recorded own play (W1) and keeps a falling share of its updates on that recording (a quarter at first), where
the actor goes on copying the old policy's pads while the critics and curiosity take over on what it plays itself. The
critics learn for 2,000 updates before imagination moves the actor.

Reward is only what the agent senses on screen: a new star 1.0, a coin 0.02, a death ends the value horizon; curiosity
is the world model's own disagreement. No telemetry reaches the agent. W3-scratch, the same agent from nothing, runs
beside it and shares the second 4090 for its actors.
