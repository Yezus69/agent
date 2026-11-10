---
id: W3-scratch
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: Starting from nothing - a fresh world model, an actor that presses at random, no recorded play - the new agent's own curiosity (its world model's uncertainty) gives it purposeful movement from power-on within hours - it stands less, travels further per half minute, and reaches places a random pad never does (the castle, a course)
falsifier: after 3 hours of play the actor's pads are still near uniform (entropy above 7.5 of 8.07 nats), or net travel per 30 s and the count of places reached are no higher than in its first 20 minutes; or the loop does not hold up (a crash, memory growth, non-finite losses, a dead part, actors not taking up weights)
primary: by half hour - net travel per 30 s, levels reached and course time (telemetry, for evaluation only), deaths, coins, stars; actor entropy, curiosity bonus and its spread, critic values, world-model losses, per-part gradients; a looked-at sheet of what the bodies do at 1, 2, 3 hours
base_rate: its own first 20 minutes (a uniform random pad from power-on)
base_rate_source: R551
max_hours: 10
codex_budget_pct: 0
p_success: 0.4
stop: a crash or a broken part; otherwise it runs until its STOP files are touched
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  P=~/venvs/gpu/bin/python
  mkdir -p $LAB_RUN/pool
  $P scripts/learn.py --out $LAB_RUN/pool --online 1 --gb 12 --warm 50000 --minutes 590 --every 1000 --device cuda:0 > $LAB_RUN/learn.log 2>&1 &
  for k in 0 1 2; do
    $P scripts/act.py --run $LAB_RUN/a$k --pool $LAB_RUN/pool --name a$k --envs 24 --minutes 600 --device cuda:1 --gpus 1 --seed $((21 + k)) --archive $((k == 0)) > $LAB_RUN/a$k.log 2>&1 &
  done
  wait
---
11-10, D065. The new agent with nothing given to it: no recorded play, no copied pads, 72 bodies from power-on on one
4090 and the learner on the other, while the third GPU finishes the world-model fit on recorded play. It is the plain
form of the algorithm and its own control: what it does in its first 20 minutes is what a random pad does. The agent
that starts from the recorded play (the old policy's pads copied into the new actor, then improved) is launched on the
third GPU when that fit ends; this one keeps running beside it for as long as it is worth watching.

Reward is only what the agent senses on screen: a new star 1.0, a coin 0.02, a death ends the value horizon. No
telemetry reaches the agent; it is written for reads.
