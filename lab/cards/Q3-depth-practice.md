---
id: Q3-depth-practice
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With the brittle new-scene reward replaced by the general depth drive (every tick a body earns the change of its learned depth, the 10th-percentile game time since power-on at which the lineage reached a state like this one; own deaths -1), the R177 lineage keeps its castle and painting-room reach and, as practice grows, enters Bob-omb Battlefield more often and gets further inside it, while a twin started from the same weights with shuffled rewards does not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death in its last four checkpoints pooled are below 12 of 192 or below twice four times its start read's count; or its castle entries before a first death, pooled over the last four, fall below four times its start read's minus 20 (forgetting); or its deaths per read pooled over the last four exceed twice four times the start read's plus 8.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, per checkpoint and arm (last four pooled against the start read); beside it castle and painting-room entries, deaths, BoB far and climb (ladder.py), water share and camera presses; during practice depth paid and own deaths per body-hour.
base_rate_source: R177
base_rate: 0
effect: R177 - the starting weights' last four checkpoints reached Bob-omb Battlefield in 5 of 192 (1, 0, 1, 3) and the painting room in 89 of 192 within 6 game-minutes, below its own start read's 5 of 48, because the new-scene reward was farmed between the lobby and the courtyard.
exposure_body_hours_per_arm: 100
p_success: 0.35
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes); earlier for a crash, NaN losses, an idle learner, an actor collapse (stick entropy below 1.0 or a camera button above 0.3 in the first-window log) or a constraint breach.
arms:
  - name: learn
    what: R177 learn's final weights and replay; before play the depth head trains 3000 updates on the loaded replay and writes the replay's depth rewards (the new-scene pays are dropped, deaths kept); then 32 bodies practise from power-on with a game restart every 6 game-minutes, split learner on cuda:0, batch 32 x 64, 30 percent of each batch from the stores, focus 0.25, self-imitation 0.05, curiosity 0.01, presses held at 0.75, the actor waits 300 updates while the critic adapts
  - name: control
    what: the same start and schedule on cuda:1 with every reward and return target shuffled (the twin rule, pools from independent rows)
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 learn's final weights read at the start with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 51 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --depth 1.0 --depth-q 0.1 --depth-pre 3000 --actor-wait 300"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/learn/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** The only reward that ever made a better Mario here was +1 at a new scene's fade (R174-R177: castle before a first death
1 -> 39 of 48, painting room 7 -> 27 of 48), and it failed twice over: it pays nothing inside a course before a star, and it was
farmed by walking between the lobby and the courtyard, so the painting jump was never learned (R177). Curiosity drives computed
from appearance were farmed by the camera and the water (R182, R193-R198). Depth is the general form of the reward that worked:
how far into the game this moment is, by the agent's own fastest arrivals. A loop pays nothing (every step back costs what the
step forward paid), dying sends the body back to shallow states, and it keeps rising inside a level along any path forward. The
offline audit Q3-depth-audit decides beforehand whether the learned depth orders the game's progress on held-out bodies and pays
forward progress rather than water, camera turns or deaths.

**What would make it a better player and what would not.** Better: more frozen bodies enter Bob-omb Battlefield and go further
into it, with the castle kept. Not: depth paid in practice rising while frozen reads stay flat; deaths rising; the camera or the
moat taking over (the first-window log shows presses and depth paid per minute).
