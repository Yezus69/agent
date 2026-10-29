---
id: Q3-practice3
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: Practising only at its frontier (goals are set only where the view's cluster was reached by no more distinct lives than the 25th percentile of the memory - in R177's memory the painting room and the course, not the grounds or the castle) and with its goal-free choices held to the starting actor (KL weight 0.1), and with no reward from the game's scene changes, curiosity or depth, the R177 lineage practising its own frontier (every body always holds a goal - the moment of the lineage's own memory, reached 3-30 s after a moment that looks like the body's view now, whose view cluster (2048 clusters of its own frames) the fewest distinct lives ever reached - and follows that life's route by view-matched waypoints, paying itself 0.05 per waypoint and 0.5 on arrival, own deaths -1), with hands trained by weighted hindsight on every fresh decision, enters Bob-omb Battlefield from power-on more often as practice grows and keeps its castle reach, while a twin with every reward and return shuffled does less.
falsifier: In frozen lock-step reads from power-on (the agent with a frozen copy of its goal memory, presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death in its last four checkpoints pooled are below 12 of 192 or below twice four times the start read's count; or its castle entries before a first death pooled over the last four fall below four times the start read's minus 20; or its deaths per read pooled over the last four exceed twice four times the start read's plus 8.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, per checkpoint and arm (last four pooled against the start read); beside it castle and painting-room entries, deaths, BoB far and climb, water share; during practice goals set, waypoints and arrivals per body-hour, own deaths, and the hindsight goal information in surgery.
base_rate_source: R177
base_rate: 0
effect: Q3-practice2 (stopped at 16 min, VN) - practice everywhere degraded both arms within 10 minutes (learn u80689 with the actor alone castle 24 of 48 and 25 deaths against the start's 37 and 7, R206), because on the grounds the rarest goals within 30 s lie in corners and the moat and practice was the only positive pay.
exposure_body_hours_per_arm: 100
p_success: 0.25
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes); earlier for a crash, NaN losses, an idle learner, no goals set or no waypoint reached in the first 10 minutes, an actor collapse (stick entropy below 1.0) or a constraint breach.
arms:
  - name: learn
    what: R177 learn's final weights and replay (new-scene pays dropped, deaths kept); before play the actor's goal pathway trains 3000 updates by weighted hindsight on the loaded replay with goal-free choices held to the starting actor, and the goal memory is primed from the replay (about 90k moments of the lineage's own play); then 32 bodies practise from power-on with a game restart every 6 game-minutes, split learner on cuda:0 with hindsight weight 1.0, batch 32 x 64, 30 percent of each batch from the stores, focus 0.25, self-imitation 0.05, curiosity 0.01, presses held at 0.75, no camera buttons, no imagined goals
  - name: control
    what: the same start, engine and schedule on cuda:1 with every reward and return target shuffled (the twin rule); its hands still train by hindsight, which uses no reward
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 learn's final weights read at the start with the same protocol, without a goal memory
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 61 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --practice 1 --practice-gate 0.25 --anchor 0.1 --hs 1.0 --hands-pre 3000 --goal-p 0 --no-camera 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/learn/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --practice 1 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Today's audits showed that no self-generated progress signal points the way through the castle hub: learned depth is a
clock and rates the back corridor deeper than the painting room (R200, R201), and curiosity drives were farmed (R182, R193-R198).
The research agrees: bees cannot bridge even one unrewarded step by credit alone; they practise short acts with an immediate
self-sensed outcome and return to remembered places by goal vectors (Bridges 2024, Bee-Nav 2026, Siliciano 2026), and the only
restore-free Go-Explore followed waypoints of its own earlier trajectory (Ecoffet 2021). So the dense signal here is practice:
the agent's own memory supplies goals at its frontier (the rarest moments it has reached from where it stands), each attempt is
self-checked by view match every tick (cross-life matches are within 300 u 90 percent of the time, 97 percent in the painting room,
measured today on R177's play), and hindsight on every fresh decision trains the hands (0.64 nats of goal information, R203).
Nothing pays for a scene change; the painting jump is practised because the few lives that made it left a route to the rarest
place the lineage knows.

**Change from Q3-practice2 (stopped, VN).** Practice everywhere paid routes toward the rarest nearby moments, and on the castle
grounds those are corners and the moat: within 10 minutes the actor alone drowned more (25 deaths) and reached the castle less
(24 of 48). Two general rules replace it, both from the research: practise where you are not yet good - only where few of your
own lives have been - and keep what you already know (a KL leash on goal-free choices to the starting actor, the slow stable
memory beside the fast one). The commute to the frontier stays the learned habit.
