---
id: Q3-practice6
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With the R177 world model and actor kept frozen as the habit for every moment without a goal (R211 - a frozen actor on a training world model loses the commute), and separate hands (a copy of it) that learn only by weighted hindsight on every fresh decision of the lineage's own play and act only while a goal is set, a practice engine that sets goals only at the frontier (where the view's cluster was reached by no more distinct lives than the 10th percentile of the memory; the goal is the moment, reached 3-30 s after a moment that looks like the body's view now, whose cluster the fewest distinct lives reached, followed by view-matched waypoints) makes the agent enter Bob-omb Battlefield from power-on more often as practice grows, without losing the castle, while hands trained on shuffled goals do not.
falsifier: In frozen lock-step reads from power-on (the agent with a frozen copy of its goal memory, presses held at 0.75, no camera buttons, 48 bodies x 6 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's Bob-omb Battlefield entries before a first death in its last four checkpoints pooled are below 12 of 192 or below twice four times the start read's count; or its castle entries before a first death pooled over the last four fall below four times the start read's minus 20; or its deaths per read pooled over the last four exceed twice four times the start read's plus 8.
primary: Bodies of 48 entering Bob-omb Battlefield before their first death within 6 game-minutes of power-on, per checkpoint and arm (last four pooled against the start read); beside it castle and painting-room entries, deaths, BoB far and climb, water share; during practice goals set, gated, waypoints and arrivals per body-hour, own deaths, and the hands' hindsight loss.
base_rate_source: R211
base_rate: 0
effect: Q3-practice4 (R210) - with the gate at the 25th percentile it opened on 22 percent of grounds frames and the frozen commute collapsed (castle 37 -> 16 -> 11 of 48, water 0.36 -> 0.65), while the hands turned 2 of the 7 painting-room arrivals into Bob-omb Battlefield entries 9-11 km deep; at the 10th percentile the gate opens on 8 percent of grounds, 3 percent of castle, 13 percent of painting-room and 89 percent of Bob-omb Battlefield frames of the same memory.
exposure_body_hours_per_arm: 100
p_success: 0.3
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes); earlier only for a crash, NaN losses, an idle learner, no goals set or no waypoint reached in the first 10 minutes, or a constraint breach. Frozen-read numbers before the planned read are not a stop reason (R209).
arms:
  - name: learn
    what: R177 learn's final weights and replay (new-scene pays dropped, deaths kept); the actor is frozen (it never updates) and acts whenever no goal is set; the hands, a copy of the actor with a goal input, train 3000 updates by weighted hindsight on the loaded replay before play and then online (weight 1.0, fresh decisions only); the goal memory is primed from the replay; 32 bodies practise from power-on with a game restart every 6 game-minutes, split learner on cuda:0, batch 32 x 64, 30 percent of each batch from the stores, presses held at 0.75, no camera buttons, no imagined goals
  - name: control
    what: the same on cuda:1, except that the hands learn from goals drawn from random other rows (no same-life future), so they learn the habit's presses but not where those presses lead
  - name: frozen
    baseline: squirrel_practice_castle
    what: R177 learn's final weights read at the start with the same protocol, without a goal memory
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 61 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.25 --old 0.3 --ratio 16 --envs 32 --minutes 100 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --practice 1 --practice-gate 0.1 --wm-freeze 1 --actor-wait 1000000000 --hs 1.0 --hands-pre 3000 --goal-p 0 --no-camera 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --hs-shuffle 1 --ckpt $P/learn/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --practice 1 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Today's audits showed that no self-generated progress signal points the way through the castle hub (R200, R201) and that
practising everywhere teaches the moat (R206, R207). Frontier practice did start to work once goals were confined to places few
lives had reached (R209: painting room 32, BoB 4 of 48 at single checkpoints), but the hands' hindsight training shared the actor's
network and cost the commute (R208). Here the habit and the hands are separate networks, as in the bee's fast and slow memories:
the frozen habit carries the body to the frontier as R177 learned it, and only the hands learn, only from hindsight, which needs no
reward and cannot be farmed: every fresh decision of the lineage's own play is a solved example of reaching what that life saw next.
The control's hands see the same decisions with goals from elsewhere, so any gain over it is the hindsight goal signal itself.
