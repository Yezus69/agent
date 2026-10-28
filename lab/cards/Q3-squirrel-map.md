---
id: Q3-squirrel-map
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: A place map learned from all of the agent's own movement (an embedding in which states a few ticks apart stay within that many units and unrelated states are pushed apart, so distance approximates the shortest travel time) plus a progress critic (for each of 50 candidate presses, the predicted shrinking of map distance to a goal over the next 0.8 s, trained on real transitions with many hindsight goals each) steers frozen bodies from power-on to the remembered states just before a first new-scene arrival by the short route, so they enter the castle several times as often as the same weights acting from the actor alone, and more than the same navigator aimed at random remembered states (the outcome-blind twin).
falsifier: In frozen lock-step reads from power-on (presses held at 0.75, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), the learner's last two offline checkpoints with the navigator on 80% of ticks pooled enter the castle before a first death in at most 4 of 96 bodies, or in no more than the twin's last two pooled plus 4, or the final learner checkpoint with the navigator enters no more often than the same weights with the navigator off plus 3 of 48.
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it the door stage, water share, deaths; surgery's map distance to the goal set by lag before held-out arrivals and its rank correlation with time to arrival; in the live phase the agent's own sensed arrivals per body-hour.
base_rate_source: R169
base_rate: 0
effect: The starts read 0 of 48 (learn) and 0-1 of 48 (twin) castle with this protocol (Q3-squirrel-sil2, Q3-squirrel-clone); no self-imitation variant has exceeded 3 of 48 in any read.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.5
stop: The cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: squirrel S from Q3-squirrel-optimism learn with new map and progress heads; phase A 3000 offline updates on the 13 clean stores (batch 32 x 64, focus 0.5, map dual multiplicative), goals the stored states 3 s before 512 first new-scene arrivals of a life, refreshed every 1000 updates; checkpoints every 1000 updates read with the navigator choosing the press on 80% of ticks at depth 0 and presses held at 0.75; phase B 30 live minutes from phase A's result (32 bodies, restart every 3 game-minutes, split learner, half of each batch from the stores)
  - name: control
    what: the twin from Q3-squirrel-optimism twin, identical schedule and navigator; its goals are 512 random stored states (no outcome), its reward and return targets pooled, its replay focus outcome-blind
  - name: frozen
    baseline: squirrel_imitate_s
    what: the learner's final offline checkpoint read with the navigator off (actor alone, same weights), and both starts
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  C="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --nav 0.8"
  B="--old 0.5 --ratio 8 --envs 32 --minutes 30 --restart-every 3 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C --offline 3000 --offline-beta 0 --keep 1 --surgery-every 1000 --ckpt $O/learn/parent.pt --device cuda:0 > ../learn_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch_actor --ref learn_actor=../learn/parent.pt --envs 48 --minutes 3 --device cuda:0 --gpus 0 --seed 9001 --plan 1 --stick 0.75 --nav 0 > ../watch_actor.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C $B --ckpt ../learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1) &
  p1=$!
  sleep 60
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C --shuffle 1 --offline 3000 --offline-beta 0 --keep 1 --surgery-every 1000 --ckpt $O/twin/parent.pt --device cuda:1 > ../twin_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C $B --shuffle 1 --ckpt ../twin/parent.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1) &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --envs 48 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Every self-imitation variant (R166, R168, R169, Q3-squirrel-clone) leaves frozen bodies heading for the castle and
into the moat: imitation learns that the castle is good but nothing in it says the bridge is shorter than the water, and a
random success says the whole walk worked, not which press did. The missing piece is a map: latent learning of the layout
from all movement, then the shortest route on it to a remembered good place.

Prior art: the 09-29 learned quasimetric (QRL/IQE on 1.75M own ticks) returned Mario to remembered views 42.0% / 37.8% of the
time vs habit 16.0 / 18.7% vs shuffled goals 10.2 / 11.8% (R006; CATALOGUE "the best compliant one ... dropped"); its lessons
are used here: steering by a progress critic over candidate presses (dense supervision with many goals per transition) beat
dynamics plus distance, an AWR-extracted goal policy ignored the goal, and the QRL dual needs a multiplicative update. The
08-12 QRL reach metric saw the moat as 2.96x farther than straight distance (P004). What differs from 09-29: the map is learned
on the squirrel's own belief state (RSSM features) jointly with its world model, goals are the agent's own remembered first
arrivals of a life (no telemetry anywhere), and its twin aims the same navigator at random remembered states.

Checks before launch: a toy test (couch/tests/test_squirrel.py::test_map_navigator_heads_toward_remembered_goals_on_the_toy)
passes: after 1,500 updates the navigator chooses a press moving toward goals at the right end on more than 70% of decisions
(chance 40%) and the map distance from the left side is more than twice that at the goal; the split learner test runs the map
step in the learner process. Surgery reports the map distance to the goal set by lag before held-out arrivals and its rank
correlation with time to arrival.
