---
id: Q3-squirrel-map2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Continuing Q3-squirrel-map's map, a navigator that also knows death (a press whose next 0.8 s contains a sensed death scores -2, and a head predicting each candidate press's exact return of own sensed events is added to its score) and commits each choice for 8 ticks turns the map's pull toward the door into castle entries instead of drownings; a place map learned from all of the agent's own movement (an embedding in which states a few ticks apart stay within that many units and unrelated states are pushed apart, so distance approximates the shortest travel time) plus a progress critic (for each of 50 candidate presses, the predicted shrinking of map distance to a goal over the next 0.8 s, trained on real transitions with many hindsight goals each) steers frozen bodies from power-on to the remembered states just before a first new-scene arrival by the short route, so they enter the castle several times as often as the same weights acting from the actor alone, and more than the same navigator aimed at random remembered states (the outcome-blind twin).
falsifier: In frozen lock-step reads from power-on (presses held at 0.75, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), the learner's last two offline checkpoints with the navigator pooled enter the castle before a first death in at most 4 of 96 bodies, or in no more than the twin's last two pooled plus 4, or the final learner checkpoint with the navigator enters no more often than the same weights with the navigator off plus 3 of 48, or deaths per read stay above 10 of 48.
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it the door stage, water share, deaths; surgery's map distance to the goal set by lag before held-out arrivals and its rank correlation with time to arrival; in the live phase the agent's own sensed arrivals per body-hour.
base_rate_source: R171
base_rate: 0
effect: R171 - the death-blind navigator reached the door stage in 8 of 48 bodies at 2000 updates (median closest approach 1,445 units against 3,000-4,000 for every earlier policy) but entered 0 of 48 before a death, with 19 deaths and water share 0.49.
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.5
stop: The cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-map learn's final weights (map, progress critic, goals) plus a fresh outcome head over candidate presses; phase A 1500 offline updates on the 13 clean stores (batch 32 x 64, focus 0.5, map dual multiplicative), goals the stored states 3 s before 512 first new-scene arrivals of a life, refreshed every 1000 updates; checkpoints every 500 updates read with the navigator choosing and committing a press for 8 ticks on 80% of decisions at depth 0 (other ticks the actor, presses held at 0.75); phase B 30 live minutes from phase A's result (32 bodies, restart every 3 game-minutes, split learner, half of each batch from the stores)
  - name: control
    what: Q3-squirrel-map twin's final weights, identical schedule and navigator; its goals are 512 random stored states (no outcome), its reward and return targets pooled, its replay focus outcome-blind
  - name: frozen
    baseline: squirrel_imitate_s
    what: the learner's final offline checkpoint read with the navigator off (actor alone, same weights), and both starts
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  M=/home/yezus/agent/runs/lab/Q3-squirrel-map/20261028-120647
  C="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --nav 0.8 --load-replay 0"
  B="--old 0.5 --ratio 8 --envs 32 --minutes 30 --restart-every 3 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C --offline 1500 --offline-beta 0 --keep 1 --surgery-every 500 --ckpt $M/learn/learner.pt --device cuda:0 > ../learn_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch_actor --ref learn_actor=../learn/parent.pt --envs 48 --minutes 3 --device cuda:0 --gpus 0 --seed 9001 --plan 1 --stick 0.75 --nav 0 > ../watch_actor.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C $B --ckpt ../learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1) &
  p1=$!
  sleep 60
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C --shuffle 1 --offline 1500 --offline-beta 0 --keep 1 --surgery-every 500 --ckpt $M/twin/learner.pt --device cuda:1 > ../twin_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C $B --shuffle 1 --ckpt ../twin/parent.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1) &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --envs 48 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**After R171.** Q3-squirrel-map showed the map learns the layout from movement alone (held-out map distance to the
remembered entry states falls from about 13 at 60 s before an arrival to 0.7 at 2 s; rank correlation with time to arrival
0.25 -> 0.37) and that steering by it pulls bodies to the castle door (door stage 8 of 48 at 2000 updates, median closest approach
1,445 units, best of every read so far), but the navigator knew nothing about death: its progress targets excluded windows with a
death, so near the door it took the straight line into the moat (19 deaths, water share 0.49) and in live practice it drowned
bodies (12 deaths and no arrival in 8.4 body-h). Two changes:

- **Death-aware choice.** A candidate press whose 0.8 s window contains a sensed death gets progress -2 (worse than any movement),
  and a second head regresses each candidate press's exact discounted return of own sensed events (deaths -1, arrivals +1,
  gamma 0.997, credit cut at deaths) and is added to the score, so presses that tend to drown lose even when they point at the door.
- **Commitment.** The navigator decides every 8 ticks (the critic's horizon) and holds its press exactly in between; random holding
  no longer overrides its decisions (the 09-29 lesson: committing 8 ticks per plan was best). Its decisions stay imitable by the
  actor (distilling planned behaviour into habit); its held ticks are not.

Toy and integration tests pass (16 in couch/tests/test_squirrel.py).
