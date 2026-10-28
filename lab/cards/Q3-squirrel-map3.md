---
id: Q3-squirrel-map3
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: With the outcome head reduced to a veto (a candidate press predicted to return below -0.3 loses 2, otherwise the press that shrinks map distance to the nearest remembered first-arrival state fastest is chosen and committed for 8 ticks), the navigator on Q3-squirrel-map2's trained weights keeps R171's pull to the castle door without its drownings and enters the castle from power-on more often than the same weights acting from the actor alone and than the twin's navigator aimed at random remembered states; live practice from there raises entries further.
falsifier: In frozen lock-step reads from power-on (navigator on 80% of decisions at depth 0, presses held at 0.75 on actor ticks, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), map2's three learner checkpoints pooled enter the castle before a first death in at most 4 of 144 bodies, or in no more than the twin's three pooled plus 4, or the final learner checkpoint enters no more often with the navigator than without plus 3 of 48; or reads average more than 10 deaths per 48 bodies.
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it the door stage, deaths, water share, median closest door approach, stick entropy; in the live phase the agent's own sensed arrivals and deaths per body-hour.
base_rate_source: R172
base_rate: 0
effect: R171's death-blind navigator reached the door in 8 of 48 bodies at one checkpoint with 19 deaths; R172's additive outcome term removed deaths and steering (door 3 and 1 of 48, stick entropy 0.1-0.3).
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 1.25
stop: The cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: Q3-squirrel-map2 learn checkpoints u15625, u16125 and its final offline weights (map, progress critic with the death-aware target, outcome head, goals), read with the veto navigator and the final weights also with the navigator off; then 30 live minutes from the final weights (32 bodies, restart every 3 game-minutes, split learner, half of each batch from the stores)
  - name: control
    what: Q3-squirrel-map2 twin checkpoints u15721, u16221 and its final offline weights, its navigator aimed at random remembered states, identical reads and live schedule
  - name: frozen
    baseline: squirrel_imitate_s
    what: the learner's final weights with the navigator off (actor alone)
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  M=/home/yezus/agent/runs/lab/Q3-squirrel-map2/20261028-123004
  C="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --nav 0.8 --load-replay 0"
  B="--old 0.5 --ratio 8 --envs 32 --minutes 30 --restart-every 3 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  W="--envs 48 --minutes 3 --seed 9001 --plan 1 --stick 0.75"
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch_refs --ref learn_a=$M/learn/ckpt_u15625.pt,twin_a=$M/twin/ckpt_u15721.pt,learn_b=$M/learn/ckpt_u16125.pt,twin_b=$M/twin/ckpt_u16221.pt $W --device cuda:2 --gpus 2 > ../watch_refs.log 2>&1 &
  r1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch_final --ref learn_final=$M/learn/parent.pt,twin_final=$M/twin/parent.pt $W --device cuda:0 --gpus 0 > ../watch_final.log 2>&1 &
  r2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch_actor --ref learn_actor=$M/learn/parent.pt $W --nav 0 --device cuda:1 --gpus 1 > ../watch_actor.log 2>&1 &
  r3=$!
  wait $r1
  wait $r2
  wait $r3
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C $B --ckpt $M/learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C $B --shuffle 1 --ckpt $M/twin/parent.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin $W --device cuda:2 --gpus 2 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R171: the place map learns the layout and its death-blind navigator pulled bodies to the castle door (8 of 48 at one
checkpoint) but drowned them in the moat. R172: adding each press's mean outcome to the navigator's score removed the deaths but
also the steering, because that head is trained only on presses that were taken and favours common presses from successful
stored approaches over any progress difference (stick entropy 0.1). Here it only vetoes presses it predicts to end in a likely
death; otherwise the choice is the press that shrinks map distance fastest (with R172's death-aware progress target, -2 for a
press whose 0.8 s window contained a death). The checkpoints were trained in Q3-squirrel-map2; only how the navigator combines
its two heads changes, so they are read again first, all on idle GPUs in parallel, before live practice.
