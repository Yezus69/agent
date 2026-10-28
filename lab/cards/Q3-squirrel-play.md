---
id: Q3-squirrel-play
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: The complete squirrel loop makes a better Mario - after dreaming over its own 740 stored body-h (the 6000-update parents of R155) it plays further into the game from power-on than its untrained birth copy, and after one more hour of live lock-step learning it plays further than its parent, while the twin whose reward targets come from a pool independent of its batches does not improve the same way.
falsifier: In frozen real-time reads from power-on (8 bodies x 20 min each, new seed 9001, same seed for every player), scored only by the evaluator from telemetry written for scoring, the parent's bodies do not reach a deeper ladder stage (castle, painting room, Bob-omb Battlefield) than birth's, or learn's final checkpoint does not reach deeper stages or reach them faster than the parent, or the twin's final checkpoint matches learn's. With 8 bodies per player this is a first look, not a sized verdict.
primary: Per player, bodies reaching each ladder stage within 20 min and seconds to first reach (scripts/ladder.py on the read's telemetry), deaths per minute alive; looked-at sheets. Surgery and live logs as diagnostics. Instrument only; it cannot pass a rung.
base_rate_source: R150
base_rate: 0
effect: First look; R150's frozen goal/pointer stack reached a course in 1 of 8 bodies (shuffled arm) and the castle before a first death in 0-3 of 8.
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 2
stop: The 2 h cap. Earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: squirrel S resumed from R155's parent (cuda:0), 60 min of live lock-step learning, 16 bodies rendering on GPU 2, goals and planning on, then read frozen
  - name: control
    what: the twin resumed from its own R155 parent (cuda:1), identical except pooled reward targets; read frozen after the same hour
  - name: capacity
    what: squirrel M resumed from its R155 parent (cuda:2); read frozen after the hour
  - name: frozen
    baseline: squirrel_parent_s
    what: R155's learn parent (dreamed only, no live play), read frozen beside the others; its untrained birth copy squirrel_birth_s is read too
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  W=/home/yezus/agent/runs/lab/Q3-squirrel-whole/20261027-211602
  P="--offline 0 --old 0.5 --focus 0.25 --batch 16 --ratio 32 --envs 16 --gpus 2 --minutes 60 --restart-every 30 --marks 2,5,10 --seed 21 --labels $L --plan 32 --goals 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $P --ckpt $W/learn/parent.pt --device cuda:0 > ../learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $P --ckpt $W/twin/parent.pt --shuffle 1 --device cuda:1 > ../twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn_m $P --ckpt $W/learn_m/parent.pt --size M --device cuda:2 > ../learn_m.log 2>&1 &
  wait
  Q="--rt 1 --frozen 1 --envs 8 --minutes 20 --gpus 2 --seed 9001 --labels $L --archive 0 --goals 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_birth $Q --ckpt $W/learn/birth.pt --device cuda:0 > ../read_birth.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_parent $Q --ckpt $W/learn/parent.pt --device cuda:0 > ../read_parent.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn $Q --ckpt ../learn/learner.pt --device cuda:1 > ../read_learn.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_twin $Q --ckpt ../twin/learner.pt --device cuda:1 > ../read_twin.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../read_learn_m $Q --ckpt ../learn_m/learner.pt --size M --device cuda:2 > ../read_learn_m.log 2>&1 &
  wait
  for k in birth parent learn twin learn_m; do ~/venvs/gpu/bin/python scripts/ladder.py ../read_$k --hours wall --out ../ladder_$k.json --sheet ../sheet_$k.jpg > ../ladder_$k.log 2>&1 || true; done
---

**Why.** The owner: the end result must be a better Mario that progresses in the game, not a loss going down. R154/R155 showed
every learning link alive in surgery; this card asks the game. Frozen reads use the real-time fleet with H5 timing logged
(capture-to-pad), new seeds and the same seed for every player; telemetry is written only for the evaluator. Everything else
(signals, senses, constraints, prior art) as in Q3-squirrel-whole (R155) with the import fixed and a 300-tick fake-game test of
the live loop with goal memory, injected arrivals, deaths and a game over (couch/tests/test_squirrel.py).

**Reference play.** R150 (frozen goal/pointer stack with Haiku goals, 8 bodies x 20 min): castle before a first death 0-3 of 8,
a course only once (1 of 8, shuffled arm), 0 stars. R045 (f5_sol thinker off, 40 min): painting room 8 of 32, Bob-omb Battlefield 0
of 32.
