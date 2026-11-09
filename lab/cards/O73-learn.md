---
id: O73-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Animals learn long chains from rare rewards because the states that came before a reward become valuable themselves (conditioned reinforcement), and a planner can steer by such a value at once. A linear precursor sense fit offline on the agent's own star windows (how soon its own HUD star followed each of its trunk states, validated leave-one-star-out), used by the frozen agent's planner as the imagined 3-s rise of the sense, makes it spend more of its course time in the Chain Chomp's area and pound the post more per course body-h than the same frozen agent whose sense has its coefficients shuffled
falsifier: an instrument failure (a crash, ms per tick above 120, plan_prec spread 0 in a plan arm), or the sense does not move play - pooled over both seeds, the plan arms' post pounds per course body-h over the rand arms' has a 90 percent window-bootstrap CI that includes 1.0, and their share of course time within 1,000 units of the post (telemetry, evaluation only) is at most 1.25 times the rand arms'
primary: post pound landings per course body-h, plan arms pooled vs rand arms pooled, both frozen, whole runs (scripts/arm_compare.py); beside it the share of course time within 300 and within 1,000 units of the post; releases (lives with 3 post pounds), seconds from release to star (post_read after_release) and HUD stars per body-h as diagnostics
base_rate: post pounds 0.76-0.89 per course body-h, course time within 300 units 3.8-4.2 percent, releases 2-3 per 100 body-h
base_rate_source: R486
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v1/precursor.pt
  test -f $P || { echo "missing $P"; exit 1; }
  F="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --star-window 12000 --precursor $P --precursor-pay 0 --precursor-plan 0.1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plan_a --device cuda:0 --gpus 0 --seed 7411 --archive 1 $F > $LAB_RUN/plan_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_a --device cuda:1 --gpus 1 --seed 7411 --archive 1 $F --precursor-rand 1 > $LAB_RUN/rand_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plan_b --device cuda:2 --gpus 2 --seed 7412 $F > $LAB_RUN/plan_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_b --device cuda:2 --gpus 2 --seed 7412 $F --precursor-rand 1 > $LAB_RUN/rand_b.log 2>&1 &
  wait
  for r in plan_a rand_a plan_b rand_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_plan_a.json $LAB_RUN/post_read_plan_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_rand_b.json > $LAB_RUN/compare.json 2>&1
---
11-08 night, 0 Codex, no teacher, judge or LLM. Why: R486 found the genomes too weak for selection over about 15 stars a
night, and a star still pays the 33-s critic only for the last half-minute before it. The precursor turns each own star into a
value for every state that led to it. It is general: "the states that came before my own reward" names no game, object or place.

The sense: scripts/precursor.py on the night's star windows (O68 on: the star-taker's trunk states with label exp(-time to its
star / tau); two random other bodies' and its own earlier lives' states as zeros), fit on fast_x of the merged net. Launched
only if its leave-one-star-out reads pass, set before the fit (21:50): median AUC last minute vs other bodies >= 0.85, last
minute vs own earlier lives >= 0.75, Spearman of the sense with nearness to the star inside the star life >= 0.3, rise last
minute minus the life's early half > 0.1 (runs/lab/precursor-2026-11-08/v1/precursor.json). Tau, set before the fit: 6000
ticks (10 min) if it passes the four reads, else 1800 (3 min); the 10-min label grades the walk to the post, the exposure R486
found short. A contact sheet of a held-out star life (3-window fit, 22:20) read 0.4-0.57 at the Chomp's walls and gate and
0.61-0.65 with the Power Star on screen in the last 2 minutes.

Arms (all frozen, --write 0): the merged net (R474) with its planner adding 0.1 times each candidate's imagined 3-s rise of the
sense, centred across its 64 candidates and read in units of its own running typical spread (6daed956, R489); rand has the same
coefficients shuffled, so it perturbs the planner by the same amount with no learned direction. Seeds 7411 (the 4090s) and
7412 (the PRO 5000), each pair matched in speed. Imagination ignores presses (R449-R452), so the term steers the stick only.
The paid-learner pair was dropped before launch for a second plan-rand pair: a critic cancels a potential-shaped pay (R487).
Every arm records star windows for the next fit.
