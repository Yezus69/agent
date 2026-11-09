---
id: O73-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Animals learn long chains from rare rewards because the states that came before a reward become valuable themselves (conditioned reinforcement), and a planner can steer by such a value at once. A linear precursor sense fit offline on the agent's own star windows (how soon its own HUD star followed each of its trunk states, validated leave-one-star-out), used by the frozen agent's planner as the imagined 3-s rise of the sense, makes it reach the Chain Chomp's post and pound it more per course body-h than the same frozen agent with the sense's coefficients shuffled; and the same sense paid to the closed-form learner moves the learner's play the same way against its plain twin
falsifier: an instrument failure (a crash, ms per tick above 120, plan_prec spread 0 in the plan arm, no precursor pay or no solves in the write arm), or the sense does not move play - the plan arm's post pounds per course body-h over its 90 percent window bootstrap CI against the rand arm includes 1.0 and its near-post share (course time within 300 units of the post, telemetry, evaluation only) is at most 1.25 times rand's; for the write arm, its near-post share over live minutes 50-100 is at most 1.25 times plain's
primary: post pound landings per course body-h and near-post share (telemetry, evaluation only), plan vs rand over the whole run (both frozen) and write vs plain over the second half (both learning); releases (lives with 3 post pounds) and HUD stars per body-h as diagnostics (scripts/arm_compare.py)
base_rate: post pounds 0.76-0.89 per course body-h, near-post share 3.8-4.2 percent, releases 2-3 per 100 body-h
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
  F="--frozen 1 --envs 32 --minutes 100 --seed 7411 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --star-window 12000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plan --device cuda:0 --gpus 0 --archive 1 $F --write 0 --precursor $P --precursor-pay 0 --precursor-plan 0.1 > $LAB_RUN/plan.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand --device cuda:1 --gpus 1 --archive 1 $F --write 0 --precursor $P --precursor-pay 0 --precursor-plan 0.1 --precursor-rand 1 > $LAB_RUN/rand.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/write --device cuda:2 --gpus 2 $F --write 1000 --write-from $B/writer.pt --precursor $P --precursor-pay 5 > $LAB_RUN/write.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plain --device cuda:2 --gpus 2 $F --write 1000 --write-from $B/writer.pt > $LAB_RUN/plain.log 2>&1 &
  wait
  for r in plan rand write plain; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_plan.json --b $LAB_RUN/post_read_rand.json > $LAB_RUN/compare_plan_rand.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_write.json --b $LAB_RUN/post_read_plain.json --half 1 > $LAB_RUN/compare_write_plain.json 2>&1
---
11-08 night, 0 Codex, no teacher, judge or LLM. Why: R486 found the genomes too weak for selection over about 15 stars a
night, and a star still pays the 33-s critic only for the last half-minute before it. The precursor turns each own star into a
value for every state that led to it. It is general: "the states that came before my own reward" names no game, object or place.

The sense: scripts/precursor.py on the night's star windows (O68 on: the star-taker's trunk states with label exp(-time to its
star / tau); two random other bodies' and its own earlier lives' states as zeros), fit on fast_x of the merged net, the same
features the learner uses. Launched only if its leave-one-star-out reads pass, set before the fit (21:50): median AUC last
minute vs other bodies >= 0.85, last minute vs own earlier lives >= 0.75, Spearman of the sense with nearness to the star inside
the star life >= 0.3, rise last minute minus the life's early half > 0.1 (runs/lab/precursor-2026-11-08/v1/precursor.json).

Arms, all seed 7411. plan and rand (the 4090s, matched): the merged net frozen (--write 0), its planner adding 0.1 times each
candidate's imagined 3-s rise of the sense, centred across its 64 candidates and read in units of its own running typical spread (6daed956); rand has the same coefficients shuffled. The weight 0.1 makes the
term's typical spread about the planner's own (plan_m 0.07-0.13, O73-trace2, O73-trace3). write and plain (the PRO 5000, matched): the closed-form
learner continuing R474's merged statistics, write also paid 5 times the discounted rise of the sense inside each life (R487;
a critic that learns minus 5 phi cancels this pay, so it is the weaker lever). Every arm records star windows for the next fit.
Tau, set before the fit: 6000 ticks (10 min) if it passes the four reads, else 1800 (3 min); the 10-min label grades the walk to the post, the exposure R486 found short.
