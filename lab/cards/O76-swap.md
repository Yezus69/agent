---
id: O76-swap
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent already commutes to remembered frontier spots and practises there, but its frontier is ranked by a progress sense that is flat inside its own star lives. Ranked instead by the precursor sense learned from its own star windows (how soon its own HUD star followed), the same frozen practice engine sends bodies to where their stars came from - the Chain Chomp's area and the star - so they spend more course time there and pound the post more per course body-h than with the precursor's coefficients shuffled or with the usual progress sense
falsifier: an instrument failure (a crash, ms per tick above 120, a frontier with no spots or goals, any lost reset), or no effect - pooled prog arms vs pooled control arms (rand_a, base_b), post pounds per course body-h with a 90 percent window-bootstrap CI that includes 1.0 and share of course time within 1,000 units of the post (telemetry, evaluation only) at most 1.25 times the controls'
primary: post pound landings per course body-h and share of course time within 1,000 and 300 units of the post, prog arms pooled vs control arms pooled and each seed's pair (scripts/arm_compare.py); releases, seconds from release to star and HUD stars per body-h as diagnostics
base_rate: course time within 1,000 units 14.5-14.7 percent, post pounds 0.89-0.96 per course body-h, releases 3-7 per 90 course body-h
base_rate_source: R495
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v2/precursor.pt
  F="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --star-window 12000 --lost-s 1000000 --precursor $P --precursor-pay 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog_a --device cuda:0 --gpus 0 --seed 7441 --archive 1 $F --precursor-progress 1 > $LAB_RUN/prog_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_a --device cuda:1 --gpus 1 --seed 7441 --archive 1 $F --precursor-progress 1 --precursor-rand 1 > $LAB_RUN/rand_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog_b --device cuda:2 --gpus 2 --seed 7442 $F --precursor-progress 1 > $LAB_RUN/prog_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base_b --device cuda:2 --gpus 2 --seed 7442 $F > $LAB_RUN/base_b.log 2>&1 &
  wait
  for r in prog_a rand_a prog_b base_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_a.json $LAB_RUN/post_read_prog_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_base_b.json > $LAB_RUN/compare.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_a.json --b $LAB_RUN/post_read_rand_a.json > $LAB_RUN/compare_a.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_b.json --b $LAB_RUN/post_read_base_b.json > $LAB_RUN/compare_b.json 2>&1
---
11-09 night, 0 Codex, no teacher, judge or LLM. Why: the precursor is real (held-out AUC 1.0) but neither a 3-s plan (R495)
nor, so far, a per-tick reward (O74, interim: both arms learned caution) carried bodies across the ~85 percent of the course
where it is flat. The practice engine already does long trips: it remembers frontier spots, picks reachable ones above the
body's own level, returns to them with goal-conditioned plans and practises there. Its spots are ranked by the progress sense,
which is flat inside star lives (O76-trace notes); the swap (8b5ece37) ranks them by the precursor instead. Lost resets are off
in every arm (--lost-s 1000000) because the precursor is near zero over most of the course. All frozen: the claim, if any, is
"the sense learned from own stars, used by the agent's own practice engine", read off with no learning in the run.
