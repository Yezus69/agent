---
id: O78-swap2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The own-star precursor values the result of the decisive act, not the act (it reads 0.09 while bodies pound the post before a release and 0.55 just after), so steering by it sent bodies past the post (R499). Its sudden rises mark the agent's own subgoal events - they found every telemetry-confirmed Chomp release - and a second sense that predicts the next such event rises before releases. Ranking the frozen practice engine's frontier by that second sense sends bodies to the post and has them practise there, so they get on top of the post and pound it more per course body-h than with the second sense's coefficients shuffled or with the usual progress sense
falsifier: an instrument failure (a crash, ms per tick above 120, a frontier with no spots or goals, any lost reset), or no effect - pooled prog arms vs pooled control arms (rand_a, base_b), post pounds per course body-h with a 90 percent window-bootstrap CI that includes 1.0 and stake-top episodes per course body-h at most 1.25 times the controls'
primary: post pound landings and stake-top episodes per course body-h (telemetry, evaluation only), prog arms pooled vs control arms pooled and each seed's pair (scripts/arm_compare.py); releases, seconds from release to star and HUD stars per body-h as diagnostics
base_rate: post pounds 1.17-1.30 per course body-h, stake-top episodes 5.4-5.8 per course body-h, releases 4-11 per 75 course body-h
base_rate_source: R499
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/jump_v3/precursor.pt
  test -f $P || { echo "missing $P"; exit 1; }
  F="--frozen 1 --envs 32 --minutes 100 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --star-window 12000 --lost-s 1000000 --precursor $P --precursor-pay 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog_a --device cuda:0 --gpus 0 --seed 7471 --archive 1 $F --precursor-progress 1 > $LAB_RUN/prog_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/rand_a --device cuda:1 --gpus 1 --seed 7471 --archive 1 $F --precursor-progress 1 --precursor-rand 1 > $LAB_RUN/rand_a.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog_b --device cuda:2 --gpus 2 --seed 7472 $F --precursor-progress 1 > $LAB_RUN/prog_b.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base_b --device cuda:2 --gpus 2 --seed 7472 $F > $LAB_RUN/base_b.log 2>&1 &
  wait
  for r in prog_a rand_a prog_b base_b; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_a.json $LAB_RUN/post_read_prog_b.json --b $LAB_RUN/post_read_rand_a.json $LAB_RUN/post_read_base_b.json > $LAB_RUN/compare.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_a.json --b $LAB_RUN/post_read_rand_a.json > $LAB_RUN/compare_a.json 2>&1
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog_b.json --b $LAB_RUN/post_read_base_b.json > $LAB_RUN/compare_b.json 2>&1
---
11-09 early morning, 0 Codex, no teacher, judge or LLM. Exploratory: the second sense was found after looking at the night's
data (FAILED.md, R499 notes), so this card tests a hypothesis the data suggested, on new seeds. Its launch lines are set before
its final fit (04:20): scripts/precursor_jump.py refit on every star window so far including O72's must keep median held-out
AUC event-within-a-minute vs never >= 0.65 and pre-release vs rest >= 0.6, and its detector must find >= 80 percent of
telemetry releases with >= 80 percent of its events on a release (jump_v2 on 16 windows: 0.73, 0.64, 13 of 13, 13 of 14).
Telemetry is used only to evaluate the detector and the sense, never to fit or label. Same layout as O76 (R499), lost resets
off in every arm.
