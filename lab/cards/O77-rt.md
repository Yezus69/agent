---
id: O77-rt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: If the practice engine ranked by the own-star precursor sends bodies to the Chain Chomp's area in lock-step (O76-swap), it does so in real time too (H5) - with the same frozen weights and sense, paced at 10 Hz on the 4090s, it spends more course time within 1,000 units of the post and pounds it more per course body-h than the same agent with its usual progress sense, with frame-to-pad latency reported
falsifier: an instrument failure (a crash, late decisions above 2 percent, frame-to-pad p95 above 150 ms), or no effect - the prog arm's share of course time within 1,000 units of the post (telemetry, evaluation only) at most 1.25 times the base arm's and its post pounds per course body-h with a 90 percent window-bootstrap CI that includes 1.0
primary: share of course time within 1,000 and 300 units of the post and post pound landings per course body-h, prog vs base, real time (scripts/arm_compare.py); late decisions and frame-to-pad latency (H5); releases and HUD stars as diagnostics
base_rate: real time pounds 18-22 per 40 body-h (R483); course time within 1,000 units 14.5 percent (R495)
base_rate_source: R483
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  P=/home/yezus/agent/runs/lab/precursor-2026-11-08/v2/precursor.pt
  F="--frozen 1 --rt 1 --envs 24 --minutes 100 --seed 7451 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $B/net.pt --star-window 12000 --lost-s 1000000 --precursor $P --precursor-pay 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/prog --device cuda:0 --gpus 0 $F --precursor-progress 1 > $LAB_RUN/prog.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/base --device cuda:1 --gpus 1 $F > $LAB_RUN/base.log 2>&1 &
  wait
  for r in prog base; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
  ~/venvs/gpu/bin/python scripts/arm_compare.py --a $LAB_RUN/post_read_prog.json --b $LAB_RUN/post_read_base.json > $LAB_RUN/compare.json 2>&1
---
11-09 night, 0 Codex, no teacher, judge or LLM. Written before O76-swap's verdict; launched only if O76 passes its own
falsifier. Real time (H5) on the two 4090s, at most 24 bodies and two arms (R475); both arms frozen, lost resets off, the same
precursor (v2) loaded in both so the only difference is which sense ranks the practice engine's frontier.
