---
id: O54-hour3
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: In R471 the closed-form actor-critic, learning only from the HUD coin and star counts it reads off its own screen, no teacher and no LLM, pounded the Chain Chomp's post at 2.1 times the start network's rate in its second hour and took the Chomp's star, but the copy frozen after its first hour did not (1.15 times). Its pound rate rose within each hour (hour 1 0.45 -> 0.69, hour 2 0.48 -> 0.86 per body-h from the first to the second half), so the policy at the end of hour 2 is the better one. If so, the learner frozen after two hours pounds the post more than the start network, and a third continuing hour keeps the gain
falsifier: over the hour the two-hour frozen copy's pound landings per body-h on the post are at most 1.3 times the frozen start network's at seed 9393; or an instrument failure (a crash, the resumed writer not solving from its first window, ms per tick above 120)
primary: pound landings on the post per body-h over the hour (telemetry for evaluation only, scripts/post_read.py), the learner frozen after two hours (O53's solve net.pt, no writes) against the start network, seed 9393, lock-step, 32 bodies each. Beside it the continuing arm (third hour of the same statistics), the continuing shuffled arm, lives with 2 and 3 pounds, stars, coins and deaths per body-h, post-top seconds
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  P=/home/yezus/agent/runs/lab/O53-hour2/20261107-222006
  F="--frozen 1 --envs 32 --minutes 60 --seed 9393 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/hour2 --device cuda:1 --gpus 1 $F --ckpt $P/solve/net.pt --write 0 > $LAB_RUN/hour2.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/frozen --device cuda:2 --gpus 2 $F --ckpt $S --write 0 > $LAB_RUN/frozen.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F --ckpt $P/solve/net.pt --write 1000 --write-from $P/solve/writer.pt > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:2 --gpus 2 $F --ckpt $P/shuffled/net.pt --write 1000 --write-shuffle 1 --write-from $P/shuffled/writer.pt > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in hour2 frozen solve shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 night, 0 Codex, no teacher (the owner, 11-07). One change against O53-hour2 (R471): the frozen copy is the one after two
hours, and every arm moves to seed 9393. The two-hour copy and the continuing arm have a 4090 each; the start network and the
shuffled arm share the PRO 5000. Rates are per body-h.
