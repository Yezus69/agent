---
id: O45-hud
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: O44-write (R462) wrote 98 percent progress records, which only say keep moving, and two defects of mine blurred it (the target compared the executed pad with the policy instead of the distribution it was drawn from, and the control credited held ticks). With both fixed and only what the agent senses on its own HUD written - a coin or star +, a death - - the fast layer learns which move pays at the places it pays, so the agent collects more coins and dies less as it plays than when the same writes go to random decisions of its own
falsifier: in minutes 30-60 the writing arm collects coins per body-h no more than 15 percent above the shuffled arm and dies per body-h no less than 10 percent below it; an instrument failure (a crash, no solve, a zero fast layer, under 1,000 credited decisions)
primary: coins per body-h in minutes 30-60, writing arm against shuffled arm (same start network, seed 9191, lock-step, 32 bodies each; O44's shuffled arm 21.5 coins and 16.1 deaths per body-h over the same minutes); beside it deaths per body-h, course share, post-top lives, pound landings, still share, credited decisions and where the fast layer moved the policy (scratchpad where_changed.py)
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 4 --write-progress 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/write --device cuda:0 --gpus 0 $F > $LAB_RUN/write.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in write shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 07:45, 0 Codex. O44's design with the two defects fixed (tests in couch/tests/test_one.py fail on each) and progress
records left out, so the writes carry only HUD outcomes and deaths. No learner process, no gradient step, no LLM.
