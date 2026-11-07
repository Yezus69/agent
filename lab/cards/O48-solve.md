---
id: O48-solve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: R463's writer credited only the 3 s before a HUD pay or a death (4,718 of 173,993 decisions on O39's replay) and its fast layer carries no action signal that holds on other bodies (held-out correlation with the critic's advantage -0.001, its shuffled twin 0.007). Grading every decision by a closed-form least-squares critic of the same pays, re-grading old decisions whenever the critic changes, and solving a natural-gradient correction over the state and 2,048 random features of it, carries one (0.068 against 0.001 shuffled on the same replay). So within 60 lock-step minutes the agent learns moves that pay where they pay and collects more coins than the same learner whose decisions are credited with another body's pays and TD errors
falsifier: in minutes 30-60 the solve arm collects coins per body-h no more than 15 percent above the shuffled arm; or an instrument failure (a crash, no solve, a zero fast layer, the critic's state values flat, ms per tick above 120)
primary: coins per body-h in minutes 30-60, solve arm against shuffled arm (same start network, seed 9191, lock-step, 32 bodies each). Reference at the same seed and start, R463: the old writer 26.1, its shuffled arm 22.4. Beside it deaths per body-h, pound landings on the Chain Chomp's post and seconds on its top (scripts/post_read.py, telemetry for evaluation only), stars, course share, still share, the fast layer's logit change and the critic's value spread
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 60 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  F="--frozen 1 --envs 32 --minutes 60 --seed 9191 --archive 1 --ckpt $S --ev-pay 0 --write 100 --write-progress 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/solve --device cuda:0 --gpus 0 $F > $LAB_RUN/solve.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuffled --device cuda:1 --gpus 1 $F --write-shuffle 1 > $LAB_RUN/shuffled.log 2>&1 &
  wait
  for r in solve shuffled; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-07 09:40, 0 Codex. No learner process, no gradient step, no LLM: the network is the start network, only its fast policy layer
is solved in closed form every 10 s. One change against O45-hud (R463): the learning rule. The outcomes are the same (HUD coins
and stars +, deaths -).

Offline on O39's control replay (22 bodies learn, 10 held out, scratchpad off/stream.py): the streamed critic predicts held-out
33-s returns at r 0.78 (HUD and deaths only; 0.80 with all own pays) and death within 10 s at AUC 0.98. Tests in
couch/tests/test_one.py fail if a pay credits a later decision, if a 10-s-late death misses its decision, if a forced move is
pushed, if the shuffled control gets the real credit, if the critic term that re-grades old decisions is dropped, or if the
solved layer does not survive save and load. Injected off-by-one and shortcut-to-the-present bugs each fail two or three of them.
