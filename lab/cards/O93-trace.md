---
id: O93-trace
question: Q4
kind: instrument
author: claude-fable-5-2
charter: 339cbdd1c1be
hypothesis: The held-decision learner runs on real play from O90's pooled start - the critic solves and its value reaches the switch gate, held decisions are credited, the two halves of the bodies each form a step, steps are written only as far as the halves agree and add up, the shuffled twin's halves do not agree, and the frozen-actor twin's layer does not move
falsifier: a crash; ms per tick above 150; no solves or no steps in the learn arm after minute 3; a learn-arm agreement that is not above the shuffled twin's over minutes 3-12; a hold arm whose policy layer moved; a gate with no spread (gate_sd 0) after warm-up
primary: write.steps, write.agree (learn vs shuf), write.logit_rms and tempo_rms, bout.switch and gate_sd, ms per tick (run logs)
base_rate: none - a new code path; O85's lifetime writer reached logit RMS 0.77 in 82 minutes
base_rate_source: R510
max_hours: 1
codex_budget_pct: 0
p_success: 0.75
stop: instrument failures only; the planned end at 12 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O90-gen1/20261109-133559/start
  for f in net.pt writer.pt novelty.pt; do test -f $S/$f || { echo "missing $S/$f"; exit 1; }; done
  L="--frozen 1 --envs 32 --minutes 12 --seed 9411 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 1000 --novelty-reward 0.001 --novelty-space state --lost-s 1000000 --ckpt $S/net.pt --write-from $S/writer.pt --novelty-from $S/novelty.pt --plan off --bout 0.25 --write-lam 0.8 --write-cap 3.0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --device cuda:0 --gpus 0 $L > $LAB_RUN/learn.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 $L --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/hold --device cuda:2 --gpus 2 $L --write-step 0 > $LAB_RUN/hold.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/move_read.py $LAB_RUN/learn $LAB_RUN/shuf $LAB_RUN/hold > $LAB_RUN/move.json 2>&1
---
11-09 evening, owner override D062. 0 Codex, no teacher, judge or LLM, no planner. R516: holding the old habit longer does
not make it travel; the habit is mostly in-place acts, and the lifetime-average writer can only nudge it (logit RMS at most
1.0 from the start, the size of the average gradient). This traces the learner built to change the habit (Bouts,
scripts/one.py): each drawn pad is one decision, credited across its whole hold (the trace fades once per later decision,
not per tick); the actor's statistics are a 10-minute window, so the gradient is the current policy's; every solve takes a
step and steps add up; a step is written only as far as two independent halves of the bodies agree on it (credit that does
not replicate is noise and is not kept); the switch chance is a learned logit shifted by the critic's recent surprise. The
innate switch chance 0.25 per tick keeps the 0.4-s hold of the old frozen reads, since longer holds cost course time
(R516). Rarity of place pays as in O85/O90 (0.001 per SD per tick), coins 0.1, a star 50, deaths 0.
