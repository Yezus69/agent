---
id: O27-coach
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With Terra asked only for what the agent cannot yet sense itself (--ask-gate, where a quiet try is sent while the agent's own event sense still misses the steps Terra verifies, a claimed try while its own claims still fail, else at a 5 percent audit share; checks at most 10 per minute, reviews 8 lives per 10 minutes), 110 live minutes from the start network with consolidated act values (O26-dream2) resumed on O13-train teach the agent that the Chain Chomp post's top is worth reaching and pounding - on a fixed probe of a held-out replay the agent's own progress sense, critic or act values start to tell the top from beside it - while Terra's calls per body-hour fall as the agent's own sense takes over
falsifier: at the 60-minute read (checkpoint ckpt_u* of minute 60 on scripts/probe_top.py) none of - progress AUC on top vs beside at least 0.60 (start 0.52), critic value on top minus beside at least 0.25 (start 0.07), act-value trigger rate on the top at least twice the rate beside (start 0.05 vs 0.11) - then the run is stopped; LLM calls per body-hour not lower in the last 30 live minutes than in the first 30; a crash, NaN, no learner updates, no Terra answers; frontier tries above 200 per minute after minute 3
primary: probe_top.py at 30, 60 and 110 minutes against the start; LLM calls per body-hour per 30 minutes; the gate's recall and precision; verified pounds; beside them pound landings on the post, post-top episodes and lives reaching 300 u per course body-h (telemetry, evaluation only), still_read, the surgery
max_hours: 2
codex_budget_pct: 5
p_success: 0.35
stop: the 60-minute probe rule above, instrument failures; the meter cap (--judge-cap 82) ends Terra's calls, not the run; then the frozen read (no LLM) of the end network decides whether gameplay improved
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=$(ls -d /home/yezus/agent/runs/lab/O26-dream2/*/ | tail -1)dream.pt
  D=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  cp -r /home/yezus/agent/runs/core/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 110 --ckpt $S --resume-from $D --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 761 --check-rate 10 --ask-gate 1 --ask-min 0.05 --judge-review 8 --judge-every 600 --judge-zoom 1 --judge-cap 82 --q-go 0.19 --mem 1 --archive 1 --saves $LAB_RUN/saves --bar-from $D/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/probe_top.py --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/probe_top.json 2>&1
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/learn/net.pt --device cuda:1 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 evening, on the owner's 'go' with his conditions: Codex only where it teaches, the agent relying on it less over time,
and the trained agent playing with no LLM at all (the frozen read after this run is that test; frozen play never calls Terra).
The probe and its stop rule were fixed before launch from the start network's own reading of 222 on-top, 500 beside and 500 far
moments of the held-out O18-dense replay (telemetry labels those classes, for evaluation only). Today's diagnosis: the post area
is valued at -0.5 by the critic, the progress sense cannot tell the top from beside it, and screened checks kept Terra away from
the pounds; this run asks Terra for exactly what the agent cannot yet tell.
