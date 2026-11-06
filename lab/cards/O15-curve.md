---
id: O15-curve
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The complete system gets better from 100 minutes of its own play with Terra teaching - frozen, no LLM, from power-on on new saves in real time with its own pay reaching practice, O15-on's end network pounds the post more per body-hour than the network it started from (O13-train's end, R412's best), and its 45-minute checkpoint lies between them - a learning curve of three frozen points
falsifier: Read after 100 live minutes per arm by frozen_read.py, post_read.py and top_read.py (telemetry for evaluation only) - O15-on's end network's pound landings on the post per body-hour not above the start network's (one-sided Poisson rate test, p < 0.05); or an instrument failure - late pads at or above 5 percent of body-ticks after the first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, O15-on's end vs the start network; beside it the 45-minute checkpoint, lives on the post top, stays on the top and their landing and crouch-first shares, releases, stars, castle and course reach
max_hours: 2
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned read is frozen_read.py, post_read.py and top_read.py after 100 live minutes per arm, then contact sheets of the stays on the post top
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ON=$(ls -d /home/yezus/agent/runs/lab/O15-on/*/ | tail -1)
  MID=$(ls ${ON}learn/ckpt_u*.pt | sort -V | sed -n 4p)
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  echo "end ${ON}learn/net.pt mid $MID start $NET" > $LAB_RUN/arms.txt
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9106 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/end --ckpt ${ON}learn/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/end.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/mid --ckpt $MID --device cuda:1 --gpus 1 $C > $LAB_RUN/mid.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $NET --device cuda:2 --gpus 2 $C > $LAB_RUN/start.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/end $LAB_RUN/mid $LAB_RUN/start > $LAB_RUN/frozen_read.txt 2>&1
  for r in end mid start; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/$r > $LAB_RUN/top_read_$r.json 2>&1; done
---

11-05 night, right after O15-on (the owner, 19:26: "i want results" - the Terra-on curve comes before the Terra-off re-run).
Three frozen points of one learning arm: O15-on's start (O13-train's end), its checkpoint after 45 live minutes (the 4th
ckpt_u*.pt: 0, 15, 30, 45 min) and its end. Same seed for all arms, new saves, no LLM, no memory from training, own pay on; each
network plays as it was trained (the trained ones with their memory). frozen_read.py tests the first arm (the end) against the
last (the start). Power: R412's arms gave 6-17 pounds in about 52 body-h, so this read detects about a doubling. O15-off2's end
(Terra off, R416's fix) gets its own frozen read after it runs.
