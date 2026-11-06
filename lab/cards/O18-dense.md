---
id: O18-dense
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The night's slide (R424 - frozen, the chain's end pounded the post 2 times against its start's 16) came from Terra at a third of its rate - rerun from link 1's exact start (O15-on's 45-minute checkpoint, empty main replay, O15-on's reserve, vault, frontier, places and milestones) with the same code and every setting of O16-1 except Terra's rates, set back to O15-on's (reviews of 16 lives per 4-minute round, checks at most 20 per live minute, 3 zooms per round, spot picks every 2 minutes, live looks every minute), the Chomp play does not fall through the run
falsifier: Read after 100 live minutes by post_read.py, check_read.py, window_read.py and the surgery (telemetry for evaluation only) - pound landings on the post per course body-h over the run below O16-1's 0.47 (R419), or in the last 50 live minutes below the first 50 (one-sided Poisson p < 0.05); or an instrument failure - a crash, NaN, no learner updates or no Terra labels; own pay above 200 per minute in any minute after minute 3; the progress sense's median on the run's own rows at the end outside -2 to 25; LLM calls per body-hour above 30 over the run; the Codex weekly meter rising more than 4 points; a star event that the telemetry star count does not confirm
primary: pound landings on the post per course body-h, first and last 50 live minutes, against O16-1 (R419, same start at a third of Terra's rate); beside them stars (the Chomp star taken by a body that does not hold it), releases, lives entering the course and reaching 300 u of the post per course body-h, Terra calls and tokens per body-hour, the meter
max_hours: 2
codex_budget_pct: 4
p_success: 0.35
stop: instrument failures only; the meter cap (--judge-cap 77) ends Terra's calls, not the run; the planned read is the reads above after 100 live minutes, then O18-curve
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 100 --ckpt $TR/ckpt_u471902.pt --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 681 --check-rate 20 --judge-review 16 --judge-every 240 --judge-zoom 3 --goal-every 120 --live-every 60 --judge-cap 77 --screen 0.8 --audit 0.05 --mem 1 --task 1 --archive 1 --saves $B/saves/o8 --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn 30 > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/check_read.py $LAB_RUN/learn > $LAB_RUN/check_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/window_read.py $LAB_RUN/learn > $LAB_RUN/window_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-06 04:40, after R424 (the owner, 11-05 19:58-20:12: "get me another star. no cheating pure learning", "use terra sparingly",
"make sure to only use terra when it is actually needed dont spend all tokens"). R424 showed the Terra-sparse chain made a much
worse player with no LLM, so whether Terra's rate is needed is the question this card answers. One variable against O16-1: Terra's
rates (O16-1: 6 reviews per 5 minutes, checks 6 per minute, 1 zoom, spot picks every 5 minutes, live looks every 2). Same start,
same replay state, same code apart from the fixes since (confirmed stars e36a7a7c, held trim 4682e4a7, per-stage vote bac05236,
the frozen-play name fix 8d00ef82). Not the same: 8 bodies now hold the Chomp star in runs/core/saves/o8 (O16-1 began with 5).
Expected spend: O15-on used 649 calls and 9.95M tokens in 46 minutes (meter 68 -> 69), so about 1,400 calls, 22M tokens and 2
meter points for 100 minutes; the meter is 73 pct with 100 hours to its weekly reset. O18-curve then reads the end with no LLM
beside the start and O16-1's end.
