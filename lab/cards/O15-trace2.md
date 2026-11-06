---
id: O15-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The star-progression build (D056 - milestones keyed by canonical star names, held stars per body taken out of what Terra is shown and never checked) runs in O15-on's exact command for 12 live minutes on a copy of the saves - the old letter-keyed milestones move to star names on load, new milestones carry star names, the five bodies that hold 'Behind Chain Chomp's Gate' send no try toward it to Terra, and nothing else changes
falsifier: Read from learn.log, learn.jsonl, log.jsonl, milestones.json, clips.jsonl and judge.jsonl after 12 live minutes - a crash, NaN or error; any milestone key whose star part is one or two characters after load; no held_skip while a held body made tries; a check of a try toward a held star; fewer than 250 learner updates per minute after minute 3; LLM calls per body-hour above 22; the star head agreeing with the teacher on fewer than half of the body-ticks; own pay above 200 per minute in any minute after minute 3; the progress sense's median on the run's own rows at the end (surgery) outside -2 to 25
primary: milestone keys after load and after reviews, held_skip and checks per held body; beside them learner updates per minute, LLM calls per body-hour, task agreement, every loss term
max_hours: 0.5
codex_budget_pct: 1
p_success: 0.75
stop: instrument failures only
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  NET=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn/net.pt
  cp -r $B/saves/o8 $LAB_RUN/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 12 --ckpt $NET --resume-from $TR --keep-min 15 --device cuda:2 --gpus 2 --learn-device cuda:1 --dream-device cuda:0 --seed 651 --check-rate 20 --screen 0.8 --audit 0.05 --mem 1 --task 1 --archive 1 --saves $LAB_RUN/saves --bar-from $TR/judge.jsonl > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
---

11-05 evening, after O15-off. O13-train's milestones.json mixes the letters of two plans: its D and E milestones came from the
1-star plan (where D is the Chomp star and E a Whomp's Fortress star) and were named as plan-0 stars. Terra also names one star
differently in different plans ('Behind Chain Chomp's Gate' vs 'Bob-omb Battlefield: Behind Chain Chomp's Gate'), so stars are
compared by a canonical name. Held stars come from the thinker's own star records (runs/core/saves/o8/held.json: bodies 9, 12, 14,
20, 28 took the Chomp star in O11-3..O11-6 and O13-train). The trace runs on a copy of the saves; the lineage is untouched.

Amended before launch (R416): the code now also lacks the imagination term that trained the progress sense toward its own
real-state value (without Terra it drifted), so the trace also reads own pay per minute and the surgery's progress spread.
