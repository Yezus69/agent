---
id: Q3-review-trace2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The live judge's whole-life review mode, now storing each review as 24 anchor frames' windows plus pair indices and with the label pool capped at 200 review chunks in memory, runs end to end on real game frames from R232's up arm without its memory growing out of bounds - lives that just ended (half those whose smoothed sense peaked highest, half random) are reviewed in time order by gpt-6.1-terra with its own milestones and the finer wording, pairs of frames of one life become judged chunks with their own observation windows, and the progress sense, the learner and the median payment keep updating as in R232.
falsifier: The learner process's resident memory growing more than 1.5 GB per 10 minutes after the pool is loaded (R235 - about 3 GB per 10 minutes before it was killed); or a link missing from this run's logs - no completed review with its frames' ratings; any review whose frames span two lives of a body; no judged chunk built from a review; any tool item (command, file read) logged for a review call; no sense or actor updates; or a crash.
primary: One review walked end to end in lab/cards/Q3-review.trace.md - the life's sheets (looked at), Terra's ratings and places, the pairs taken, their labels, the chunk, the sense's update; beside it reviews per minute, pairs per review, call latency, the meter.
p_success: 0.75
codex_budget_pct: 1
max_hours: 0.5
stop: 10 live minutes; earlier only for a crash.
arms:
  - name: rev
    what: R232's up arm resumed from its learner.pt, learner_replay.npz and judged pairs (the median payment and the death cost as in R232), the live judge in review mode - 8 lives per round every 120 s, 96 frames each, Terra's milestones from runs/lab/Q3-terra-review/dev/rubric/rubric.json, high effort, reviewer instructions, finer wording, 64 pairs per review among 24 anchor frames with a 1-point equal band, the label pool capped at 200 review chunks; 32 bodies on cuda:0
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-upgrade/20261030-060900
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $O/up/learner.pt --judged-boot $O/up/judged"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rev $A --judge-review 8 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --minutes 10 --device cuda:0 --learn-device cuda:0 > ../rev.log 2>&1
---

**Why.** R235 (BR): Q3-review's rev arm was killed by the kernel's memory limit 21 minutes into play - every judged pair stored
both frames' full 32-tick windows (about 614 KB each, 78 MB per review) and the pool held a second concatenated copy. Now each
review stores the windows of 24 frames spread over the life once (about 15 MB) and its 64 pairs as indices among them, the pool
samples from the stored chunks without concatenating, and only the newest 200 review chunks stay in memory (older ones stay on
disk). Plumbing tests: couch/tests/test_squirrel.py (review chunks, mixed pool, shuffle within chunks, cap). This trace measures
the learner's memory on real frames before the 60-minute card is run again.
