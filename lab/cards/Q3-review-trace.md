---
id: Q3-review-trace
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: The live judge's whole-life review mode runs end to end on real game frames from R232's up arm - lives that just ended (half those whose smoothed sense peaked highest, half random) are reviewed in time order by gpt-6.1-terra with its own milestones and the finer wording, pairs of frames of one life become judged chunks with their own observation windows, and the progress sense, the learner and the median payment keep updating as in R232.
falsifier: A link missing from this run's logs - no completed review with its frames' ratings; any review whose frames span two lives of a body; no judged chunk built from a review; any tool item (command, file read) logged for a review call; no sense or actor updates; or a crash.
primary: One review walked end to end in lab/cards/Q3-review.trace.md - the life's sheets (looked at), Terra's ratings and places, the pairs taken, their labels, the chunk, the sense's update; beside it reviews per minute, pairs per review, call latency, the meter.
p_success: 0.75
codex_budget_pct: 1
max_hours: 0.5
stop: 10 live minutes; earlier only for a crash.
arms:
  - name: rev
    what: R232's up arm resumed from its learner.pt, learner_replay.npz and judged pairs (the median payment and the death cost as in R232), the live judge in review mode - 8 lives per round every 120 s, 96 frames each, Terra's milestones from runs/lab/Q3-terra-review/dev/rubric/rubric.json, high effort, reviewer instructions, finer wording, 64 pairs per review with a 5-point equal band; 32 bodies on cuda:0
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-upgrade/20261030-060900
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $O/up/learner.pt --judged-boot $O/up/judged"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../rev $A --judge-review 8 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --minutes 10 --device cuda:0 --learn-device cuda:0 > ../rev.log 2>&1
---

**Why.** R233 (PP): given each moment inside its whole life, Terra orders moments within a life right (R228's pairs 0.944, all
backward ones; lobby vs painting room 37/37), which is all the live design uses - labels are pairs of frames of one reviewed life,
never compared across reviews. The owner (10-30): "figure out how to use Terras intelligence". This trace runs the exact live
command before any longer card (the brief's rule; R223 found an idle learner this way).

**What changes from R232's up arm.** Only the judge: instead of 16 two-moment pairs every 5 minutes (one label per call), each call
reviews a whole life that just ended and yields up to 64 labelled pairs. The codex client now logs any tool item a call produces
(the audit's point that the read-only sandbox could read files; none expected, R233 had no sign of it).
