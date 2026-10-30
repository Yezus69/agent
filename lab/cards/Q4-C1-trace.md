---
id: Q4-C1-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: C1's exact command runs end to end for 10 live minutes from q4_parent - both arms resume R237's final learner, replay and judged pairs (the pairs hard-linked, not copied), the learn arm's and the control's live judges review lives that just ended in time order, the control's sense trains on labels permuted within each review chunk, both learners, senses and payments update, and the watcher reads each arm's checkpoints with the new depth fields - with each learner's memory bounded.
falsifier: A link missing from this run's logs - no completed review on either arm; any tool item logged for a review call; no judged chunk built from a review; no sense or actor updates on either arm; the control's config without judged_shuffle 1; a watcher read without the high, summit and post fields; q4_parent's judged chunks changed (sha256 of three sampled chunks before and after) or the arms' boot chunks not hard links of them; resident memory of a learner growing more than 1.5 GB per 10 minutes after the pool loads (R235); or a crash.
primary: One review walked end to end in lab/cards/Q4-C1.trace.md - observation, executed pad, outcome, stored row, the life's review and its pairs, the sense's update, a changed choice; beside it reviews per minute per arm, call latency, the meter, both learners' memory, disk written per arm.
base_rate_source: R237
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 8
p_success: 0.8
codex_budget_pct: 1
max_hours: 0.75
stop: 10 live minutes per arm; earlier only for a crash or the disk falling below 15 GB free.
arms:
  - name: learn
    what: q4_parent resumed (R237's rev arm, its learner.pt, learner_replay.npz and judged pairs), the live judge in review mode exactly as R237 - 8 lives per round every 120 s, 96 frames each, Terra's milestones, high effort, reviewer instructions, finer wording, 64 pairs among 24 anchors, 1-point band, pool capped at 200 chunks; 32 bodies, cuda:0
  - name: control
    what: the same with --judged-shuffle 1 - its sense learns from the thinker's answers permuted across the pairs of each review chunk (pairs are stored in random orientation, so the permutation keeps no time order); its thinker reviews its own true lives; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014
  sha256sum $O/rev/judged/c0001.npz $O/rev/judged/c0120.npz $O/rev/judged/c0240.npz > ../boot_sha_before.txt
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $O/rev/learner.pt --judged-boot $O/rev/judged --judge-review 8 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --minutes 10"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../control $A --judged-shuffle 1 --device cuda:1 --learn-device cuda:1 > ../control.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,control=../control --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
  sha256sum $O/rev/judged/c0001.npz $O/rev/judged/c0120.npz $O/rev/judged/c0240.npz > ../boot_sha_after.txt
---

**Why.** Q4's C0 (c): a 10-minute trace of C1's exact command, both arms, before C1 runs (protocol 3). What is new relative to
R237's command: both arms resume q4_parent (R237's final rev state), the control arm's labels are permuted within each review
chunk, and the judged boot pairs are hard-linked into each arm instead of copied (9.3 GB per arm; boot chunks are only read, new
chunks are numbered above the highest existing one). Its log is the trace C1 cites.
