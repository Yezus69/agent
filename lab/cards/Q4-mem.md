---
id: Q4-mem
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Remembering its personal best - the 40 s up to the highest-rated moment of the best life its thinker has reviewed (seeded with the parent's one real climb, Terra 52.3), drawn into a tenth of every learner batch and replaced only by a life rated higher - Q4-pay's learner continued one hour from q4_pay_learn keeps the climb it found by chance and reaches the trail start before a first death in more frozen lives than the frozen copy and the shuffled control, while its course entries and castle reach hold.
falsifier: On the last four frozen reads pooled (192 bodies per arm), learn's bodies reaching the trail start before a first death are fewer than 24, or not above both the frozen copy's (q4_pay_learn read on seeds 9001-9004 by Q4-mem-trace) and the control's at one-sided Fisher p below 0.05; or learn's course entries or castle reach before a first death fall below the frozen copy's at one-sided Fisher p below 0.05.
primary: bodies whose position after the landing and before a first death enters the trail start - within 5,000 of the summit plateau (3702, 4193, -3956), y below 1,600, x below 3,000 - of 48 per frozen read, last four reads pooled per arm (scripts/frontier.py --min 24 with the frozen copy runs/lab/Q4-mem-trace/20261031-053038/frozen4 - the four good reads, the retried seed 9002 in place of its stalled first attempt)
base_rate_source: R262
base_rate: 0.625
effect: from about 12 of 192 frozen lives (q4_pay_learn's lineage; R262 last four 12) to at least 24 of 192 - one-sided Fisher p 0.025 against 12
exposure_body_hours_per_arm: 50
p_success: 0.25
codex_budget_pct: 8
max_hours: 1.75
stop: The cap (60 live minutes per arm), then the end surgery and the frozen reads of each arm's last four checkpoints, one after the other (no game launch beside the arms - R263, R264). Earlier only for a crash, NaN losses, an idle learner or sense, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or a constraint breach. First window at about 10 minutes - both learners and senses update, payments only up and deaths exactly -1.0, the memory seeded and mixed into batches (memory_starts about 0.1 in learn.jsonl), admissions only above the best before, reviews answered with no tool items, memory bounded, and the D038 surgery of both arms' first checkpoints shows no idle or broken part. Frozen reads before the last four are not a stop reason.
arms:
  - name: learn
    what: the exact command of Q4-mem-trace for 60 live minutes - q4_pay_learn resumed with Q4-pay's pay plus --mem-share 0.1 --mem-best 1 --mem-min 4; 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense and the relabels, the memory seeded and fed on random scores; cuda:1
  - name: frozen
    baseline: q4_pay_learn
    what: Q4-mem-trace's four reads of q4_pay_learn on seeds 9001-9004 (192 distinct lives; course 179, castle 180), linked in frozen4; not re-read
trace: lab/cards/Q4-mem.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $C/judged --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --mem-share 0.1 --mem-best 1 --mem-min 4 --minutes 60"
  mkdir -p ../surgery
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../control $A --judged-shuffle 1 --device cuda:1 --learn-device cuda:1 > ../control.log 2>&1 &
  p2=$!
  for arm in learn control; do
    ( until [ "$(ls ../$arm/ckpt_u*.pt 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done; K=$(ls -t ../$arm/ckpt_u*.pt | head -1); ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $K --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2,../$arm --judged ../$arm/judged --device cuda:2 --out ../surgery/${arm}_first.json > ../surgery/${arm}_first.log 2>&1 ) &
  done
  wait $p1
  wait $p2
  touch ../TRAINED
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../learn/learner.pt --prev $C/learner.pt --replay ../learn/learner_replay.npz --telem-run ../learn,$C,$R2 --judged ../learn/judged --device cuda:0 --out ../surgery/learn_end.json > ../surgery/learn_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../control/learner.pt --prev $C/learner.pt --replay ../control/learner_replay.npz --telem-run ../control,$C,$R2 --judged ../control/judged --device cuda:1 --out ../surgery/control_end.json > ../surgery/control_end.log 2>&1 &
  s2=$!
  wait $s1
  wait $s2
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,control=../control --last 4 --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --until ../TRAINED > ../watch.log 2>&1
---

**One part added to Q4-pay's system: a personal-best memory** (owner 10-31, "Yes, build and run", after R262). R262: the pay rule
moved the agent off the dead-end hillside in an hour but its one training climb (1 in 614 lives, re-paid to 10.3, the best-paid
life) drowned in self-imitation (0.93 of the actor's update), and the two climbs seen in its frozen reads did not last. The memory
keeps the best life the thinker has rated - in C1 and Q4-pay that was the real climb, while the top tenth were mostly hillside
lives - and draws a tenth of every learner batch from its last 40 s (world model, critic and self-imitation; never imagination).

**Beside the primary** (evaluation only): real spiral climbs per read and in the last four reads (the memory's direct target; bar
for a partial positive 5 of 192, above the frozen copy and the control at p below 0.05), trail height, east-hillside share of
course time, deaths, memory admissions and memory_starts, training-time trail-start entries and climbs per 20-minute block, the
D038 surgery. Contact sheets looked at before any number is believed.

**Reads after training only.** Q4-mem-trace (R263) and Q4-mem-trace2 (R264) stalled when a frozen read launched its games beside
the running arms; Q4-mem-trace3 (R265) ran clean with its reads after training. So this card reads each arm's last four checkpoints
after the hour, one after the other (squirrel_watch.py --last 4) - the same checkpoints the watcher's last four reads would have
taken, without the curve of earlier ones.

**Sizing.** 0.625 trail-start events per frozen body-hour (R262's lineage) x 50 training body-hours = 31 by the launcher's floor;
the decisive sample is 192 frozen lives per arm in the last four reads. Exposure set to 50 (Q4-pay's learn arm delivered 51.4 of
an hour).

**Forecast SP 0.25 (author's judgement).** For: the memory holds a real climb from the agent's own play, and self-imitation moved
frozen play within an hour before (R226, R232, R237); the climb was seen twice in R262's frozen reads, so the policy can produce
it. Against: six windows of one life may teach the world model to memorise rather than generalise; the climb starts from a
particular approach that the agent rarely reaches; one hour is short; deaths rose under the new pay.
