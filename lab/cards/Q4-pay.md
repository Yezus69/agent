---
id: Q4-pay
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Paid by its thinker's own ratings inside each life (records on Terra's within-life rises; a death costs 1.0 and takes nothing back) instead of by a learned sense with a forfeit, Q4-C1's learner continued one hour from q4_c1_learn reaches the trail start before a first death in more frozen lives than the frozen copy and the shuffled control, while its course entries and castle reach hold - because the dead-end hillside stops being its best-paid life (R259).
falsifier: On the last four frozen reads pooled (192 bodies per arm), learn's bodies reaching the trail start before a first death are fewer than 24, or not above both the frozen copy's (12 of 192) and the control's at one-sided Fisher p below 0.05; or learn's course entries or castle reach before a first death fall below the frozen copy's (179 and 179 of 192) at one-sided Fisher p below 0.05.
primary: bodies whose position after the landing and before a first death enters the trail start - within 5,000 of the summit plateau (3702, 4193, -3956), y below 1,600, x below 3,000 - of 48 per frozen read, last four reads pooled per arm (scripts/frontier.py --min 24 with the frozen copy runs/lab/Q4-C2-reads/20261030-173710/watch)
base_rate_source: R241
base_rate: 0.625
effect: from 12 of 192 frozen lives (the frozen copy) to at least 24 of 192 - one-sided Fisher p 0.025 against 12
exposure_body_hours_per_arm: 52
p_success: 0.3
codex_budget_pct: 8
max_hours: 1.75
stop: The cap (60 live minutes per arm), then the watcher's reads of the final checkpoints and the end surgery. Earlier only for a crash, NaN losses, an idle learner or sense, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or a constraint breach. First window at about 10 minutes - both learners and senses update, payments only up and deaths exactly -1.0, relabels written as restart-born reviews come back, reviews answered with no tool items, memory bounded, and the D038 surgery of both arms' first checkpoints shows no idle or broken part. Frozen reads before the last four are not a stop reason.
arms:
  - name: learn
    what: the exact command of Q4-pay-trace for 60 live minutes - q4_c1_learn resumed (learner.pt, learner_replay.npz, C1's judged pool by hard links) with --pay records --relabel 1 --repay 1 --relabel-from C1's judge.jsonl --judge-review 20; everything else exactly C1's command; 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense and before the startup and live relabels; its own thinker reviews its own true lives; cuda:1
  - name: frozen
    baseline: q4_c1_learn
    what: Q4-C2-reads' four reads of q4_c1_learn on seeds 9001-9004 (192 distinct lives - trail start 12, real spiral climbs 0, course 179, castle 179); not re-read
trace: lab/cards/Q4-pay.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  R2=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $C/judged --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --minutes 60"
  mkdir -p ../surgery
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../control $A --judged-shuffle 1 --device cuda:1 --learn-device cuda:1 > ../control.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,control=../control --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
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
  wait $p3
---

**The pay rule alone, proved in an hour** (owner 10-31: "Yes, build and run", after the proposal that the agent is paid most for
parking on the dead end). R259: in C1 a hillside life netted +8.24 (783 lives, none died), a trail-start life +6.01 (17 percent
died and forfeited), the one real climb -1.00 (earned 8.37, died on the trail, forfeit 9.37). R260: Terra's ratings drift across
reviews but rise inside a life up the trail (35.5 at the barred gate to 47.5 on the mountain path; the climb 62.5). Under records on
Terra's own within-life rises and a death that costs 1.0 alone, C1's climb would have been its best-paid life (+10.8 against +7.5).
Everything else is C1's command: no C2 sense change, no frontier memory, no --pawr. Twenty reviews per round are part of the pay
change - Terra pays a life only once it has reviewed it.

**Beside the primary, dense and per life** (evaluation only, telemetry never in the loop): per read - trail-start reach, the highest
point on the trail (x below 3,000, within 5,000 of the summit), the share of course time on the east hillside (x at least 3,000,
y above 500), real spiral climbs (scripts/frontier.py), deaths, course entries and castle reach; in training - trail-start entries
and hillside time per body-hour by 20-minute block, deaths per body-hour (F1's trace: 2.3 against C1's 1.85 - deaths may rise
without the forfeit), relabel counts; the D038 surgery at the first window and the end. Contact sheets looked at before any number
is believed.

**Sizing.** 12 trail-start events in 19.2 frozen body-hours (0.625 per body-hour) x 52 training body-hours = 32.5 by the launcher's
floor; the decisive sample is 192 frozen lives per arm in the last four reads.

**Forecast SP 0.3 (author's judgement).** For: judge pay moved frozen play within an hour before (R226, R232, R237); the new rule
makes Terra's best-rated lives the best-paid ones and stops punishing deaths on the trail. Against: Terra rates a brief touch of the
trail start barely above the hillside (+0 to +2 inside a life, tied across lives, R260), so the rule pulls hard only once Mario is on
the trail; real climbs are rare (1 in C1's 3 hours); one hour is short; deaths may rise.
