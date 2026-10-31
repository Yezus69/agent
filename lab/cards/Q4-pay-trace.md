---
id: Q4-pay-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Q4-C1's system continued from q4_c1_learn with one part changed - the pay rule, now records on the paid level within a session (only new highs; a death costs 1.0 and takes nothing back), and every reviewed life that began at a game restart paid on Terra's own ratings (relabel) with 20 reviews per round so nearly every such life is paid by Terra - runs end to end in both arms for 12 live minutes.
falsifier: A crash, NaN losses, an idle learner or sense, a negative payment that is not a death, a death not written as exactly -1.0, no relabel written although restart-born reviews came back, the startup repay or relabel of C1's replay failing, reviews that fail or carry tool items, learner memory growing more than 2 GB per 10 minutes, or the D038 surgery failing at the first window or the end.
primary: none - an instrument; read beside it the frozen reads' path-start reach and real spiral climbs (scripts/frontier.py), relabel counts per round, deaths per body-hour, and the surgery
base_rate_source: R259
base_rate: 0
effect: none - an instrument. R259 measured why C1 stalls (the hillside netted +8.24 per life, the one real climb -1.00 after the forfeit); R260 that Terra's ratings rise up the trail inside a life
exposure_body_hours_per_arm: 10
p_success: 0.8
codex_budget_pct: 2
max_hours: 1
stop: a crash, NaN losses, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or the 12-minute cap; then the watcher's reads and the surgery of both final checkpoints
arms:
  - name: learn
    what: q4_c1_learn resumed (learner.pt, learner_replay.npz, C1's judged pool by hard links) with --pay records --relabel 1 --repay 1 --relabel-from C1's judge.jsonl --judge-review 20; everything else exactly C1's command (Q4's system); 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense and before the startup and live relabels; its own thinker reviews its own true lives; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  R2=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $C/judged --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --minutes 12"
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

**Why.** R259: C1's learner netted +8.24 per hillside life (783 lives, none died), +6.01 per life that reached the trail start (17
percent died and the forfeit took their pay) and -1.00 for its one real climb (it earned 8.37 and died on the trail). The agent
learned what it was paid for. The owner approved changing only the pay rule and proving it in a run of under an hour (10-31,
"Yes, build and run"). The code is F1's pay part (traced in R251 inside the frontier engine); this card runs it without C2's sense
changes and without the frontier memory, so Q4's system differs from C1 in the pay rule alone. Reviewing 20 lives per round is part
of that change: pay by Terra's ratings needs its review of the life.
