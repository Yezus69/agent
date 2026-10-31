---
id: Q4-mem-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Q4-pay's system continued from q4_pay_learn with one part added - a personal-best memory (a reviewed life's 40 s up to its thinker-rated peak enters only when that peak beats every life admitted before, seeded with the single best life whose peak window is still in the loaded replay, a tenth of every learner batch drawn from it, never imagination) - runs end to end in both arms for 12 live minutes, and the seed holds the parent's hour's one climb (review v018_11_b20, Terra 52.3).
falsifier: A crash, NaN losses, an idle learner or sense, a negative payment that is not a death, a death not written as exactly -1.0, the memory seed empty or not the parent's best-rated life, the memory never mixed into learner batches (memory_starts stays 0), a life admitted to the memory whose peak does not beat the best before it, reviews that fail or carry tool items, learner memory growing more than 2 GB per 10 minutes, or the D038 surgery failing at the first window or the end.
primary: none - an instrument; read beside it the seed (repay.json memory_seed), memory admissions, memory_starts in learn.jsonl, the frozen reads (trail start, real spiral climbs), the four frozen reads of q4_pay_learn on seeds 9001-9004 that become Q4-mem's frozen copy, and the surgery
base_rate_source: R262
base_rate: 0
effect: none - an instrument. R262 found the pay rule moved the agent off the dead-end hillside but its one training climb (1 in 614 lives) drowned in self-imitation; in C1 and Q4-pay the one real climb was the single best-rated life while the top tenth were mostly hillside lives, so the memory keeps personal bests only
exposure_body_hours_per_arm: 10
p_success: 0.75
codex_budget_pct: 2
max_hours: 1
stop: a crash, NaN losses, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or the 12-minute cap; then the watcher's reads, the frozen copy's reads and the surgery of both final checkpoints
arms:
  - name: learn
    what: q4_pay_learn resumed (learner.pt, learner_replay.npz, its judged pool by hard links) with Q4-pay's pay (--pay records --relabel 1 --repay 1 --relabel-from its judge.jsonl --judge-review 20) plus --mem-share 0.1 --mem-best 1 --mem-min 4; everything else as Q4-pay; 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense and the relabels, and the memory admits lives on random scores; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $C/judged --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --mem-share 0.1 --mem-best 1 --mem-min 4 --minutes 12"
  mkdir -p ../surgery ../frozen
  (for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../frozen --ref q4_pay_learn_s$s=$C/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --plan 1 --stick 0.75; done > ../frozen.log 2>&1) &
  pf=$!
  sleep 20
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
  wait $pf
---

**Why the memory keeps personal bests, not the top tenth.** On recorded reviews (C1 701, Q4-pay 543; telemetry only classifies)
the one real climb is the single best-rated life in both runs (58.8 against a 99th percentile of 46.5; 52.3 against 48.1), while
the top tenth by peak are mostly hillside lives (53 of 70 in C1, 36 of 54 in Q4-pay) - F1's top-tenth memory would have replayed
hillside parking. A life's rise from its start equals its peak for lives that begin at power-on, so it does not remove the drift
between reviews; a personal best does not need to, because it only admits lives rated above everything before them. Q4-pay's climb
began before the parent replay's oldest tick, so the seed now also takes a restart-born life whose peak window is inside the replay
though its start is not (no relabel - the parent already paid it on Terra's ratings).
