---
id: Q4-C2-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The final C2 command - C1's system from q4_c1_learn with its sense regressing Terra's rating differences over any two anchors of one review (target difference / 5, Huber delta 2; pairs without ratings keep Bradley-Terry), a frontier reserve of the 32 reviews whose top-rated frames are newest to the world model (25 percent of each sense batch, kept beyond the cap), 16 reviews per round, and 2,000 sense updates on the boot pool before play - runs end to end in both arms for 10 live minutes, and after the pre-training the learn arm's sense rates the climb anchors of its pool above the mountain-foot and hillside anchors while the control's does not.
falsifier: A crash, NaN losses, an idle learner or sense, reviews that fail or carry tool items, chunks without ts/rs, a reserve that is empty or never rescored, learner memory growing more than 2 GB per 10 minutes, the surgery instrument failing at the end, or (as an instrument reading, not a pass) the learn arm's sense still at or below the foot on its own climb anchors after the pre-training.
primary: none - an instrument; read beside it the learn sense's median on the pool's climb anchors minus its median on foot and hillside anchors (evaluation-only telemetry tags, scripts/surgery.py anchors), before and after the pre-training and at the end, per arm
base_rate_source: R240
base_rate: 0
effect: none - an instrument; C1's final sense rated its climb anchors 2.6 against 3.3 on the foot, and Q4-C2-trace's soft-label pre-training 2.29 against 2.48 (runs/lab/Q4-diag/c2pre); offline the Huber regression with the same reserve lifted the climb above the hillside (runs/lab/Q4-diag/upweight/regress.json)
exposure_body_hours_per_arm: 8
p_success: 0.75
codex_budget_pct: 1
max_hours: 1
stop: a crash, NaN losses, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or the 12-minute cap; then the watcher's reads and the surgery of both final checkpoints
arms:
  - name: learn
    what: q4_c1_learn resumed (its learner.pt and learner_replay.npz) with the boot pool runs/lab/Q4-C2-boot/learn_sel (hard links - C1's newest 200 review chunks, the 32 frontier reviews by the novelty-of-top-rated-frames score on C1's final features, and the 35 old pairwise chunks; side files r*.npz carry each review's anchor ticks and Terra's ratings), --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --judge-review 16 --ps-pre 2000; everything else as C1 (Q4's system), 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted among the anchors of each review (and the stored pair labels within each chunk) before any use, boot chunks included; its own thinker reviews its own true lives; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  R2=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev
  B=/home/yezus/agent/runs/lab/Q4-C2-boot/learn_sel
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 16 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --minutes 10"
  mkdir -p ../surgery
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
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../learn/learner.pt --prev $C/learner.pt --replay ../learn/learner_replay.npz --telem-run ../learn,$C,$R2 --judged ../learn/judged --device cuda:0 --out ../surgery/learn_end.json > ../surgery/learn_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../control/learner.pt --prev $C/learner.pt --replay ../control/learner_replay.npz --telem-run ../control,$C,$R2 --judged ../control/judged --device cuda:1 --out ../surgery/control_end.json > ../surgery/control_end.log 2>&1 &
  s2=$!
  wait $s1
  wait $s2
  wait $p3
---

**The exact C2 command, second trace.** Q4-C2-trace ran the first version (soft sigmoid labels and 8 extra top-rated anchors). Its
sense pre-training narrowed but did not reverse the climb's deficit at the foot (2.29 vs 2.48, runs/lab/Q4-diag/c2pre). Offline on
frozen features with the same agent-side reserve (2 climb reviews among 32), the bounded pull of sigmoid labels is the limit:
a Huber regression on rating difference / 5 puts the climb above the hillside (+0.78 linear, 83 percent of pairs) and leaves the
trench where it was, while focusing reserve pairs on top-rated frames pushed the hillside up and is dropped
(runs/lab/Q4-diag/upweight/variants.json, regress.json). This trace runs that final command; at its end the D038 surgery of both
arms, and the learn sense on the pool's climb anchors against the foot and hillside after the pre-training (ps0.pt) and at the end.
