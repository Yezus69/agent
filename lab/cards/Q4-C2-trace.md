---
id: Q4-C2-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The proposed C2 command - C1's system from q4_c1_learn with its sense trained on soft labels from Terra's rating differences over any two anchors of one review, a frontier reserve of the 32 reviews whose top-rated frames are newest to the world model (25 percent of each sense batch, kept beyond the cap), 8 extra anchors at Terra's top-rated frames, 16 reviews per round, and 2,000 sense updates on the boot pool before play - runs end to end in both arms for 12 live minutes, and after the pre-training the learn arm's sense rates the climb anchors of its pool above the mountain-foot and hillside anchors while the control's does not.
falsifier: A crash, NaN losses, an idle learner or sense, reviews that fail or carry tool items, chunks without ts/rs or with fewer anchors than 24, a reserve that is empty or never rescored, learner memory growing more than 2 GB per 10 minutes, the surgery instrument failing at the end, or (as an instrument reading, not a pass) the learn arm's sense still at or below the foot on its own climb anchors after the pre-training.
primary: none - an instrument; read beside it the learn sense's median on the pool's climb anchors minus its median on foot and hillside anchors (evaluation-only telemetry tags, scripts/surgery.py anchors), before and after the pre-training and at the end, per arm
base_rate_source: R240
base_rate: 0
effect: none - an instrument; C1's final sense rated its climb anchors 2.6 against 3.3 on the foot (surgery of C1's learner.pt, runs/lab/Q4-diag/surgery/learn_final.json)
exposure_body_hours_per_arm: 9
p_success: 0.75
codex_budget_pct: 1
max_hours: 1
stop: a crash, NaN losses, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or the 12-minute cap; then the watcher's reads and the surgery of both final checkpoints
arms:
  - name: learn
    what: q4_c1_learn resumed (its learner.pt and learner_replay.npz) with the boot pool runs/lab/Q4-C2-boot/learn_sel (hard links - C1's newest 200 review chunks, the 32 frontier reviews by the novelty-of-top-rated-frames score on C1's final features, and the 35 old pairwise chunks; side files r*.npz carry each review's anchor ticks and Terra's ratings), --ps-tau 5 --judged-front 32 --judged-share 0.25 --judge-top 8 --judge-review 16 --ps-pre 2000; everything else as C1 (Q4's system), 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted among the anchors of each review (and the stored pair labels within each chunk) before any use, boot chunks included; its own thinker reviews its own true lives; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  R2=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev
  B=/home/yezus/agent/runs/lab/Q4-C2-boot/learn_sel
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 16 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --judge-top 8 --ps-tau 5 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --minutes 12"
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

**C2's trace (protocol 3).** The proposed C2 changes how Terra's reviews become the sense's labels; the learner, payment, death rule
and actor stay C1's. Each change answers a measurement from the 10-30 evening diagnosis (runs/lab/Q4-diag/, R241 for the frozen
copy):
- Terra rates the climb 47-58 against 37 at the foot and hillside (body 24's review), but C1's sense rated it below the foot (2.6 vs
  3.3): only 39 of 58,803 stored pairs held a climb or slope anchor, and body 24's review left the newest-200 pool before the end
  (terra/report.json, sense/audit.log). Offline on frozen features, giving the climb reviews 25 percent of the label weight lifts
  the climb above the hillside (+0.58, 93 percent of pairs) without lifting the trench (-1.26 vs -1.20) (upweight/fit.json).
- Terra's absolute ratings drift between reviews, so a reserve of the top-rated reviews would be 1 climb in 32; ranking reviews by
  how new their top-rated frames are to the world model (feature distance; the ensemble disagreement was at chance on climbs, AUC
  0.53) with a median floor on the top rating puts both climb reviews in the top 32 (reserve/score.json, repr/novelty_report.json).
- C1 reviewed 701 of 1,774 lives; about 59 training lives reached the start of the path, 4 climbed, 2 climbs were reviewed
  (deaths/approach.json, paid_check). 16 reviews per round covers nearly every ended life.
- The stored pairs were half "equal" by design and kept only the order: a 25-point climb weighed what a 2-point step weighed.
  Soft labels sigmoid(rating difference / 5) keep Terra's scale; tau 5 matches the sense's present scale (+2.2 sense for +9.5 Terra
  between hillside and trench).

**Instrument checks at the end (D038 surgery, scripts/surgery.py):** per-layer gradients, update sizes, dead and saturated units,
the sense, critic and outcome head on probe sets by zone including the climb anchors, credit in time; the learner's reserve log
(learn.jsonl reserve, reserve_chunks); chunk anchors 24-32 with ts and rs; review failures and tool items; memory.
