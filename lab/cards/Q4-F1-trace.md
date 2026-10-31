---
id: Q4-F1-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The frontier engine (lab/proposals/2026-10-30-frontier-engine.md) - C2's system from q4_c1_learn with the pay changed to records (only new highs of the 20-s median level within a session, a death costs 1.0 and no forfeit), Terra's reviews of restart-born lives rewriting their pay as records on Terra's own ratings, a frontier memory seeded from C1's top-tenth reviewed lives and grown from new ones (a quarter of each learner batch, never imagination), and 20 reviews per round - runs end to end in both arms for 15 live minutes.
falsifier: A crash, NaN losses, an idle learner or sense, a negative payment that is not a death, deaths not written as -1.0, no relabel written although restart-born reviews came back, the memory empty or never mixed into learner batches (imagined_share stays 1.0), reviews that fail or carry tool items, learner memory growing more than 2 GB per 10 minutes, or the D038 surgery failing at the first window or the end.
primary: none - an instrument; read beside it the frozen reads' path-start reach and real spiral climbs (scripts/frontier.py), the relabel and memory counts per round, imagined_share in learn.jsonl, and the surgery's self-imitation weight by zone
base_rate_source: R250
base_rate: 0
effect: none - an instrument; R250's offline checks fixed the parts on recorded data (T1 pay order, T2 exact returns, T3 33 percent of self-imitation weight on memory windows, T5a memory plumbing)
exposure_body_hours_per_arm: 13
p_success: 0.7
codex_budget_pct: 2
max_hours: 1
stop: a crash, NaN losses, a broken first window, the Codex meter at 80 percent (D031), the disk below 20 GB free, or the 15-minute cap; then the watcher's reads and the surgery of both final checkpoints
arms:
  - name: learn
    what: q4_c1_learn resumed (learner.pt, learner_replay.npz) with C2's sense setup (boot pool runs/lab/Q4-C2-boot/learn_sel, --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000) plus --pay records --relabel 1 --repay 1 --relabel-from C1's judge.jsonl --mem-share 0.25 --judge-review 20; everything else as C2 (Q4's system); 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense, the startup and live relabels see them, and the memory takes a random tenth of lives instead of the top tenth; its own thinker reviews its own true lives; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  R2=/home/yezus/agent/runs/lab/Q3-review2/20261030-095014/rev
  B=/home/yezus/agent/runs/lab/Q4-C2-boot/learn_sel
  A="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --mem-share 0.25 --minutes 15"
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

The 15-minute trace of the frontier engine's exact command (lab/proposals/2026-10-30-frontier-engine.md). Its log is the trace
the one-hour learning card Q4-F1 cites. Offline checks of every new part on recorded data are R250. Telemetry is used by the
watcher, the surgery and scripts/frontier.py only, for evaluation.
