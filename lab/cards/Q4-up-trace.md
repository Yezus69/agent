---
id: Q4-up-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The upgraded learner's exact command runs end to end in both arms for 15 live minutes from q4_pay_learn - the 3-s sense credit switches on after its baseline's warm-up and reaches the actor, the sense pre-trains on Terra's rating differences with the climbs held in its reserve, payments stay up-only with deaths at -1.0, reviews flow, presses do not run away, the D038 surgery verifies its mirror with the credit on and finds no idle or broken part, and frozen reads after training complete.
falsifier: Any of - a crash or NaN loss; the credit never on (pawr_on 0 in learn.jsonl after 1,000 baseline updates) or its term zero after it; any payment below zero other than a death at exactly -1.0; review failures above a tenth of calls or any tool item; the sense's pre-training leaving the reserve's top-rising reviews (the climbs) out of its pool; the summed press rate in the play log's last row more than 1.5 times its first; the end surgery's mirror check below cos 0.99999 or a new idle or broken flag; a frozen read failing.
primary: none - an instrument; the first-window and end checks above
base_rate_source: R265
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 13
p_success: 0.7
codex_budget_pct: 2
max_hours: 1.5
stop: The 15 live minutes, the end surgery, one frozen read per arm after training. Earlier only for a crash, NaN losses, the Codex meter at 80 percent, or a constraint breach.
arms:
  - name: learn
    what: q4_pay_learn resumed (learner.pt and its replay) with Q4-pay's pay (records, Terra relabel of reviewed restart-born lives, death -1.0) plus the upgrade - the sense regresses Terra's within-review rating differences (--ps-tau 5 --ps-huber 2), keeps the 32 reviews that rise most inside the life beyond its newest-200 cap and draws a quarter of each sense batch from them (--judged-front 32 --judged-share 0.25), pre-trains 2,000 updates on the boot pool runs/lab/Q4-up-boot/pool_rise2 (the parent's newest 200 reviews plus the 28 highest-rising others, among them every life Terra rated 50 or more), and the actor gets the 3-s sense credit (--pawr 0.05 --pawr-k 30 --pawr-warm 1000, R272); 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense, the reserve and the relabels; cuda:1
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  A="--labels $L --seed 21 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 0 --minutes 15"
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
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../learn/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run ../learn,$C,$R2 --judged ../learn/judged --device cuda:0 --out ../surgery/learn_end.json > ../surgery/learn_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt ../control/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run ../control,$C,$R2 --judged ../control/judged --device cuda:1 --out ../surgery/control_end.json > ../surgery/control_end.log 2>&1 &
  s2=$!
  wait $s1
  wait $s2
  for arm in learn control; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --ref ${arm}_final=../$arm/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75; done > ../watch.log 2>&1
---

**What changed since R265 (Q4-mem-trace3), all measured offline first:**

- **Actor credit (R268-R272).** Today's actor barely changes its decisions from experience (log-probability change -0.05 in 2,000
  updates, no alignment with progress). The new term credits each fresh decision by how much the progress sense rose over the next
  3 s beyond a baseline head's expectation (batch-centred, scaled, clipped) at weight 0.05; it waits until the baseline has trained
  1,000 updates. Offline it moved held-out route decisions toward real 3-s height gainers (+0.081 vs +0.003 without, +0.025 shuffled)
  with no extra presses or castle change. A hack meter is logged (pawr_cam_minus_none: credit to camera presses minus no press).
- **Sense (C2's labels, R243; reserve rule new).** Huber regression on Terra's within-review rating differences instead of hard pairs
  with a 1-point equal band (which weighed a 25-point climb like a 2-point step). The frontier reserve keeps the reviews whose ratings
  rise most inside the life: drift-free, and it holds all seven lives Terra rated 50 or more, where the novelty score held 1 of 7.
- **Removed:** the personal-best memory (R266 null), the practice drills (R256 null) and the goal library.
- **Not used:** Terra's place words for progress (R267: they do not carry the frontier).

**Read beside the bars:** pawr loss and pawr_A_mean, the camera hack meter, press rates per minute in both arms, the sense's
held-out accuracy, the reserve's rises, payments per body-hour, training trail-start entries, surgery zone values of the sense,
outcome head and critic (climb vs hillside), the frozen reads' course and castle entries and trail starts (two reads say nothing about
learning).
