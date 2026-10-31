---
id: Q4-up
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The upgraded learner - its actor credited by how much the progress sense rose over the next 3 s beyond its baseline (R272), its sense regressing Terra's rating differences with the furthest-reaching reviews held in reserve - continued one hour from q4_pay_learn reaches the trail start before a first death in more frozen lives than the frozen copy and the shuffled control, while its course entries and castle reach hold.
falsifier: On the last four frozen reads pooled (192 bodies per arm), learn's bodies reaching the trail start before a first death are fewer than 24, or not above both the frozen copy's (q4_pay_learn read on seeds 9001-9004 by Q4-mem-trace) and the control's at one-sided Fisher p below 0.05; or learn's course entries or castle reach before a first death fall below the frozen copy's at one-sided Fisher p below 0.05.
primary: bodies whose position after the landing and before a first death enters the trail start - within 5,000 of the summit plateau (3702, 4193, -3956), y below 1,600, x below 3,000 - of 48 per frozen read, last four reads pooled per arm (scripts/frontier.py --min 24 with the frozen copy runs/lab/Q4-mem-trace/20261031-053038/frozen4)
base_rate_source: R262
base_rate: 0.625
effect: from about 9-12 of 192 frozen lives (q4_pay_learn's lineage; R262 12, R266's frozen copy 9) to at least 24 of 192 - one-sided Fisher p 0.025 against 12
exposure_body_hours_per_arm: 50
p_success: 0.25
codex_budget_pct: 8
max_hours: 1.75
stop: The cap (60 live minutes per arm), then the end surgery and the frozen reads of each arm's last four checkpoints, one after the other (no game launch beside the arms - R263, R264). Earlier only for a crash, NaN losses, an idle learner or sense, a broken first window, a runaway (summed press rate in the play log above 1.5 times its first row, or the hack meter pawr_cam_minus_none above +0.3 for 10 minutes), the Codex meter at 80 percent (D031), the disk below 20 GB free, or a constraint breach. First window at about 10 minutes - both learners and senses update, the credit on after its warm-up, payments only up and deaths exactly -1.0, the reserve holding the high-rising reviews, reviews answered with no tool items, and the D038 surgery of both arms' first checkpoints shows no idle or broken part.
arms:
  - name: learn
    what: the exact command of Q4-up-trace (R273) for 60 live minutes with --save-replay at its default (on); 32 bodies on cuda:0
  - name: control
    what: identical with --judged-shuffle 1 - Terra's ratings permuted within each review before the sense, the reserve and the relabels, so the credit follows an uninformed sense; cuda:1
  - name: frozen
    baseline: q4_pay_learn
    what: Q4-mem-trace's four reads of q4_pay_learn on seeds 9001-9004 (192 distinct lives; course 179, castle 180, trail start 9), linked in frozen4; not re-read
trace: lab/cards/Q4-up.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  A="--labels $L --seed 21 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-rubric /home/yezus/agent/runs/lab/Q3-terra-review/dev/rubric/rubric.json --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --minutes 60"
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

**What is new against Q4-pay (R262) and Q4-mem (R266), each part measured before this card:**

- **The actor learns which decisions work (R268-R272).** The system as it ran barely changes its decisions from experience
  (held-out log-probability change -0.05 in 2,000 updates, no alignment with progress): self-imitation of whole-life returns selects
  lives, not acts. The new term credits each fresh decision by the progress sense's change over the next 3 s beyond a baseline head,
  at weight 0.05 after the baseline's 1,000-update warm-up. Offline it moved held-out route decisions toward real 3-s height gainers
  (+0.081 vs +0.003 without and +0.025 shuffled) with presses and castle choices unchanged; at 1 s and at weight 0.2 it paid camera
  view changes and ran away toward rare presses (R268, R269), which is why the horizon is 3 s and the weight 0.05.
- **The sense keeps Terra's magnitudes and the frontier (C2's labels, R243; reserve rule R273).** It regresses Terra's within-review
  rating differences instead of hard pairs with a 1-point equal band, and keeps the 32 reviews that rise most inside the life beyond
  its newest-200 cap - every life Terra rated 50 or more, where the novelty rule kept 1 of 7.
- **Simpler:** the personal-best memory, the practice drills and the goal library are gone; Terra's place words are not used for
  progress (R267).

**Beside the primary** (evaluation only): real spiral climbs; course and castle entries; deaths; east-hillside share; the frozen
reads' button and camera press rates per body-minute and stick entropy (whether play looks less like button mashing); training
trail-start entries and climbs per 20-minute block; the hack meter and press rates over the hour; the D038 surgery. Contact sheets
looked at before any number is believed.

**Sizing.** As Q4-mem: 0.625 trail-start events per frozen body-hour (R262's lineage) x 50 training body-hours = 31 by the launcher's
floor; the decisive sample is 192 frozen lives per arm in the last four reads.

**Forecast SP 0.25 (author's judgement).** For: for the first time the actor's update carries information about which decisions
gain progress, and the slope is where R254 found the controllable factors (entry speed, not pressing buttons). Against: an hour is
about 13,000 updates and the offline effect is moderate (alignment 0.08-0.15); trail-start reach did not move in R262 or R266; the
sense is reliable on the slope but not on unreviewed parts of the path (R245).
