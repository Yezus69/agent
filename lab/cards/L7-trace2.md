---
id: L7-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: L7-trace's frontier system keeps the parent's walk to the course and onto the Chain Chomp's plateau, with steady presses, once the actor is held by a trust region - a KL of weight 1.0 to a slow copy of itself that trails it by about 10,000 updates - while frontier pay, which now reaches few rows, can still move the actor where it lands; a death costs 0.5 so that a frontier attempt that ends at the Chomp is not net negative.
falsifier: Any of - (1) a crash or NaN; (2) a press runaway (the last play row's summed press rate above 0.5, 1.5 times L7-trace plain's 0.33) or stick entropy below 1.2 in any of the last three play rows; (3) the front arm's share of play on the Chain Chomp plateau, its Chomp area and post in the last third below half of L7-trace plain's last third (0.10, so below 0.05); (4) the progress bar unset after minute 6 or any live progress payment in the commute once it is set; (5) of the positive progress pay after the warm-up, less than half on the plateau, Chomp area, post or mountain, or more than a fifth in the commute; (6) a camera-minus-no-press meter of imagination or the decision credit above 0.3 in all of the last three learner rows; (7) the surgery's mirror below cos 0.999 for the world model, actor or critic; (8) the frozen course entries before a first death below 0.8 times the parent's on seed 9001.
primary: none - an instrument; play by zone over time, pay by zone, presses and entropy, the KL to the slow actor, the end surgery and one frozen read of the arm and of the parent on seed 9001
p_success: 0.5
max_hours: 1
codex_budget_pct: 1
stop: 15 live minutes, the surgery and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 0 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 1 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 15 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  F="--pay bar --bar-q 75 --bar-w 128 --bar-need 16 --relabel-bar 90 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a --kl-actor 1.0 --actor-slow-rate 0.9999 --death-cost 0.5"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,front_s9001=$LAB_RUN/front/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
---
L7-trace (same command without the last three flags) found a broken instrument: with the commute's pay gone and the bar still warming
up, the replay held no positive reward, so self-imitation - two thirds of the actor's every step before (R305) - fell to 0 and Adam
gave imagination's leftover biases full-size steps. Within the first 150-300 updates the camera button rose from 0.05 to 0.17-0.68,
presses from 0.45 to 2.64 by minute 14 and stick entropy to 1.11; Mario stopped walking out of the course start (median 5,200 units
from the post, y below 130 for 90 percent of course ticks, against 3,900 and 810 for plain) and never reached the Chomp's plateau, so
there was nothing at the frontier to pay. The new pay itself behaved: no live payment in the commute after the bar was set, 75 reviews
and 5 zooms answered with no failure, Terra's finer notebook (the gate in 8 milestones, each pound its own), 59 lives relabelled above
the Terra bar.

The fix is a trust region, standard for policy-gradient updates without a stable anchor: KL(slow actor || actor) on real decisions,
weight 1.0, the slow actor an EMA at 0.9999 per update (about 35 minutes at 4.8 updates per second). It is a mean over every real row,
so it holds the common behaviour (the walk), while self-imitation is normalised over its few paid rows, so frontier pay can still move
the rare frontier states. A death costs 0.5 in this arm (pain per wedge halves with it): deaths near the Chomp run at 1.2 per body-minute
there (R308 data) and Terra's frontier relabel pays about 0.7 per paid life, so at 1.0 an attempt at the post that ends in a death nets
below zero; after a death Mario is back in the course in a median of 4.9 s (L6-run), so a death costs little time (D043: stars, not
survival).

One arm only: the plain arm's command is unchanged and traced in L7-trace. The parent is read beside it after training.
