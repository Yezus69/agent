---
id: L3-upgrade
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The Q4 system upgraded in place runs end to end for 15 live minutes from q4_pay_learn with every sense on - Terra rates whole lives toward any new star against its own list of the stars open at zero stars, the coin and star counters pay through their own replay column, pain reaches only the decision credit and the danger head - without press runaway, and its frozen play does not regress against q4_pay_learn on the same seeds.
falsifier: Any of - a crash or NaN; Terra's star list empty or its reviews returning no ratings; no coin reward written while coins are sensed; pain written into the stored rewards; the summed press rate in the last play-log row above 1.5 times the first; course entries before a first death in the frozen reads below the parent's by more than 10 percent of bodies.
primary: none - an instrument; the checks above, Terra's list and ratings looked at, frozen reads beside the parent's on seeds 9001-9002
p_success: 0.55
max_hours: 1.5
codex_budget_pct: 3
stop: 15 live minutes, the end surgery and the frozen reads; earlier only for a crash, NaN, the Codex meter at 80 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  R2=/home/yezus/agent/runs/lab/Q4-C1/20261030-120852/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  A="--labels $L --seed 21 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 0 --minutes 15"
  mkdir -p $LAB_RUN/surgery $LAB_RUN/watch
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/up $A --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10 --pain-c 10 --device cuda:0 --learn-device cuda:1 > $LAB_RUN/up.log 2>&1
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/up/learner.pt --prev $C/learner.pt --replay $C/learner_replay.npz --telem-run $C,$R2 --judged $LAB_RUN/up/judged --device cuda:0 --out $LAB_RUN/surgery/up_end.json > $LAB_RUN/surgery/up_end.log 2>&1
  for seed in 9001 9002; do for arm in parent up; do if [ $arm = parent ]; then K=$C/learner.pt; else K=$LAB_RUN/up/learner.pt; fi; ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref ${arm}_s${seed}=$K --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $seed --plan 1 --stick 0.75; done; done > $LAB_RUN/watch.log 2>&1
---

Owner override D040 as corrected by D041 (build on the Q4 system, simpler, every sense on, Terra's priors for the whole game).
Changed against R294's pain arm: --judge-game 1 (Terra's own list of the stars open at the body's star count, written once per count
into the thinker's notebook <run>/rubrics; each life rated 0-100 toward whichever of them Mario is nearest), the counter reader v2
paying +0.1 per new coin and +20 per new star from a separate replay column that Terra's relabel and the repay keep, a star ending the
life for records and reviews, and --pain-out 1 (pain only in the 1-s decision credit at 10x and in the danger head; R294's harm came
through pain in the stored rewards). Telemetry is written for evaluation only.
