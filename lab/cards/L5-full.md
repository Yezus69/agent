---
id: L5-full
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: L4's plain arm climbed in bursts during training but its final policy did not climb in frozen play (11 ticks above 1,600 in 96 lives) because 69 percent of the actor's update is self-imitation, which only raises choices that beat the critic and never lowers worse ones. Adding a signed update on real decisions (exact return minus the critic's value, normalised) held by a trust region (KL to an EMA copy of the actor) to exactly L4's plain arm makes the climb stick - more frozen-play height and summit approach than L4 plain after the same 21.5 body-hours, without more deaths.
falsifier: Any of - a crash or NaN; press runaway (summed press rate in the last play row above 1.5 times the first); frozen ticks above 1,600 and closest summit approach on seeds 9001-9002 no better than L4 plain's (11 ticks, closest 3,934 and 4,054); frozen deaths above 1.5 times L4 plain's 39.
primary: none - an instrument; frozen-read height, summit approach and deaths beside L4 plain on the same seeds (evaluation-only telemetry); training-time climbing per 5 game-minutes
p_success: 0.35
max_hours: 1.5
codex_budget_pct: 3
stop: 21.5 body-hours of play and the frozen reads; earlier only for a crash, NaN, the Codex meter at 80 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 10 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --hours 21.5 --judge-game 1 --judge-rubric-dir $RB --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10 --pain-c 10"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/signed $A --signed 0.05 --kl-actor 0.05 --device cuda:0 --learn-device cuda:1 > $LAB_RUN/signed.log 2>&1
  for seed in 9001 9002; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref signed_s${seed}=$LAB_RUN/signed/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $seed --stick 0.75 --reader $RD; done > $LAB_RUN/watch.log 2>&1
---

Owner override D040 as corrected by D041 and the owner's "YOU need to solve all the core problems right now". One change against
L4's plain arm (runs/lab/L4-explore/20261031-193239/plain): --signed 0.05 --kl-actor 0.05. Same parent, settings and body-hours, so
its frozen reads compare with L4 plain's on the same seeds. The replay is saved for continuing into the long run. Telemetry is written
for evaluation only.
