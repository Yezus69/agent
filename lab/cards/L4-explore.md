---
id: L4-explore
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: On top of L3's upgrade (Terra on the whole game, counters, pain kept out of returns), a place-novelty reward (0.5 x 1/sqrt(lives that visited the cell) for each cell's first visit in a life) and a learned keep-pressing head make the agent go where Terra values but it has not been - the Chain Chomp's post area and the mountain path - more than the same upgrade without them, run beside it for the same 30 live minutes from q4_pay_learn, without more deaths in frozen play.
falsifier: Any of - a crash or NaN; the explore arm's training-time ticks within 300 units of the post or on the mountain above 1,600 not above the plain arm's; its frozen deaths above 1.5 times the plain arm's on the same seeds; press runaway (summed press rate in the last play row above 1.5 times the first); the keep head's hold rate leaving 0.3-0.95.
primary: none - an instrument; training-time visits to the post area and the mountain (evaluation-only telemetry), Terra's ratings, frozen reads of both arms on seeds 9001-9002
p_success: 0.4
max_hours: 1.5
codex_budget_pct: 5
stop: 30 live minutes and the frozen reads; earlier only for a crash, NaN, the Codex meter at 80 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  PL=/home/yezus/agent/runs/lab/L0-fit/20261031-180224/fit/place.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 10 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 20 --judge-every 120 --judge-effort high --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 0 --minutes 30 --judge-game 1 --judge-rubric-dir $RB --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10 --pain-c 10"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/explore $A --place $PL --novelty-pay 0.5 --learn-keep 1 --device cuda:0 --learn-device cuda:0 > $LAB_RUN/explore.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A --device cuda:1 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  for seed in 9001 9002; do for arm in explore plain; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref ${arm}_s${seed}=$LAB_RUN/$arm/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $seed --stick 0.75 --reader $RD; done; done > $LAB_RUN/watch.log 2>&1
---

Owner override D040 as corrected by D041, and the owner's 10-31 19:20 "YOU need to solve all the core problems right now". The two
blockers measured in L3: (1) exploration - in about 58 BoB body-hours the agent spent about 30 s within 300 units of the post Terra now
values and landed 0 pounds near it; (2) act credit - the actor is 69 percent self-imitation with a fixed random 0.75 hold. The place
sense is the temporal-contrastive one from the lean side branch (it did not pay camera turns, R298); the keep head starts at the old
0.75 hold and is credited by self-imitation and the decision credit. Telemetry is written for evaluation only.
