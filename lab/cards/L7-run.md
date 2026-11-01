---
id: L7-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Paid only for progress beyond what it already does and held by a trust region - the frontier system of L7-trace2 on D042's full build - the agent's own lives reach the Chain Chomp's post more often as its play grows over one live hour from q4_pay_learn, beyond L3's system on the same budget, without losing the course.
falsifier: Fewer than 3 of the 5 sign-of-life bars below hold. The bars - (1) pay - at least half of the front arm's positive progress pay over the hour on the Chain Chomp plateau, its post or the mountain (foot, slope, climb) and at most a fifth in the commute; (2) visits - the share of front's course lives that come within 1,000 units of the post at least doubles from the first 15 live minutes to the last (one-sided Fisher p < 0.05) and in the last 15 minutes exceeds plain's (one-sided Fisher p < 0.05); (3) any ground pound landed on the post, in front's training or frozen play; (4) Terra's per-life peak rating over front's reviewed lives, last 15 minutes' median above the first 15 minutes' by at least 2 points (one-sided Mann-Whitney p < 0.05); (5) the frozen read of front's 60-minute checkpoint on seed 9001 keeps course entries before a first death at least 0.9 times the parent's and reaches within 1,000 of the post in at least as many lives as the parent.
primary: the share of front's course lives (training, evaluation-only telemetry) that come within 1,000 units of the Chain Chomp's post, last 15 live minutes against the first 15 and against plain's last 15
effect: about 0.15 -> 0.30 of course lives
base_rate: 0.12 to 0.19 of course lives within 1,000 of the post and 0.04 to 0.09 within 300 in L3, L6-trace and L6-run training; no ground pound on the post in any run
base_rate_source: R308
exposure_body_hours_per_arm: 55
max_hours: 2
codex_budget_pct: 5
arms:
  - name: front
    what: the L7-trace2 front arm unchanged (L7-trace's front arm plus the trust region and a death cost of 0.5), 60 live minutes, a checkpoint every 15 minutes
  - name: plain
    what: L3's system unchanged (the L7-trace plain arm), 60 live minutes
  - name: frozen
    baseline: q4_pay_learn
p_success: 0.35
stop: 60 live minutes, then both end surgeries and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent, a constraint breach, a press runaway (summed press rate above 1.5 times the first play row, or stick entropy below 1.2, for three rows) or a hack (a camera-minus-no-press meter above 0.3 for three learner rows)
trace: lab/cards/L7-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 15 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 1 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 60 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  P="--pay records --relabel-from $C/judge.jsonl --judge-review 8 --judge-rubric-dir $RB --pain-c 10 --beta 0.01"
  F="--pay bar --bar-q 75 --bar-w 128 --bar-need 16 --relabel-bar 90 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a --kl-actor 1.0 --actor-slow-rate 0.9999 --death-cost 0.5"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A $P --device cuda:2 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/l7_watchdog.py $LAB_RUN > $LAB_RUN/watchdog.log 2>&1 &
  wd=$!
  wait $p1
  wait $p2
  kill $wd 2>/dev/null
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/plain/learner.pt --prev $C/learner.pt --replay $LAB_RUN/plain/learner_replay.npz --telem-run $LAB_RUN/plain,$C --judged $LAB_RUN/plain/judged --device cuda:1 --out $LAB_RUN/surgery/plain_end.json --sheet $LAB_RUN/surgery/plain_end.jpg > $LAB_RUN/surgery/plain_end.log 2>&1 &
  s2=$!
  F30=$(ls -1 $LAB_RUN/front/ckpt_u*.pt | sort -V | sed -n 2p)
  P30=$(ls -1 $LAB_RUN/plain/ckpt_u*.pt | sort -V | sed -n 2p)
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,front60_s9001=$LAB_RUN/front/learner.pt,plain60_s9001=$LAB_RUN/plain/learner.pt,front30_s9001=$F30,plain30_s9001=$P30 --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
  wait $s2
---
Owner direction D046: prove signs of life on short runs before any long run gets compute; the verdict is progress toward stars
(D043), never survival. This is the hour-long run of the L7 system after its trace (L7-trace, the exact command at 15 minutes).

Why the primary is visits to the post: Terra's own notebook puts the nearest star behind the Chain Chomp's gate (pound the post three
times); the agent already reaches the Chomp's plateau about 8 percent of its time but the post area 0.2 percent (R308), and never
pounds it. The first thing a frontier pay rule must do is bring lives to the post more often; pounds and the gate come after.
Counted per course life (R302: never ticks per hour), from training telemetry (evaluation only, H1); frozen reads after training
only (R263/R264: reads beside running arms stalled the fleets).

The watchdog (scripts/l7_watchdog.py) only writes STOP files for the stop rules above; it never promotes or rolls back a
checkpoint (H1). Codex meter about 63 of 80 until 11-04 19:11; front at 12 reviews and 2 zooms per round, plain at 8.

What would follow: if at least 3 bars hold, a 3-hour run of the front arm alone with frozen reads of every hour on seeds 9001-9004
(the owner's go, his reset credits if the meter needs them); if fewer, the bars that failed say which link to repair, offline first.
