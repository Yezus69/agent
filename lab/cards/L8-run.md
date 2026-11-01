---
id: L8-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Paid for the progress of its better-than-median lives - the frontier system of L7-run with both bars at the 50th percentile instead of the 75th - the agent keeps its route onto the Chain Chomp's plateau and the mountain and reaches that frontier more often as its own play grows over one live hour from q4_pay_learn, where the 75th-percentile bar let it drift onto the dead-end hillside.
falsifier: Fewer than 3 of the 5 sign-of-life bars hold. (1) pay - at least half of the arm's positive progress pay over the hour (live bar payments and Terra relabels) on the Chain Chomp plateau, its Chomp area and post or the mountain (foot, slope, climb), at most a fifth in the commute and at most 0.05 on the hillside; (2) visits - the share of course lives that reach the frontier (within 1,000 units of the post, or the mountain's foot, slope or climb) in the last 15 live minutes at least 1.5 times the first 15 minutes' (one-sided Fisher p < 0.05); (3) any ground pound landed on the post or any life at least 2 s above 1,600 on the mountain, in training or frozen play; (4) the frozen read of the 60-minute checkpoint on seed 9001 keeps course entries before a first death at least 0.9 times the parent's and reaches the frontier before a first death in at least as many lives as the parent; (5) frozen lives reaching the frontier at the 60-minute checkpoint above those at the 15-minute checkpoint.
primary: the share of course lives (training, evaluation-only telemetry) that reach the frontier, last 15 live minutes against the first 15
effect: about 0.2 -> 0.3 of course lives
base_rate: 0.26, 0.11, 0.07 of course lives reached the frontier in L7-run's front arm by 5-minute window (75th-percentile bars); about 0.25 in L3's system; the parent's frozen read 14 of 48 lives; no pound on the post and no spiral climb above 1,600 in any recent run
base_rate_source: R310
exposure_body_hours_per_arm: 80
max_hours: 2
codex_budget_pct: 3
arms:
  - name: front
    what: L7-run's front arm with --bar-q 50 and --relabel-bar 50, alone on the fleet, 60 live minutes, a checkpoint every 15 minutes
  - name: frozen
    baseline: q4_pay_learn
p_success: 0.3
stop: 60 live minutes, then the surgery and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent, a constraint breach, a press runaway (summed press rate above 1.5 times the first play row, or stick entropy below 1.2, for three rows) or a hack (a camera-minus-no-press meter above 0.3 on five consecutive learner rows where its term is active)
trace: lab/cards/L8-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 15 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 1 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 60 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  F="--pay bar --bar-q 50 --bar-w 128 --bar-need 16 --relabel-bar 50 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a --kl-actor 1.0 --actor-slow-rate 0.9999 --death-cost 0.5"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/l7_watchdog.py $LAB_RUN front > $LAB_RUN/watchdog.log 2>&1 &
  wd=$!
  wait $p1
  kill $wd 2>/dev/null
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  K=$(ls -1 $LAB_RUN/front/ckpt_u*.pt | sort -V)
  F15=$(echo "$K" | sed -n 1p)
  F30=$(echo "$K" | sed -n 2p)
  F45=$(echo "$K" | sed -n 3p)
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,front60_s9001=$LAB_RUN/front/learner.pt,front15_s9001=$F15,front30_s9001=$F30,front45_s9001=$F45 --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
---
Owner direction D046 (sign of life on short runs before any long run); the verdict is progress toward stars (D043). One change from
L7-run's front arm, decided from data before launch: both bars move from the 75th to the 50th percentile.

Why (R310 and L7-run's first 15 minutes, evaluation-only telemetry): at the 75th percentile the pay is frontier-only but sparse - about
4 units per 15 minutes against about 10 for coins, so coin runs in the lower battlefield took 78 percent of self-imitation's rows - and
nothing kept the route: frontier reach per course life fell 0.26, 0.11, 0.07 by 5-minute windows and the dead-end hillside rose from
11 to 17 percent of play, as in L7-trace2. L3's plain arm stays off the hillside because Terra's within-life rises pay its plateau
lives (+7 points over the lower battlefield, the hillside -1). On today's 160 fine-notebook reviews a Terra bar at the 50th percentile
pays 41 of 81 plateau lives and 2 of 23 hillside-only lives (75th: 13 and 0; 25th: 61 and 13) with 75 percent of its pay on the
frontier and the plateau and none in the commute; offline the progress bar at the 50th percentile put 76 percent there (R308). So the
agent is paid for whatever beats its median life - the commute and the routine never, the plateau and beyond while it still reaches them
in fewer than half its lives.

One arm alone on the fleet (about 27 ticks per second per body against 17 with two arms, so about 80 body-hours in the hour); the
judgement is the arm's own trend and its frozen reads beside the parent's. The trace is L7-trace2's run of the same code path
(lab/cards/L8-run.trace.md). The watchdog's camera rule counts only rows where the decision credit acts and needs five in a row:
L7-run's plain arm was stopped by three rows whose first came while the credit was still warming up. Codex meter about 65 of 80.
