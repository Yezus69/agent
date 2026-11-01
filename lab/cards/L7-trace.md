---
id: L7-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The frontier system of D046 - progress paid only above the agent's own typical session peak, the thinker's relabel paid only above its recent lives' peak ratings and given to every reviewed life, review frames dense on the furthest part of each life, the thinker's finer per-star notebook, zoom live, replay focus on frontier payments and pain counted once in the decision credit, on top of D042's full build - runs end to end live beside L3's system for 15 minutes from q4_pay_learn with every instrument reading true.
falsifier: Any of - (1) a crash or NaN in either arm; (2) in the front arm the progress bar still unset after minute 6, or any live progress payment written in the commute once the bar is set (evaluation-only zone at the payment row); (3) of the front arm's positive progress pay after the warm-up (live and relabel), less than half on the Chain Chomp plateau, its post or the mountain (foot, slope, climb), or more than a fifth in the commute; (4) any failed review or zoom call, no zoom answered, the fine notebook naming fewer than 8 milestones for the Chain Chomp star, or dense reviews with fewer than half their frames on the life's top-30-percent sense ticks; (5) a press runaway (summed press rate in the last play row above 1.5 times the first) or stick entropy below 1.2, or a camera-minus-no-press meter of imagination or the decision credit above 0.3 in the last learner rows; (6) the surgery's mirror below cos 0.999 for the world model, actor or critic in either arm; (7) the front arm's frozen course entries before a first death below 0.8 times the parent's on seed 9001.
primary: none - an instrument; pay by zone, reviews and zooms, learner logs, both end surgeries and one frozen read per arm and of the parent on seed 9001
p_success: 0.55
max_hours: 1
codex_budget_pct: 2
stop: 15 live minutes, the surgeries and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 0 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 1 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 15 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  P="--pay records --relabel-from $C/judge.jsonl --judge-review 8 --judge-rubric-dir $RB --pain-c 10 --beta 0.01"
  F="--pay bar --bar-q 75 --bar-w 128 --bar-need 16 --relabel-bar 90 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A $P --device cuda:2 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/plain/learner.pt --prev $C/learner.pt --replay $LAB_RUN/plain/learner_replay.npz --telem-run $LAB_RUN/plain,$C --judged $LAB_RUN/plain/judged --device cuda:1 --out $LAB_RUN/surgery/plain_end.json --sheet $LAB_RUN/surgery/plain_end.jpg > $LAB_RUN/surgery/plain_end.log 2>&1 &
  s2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,front_s9001=$LAB_RUN/front/learner.pt,plain_s9001=$LAB_RUN/plain/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
  wait $s2
---
Owner direction D046 (11-01 01:30): stop paying the commute, put Terra's budget on the frontier, run --judge-zoom live, give Terra
every tool that raises the odds of a star without cheating, complete the full system, and prove signs of life on short runs before
any long run. This card is the trace that every later card on this command cites.

Why each change (R308, offline on 7 stored arms): today's session records pay the commute 51 percent of all pay and the frontier 2
percent; records above the agent's own 75th-percentile session peak pay the commute nothing and the Chain Chomp plateau, its post and
the mountain 96 percent. The progress sense resolves the course poorly (the Chomp area only 0.5 units above the lower battlefield,
where Terra rates it 1.4 units above inside a life), so the thinker's relabel - now paid above its own recent lives' 90th-percentile
peak and given to every reviewed life - carries most frontier pay, and the thinker is shown each life's furthest part densely, with
zoom inside it and a notebook that names each hard step (for the gate: reaching the post, standing on it, each pound and the post
sinking). The parent's single-star reviews fail the Terra bar (16 percent frontier), so the old replay keeps only its deaths, coins and
pain. Pain near the Chomp runs about 20 times its rate elsewhere; counted 10 times in the decision credit it taught avoidance of the
post, so the front arm counts it once (D043: stars, not survival).

The plain arm is L6-run2's plain arm (L3's system) unchanged. Both players and all 64 games on the PRO 5000, each learner alone on a
4090. Codex meter about 62 of 80 until 11-04 19:11; this card's two arms about 1-2 points.
