---
id: L8-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With replay imitation (weight 0.1) re-fitting the actor to its own replayed decisions on the drifting world-model state, the frontier system with both bars at the 50th percentile keeps the parent's walk - into the course, onto the Chain Chomp's plateau, off the hillside - for 20 live minutes, where L7-run's arm without it spent 77 percent of its time before the course by minute 40.
falsifier: Any of - (1) a crash or NaN; (2) a press runaway (the last play row's summed press rate above 0.5) or stick entropy below 1.2 in any of the last three play rows; (3) the commute's share of play in the last 5 minutes above 0.35 (L7-run's arm 0.26 at the start, 0.35 at minutes 20-40, 0.77 at 40-50); (4) the share of course lives reaching the frontier (within 1,000 of the post, or the mountain's foot, slope or climb) in minutes 15-20 below half of minutes 0-5; (5) the hillside's share of play in the last 5 minutes above 0.20; (6) on the same commute windows, the KL between the parent's choices on its own state and the arm's choices on its own state above 0.15 at the end (R310's arm 0.27 at 15 minutes); (7) any live progress payment in the commute once the bar is set; (8) the surgery's mirror below cos 0.999 for the world model, actor or critic; (9) frozen course entries before a first death below 0.8 times the parent's on seed 9001.
primary: none - an instrument; play by zone over time, frontier reach per course life by 5-minute window, the parent-to-arm choice drift on commute windows, pay by zone, the end surgery and frozen reads of the arm and the parent on seed 9001
p_success: 0.5
max_hours: 1
codex_budget_pct: 1
stop: 20 live minutes, the surgery and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 10 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 1 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 20 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  F="--pay bar --bar-q 50 --bar-w 128 --bar-need 16 --relabel-bar 50 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a --kl-actor 1.0 --actor-slow-rate 0.9999 --death-cost 0.5 --bc 0.1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,front_s9001=$LAB_RUN/front/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
---
Why (R310, L7-run, and an offline test on R310's checkpoint): the frontier system lost its walk - L7-run's arm drifted onto the hillside,
then out of the course (commute 0.26, 0.23, 0.36, 0.35, 0.77 of play by 10-minute window; frontier reach per course life 0.26 to 0.00) -
and the actor itself barely moved. On the same 64-tick windows from R310's replay, the parent's actor and the 15-minute child's actor,
both reading the child's world-model state, differ by KL 0.005; the parent's actor on the parent's state and on the child's state differs
by 0.27 on the commute (lower battlefield 0.19, plateau 0.15). The world model's state drifted under a fixed actor. The old system
survived this because self-imitation on commute pay kept re-fitting the actor; without that pay nothing did, and the trust region (a KL
between the actor and its slow copy on the same drifting state) cannot see it. Replay imitation (--bc, commit ca180ff5) re-fits the actor to
its own replayed fresh decisions on the current state, paying nothing; self-imitation on the frontier's few paid rows can still move
those rows. Both bars at the 50th percentile (L8-run's amendment from L7-run's first 15 minutes): the median life's progress is never paid,
the plateau and beyond are while fewer than half the lives reach them.

The parent-to-arm drift (falsifier 6) is measured after training on the idle learner GPU with the R310 test script, on commute windows of
this run's replay. One arm alone on the fleet. Codex about 1 point.
