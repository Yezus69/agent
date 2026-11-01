---
id: L6-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The full build of D042 (L6-trace), continued from q4_pay_learn for 3 live hours beside L3's system on the same Codex budget and GPUs, plays better from power-on - it dies less while its course entries before a first death hold - because pain, death and danger now shape its world model and steer imagination, and its memory reaches beyond 6.4 s.
falsifier: On the final checkpoints' frozen reads (seeds 9001-9004, 192 lives per arm), the full arm's deaths are not below the plain arm's at one-sided exact p < 0.05, or its course entries before a first death fall below the parent's at one-sided Fisher p < 0.05.
primary: frozen deaths per life (48 bodies x 6 game-minutes from power-on, seeds 9001-9004), full against plain at the final checkpoint
effect: 0.41 -> 0.25 deaths per life; 192 lives per arm give about 79 against 48 deaths, one-sided exact p about 0.003, power about 0.85
base_rate: 0.41 deaths per frozen life for L3's system after 30 minutes (L4 plain, 39 of 96)
base_rate_source: R301
exposure_body_hours_per_arm: 150
max_hours: 5
codex_budget_pct: 8
arms:
  - name: full
    what: the full build (the F flags) continued from q4_pay_learn
  - name: plain
    what: L3's system continued from q4_pay_learn with the same 8 reviews per round
  - name: frozen
    baseline: q4_pay_learn
p_success: 0.3
stop: 3 live hours, then the frozen reads and both end surgeries; earlier only for a crash, NaN, the Codex meter at 78 percent or a constraint breach
trace: lab/cards/L6-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 30 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 8 --judge-every 120 --judge-effort high --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 180 --judge-game 1 --judge-rubric-dir $RB --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10 --pain-c 10"
  F="--beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --death-at a"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/full $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/full.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A --beta 0.01 --device cuda:2 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/full/learner.pt --prev $C/learner.pt --replay $LAB_RUN/full/learner_replay.npz --telem-run $LAB_RUN/full,$C --judged $LAB_RUN/full/judged --device cuda:0 --out $LAB_RUN/surgery/full_end.json --sheet $LAB_RUN/surgery/full_end.jpg > $LAB_RUN/surgery/full_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/plain/learner.pt --prev $C/learner.pt --replay $LAB_RUN/plain/learner_replay.npz --telem-run $LAB_RUN/plain,$C --judged $LAB_RUN/plain/judged --device cuda:1 --out $LAB_RUN/surgery/plain_end.json --sheet $LAB_RUN/surgery/plain_end.jpg > $LAB_RUN/surgery/plain_end.log 2>&1 &
  s2=$!
  W="--envs 48 --minutes 6 --stick 0.75 --reader $RD --gpus 2"
  touch $LAB_RUN/TRAINED
  for seed in 9001 9002; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_s$seed --arms full=$LAB_RUN/full,plain=$LAB_RUN/plain --until $LAB_RUN/TRAINED --last 6 --device cuda:2 --seed $seed $W > $LAB_RUN/watch_s$seed.log 2>&1; done &
  w1=$!
  wait $s1
  wait $s2
  for seed in 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_s$seed --ref full_s$seed=$LAB_RUN/full/learner.pt,plain_s$seed=$LAB_RUN/plain/learner.pt --device cuda:0 --seed $seed $W --delay 30 > $LAB_RUN/watch_s$seed.log 2>&1; done &
  w2=$!
  for seed in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_parent_s$seed --ref parent_s$seed=$C/learner.pt --device cuda:1 --seed $seed $W --delay 60 > $LAB_RUN/watch_parent_s$seed.log 2>&1; done &
  w3=$!
  wait $w1
  wait $w2
  wait $w3
  for seed in 9001 9002; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_final_s$seed --ref full_s$seed=$LAB_RUN/full/learner.pt,plain_s$seed=$LAB_RUN/plain/learner.pt --device cuda:2 --seed $seed $W > $LAB_RUN/watch_final_s$seed.log 2>&1; done
  ~/venvs/gpu/bin/python scripts/l6_compare.py $LAB_RUN/watch_final_s9001 $LAB_RUN/watch_final_s9002 $LAB_RUN/watch_s9003 $LAB_RUN/watch_s9004 $LAB_RUN/watch_parent_s9001 $LAB_RUN/watch_parent_s9002 $LAB_RUN/watch_parent_s9003 $LAB_RUN/watch_parent_s9004 --a full@0 --b plain@0 --parent parent@0 > $LAB_RUN/compare_final.json
  ~/venvs/gpu/bin/python scripts/l6_compare.py $LAB_RUN/watch_s9001 $LAB_RUN/watch_s9002 > $LAB_RUN/compare_curve.json
---
Owner override D042 ("you need to complete the build in one go and then test it and run brain surgery on it after live runs").
The commands are L6-trace's (its log is this card's trace, lab/cards/L6-run.trace.md) with 180 live minutes and a checkpoint every 30
minutes. The plain arm is L3's system on the same budget; with every new switch off the code trains bit-identically to 68586e07.

Reads (evaluation telemetry only): every 30-minute checkpoint of both arms on seeds 9001-9002 (the curve of play against hours), the
final checkpoints (learner.pt) on all four seeds (the verdict, 192 lives per arm), the parent on all four seeds (the no-regression
line). Both arms' end surgery: pull shares per optimiser, the sense heads before real hits and deaths, imagination drift against real
play (R248's test), dead and saturated units, credit before payments and deaths.

Beside the primary, reported for both arms: health lost and hits per body-minute, climbs above 1,600 on the mountain (Q4's primary),
closest approaches to the summit and to the Chain Chomp's post, course entries before a first death, and the looked-at contact sheets.
