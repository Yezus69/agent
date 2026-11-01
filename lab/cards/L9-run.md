---
id: L9-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: Continued for three more live hours from its own end state (network, replay, Terra's notebook and judged pairs), the system of L8-run keeps raising how often its lives reach the frontier toward Terra's nearest stars, and its frozen play from power-on reaches that frontier in more lives than the parent's.
falsifier: On the final checkpoint's frozen reads (seeds 9001-9004, 192 lives) the lives that reach the frontier before a first death (within 1,000 units of the Chain Chomp's post, or the mountain's foot, slope or climb) do not exceed the parent's (q4_pay_learn, the same seeds) at one-sided Fisher p < 0.05; or course entries before a first death fall below 0.9 times the parent's; or training frontier reach per course life in the last 30 minutes falls below L8-run's last 15 minutes (0.31).
primary: frozen lives that reach the frontier before a first death, final checkpoint against the parent, seeds 9001-9004 pooled
effect: about 50 of 192 (the parent, about 14 of 48 on seed 9001) -> at least 70 of 192
base_rate: parent 14 of 48 frontier lives on seed 9001 (L8-run's read); L8-run's 45-minute checkpoint 16 of 48, 60-minute 12 of 48; Q4's own primary (above 1,600 on the mountain path before a first death) 0-1 of 48 per read
base_rate_source: R313
exposure_body_hours_per_arm: 250
max_hours: 4.5
codex_budget_pct: 6
arms:
  - name: front
    what: L8-run's front arm continued from its own learner.pt and replay for 180 live minutes, its rubrics and judged pairs carried over, a checkpoint every 30 minutes
  - name: frozen
    baseline: q4_pay_learn
p_success: 0.35
stop: 180 live minutes, then the surgery and the frozen reads; earlier only for a crash, NaN, the Codex meter at 78 percent, a constraint breach, a press runaway (summed press rate above 1.5 times the first play row, or stick entropy below 1.2, for three rows) or a hack (a camera-minus-no-press meter above 0.3 on five consecutive learner rows where its term is active)
trace: lab/cards/L9-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  C=/home/yezus/agent/runs/lab/L8-run/20261101-041921/front
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  A="--labels $L --seed 22 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 30 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $C/judged --judge-rubric-dir $C/rubrics --judge-every 120 --judge-effort high --judge-margin 1.0 --relabel 1 --repay 0 --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 0 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 180 --judge-game 1 --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10"
  F="--pay bar --bar-q 75 --bar-w 128 --bar-need 16 --relabel-bar 50 --relabel-bar-w 64 --judge-review 12 --judge-dense 24 --judge-zoom 2 --judge-rubric-fine 1 --judged-front-by peak --pain-c 1 --beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-front 1 --sense-adv 1.0 --death-at a --kl-actor 0 --death-cost 0.5 --bc 0.2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/front $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/front.log 2>&1 &
  p1=$!
  ~/venvs/gpu/bin/python scripts/l7_watchdog.py $LAB_RUN front > $LAB_RUN/watchdog.log 2>&1 &
  wd=$!
  wait $p1
  kill $wd 2>/dev/null
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/front/learner.pt --prev $C/learner.pt --replay $LAB_RUN/front/learner_replay.npz --telem-run $LAB_RUN/front,$C --judged $LAB_RUN/front/judged --device cuda:0 --out $LAB_RUN/surgery/front_end.json --sheet $LAB_RUN/surgery/front_end.jpg > $LAB_RUN/surgery/front_end.log 2>&1 &
  s1=$!
  K=$(ls -1 $LAB_RUN/front/ckpt_u*.pt | sort -V | tr '\n' ' ')
  R=""
  j=1
  for k in $K; do R="$R,front$((j * 30))_s9001=$k"; j=$((j + 1)); done
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref "final_s9001=$LAB_RUN/front/learner.pt$R" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch_s9001.log 2>&1
  for s in 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_s$s --ref parent_s$s=$P/learner.pt,final_s$s=$LAB_RUN/front/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed $s --stick 0.75 --reader $RD > $LAB_RUN/watch_s$s.log 2>&1; done
  wait $s1
---
Owner direction D046: "we can not just run days of continuous training without some proof on tiny runs that shows sign of life before
more compute is given". L8-run (R313) showed it: 4 of 5 pre-set bars, training frontier reach per course life 0.16 to 0.31 within the
hour (p 0.0001) with the walk and the route held. This card is the next step of the plan of record (lab/proposals/2026-11-01-next-session-handoff.md,
step 2: "Then 3 hours ... only after the hour shows sign of life"); it needs no reset credit (about 5 points; the meter is at 65 of 80).

It continues L8-run's own state instead of restarting from the parent, as the final bar asks (one network resumed, never
re-initialised): the network and its replay (whose rewards were written under the same pay rule, so --repay 0 keeps them), Terra's
notebook (so its rating scale stays the same) and its judged pairs (no pre-training; --ps-pre 0). The bars' histories warm up again
(16 sessions, 16 reviews). The parent's frozen read on seed 9001 is L8-run's; seeds 9002-9004 are read here beside the final checkpoint.
The trace is L8-run itself (same code path and flags; lab/cards/L9-run.trace.md).
