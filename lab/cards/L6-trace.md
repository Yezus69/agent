---
id: L6-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The full build of D042 - the player's memory stored with every replay row and training windows started from it, the agent's own sensed scalars entering the world model, pain, death, danger and the progress sense shaping the world model's state, imagination charged for predicted pain and stopped at predicted deaths, curiosity and hindsight goals switched off - runs end to end live beside the current system (L3's) for 15 minutes from q4_pay_learn, with every instrument reading true.
falsifier: Any of - a crash or NaN in either arm; in the full arm after minute 10, fewer than 30 percent of training windows starting from a stored state, any world-model sense loss not finite, or the progress sense's held-out pair accuracy below 0.85; the surgery's mirror below cos 0.999 for the world model, actor or critic in either arm; a press runaway (summed press rate in the last play row above 1.5 times the first); the parent's frozen read on seed 9001 not reproducing R300 (course before a first death 45 of 48, 5 deaths); the full arm's frozen course entries before a first death below 0.8 times the parent's on seed 9001.
primary: none - an instrument; the learner logs, both end surgeries (sense heads before real hits and deaths, imagination drift, pull shares), one frozen read per arm and the parent's on seed 9001
p_success: 0.6
max_hours: 1
codex_budget_pct: 1
stop: 15 live minutes, the surgeries and the frozen reads; earlier only for a crash, NaN, the Codex meter at 80 percent or a constraint breach
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  C=/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn
  B=/home/yezus/agent/runs/lab/Q4-up-boot/pool_rise2
  H=/home/yezus/agent/runs/lab/Q4-health2/20261031-141207/health/health.pt
  RD=/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt
  RB=/home/yezus/agent/runs/lab/L3-upgrade/20261031-185642/up/rubrics
  A="--labels $L --seed 21 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0 --ratio 16 --envs 32 --restart-every 6 --keep-min 0 --archive 0 --cap 900000 --gpus 2 --progress 1 --ps-every 4 --frames 1 --ps-median 200 --death-cost 1.0 --ckpt $C/learner.pt --judged-boot $B --judge-review 8 --judge-every 120 --judge-effort high --judge-margin 1.0 --pay records --relabel 1 --repay 1 --relabel-from $C/judge.jsonl --ps-tau 5 --ps-huber 2 --judged-front 32 --judged-share 0.25 --ps-pre 2000 --pawr 0.05 --pawr-k 30 --pawr-warm 1000 --save-replay 1 --minutes 15 --judge-game 1 --judge-rubric-dir $RB --reader $RD --coin-pay 0.1 --star-pay 20 --health $H --pain 1 --pain-out 1 --pain-k 10 --pain-c 10"
  F="--beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --death-at a"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/full $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/full.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A --beta 0.01 --device cuda:2 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  wait $p1
  wait $p2
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/full/learner.pt --prev $C/learner.pt --replay $LAB_RUN/full/learner_replay.npz --telem-run $LAB_RUN/full,$C --judged $LAB_RUN/full/judged --device cuda:0 --out $LAB_RUN/surgery/full_end.json > $LAB_RUN/surgery/full_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/plain/learner.pt --prev $C/learner.pt --replay $LAB_RUN/plain/learner_replay.npz --telem-run $LAB_RUN/plain,$C --judged $LAB_RUN/plain/judged --device cuda:1 --out $LAB_RUN/surgery/plain_end.json > $LAB_RUN/surgery/plain_end.log 2>&1 &
  s2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch --ref parent_s9001=$C/learner.pt,full_s9001=$LAB_RUN/full/learner.pt,plain_s9001=$LAB_RUN/plain/learner.pt --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 --reader $RD > $LAB_RUN/watch.log 2>&1
  wait $s1
  wait $s2
---
Owner override D042 ("you need to complete the build in one go and then test it and run brain surgery on it after live runs"), after
D040/D041. The build is commit 36f485d2; with every new switch off it trains bit-identically to 68586e07, so the plain arm is L3's
system (8 reviews per round in both arms for the Codex budget: the meter is at 61 of the 80 cap until 11-04 19:11).

What the full arm changes, and why (docs/SYSTEM.md, R246-R254, R281, R294):
- Memory: training windows started from zero memory and lasted 6.4 s, so nothing older than 6.4 s could be learned; a climb looks
  like the hillside without knowing where Mario came from (R246, R249). Now each window starts from the player's stored state.
- Senses as inputs and as targets: the state kept the health display 73.6 percent of the time (R281); pay depends on the session
  record the critic could not see, which is why the reward head was silent in imagination (R247). Health, lives, coins, stars, the
  paid level, its gap to the record and the session clock now enter with each frame and are rebuilt from the state; pain, death and
  3-s danger are predicted from the state with gradient into it; the progress sense's loss joins the world model's.
- Imagination: predicted pain is a cost and predicted death ends the return; the progress sense's change pays at weight 0.5
  (R247 turned its alignment from -0.29 to +0.94, R248 warned of drift - the surgery now measures it).
- Deaths are booked at the fade's first dark frame, about a second nearer the fatal act than when the screen comes back.
- Curiosity (0.00 percent of the actor's step) and hindsight goals (0.03 percent) are off; their compute pays for the rest
  (188 ms per update against 197 ms for the plain arm, timed idle).
- Pain stays out of stored rewards (R294).

Layout: both players and all 64 games on the PRO 5000 (cuda:2), each learner alone on a 4090 (R303: same speed either way; the
learner is the bottleneck). Telemetry is written for evaluation only.
