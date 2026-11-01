---
id: L6-run2
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The full build of D042 (L6-trace), continued from q4_pay_learn for 3 live hours beside L3's system on the same Codex budget and GPUs, gets further toward the stars on its thinker's list from power-on - more frozen lives climb the mountain path toward the King Bob-omb star - because its memory reaches beyond 6.4 s, the thinker's progress sense and the harm senses shape its world model, and its imagination no longer drifts at the frontier (R305).
falsifier: On the final checkpoints' frozen reads (seeds 9001-9004, 192 lives per arm), fewer than 8 full-arm lives climb above 1,600 on the mountain path before a first death, or that count does not exceed both the plain arm's and the parent's at one-sided Fisher p < 0.05 (Q4's exit test); course entries before a first death below the parent's at one-sided Fisher p < 0.05 is a regression either way.
primary: Q4's primary - frozen lives (48 bodies x 6 game-minutes from power-on, seeds 9001-9004) that climb above 1,600 on the mountain path before a first death, full against plain and the parent at the final checkpoint
effect: about 0-2 -> at least 8 of 192 lives (Q4's bar); stars are reported but cannot be the primary while their rate is 0 (charter)
base_rate: 0 to 2 of 192 frozen lives climb above 1,600 on the mountain path (L4 and L5 0 of 96, R262 frozen copy 0 of 192, learn 2 of 432 over all reads)
base_rate_source: R302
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
p_success: 0.12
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
  F="--beta 0 --goal-p 0 --use-sc 1 --wm-senses 1 --ps-wm 1.0 --imag-ps 0.5 --pain-im 1.0 --cont-im 1 --burn-in 16 --live-focus 0.25 --focus-harm 1 --sense-adv 1.0 --death-at a"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/full $A $F --device cuda:2 --learn-device cuda:0 > $LAB_RUN/full.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run $LAB_RUN/plain $A --beta 0.01 --device cuda:2 --learn-device cuda:1 > $LAB_RUN/plain.log 2>&1 &
  p2=$!
  W="--envs 48 --minutes 6 --stick 0.75 --reader $RD"
  sleep 120
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_curve_s9001 --arms full=$LAB_RUN/full,plain=$LAB_RUN/plain --until $LAB_RUN/TRAINED --device cuda:2 --gpus 2 --seed 9001 $W > $LAB_RUN/watch_curve_s9001.log 2>&1 &
  w1=$!
  wait $p1
  wait $p2
  mkdir -p $LAB_RUN/surgery
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/full/learner.pt --prev $C/learner.pt --replay $LAB_RUN/full/learner_replay.npz --telem-run $LAB_RUN/full,$C --judged $LAB_RUN/full/judged --device cuda:0 --out $LAB_RUN/surgery/full_end.json --sheet $LAB_RUN/surgery/full_end.jpg > $LAB_RUN/surgery/full_end.log 2>&1 &
  s1=$!
  ~/venvs/gpu/bin/python scripts/surgery.py --ckpt $LAB_RUN/plain/learner.pt --prev $C/learner.pt --replay $LAB_RUN/plain/learner_replay.npz --telem-run $LAB_RUN/plain,$C --judged $LAB_RUN/plain/judged --device cuda:1 --out $LAB_RUN/surgery/plain_end.json --sheet $LAB_RUN/surgery/plain_end.jpg > $LAB_RUN/surgery/plain_end.log 2>&1 &
  s2=$!
  touch $LAB_RUN/TRAINED
  wait $s1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_curve_s9002 --arms full=$LAB_RUN/full,plain=$LAB_RUN/plain --until $LAB_RUN/TRAINED --last 6 --device cuda:0 --gpus 0 --seed 9002 --delay 30 $W > $LAB_RUN/watch_curve_s9002.log 2>&1 &
  w2=$!
  wait $s2
  (for seed in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out $LAB_RUN/watch_final_s$seed --ref parent_s$seed=$C/learner.pt,full_s$seed=$LAB_RUN/full/learner.pt,plain_s$seed=$LAB_RUN/plain/learner.pt --device cuda:1 --gpus 1 --seed $seed --delay 60 $W > $LAB_RUN/watch_final_s$seed.log 2>&1; done) &
  w3=$!
  wait $w1
  wait $w2
  wait $w3
  ~/venvs/gpu/bin/python scripts/l6_compare.py $LAB_RUN/watch_final_s9001 $LAB_RUN/watch_final_s9002 $LAB_RUN/watch_final_s9003 $LAB_RUN/watch_final_s9004 --a full@0 --b plain@0 --parent parent@0 > $LAB_RUN/compare_final.json
  ~/venvs/gpu/bin/python scripts/l6_compare.py $LAB_RUN/watch_curve_s9001 $LAB_RUN/watch_curve_s9002 > $LAB_RUN/compare_curve.json
---
Restart of L6-run with two corrections found in its first 15 minutes (owner, 11-01 ~01:00: "make sure all hyper parameters are correct
for that run ... we dont want to learn that after 1 hr the agent never improved and regressed in its learning or got stuck"): in L6-run
the full arm's self-imitation weight rose 0.10 -> 0.31 in 12 minutes while the plain arm's stayed 0.11-0.16, so the build was imitating
its routine harder - the commute that earns 98.5 percent of the pay - which is the local optimum to avoid. Two settings fed it:
(1) --live-focus replayed the approach to payments, most of them in the commute; now it centres only on deaths and pain (--focus-harm 1),
which is what it was for (dense data for the pain, death and danger senses). (2) Imagination's progress-sense change and predicted pain
were mixed into the extrinsic value, which is also self-imitation's baseline; now they form their own value stream with its own
normalised advantage (--sense-adv 1.0), so the baseline stays the value of stored rewards and imagination - which R305 showed no longer
drifts at the frontier - gets its own voice in the actor. With both off the code is bit-identical to L6-run's.

During training each 30-minute checkpoint of both arms is read frozen on seed 9001 (PRO 5000, both arms slowed alike), so a stall or
regression is seen by hour 1, not after hour 3. Stop rules: a press runaway (summed press rate above 1.5 times the first window's, or stick
entropy below 1.2, for three rows), a reward hack (imagination's or the credit's camera-minus-no-press meter above 0.3 for three rows, or
paid progress per life rising while Terra's per-life peak rating falls over an hour), a crash or NaN, or the Codex meter at 78 stop the
arm and are reported; a stall or regression in frozen play is reported to the owner, not acted on automatically (H1: telemetry never
promotes or rolls back a checkpoint).

Owner override D042 ("you need to complete the build in one go and then test it and run brain surgery on it after live runs"). Primary amended
by D043 at about 5 live minutes, before any read ("we are after stars and beating the game and not just surviving"): the run and its
reads are unchanged; deaths per life is now a side line.
The commands are L6-trace's (its log is this card's trace, lab/cards/L6-run.trace.md) with 180 live minutes and a checkpoint every 30
minutes. The plain arm is L3's system on the same budget; with every new switch off the code trains bit-identically to 68586e07.

Reads (evaluation telemetry only), spread over the three GPUs: every 30-minute checkpoint of both arms on seeds 9001 and 9002 (the
curve of play against hours), the final checkpoints (learner.pt) and the parent on all four seeds (the verdict, 192 lives each; the
parent is read again with this code because R305 found its read differs from R300's, not because of this build). Both arms' end surgery: pull shares per optimiser, the sense heads before real hits and deaths, imagination drift against real
play (R248's test), dead and saturated units, credit before payments and deaths.

Beside the primary, every route to Terra's zero-star list, for both arms and the parent: stars from the counter reader (King Bob-omb on
the summit, Chain Chomp's gate, 8 red coins, 100 coins); closest approach to the summit plateau and lives within 5,000 of it; lives
within 300 and 1,000 units of the Chain Chomp's post; coins per life; course entries before a first death; then deaths and health
lost per body-minute; and the looked-at contact sheets. Evaluation telemetry only.
