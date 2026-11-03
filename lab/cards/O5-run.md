---
id: O5-run
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The complete system (v4, lab/proposals/2026-11-02-one-v4.md) gets better at the game from its own play - continued from o5_start with its frontier memory and Terra inside, after 4 live hours its frozen play from power-on (its own memory, Terra off) reaches within 150 u of the Chain Chomp's post in more lives than o5_start's, and lands pounds on the post that the start does not.
falsifier: On frozen reads from power-on (seeds 9001-9004, 48 bodies x 6 game-minutes each, Terra off, each network with its own frontier memory) the final network does not reach within 150 u of the post in more lives than o5_start at one-sided Fisher p < 0.05; or a broken first window (course time within 300 u of the post below O5-trace3's 0.365% over the first 30 live minutes, a crash or NaN, no learner updates, no Terra pay).
primary: lives reaching within 150 u of the post in 6 game-minutes from power-on, final vs start, 192 lives each (frozen, own memory, Terra off); beside it lives with a pound on the post, stake-top episodes, stars, course time within 300 u, and the training-time read every 30 minutes (time at the post, pounds on the post, stake tops and stars per course body-hour)
effect: 0.24 -> 0.36 of 192 lives within 150 u (power about 0.8 at one-sided alpha 0.05)
base_rate: 2.4
base_rate_source: R361
exposure_body_hours_per_arm: 19.2
max_hours: 6
codex_budget_pct: 15
arms:
  - name: learn
    what: the complete system v4 from o5_start and its frontier memory, Terra on, 4 live hours, a checkpoint every 30 minutes
  - name: frozen
    baseline: o5_start
    what: the start, frozen, read from power-on with its own frontier memory (o5_start_frontier.npz) and Terra off
p_success: 0.3
stop: 4 live hours, then surgery, the post read and the frozen reads; earlier only for a crash, NaN, a constraint breach, a broken first window, or the Codex meter at Terra's cap (the owner resets it)
trace: lab/cards/O5-run.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core/baselines
  T5=/home/yezus/agent/runs/lab/O5-trace3/20261103-003945/learn
  S=/home/yezus/agent/runs/core/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 240 --ckpt $B/o5_start.pt --frontier-from $B/o5_start_frontier.npz --restart-every 20 --keep-min 30 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 481 --saves $S/learn --reserve-from $T5/reserve.npz --bar-from $T5/judge.jsonl --judge-rubric-dir $T5/rubrics > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/grow_read.py --train $LAB_RUN/learn --windows 30 --out $LAB_RUN/train_learn.json > /dev/null 2>&1
  r() { ~/venvs/gpu/bin/python scripts/squirrel_watch.py --envs 48 --minutes 6 --stick 0.75 --reader /home/yezus/agent/runs/core/senses/reader.pt --driver one.py --extra "--plan all --frontier-from $4" --delay $5 --device cuda:$1 --gpus $1 --seed $2 --ref "$3" --out $LAB_RUN/watch_s$2 > $LAB_RUN/watch_s$2_$6.log 2>&1; }
  F=$LAB_RUN/learn/net.pt
  M=$LAB_RUN/learn/frontier.npz
  ( r 0 9001 start=$B/o5_start.pt $B/o5_start_frontier.npz 0 start; r 0 9001 final=$F $M 0 final; r 0 9004 start=$B/o5_start.pt $B/o5_start_frontier.npz 0 start ) &
  ( r 1 9002 start=$B/o5_start.pt $B/o5_start_frontier.npz 60 start; r 1 9002 final=$F $M 0 final; r 1 9004 final=$F $M 0 final ) &
  ( r 2 9003 start=$B/o5_start.pt $B/o5_start_frontier.npz 120 start; r 2 9003 final=$F $M 0 final ) &
  wait
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
---

Session 2 of 11-02 (11-03 01:15). The complete system's long run: single learning arm and its frozen start, on the owner's words
(11-02 night) "don't waste time testing and comparing results with long runs" - the charter's shuffled-control arm is dropped only
on his logged override. Codex meter 97 at 01:05 (Terra stops at 98): the owner resets it before launch. The frozen reads run after
training on three GPUs a minute apart (parallel reads started together hang on shared game ports, R361).
