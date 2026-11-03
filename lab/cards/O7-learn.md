---
id: O7-learn
question: Q4
kind: learning
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: v6 (lab/proposals/2026-11-03-one-v6.md) gets better at the game from its own play in one live hour while Terra teaches - after the hour its frozen play from power-on (its own memory, Terra off) reaches within 150 u of the Chain Chomp's post in more lives than o7_start's - and the same system without Terra (control arm, own pay from its frozen progress sense, no new labels, advice or events) improves less, which measures how much the agent's learning still depends on Terra
falsifier: On frozen reads from power-on (seeds 9001-9004, 48 bodies x 6 game-minutes each, Terra off, each network with its own frontier memory) the learn arm's final network does not reach within 150 u of the post in more lives than o7_start at one-sided Fisher p < 0.05; or a broken first window (no own pay, no learner updates, no Terra labels in the learn arm, a crash or NaN, a part without gradient)
primary: lives reaching within 150 u of the Chain Chomp's post in 6 game-minutes from power-on, learn final vs o7_start, 192 lives each (frozen, own memory, Terra off); beside it control final vs o7_start and learn vs control, lives above 1,600 on the mountain before a first death (Q4's primary), stake tops, pounds on the post, stars, course entries and castle reach before a first death (no regression); training-time practice share, pounds and stake tops per course body-hour every 10 minutes; Terra's tokens per hour
effect: 0.24 -> 0.36 of 192 lives within 150 u (power about 0.8 at one-sided alpha 0.05)
base_rate: 2.4
base_rate_source: R361
exposure_body_hours_per_arm: 19.2
max_hours: 2.5
codex_budget_pct: 5
arms:
  - name: learn
    what: v6 from o7_start and its frontier memory, Terra on (reviews by claim / new places / random, labels for the progress sense, event sense and advice head, spot advice, event pay), 24 bodies, 1 live hour
  - name: control
    what: the same system, start and memory with Terra off (--judge-every 0) - own pay from its progress sense, no new Terra labels, advice or events - 24 bodies, 1 live hour; the thinker-off arm (charter, How progress is measured)
  - name: frozen
    baseline: o7_start
    what: the start, frozen, read from power-on with its own frontier memory and Terra off
p_success: 0.25
stop: 1 live hour, then surgery, the post reads and the frozen reads; earlier only for a crash, NaN, a constraint breach, a broken first window, or the Codex meter at Terra's cap
trace: lab/cards/O7-learn.trace.md
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/core/baselines
  T7=/home/yezus/agent/runs/lab/O7-trace/20261103-071659/learn
  S=/home/yezus/agent/runs/core/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 24 --minutes 60 --ckpt $B/o7_start.pt --frontier-from $B/o7_start_frontier.npz --restart-every 20 --keep-min 20 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 501 --saves $S/learn --reserve-from $T7/reserve.npz --bar-from $T7/judge.jsonl --judge-rubric-dir $T7/rubrics > $LAB_RUN/learn.log 2>&1 &
  sleep 90
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --envs 24 --minutes 60 --ckpt $B/o7_start.pt --frontier-from $B/o7_start_frontier.npz --restart-every 20 --keep-min 20 --device cuda:2 --gpus 2 --learn-device cuda:0 --seed 502 --judge-every 0 --saves $S/control --reserve-from $T7/reserve.npz > $LAB_RUN/control.log 2>&1 &
  wait
  for arm in learn control; do ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/$arm --device cuda:1 --out $LAB_RUN/surgery_$arm.json > $LAB_RUN/surgery_$arm.log 2>&1; ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$arm > $LAB_RUN/post_read_$arm.json 2>&1; done
  r() { ~/venvs/gpu/bin/python scripts/squirrel_watch.py --envs 48 --minutes 6 --stick 0.75 --reader /home/yezus/agent/runs/core/senses/reader.pt --driver one.py --extra "--plan all --frontier-from $4" --delay $5 --device cuda:$1 --gpus $1 --seed $2 --ref "$3" --out $LAB_RUN/watch_s$2 > $LAB_RUN/watch_s$2_$6.log 2>&1; }
  L=$LAB_RUN/learn; C=$LAB_RUN/control
  ( r 0 9001 start=$B/o7_start.pt $B/o7_start_frontier.npz 0 start; r 0 9001 learn=$L/net.pt $L/frontier.npz 0 learn; r 0 9001 control=$C/net.pt $C/frontier.npz 0 control; r 0 9004 start=$B/o7_start.pt $B/o7_start_frontier.npz 0 start ) &
  ( r 1 9002 start=$B/o7_start.pt $B/o7_start_frontier.npz 60 start; r 1 9002 learn=$L/net.pt $L/frontier.npz 0 learn; r 1 9002 control=$C/net.pt $C/frontier.npz 0 control; r 1 9004 learn=$L/net.pt $L/frontier.npz 0 learn ) &
  ( r 2 9003 start=$B/o7_start.pt $B/o7_start_frontier.npz 120 start; r 2 9003 learn=$L/net.pt $L/frontier.npz 0 learn; r 2 9003 control=$C/net.pt $C/frontier.npz 0 control; r 2 9004 control=$C/net.pt $C/frontier.npz 0 control ) &
  wait
  for s in 9001 9002 9003 9004; do ~/venvs/gpu/bin/python scripts/grow_read.py --watch $LAB_RUN/watch_s$s --out $LAB_RUN/watch_s$s/grow_read.json > /dev/null 2>&1; done
---

11-03 (session 2 of 11-02). The owner reset the Codex meter for a 1-hour run and first asked to rethink Terra's role: maximize what
Terra teaches without making the agent depend on it, minding its cost. v6 (R370) makes Terra teacher and auditor and the agent its
own paymaster. Two arms at once on the PRO 5000 (24 bodies each, learners on the two 4090s, the control started 90 s later so the
game ports do not collide, R361): Terra on vs Terra off, both from o7_start - the thinker on/off read the charter asks for, and the
owner's question of dependence. The frozen reads run after training on three GPUs, staggered.
