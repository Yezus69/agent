---
id: O35-stable
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The live learner collapses on its own play (R450) because its policy update pushes away from every decision that did worse than expected - mostly those before deaths, which are frequent while progress pay is rare - so the policy narrows onto a few safe presses and the planner can only choose among them; moving the policy only toward decisions that did better than expected (failures still train the value and danger senses the planner reads) and keeping its stick choice above 1.2 nats of entropy lets it learn on its own fresh play without collapsing
falsifier: on still_read's far-travel probe at the end the fix arm's policy P(still) is above 0.35 or its stick entropy below 1.0, or its executed still share averages above 0.6 over its last 10 minutes; the test is void (UP) if the control arm does not collapse (entropy above 1.0 and still share below 0.6 at the end), and broken on a crash, a non-finite loss or under 1 update per second
primary: policy P(still) and stick entropy on still_read's probe at the end, executed still share and stick entropy per minute; beside them updates, AWR and entropy-floor losses, deaths and post-top episodes during training (diagnostics only; gameplay is read frozen in a later card if the fix holds)
max_hours: 1.1
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned end at 40 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  ~/venvs/gpu/bin/python -m pytest -q couch/tests/test_one.py > $LAB_RUN/tests.log 2>&1 || { tail -30 $LAB_RUN/tests.log; exit 1; }
  C="--envs 32 --minutes 40 --ckpt $S --keep-min 20 --device cuda:2 --gpus 2 --seed 771 --judge-every 0 --mem 1 --archive 1 --cap 900000 --reserve 100000 --vault 50000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --learn-device cuda:0 > $LAB_RUN/control.log 2>&1 &
  sleep 30
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/fix $C --learn-device cuda:1 --awr-pos 1 --ent-floor 1.2 > $LAB_RUN/fix.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/fix --nets $S $LAB_RUN/control/net.pt $LAB_RUN/fix/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  for r in control fix; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 20 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Both arms start from the start network (not R449's refits, which upset the planner, R451) on fresh saves
and fresh replays with no Terra, so every update comes from the arm's own play - the condition under which R450's arms collapsed
in 7-11 minutes, and the condition every long run reaches once its replay has turned over. They share the PRO 5000 for lock-step
play (latency does not matter in lock-step) and differ only in --awr-pos 1 --ent-floor 1.2.
