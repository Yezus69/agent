---
id: O32-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent cannot learn a precise act because it never compares two press sequences from one moment, and its imagination, the only legal place to do so, ignores its presses; training the imagination by counterfactual contrast (half of the other press sequences keep the executed stick and press other buttons) and letting the policy practise in that imagination at remembered moments (the planner's search re-run by the learner on replay moments, half of them in the 3 s before an event) makes the agent's own play, with no LLM, improve its frozen play beyond the same learner without them
falsifier: read in O33-read (frozen, real time, no LLM); for this card an instrument failure only - a crash, a non-finite loss, the learn arm under 1 update per second, or the learn arm's far-travel policy P(still) on still_read's probe above 0.35 at the end (the drift of R437)
primary: (in O33-read) post-top lives and lives with a pound on the post per body-h, lives reaching 300 u of the post per life, castle reach per body-h; here updates, cf and re losses, contrast accuracy, the re targets' still share, still_read, deaths and post-top episodes during training (diagnostics)
max_hours: 1.6
codex_budget_pct: 0
p_success: 0.6
stop: instrument failures only; the planned end at 75 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  O=/home/yezus/agent/runs/lab/O31-cf/20261106-205043
  ~/venvs/gpu/bin/python -m pytest -q couch/tests/test_one.py > $LAB_RUN/tests.log 2>&1 || { tail -30 $LAB_RUN/tests.log; exit 1; }
  C="--envs 32 --minutes 75 --keep-min 25 --device cuda:2 --gpus 2 --seed 761 --judge-every 0 --mem 1 --archive 1 --cap 900000 --reserve 100000 --vault 50000"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control $C --ckpt $O/base/net.pt --learn-device cuda:0 > $LAB_RUN/control.log 2>&1 &
  sleep 30
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn $C --ckpt $O/cf/net.pt --learn-device cuda:1 --cf 1.0 --cf-hard 0.5 --re 0.5 > $LAB_RUN/learn.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $LAB_RUN/learn --nets $S $LAB_RUN/control/net.pt $LAB_RUN/learn/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  for r in control learn; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 25 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06 night, 0 Codex. Each arm starts from its own O31-cf refit of the start network (control from the plain refit, learn from the
counterfactual refit: same trunk, heads and policy, 35 minutes of imagination-only training each) on fresh saves and fresh
replays (no resumed rows, no Terra), so every update comes from the arm's own play; they share the PRO 5000 for play and differ
only in --cf 1.0 --cf-hard 0.5 --re 0.5 and in the refit they start from.
The learn arm's learner does more work per update and may make fewer updates; the logs report both counts. O33-read reads the
start network and both final networks frozen, real time, from power-on on new saves, same seed.
