---
id: O31-cf
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The agent's imagination is blind to its own presses because nothing in its training ever compares two press sequences from the same moment (latent MSE on the executed presses only; one chunk ahead it beats 'nothing changes' by 0.0885 vs 0.0921 on held-out stake states, and the real presses beat 15 alternatives only 32.5 percent of the time); training the imagination so that, from the same moment, the future imagined under the executed presses matches the real next frames' own embeddings better than futures imagined under other recorded presses (counterfactual contrast) makes it follow presses, with the trunk, heads and policy frozen
falsifier: on the 123 held-out stake states and 480 travel states of runs/lab/deep-2026-11-06 (O18-dense, O16-1, O16-2, never trained on), the cf arm's share of states where the real presses' imagined future is closest to reality (real_is_best) at 0.3, 0.9 and 1.5 s is not above the base arm's (same refit without the contrast) on the stake, or its error under the real presses is more than 5 percent worse than base's at any of those horizons; an instrument failure (a test failure, a crash, a non-finite loss)
primary: real_is_best on held-out stake states at 0.3/0.9/1.5 s; beside it the share of alternatives closer than the real presses, error under real presses vs 'nothing changes', how far imagined A-then-Z departs from imagined still, AUC of the imagined airborne and pound gauges under the real presses against telemetry (evaluation only), planner score of A-then-Z minus still
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.55
stop: instrument failures only; the planned read after both refits
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O27-coach/20261106-162027/learn
  ~/venvs/gpu/bin/python -m pytest -q couch/tests/test_one.py > $LAB_RUN/tests.log 2>&1 || { tail -30 $LAB_RUN/tests.log; exit 1; }
  C="--ckpt $S --resume-from $D --minutes 35 --ratio 0 --seed 731 --keep-min 0 --mem 1 --train-only dyn.,dyn2.,cf. --lr 2e-4"
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/base $C --learn-device cuda:0 > $LAB_RUN/base.log 2>&1 &
  sleep 60
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/cf $C --cf 1.0 --learn-device cuda:1 > $LAB_RUN/cf.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/imag_read.py --nets $S $LAB_RUN/base/net.pt $LAB_RUN/cf/net.pt --device cuda:0 > $LAB_RUN/imag_read.json 2>&1
---

11-06 night, 0 Codex. Only the imagination (dyn, dyn2) and the contrast's projection head learn; the trunk, every head and the
policy stay the start network's, so the held-out trunk states collected by the deep diagnosis read both arms directly. The
replay (O27-coach: O13-train plus 30 live minutes) shares no rows with the held-out sets. If the imagination follows presses,
the next card is a frozen real-time read of the start network with the cf imagination against the start network, same seed.
