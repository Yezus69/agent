---
id: O6-trace2
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: With practice allowed anywhere inside a spot's own 10-second travel area (or while progress stays within 1.5 of the spot's level, or the goal head says the spot is under 2.4 s away), each try filed under the remembered spot nearest to where it starts, a return that times out practising where it ends, and goals weighted by the network's own predicted reach, more than half of the in-course decisions are practice moves (O6-trace 23.7 percent, R368) and the system still runs end to end
falsifier: In-course practice decisions at or below O6-trace's 23.7 percent; no practice move started or finished; no move from Terra's advice tried; a crash or NaN; no learner updates; a part whose weights do not change or that gets no gradient; env steps per second below 400
primary: in-course decision shares by kind (practice, return), tries started, finished and ended by a hit, moves by name, the share from Terra's advice, spots with tries and advised, returns reached and timed out, learner updates, weight change and pull per part; beside them (telemetry, evaluation only) course time within 300 u of the Chain Chomp's post, pounds by distance, pounds on the post, stake tops, where practice happens
max_hours: 1
codex_budget_pct: 2
p_success: 0.55
stop: instrument failures only; the planned read is the surgery and the post read after 20 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  T6=/home/yezus/agent/runs/lab/O6-trace/20261103-054937/learn
  S=/home/yezus/agent/runs/core/saves
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/learn --envs 32 --minutes 20 --ckpt $T6/net.pt --frontier-from $T6/frontier.npz --restart-every 20 --keep-min 10 --device cuda:2 --gpus 2 --learn-device cuda:1 --seed 493 --archive 1 --judge-cap 99.5 --saves $S/learn --reserve-from $T6/reserve.npz --bar-from $T6/judge.jsonl --judge-rubric-dir $T6/rubrics > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/learn --device cuda:1 --out $LAB_RUN/surgery_learn.json > $LAB_RUN/surgery_learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/learn > $LAB_RUN/post_read.json 2>&1
---

11-03. O6-trace (R368) practised 23.7% of in-course decisions; the rest was walking: after each try a body walked back to the
exact view of its spot, and about half the returns timed out and picked a new goal far away (the v4 design said a timed-out
return practises where it ends; the code did not). Continued from O6-trace's end, its frontier memory with 4,581 tries and
Terra's advice at 155 spots. Codex meter 97; the owner allowed the full meter (D049).
