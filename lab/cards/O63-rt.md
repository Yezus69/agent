---
id: O63-rt
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: In lock-step reads the one-shot star sense and stick reflex turned 10 of 10 finished Chain Chomp releases into the star (R479, R480). H5 counts a result only from frozen play paced in real time. If the reflex works at the game's own speed, the same frozen weights with the reflex on take the star after more of their releases, and sooner, than with it off
falsifier: stars per finished release with the reflex on at most those with it off, both in real time at seed 9902 on the weights O64 merged from three reflex learners; or an instrument failure (more than 5 percent of decisions late on either arm, a crash)
primary: stars per finished release and seconds from release to touch (releases from telemetry, evaluation only; stars from the agent's own HUD), reflex on vs off, real time, 24 bodies each alone on a 4090, 100 live minutes. Beside it stars per body-h, pound landings on the post, coins, deaths, frame-to-pad latency and late decisions
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (late decisions above 5 percent at minute 10 stops it); the planned end at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  N=/home/yezus/agent/runs/lab/O64-three/20261108-132400/merged/net.pt
  C="--frozen 1 --rt 1 --envs 24 --minutes 100 --seed 9902 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --ckpt $N"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/on --device cuda:0 --gpus 0 $C --star-reflex 1 > $LAB_RUN/on.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/off --device cuda:1 --gpus 1 $C > $LAB_RUN/off.log 2>&1 &
  wait
  for r in on off; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM. The same frozen weights in both arms; only the reflex differs (code, switched by
--star-reflex). Star sense with the 61636f7b fix. Releases are rare (about 2-3 per 40 body-h), so stars per release here adds a
few events to the lock-step tally; the claim is the real-time pacing (H5) and the direction.
