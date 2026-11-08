---
id: O66-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: If O65's learners learned from star pays which pushes to make when the star sense sees a star where, then their merged copy with the reflex OFF (weights and senses only, no hand-written behaviour) walks to the star after a Chain Chomp release about as fast as the reflex did (median 86 s, R482) and takes it after more of its releases than O64's merged copy, which has no sense weights (11-13 min, R481)
falsifier: with the reflex off, the sense-learned copy's median release-to-touch time is not shorter than the plain copy's and its stars per finished release are not higher, at seed 9921 (lock-step, 32 bodies each on a 4090); or an instrument failure (a crash, ms per tick above 120)
primary: stars per finished release and seconds from release to touch (releases from telemetry, evaluation only; stars from the agent's own HUD), O65 merged copy with the sense input vs O64 merged copy, both reflex off, 80 live minutes. Beside it stars per body-h, pounds on the post, coins, deaths; the O65 copy with the reflex on, on the PRO 5000
max_hours: 2
codex_budget_pct: 0
p_success: 0.3
stop: instrument failures only; the planned end at 80 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O65-sense/20261108-163207/merged/net.pt
  P=/home/yezus/agent/runs/lab/O64-three/20261108-132400/merged/net.pt
  C="--frozen 1 --envs 32 --minutes 80 --seed 9921 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --star-sense 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/sense_off --device cuda:0 --gpus 0 $C --ckpt $S > $LAB_RUN/sense_off.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plain_off --device cuda:1 --gpus 1 $C --ckpt $P > $LAB_RUN/plain_off.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/sense_on --device cuda:2 --gpus 2 $C --ckpt $S --star-reflex 1 > $LAB_RUN/sense_on.log 2>&1 &
  wait
  for r in sense_off plain_off sense_on; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM. Both 4090 arms run the star sense (same perception cost); only the O65 copy has
weights that read it. The reflex is off in both; the PRO 5000 arm shows the scaffolded system for reference, not tested.
