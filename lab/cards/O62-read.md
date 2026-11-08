---
id: O62-read
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With the star reflex the learner gets stars soon after the pounds, so its own star pay credits the walk to the star and the pounds; what it learned stays in its frozen weights. If so, the copy frozen after O61's reflex hour, played with the reflex OFF, takes more stars and pounds the post more than the copy frozen after the plain hour, and with the reflex ON it takes more stars still
falsifier: stars per body-h of the reflex-learned copy with the reflex off at most those of the plain-learned copy at seed 9811 (lock-step, 32 bodies each); or an instrument failure (a crash, ms per tick above 120)
primary: stars per body-h (own HUD) of the reflex-learned copy, reflex off, vs the plain-learned copy, reflex off, over 55 live minutes. Beside it the reflex-learned copy with the reflex on, stars per release and seconds from release to star, pound landings on the post and lives with 3 pounds (telemetry for evaluation only), coins, deaths
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.2
stop: instrument failures only; the planned end at 55 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/O61-learn/20261108-113152
  C="--frozen 1 --envs 32 --minutes 55 --seed 9811 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/reflex_off --device cuda:0 --gpus 0 $C --ckpt $L/reflex/net.pt > $LAB_RUN/reflex_off.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plain_off --device cuda:1 --gpus 1 $C --ckpt $L/plain/net.pt > $LAB_RUN/plain_off.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/reflex_on --device cuda:2 --gpus 2 $C --ckpt $L/reflex/net.pt --star-reflex 1 > $LAB_RUN/reflex_on.log 2>&1 &
  wait
  for r in reflex_off plain_off reflex_on; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM. Frozen reads of O61's two learners on a new seed: weights only, the reflex is code
and is switched off for the claim (H3/H7 spirit: what the agent learned must work without the scaffold). The PRO 5000 arm
(reflex on) is reported, not tested.
