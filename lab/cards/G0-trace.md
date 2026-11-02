---
id: G0-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: f90421b48e25
hypothesis: The policy that plays can now learn from its own judged lives without losing its habit. The habit's own action scores plus a learned correction (zero at the start, on frozen DINOv3 frames, advantage-weighted on exact returns, pulled back toward the habit by a KL term) choose every pad. Terra reviews finished lives and pays records above its median life peak. Each life above the bar is re-rated around its peak at about three frames a second, and the thinker names lasting steps toward a star there, which are paid at their frame. Only lives whose pay is final are trained on. Games restart every 20 game-minutes instead of 6, besides a sensed game over. In 20 live minutes every link runs - Terra answers, relabels and zooms are written, events are paid at their frames, judged rows accumulate, the learner updates the correction, the player reloads it, and the correction moves away from zero while play keeps the habit's walk.
falsifier: Any of these - the learner below 5 updates/s once judged rows exist; no judged rows by minute 10; no relabel write or no answered zoom in 20 minutes; the correction's mean |logit change| still 0 at minute 20, or its KL from the habit above 1.0 nat on average; training course entries per life below 0.7 of the habit's own frozen rate; env steps below 600/s; a crash.
primary: none - an instrument; every link of the loop runs once on the exact command
base_rate_source: R332
base_rate: 0
effect: none - an instrument
exposure_body_hours_per_arm: 30
max_hours: 2
codex_budget_pct: 1
p_success: 0.6
stop: 20 live minutes, then frozen reads of the starting correction (the habit alone) and the final one on seed 9001; earlier only for a crash or a constraint breach
arms:
  - name: learn
    what: L9's 120-minute checkpoint as the habit with its scalar senses (time in life from the life's own start, period pinned to its 6-minute training value), a correction network started from A8-run's hands (trunk and value head; the correction head at zero), Terra reviews 16 lives per 2-minute round and zooms the 6 highest-peak lives above its bar with events paid 1.0, death 0.5, coin 0.1, star 50, KL 0.5, games restarted every 20 game-minutes or at a sensed game over
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R9=/home/yezus/agent/runs/lab/L9-run/20261101-053858/front
  A8=/home/yezus/agent/runs/lab/A8-run/20261101-201802/aim
  ~/venvs/gpu/bin/python scripts/grow.py --run $LAB_RUN/learn --envs 32 --minutes 20 --device cuda:2 --gpus 2 --learn-device cuda:1 --habit $R9/ckpt_u234059.pt --init $A8/hands.pt --seed 71 --restart-every 20 --judge-every 120 --judge-review 16 --judge-zoom 6 --judge-cap 100 --keep-min 10 > $LAB_RUN/learn.log 2>&1
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --driver grow.py --out $LAB_RUN/watch_s9001 --ref "habit=$LAB_RUN/learn/ckpt_u0.pt" --arms learn=$LAB_RUN/learn --last 1 --until $LAB_RUN/learn/resid.pt --extra "--habit $R9/ckpt_u234059.pt" --envs 48 --minutes 6 --device cuda:2 --gpus 2 --seed 9001 --stick 0.75 > $LAB_RUN/watch_s9001.log 2>&1
---

Session 1 of 11-02. Design and the reasons for each part: lab/proposals/2026-11-02-grow.md.
