---
id: O60-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: v1 of the one-shot star sense fired on ground-pound sparkles and star emblems and its bar sat above what the real star scores (R478). A Power Star in view stays at one screen spot while sparkles flash and drift, so requiring 5 of 8 frames at the same spot (within 2 patches) with the bar at the 98th percentile of its own scores lets real stars through and rejects sparkles, and after a release the reflex takes bodies to the star
falsifier: instrument failure - no sighting on a Power Star in any frame after a release (contact sheets), or most sightings not Power Stars, or the reflex active on more than 5 percent of lit body-ticks, or course share over the first 6,000 ticks below half of R431's 0.26, or ms per tick above 120
primary: instrument only. What the sightings are on (contact sheets, score logged per sighting); after each release (telemetry for evaluation only) whether a sighting comes and seconds to the star; reflex share of body-ticks; course share. Beside it pounds, lives with 3 pounds, stars
max_hours: 1
codex_budget_pct: 0
p_success: 0.4
stop: instrument failures only; the planned end at 40 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  K=/home/yezus/agent/runs/lab/star-key
  C="--frozen 1 --envs 32 --minutes 40 --archive 1 --archive-size 0 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --star-reflex 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $K/start_star/net.pt --device cuda:0 --gpus 0 --seed 9107 $C > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/merged --ckpt $K/merged_star/net.pt --device cuda:1 --gpus 1 --seed 9107 $C > $LAB_RUN/merged.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/merged2 --ckpt $K/merged_star/net.pt --device cuda:2 --gpus 2 --seed 9604 $C > $LAB_RUN/merged2.log 2>&1 &
  wait
  for r in start merged merged2; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM. One change against O59-trace (R478): the steadiness rule (StarSense win 8, need 5,
near 2) and --star-q 0.98; each sighting logs its score and bar. Same key (body 14's star, scripts/star_key.py). Three arms to
raise the chance of releases: the start network at R431's seed, the merged no-teacher copy at the same seed and at R474's.
