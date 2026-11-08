---
id: O59-trace
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: After the Chain Chomp's release the star is on screen near the stump and bodies stay at the stump for minutes (R477). A star sense learned in one shot from the agent's own star (the DINOv3 patch that vanished when its HUD star count rose, scripts/star_key.py, kept in net.fast_star) fires when a star is in view, and a reflex that pushes the stick toward what it sees (buttons stay the policy's) takes bodies to the star after a release
falsifier: instrument failure - the sense never fires, fires on most frames (above 5 percent of lit body-ticks), its fires on a contact sheet are mostly not stars, the reflex breaks the route to the course (course share below half of O22's at the same seed), or ms per tick above 120
primary: instrument only. Fires per body-h and what they are on a contact sheet; after each release (telemetry for evaluation only), seconds to the star or to the end; course share; ms per tick. Beside it pounds on the post and stars
max_hours: 1
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned end at 25 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  K=/home/yezus/agent/runs/lab/star-key
  C="--frozen 1 --envs 32 --minutes 25 --seed 9107 --archive 1 --archive-size 0 --ev-pay 0 --write-progress 0 --death-cost 0 --write 0 --star-reflex 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $K/start_star/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/merged --ckpt $K/merged_star/net.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/merged.log 2>&1 &
  wait
  for r in start merged; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, no judge, no LLM (the owner: "real progress, no cheating"). The star key is one 768-number DINOv3
patch from body 14's star in R431's capture (seed 9107, start network), found by a general rule run on the agent's own record:
the patch that changed most between the second before and the second after its HUD star count rose, HUD band excluded. The
reflex pushes the stick toward the patch where the eyes see it (one of 8 directions from the screen centre), only the stick, for
2 s after the last sighting; the sense subtracts each patch position's running mean (the HUD's own star icon never fires) and
fires above its own 99.5th percentile. Seed 9107 is R431's: the start arm with the reflex can be read beside that recorded play
(4 releases in 40 min there). Full frames are archived for contact sheets.
