---
id: O61-learn
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: After the Chain Chomp's release the star is in view and bodies stay at the stump for minutes (R477), so stars come 6-26 min after the pounds and the 33-s critic never pays the pounds. A one-shot star sense learned from the agent's own star, with habituation to star shapes that never pay, drives a stick reflex toward a star it sees. If that brings the star within about 30 s of the pounds, the closed-form actor-critic learning from its own HUD pays (no teacher, judge or LLM) gets star pay at the pounds and on the walk, and its stars per body-h exceed those of the same learner without the reflex
falsifier: stars per body-h of the learner with the reflex at most those of the learner without it over the hour (both from R474's merged statistics, same seed); or an instrument failure (sightings mostly not Power Stars on a contact sheet at the first window, reflex active on more than 5 percent of lit body-ticks, ms per tick above 120)
primary: stars per body-h (HUD star count, the agent's own sense) over 55 live minutes, learner with the reflex vs learner without, seed 9107, lock-step, 32 bodies each on a 4090. Beside it stars per release and seconds from release to star (telemetry for evaluation only), pound landings on the post, lives with 3 pounds, coins, deaths; the reflex alone on the frozen merged copy on the PRO 5000
max_hours: 2
codex_budget_pct: 0
p_success: 0.25
stop: instrument failures only; the planned end at 55 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  K=/home/yezus/agent/runs/lab/star-key/merged_star
  C="--frozen 1 --envs 32 --minutes 55 --seed 9107 --archive 1 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $K/net.pt"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/reflex --device cuda:0 --gpus 0 $C --write 1000 --write-from $K/writer.pt --star-reflex 1 > $LAB_RUN/reflex.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plain --device cuda:1 --gpus 1 $C --write 1000 --write-from $K/writer.pt > $LAB_RUN/plain.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/reflex_frozen --device cuda:2 --gpus 2 $C --write 0 --star-reflex 1 > $LAB_RUN/reflex_frozen.log 2>&1 &
  wait
  for r in reflex plain reflex_frozen; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 15 > $LAB_RUN/post_read_$r.json 2>&1; done
---
11-08, 0 Codex, no teacher, judge or LLM (the owner: "real progress and breakthrough, no cheating"). Star sense v3: the one key
from body 14's star (scripts/star_key.py), the steady-sighting rule of O60, and habituation - each pursuit that ends without a
star stores the patch it chased; a patch more like 5 such failures than like the key no longer fires; a star the body then
takes removes its own last minute of failures. The reflex sets only the stick; its decisions enter the writer like the
planner's, so star pay credits them. Seed 9107 had 4 releases in 40 min for the start network (R431). The reflex arm's stars
and the frozen reads of its weights with the reflex off (next card) are the claim; this hour is an instrument.
