---
id: O14-frozen
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: v13's trunk change makes the frozen agent pound the post more from its own weights - frozen, no LLM, from power-on on new saves in real time with its own pay reaching practice, the v13 refit lands more pounds on the post per body-hour than the control refit from the same state, because its stays on the post top start with Z (a crouch) less often and land a pound more often
falsifier: Read after 100 live minutes per arm by frozen_read.py, post_read.py and top_read.py (telemetry for evaluation only) - pound landings on the post per body-hour for v13 not above the control's (one-sided Poisson rate test, p < 0.05); or v13's share of post-top stays that start with Z not below the control's; or an instrument failure - late pads at or above 5 percent of body-ticks after the first two minutes, a crash, missing telemetry
primary: pound landings on the post per body-hour of real-time play, v13 refit vs control refit (telemetry, evaluation only); beside it the share of post-top stays starting with Z and landing a pound, releases, stars, castle and course reach, deaths, the untouched O13-train end network as the third arm
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read is frozen_read.py, post_read.py and top_read.py after 100 live minutes per arm, then contact sheets of the stays on the post top
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  R=$(ls -d /home/yezus/agent/runs/lab/O14-refit/*/ | tail -1)
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9105 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/v13 --ckpt ${R}v13/net.pt --device cuda:0 --gpus 0 $C > $LAB_RUN/v13.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/start --ckpt $TR/net.pt --device cuda:1 --gpus 1 $C > $LAB_RUN/start.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/control --ckpt ${R}control/net.pt --device cuda:2 --gpus 2 $C > $LAB_RUN/control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/v13 $LAB_RUN/start $LAB_RUN/control > $LAB_RUN/frozen_read.txt 2>&1
  for r in v13 start control; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; ~/venvs/gpu/bin/python scripts/top_read.py $LAB_RUN/$r > $LAB_RUN/top_read_$r.json 2>&1; done
---

11-05 afternoon, pre-registered before O14-refit's read; launched only if O14-refit passes. Three frozen networks from the same
state: v13 refit (--sil-trunk 0.5 --inv-trunk 0.25), the control refit (same 40 minutes without them) and the untouched O13-train
end network. Same seed for all arms, new saves, no LLM, no memory from training, own pay on. frozen_read.py tests the first arm
(v13) against the last (control). Power: about 20 pounds per arm in R410's arms, so this read detects about a doubling; the
post-top stays (about 130 per arm) carry the mechanism read with more power.
