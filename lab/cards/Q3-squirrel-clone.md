---
id: Q3-squirrel-clone
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: The agent's own stored play holds about 2,400 castle entries in 740 body-hours (about 4x the current policy's rate); self-imitation restricted to rows with a positive exact return (weighted by how far the return beat the critic, credit cut at deaths, half the replay windows across the 60 s approach and half at the arrival) turns them into a better player offline, so that frozen bodies from power-on enter the castle several times as often as the start, while the outcome-blind twin trained identically does not; live practice from that start then raises the rate further.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only), the learner's last two offline checkpoints pooled enter the castle before a first death in at most 4 of 96 bodies or in no more than the twin's last two pooled plus 4; for the live phase, the learner's castle entries do not rise across its practice checkpoints (one-sided rank slope not positive).
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it the door stage, Bob-omb Battlefield entries, deaths, water share; in the live phase the agent's own sensed arrivals and deaths per body-hour.
base_rate_source: R168
base_rate: 0
effect: Both starts read 0 of 48 castle and door with this protocol in Q3-squirrel-sil2 (runs/lab/Q3-squirrel-sil2/20261028-110706/watch); its live self-imitation from random successes reached 1 and 2 of 48 in 10 minutes.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 1.5
stop: The cap; earlier for a crash, NaN losses or a constraint breach.
arms:
  - name: learn
    what: squirrel S from Q3-squirrel-optimism learn (seed 41, 10000 updates); phase A 4000 offline updates on the 13 clean stores only (batch 32 x 64, focus 0.5, self-imitation 0.05 as a weighted mean over rows with a positive return, curiosity 0), checkpoint every 1000 updates; phase B 40 live minutes from phase A's result, 32 bodies practising from power-on (restart every 3 game-minutes), presses held at 0.75, split learner, half of each batch from the stores
  - name: control
    what: the twin from Q3-squirrel-optimism twin with the identical schedule; its reward and return targets come from independent pools and its replay focus is outcome-blind, so it imitates random rows with the same normalised strength
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts are read at the beginning with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  C="--labels $L --seed 21 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5"
  B="--old 0.5 --ratio 8 --envs 32 --minutes 40 --restart-every 3 --keep-min 5 --archive 0 --cap 900000 --gpus 2"
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C --offline 4000 --offline-beta 0 --keep 1 --surgery-every 1000 --ckpt $O/learn/parent.pt --device cuda:0 > ../learn_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $C $B --ckpt ../learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1) &
  p1=$!
  sleep 60
  (~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C --shuffle 1 --offline 4000 --offline-beta 0 --keep 1 --surgery-every 1000 --ckpt $O/twin/parent.pt --device cuda:1 > ../twin_offline.log 2>&1 && ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $C $B --shuffle 1 --ckpt ../twin/parent.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1) &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$O/learn/parent.pt,twin_start=$O/twin/parent.pt --envs 48 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** Two live runs of self-imitation from the agent's own practice (R168, Q3-squirrel-sil2) learned slowly: about 3.5% of
3-minute practice lives reached the castle, so the learner saw about 40 successes an hour, and each was a near-random walk.
Held-out surgery on Q3-squirrel-sil2 showed the cause: after 10 minutes the learner predicted the presses of stored successful
approaches worse than its start did (loss 1.88 -> 2.04) and its policy got more random (stick entropy on approach states
1.59 -> 1.71), because the rows it imitated were mostly its own random decisions before its few successes. The twin's practice
arrivals fell from 0.78 to 0.09 per body-hour under equal-strength imitation of random rows, so the arms' separation came mostly
from the twin getting worse.

The agent's own stored play (the 13 clean stores, natural play from power-on, H3) holds about 2,400 castle entries (R038: 1,065
grounds-to-castle level changes in 322 body-h) and about 480 Bob-omb Battlefield entries; its controllers entered the castle at
about 3.3 per body-hour, four times the current policy. Phase A imitates only the rows of those stores that led to a sensed
success, in proportion to how far each beat the critic.

Prior art: R159 (self-imitation of stored play moved bodies toward the castle, mostly into the moat, and the twin matched it).
What differs: R159's weights were normalised over all rows, so both arms imitated the stored controllers broadly, and its twin
still had event-focused replay on true events (the R160 leak); here only rows with a positive return are imitated, the twin's
rows are random, credit stops at deaths (a moat drowning earns nothing from a later entry), and half of the replay windows cover
the 60 s approach.
