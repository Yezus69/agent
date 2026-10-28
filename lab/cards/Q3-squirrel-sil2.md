---
id: Q3-squirrel-sil2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Deliberate practice from power-on (game restart every 3 game-minutes, save kept) makes a better player faster when the learner imitates its own fresh decisions in proportion to how far their exact discounted return beat its critic's value, with equal imitation strength in both arms (weighted mean over rows with a positive return), replays half of its positive-event windows across the 60 s approach and half ending at the arrival, ends credit at each sensed death, holds each press with probability 0.75 while exploring, and trains in its own process beside the play loop (shared replay, weights published every 15 s, about twice R166's play and updates per wall-minute); its frozen castle entries from power-on rise across the 5-minute checkpoints while the shuffled-outcome twin's do not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75 in every read including both starts, 48 bodies x 3 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's castle entries before a first death do not rise with practice (one-sided rank slope across its checkpoints not positive), or its last three checkpoints pooled do not exceed the twin's last three pooled by at least 8 of 144; or during practice the learner's own sensed new-scene arrivals per body-hour are not above the twin's.
primary: Bodies of 48 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it Bob-omb Battlefield entries, the door stage, deaths, water share, button and stick use; during practice the agent's own sensed arrivals and deaths per body-hour (its own senses, not the evaluator); env steps and learner updates per second and the replay ratio.
base_rate_source: R168
base_rate: 0
effect: R168 from the same two starts with held presses (32-body reads) - learner start 1/32, checkpoints 3, 1, 0, 1 of 32 in 20 minutes; twin start 0/32, 0, 1, 1; R166 without held presses learner 2, 0, 4, 2 of 32. Both starts are read again here with 48 bodies.
exposure_body_hours_per_arm: 0
p_success: 0.35
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes). Earlier for a crash, NaN losses or a constraint breach; at the 5-minute instrument check if the learner process is not updating (under 2 updates/s), no positive self-imitation rows appear, published weights do not reach the play loop, or play runs below R166's 430 env steps/s; and at 35 live minutes if the learner's frozen castle entries pooled over its 15-35 minute checkpoints are not above its start read's.
arms:
  - name: learn
    what: squirrel S from Q3-squirrel-optimism learn (seed 41, 10000 updates), 32 bodies in lock-step practising from power-on with a game restart every 3 game-minutes, acting from the actor with presses held at 0.75, self-imitation of fresh decisions on exact returns at weight 0.05 (weighted mean over rows with a positive return; credit ends at deaths), positive-event replay half across the 60 s approach and half ending at the arrival, a quarter of each batch from the stored play, batch 32 x 64, replay ratio up to 8; play and learner on cuda:0, games rendered on cuda:2
  - name: control
    what: the twin from Q3-squirrel-optimism twin (seed 41) with the identical schedule on cuda:1; its reward and return targets come from independent pools and its replay focus is outcome-blind, so its self-imitation imitates random rows with the same normalised strength
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts are read at the beginning with the same held-press protocol; R166 read squirrel_imitate_s's lineage
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  A="--offline 0 --old 0.25 --focus 0.25 --batch 32 --ratio 8 --envs 32 --minutes 100 --restart-every 3 --keep-min 5 --labels $L --plan 1 --goals 0 --beta 0.01 --seed 21 --archive 0 --sil 0.05 --stick 0.75 --cap 900000 --gpus 2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $O/twin/parent.pt --shuffle 1 --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$O/learn/parent.pt,twin_start=$O/twin/parent.pt --envs 48 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 120 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**After R168.** The first version of this card ran as built (about 600 env steps/s, 3.1-3.4 learner updates/s at batch 32)
but was stopped at 21 minutes on surgery and an independent review:

- **Arrival windows lost the arrival.** Spreading positive-event windows across the 60 s approach left the arrival row in only
  about 8% of them (0.5 arrivals vs 3 deaths per 32 sequences). Now half the windows end just after the arrival (as before R168)
  and half start anywhere in the 60 s before it.
- **The twin imitated a tenth as much.** Unnormalised weights gave the learner many more imitated rows than the twin. Now both
  imitate only rows with a positive return (true for the learner, pooled for the twin) as a weighted mean, so the two arms
  imitate with the same strength and differ only in which rows.
- **Most imitated presses were forced repeats.** With presses held at 0.75, about 75% of the targets were the held pad. The
  replay now stores whether each press was held (Replay.h) and self-imitation uses fresh decisions only; holding stays a fixed
  behaviour in training and in every read.
- **Successes carried about half of the actor's update.** On approach windows self-imitation's gradient was 7x the imagination
  term's but 6x smaller on ordinary windows. With the weighted mean the self-imitation gradient is 17-33 against 0.12 (CPU
  surgery on stored play); weight 0.05 puts it at about 1-1.7, 8-14x the imagination term and close to the actor gradients the
  carried-over optimizer state has seen (run 1: 0.12-0.5; R166 2.4-6.5).
- **Shutdown.** The learner now stops only on STOP_LEARN (set first in the play loop's cleanup) or when its parent dies, so a
  STOP file no longer reads as a learner crash; pub.pt is removed at start.

The fake-game test of the split path, a held-press test (held rows never imitated, unpaid rows never imitated) and the replay
tests pass (couch/tests/test_squirrel.py, 15 tests in 33 s).
