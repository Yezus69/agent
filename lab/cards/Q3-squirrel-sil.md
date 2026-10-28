---
id: Q3-squirrel-sil
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Deliberate practice from power-on (game restart every 3 game-minutes, save kept) makes a better player faster when the learner imitates only the presses whose exact discounted return beat its critic's value (positive-advantage self-imitation), replays the whole 60 s approach before each own new-scene arrival, ends credit at each sensed death, holds each press with probability 0.75 while exploring, and trains in its own process beside the play loop (shared replay, weights published every 15 s, about twice R166's play and updates per wall-minute); its frozen castle entries from power-on rise across the 5-minute checkpoints while the shuffled-outcome twin's do not.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75 in every read including both starts, 32 bodies x 3 game-minutes, seed 9001, evaluator telemetry only) of the 5-minute checkpoints, the learner's castle entries before a first death do not rise with practice (one-sided rank slope across its checkpoints not positive), or its last three checkpoints pooled do not exceed the twin's last three pooled by at least 6 of 96; or during practice the learner's own sensed new-scene arrivals per body-hour are not above the twin's.
primary: Bodies of 32 inside the castle before their first death within 3 game-minutes of power-on, per checkpoint and arm; beside it Bob-omb Battlefield entries, the door stage, deaths, water share, button and stick use; during practice the agent's own sensed arrivals and deaths per body-hour (its own senses, not the evaluator); env steps and learner updates per second and the replay ratio.
base_rate_source: R166
base_rate: 0
effect: R166 from the same two starts in its first 20 live minutes (actor alone, no held presses) - learner checkpoints castle 2, 0, 4, 2 of 32; twin 0-2 of 32; both starts read again here with held presses.
exposure_body_hours_per_arm: 0
p_success: 0.4
codex_budget_pct: 0
max_hours: 2
stop: The cap (100 live minutes). Earlier for a crash, NaN losses or a constraint breach; at the 5-minute instrument check if the learner process is not updating (under 2 updates/s), no positive self-imitation rows appear, published weights do not reach the play loop, or play runs below R166's 430 env steps/s; and at 35 live minutes if the learner's frozen castle entries pooled over its 15-35 minute checkpoints are not above its start read's.
arms:
  - name: learn
    what: squirrel S from Q3-squirrel-optimism learn (seed 41, 10000 updates), 32 bodies in lock-step practising from power-on with a game restart every 3 game-minutes, acting from the actor with presses held at 0.75, positive-advantage self-imitation on exact returns (credit ends at deaths), 60 s approach replay around own arrivals, a quarter of each batch from the stored play, batch 32 x 64, replay ratio up to 8; play and learner on cuda:0, games rendered on cuda:2
  - name: control
    what: the twin from Q3-squirrel-optimism twin (seed 41) with the identical schedule on cuda:1; its reward and return targets come from independent pools, its replay focus is outcome-blind, so its self-imitation weights carry no outcome
  - name: frozen
    baseline: squirrel_imitate_s
    what: both starts are read at the beginning with the same held-press protocol; R166 read squirrel_imitate_s's lineage
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  A="--offline 0 --old 0.25 --focus 0.25 --batch 32 --ratio 8 --envs 32 --minutes 100 --restart-every 3 --keep-min 5 --labels $L --plan 1 --goals 0 --beta 0.01 --seed 21 --archive 0 --sil 1 --stick 0.75 --cap 900000 --gpus 2"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/parent.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $O/twin/parent.pt --shuffle 1 --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$O/learn/parent.pt,twin_start=$O/twin/parent.pt --envs 32 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 120 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1 $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R166 was the first time the agent's own practice separated the learner from its twin (door passes 10.3 vs 1.7 per
body-hour; frozen castle 8/128 vs 3/256), but it learned slowly. Reading its code and logs shows where the signal was lost:

- **Imitation copied the agent's own randomness.** Self-imitation weighted every remembered press by exp(TD advantage / its
  running std), normalised to mean 1 over all rows. Away from the few arrivals the advantage is critic noise, so the actor
  re-learned its own near-uniform presses (live stick entropy 2.93 of 3.22 nats; Mario mostly jitters in place on the sheets).
  Now a press is imitated only in proportion to how far its exact discounted return beat the critic's value of that moment;
  presses that did no better get weight 0 (self-imitation learning, Oh et al. 2018).
- **The replay showed only the last 6 s before an arrival.** Event focus sampled windows ending just after each event. Now a
  positive event's focus window starts anywhere in the 60 s before it (deaths stay local), so the whole approach path is
  replayed, as hippocampal replay of rewarded paths does.
- **Credit crossed deaths.** A later arrival paid the presses before an earlier death (the moat death-warp lands near the door,
  R163's drownings). Deaths now end credit in the live write-back, the stored returns and the critic targets.
- **Per-tick random presses cancel out.** Holding the previous pad with probability 0.75 (0.4 s on average) makes exploration
  cover ground; the same holding is used in every frozen read, including both starts.
- **Training blocked play.** One update took 136-176 ms inside the play loop (about 1 in 3 ticks), so play ran at 430 env
  steps/s with 32 bodies while the encoder alone allows about 1,800 frames/s per GPU. The learner now runs in its own process
  on the arm's GPU, reading the same replay in shared memory; games render on cuda:2.

A fake-game test of the exact split path (couch/tests/test_squirrel.py::test_split_learner_trains_on_the_shared_replay_and_play_loads_its_weights)
passes: 5,220 ticks, 47 learner updates published and loaded by the play loop in 11 s, the arrival's reward and return visible
to the learner, the death row marked. Death-cut returns are checked live against offline.
