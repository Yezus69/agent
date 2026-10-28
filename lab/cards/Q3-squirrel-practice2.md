---
id: Q3-squirrel-practice2
question: Q3
kind: instrument
author: claude-opus-5-5
charter: e33685e62074
hypothesis: Deliberate practice of the first segment of the game from the agent's own experience - every body's game restarted every 3 game-minutes (save kept), live learning on, the agent's own sensed arrivals and deaths written back as exact returns along its replay and replayed with priority - keeps raising the learner's castle entries from power-on over 100 minutes of its own practice (a learning curve, R166 showed the first 20 minutes), while the twin with outcome-blind targets does not.
falsifier: In frozen lock-step reads from power-on (actor alone, 32 bodies x 3 game-minutes, seed 9001, evaluator telemetry only) of the 10-minute checkpoints, the learner's castle entries before a first death do not rise with practice (one-sided rank slope across checkpoints not positive) or its last three checkpoints pooled do not exceed the twin's last three pooled by at least 4 of 96; or in the first 10 live minutes the learner senses fewer than 3 own arrivals (first-window stop).
primary: Bodies (of 32) inside the castle before their first death within 3 game-minutes of power-on, read at the start and every 5 live minutes for each arm; beside it the agent's own sensed arrivals and deaths per live body-hour (its own senses, not the evaluator), the door stage, water share, button rates.
base_rate_source: R166
base_rate: 0
effect: R162 actor-alone reads at 8000 updates - learners 0 and 2 castles of 16, twins 1 and 0; each arm's start is read in this card.
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 2
stop: The cap; earlier for a crash, NaN losses, a constraint breach, or fewer than 3 own sensed arrivals in learn's first 10 live minutes.
arms:
  - name: learn
    what: squirrel S from Q3-squirrel-optimism learn (seed 41, 10000 updates, outcome head), 32 bodies in lock-step practising from power-on with a game restart every 3 game-minutes, acting from the actor (plan 1), curiosity 0.01, a quarter of each batch from the stored play, learner and games on cuda:0
  - name: control
    what: the twin from Q3-squirrel-optimism twin (seed 41) with the identical schedule on cuda:1, targets from independent pools, replay focus outcome-blind
  - name: frozen
    baseline: squirrel_imitate_s
    what: read in Q3-squirrel-exact in the same protocol (actor alone)
command: |
  set -e
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  O=/home/yezus/agent/runs/lab/Q3-squirrel-optimism/20261028-065120
  A="--offline 0 --old 0.25 --focus 0.25 --batch 16 --ratio 8 --envs 32 --minutes 100 --restart-every 3 --keep-min 10 --labels $L --plan 1 --goals 0 --beta 0.01 --seed 21 --archive 0"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $O/learn/parent.pt --device cuda:0 --gpus 0 > ../learn.log 2>&1 &
  p1=$!
  sleep 45
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --ckpt $O/twin/parent.pt --shuffle 1 --device cuda:1 --gpus 1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$O/learn/parent.pt,twin_start=$O/twin/parent.pt --envs 32 --minutes 3 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --delay 90 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1 $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R165: once the search values imagined futures honestly, the learned value carries too little direction on the castle
grounds to steer by; the earlier search gains rode on critic artefacts (R164). From almost every grounds state the stored
controllers wandered for minutes before entering, so remembered outcomes are diluted there. What the stored play cannot supply
is the agent's own repeated attempts at the same segment. The owner's 10-22 order (deliberate practice: go there and try over and
over, no restores) is met here by natural game restarts every 3 game-minutes, which put every body back at power-on; with 32
bodies per arm that is about 640 attempts per hour. Each own arrival or death is written back as exact returns along the replay
(couch/agent/squirrel.py Replay.reward) and replayed with priority (Replay.sample focus), and self-imitation weights the presses
before it by the critic's advantage. Imagination now bootstraps from the outcome head (values anchored in real returns, R164).

Games and learner share a GPU per arm (cuda:0 learn, cuda:1 twin); reads run on GPU 2. Launches are staggered by 45 s because
game ports are picked without a cross-process lock (R165's two lost reads).

**After R166.** The first practice run separated the arms on the agent's own play (learner door passes about 6x the twin's per
body-hour; frozen castle 8/128 vs 3/256) but its learner arm stopped at 20 minutes when a game failed to boot after a port race;
couch/adapter/fleet.py now keeps game ports below the ephemeral range and retries a failed boot (closing the games that did
start). This card repeats the same start from the same checkpoints for 100 minutes, read every 10 minutes, to see whether own
practice keeps improving the player (a learning curve against the twin), not only once.
