---
id: Q3-drives-practice
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With the scene-fade reward removed everywhere and replaced by general self-sensed drives (0.2 for a place no body of the lineage has reached, by the reafference place sense under the efference gate; -1 per own-sensed death), and with natural restarts only (game over, 6 game-minutes without a new place, a 15-minute cap), R177's practising lineage learns to go further than it could, so frozen bodies from power-on enter Bob-omb Battlefield and cover more of it as practice grows, without losing the castle, while the outcome-blind twin does not and the camera never farms the drive.
falsifier: In frozen lock-step reads from power-on (actor alone, presses held at 0.75, 48 bodies x 8 game-minutes, seed 9001, evaluator telemetry only), the learner's last four checkpoints pooled cover at most 1.5 times the start read's Bob-omb Battlefield cells per read (bob.cells_total, start 330), or the one-sided rank slope of cells across its checkpoints is not positive; or castle entries before a first death fall more than 8 of 48 below the start's 40 (forgetting); or the learner's camera-press share in practice exceeds 1.5 times its first live minute's (farming, BR).
primary: Distinct 500-unit cells visited inside Bob-omb Battlefield summed over the 48 bodies of a read (bob.cells_total), per checkpoint and arm; beside it bodies entering the course before a first death, far and climb inside it, castle and painting room before a first death, deaths, water share; in practice, pays per body-minute by zone (scripts/pays_audit.py), camera presses, live credit by lag before pays (surgery live_credit).
base_rate_source: R182
base_rate: 0
effect: R182's start read of squirrel_practice_castle at this protocol - castle 40, painting room 31, course 4 of 48 before a first death; bob.cells_total 330 (5 bodies, median far 5,752 units, climb max 1,372).
exposure_body_hours_per_arm: 0
p_success: 0.3
codex_budget_pct: 0
max_hours: 2
stop: The cap (90 live minutes). First window (minutes 5-8), stop as BR for - learner not updating or NaN losses; camera presses above 1.5 times the first live minute's while pays rise; pays on the castle grounds per tick above pays in the painting room and course (pays_audit); place radius collapsing below 0.2; a crash. Never stop on the gameplay number before minute 40 (R174 lifted off at about 20 minutes).
arms:
  - name: learn
    what: squirrel_practice_castle's weights and replay (R177 learn; arrival pays dropped from replay and stores), v2 place sense from Q3-drives-audit kept training with look-around reafference (0.002 per tick, three camera taps, logged as held, never imitated), lineage place memory primed from its own replay, frontier 0.2 gated 20/10, 32 bodies from power-on, split learner on cuda:0, batch 32 x 64, half from the stores (deaths only), focus 0.5, self-imitation 0.05, presses held at 0.75, curiosity 0.01
  - name: control
    what: R177's twin weights and replay with the identical schedule, drive and place sense on cuda:1; its reward and return targets come from independent pools (outcome-blind)
  - name: frozen
    baseline: squirrel_practice_castle
    what: both starts read first with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  PL=/home/yezus/agent/runs/lab/Q3-drives-audit/20261029-033304/place.pt
  A="--labels $L --seed 41 --goals 0 --plan 1 --beta 0.01 --sil 0.05 --stick 0.75 --batch 32 --focus 0.5 --old 0.5 --ratio 8 --envs 32 --minutes 90 --restart-every 15 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --place-kind v2 --place 1.0 --place-init $PL --frontier 0.2 --gate-window 20 --gate-move 10 --look 0.002 --bored 6 --prime 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --shuffle 1 --ckpt $P/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt,twin_start=$P/twin/learner.pt --envs 48 --minutes 8 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** The owner (10-28, 10-29): a reward paid between scenes cannot reach a star or carry to other games; the learner must
get its dense signal from its own senses, like an animal. R174-R177 showed that this lineage's practice loop (world model,
exact returns written back, critic, self-imitation of decisions that beat it, restarts) makes a better player wherever a
self-sensed signal is frequent. This card swaps the scene-fade signal for the general navigation drive - places never reached
by the lineage - with the camera repair measured in Q3-drives-audit, and keeps pain (deaths). Everything else is R177's. The
interaction drive (effects caused by own buttons) is audited separately and is not paid here.
