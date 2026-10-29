---
id: Q3-progress-nocam
question: Q3
kind: instrument
author: claude-opus-5-5
charter: 36824df8b90e
hypothesis: With the agent's camera buttons removed in both arms (the game's own camera still follows Mario), the learning-progress drive that R197 showed is farmed through the camera (a turned view shows content the model then learns) pays only for learning the world's own dynamics, so R177's practising lineage stops getting worse and goes further - frozen bodies from power-on keep the castle and reach and cover more of the course as practice grows - while the outcome-blind twin does not. A single-variable test of the camera as the exploit of every pixel drive here.
falsifier: In frozen lock-step reads from power-on with no camera buttons (actor alone, presses held at 0.75, 48 bodies x 8 game-minutes, seed 9001, evaluator telemetry only; the start read under the same restriction), castle entries before a first death fall more than 8 of 48 below the start read's at any checkpoint after minute 20 (the R197 failure), or deaths per read rise above twice the start's, or the learner's last four checkpoints pooled cover at most 1.5 times the start read's Bob-omb Battlefield cells per read and enter the course before a first death no more often than the start.
primary: Bob-omb Battlefield cells (bob.cells_total) and course entries before a first death per read, per checkpoint and arm; beside them castle and painting room before a first death, far and climb in the course, deaths, water share on the grounds; in practice the learner's LP statistics (lp_raw_pos, lp_pred_corr, lp_written), camera presses, and the LP head's values by evaluator zone on the freshest replay rows (offline, telemetry for evaluation only).
base_rate_source: R182
base_rate: 0
effect: R197 - with the camera available the same drive took castle entries before a first death from 35 to 23 to 10 of 48 and deaths from 7 to 33 to 62 by about 18 practice minutes while the frozen C_LEFT rate rose to 0.43; this card removes only the camera and halves the progress pay (0.015 to 0.008) because deaths rose ninefold. Offline (lp_audit, R177 checkpoints u71737 -> u73936 on fresh rows) learning progress at 8 ticks - water -0.00041, grounds -0.00025, castle +0.00059, door +0.0014, painting room +0.00046, object or dialog actions +0.00126; prediction error itself is highest on water and grounds.
exposure_body_hours_per_arm: 0
p_success: 0.25
codex_budget_pct: 0
max_hours: 2
stop: The cap (90 live minutes). First window (minutes 5-12), stop as BR for - learner not updating or NaN losses; LP never ready or never written; camera presses above 1.5 times the first live minute's; a crash. Never stop on the gameplay number before minute 40 (R174 lifted off at about 20 minutes).
arms:
  - name: learn
    what: squirrel_practice_castle's weights and replay (R177 learn; arrival pays dropped from replay and stores; curiosity critic stream reset because its source changes), learning progress at k 8, first old snapshot the lineage's own world model 2,209 updates earlier (R177 ckpt_u76124) so it is paid from the first update, then a 1,500-update lag (snapshots every 250); camera-touched windows pay none (efference copy); written back at 0.015 per positive normalised unit (the main channel, exact returns, critic, self-imitation) and paid in imagination at beta 0.05; actor waits its first 300 updates; KL leash 0.1 to the starting actor on real states (R196); deaths -1; 32 bodies from power-on with a game restart every 8 game-minutes, split learner on cuda:0, batch 32 x 64, 0.3 of each batch from the stores (deaths only), focus 0.2, self-imitation 0.05, presses held at 0.75, replay ratio 16 (never binding, R194)
  - name: control
    what: R177's twin weights and replay with the identical schedule and drive on cuda:1; its reward, return and learning-progress targets come from independent pools (outcome-blind)
  - name: frozen
    baseline: squirrel_practice_castle
    what: both starts read first with the same protocol
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  L=/home/yezus/agent/runs/lab/Q3-squirrel-sleep/20261027-205935/labels
  P=/home/yezus/agent/runs/lab/Q3-squirrel-practice5/20261028-160825
  A="--labels $L --seed 41 --goals 0 --plan 1 --beta 0.05 --sil 0.05 --stick 0.75 --batch 32 --focus 0.2 --old 0.3 --ratio 16 --envs 32 --minutes 90 --restart-every 8 --keep-min 5 --archive 0 --cap 900000 --gpus 2 --arrive 0 --store-arrivals 0 --lp 1 --lp-lag 1500 --lp-every 250 --lp-pay 0.008 --anchor 0.1 --actor-wait 300 --no-camera 1"
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../learn $A --lp-init $P/learn/ckpt_u76124.pt --ckpt $P/learn/learner.pt --device cuda:0 --learn-device cuda:0 > ../learn.log 2>&1 &
  p1=$!
  sleep 60
  ~/venvs/gpu/bin/python scripts/squirrel.py --run ../twin $A --lp-init $P/twin/ckpt_u74863.pt --shuffle 1 --ckpt $P/twin/learner.pt --device cuda:1 --learn-device cuda:1 > ../twin.log 2>&1 &
  p2=$!
  ~/venvs/gpu/bin/python scripts/squirrel_watch.py --out ../watch --arms learn=../learn,twin=../twin --ref learn_start=$P/learn/learner.pt,twin_start=$P/twin/learner.pt,learn_start2=$P/learn/learner.pt --envs 48 --minutes 8 --device cuda:2 --gpus 2 --seed 9001 --plan 1 --stick 0.75 --no-camera 1 --delay 30 --until ../TRAINED > ../watch.log 2>&1 &
  p3=$!
  wait $p1
  wait $p2
  touch ../TRAINED
  wait $p3
---

**Why.** R197 named the exploit: every drive computed from the screen here (RND, view clusters, place novelty, learning progress) was farmed through the agent's own camera, its cheapest lever over its own pixels. Removing the camera for one run tells whether learning progress makes a better player once that lever is gone; if it does, the general fix is a drive computed on a camera-invariant world state, not a camera ban. R193: single-view place novelty pays known places seen anew (about 9 in 10 pays) and water more than time, so a
never-seen frontier would train water-seeking - the trap the owner named. Learning progress (Oudeyer and Kaplan; Schmidhuber's
compression progress; Kim et al. 2020's gamma-progress) is the drive animals show in play: interest in what is being learned,
boredom with what is mastered, and no interest in what cannot be learned. It needs no place recognition and no judge. Offline on
R177's own checkpoints it is negative in water and on the familiar grounds and highest for interactions (grabs, punches, dialogs,
doors), while plain prediction error is highest in water. Written back as a sensed reward it uses the same credit path that made
R174-R177 a better player (exact returns, critic, self-imitation of decisions that beat it).
