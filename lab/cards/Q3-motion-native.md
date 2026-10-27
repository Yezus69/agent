---
id: Q3-motion-native
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The production shared consequence module learns adjacent-motion consequences from its own native play and keeps all learned state across an ordinary game restart.
falsifier: Fewer than100 motion rows in either one-minute leg, no fitted motion update, any old replay/statistics/pending batch lost, future observation in input, wrong action interval in target, human/model grading, or original lifetime modification.
primary: Two one-minute native legs, motion replay growth and fitted-row count, exact old replay prefix and source-row reconstruction, increasing statistics with retained state. Frame-to-pad latency reported without fleet claim.
base_rate: R117 native token-consequence persistence passed; R123 adjacent-motion action ranking passes its development instrument.
base_rate_source: R123
p_success: 0.8
codex_budget_pct: 0
max_hours: 0.25
stop: Two one-minute legs finish, first integrity failure or15minutes. No thinker, judge, placement, restore or control promotion. Launch only after motion-integration tests and fresh collection complete.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  P=/home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt
  A="--run ../native --learner $P --learner-module couch.agent.body --goals reflex --consequence 1 --point 0 --judge none --sol-audit 0 --film 1 --gpus 2 --envs 1 --minutes 1 --seed 641330 --device cuda:0 --learner-dev cuda:1 --rt 1"
  ~/venvs/gpu/bin/python scripts/drive.py $A --resume 0 > ../first.log 2>&1 || exit 1
  cp ../native/learner.pt ../first.pt
  cp ../native/meta.json ../first_meta.json
  ~/venvs/gpu/bin/python scripts/drive.py $A --resume 1 > ../second.log 2>&1 || exit 1
  cp ../native/learner.pt ../second.pt
  cp ../native/meta.json ../second_meta.json
---

Separate diagnostic lifetime from registered q3_body_parent. The body retains the old token predictor and appends the measured motion head; no old weights, checkpoints or ordinary saves are discarded. Every complete native interval includes all applied pads and durations. Motion sensing is performed between adjacent observed thumbnails in the background; intervals longer than0.15s are censored and counted rather than used as the failed endpoint-flow label. Complete old motion archives, sufficient statistics, partial minibatch and shuffle RNG are saved. The second leg resumes them and restarts the game naturally.

This is an integration test, not a learning-speed gameplay result. The new motion head is not enabled to steer the game: useful motion-goal selection and frozen real-time inference are still unestablished. It must not be represented as solving arbitrary precise acts, retention, general robotics or B1. Both source and code are preserved with the run.
