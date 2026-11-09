---
id: O88-shuf
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: (rerun of O86-learn's shuffled twin, which died at minute 10 on an emulator shard timeout) The same learner and pays as O86's learn arm, with its credit shuffled across bodies, is the control that O86's learn arm is read against - if rarity-of-place pay teaches the policy to cross into new ground, O86 learn covers more new cells per course body-h in minutes 55-110 than this arm
falsifier: an instrument failure (a crash, ms per tick above 150, no solves, novelty pay at zero after warm-up); the learning falsifier is O85's, read on O86 learn vs this arm
primary: as O85-learn (new course cells per course body-h in the second half, lives above 1,600, closest summit approach)
base_rate: O80 frozen arms - cells saturate near 1,800, 0-50 new per 15 minutes after minute 45
base_rate_source: R508
max_hours: 2
codex_budget_pct: 0
p_success: 0.8
stop: instrument failures only; the planned end at 110 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  B=/home/yezus/agent/runs/lab/O56-three/20261108-013218/merged
  L="--frozen 1 --envs 32 --minutes 110 --ev-pay 0 --write-progress 0 --death-cost 0 --ckpt $B/net.pt --write 1000 --write-from $B/writer.pt --novelty-reward 0.001 --novelty-space state --lost-s 1000000 --seed 9332 --archive 1"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/shuf --device cuda:1 --gpus 1 $L --write-shuffle 1 > $LAB_RUN/shuf.log 2>&1
  ~/venvs/gpu/bin/python scripts/climb_read.py $LAB_RUN/shuf > $LAB_RUN/climb.json 2>&1
  ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/shuf 15 > $LAB_RUN/post_read_shuf.json 2>&1
---
11-09 day, owner override D061, 0 Codex, no teacher. O86-learn's shuf arm crashed at minute 10: an SM64 shard failed to
restart and did not answer in 300 s (infrastructure, not the code under test; the other five arms of O85/O86 ran on; load
9-14 on 128 cores, 70 GB free). This reruns only that arm with the same seed and flags, about 17 minutes after O86's learn arm.
