---
id: O22-eyes
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: Finer DINOv3 features let the agent see what decides the pound on the Chain Chomp's post - on full-size frames from frozen play, a kernel-ridge probe cross-validated by life reads Mario on the post top vs beside it, and in the air vs standing on the top, better from DINOv3's full 768 numbers on a 2x finer grid or on a 2x zoom of the screen centre than from the agent's current 64 numbers per patch
falsifier: On both facts the best finer-DINOv3 representation scores no more than 0.05 AUC above the agent's 64 numbers (finer DINOv3 adds no seeing - the gap is in learning, or needs a different eye); a shuffled-label control above 0.60 voids the read; fewer than 150 on-top or 80 in-the-air frames makes it underpowered
primary: grouped-CV AUC per fact for four eyes on the same frames - the agent's 64 numbers per patch, DINOv3's full 768 on the same 16-pixel patches, DINOv3 768 on a 2x finer grid, DINOv3 768 on a 2x zoom of the centre (labels from telemetry, evaluation only, never seen by the agent)
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (a crash or no archive in the first minute); the planned read is eyes.txt after 40 live minutes of capture
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/cap --ckpt /home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt --device cuda:0 --gpus 0,1,2 --frozen 1 --envs 32 --minutes 40 --seed 9107 --archive 1 --archive-size 0 > $LAB_RUN/cap.log 2>&1
  ~/venvs/gpu/bin/python /home/yezus/agent/runs/lab/O18-dense/20261106-042245/diag/eyes_probe.py $LAB_RUN/cap cuda:2 1500 > $LAB_RUN/eyes.txt 2>&1
---

11-06 09:40, the owner: "what if we scale up DINOv3 Features so they are more fine grains and can see more clearly or capture
more detail or tiny details. use DINOv3's full 768 numbers". R428/R429 showed the agent's stored eyes barely read these facts
(0.61-0.70 and 0.51-0.56). The agent's tokens are DINOv3 ViT-B/16 at 240x320 squeezed by a fixed PCA to 64 numbers per 16-pixel
patch (couch/agent/replay.py Tokens). Prior: P076 (10-15) found PCA-64 tokens carried Mario's motion as well as the full 768
(R2 0.306 vs 0.309), so finer patches are the likelier lever. The start network plays frozen with no LLM (lock-step, new saves,
seed 9107) only to bring Mario to the post naturally (H4: no placement); --archive-size 0 keeps the full 320x240 frames. The
fovea crop is the pixel area of token rows 5-12, columns 6-13 (rows 80-208, columns 96-224), where the camera keeps Mario.
