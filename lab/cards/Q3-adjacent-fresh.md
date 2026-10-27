---
id: Q3-adjacent-fresh
question: Q3
kind: instrument
author: codex
charter: e33685e62074
hypothesis: The frozen adjacent-motion forward learner's action-effect ranking improves with its accumulated experience and transfers to eight fresh natural-start bodies.
falsifier: Final1s executed-action rank below0.55 or less than0.05 above any shuffled control, final rank not above the256row checkpoint, fewer than64 eligible clips per fresh body, weights change in the read, or any source integrity failure. No gameplay success claim follows even if this passes.
primary: Frozen one-second action-effect pairwise rank across eight fresh bodies, at0/256/1024/3072 training rows; exposure denominator is eligible randomized clips, up to128/body.
base_rate: Corrected development forward rank0.605751 versus frozen0.5 and shuffled0.500705/0.485203/0.525318;1024 held rows from512 clips.
base_rate_source: R123
p_success: 0.55
codex_budget_pct: 0
max_hours: 0.5
stop: Four minutes of collection and one frozen read finish, first instrument failure or30minutes. No parameter/threshold tuning, thinker or judge calls.
command: |
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
  ~/venvs/gpu/bin/python scripts/drive.py --run ../fresh --learner /home/yezus/agent/runs/lab/Q3-body-parent/20261026-161423/parent/parent.pt --learner-module couch.agent.body --goals reflex --consequence 1 --xp 1,1 --point 0 --judge none --sol-audit 0 --film 8 --gpus 2 --envs 8 --minutes 4 --seed 641320 --device cuda:0 --learner-dev cuda:1 --rt 0 --hz 10 --resume 0 > ../collect.log 2>&1 || exit 1
  ~/venvs/gpu/bin/python -m scripts.motion_read ../fresh /home/yezus/agent/runs/lab/Q3-adjacent-forward/20261027-141754/probe --out ../read
---

All twelve earlier/later learned and shuffled checkpoints are frozen before new play; no read frames or statistics enter a fit. The registered q3_body_parent creates a separate diagnostic lifetime with random candidate choice at every scheduled decision, preserving all original lifetime data and ordinary saves. No state restores or placement. Eight four-minute bodies provide0.533 body-hours of source exposure. At most128 eligible clips/body are selected by the existing seed-only sampler, before motion outcomes. Future boundary censoring still limits the result to uninterrupted transitions; all exclusions and per-body rates are reported. Failure of supply is UP, not a threshold change.

This instrument tests whether the previously learned forward consequence map generalizes to new seeds, not whether it can pursue a useful goal or improve gameplay. Collection remains paced lock-step, not the native real-time fleet; it cannot pass H5 or B1. The consequence control switch stays off, and there are no thinker programs. Complete native continuous integration is a separate test. Primary and code are fixed before collection; no tuning follows an interim read.
