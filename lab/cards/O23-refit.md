---
id: O23-refit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The grounded learner (train-time lambda returns, robust AWR scale, planner targets copied only where the choice did at least as well as expected and never from forced still candidates, no dreamer, hindsight goal imitation weighted by reach advantage, the event sense on Terra-checked steps, an efference copy of the last 8 presses into the policy), trained from the start network on O18-dense's stored play, keeps the policy from drifting toward standing still and lets it tell airborne from standing on the post top, where the old learner on the same data, start and update budget does neither
falsifier: Read after 40 minutes of updates per arm. still_read.py on O18-dense's replay (256 far-travel decisions) - the new arm's policy P(still) above the start network's (0.256 on a 64-state smoke read) by more than 0.02, or not below the old arm's; top_read.py on O11-6's replay - the new arm's AUC of P(Z) airborne vs standing on post-top moments never imitated not above the old arm's by 0.10; a crash, NaN or fewer than 5,000 updates in an arm; the new arm's mean reconstruction or consistency loss over its last 500 updates above the old arm's by more than 10 percent
primary: policy P(still) at far-travel decisions (still_read.py) and the AUC of P(Z) airborne vs standing on never-imitated post-top moments (top_read.py), new vs old vs start
max_hours: 2
codex_budget_pct: 0
p_success: 0.35
stop: instrument failures only; the planned read is after 40 minutes of updates per arm
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  D=/home/yezus/agent/runs/lab/O18-dense/20261106-042245/learn
  N6=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn
  OLD=/home/yezus/agent/runs/lab/O22-eyes/20261106-095612/code
  C="--ckpt $S --resume-from $D --minutes 40 --ratio 0 --seed 723 --keep-min 20 --mem 1"
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/new $C --learn-device cuda:0 > $LAB_RUN/new.log 2>&1 &
  (cd $OLD && PYTHONPATH=$OLD ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/old $C --learn-device cuda:1 > $LAB_RUN/old.log 2>&1) &
  wait
  ~/venvs/gpu/bin/python scripts/still_read.py $D --nets $S $LAB_RUN/old/net.pt $LAB_RUN/new/net.pt --device cuda:0 > $LAB_RUN/still_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/top_read.py $N6 --nets $S $LAB_RUN/old/net.pt $LAB_RUN/new/net.pt --device cuda:0 > $LAB_RUN/top_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/new --start $S --replay $D/learner_replay.npz --device cuda:0 --out $LAB_RUN/surgery_new.json > $LAB_RUN/surgery_new.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/old --start $S --replay $D/learner_replay.npz --device cuda:1 --out $LAB_RUN/surgery_old.json > $LAB_RUN/surgery_old.log 2>&1 &
  wait
---

11-06 afternoon, after the independent audit (six auditors, each verified by a skeptic; runs/lab notes in the session record) and
the core-learn build. Same start network (O15-on at 45 minutes, the start of R424/R426), same stored play (O18-dense's ring,
reserve and vault, no game, no Codex), same seed and minutes in both arms. The old arm runs core's code from O22-eyes' snapshot
(e04eb927, identical learner code to core 4c0b87d0); the new arm runs this commit. O18-dense's replay holds no play-time values,
so the new arm's advantage falls back to the other critic here: this card does not test that part (the live trace does). Prior:
R413 (v13, trunk shaping by self-imitation, VN at +0.10 on the same P(Z) read), FINDINGS 6-9 and the audit's probe of far-state
P(still) (start 0.28 vs dense end 0.36, goal head 0.40 vs 0.47).
