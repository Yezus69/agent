---
id: O14-refit
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: The policy cannot learn the pound from its own successes because its state does not separate standing on the post top (where Z crouches) from flying above it (where Z pounds) - its wish to press Z is the same in both (AUC 0.49, O13-train's end network) and training raised it in both (0.17 to 0.25). Letting self-imitation of its own verified steps and the inverse-dynamics loss shape the shared trunk (v13, --sil-trunk 0.5 --inv-trunk 0.25) makes the policy press Z where it pounds and not where it crouches, on last night's play that neither arm trains on, more than the same continuation without them
falsifier: Read by top_read.py on O11-6's replay and telemetry (telemetry for evaluation only) and one_surgery.py on each arm after 40 minutes of updates - a crash, NaN or fewer than 5,000 updates in an arm; on the post-top moments outside the 3 s before verified steps (never imitation targets, so memorised step moments cannot pass it) v13's AUC of P(Z) airborne vs standing not above the control's by 0.10, or v13's P(Z) standing not below the control's; damage to the rest of the system - v13's mean reconstruction or consistency loss over the last 500 updates above the control's by more than 10 percent, dead MLP units above 2 percent in any block, or its value correlation below the control's by more than 0.1
primary: AUC of the policy's P(Z) for airborne vs standing on the post top on O11-6's replay, outside the 3 s before verified steps, v13 vs control (O13-train's end network on its own replay: 0.46); beside it the same over all post-top moments, P(Z) standing and airborne, the trunk's held-out centroid AUC for the same split, and the same airborne-vs-grounded read on random moments of all play in every level (the change must be general, not a post fix; O13-train's end network 0.73), the surgery's steps read, pulls, dead units and head reads, every loss term in learn.jsonl
max_hours: 1.5
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only; the planned read is top_read.py and the two surgeries after 40 minutes of updates per arm
command: |
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  TR=/home/yezus/agent/runs/lab/O13-train/20261105-122530/learn
  N6=/home/yezus/agent/runs/lab/O11-6/20261105-060124/learn
  C="--ckpt $TR/net.pt --resume-from $TR --minutes 40 --ratio 0 --seed 711 --keep-min 20"
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/v13 $C --learn-device cuda:0 --sil-trunk 0.5 --inv-trunk 0.25 > $LAB_RUN/v13.log 2>&1 &
  sleep 60
  ~/venvs/gpu/bin/python scripts/refit.py --run $LAB_RUN/control $C --learn-device cuda:1 > $LAB_RUN/control.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/top_read.py $N6 --nets $TR/net.pt $LAB_RUN/control/net.pt $LAB_RUN/v13/net.pt --device cuda:0 > $LAB_RUN/top_read.json 2>&1
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/v13 --start $TR/net.pt --replay $TR/learner_replay.npz --device cuda:0 --out $LAB_RUN/surgery_v13.json > $LAB_RUN/surgery_v13.log 2>&1 &
  ~/venvs/gpu/bin/python scripts/one_surgery.py $LAB_RUN/control --start $TR/net.pt --replay $TR/learner_replay.npz --device cuda:1 --out $LAB_RUN/surgery_control.json > $LAB_RUN/surgery_control.log 2>&1 &
  wait
---

11-05 afternoon, after R411. Where the pound fails, read from O13-train's telemetry and pads (evaluation only): 130 stays on the
post top in 65 course body-h; the first press decides them - A first 83 (25 landed a pound), Z first 31 (3; Z on the ground
crouches), stick or nothing 16 (0). After A, the misses mostly press Z too early or too late (35 of 58; landed pounds pressed Z a
median 0.3 s after A, misses 0.6 s). The policy head makes most of these presses (58 of 74 first presses in the replay window) and
reads a trunk that barely separates airborne from standing on the top (held-out centroid AUC 0.63, best unit 0.80; the frame
encoder alone 0.74); its P(Z) does not separate them at all (0.27 vs 0.25, AUC 0.49), while the pads it imitates before verified
steps do (Z in 41 percent of airborne rows, 9 percent of standing rows). Every policy loss reads a detached trunk, and no trunk
loss needs the distinction. v13 (this commit) lets the self-imitation gradient reach the trunk at half scale and takes the
inverse-dynamics loss's first input from the trunk state at a quarter scale - the trunk never sees the pads it must name (test).
Both flags off is today's system exactly (tests). Same data, weights and seed in both arms; no game, no Codex. If the read passes,
O14-frozen reads the gameplay: both networks frozen, no LLM, real time, new saves, own pay on.
