---
id: O23-plan
question: Q4
kind: instrument
author: claude-opus-5-5
charter: 339cbdd1c1be
hypothesis: With today's networks the world model's ranking of the planner's candidates adds no gameplay - a uniform pick among the same candidates (--kappa 1e6) reaches the post top as often as the normal planner - and what the planner does change comes from its candidate pool (the goal head and still candidates), so the policy alone (--plan off) stands still less
falsifier: post-top lives per body-h of the uniform-pick arm below the planner arm's at one-sided p < 0.05 (quasi-Poisson, phi 1.7 from repeat reads), which would mean the ranking helps; or the policy-alone arm's still share not below the planner arm's
primary: post-top lives per body-h and 300-u lives per life (the reliable frozen metrics, audit 11-06); beside them still share, castle reach per life, pounds (phi 2.5), stars, lives per body-h, frame-to-pad latency and late pads
max_hours: 2
codex_budget_pct: 0
p_success: 0.5
stop: instrument failures only (a crash, a hang, late pads above 5 percent); the planned read is at 100 live minutes
command: |
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  S=/home/yezus/agent/runs/lab/O15-on/20261105-193730/learn/ckpt_u471902.pt
  C="--frozen 1 --rt 1 --envs 32 --minutes 100 --seed 9106 --archive 1 --ckpt $S"
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/plan --device cuda:0 --gpus 0 $C > $LAB_RUN/plan.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/uniform --device cuda:1 --gpus 1 $C --kappa 1e6 > $LAB_RUN/uniform.log 2>&1 &
  sleep 20
  ~/venvs/gpu/bin/python scripts/one.py --run $LAB_RUN/policy --device cuda:2 --gpus 2 $C --plan off > $LAB_RUN/policy.log 2>&1 &
  wait
  ~/venvs/gpu/bin/python scripts/frozen_read.py $LAB_RUN/plan $LAB_RUN/uniform $LAB_RUN/policy > $LAB_RUN/frozen_read.txt 2>&1
  for r in plan uniform policy; do ~/venvs/gpu/bin/python scripts/post_read.py $LAB_RUN/$r 30 > $LAB_RUN/post_read_$r.json 2>&1; done
---

11-06, from the audit's world-model finding (runs/lab/audit-2026-11-06/audit_and_verify.json, world-model-planner P1/P3/P7): on
2,048 travel decisions per network the imagined advantage among same-state candidates had Spearman -0.01..0.03 with the realised
3-s advantage, the pick is near-uniform by design (w_max about 0.055), and half the travel candidates come from the goal head,
whose P(still) is 0.41-0.53 against the policy's 0.22-0.36. No planner on/off read exists for the current planner (the only one,
R358, is from 11-02). Same network and seed as R426/R430 (start network, 9106), on core-learn's frozen path. Runs after O23-trace
so the three GPUs are free; no Codex.
