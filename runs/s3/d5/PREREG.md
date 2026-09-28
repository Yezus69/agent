# D5: gated distillation of the FM3 planner (b3) on top of the fm2 planner (b2) (pre-registered 2026-09-28 10:57 CDT, before any fit)

Design: exactly D4 (runs/b2/PREREG.md): ONE network file holding base = r5a exactly (frozen, no gradient) and branch = the grown r5a (goal heat
map + 16-d goal vector); output = the branch's where the goal flag vec[...,0] > 0, else the base's. Only the branch trains (scripts/hindsight.py
distill: planner NLL on goal ticks, KL 1.0 to r5a on goal-free ticks, half the windows goal-free from anywhere, 2,000 steps, batch 48, lr 3e-4,
seed 0, best held-out step by real-goal NLL). The only change is the data: runs/b2/cache (fm2 planner, p1+p2) + runs/s3/cache b3 files (FM3
planner with ground points, Sight goals on the post, self-set goals). Held out: p2_e2* and b3_e2* (envs 20-23). b4 (--explore-act 0.3) is
NOT in D5: its extra acts are exploration noise, not the planner's choice; a D5+b4 variant may be reported, never chosen on held-out sets.

Measures (runs/s3/d5/RESULT.md): held-out action NLL with the real goal vs a decoy goal (another window's goal, same presence and verb), argmax
stick toward the goal (real, decoy, the planner's own), on the combined held-out set and separately on b2-held and b3-held (runs/s3/d5/eval.py),
D5 vs D4 (runs/b2/d4/policy.pt) on the same windows. Property: max |output - r5a output| on held-out goal-free windows and on goal-free ticks
inside goal windows, re-checked on the saved file.

Expected: property 0.0 exactly (odds 99%); on b3-held D5's real-goal NLL below D4's and its real-decoy gap at least D4's (odds 70%: b3 is
the new teacher's distribution, D4 never saw it); on b2-held D5 within 0.05 nats of D4 (odds 70%).
Kill: property >= 1e-5 -> the file is not delivered. If D5 is not better than D4 on b3-held real NLL, report it and recommend keeping D4.
No online test here (the main session runs it). Time limit 13:20 CDT.

Amendment 11:25 CDT (before any fit): b5 (practice on the post, --explore-act 0.3, no self-set goals) is, like b4, not a teacher for imitation;
D5 stays b2 + b3. A variant with only the b4/b5 act windows whose act landed (feet within 20 px of the goal point on a grounded tick after the
act) may be reported if time allows; it is never chosen on held-out sets.
