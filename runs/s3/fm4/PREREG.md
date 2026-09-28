# FM4: forward model v4 = FM3 + the FM3 planner's own films with act attempts oversampled (pre-registered 2026-09-28 10:57 CDT, before any b3/b4 sample is built)

Why: in dev5 the FM3 planner walked Mario to 218 units of the Chain Chomp's post and past it. No pound program was ever predicted to land on
the post's top, because the training films (b1 babble, b2 fm2-planner play) contain almost no landings on raised small objects. b3 (FM3 planner
+ ground points + Sight goals + self-set goals) and b4 (the same with --explore-act 0.3: near a pound/jump goal's ground point the planner tries
one of its 4 best acts even when none is predicted to land) add such attempts. This is DAgger for the forward model.

Data (scripts/forward.py, same sampler as FM3: k 40, per anchor 2 queries in fm2's box + 2 uniform + the active goal, stride 3):
- b1+b2: reused unchanged from runs/fm3/forward.data.npz (--reuse; same train/val/held_b1/held_b2 split as FM3).
- b3 (+b4): runs/s3/cache, extracted exactly like runs/b2 (r5a tokens, mario_v2 feet, DIS flow; runs/s3/fm4/extract.py calls the same
  couch/agent/hindsight.py extract). Oversampling (--act 40): every tick within +-40 ticks of an active jump/pound goal is an anchor (instead of
  every 3rd), and the goal point is among its queries whenever the goal is active.
- Held out, never trained or selected on: FM3's held-out files (b1 c2_e2*, b2 p2_e20..23) plus b3/b4 envs 20-23. Checkpoint selection on the
  validation split (_e11_ files, incl. b3_e11/b4_e11), sum of median errors at 1-4 s. Control: the same network trained on action chunks shuffled
  across samples (shuffled.pt). Reference: FM3 (runs/fm3/forward.pt).

Measures (runs/s3/fm4/RESULT.md):
1. As runs/fm3/RESULT.md: median error of the avatar-to-point offset at 1/2/3/4 s on held_b1/b2/b3/b4 (all queries, >100 px, fm2's box),
   FM4 vs shuffled vs FM3; aim top-1 among the played chunk + 51 programs.
2. Goal queries (runs/s3/fm4/goals.py, stride 2): held b2/b3/b4 ticks with the planner's goal as the query, all goals and jump/pound goals only.
3. The key new measure (runs/s3/fm4/attempts.py): act attempts on held-out b3/b4 = A press edges while a jump/pound goal is active (feet seen on
   the 4 ticks before, 40 ticks of film after). Landed = the feet within 20 px of the flow-tracked goal point, in the planner's metric
   hypot(du, 2 dv), on a grounded tick (>= 10 ticks after the last A edge, >= 8 after the last Z edge) 13..40 ticks after the press. Predicted
   landing = the model's planner score for the PLAYED chunk (min over predicted ticks 13..40 of hypot(du, 2 dv), exactly the planner's act score
   with --land 20) < 20 px. Table per model: P(predicted landing | landed), P(predicted landing | not landed), AUC of the score, medians;
   subsets pound, jump, Sight goals (joined from drill.jsonl), goal within 60 px at the press.

Expected: FM4 within 0.5 px of FM3 at 1 s and 2 s on held_b1/held_b2 (the added data should not hurt); better than FM3 on held_b3(/b4) goal
queries at 1 s and 2 s (FM3 never saw FM3-planner or Sight-goal play); on attempts, FM4's AUC above FM3's and P(predicted | landed) higher at a
P(predicted | not landed) no higher than FM3's. Odds 50% for the attempts claim (held-out landed attempts will number only tens, so the CI is
wide; say so), 75% for the goal-query claim.

Kill / default rule: wall-clock limit 13:20 CDT. If b4 is late, FM4 is first fitted on b3 (runs/s3/fm4/b3/) and reported, then refitted with b4
(runs/s3/fm4/forward.pt) if time allows. FM4 becomes the recommended planner model only if it is not worse than FM3 by more than 1 px at 1 s on
held_b2 goal queries and is better on held_b3 goal queries; otherwise report and keep FM3. No online run here (the main session decides).

Amendment 11:25 CDT (before any b3/b4/b5 sample is built or any fit): the main session added a third collection runs/s3/b5 (GPU 2, 11:22-~12:05):
b4's practice config (--explore-act 0.3) without self-set goals, so r5a carries Mario to the Chain Chomp's plateau and the planner practises
pounds on the post (Sight goals). FM4 (final, runs/s3/fm4/forward.pt) = reused b1+b2 + b3 + b4 + b5, same sampler and --act 40 oversampling;
b5 envs 20-23 are held out too; the attempts table is reported per run (b3, b4, b5) and pooled, and b5's Sight-goal attempts are the "raised"
subset that matters. Order: FM4-b3 (runs/s3/fm4/b3/) first, then the final fit when b4 and b5 are extracted. Same kill/default rule.

Amendment 11:42 CDT (before any b4..b7 sample is built and before any FM4 fit): the main session stopped b5 at 13 min (its practice trigger
fired exploratory pounds from far away, Mario never reached the post) and started the fixed post-practice collections runs/s3/b6 (GPU 2,
11:40-12:20, no self goals, practice only when the feet are within 40 px of the post's ground point) and runs/s3/b7 (same config, seed 19005,
GPU 1, ~11:50-12:22). FM4 final = reused b1+b2 + b3 + b4 + b5 (already extracted, 15 files, kept as general act-outcome data) + b6 + b7, same
sampler and --act 40; envs 20-23 of every run held out; the attempts table is reported per run and pooled; b6/b7 Sight attempts are the
post-landing subset that matters. The final fit uses 20 epochs instead of 30 (about 2.4x FM3's queries, so still more optimizer steps than FM3)
to stay inside the 13:20 limit; FM4-b3 uses 30 like FM3.

Amendment 12:05 CDT (before the b4 samples are fitted; FM4-b3 is fitted and its held-out numbers seen, the b4 attempts are not): the main
session restarted b6/b7 at ~12:00 (a Sight bug fix) into the same dirs, ending ~12:36, too late for the 13:20 limit with the full pipeline.
So FM4 (runs/s3/fm4/forward.pt) = reused b1+b2 + b3 + b4 + b5, 30 epochs, is the on-time deliverable; FM4 with b6/b7 added
(runs/s3/fm4/b67/, 20 epochs) is fitted after it if time allows and reported beside it. Same measures and default rule.
