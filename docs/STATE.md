# State (core, 2026-10-31 00:45): START HERE - this file, lab/proposals/2026-10-31-next-session-handoff.md (the hole list and plan), then Q4

- **Now: link 4 (the pay reaches the actor's learning) is diagnosed and a fix is built, reviewed and off by default (R252); the
  owner decides the next run.** On 10-30 night he stopped Q4-F1 ("before wasting compute try to fix 4"). Measured: the actor's
  credit (whole-life pay return, used by self-imitation) carries no detectable information about which choices work on the
  slope; imagination cannot predict what actions do beyond about 0.3 s. The progress sense's change over the next second does
  (action effects align with real height effects at 0.60-0.86). Fix: --pawr 0.2 --pawr-k 10 credits real decisions by the sense's
  10-tick change against a baseline head pot (no bootstrap - the review showed a bootstrap telescopes the signal away); needs
  --pay records and --death-cost > 0. Evidence and review: runs/lab/Q4-L4-design/ (review/code_review.md, review/refutation.md).
  Q4-F1 (frontier engine, R251 trace) is ready; a run with --pawr needs a new trace of its exact command.
- **The frontier engine is built and traced (R250, R251), not yet run for learning** (it changes several parts of Q4's system at
  once - Q4 allows one part per card). Design lab/proposals/2026-10-30-frontier-engine.md; code on core 9d31eac8, 0b6d923d.
  - **The engine:** --pay records (only new highs of the 20-s median level per session; a death costs 1.0, no forfeit; the high
    survives deaths); --relabel 1 (Terra's review of a restart-born life rewrites its pay as records on Terra's own ratings, / 5);
    --mem-share 0.25 (the 40 s up to each top-tenth Terra peak kept in run/memory beyond eviction, a quarter of every learner batch,
    trained by self-imitation, the critic's exact returns and the world model, never imagination); --repay 1 --relabel-from
    (startup repay, relabel and memory seed from the parent run). Unchanged: C2's Huber sense, the learner, the 0.75 hold.
  - **R250 (analysis):** the real frontier is the white slope below the path (83 attempts per body-hour, 0.6 s, 65 percent slide
    back; 2.6 percent of route visits reach the path start); Terra rates the dead-end hillside 6.6 above the route inside one
    review; 8 of 11 counted climbs were one crevice ledge. scripts/frontier.py scores frozen reads: path start (within 5,000 of
    the summit plateau, y < 1,600, x < 3,000) and real spiral climbs (2 s above 1,600 at 800 units or more from the ledge). The
    frozen copy q4_c1_learn: path start 12/192, spiral 0/192. Offline: records on Terra pay climbing lives 10.2 vs hillside 7.6
    (current rule 3.3 vs 8.3); relabel exact; memory windows carry 33 percent of self-imitation weight; a surprise gate on
    imagination failed (0.93 kept at climb states) and was replaced by the memory rule.
  - **R251 (instrument, Q4-F1-trace):** 15 minutes both arms, exit 0: payments only up, deaths -1.0, 86 live relabels, memory
    grows with slope lives (looked at: memory_life_b18.jpg), 0 failed reviews, surgery clean. Too short for learning.
  - **Q4-F1 (lab/cards/Q4-F1.md, launcher OK):** 60 minutes learn vs shuffled control, frozen reads every ~6 minutes; primary
    path-start reach before a first death, last four reads pooled, at least 24/192 and above the frozen copy (12) and the control
    at p < 0.05; course and castle not below 179/192. Forecast 0.3. About 1.75 wall-h, 6 Codex points (meter 43), 70 GB disk.
- **The six-link checklist (lab/proposals/2026-10-30-six-links.md)** is answered by design rather than link by link: link 3 by
  paying each stretch once Terra has reviewed it (relabel), link 4 by learning memory windows from real returns only, links 5-6
  by records (no dip, no forfeit) and the protected memory - Q4-F1 measures 5 and 6.
- **Earlier tonight (10-30 evening, runs/lab/Q4-diag/, proposal 2026-10-30-C2-frontier-labels.md):** C1's sense copied Terra
  except at the frontier (39 of 58,803 pairs held a climb); views alias (climb vs trench, R245-R249); the reward head is silent in
  imagination; the forfeit made a climb from the hillside worth trying only at +7.4 sense. **C2's sense change** (--ps-tau 5
  --ps-huber 2 --judged-front 32 --judged-share 0.25 --judge-review 16 --ps-pre 2000; boot pool runs/lab/Q4-C2-boot/learn_sel)
  is the first sense to rate the climb above the foot (4.12 vs 2.68, R243); the frontier engine keeps it. R241: the frozen copy
  q4_c1_learn course 179, castle 179, mount 2/192 - both the crevice ledge (R250), not path climbs as R241 said.
- **scripts/surgery.py** is the D038 instrument (weights, dead/saturated units, per-term gradients verified against the learner's
  own step, probe sets by zone, frontier gap, credit in time), run at about 10 minutes and at the end of every run.
- Codex meter 43 percent (cap 80, D031). Disk about 300 GB free.

## Before tonight (10-30)

- R240 UP (Q4-C1): 3 h from q4_parent - on the mountain above 1,600 0/192 in every arm's last four reads; course 180 vs 156/192
  (p 0.00015); the shuffled-review control lost the walk (course 0). Mid-run u145915 climbed to 2,701 and 2,544, not kept.
- R238/R239: Q4's depth measure and frozen copy (q4_parent 0/192 on the mountain); C1's trace. D036 amended the primary to
  climbs within 5,000 of the summit plateau; D037 launched C1 without the sizing floor; D038 made model surgery a standing rule.
- R237 SP (Q3-review2): Terra reviewing whole lives as the judge - frozen course entries 130/192 vs 78/192 with the pairwise
  judge; its final state is q4_parent. R235 BR (memory), R236 compact review storage, R234 live reviews.
- How to use Terra (the owner, 10-30; R233, R234): a WHOLE LIFE in time order (96 frames on 4 x 3 sheets, frame number and
  seconds), its own milestones, reviewer instructions, high effort, the finer wording; only pairs inside one review (ratings drift
  across reviews; R233 in-course across lives 0.758); inside a life a 1-point difference orders frames right 0.998+.
- R232 SP: the 20-s median payment with death cost 1.0 (course 56 vs 27/192). R231 SP: its offline check (gross/net 4 vs 38).
  R230 BR: a held-best payment paid view spread. R226 PP: the sense-paid learner learned the painting jump (control 1/192).
- D035 deleted 4 of the 13 clean stores (58 percent of the lineage's pretraining rows); --old 0 runs did not use them.
No learned policy has taken a star. No checkpoint is promoted beyond the baselines. Evidence deleted only on owner orders.

## What the system is

- One learner (R177's world model + actor-critic, couch/agent/squirrel.py; driver scripts/squirrel.py), one reward: the change of
  the 20-s median of a progress sense (a head on the world model's state) trained on Terra's whole-life reviews of the agent's own
  lives; a sensed death writes minus the life's positive pay minus 1.0; restarts every 6 game-minutes (H4).
  The frontier engine (--pay records --relabel 1 --mem-share 0.25 --repay 1 --relabel-from) is the candidate replacing that pay
  rule; until Q4-F1's verdict Q4's system is the one above.
- Evaluation-only tools: scripts/frontier.py (path start, real spiral climbs), q4.py, ladder.py, keeps.py, surgery.py, judged_ratings.py; runs/lab/Q4-diag/pack (probe pack of
  C1's replay and every judged anchor with features, heads and telemetry tags, README inside).

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (C1 final, R241), squirrel_practice_castle (R177); all in lab/baselines.json.
- C1: runs/lab/Q4-C1/20261030-120852/{learn,control} (weights every 5 min, replays, judged/, frames, telemetry).
