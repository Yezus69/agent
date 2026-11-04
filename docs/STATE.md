# State (core, 2026-11-04 15:15): R392 read - v9.10 flat at about one pound per 30 minutes; v10 imitates verified steps, tries moves at the frontier, restarts lost bodies; O10-trace13 (60 min) measuring

- **Distance to the bar:** 0 of 120 stars. Pounds on the Chain Chomp's post: 4 in 90 live minutes of v9.10 (1, 2, 1 per 30
  minutes), none from its top, never two in one life. Q4 [B1] closes 11-06. Codex weekly meter 18% (9% this morning).
- **Running:** O10-trace13 (v10, 60 live minutes from O10-trace12's state), launched 15:13, read about 16:30 by post_read.py,
  check_read.py, window_read.py and the surgery, beside the surgery of its parent as the measure without the imitation term.
- **Odds of a first star in a 10-h run as built: about 5-10%** (v10 unmeasured). A 10-h run only if O10-trace13 shows at least
  5 pounds per 30 minutes, pounds from the post top and a two-pound life; then about 30-40%.

## What R392 showed (O10-trace12, 99 body-hours; telemetry for evaluation only)

- Time: 48% of all body time went to castle-grounds visits over 10 game-minutes, swimming in the moat until the hourly
  restart (since deaths cost, drowning no longer ends a lost life); course share 0.31; 3% of course time within 300 u of the
  post; 63% of course deaths at 300-1,200 u, the Chain Chomp's reach.
- The act: 61 stake-top episodes, 32.5 s in all (median 0.3 s); 45 decisions on the top, 62% practice, none pounded (hanging
  on the ledge: Z drops off; standing: a moving stick, or A without Z). 3 of the 4 pounds came from one learned habit: knocked
  back beside the post, then crouch, backflip and pound onto it.
- The weights (probe of 32 post-top moments, u60453 against u142737): the progress sense ranks places right (grounds 0.2-0.8,
  castle 3.0, course start 5.3, Chomp's reach 7.1, beside the post 8.35, top 8.9); the model predicts the same outcome on the
  top for A then Z, a backflip and doing nothing; the critic rates the top below zero (-0.22).
- The learner: the outcome-weighted term is 8% of the policy's pull; actions 0.3 s before a pay gained +0.022 in
  log-probability, random played actions +0.091 - the policy sharpens its habits more than what paid.
- Terra's checks: precision and recall 1.0 on pounds (3 of 3, none false in 2,120); 72% of checked clips were more than 300 u
  from the post.

## v10 (commits 794bc674, 2fdaf5a3, 8d2952a3; couch/tests/test_one.py 95 pass)

- Imitation of the pads pressed in the 3 s before each step Terra verified, averaged over those rows alone (--sil 1.0);
  the surgery reports the credit to those actions (before_verified) and the term's pull.
- Frontier tries: a body at or above the 90th percentile of recent lives' peaks of its own progress sense tries Terra's moves
  on 70% of its decisions, at the nearest frontier spot, whatever its goal (frontier_tries).
- Lost restarts: below the 10th percentile with no new best in its life for 3 game-minutes, the game restarts, costing a
  death (lost_bodies).
- Checks: presses at or above the 25th percentile, ranked by the progress sense, 30 a minute at most.
- Removed: the far-travel goal pull (R390) and the random escapes (R391).

## What still blocks (measured)

- The pit in the course (x -2500..-1000, z -3250..-1000, exit ramp at its south-east); lost restarts do not cover it
  (progress sense 5.8 there).
- The Chain Chomp ends most visits to the post; the critic has learned the post top as dangerous.
- Terra's moves at the post mix moves for beside it (backflip) and on top (A then Z); practice learns per spot slowly.

## Record 11-04: R381-R392 in lab/results.jsonl (R392 VN: v9.10's full 90-minute read). docs/STATE.md, memory
project-v10-frontier-2026-11-04.

## The owner's direction (unchanged)

- One complete system learning together in the run, only DINOv3 frozen, Terra inside; no staged builds; code not documents;
  first-star odds over 50% before a long run; judge by gameplay; no brittle per-scene logic. 11-04: spend tokens and Codex
  credits only where they buy gameplay; Luna is his suggestion for cheaper calls.
