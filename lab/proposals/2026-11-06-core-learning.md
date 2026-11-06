# The core learning loop, rebuilt (11-06, branch core-learn)

The owner, 11-06: look independently at the current code and runs, say honestly whether to start a long run, and before one,
build the full system that solves the core learning problem in one architecture, without much new code.

## Verdict on a long run with core 4c0b87d0: no

Evidence: six independent auditors, each re-checked by a skeptic (runs/lab/audit-2026-11-06/audit_and_verify.json), plus my own
probes (h_probe.py, eff_probe.py there). Telemetry for evaluation only.

- **Training has not improved frozen play.** No online run since the O11 night ended better than its own start; four ended clearly
  worse (post-top lives 86 -> 10-56 per 52 body-h, R424, R426). R412's "17 vs 6" compared O13-train's end with the wrong start;
  against its real start (v12, R410) it is flat. Frozen star rate 8 per 946 body-h (1 per ~120), training with Terra 9 per
  1,187: flat. No second star in 161.5 holder body-h; holders never above y 1,601 (summit 4,193).
- **The decisive act never moved:** P(pound | life on the post top) = 0.118 in all 18 frozen arms (homogeneity p 0.64), 0.129
  in 12 training runs. Every pound difference came from reaching the top.
- **Why the policy did not learn:**
  - 70-86% of the policy head's gradient copied its own planner (kl, kr, dream, imag).
  - The planner's ranking of same-state alternatives carries no measured information: imagined vs realised 3-s advantage,
    Spearman -0.01..0.03 on 2,048 decisions x 3 networks.
  - The dreamer injected 25% forced-still candidates and picked them about half the time.
  - The goal head, trained by plain imitation of executed acts, proposed "still" 41-53% of the time and supplied half of all
    travel candidates.
  - Result: passivity. Far-travel P(still) went from 0.256 (start) to 0.347 (dense end) by still_read.py.
- **Credit was weak and unstable:**
  - The critic memorised returns on its own replay (corr 0.97-0.98, against 0.68-0.83 out of sample), so the policy's
    advantages collapsed.
  - One star in the ring set AWR's scale for 48 minutes (advantage sd > 2 in about half the learner minutes).
  - Returns stopped at death, so dying near the frontier cost nothing beyond the fixed price.
- **The signal missed the act:**
  - Own pay, from a Terra-taught place rater, was 83-96% of positive reward.
  - 93-98% of Terra's "events" were red coins.
  - 50-70% of holders' "verified steps" were routine course entries.
  - Practice outcomes did not separate moves: between/within variance F 0.69-0.74.
  - 66-80% of training goals were Terra-steered, a regime frozen play never sees.
- **The network barely encodes its own presses:** "A newly pressed 2-3 ticks ago" reads at AUC 0.73 from the state the policy
  sees, and airborne-on-the-top at 0.62, against on-the-top at 0.987. The policy presses Z less in the air (0.275) than standing
  (0.312), and pounds need Z about 0.3 s after A.
- **Operational:**
  - `lab.py stop` loses the replay: SIGTERM, then 10 s, then SIGKILL, while saving 34 GB takes longer.
  - The Codex cap is sticky.
  - The lost clock was not reset at deaths: 62-70% of lost restarts after a death came within 90 s.
  - Holders were paid and restarted against bodies chasing an easier star.

## One architecture: what core-learn changes

The same network (DINOv3 tokens -> causal transformer world model, heads, latent dynamics, sampling planner). The change is in
how it learns and behaves.

1. **Credit:**
   - Lambda-returns (LAM 0.98, the act's time scale) are computed at train time from the stored rewards. Late or repriced pays
     count at once.
   - Returns continue through deaths and new lives, so dying near the frontier costs the frontier.
   - Value targets bootstrap from the twin critic.
2. **Policy change grounded in real outcomes:**
   - The advantage is GAE against the value the agent had at play time (stored per row as `vp`; that network never fitted the
     row), with a robust MAD scale.
   - Planner targets are copied (weight 0.2) only on decisions that did at least as well as expected, only from rows the new
     loop wrote, never from forced still candidates and never from the reserve or vault. The planner scores the mean of the twin
     critics.
   - The dreamer (reanalysis and dream KL) is deleted.
   - Imitation of the 3 s before Terra-checked steps is kept.
3. **Precise acts:** an efference copy of the last 8 presses feeds the policy (zero-initialised, so old weights behave the same
   at start), in play and inside every imagined plan. The cue is identical in every instance, so a timing rule learned from rare
   successes can carry over.
4. **Transferable control:** hindsight goal imitation is weighted by reach advantage (faster than expected counts more; R203).
5. **Outcome sense:** the event head learns Terra-checked world-changing steps only; other named events (red coins) are ignored.
6. **One behaviour:** training plays as frozen play does: goals from the agent's own frontier, practice with the advice head's
   codes. Terra teaches only through labels: ratings -> progress head, checked steps -> event head, pay and imitation, advice ->
   advice head. Its runtime steering is deleted (tournaments, live looks, place plans, moved-on chains, pins, waypoints, won
   spots, wander, raw Terra buttons, milestone-driven goals and timers, cheap deaths near Terra spots). Checks no longer count
   reaching or entering a place as a step.
7. **Second star:** own pay, the lost rule, frontier tries and check anchors use lives of bodies holding as many stars (pooled
   until 20 such lives exist).
8. **Memory and safety:**
   - SIGTERM ends a run through STOP, so the replay is saved. The full fix also needs a longer wait in `lab.py stop`, which needs
     the owner's decision.
   - Every stored death costs the full price on resume.
   - A frozen read refuses any training memory (H7).
   - Every run starts its frontier empty and fills it from its own progress sense, as frozen reads do.
   - A capped run re-reads the meter every 30 min.

Size: scripts/one.py 2,637 -> about 2,090 lines; couch/agent/one.py 1,302 -> 1,309; 13 flags gone. Tests: 357 pass. The new
tests fail on the old code where it matters (the robust scale: one star muted every other decision to ±0.08).

## Review (three reviewers, each followed by a skeptic; no blocker)

Fixed after review:
- the training returns' off-by-one (r[t+1] convention) and the last row's double count;
- the refit call;
- a 0% meter reading keeping the teacher off;
- later review labels erasing Terra-checked steps;
- holders' pay layer falling back to the old star's reference, and that reference not surviving a resume;
- planner copies from old-planner, reserve and vault rows;
- the planner taking the minimum of the twin critics (it dropped successes only one parity had seen);
- goal-advantage binning;
- own pay unbounded (now capped at 10 per life);
- the lost rule inside the death-detection window;
- the frozen guard also refusing --pay-from;
- the surgery's event and value reads;
- an unused field Terra was asked for in every review.

## Kept, with evidence

The world model trunk and its losses; DINOv3; the planner for acting (the goal head is its one component with a measured benefit,
R358); own pay; Terra's reviews, checks and advice as labels; imitation of checked steps (R394, R397); screening (R411); the
practice engine at the agent's own frontier; the real-time frozen fleet (R424-R430).

## Before any long run (0 Codex)

- **O23-refit:** new vs old learner offline from the start network on O18-dense's play. Primary: far-travel P(still), and P(Z)
  airborne vs standing on never-imitated post-top moments.
- **O23-trace:** the long run's command with Terra off for 15 minutes. It checks the critical path, play-time values in the
  replay, and the save at the end.
- **O23-plan:** frozen planner vs uniform pick vs policy alone on the start network. Does search help today, and where does the
  stillness come from?

## The long run (needs the owner's go; Codex meter about 76%, about 12 h of dense Terra before Tue 11-10)

core-learn from the start network with its replay resumed, Terra at O18-dense's rate, the o8 saves (9 bodies already hold the
star), 8-10 h, checkpoints every 30 min.

Frozen reads, no LLM, real time:
- from power-on on new saves: post-top lives per body-h, P(pound | top), stars;
- from the o8 saves holding the star: the holders' highest point toward a new star, and new stars;
- a retention check: the share of grounds lives that reach the castle.

Judged on post-top lives and P(pound | top) against the start network. A doubling of the star rate cannot be shown in one night
(about 2,300 body-h per arm).

## Not solved here

- Search does not yet rank same-state alternatives. Search that matters needs action-contrastive training on same-state variants
  (practice gives them) and committed options or subgoals scored by paid outcomes.
- Terra calls do not yet fall by construction: checks are rate-capped and screening does not lower the rate (R411).
- The Frontier still carries dead pin and advice code: no caller after this change, kept only because its tests cover save/load.
- lab.py's stop wait (owner's decision).
- Teacher gaps found by the review skeptic. They matter mostly once a body holds a second star:
  - a taken star is named from the vote, not from what the body touched;
  - there is one rubric per star count, not per set of held stars;
  - if a review names a step before its check arrives, the step pays 0.3 instead of 3.0;
  - a star life is reviewed against the held count before the star;
  - a dropped clip keeps the event head's provisional pay.
- The long run must pass --screen 0.8 --audit 0.05 (screening by own evidence) as O18-dense did.
- For the owner: may a frozen read start from training saves that already hold a star (o8)? That is the only way to measure
  second-star skill frozen. The read boots from power-on, but the game's own save carries training's progress.
- A periodic ring save copies live arrays, so a resume after a crash can include a few torn rows. The final save is consistent.
- Play-time values change when play reloads weights every 30 s. That adds small jumps to the advantage (about 0.016 against a
  median deviation of 0.02).
