# Next session brief (written 10-30 02:45 at the owner's request): make the system keep improving

**Goal (unchanged, AGENTS.md):** one general agent that learns any video game from screen, pad and a text brief, from its own
experience, learns new skills efficiently, and in the end surpasses humans. SM64 is the test bed. Intelligence = speed of learning.

**This session's job:** upgrade the system so its learning curve keeps rising instead of flattening (R226), without regressing what
works and without making it brittle. Owner decisions (D032): (1) yes to the judge ceiling test on lobby vs painting room with about
30 s of history; (2) a death costs something even before any progress; (3) no long or continuation run until the upgraded system
shows it keeps improving - a curve that flattens like R226's is not acceptable.

## Where things stand (read docs/STATE.md, then this)

- **What works (keep it):** R177's learner restored (R220); Terra judges progress from the agent's own frames with three frames per
  moment, the brief, the star name and a generic HUD sentence (R221 hub 0.92, in-course 0.89, equality 0.965, order 0.95; R222
  replication; R224 HUD sentence). A 128-unit progress sense on the world model's state learns Terra's pair answers
  (Bradley-Terry with ties); reward = its smoothed change, paid in steps of 0.5; ratio 16; bootstrap pairs chosen without telemetry
  (random, rare, top-of-sense); live re-judging of the moments paid most beside random own moments; a launch gate on the sense
  (course above painting room >= 0.80 on the capture's own moments). Code: couch/agent/judge.py, couch/agent/squirrel.py (ps head,
  Judged), scripts/squirrel.py (Progress, Thinker), scripts/judge_boot.py, scripts/terra_pairs.py, scripts/progress_sheet.py.
- **R226 (the first controlled learning of a new skill):** the painting jump. Frozen course entries before a first death rose to 12
  and 8 of 48 (control 1 of 192, R177 5 of 192); training entries per painting-room visit 16.6 vs 0.6 percent. Start point for
  everything below: runs/lab/Q3-onelearner/20261030-002356/learn/learner.pt (+ learner_replay.npz, judged/).
- **Why it flattened (R227, measure before believing):** the learner improved exactly the step the reward paid (the jump, about 5
  -> 40 percent of painting-room visits) and nothing else. Painting-room arrivals stayed about 30 per 6000-tick block from start to
  end: the sense ranks the painting room above the lobby only 0.67 (Terra itself 23/34, 24/34). Early deaths cost nothing (forfeit
  of positive progress only; deaths 29 of 192 vs R177's 7). Probably also: no gradient inside the course - live judging compares
  overpaid moments with random ones, so it corrects overpaying but never discovers steps the sense does not pay (lobby -> painting,
  further along inside the course). Hypothesis, not yet measured.

## The principle for this session

The reward must keep reaching just ahead of the agent. A learner improves what is paid; the curve flattens where the paid signal
ends. So the upgrade is the loop that extends the paid signal to the agent's current frontier - general, telemetry-free, the same
for every game - not a new add-on beside the learner and not SM64 knowledge from us.

## Work, in order (each step's test passes before the next starts)

1. **Diagnose R226 from its own logs, no new run (about 30 min, evaluation only).** With the final learn sense and the evaluator's
   telemetry: (a) paid progress per life by deepest zone in the last 30 minutes; (b) the sense along lives that walk lobby ->
   painting room -> course (is each step paid?); (c) the sense on the replication's in-course pairs (summit distance) and lobby vs
   painting-room pairs; (d) the critic's value by zone; (e) action entropy and press rates over the run. Write which steps are
   unpaid. If the diagnosis contradicts the hypothesis above, stop and report before building.
2. **Judge ceiling test with longer history (D032 item 1, card kind offline, bars fixed before any call).** Each moment shown as
   about 30 s of its own life (for example frames at -30, -20, -10, -2, -1, 0 s, the moment framed), same prompt otherwise. Pairs from
   the capture (runs/lab/Q3-capture/20261029-212652, telemetry picks the test pairs only): lobby vs painting room, in-course with gap
   >= 3000, hub, same-progress, both orders. Bars: lobby < painting room >= 0.85; in-course >= 0.85; hub >= 0.90; false preference
   <= 0.20; order >= 0.90. Look at 24 answers first. If lobby vs painting fails, stop and report - do not build around the judge.
3. **A death costs something before any progress (D032 item 2).** Death write = -(max(life progress, 0) + c), c fixed on the card
   (start with 1.0 sense unit, about half the grounds -> castle step); plumbing test that the return is cut and the cost lands at the
   sensed death row; report deaths per read. General signal (own sensed death), no game knowledge.
4. **Frontier probes in the live judge (the upgrade that should stop the flattening).** Besides the moments paid most (which catch
   overpaid states), each round judges pairs from the agent's own recent lives where it travelled for 20-60 s while its paid progress
   stayed flat: the start of the stretch vs its end, with the longer history. These find unpaid steps wherever the agent now is
   (lobby -> painting room, further inside the course, later the post). Telemetry-free, game-agnostic; plumbing test on fake frames,
   then a looked-at sheet of real probes; the evaluator checks afterwards which probes were true steps.
5. **Show it keeps improving before any long run (D032 item 3).** A 60-minute learning card resuming R226's learn arm and its control
   with steps 2-4: pre-registered criterion that the frontier keeps moving - training-time rates of the latest paid step still rising
   in the last third (block slope > 0 with a bootstrap interval), painting-room arrivals per block rising, and course depth (closest
   approach to the Chain Chomp's post, distance along the course) improving - with frozen reads not falling below R226's last reads.
   Only if that passes: the long run toward the Step 2 bar (48 of 192 course entries), then Step 3 (the post).

## Rules against regression and brittleness (from tonight's record)

- One learner, one reward. A change replaces a part or fixes a measured defect; never a new part beside the learner.
- Do not change the habit learner (R177's) unless step 1 or a later measurement shows it is the bottleneck; R226 showed it learns a
  paid step (the jump: about 5 -> 40 percent of painting-room visits, mostly between minutes 55 and 75 of the run).
- Resume from R226's weights; every run reports its frozen course rate against R226's last reads (a regression guard).
- Every new component: a ceiling test on recorded own play (bars fixed first) or a plumbing test that fails on the known bug class,
  then a trace on real game frames before launch (R223 found an idle learner and a jitter reward this way), then the first window at
  10 minutes with a looked-at sheet. Gates you set are kept even when inconvenient (R225).
- No telemetry in any selection, label, reward or threshold (H1); no game-specific code - the prompt stays generic, the brief is the
  only game text (H6); no toy tests (D030).
- Frozen reads decide; training numbers are diagnostics. Nulls first, numbers with R ids. Codex at most 80 percent (D031; 32 now).
- Traps: the charter guard blocks Bash text naming torch.optim or .backward (edit with the Edit tool, run ruff as ~/venvs/gpu/bin/ruff);
  YAML card values must not contain ": "; recording a second verdict on a card settles its forecast twice - record without the card.
