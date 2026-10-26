---
id: Q2
rung: B1
status: open
opened: 2026-10-25
closes_by: 2026-11-01 (opened 10-25, D015); C1's verdict by about 10-30
---

# Q2: from power-on, does the agent get further into the game as its own play accumulates?

Q2 skips B0 by the owner's decision (D014). Precise acts are read through the chunk head and the painting jump's success per
attempt.

**The question.** From power-on with the thinker off, does a learner that changes where the hands go and which chunk they execute,
paid only by level changes and deaths it senses itself, take the agent further into the game (castle, painting room, Bob-omb
Battlefield, beyond) than its frozen parent and a shuffled-outcome twin, on frozen checkpoints played in real time?

## Why this question first

- **The owner's intent** (D014): "the goal is to play the game and progress in the game and not learn jumping skills".
- **The core problem lies on his path.** Bodies in the painting room jump often (R030: 847 jumps from land there in the pilot's
  13.8 body-hours; the rate from power-on is measured in C0'-d). The jump's outcome is a fade within a second, sensed at
  0.98-1.00 (FAILED.md, W2).
- **Run before only with a route or the warp.** R001 and R003 raised castle entry (37/96 vs 6/96 shuffled) and castle-to-course
  conversion (63/64 vs 2/60) from own events, partly through the route brief and the drowning warp. Q2 runs that loop with a
  compliant parent, credit cut at death, and frozen real-time reads. A rise at the castle or course entry is a compliant
  replication, not new gameplay.
- **Scope.** Nothing pays progress inside a course. The chance that Q2 shows the agent past course entry is about 0.1; the star
  area needs a within-course own signal (Q3).

## The parent

- **f5_dyn's pointer is CI** (R034; FAILED.md, "Routes and walkthroughs"). hands.py loads `runs/motor/propose/head_final.pt`, distilled
  from 1,674 Sol answers. 1,147 were asked under drive.py's default objective "Behind Chain Chomp's Gate ..." (5ad5143); the other
  527 very likely too, since their harness's predecessor (`runs/motor/point/point.py:16`) hard-codes it. f5_dyn is a reference
  read only (R032 and R033 played this head). Its progress is mostly the drowning warp: castle 1 of 24
  bodies before the first death, 11 at any time, 10 of them after a drowning respawned them by the door (R032 and audit23
  re-scored).
- **f5's Dyn, foot and flow** took no telemetry labels (PROVENANCE 10-24), but Dyn's ancestor fit (`runs/motor/worth/reach.py`) used
  dv1-dv5 frames steered by that prompt, cut at reader_v8 deaths. Dyn stays: the owner accepted such frames as own experience (D016).
- **The parent** keeps f5's Dyn, foot, flow and planner. Its goals come from **f5_sol** (D016: a pointer re-distilled from Sol's
  answers to the current brief, with no objective line) if it passes C0'-c; otherwise from **f5_free**, uniform goals (10-16:
  castle 11 of 30, BoB 0 of 30). Base reads never choose it. hands.py takes its goal source explicitly, and the head_final.pt
  default goes (a bug fix). The parent is one checkpoint holding all it loads, registered in
  `lab/baselines.json`; traces print each loaded file's sha256.

## The learning signal (self-sensed; telemetry never trains, selects, stops or sets a constant)

- **Fade:** at least 3 dark ticks at 10 Hz (`Hud.read`'s luminance test, below 24 or above 250).
- **Arrival:** a fade, then game view, with no lives drop in a window measured on the agent's own film. It pays once per life for
  each arrival scene the agent tells apart by its frozen features (one constant, fixed from its own arrivals); the scene where the
  life began counts as visited. Pause exits cannot occur (the chunks never press START).
- **Death:** a fade, then a lives drop. Credit stops there, so the drowning warp pays nothing.
- **Star:** a rise in the counter the schema marks `objective` pays as one arrival, once C0'-b shows no false rises. Code reads
  schema roles; lives becomes the loss counter.
- **Not used:** coins, the health band, stored r/rsrc/DIED columns, ledger.py PARAMS, VERIFY and Hud.died constants, thinker
  goals, and anything naming a place, object or star.
- **The lives digit** comes from a fresh head (D016), trained on own frames labelled by Sol (not Qwen, R027) and scored once in
  C0'-b. reader_v8 (fit partly on frames from 121 hand-made save files) never pays the learner; its stored count column serves
  only C0'-b's first scoring of the fade rules.

## The learner

The card names the update and what differs from R003, R021 and the selectors that never left their prior (RL-team R1, VRL r1 and
run2).
- **Goal head.** It picks the hands' next goal (300 screen cells or 4 edges) on the pointer's schedule, skipping dark frames.
  - Score: the parent's log-probabilities plus beta·Q(last 3 frames' tokens, goal), through the parent's group rule (on screen if
    the cells hold more softmax mass than the edges, then the argmax inside that group).
  - Q starts fresh with a zero output layer and no `runs/motor/propose/` weights, so the trace shows choices equal to the
    parent's while Q is zero. Ties go to the parent's argmax (random for f5_free).
  - beta lets a Q gap of 0.5 outweigh the median log-prior gap between the parent's 1st and 5th goals.
  - In training, 10% of decisions are drawn from the parent's 16 best goals (all 304 for f5_free), with propensity logged. Reads
    use epsilon 0.
- **Target:** SARSA over a life's decisions, as in critic v2 (R003): Q(s_k, g_k) <- A_k + gamma^dt_k Q(s_k+1, g_k+1).
  - A_k is the arrival pay between decisions.
  - The target is 0 after a death; the decision before a game restart is not trained.
  - gamma's time constant is the parent's median castle-to-frontier gap (f5_dyn: 117 s, range 59-570 s; R032 and audit23).
- **Chunk head:** land.py's head on Dyn's imagined chunks, fresh, its weight fixed on the card. A chunk is paid when a paid arrival
  begins within its 2-s horizon.
- **Frozen:** Dyn, foot and flow (R014). Weights and replay persist. Training is lock-step only, so the real-time ack defect does
  not apply. Arms stop only for an instrument, a breach or spend.

## Arms

- **learn** starts from the parent; **frozen** is the parent.
- **control**, the shuffled twin, runs the same updates. Each decision's (pay, death before next) pair, and each chunk's pay, comes
  from a random decision or chunk of the same arm in its last 30 game-minutes. The twin bootstraps where the borrowed pair has no
  death.
- **References** (protocol 7): f5_dyn (R032 and audit23 re-scored) and jepa_v2 (16 bodies).
- **Thinker off** for the primary: `--point 0 --judge none --sol-audit 0`, no notebook, and 0 Codex calls in the trace.
- **Thinker on** for the parent and the last checkpoint, 16 bodies each. Sol's point enters at the parent's best score, and Q
  re-ranks it against the parent's next 8 goals. The hands never wait for Sol (last goal or random chunks); latency is reported.

## The primary and the evaluator (fixed before any arm runs; telemetry for evaluation only)

- **Reads:** frozen, from power-on, 20 min per body, on the real-time fleet with latency (H5). Every arm and C0'-d use one list of
  new seeds and one save file.
- **The ladder** is the owner's D014 milestones, as drive.py's Route stages: castle (2), painting-room area (3), BoB (4), the
  Chomp's lawn (5).
  - A death is health below 0x100 with a nonzero action.
  - The stages never reach the agent as goal, reward, label, threshold, restart rule, curriculum or checkpoint choice.
- **Primary:** the share of bodies that reach the frontier, the deepest stage the parent reaches in 15-40% of its C0'-d reads.
  - If the parent reaches the frontier before its first death in at least 15% of reads, only arrivals before the first death
    count.
  - Otherwise any arrival counts, and a pass also needs learn's per-life rate above frozen's in power-on lives and in respawn
    lives separately (point estimates).
  - If no stage is in the band, the primary is the time to the deepest stage reached in over 40% of reads (20 min if never; a
    one-sided rank test).
- **Sizing:** the larger of the launcher's 20-event floor and joint power 0.8 at 2x against both controls (one-sided Fisher,
  simulated). That is 67 bodies per arm at a base of 0.30, 80 at 0.25, 100 at 0.20 and 135 at 0.15; below that, 3x.
- **Test:** the 600-h checkpoint must beat each control (Fisher, p < 0.05). Its deaths per minute alive before each body's first
  frontier arrival must not be up against frozen: the CI90 of the ratio may not lie wholly above 1.
- **B1** also needs distinct arrival kinds per life, by the agent's frozen sense, to rise against both controls. Otherwise the
  result is a gameplay gain, not B1.
- **Reported beside:** stages before the first death and the time to each; per-life rates by how the life began; distinct levels
  and deaths per minute by level; course minutes and the deepest course zone; painting-jump attempts per body-hour and success per
  attempt (BoB within 3 s); the share of goals changed; retention against frozen (goal arrivals per minute, jumps per hour);
  body-hours to the first checkpoint above both controls; a looked-at sheet of 12 frontier lives and 12 deaths.

## Steps (each a card; R030-R033 carry over)

**C0'. Instruments** (at most 2 fleet-hours each).
- **a.** `scripts/ladder.py` scores R032 and audit23 into the f5_dyn reference row, giving per-stage rates per body and per life,
  shares before the first death, gaps, and the design effect.
- **b.** The sense rules are declared in the card before any telemetry is opened. They are then scored once on CPU, on the stored
  count column (dark = all -1, lives in column 2) of R032, the pilot's clean store and run40-46; the Q1-C2a-trace stores are not
  used.
  - Report precision and recall; deaths paid as arrivals, with a 12-death sheet; which transitions fade (the lobby-to-painting-room
    door included); the scene rule's leak and miss; false star rises.
  - If the leak is above 0.25, at most 2 arrivals pay per life.
  - A failed rule is revised from the sheet and rescored once on fresh play, never iterated against telemetry.
  - Pre-check (73 body-h): 635/635 level changes fade; a lives drop follows 40/40 deaths and 0/607 other fades.
  - The fresh lives head (D016): Sol labels the lives digit on own frames from stores split by body, at most 1% of the weekly
    meter. Report its accuracy on held-out bodies and rescore the death rule with it before C1.
- **c.** f5_sol. Restore 5ad5143's `review.Pointer` as a hands.py goal source; it is also the thinker-on path.
  - The prompt has no objective line and asks for "progress toward the brief's objective"; review.BODY is not used.
  - The D008 brief is finished first and frozen by hash.
  - Sol is the only goal source: 16 bodies for about 60 min, about 1,700 answers. Stop if s2_weekly rises 2 points.
  - Tracked distillation scripts write only under `runs/lab/<card>/`; `runs/motor/propose/*` stays untouched.
  - Pass: it beats a shuffled-label head and the mean heatmap on held-out agreement.
  - Report the share of Sol's targets that name a course, a star or its object.
- **d.** Base reads of f5_sol and f5_free (32 bodies x 20 min each) set the frontier, the primary's form, the size and gamma.
- **e.** A `restart_every` flag in fleet.py relaunches each game every 30 game-minutes and keeps the save (a game restart, H4). The
  interval is hand-set and the same in both arms.
  - Measure body-hours per wall-hour (R033: 43).
  - Measure H5 at 16 bodies in one and in two real-time processes; only 12 have been measured (R032: p99 64 ms, fleet counter
    95 ms). If 16 fails, reads use 12 per process.
- **f.** The trace follows one goal decision end to end: tokens, goal, chunk, pads, fade, lives window, pay, stored row, target,
  update, changed choice. It lists the columns the update reads and shows `Route.oracle` is None.

**C1. Learning, then frozen reads.** learn and control train side by side in lock-step, 16 bodies each. Checkpoints fall at 25, 75,
200 and 600 game body-hours; 600 is about 14 wall-hours.
- **Reads** follow training: 600 h, control and frozen at C0'-d's size; the other checkpoints, jepa_v2 and thinker-on at 16 bodies.
  They take 4-6 h on two real-time processes.
- **First window** (with protocol 4): Q varies across a state's goals; at least 5% of decisions change the parent's goal; a
  changed goal changes the planner's pick from the same pool; the chunk head changes some picks; control's rates beside.
- **At 75 h:** on held-out bodies' exploratory decisions, Q's within-state rank of the drawn goal predicts arrival (AUC, with its
  positive count) better than the twin's.

**C2. Only at a stall** (diagnostic: oracle, D004/D007).
- The same learner, from the same parent, is also paid by new 500-u telemetry cells per life. The lawn stays withheld.
- Its weights, replay, pay rule and grid stay in its own directory. They never become a parent, initialisation, baseline, label or
  threshold, and it passes no rung.
- learn and control run with `--oracle off`.

## Readings

- **Up against both controls, pre-frontier deaths not up, retention kept:** the loop closes on self-sensed progress. At a castle
  or course-entry frontier it is recorded as a compliant replication of R003. The first stage that did not rise sets Q3; B2 (the
  stake) is read once lives reach the lawn.
- **Painting-jump success per attempt up:** a precise act was learned from its own outcome. Attempts up, success flat: goal credit
  only.
- **Up against frozen only:** goal re-ranking, not credit.
- **Flat, instruments passing:** under about 100 frontier arrivals in training (telemetry count) is UP (supply). Otherwise C2
  runs: oracle up, the own signal is too sparse (next, a within-level sense, R020); oracle flat, the learner or credit is the block.
- **Ladder flat, distinct arrivals up:** progress off the ladder, not a null.
- **Pre-frontier deaths up:** a death is paid as an arrival; BR after the film. **Gain only with the thinker on:** scaffolding.
  **Failed instrument:** BR.

## Forecast (author's judgement)

- P(pass) = 0.3 at a castle frontier, 0.2 at a BoB frontier. For: goal and chunk are explicit choices, and R001 and R003 learned
  door and course conversion from own events. Against: no learner here changed frozen play from events this sparse without a
  route or the warp; selectors over the hands never left their prior (RL-team R1; VRL r1, KL 0.0002); heads learned the scene,
  not the choice; castle to BoB takes 59-570 s with no own event between; R021 and R016 were nulls; forecasts at the objective
  were optimistic (R028).
- P(stall at or before course entry | rise) = 0.7.

## Budget and rules for this window

- **Time and Codex.** C0' takes about 3 days and 6-8 fleet-hours, C1 about 1.5 days, and C2 1 day if needed. Codex is at most
  2% in C0'-c, 1% for the lives labels, 0% with the thinker off, and its share for the thinker-on reads is set on their card.
- **The stake is withheld.** It is never a goal, label or practice site; lawn arrivals and stake landings are reported.
- **Nothing outside Q2 launches** apart from its instruments, bug fixes and owner requests that leave it unchanged. Ideas go to
  `lab/ideas.md`; a change of direction gets pushback, then queue or override.
- **Opened** by the owner on 10-25 (D015), with his answers in D016. The clean parent replaces f5_dyn as D013's frozen arm. Until
  C1's verdict the deliverable is a classified answer with numbers, not a star. No within-course signal enters before Q3 (D016).
