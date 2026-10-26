# Proposal: a foothold critic that learns how to move from its own attempts

2026-10-26. This is a proposal only; nothing has been built or launched. C1 is stopped and recorded (D018, R049 UP).

## 1. The answer

**The learner.** A *foothold critic* learns from the agent's own randomly forced 2-s pad chunks. It learns which pads put Mario's
feet on a given surface point 1-4 s later: the stick, A, B and Z, and their timing. The existing planner adds the critic's score
to its cost for every goal it pursues.

**What changes in how Mario moves.** The learner changes which pads run each second. That includes the jumps and water exits that
the walk-only Dyn cannot tell apart. Every forced chunk becomes a labelled outcome, about 540 per body-hour; C1 had 1.6 (R049).

**What the first verdict reads.** Frozen success at "go back to where your foot stood 2-4 s ago", at 6, 18, 54 and 162 body-hours,
against the frozen parent and a pad-shuffled twin. Water and ledge obstacles are a sized secondary, and the ladder is a guard.

**When, and the odds.** The verdict comes about 2 days after you agree. The odds:
- 0.4 that the offline pre-check passes;
- 0.15 that the primary rises above both controls;
- at most 0.05 that the agent visibly gets further into the game (BoB).

## 2. Why this, from the evidence

**Internal lessons it answers:**
- **Sparse pay does not move behaviour.** C1 changed goals 1.6% vs the twin's 1.2% (R049). Nothing here changed play from under
  about one signal per body-hour (REPORT §3c c2). Hindsight labels every forced chunk instead.
- **Logged heads learn the scene.** C1's chunk head: 0.970 vs 0.530 (R049). FAILED "The rule these entries teach (10-17)" and
  "Leaky world-model gate" (60-69% vs 49-51% on clean forced tests) say the same. The critic trains only on uniform forced chunks,
  contrasted with 63 draws from the same state.
- **Per-tick credit fails; held units learn.** Per tick: Spearman 0.02-0.04 (A9), 0.2-3.8% (R017). Held: castle 37/96 vs 6/96
  (R001), 63/64 vs 2/60 (R003). The credited unit is the chunk that ran, and reads commit too; today planned sticks change on 56%
  of ticks.
- **The decisive act lies outside Dyn.** A's effect in Dyn is 7.5-18 px against a true rise of 51-56 (R008). Better prediction
  gave no better play (R016). The critic sees the raw pads, its labels follow the foot through air and water, and it is gated
  against Dyn's own ranking. FAILED "Timing a jump with today's Dyn" asked for forced variation, labels to k = 40 and no "one
  averaged prediction for a two-way outcome"; all three are here.
- **Hindsight on undirected play learned momentum** (GCSL 0.064 nats; time-to-goal Spearman 0.00-0.04). This critic uses
  experiment data only.
- **Other failures guarded:** camera farming (R019), because goals are surface points, never views; imagined rare events and the
  model exploit (D2), because it trains on real chunks only; the drowning warp (R003), because no positive crosses a death;
  forgetting (R014), because Dyn is frozen; the credit off-by-one (R018), with shift tests.

**Materially different.** Dyn regresses one dry-ground point. x1K's scorer K was gated on telemetry (6.09% vs 5.35% per airborne,
CI crosses 0; D7, C084). cf2's landing head predicted from logged rows (-0.04 nats). The critic ranks chunks against same-state
alternatives from a known proposal, on own-sensed labels. `scripts/lab.py prior contrastive` gives 0 entries; `prior hindsight
chunk` (5) and `prior forced` (15) are covered above.

**External results:**
- HER made sparse goal tasks learnable by relabelling.
- LEXA's own-replay achiever reached Kitchen 37.5 against at most 0.23 for GCSL and DIAYN.
- Contrastive RL improves 2-50x with depth (Humanoid 12.6 → 649; NeurIPS 2025), so it scales once the signal is dense.
- Visual foresight and TD-MPC2 pair a self-supervised planning model with a learned value, the split used here.
- Burda et al. 2018 (the noisy TV) argues for positions over appearance. Riemer et al. 2025 (sequential acting fails at 1M or more
  parameters in real time) argues for reusing the planner's states.

**Why not the others:**
- **World-model heads (W)** largely re-run scorer K. Their BoB-per-painting-jump primary starts at 0.0009 (5/5,710) or 0.0087
  (6/691, f5_free), with about one forced painting positive in 200 h. Their event heads survive here as optional outputs.
- **The option critic (MF)** hand-picks SM64 inputs ("Z at 0 then A at 1" is the backflip; H6). It is paid at C1's 1.6 per
  body-hour, and would see 30-50 BoB entries in 600 h against its own bar of 100.

## 3. Mechanism and update

**Executor.** It is the same for learn, the parent and the twin. Each body decides once per second, staggered across bodies.
- The planner draws its usual 256 chunks from the generic `Chunks` generator (`couch/agent/motor.py`).
- Dyn rolls them out unchanged.
- The cost is Dyn's pixel cost minus w times the critic. The best chunk's first 10 ticks run without replanning.
- In training only, a planned 30% of body time runs uniform 20-tick draws, with their propensity logged. The card fixes that share
  after the trace measures its cost in own-sensed deaths.

**Goals.** A goal is a pixel in the current frame plus the 3x3 patch of frozen tokens around it.
- The pointer's goals are already of this kind.
- A return command's goal is where the agent's own foot stood L s ago, carried forward by Flow as `hands.py` carries every goal.
- A command is issued only when the foot head said "standing" then, the point is on screen, and it is more than 40 px from the
  foot. Telemetry never decides eligibility.

**The critic.** f = φ(s, c)ᵀψ(g), about 0.3-0.5M parameters.
- φ reads Dyn's pooled per-candidate GRU features (`land.pooled`, which reuses `dyn.last`) and the chunk's 20 raw pads.
- ψ reads the goal patch and its offset from the foot.

**The update:**
- **Positives.** For each forced chunk, the positives are the points where the foot head says the foot stands again 10-40 ticks
  later. They are carried back to the chunk's first frame by Flow (`motor.Labels`, extended past 20 ticks). Rows are cut at any
  fade or own-sensed death (R041's lives head, `climb.Sense`). Rows whose point was not visible are dropped, and the share is
  reported.
- **Loss.** InfoNCE: the executed chunk against 63 fresh draws at the same state. Under a uniform proposal the logit estimates
  log p(g | s, c) / p(g | s).
- **Weight.** w is fit, not hand-set: the logistic weight that best predicts the executed chunk on training bodies' forced rows,
  refit at each checkpoint.
- **Replay.** All own forced rows, at a fixed ratio (R042).
- **Event heads.** W's arrival and death heads, over 35 ticks, are optional outputs on φ, used only if gate (e) passes.
- **Stores.** Only those where R041's lives head ran live: C0d-sol, C0f-trace, C1-trace and C1 learn/control, about 142 h. The
  740-h clean list is excluded, because its lives come from reader_v8 and part of it was steered by the objective (R034).
- **Twin.** The same updates, with each executed chunk swapped for another draw at the same state, using the learner's w.

**Reuses** motor.py (Planner, Chunks, Dyn, Labels), land.py (Head, pooled, the `i % 4 == 3` hold-out), climb.py (Sense, replay,
checkpoints, restarts, twin plumbing), hands.py (pipeline, Flow goals), `drive.py --learner-module` and `eval_goals.py --mode lag`.
New code, after you agree: the module, the 1-Hz commit, labels to 40 ticks, the command source and the success test.

## 4. The first experiment

**Pre-check** (offline, under 2 h, one 4090, no game). It runs on the 142 h of stores, using only rows that were one whole random
idle chunk (src 3), and scores held-out bodies. It prints positive counts first. Kill if:
- (a) the executed chunk's AUC against 63 draws at 1-3 s is below 0.65, or less than 0.10 above the pad-shuffled twin;
- (b) on rows that start not standing (own sense), the combined cost beats Dyn's cost alone by less than 0.05 AUC;
- (c) its rank correlation with Dyn's cost on flat goals is below 0.3 (FAILED, 10-22 amendment);
- (d) a one-decision shift fails to fall within 0.02 of the twin, or two seeds differ by more than half the margin.

Gate (e) only switches the event heads on. It needs their within-state percentile to beat the twin's by 0.10, with at least 50
forced positives. Computed here, C1 holds about 63 level changes and 25 deaths after random chunks, so expect the heads off.

**Trace and parent base read** (1.5 h). The trace follows one forced chunk end to end, from tokens to a changed pick. A must fire
on land, in the air and in water, and C-only picks are counted. The parent is registered (decision 3). No base R id exists yet.
The nearest figure is uncommanded recovery in the stratum, 0.12-0.19 (lagstrat.py).

**Training.**
- Learn and twin run in lock-step, 16 bodies each, thinker off.
- Goals come from the pointer, with return commands interleaved for about a third of body time. The same schedule runs in every
  read.
- Checkpoints fall at 6, 18, 54 and 162 body-h, about 4 wall-h at 46-48 body-h per wall-hour (R046, R048).

**Primary.** Frozen success per eligible return command, with L ∈ {2, 3, 4} s and a deadline of 2L, from power-on, in real time,
on new seeds. Telemetry scores success, for evaluation only: standing and not swimming, within 300 u and |Δy| ≤ 50 u, on the same
level, held 0.5 s.

**Secondary.** The obstacle stratum, defined after the fact by telemetry: commands that start in water with a dry target, or whose
target is at least 100 u higher. There are 14-16 of these per body-h.

**Guards.** Ladder shares per power-on life, whose CI90 must not lie wholly below the parent's (R045: castle 11/32, painting room
8/32); painting entries per jump, detect-only from 0.0009; flat arrivals per goal; deaths per body-h (2.0, R045); C-only picks.

**Arms.** Learn at 6, 18, 54 and 162 h; the frozen parent; the twin at 54 and 162 h; q2_parent_sol as a reference; thinker-on
reads of the parent and of learn at 162 h, 16 bodies each (D005). No thinker-written code.

**Sizing.** One-sided α 0.025 per comparison, power 0.8, design effect 1.7:

| Parent | Learner | Commands per arm |
|---|---|---|
| 0.10 | 0.15 | 1,166 |
| 0.20 | 0.30 | 498 |
| 0.30 | 0.40 | 605 |

- At 100 or more eligible commands per body-h (to be measured; 266-270 are scheduled), an arm needs at most 12 body-h: 36 bodies
  × 20 min.
- The parent, the twin and learn at 162 h get 48 body-h each, about 700 stratum commands, which can detect 0.20 → 0.30.
- In total, about 205 real-time body-h, 6.5 wall-h at 32 bodies (R047).

**H5.** Planning runs once per body-second. The critic is an MLP on states the planner already computes (the `land.Score`
pattern, R047). Each read reports capture-to-pad p99 against the 100-ms bar; it is now 57.9-73.8 ms.

**Falsifier.** At 162 h, learn is not above both the parent and the twin (Fisher p < 0.025 each), or there is no rise across
6 → 54 → 162 h, or the ladder guard fails, or flat arrivals fall by more than a third.

**Readings:**
- **Above both and rising:** movement learned from its own outcomes, a B1 candidate (the class "standing again on my own
  foothold" is own-sensed).
- **The stratum also up:** obstacles overcome.
- **Flat-only gains:** better walking.
- **Twin ≈ learn > parent:** commits helped, not credit (VN).
- **Pre-check passes, live null:** the information did not reach the choice (cf. R022).
- **Pre-check fails:** a sized forced-share experiment comes next.
- **Better swimmer, lower ladder:** the warp (R045), reported.

Each final arm gets a looked-at sheet of 12 successes and 12 failures.

## 5. Forecast, cost, timeline

**Forecast.** P(pre-check passes) = 0.4. P(primary SP | pass) = 0.35-0.4, so 0.15 overall. Obstacle stratum up: 0.07. BoB
visibly up: at most 0.05.

For: the executed chunk ranks at median 0.078 against its true future frame (P118); JEPA tells executed from shuffled chunks
at 0.843 at 1 s and 0.772 at 2 s (R010); randomised hop delay matters, 2-3% vs 10-17% (P091); P(dry) ranked forced water entries
at 51-70% (P089). Against: Dyn already ranks walking, so the margin must come from obstacle rows; the `way` head gave 0.04 nats
at 2-5 s; hindsight failed about 8 times; forecasts at the objective ran optimistic (R028; Brier 0.160).

**Cost.** About 37 GPU-hours: pre-check 2, trace and base read 3, training 12 (4 wall-h on 3 GPUs), reads 20. Codex is 0% with
the thinker off, and at most 2% of the weekly meter for the thinker-on reads.

**Timeline.** Your answers come first, and the QUESTION.md change is logged. The build takes a day: one builder, and one reviewer
who runs the integration path. Then the pre-check (2 h), trace (1.5 h), training (4 h) and reads (6.5 h). The verdict lands about
10-28/29, inside Q2's window (closes 11-01). A failed pre-check gives a same-day verdict.

## 6. What it means for Q2, and your decisions

Q2's learner re-ranked goals for a frozen controller, so it could not change movement (R049).

**Recommendation: amend Q2 in place.**
- Keep its senses, parent rules, ladder and reads.
- Replace its learner and its primary.
- Make the frontier share a guard.

This is the one rule change free now: none have been made since R049. Q3, the within-course signal, stays queued.

1. **Primary.** Return success, with obstacles as a sized secondary, instead of the frontier share. *Recommend yes.* Keeping the
   frontier primary means expecting UP: at 0.0009 per painting jump, 20 events need about 20,000 jumps, about 900 real-time
   body-h.
2. **Scope.** D014 says "not learn jumping skills" and D016 says "No within-course signal until Q3". Your 10-26 request names
   "overcoming obstacles". Does a general foothold-return skill fit? It trains on all own play, course frames included, and pays
   no progress. *Recommend yes, ruled in your words.*
3. **Parent.** Register q2_parent_sol's files plus the 1-Hz commit with w = 0, keep f5_sol goals, and read q2_parent_sol beside
   it. *Recommend f5_sol.* f5_free has 10x the painting success (6/691 vs 5/5,710), but it is unregistered, and the painting is
   not the primary.

## 7. Appendix: prior art and its lesson

| Prior art | Result (id) | Lesson |
|---|---|---|
| R001/R003: 1 Hz critics over held options | castle 37/96 vs 6/96; course 63/64 vs 2/60 | coherent units learn from frequent own events |
| A11: pick 16 pads, hold 8 | 240 → 34 ticks on a tel oracle | search over held options climbs a dense signal |
| A9 / R017: per-tick credit | Spearman 0.02-0.04; 0.2-3.8% action-dependent | never credit single 10 Hz pads |
| R018: credit off-by-one | 11.5 days unnoticed | shift test and injected-bug test |
| C1 (R049) | goals 1.6% vs 1.2%; chunk head 0.970 vs 0.530 | sparse pay over a frozen controller does not change movement |
| FAILED rule of 10-17; leaky gate | logged heads fail on forced rows; 60-69% vs 49-51% | train and gate on forced rows only |
| P089: P(dry) on forced rows | wettest quartile 51-70% | an outcome head ranks chunks when the outcome is frequent |
| P091: hop delay | 2-3% vs 10-17% | timing shows only on randomised rows |
| FAILED "Timing a jump"; cf2 landing head | error ratio 0.92-0.98; -0.04 nats | no averaged landing; labels to 40 ticks |
| D5/R008/R016: Dyn | 58% below twins; A-effect 7.5-18 vs 51-56 px; 7.11 → 5.35 px, no gain | the act lies outside the model; prediction is not control |
| D7/C084: CRL scorer K | 6.09% vs 5.35%, CI crosses 0; deaths 1.51x | more attempts are not better attempts |
| GCSL (8 tries); time-to-goal on Dyn | 0.064 nats; Spearman 0.00-0.04 | hindsight needs experiment data and same-state negatives |
| R006: quasimetric return | 42.0/37.8% vs 16.0/18.7 | return to own views works at short range; read it as a curve |
| D2: consequence model M | imagined 0.005 vs 2.5%; exploit in 300 steps | real chunks only; no gradient through the model |
| R019/R020: RND, temporal novelty | C_UP 54%; 1.8x coverage, undirected | goals by position, never by appearance |
| R014, A4: PPO on narrow pay | 12/16 → 0/16; course 56 → 42 | replay all data; retention guards |
| R003 warp; R015 harm only | 11/64 drowned on purpose; approaches 0.161 vs 0.347 | no positive across a death; no harm-only cost |
| HER (2017) | sparse goal tasks learnable | relabel by what was reached |
| LEXA (2021) | Kitchen 37.5 vs ≤ 0.23 (GCSL, DIAYN) | an achiever on own replay goals beats undirected baselines |
| Contrastive RL at depth (2025) | 2-50x with depth; Humanoid 12.6 → 649 | contrastive goal critics scale once the signal is dense |
| Visual foresight; TD-MPC2 | own-data model + MPC; Q + MPPI | the model plans, a learned value scores |
| DrQ-v2 | smooth decaying noise | coherent exploration, not dither |
| Burda et al. 2018 | the noisy TV traps curiosity | appearance targets get farmed |
| Riemer et al. 2025 | sequential acting fails at ≥ 1M params in real time | keep the acting path light (H5) |
| Dreamer, Director, LEXA, P2E | the event must occur in real play first | first successes come from forced real attempts |
