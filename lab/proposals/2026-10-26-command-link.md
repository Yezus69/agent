# D024: a command link between the thinker and a learning controller (revised after three reviews, 2026-10-26)

Design only; nothing built or run. Ids mark measured numbers; "derived" is arithmetic on them; "new count" is an exploratory
read-only count on existing files; the rest is to be measured. Telemetry serves only the evaluator and P0's scoring (H1).

## 1. The answer

1. Terra sends 2-4 short steps in its own words, each with a visible success test and a time limit; it re-plans about every 14 s,
   and a newer plan replaces the steps not yet run.
2. The controller is today's 10 Hz planner over 256 two-second chunks through frozen Dyn, plus a head that scores each chunk
   under the step's words (embedded once by frozen EmbeddingGemma 2); the head enters the choice only after a held-out gate, so
   the body starts as today's hands.
3. It learns from Terra's grade of each step with the moment it was done (`at`), Terra's hindsight line of what the body did, and
   its own senses, all trained only on forced random chunks so that a label speaks about the pads, not the place.
4. A 2-hour offline pre-check on stored play can kill hindsight and the grades before building; if it passes, C1 starts about
   10-31, the verdict on whether Terra's words steer better than swapped words lands about 11-02 and the painting-room verdict
   about 11-04, at Sol's price per call (Terra's is at most 4.6x that, R064).

**At first the words do not steer.** Until a gate opens they move the body only through hint buttons and a step-1 point, so C0
plays like C0-a. If no gate has opened by C1's middle checkpoint, the verdict is "the words do not yet steer".

## 2. The interface

**The plan** (JSON, one schema for every game):
- `grades`, one per step ended since the last answer: `grade` (done, partly, failed, unclear); `at` (first strip tile where
  `done_when` holds); `did` (≤ 12 words, act first, then outcome: "ran forward 2 s, jumped, landed on the higher floor"); `why`
  (≤ 8 words).
- `plan`, 2-4 steps: `kind` (1-3 of Terra's words); `do` (≤ 12 words, naming what the body can see and the outcome, not screen
  directions); `done_when` (what the screen or HUD will show); `within_s` (2-20; PLAY suggests the skill table's median);
  optional `hint`: buttons, plus a point on step 1 only.
- `note`. Examples use only the brief's control words and generic screen terms; C0 reports how often an example is copied.
- In reads flagged programs-on (D020) a step may be a `program` (player.program, ≤ 16 stick-and-button steps). It makes no rows;
  its done rate is reported apart (D005).

**Cadence and ends.**
- One call per body in flight; an ask every 14 s while a step runs, at once after a death, fade or restart. C0's card sets the gap
  from Terra's live latency so C1's 16 bodies are not slot-bound under Slots(4).
- A landed plan replaces unstarted steps and ends a running step from an older plan as `replaced`; step 1 of the newest plan runs
  to its end. A death, fade, cut or restart voids the queue; a queued step whose ask frame is over 20 s old is void.
- The step-1 point is a prior only, dropped after 6 s (C0-a: the situation had changed after 12% of asks by 3 s and 25% by 8 s,
  stale.py; R063: 3 of 24 on target at 7.5-10.4 s). C0 sets the final age from done rate by age.
- A step ends at its limit, an own-sensed death, fade, cut or restart, `replaced`, or a certified judge's done (§4b). With no
  step the body follows the f5_sol reflex (R043) and never waits. C0 reports calls per body-h, time without a step (the couch
  waited 65%, A37) and done rate by step age.

**What Terra sees back:** frames 15/10/5/0 s old; one numbered sheet per ended step (≤ 3) of its 72x96 store thumbnails at 2 Hz;
per step its `do`, seconds run, how it ended, and lives and coins from the screen HUD reader (never `telem/`); the skill table
(§5). Never the judge's score.

## 3. The controller

**Kept:** DINOv3 tokens, frozen Dyn f5 and its random-shooting pool, forced starts with logged candidates and propensities,
held-out bodies (i % 4 == 3), `gate()`'s bootstrap, MARKS, the update thread.

**The head:** logit = V(h0, c) + A(z ⊕ p, c).
- z: Dyn's pooled imagined features per candidate (768-d). p: a ~50-d pad summary (per 0.5 s, stick sector and buttons), since
  Dyn underpredicts the jump 3-7x (R008) and R052's critic ignored A; P0 checks chunk class decodes better from z ⊕ p than z.
- c: the step's `do` by EmbeddingGemma 2's frozen text side (270M, 256-d; not trained on gameplay, H2; loader restored from
  e0fca3f). Encoded on CPU in the Thinker's worker once per answer, never on the loop thread or its CUDA stream; a step whose
  vector is not ready runs the reflex.
- V is fitted on all rows; A only on forced rows, propensity-weighted. The planner and the gate read A only.

**The choice:** argmin of d − w·A, where d is the f5 hands' cost (Dyn foot distance to a live step-1 point, else to the f5_sol
reflex goal). At w = 0 with the proposal half closed, this is exactly today's hands.

**The gate (w > 0)**, one rule in both arms at fixed marks, on held-out forced rows in decisive windows (§4), each with CI90 by
step cluster above 0: AUC 0.05 above d and 0.10 above the pad-swapped twin head (two.py's gate); and the executed chunk's rank
AUC under the true c minus under a c swapped within the same `where` group (Ledger Jaccard ≥ 0.6) at least 0.05. w is calibrated
on logits and capped (R060's spread rule gave w ≈ 1e6).

**The proposal half of the pool** takes stick and button rates from a small head on (h0, c), trained by hindsight on forced
starts only. It enters when its held-out log-likelihood beats both the same head with `did` shuffled within `where` and momentum
(the previous chunk) by ≥ 0.05 nats per chunk, CI90 by body cluster above 0. Every button keeps at least the default pool's press
rate; until then the hint buttons bias that half, as today.

**H5.** Per tick: A over 256 candidates × 8 bodies, the proposal head, and J on two token grids per body, a few ms (estimate;
capture-to-pad p99 is ≤ 52.3 ms today, R062). C0-b measures p99 with all heads on and a fake S2 planning every 1 s per body,
including ticks within 1 s of a landing; the bar stays p99 under 100 ms, ≤ 1% of boundaries held.

**Deleted:** target carry and placement, the feet-on-point rule, edges, the parked re-find. Labels come only from Terra and own
senses (H1); retries only by walking back or natural respawn (H4); nothing in the schema, PLAY or REFLECT names a game's
contents (H6).

## 4. Learning signals and the update

**Credit is placed in time.** A step's decisive window is the 2.2 s before `at`, before an own-sensed end or before a certified
judge's end; only forced starts there are gate rows. A done step with no time trains at 1/n and is never a gate row. (In C0-a
only 14 of Sol's 326 yes-graded stretches held an own arrival, localize.py.)

**Exploration.** eps 0.5 on a step of a kind this body failed in its last 2 steps, 0.1 elsewhere, 0 in reads. Until the gate
opens, 1 training step in 4 runs default-pool forced chunks throughout, graded and described like any step (Terra is not told):
experiment data for hindsight and the base done rate per kind. The skill table counts commanded steps only.

**(a) Hindsight.** Terra writes `did` for each ended step from its strip, inside the next answer (no extra call). Each forced start
in the step is a row; the loss is −log softmax, over that tick's logged candidates, of A(z_k ⊕ p_k, embed(did)) at the executed
k. State and words are fixed and only the action varies, so the scene cannot answer it (FAILED.md 10-17 rule; R049's 0.970,
"likely the scene before a door"). No row from a step ending in an own death; rows dropped where the grade is failed and
cos(did, do) > 0.8 (counted). Planner picks never train A: at w = 0 they are the reflex's habits (GCSL). Rate: about 230 forced
starts with a `did` per body-h (R065's 289 × 0.8 in steps, derived) plus the forced steps'.

**(b) Grades.** Forced starts in the decisive window are rows under embed(do): 1 if done, 0 if failed or dead; partly and unclear
drop. Exploratory basis: Sol's `worked` on 503 water-exit decisions had precision 0.78, recall 0.79 at base 0.12, but only 10 of
its 138 yeses on tries were own successes or arrivals.
- **Judge J**(tokens at step start, tokens now, embed(done_when)) → P(done), BCE on grades: frames from `at` on positive, earlier
  frames and failed ends negative. It scores every tick (logged) and never labels.
- J may end steps of a kind (Ledger cluster) only after ≥ 20 held-out positives at precision ≥ 0.8 and recall ≥ 0.5 against
  held-out Terra grades and own senses; the switch reads nothing else. An evaluator-scored 12 + 12 sheet of its first mid-step
  fires is a human check, recorded as a result row before the card that turns J on.

**(c) Own senses.** climb.Sense with the one-life hunk from the parked patch (offline 40 of 40 kept, 0 false); C0 rescores the
death sheet against R063's 10% bar before any death labels a row. C0-a: arrivals 13.5, deaths 3.75 per body-h (derived). The HUD
reader gives lives and coins; a fade or counter never pays by itself.
- **Survival** under a learned null command c0: every forced start, commanded or reflex, is 0 if an own death follows within
  2.2 s, else 1; the reflex's cost becomes d − w·A(c0) behind the same gate. 25 of C0-a's 46 own deaths came in reflex (R062).
  Supply ≈ 3.75 × 0.18 ≈ 0.7 decisive rows per body-h (derived): not expected to open in C1.

**Losses.** Head: BCE(V + A, y) on grade and survival rows (A on forced rows only, V on all) plus the hindsight softmax.
Proposal: cross-entropy of the executed forced chunk's pad summary given (h0, embed(did)). J: BCE on graded frames.

**The twin is yoked** to learn at every mark: learn's w (rescaled to its own head's spread by the same rule), learn's proposal
switch and learn's certified judges. Only its head and proposal labels are shuffled (grade, `did` and survival from a random step
of the same arm in its last 30 game-minutes); chunk, command and its thinker's reports stay true. It controls for a learned term
at weight w changing play by itself. This changes QUESTION.md's arms, inside the one D024 rewrite.

**Supply against the gate's need.**
- Need: about 140 held-out decisive positives (R052's CI90 half-width 0.058 at 103 clusters, scaled to a 0.05 gain; derived),
  about 12 decisive forced positives per body-h over C1's 48 body-h per arm.
- Supply = steps per body-h (0.8 × 3,600 / mean step s) × (done rate × 0.18 + forced-step share × forced-step done rate); 0.18 is
  P(a forced start in a 2.2-s window) at R065's 289 per body-h.
- Illustration, not a projection: 8-s steps, done 0.15, forced-step done 0.05 give about 12. C0 measures each factor; short of the
  need within the cap, C1 does not launch (UP), as QUESTION.md says.
- Free on C1's rows: heads trained on grades only and on hindsight only, scored on held-out forced rows.

**Against the closest failures** (protocol 6):

| Prior | What broke | What differs | Not different |
|---|---|---|---|
| n2-n6 (A34) | did-imitation of undirected play; other-scene negatives; 21% vs 27% rotated | forced starts, same-tick negatives; swap gate within `where`; `at`; yoked twin | the four ingredients |
| VRL r1/run2 (A40) | one-pixel candidates; credit over ~12 windows; 40% vague | words in score and pool; 2.2 s placed by `at`; visible `done_when` | hard-spot exposure |
| GCSL family | undirected data; momentum 96% of the label | forced data only; momentum a declared baseline | commanded chunks are habits (train V only) |
| COUCH (A11) | wrong teacher; BC drove P(A) to 0.0067 | own forced chunks only, gated, button floors; grades certified | the teacher can be wrong |
| Fusion (A15) | false verifiers paid | thinker verifiers certified per kind before ending anything; J never labels | otherwise nothing |
| n1 (A33) | navigation from being told; credit defect | no thinker pads; timed forced windows (R018 fixed credit(), unused here) | — |

## 5. The thinker's model of the body

- **Skill table**, computed by code (a Ledger extension) and shown in every prompt; REFLECT cannot rewrite it (route v2's rewrite
  deleted two working waypoints, FAILED.md). Rows: Terra's `kind`s merged at Jaccard ≥ 0.6, top 12. Columns: steps; done, partly,
  failed; done rate last 30 min vs before; median seconds to done; commonest `why`; the body's estimate.
- **The body's estimate** is A's P for the kind's latest `do` here (SayCan's affordance), shown only after the gate opens and its
  held-out Brier score, against Terra grades and own senses only, beats the base rate. It informs, never decides.
- **REFLECT** writes a BODY section every 10 min: what works, what improves, how to split what keeps failing. PLAY tells every arm
  the body learns from every attempt, so ask for steps it sometimes completes.
- **In controller comparisons** notebook and table are time-zero snapshots, so every controller gets the same asks. Terra's own
  learning is learn's notebook and table against time-zero on learn's controller (reported; one lineage).

## 6. The first test

**P0, offline, before building** (about 2 h; P0-a free, P0-b capped at 5 points by `s2.max_weekly`).
- **P0-a** (CPU): the target-phrase test on C0-a's 2,208 answers gives the per-window SD that sizes P0-b; the same test on R060's
  and R065's 1,267 stored forced starts (new count) must read about 0, or the test leaks.
- **P0-b** (Terra replay, exactly C1's prompt and images):
  - Hindsight: `did` for forced-start windows (3 s) from R060/R065, n set for a CI90 half-width under 0.05 nats (UP from the start
    if 1,267 cannot reach it). Pass: leave-one-body-out, embed(did) adds ≥ 0.10 nats per chunk over both `did` shuffled within
    `where` and momentum, scored against the tick's logged candidates as in C1, CI90 by body cluster above 0. VN if the CI90's
    upper end is under 0.10; otherwise UP, which does not stop the build.
  - Grades: windows aligned to C0-a stretches, stratified by own-sense and evaluator events, ≥ 20 evaluator positives per class
    (30 where available): left the water, level change, fade arrival, died, ended ≥ 150 u higher and grounded. Bars: precision
    ≥ 0.8, recall ≥ 0.5; `at` within ±1 s on ≥ 70% of true positives. Classes short of 20 are dropped.
  - Terra's tokens, latency and price: meter read before and after ≥ 400 calls (~0.0025 points per call resolution).
- Rules: hindsight VN → no hindsight rows or proposal head; grades fail → grades to reports only; both → nothing is built.

**Build** (one builder, one reviewer, after the owner's go-ahead; day 1 P0 tooling, days 2-3 the rest): schema, parse, PLAY,
REFLECT BODY; step queue, ends, voids, deletions; encoder service; ROW g → c (fp16 256-d, ~1.7 MB per body-h); heads, gates, J;
skill table; yoked twin; probe and programs-on modes; Terra in MODELS; the death hunk; room zone (level 6, x < −3300) and event
classes in ladder.py; a new q3_parent. Tests from the falsifiers: at w = 0 with the proposal closed a rotated command changes no
pad; a state-only `did` gives AUC 0.5; a hindsight row shifted one step fails; no queued step survives a fade or 20 s; a fake
encoder sleeping 5 s delays no tick; no judge score or `telem` field reaches a prompt, row or gate.

**C0, instruments** (numbers to the owner before C1, D020/D023; expect one broken launch, as R056-R060 were):
a. Terra base read, nothing learning, 2 × 8 bodies × 40 min real time (10.7 body-h): done rate by kind and at the obstacle, steps
and calls per body-h, time without a step, answer age, points per body-h. b. H5 as in §3. c. 12 + 12 grade sheet and the death
sheet. d. Trace, 8 bodies × 15 min paced lock-step, learning on at w = 0: one step from plan to `at`, forced start, row, update and
a changed probe ranking under the same command; forced starts per body-h under the new eps.

**C1, learning.** learn and the yoked twin, 8 bodies each, paced lock-step, 6 wall-hours: 48 body-h per arm (R049 had 39.7);
checkpoints at 12, 24 and 48 body-h.
- First window (protocol 4): A updates and ranks differently within a tick; forced chunks include every button at a logged rate;
  done grades carry `at`; forced and decisive rows per body-h in both arms; answer age, slot waits, w; a 12-step sheet looked at;
  no telemetry in the loop.
- Hourly, never the claim: the evaluator's training-time done rate for the three commonest kinds, and a 12-step sheet of one kind
  at checkpoint 0 and the latest, so the owner sees play from the first evening.
- Middle checkpoint: if neither gate nor proposal has opened in learn, C1 runs on, the verdict is "the words do not yet steer"
  (UP or BR, naming the failed link), and C2's controller reads are not run.

**C2, frozen real-time reads** (40 min from power-on, new seeds, eps 0, 8 bodies per window, D021), tested in a fixed order at
one-sided 0.05, stopping at the first failure; C2b runs only if the link primary passes:
1. **Link primary (C2a):** the evaluator-scored steering contrast: done rate of steps under their own `do` minus under a `do`
   swapped within the same `where` group (a quarter of steps in a probe read), on steps whose `done_when` falls in the declared
   classes (keyword map declared before C0, checked on a 24-step sheet). learn's last controller against the twin's; frozen's is 0
   by construction. Terra's done share beside it; a claim needs both. Kind mix per arm reported. One probe read per controller
   plus learn's middle for the curve: 32 body-h, resized from C0's done rate.
2. **Gameplay primary (C2b):** castle → painting room passes per visit (room declared before C0), learn's last controller against
   frozen, then against the twin's, with time-zero notebook and table. Base 0.127 per visit at 15.6 visits per body-h (R062); body
   design effect 4.6 (new count, deff.py: ICC 0.29, one body made 16 of 21 passes); 2x at power 0.8 needs 117 × 4.6 / 15.6 ≈ 35
   body-h per arm (derived), resized from C0-a's frozen read.
- **B1 (SP)** needs both primaries and a link contrast rising over checkpoints 0, middle and last. **Guards:** deaths per minute
  alive and stages before the obstacle no worse than frozen; thinker-off painting-room share (free reads) not below the parent's.
- **Reported:** passes, deaths and time by what held the body (step, pointed step, reflex); share of picks A changed; seconds run
  after the evaluator's done; done rate by step age; camera share; names (R043); programs-on reads (D020); learn's notebook arm.

**Cost and dates.** Points per body-h = calls per body-h × points per call: Sol 0.0018 on C0-a's prompt (R062), Terra at most
0.0083 (R064). With the new prompt assumed ~1.5x the tokens (P0 measures) and 208-257 calls per body-h, that is 0.56-0.69 per
body-h at Sol's price and up to 2.6-3.2 at Terra's bound, REFLECT and the twin's thinker included.

| Stage | Body-h | Points, Sol's price | Points, Terra's bound | Date, Sol's price |
|---|---|---|---|---|
| P0 | — | ≤ 5 (cap) | ≤ 5 (cap; cut n is UP) | 10-27/28 |
| Build | — | — | — | 10-27 to 10-29 |
| C0 | 12.7 | 7-9 | 33-41 | 10-30 |
| C1 | 96 | 54-67 | 250-310 | 10-31 |
| C2a, link | 32 | 18-22 | 83-103 | 11-01/02 |
| C2b, gameplay, programs-on, notebook arm | ~137 | 77-95 | 356-438 | 11-02 to 11-04 |

- At Sol's price P0 to C1 fit this week's ~95 points and C2 the 11-01 window (a tail may wait for 11-08, verdict about 11-09). At
  Terra's bound C1 alone needs 2.5-3 weekly windows, and P0 + C0 exceed the ~25 points left of D020's 30-point C0 cap.
- Each card sets `s2.max_weekly` to meter + card points; C1's body-h per arm = (cap − C2's reserve) / (2 × C0's measured rate).
- GPU: fleet on the PRO 5000, heads on the 4090s. The D024 rewrite of QUESTION.md is one rule change; amendments wait for P0's row.

## 7. Forecast and risks

- **P0:** hindsight pass 0.30, UP 0.30, VN 0.40; grades pass on ≥ 2 classes with `at` 0.50; nothing built 0.20. Basis: Sol graded
  water exits at 0.78/0.79 and named 40 clips at 0.95; hindsight failed 8+ times, never on forced data scored within the tick.
- **C0 projects enough supply for C1:** 0.40.
- **If C1 runs:** a gate or the proposal opens by the middle checkpoint 0.35; SP 0.07, PP 0.15, UP 0.33, VN 0.30, BR 0.15. End to
  end from today, SP ≈ 0.02. For: button words grounded (R5, 84.1% vs 43.8%); Terra 2.6x faster than Sol (R064); `at` and forced
  data with logged candidates are untried here. Against: no controller here has learned from outcomes (R049 UP, R052 VN, VRL KL
  0.0002); 0 of 89 tries passed the obstacle (R063).
- **Likeliest positive:** a link PP on frequent classes (leaving water, getting higher): Mario does what Terra says more often than
  under swapped words, while painting-room passes stay flat.
- **Risks:** decisive positives under ~12 per body-h (R049 again); 72x96 thumbnails too small for `at` or grades (P0 tests;
  fallback start, middle and end frames at 1x); hindsight learning the moat (63.8% of C0-a's ticks submerged; the `where` swap and
  momentum catch it); Terra's price; today's hands on screen until a gate opens; Slots(4) binding at 16 bodies if Terra's live
  latency exceeds ~3.5 s.
