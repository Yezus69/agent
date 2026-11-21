# One on SM64

## November 21 — learning from the outcomes of whole attempts

**0/24 Big Bob-omb on the Summit in the first 20-minute frozen exam of the new policy.** Clean p4 (u149617) and the first practice checkpoint (u149797) started from the same one-star save on seed 951123. The parent reached the battlefield on 8/24 starts and crossed on 1/24 gate contacts. Practice reached it on 7/24 starts and crossed on 0/48 contacts. Neither reached the slope, summit or King. Their p95 frame-to-pad times were 55.6 and 55.1 ms. The parent missed 0 and practice missed 72 of 288,000 decisions. The first interrupted parent run is excluded. [Parent](../runs/lab/One-continuation/20261121/parent20/result.json) · [Practice](../runs/lab/One-continuation/20261121/practice20/result.json) · [Practice film](../runs/lab/One-continuation/20261121/practice20/attempt.jpg)

One can now train its shared pad and hold decisions on matched continuations of its own play. During training, a reviewed bank of outcomes assigns preferences to comparable new attempts. Confirmed gains of the native objective take precedence. Frozen play needs only the normal One weights and its screen readers. The native learner accepts `--practice-examples FILE`, updates in place on newly settled body-hours, and checkpoints its progress through each recording. The same bank produced 52 comparisons from the practice player's eight new body-hours with zero additional teacher requests. The subsequent frozen test uses a different seed. [Reviewed examples](../runs/lab/One-purpose/20261121/transfer/examples.npz) · [Continuing experiment](../runs/lab/One-continuation/20261121/)

The replay budget used to survive a change of recording pool. P4 inherited 5.68 billion credits and spent 328.6 million rows against 133.4 million earned locally. Ordinary replay now keeps its remaining allowance by recording identity. The learner also assigns useful externally committed holds credit for their actual duration. [Replay accounting](../runs/lab/One-purpose/20261121/replay-balance/result.json) · [Fourteen recorded hold ticks](../runs/lab/One-continuation/20261121/committed.log)

## November 20-21, night: the fleet reaches the barred gate in five minutes and stops there; two sinks closed

**No star, no summit visit, no frozen exam.** The fleet walks from power-on to the barred gate of 11-17 in five minutes and goes no
further (run p4: 35 of 307 gate visits crossed, 5 reached the slope, nearest 4,904 units from the King; run p5 from a fresh start:
31 of 353). Nothing general marks a crossing when it happens: depth pay is flat across the gate. Whether the learner could use
such a mark is untested. The owner stopped the session at 03:41; nothing is running. Everything below is lock-step training-time reading on 192 bodies with
no control arm (the owner's order: no runs on self-made bars); the claim of record is still a frozen real-time exam, not run.
Ledger R849-R866, runs and scripts in `runs/lab/One-depth/20261120/`.

What One has now that it did not have yesterday (all in `couch/agent/one.py`, `scripts/one.py`, `couch/agent/atlas.py`):
- **A forecast of each move's outcome** (`--q-w`, `--plan`): for 18 held moves (nine stick directions, with or without A) a
  head predicts the pay until the next decision plus the critic's value there, learned from every move on tape. (Its first
  target backed up from a slow copy of itself, about half a second an update: level +1.09 against the critic's -0.15, and 0.50
  at telling the crossing move at the gate. Changed 11-21, commit 7572cecd.) **It does not act now:** with the new target its
  led moves broke the walk from power-on (run p6, R865), and the launcher's planner share defaults to 0. A share of decisions takes the best-forecast move, only where the forecast sees a difference
  (`--plan-min`), and holds it 1.5 s (`--commit`). On recorded committed moves the forecast's best move gained +1.29 hops of
  depth in the course against -0.47 for its worst and +0.18 for all moves (R856).
- **A horizon of 100 s** for critic and forecast (`--gamma 0.999`; the forecast's own `--q-gamma` is gone): with 20 s nothing held the walk from
  power-on once it was unpaid (run p3).
- **Teaching from stored tapes offline** at about 55 updates a second with the policy frozen (`--no-pub 1 --lr 0`), against
  about 5-12 live.
- **An effort cost** per pressed button, charged in the learner (`--effort-cost`): camera-button share of decisions 0.54 ->
  0.09 in twenty minutes, deaths threefold fewer. At 0.002 with nothing paying the commute it also removed A (3%); 0.0005 now.
- **The 11-18 place memory back in the actor** (`--atlas`, hop depth over reproduced views), once-per-life depth pay
  (`--deep-pay`), weighted outside courses (`--deep-outside`), each body's depth and record on tape.
- **Twice the experience per hour**: one 64-body actor per GPU, 2,500-2,600 steps a second (the image encoder is the limit).
- `--absorb` (the policy learns an executed move that turned out better than expected, whoever chose it), patch tokens on
  tape (`--tape-tokens`), a frozen-read place memory (`--atlas-dir`).

| What was tried (in order) | Result | Verdict |
|---|---|---|
| Depth as a fitted head on the tape's frame and place codes, twice (R849) | order of regions right, but a gate pass paid 0.69x and 0.54x a turn-back, 0 of 25 crossing lives in the top 2% | missed its bars; dropped |
| d1: place memory restored, 0.1 a hop of a new record once per life, the network alone (R850) | map ordered in six minutes (menus 7, grounds 13-20, castle 21-24, field 40-44, gate strip 76, past 80); bodies reach the gate and run back, because nothing pays after the first trip | no sink, no outward gain |
| d2: depth paid every tick while there (R851) | moat share 0.28 -> 0.39 in eight minutes | sink; removed |
| Committed moves: same view and same held stick against a different stick (R853) | end points 27 units apart against 159; the held stick read back from start and end 70% (tokens), 62% (frame code), 26% from the start | a move seen once can be repeated |
| A return-then-explore loop on the place memory, replayed offline (R854) | no usable closeness signal (tree distance: a bush; matching the way's views: about 0 beyond 500 units) | failed offline; removed before any fleet time |
| Patch tokens against the old state for a coming coin or hit (R855) | AUC 0.94 / 0.88 against 0.92 / 0.89 | seeing does not bind; no space-time brain built on this |
| p1: a blank forecast taking 45% of decisions in fixed holds (R857) | course share 0.03, moat 0.53 in ten minutes | stopped |
| p2: forecast taught offline, gated, depth paid everywhere (R858) | moat 0.57 in eight minutes: the forecast went where hop depth pays soonest | stopped: the pay, not the forecast |
| p3: depth paid only inside courses, 20 s horizon (R858) | menus 0.33, moat 0.41, A on 3% of decisions | stopped: nothing held the commute |
| p4: the same with a 100 s horizon and effort 0.0005, 60 min (R858) | course share 0.12 -> 0.66; 307 course visits reached the gate (137 of 192 bodies), 35 crossed (11.4%), 5 went on to the slope, no summit; plateau from minute 28 | reaches the gate about five times as often as d1 and stops at it |
| Reads on p4's tapes (R859-R861) | a crossing was paid in 33 of 96 contacts, median 0 hops; 98% of depth pay is earned before the gate (224 hops an hour in the field, 200 past the gate); a steadier record does not change it; the forecast's led moves beat the policy's by +0.002 pay over 6 s and nothing over 30 s | the depth signal is flat at the frontier |
| p5: p4 continued unchanged from a fresh start, 51 min (R862) | p4's plateau within one window; 31 of 353 gate visits crossed (8.8%); moat 0.20-0.30 against p4's 0.38-0.46 at the same windows | the front does not move by itself; the moat is being unlearned |
| Four offline fits (old or new forecast target, coin at 0.1 or 1.0) and the whole learner offline, scored on a tape they never saw (R863) | picking the move that crosses: 0.50-0.51 each; a directly supervised single-move probe 0.49; only the state ranks an imminent crossing (0.74 supervised, 0.58 for the critic) | the single-move measures had no headroom; these fits do not show the learner fails |
| p6: coin at 1.0, new forecast target leading, frozen-picture cost (R865) | moat 0.58 of all ticks at minute 9, castle entry 0.9% against 6.5-8.0% in p5: the forecast's led moves made +165 units toward the castle in 6 s against +380 for the old forecast | stopped at minute 12; my offline check had covered course decisions only |
| p7: p6 without the forecast in the decisions (R866) | none | stopped at minute 2: the owner rules out a coin counter as the drive (one game's signal) |

**What binds, measured tonight.**
- The learner follows whatever it is told to value within ten minutes (camera, moat twice). What it is told to value is the
  problem: hop depth from power-on pays a dead-end branch next to the start.
- The moat is partly a learned pause, not only a trap: bodies learned to pause where play only hurts. By the end of p5 a frozen
  picture was 38% of moat ticks (1.5% at the start of p4), Start presses had risen sixfold, and no hit lands on a frozen picture
  (0 an hour against 20-33). `--still-cost` charges a tick whose picture did not change (committed, not read live). From a fresh
  start the trained policy already loses fewer bodies to the moat (0.20-0.30 of ticks against 0.38-0.46).
- A star was paid for pausing: in p5 one body paused 15 s after its HUD appeared, the pause page read as 0 stars for long
  enough to become the session's count, and unpausing was paid 50. Counters now read only a picture that changed, and a count
  read while the session's count is settling bounds later awards (committed, not read live). p5's weights and its actor A2
  tape hold that clip and are not to be used.
- Nothing general marks a gate crossing when it happens. The place memory ranks the crossing lives afterwards (deepest reading
  0.84) but its median depth is 90-99 at the gate strip against 99-115 beyond, inside the 99th percentile of single readings
  in the field (103-108), so a life's record is already set before the gate. Whether the learner could use a mark at the
  crossing was about to be tested offline (`orc/NOTE.txt`) and was not run.
- The state One already has knows when a coin or a hit is coming; nothing acts on it (the forecast is out of the decisions).
- Still frozen: the trunk (since 11-05). Still absent: any use of a teacher, any forecast for B, a way to return to a
  remembered place, a pay that keeps a body trying at its frontier after its first trip.

**Committed tonight and not read live:** the forecast out of the decisions, the frozen-picture cost, counters that ignore a
frozen picture, the vault ranked by a life's whole pay net of costs (checked on p4 only with a coin at 1.0; rerun `rank.py` at 0.1
before a run). A live learner with re-priced old tapes in its pool fell from 17 to 3 updates a second in p6; cause not found, so
keep re-priced tapes out of a live pool.

**Run it.** `runs/lab/One-depth/20261120/play.sh` (learner and three actors; `NAME`, `CK`, `GAMMA`, `EFFORT`, `PLAN`, default 0),
`watch.py <run> A <ticks>` for the reads, `relabel.py` to re-pay stored tapes, `pre3/learn.log` for the offline teaching command.

## November 20, evening: the credit bug, two drives, a stop to fix how One learns, and the place code it lacks

**No star, and no measured odds: the frozen two-seed exam of Run B's control was started at 20:57 and stopped on the owner's order after 2 minutes; the record's estimate stays under 1%.** Fleet used 3.3 of 12 hours (`runs/lab/One-king/20261120/FLEET.md`). On the owner's order
(D076) the training run was stopped at 16:35 to fix four gaps that keep One from compounding what it learns; he allowed depth
pay (D077). By the end of the session one gap's plumbing is fixed and the gap the other three hang on is measured, not fixed.

| Test (bar written first) | Result | Verdict |
|---|---|---|
| A pixel-only score that ranks the lives reaching the frontier (R842, R848) | three variants failed; a fourth (sustained retrieval novelty on camera-quiet rows) put 6 of 15 crossing lives and 2 of 3 slope lives in the top 2% of 1,974, but 90% of the top were camera-heavy | FAIL (B2); provisional on the same lives |
| Credit under the king5 recipe vs Build A, on real replay windows (R843) | memory decisions (46%) carried rho about 0.02 and cut every V-trace trace (a reward moved 0.005 at 1 s back); with memory and babble as mixture components of the policy, rho 1.00 and the reward moves 0.74 / 0.48 / 0.18 at 1 / 2 / 4 s (lambda 0.99) | bug found and fixed |
| Run A: Build A vs the king5 recipe, same session (stopped at minute 99 of 210) | minutes 30-99: 3 passes / 0 slope in 103.5 body-hours vs 3 / 2 in 102.5; camera presses rose in the new arm (C_RIGHT 0.14 -> 0.19); the familiarity drive pays only 1.07-1.15x more after camera presses (R848), so the cause is open | no frontier gain |
| Run B: quiet-gated retrieval novelty as the drive (R844) | learned to stop camera presses (30% -> 5% of decisions in 10 minutes) and died 3.4x less, but sank into the start area (0.13 -> 0.77 of course time; gate visits per course-hour 0.30 -> 0.00) | FAIL |
| Run B control (Build A + familiarity, all 128 bodies from 16:14) | 2 passes, 0 slope, 0 summit in 108 body-hours | no frontier gain |
| Reproduction of the design pass's diagnosis (R845) | raw codes rank a same-spot, camera-turned (>90 deg) cross-life pair above an 800-1,500-unit pair 0.43-0.57 of the time; an oracle position probe on the same codes 0.74-0.91; the vault admitted 3 new lives in about 6 learner-hours; the claim that reach pay favours camera presses did not reproduce (0.98-1.05x) | reproduced, one claim corrected |
| Retention fixes, offline learner replay (R846) | fresh vault admits 144 lives in 4,000 updates and keeps both star clips, but the admitted lives reach the gate 7.6% (all lives 6.9%) and pass it 0.7% (0.3%) | plumbing fixed; ranking by game reward and cells does not keep frontier lives |
| A label-free camera-invariant place column (R847, R848) | G0 passed (turning changes the embedding 2.3x faster than travelling); ceiling passed (oracle probe on the column's input 0.973); G1 0.536 / 0.536 against 0.80, no better than an untrained column, because the positives were near-trivial (overlapping windows; camera-press pairs turn a median 12.7 deg). Recorded play does hold about 5 stand-still turns past 90 deg per course-hour, which G1 did not use | G1 FALSIFIED for this build |

Code this session (all flags default off; the old path is unchanged): Build A (`acecc33f`), the discovery option (`e1321bb1`),
half-precision memory keys (`df4f5130`), review fixes (`0622660a`), the drive's cold-start guard (`3fc3fb01`), retention fixes
(`5116842a`: `--vault-fresh`, `--vault-uniform`, `--sil-value 0`, `--pg-warm`, memory keeps ended lives' last ticks), the camera
gate for the familiarity drive (`291e1bf1`, `--quiet-gate`, not yet run live). Exam path of exactly the trained controller:
`runs/lab/One-king/20261120/exam.sh`, `exam_check.py`, `exam_read.py`.

What binds, measured: no code One uses tells a turned camera from new ground, although its frozen state holds that information
(oracle 0.88-0.91); so every novelty drive found a sink, depth cannot be computed reliably, and no ranking of lives keeps the
frontier ones. Frontier events stay rare (about 3 gate passes per 100 body-hours, slope about 1 per 50, summit never). The
learner sits idle over 95% of the time live (it can run 10-28 updates per second on stored play, against about 1 live).

Next, in order (each with its bar written first):
1. The camera gate on the familiarity drive, live, 45 minutes, two arms from runB/control's final weights (bars in the commit
   message of `291e1bf1`).
2. One declared, repaired rerun of the place column: positives from stand-still turns past 90 degrees (about 5 per
   course-hour) and temporal pairs whose windows do not overlap; score the turned and the same-view halves separately.
3. If it passes: depth on the place code (D077) with its gate C1, then a depth drive and a depth-ranked vault, live.
4. If it misses: a teacher ranks whole recorded lives for the vault (graded offline against R842's bar before any spend).
5. A higher replay ratio, once a recipe is worth learning faster.

## November 20, afternoon: the map has to live in the weights; what that takes, measured

**No star. Odds for Big Bob-omb on the Summit: under 1%, unchanged.** No exam and no learning run. One 4-minute frozen-weight sensor capture (owner-approved step) recorded the rendered camera; telemetry now keeps it (`scripts/one.py` Telem: `cam`, `focus`, evaluation only). Code: that telemetry writer only. The episodic memory's retrieval-novelty option was built and then reverted when its deciding test failed (R841).

The owner's direction (11-20): an 8-year-old has no SLAM; he builds the 3D map in his head as he plays and remembers it, so the map must be stored in the agent's world model or weights.

| Test (bar written first) | Result | Verdict |
|---|---|---|
| Rotation and path integration against the rendered camera (R825) | tokens read displacement at R² 0.78–0.80 and rotation 0.53 (stick-reference label 0.39); integration 1.08× after 30 s | FAIL: the label cost some rotation accuracy, but heading still drifts too fast to integrate |
| Count novelty over the existing place cells as the memory's pull (R826) | separates passes from turn-backs at AUC 0.47–0.48 (present value 0.44, which prefers turning back) | FAIL: the place code files the frontier under old cells |
| A 2 s held direction recovered from One's own view (R827) | 72% balanced vs 60% from the state alone (0.4 s: 43% vs 23%) | FAIL |
| Efference copy: the pads One sent predict the camera turn (R828) | pads alone 6%; view plus pads 0.54 vs 0.46 | FAIL: most turning is the camera following Mario |
| A recurrent world model trained on One's habits stores a map (R829) | predicts the future view (0.63× copying at 2 s), but the pads add 0.0% and its state localizes no better than the frozen trunk (265 vs 260 units) | FAIL |
| A clone-structured cognitive graph (the hippocampus model) stores a map (R830) | context places Mario 11% better than one glance (460 vs 518 units); past the gate both are lost (≈6,800) | FAIL: a statistically learned map is weakest where the agent has rarely been |
| The same world model trained on One's own experiments (fair random moves) (R831) | real vs shuffled pads 0.974 at 0.5 s and 0.949 at 2 s (habits: 1.001, 0.996) | missed its bar at 0.5 s; suggests that what actions do is learnable from experiments, more for sustained moves (one seed, two datasets) |
| The cognitive map with my mistakes fixed: no camera-relative actions, 256 cells, 30 EM iterations (R832) | context places Mario 20% better than one glance (355 vs 441 units); camera-frame actions made it worse | missed its 0.7× bar; the past-gate figures use a centroid estimator over under 1% of the data |
| One's own state carries a compass, and dead reckoning with it (R833, diagnostic oracle) | the frozen trunk state reads absolute heading to 3.6° (two body splits) and 0.6 s displacement at R² 0.9; path integration erred 0.54× and 0.50× of the true displacement after 30 s (earlier attempts without a compass, on other data: 1.08–1.83×); past the gate, nearest-neighbour retrieval on the VLAD code placed held views at 288–517 units (1–3 lives) | missed its bar by a hair (0.50). Controls (R841): the compass is not position (true position alone predicts heading to 20°), but two direct position reads off h beat dead reckoning over 30 s (264 vs 646 units) |
| Gate M0: moves stored in the world frame (stick rotated by the compass) predict the next cell better (R834) | 51.0% vs 49.3% stick frame vs 48.6% cell alone | missed its +5-point bar; not decisive at 500-unit cells and 1 s |
| One-shot retrieval recognises places past the gate across lives (R835) | 2,642 past-gate views from 15 lives matched to another life's view at a median 509 units (66% within 1,000; 60% matched to a view also past the gate); gate strip 113 units (176 lives) | **PASS**, as a replication of a 3-life preview (bar written after it): One's eyes, used as an episodic memory, largely recognise the frontier |
| The memory's value built on retrieval novelty (distance to every earlier remembered view) instead of frame familiarity (R836) | in hindsight ranks lives that pass the gate above turn-backs at AUC 0.68 (present value 0.44); novelty past the gate 0.45, castle 0.25, castle grounds 0.28, gate strip 0.29 (moat not measured) | missed its 0.75 bar; hindsight on both sides |
| The same, built into `memory.py` (`--memory-novelty retrieval`) and checked on king5 tapes (R837) | the real build ranks passing above turning back at AUC 0.633 vs 0.421 for familiarity (hindsight); default path bit-identical | built, checked on one window only; reverted from the agent after the pick tests (patch in `runs/lab/One-bee/20261120/m3/`, R841) |
| The memory's actual pick at the gate (neighbours from other lives, earlier in time) prefers the moves that crossed within 4 s (R838) | max rule: familiarity −2.0 points, retrieval −0.7; advantage rule: +2.2 and −0.3 (265 crossings, SE about 2.5 points) | missed: no value steers the pick; the choice rule binds |
| The same with moves in the world frame, stick rotated by the heading (R839) | advantage rule familiarity +1.6 points, retrieval −0.8; max rule −4.9 | missed: going round the bars is a sequence of seconds, which a single pick cannot hold |
| A consistent world-frame route exists through the gate to store (R840) | push directions before 25 crossings as scattered as before 588 turn-backs (0.31 vs 0.31); per-crossing means consistent (0.67) | missed: the policy dithers when it crosses too; crossings are luck along one heading |

**What it means.** Storing the map in the weights needs four things, and today measured each of them.
- **What actions do:** the world model used its actions only when trained on experiments (R831; suggestive, one seed).
- **New versus known place:** count novelty over k-means cells failed (R826, which tried only VLAD cells), yet nearest-neighbour retrieval on the same code recognises past-gate views (R835: 15 lives, median 509 units, a pass).
- **One visit:** retrieval, which is one-shot, works where models fitted over many samples fail (R829, R830, R833).
- **Where am I:** One's frozen state carries a compass (3.6°, not explained by position, R841) and reads its position directly to about 260 units on familiar ground, which beats dead reckoning (264 vs 646 units over 30 s). At the frontier, fitted reads fail and only retrieval works.

These implementations and yardsticks missed their bars. Unresolved: whether a learned compass and map can be trained without telemetry labels (here the probes were oracles); dead reckoning past the gate (3 lives); knowing when a view is truly new, since retrieval always answers; and planning with world-frame moves (M0 was not decisive).

**The design that follows** (in HANDOFF.md, untested as a whole, with its gates): a two-system map learned from play, now with the compass in it. A fast one-shot graph gets a new node the first time a view is not explained in context, and its edges are the moves actually taken. A slow world model is trained by replaying that graph's episodes and the agent's own experiments, so the map moves into the weights. Return to the frontier by planning through the graph with sustained moves; explore by experimenting there.

## November 20, late morning: what One can sense and decide, measured

**No star. Odds for Big Bob-omb on the Summit: under 1%, unchanged by this session; no frontier number moved and no agent code changed.** No exam and no learning run were made (owner, 11-20: no frozen runs; no premise below passed its bar, so no live probe). The only fleet time was one 4-minute capture of 16 bodies with frozen weights (frames and telemetry only, nothing judged), run despite the owner's instruction because the motion test needed per-tick frames with camera yaw. Seven premise tests on recorded play, each with its bar written before it ran (`runs/lab/One-bee/20261120/RULE*.txt`), and a five-part read-only audit of the code and weights by Opus agents with refuters.

| Premise (bar written first) | Result | Verdict |
|---|---|---|
| Patch tokens carry a held stick's effect better than the frame embedding `e` (R813) | balanced accuracy 38.7% tokens, 41.9% `e`, 32.9% current frame only; Mario's true displacement 44.7% | FAIL: the input is not the bottleneck at 0.4 s; momentum is |
| A random 0.4 s held move changes pain, death or coins within 3 s (R814, re-derived in R823) | my MLP ceiling found nothing, but it had no power (real vs permuted actions 0.06765 vs 0.06760) and its death target was degenerate; an independent red team with trees and a cross-fit randomization test found a small real effect: screen pain within 3 s z ≈ 5 in every fold (the action adds 1.15% of log-loss; riskiest vs safest choice 1.07×), death (health reaching 0) 1.8× riskiest vs safest, mostly in water; on `h` the effect is marginal (fold z 0.2–3.2) | FAIL by its bar, and my null was wrong: a single short move matters a little. HANDOFF fact 1's test had the same lack of power, so whether the brain represents consequences is unproven either way |
| Sustained 2 s holds carry consequences that 0.4 s moves do not (R815) | true-state direction gain on death within 5 s +0.7% to +5.7% over 3 seeds, permuted directions −4.5% to −28% (only 27 held deaths; same degenerate death target as R814); pain +0.6% to +1.6% (R824) | FAIL by its bar; a weak, consistent direction effect on a small sample |
| One-shot memory learns which held directions move Mario (R816) | predicts its own view change (+4.1% vs −5.3% shuffled) but not real displacement (AUC 0.569 vs 0.562) nor gate passes (0.611 vs 0.618) | FAIL: the direction predicts camera swing |
| Motion read from One's eyes, integrated over a life, tracks where Mario is (R817, diagnostic oracle) | error after 30 s is 1.18× the true displacement (60 s: 1.83×); camera yaw change R² 0.18 from tokens, 0.01 from `e` | FAIL: no probe on One's senses keeps track of where Mario is |
| A generic motion sense (optical flow on raw frames) recovers the heading (R818–R820) | on a 4-minute per-tick capture: global phase correlation R² 0.00, dense peripheral flow 0.015 (probe 0.23); path integration 1.19× | FAIL: flat-shaded grass and sand give flow nothing to track, Mario fills the close camera view, and the camera turns in C-button spins of about 17° a tick and snaps of up to 115° |
| An 8-number motion code learned with no labels from the capture's frames holds the heading change (R822) | predicts the next frame at 0.43× the error of copying, but reads yaw change at R² 0.011 and displacement at about 0 | FAIL: the code spends its capacity on Mario, who fills the close view |

Caveat for every rotation result above: the recorded camera yaw is `gLakituState.yaw = c->yaw`, the stick's reference direction, which the game's own comment says is not the camera's actual rotation. It leads the rendered view during C-button turns (16.9° a tick; one-tick jumps over 20° in 1.4% of half-second windows). Part of the failure may be the label. A rendered-camera-yaw field in telemetry would settle it.

The sparse one-shot memory built for these tests ("mushroom body": fixed sparse expansion of the state, delta-rule readouts, online, no replay) kept what it learned within one stream: its error on the first half of the decisions after learning the second half was 0.95–1.06× its error before, across runs (the shared-plus-deviation readout on `h` scored 1.057, over its own 1.05 bar). That is one stream split in two, not a test of forgetting across tasks, and the one-shot read was not run. It is not wired into play because nothing it was asked to learn carried an action signal. Code and tests: `runs/lab/One-bee/20261120/`.

**What the audit found in the code and weights** (five Opus agents at max effort, every major claim re-checked by a refuter with its own code; only what survived is listed, R821):
- The brain has not learned since 11-05: all 93 trunk tensors are identical across O15-on u471902, u39504 and king5. `--brain-lr` defaults to 0 and the world-model loss runs only when it is above 0, so `wm` is still zero; the critic takes no action.
- Credit: V-trace traces carry a star about 3 s back, and earlier decisions depend on a critic that has never seen the King's star (gamma 0.995 per tick; a star 2 minutes away is worth 0.6% of its price at the decision). A star mostly reinforces the last ~0.4 s. The two kept star clips give zero policy credit, because self-imitation trains only where R > V.
- Time: in the best configuration (`--hold 4`) a launcher clock, not the network, decides when the pad changes (the learned switch decides only at `--hold 1`), and nothing trainable carries state from one decision to the next: the policy reads the frozen state, 0.8 s of button history and the reach counter. A hard-coded 1% floor keeps START and every camera button pressed. The stick's reference direction turns about 28° per half second in play.
- Half the decisions in the best configuration (king4/king5) come from the episodic memory. Its pick at the gate is no better than a random held direction (its value saturates; 97% of entries are positive), its rows carry about 1/60 of the credit (median importance ratio 0.015), and it never presses B. Nothing brings a later attempt back to where the last one got: king4's closest approach and 533 of its 628 slope ticks never entered the memory, because each tape's last 1,200 ticks are dropped. The familiarity drive's value is 57 at the gate strip and 48 past it, and its advantage favours staying at the bars over crossing (+6.5 vs −0.4).
- (Superseded by R833 and R835 this afternoon.) No measured sense of where it is: place recall across lives is 7–29% (R811), and every path-integration probe on its senses failed (above, with the label caveat).
- Struck by the refuters as blockers although their numbers reproduce: the state barely registers the agent's actions (swapping the action history moves it 1.9–2.4%), and inputs older than about 25 s have little influence.

**Next measurable step** (done this afternoon, R825). Add the rendered camera's yaw (Lakitu's actual position and focus) to telemetry, capture again, and re-grade R817, R820 and R822 against what the image shows. That re-grade decides whether One's brain must learn its own self-motion by predicting its future views from its own play, as a learning column beside the frozen trunk so present skills are not overwritten. Owner decision, open: what pulls a body past the gate. A drive to cover unvisited space is a curiosity term and needs his yes.

Disk: the frame archives and state dumps of runs since 11-15 were deleted on the owner's permission (932 folders, 1,005 GB; list in `runs/lab/CLEANUP_2026-11-20_bulk.txt`); 992 GB free.

## November 20, final King exam

**0/24 King stars for the trained agent. The native save remains at 1/120, Behind Chain Chomp’s Gate.** The learner, its previous weights and the shuffled-feedback control each played 13 minutes 30 seconds per body from power-on, on fresh seed 948337 with the same one-star save. All three used the same learned file-selection weights and played without a teacher. No body reached the summit or grabbed the King. No arm earned a new star. [Matched results](../runs/lab/One-agency/20261119/final/result.json)

| Frozen controller | King stars | Battlefield entrants | Summit visits | Progress units per 5.4 body-hours | Frame-to-pad p95 | Late decisions per 194,400 |
|---|---:|---:|---:|---:|---:|---:|
| Trained u70893 | 0/24 | 2 | 0 | 13 | 61.8 ms | 0 |
| Previous u69081 | 0/24 | 4 | 0 | 9 | 62.7 ms | 24 |
| Shuffled u70893 | 0/24 | 3 | 0 | 12 | 62.8 ms | 0 |

All 13 of the trained agent’s progress units came from one body. Its estimated gain was 0.74 units per body-hour over the previous weights (paired 95% interval −3.89 to 6.67) and 0.19 over shuffled feedback (−4.81 to 6.30). All three loaded the existing save into gameplay on 23/24 starts. Of the trained agent’s six confirmed mission selections, only one was an unfinished Battlefield objective. [Native mission pages](../runs/lab/One-agency/20261119/final/learned/native-task-pages.jpg)

In its closest attempt, One retained the unfinished mission for all 221 decisions. It detected Mario on 187, steered toward a tracked visual target on 15, and chose to continue on its one opportunity to detour. Removing only the remembered mission features changed the preferred destination on 0 of the 48 two-way choices from that course visit. The mean probability change was 0.29 percentage points. Earlier randomized trials showed that choosing a visible target affected physical movement. These final weights showed little use of the mission when selecting among visible destinations. [22 seconds of play](../runs/lab/One-agency/20261119/final/learned/approach-643s-664s.gif) · [Recorded decisions](../runs/lab/One-agency/20261119/final/learned/closest-decisions.json) · [Weight intervention](../runs/lab/One-agency/20261119/final/learned/task-sensitivity.json)

The session collected 277.4249 training body-hours and zero new stars. All fleet jobs finished after **5 h 57 min 58 s** charged against the six-hour cap, including startup and simultaneous actor groups charged separately. u70893 is the latest tested checkpoint. Its play-only export has identical controller tensors. A separate copy resumed the optimizer for two updates on pre-exam recordings and preserved both inherited award episodes. [Playable weights](../runs/lab/One-agency/20261119/final/player.pt) · [Resumable weights](../runs/lab/One-agency/20261119/final/learned.pt) · [Native save](../runs/lab/One-agency/20261119/training.sav) · [Resume check](../runs/lab/One-agency/20261119/final/resume-check/result.json) · [Fleet accounting](../runs/lab/One-agency/20261119/final/fleet.json)

## November 19, continued task learning

**1/120 saved. King 0/24 for u69081 and 0/24 for the matched u67423 parent.** Both played 20 minutes per body from the same one-star save on seed 946133. Neither reached the summit. Both earned three visible progress units and all 576,000 decisions met the deadline. [Learned arm](../runs/lab/One-agency/20261119/frozen/detour/result.json) · [Parent](../runs/lab/One-agency/20261119/frozen/ground-parent/result.json)

The shared controller now reads and retains an unfinished objective from the game’s own screens. In 93 recorded entries it had accepted an already-earned choice 20 times. Later pause screens independently verified 42 of the accepted choices. One also encountered native NPC instructions. A training-only visual prior derived from those screens can put a relevant visible candidate alongside an ordinary alternative. A frozen actor rejects external coaching. [Native choices](../runs/lab/One-agency/20261119/commitment/switch-witness.jpg) · [Recorded dialogue](../runs/lab/One-agency/20261119/dialogue/dialog-sequence-b20.jpg) · [Visual proposals](../runs/lab/One-agency/20261119/native-grounding/proposal-peaks.jpg)

The learner distinguishes the intended destination from the movement it is testing. At a measured failure it can keep going, or temporarily pursue a different waypoint and return to the original. The original visual target remained identifiable for only 22% of the +17-tick outcomes. An overall detour benefit has not been established. Feasibility is learned from the controller’s actual attempts; it estimates observable screen-relative progress. [Randomized detour test](../runs/lab/One-agency/20261119/revision/detour-final.json) · [Feasibility estimates](../runs/lab/One-agency/20261119/affordance/tilt.json)

The final 64-body collection added 41.5964 body-hours and 50 visible progress units. It earned zero new stars. The learner and shuffled control each took 1,812 updates on the same three snapshots, from u69081 to u70893. Only the learner updated the actors. The training-only visual coach nominated 51 targets. The training actors and frozen players made zero LLM calls per body-hour. Earlier offline calls supplied the visual instruction prior. [Training wave](../runs/lab/One-agency/20261119/instruction-practice/finished.json) · [Weight changes](../runs/lab/One-agency/20261119/instruction-practice/learned-3/surgery.json)

One now preserves each distinct confirmed award episode on disk, even when two bodies reach the same displayed star count. The two inherited pickup clips both survived a same-count migration, save, move and resume check. New vault snapshots travel with their sibling `awards/` folder. The continuous learning cycle collects randomized attempts for the revision head, and the outcome comparison checks the native starting saves and frozen status. [Retention check](../runs/lab/One-agency/20261119/award-retention/result.json)

Replay corrects action probabilities for the selected motor skill, pad, revision and final target choice conditional on the recorded candidates. The probabilities that originally proposed those candidates are absent from tape. The correction therefore covers only those conditional decisions.

## November 19, visual goals and the King's star

**1/120 saved. King's star 0/24.** On fresh seed 944237, both u59622 and the same weights with a learned visual reaching prior played 20 minutes per body. Neither reached the summit. Native progress was 3 units for u59622 and 10 with reaching. The guided controller selected targets from the live screen and used no teacher at play.

One chose between two visible landmarks by a fair draw on 3,992 occasions. Physical movement toward the chosen side averaged 5.29% of distance traveled [2.93%, 7.67%]. The preceding-motion comparison was 0.32% [−1.53%, 2.12%]. The camera also turned. Some choices landed on the player or a display element. This establishes directional control over movement. The 24 guided bodies had 60.3 ms p95 frame-to-pad latency and 24 late decisions in 288,000. [Sealed read](../runs/lab/One-agency/20261119/frozen/reach/aim-read/sealing-audit.json) · [Actual target choices](../runs/lab/One-agency/20261119/frozen/reach/aim-read/actual-attempts.jpg)

At 505.2–507.0 seconds in the frozen parent, one 24-tick option persisted while Mario traveled 758 vertical units and finished within 0.004 horizontal units of his starting position. Over the longer filmed interval, model lookahead changed the preferred option at zero of 18 redraws. [Wall footage](../runs/lab/One-agency/20261119/frozen/long/closest-b14-t5108.png) · [Weights and controls on that visit](../runs/lab/One-agency/20261119/sealed-wall/receipt.json)

The 64-body wave completed with zero new objectives and 154 visible progress units in 63.527 body-hours. It continued the trunk, recurrent memory, native save and optimizer. Both historical award clips remain in rehearsal. The training process used zero LLM calls per body-hour. [Starting weights](../runs/lab/One-agency/20261119/aim/instructed-net.pt) · [Training wave](../runs/lab/One-agency/20261119/continuance-1)

## November 19, continuing from u56974

**1/120 stars saved.** The latest training collection produced zero new objectives and 106 visible progress units in 16.532 body-hours. The continuing learner reached u58596 from u56974, including updates to the shared trunk and recurrent memory. In its 24-body real-time exam, 0/24 saved the King’s star over 20 minutes per body. Eleven reached the course, none reached the summit, and all 288,000 actions met the 100 ms deadline. Frame-to-pad p95 was 59.3 ms. The matched u56974 parent also earned 0/24 King stars. Each arm collected 16 visible progress units. Only one u58596 body crossed the measured wall boundary. Neither arm reached the later slope.

Eight closed-loop motor skills learn from whole pad sequences. One learns which skill to try from the results of its own complete attempts. The acting model can look ahead over the learned skills in a trainable visual space. In the first replay check, lookahead changed the most likely short skill on 5 of 2,935 choices. The current evidence supports some control over what One sees. Task-directed choice remains under test.

Confirmed deaths and awards now resolve the native win target on the actions preceding them. An unresolved life stays censored. A vault selected for successful play rehearses the actions while ordinary replay supplies the probability estimate. Both historical award clips remain in the vault. Teacher comparisons were collected from actual game screens and excluded from training after the held comparisons failed to distinguish the mission.

[Continuing weights](../runs/lab/One-agency/20261119/planned-1/net.pt) · [Weight changes](../runs/lab/One-agency/20261119/planned-1/surgery.json) · [Outcome calibration](../runs/lab/One-agency/20261119/outcome-calibration.json) · [Recorded mission and play](../runs/lab/One-agency/20261119/preferences/context/body16-native-sequence.jpg) · [Experiment commands](../runs/lab/One-agency/20261119/run.sh)

## November 19, evening: a drive to understand, and what the brain still lacks

**1/120 stars saved. No new star.** The weights of record are still u52391. The curious learner's u56680 is unexamined.

**What changed in the brain.** Until today One's learner was paid only by coins and stars. A star it had never touched gave it no gradient, so no amount of training could take it up the mountain. One now has a lifelong drive to understand what it sees (`--novelty`): a random-network-distillation predictor on its own per-frame embedding, trained in the learner on everything the actors record. Frames it has not yet learned pay a normalised curiosity reward. That reward has its own value head, carried across deaths and ended only by a game restart, and it is mixed into the policy and intention credit beside stars and coins. Anything the agent repeats stops paying, so camera turns, standing still, menus, course re-entry and the moat earn nothing. `--novelty-sil 1` keeps the lives that found the most and rehearses them while what they found is still new; it is built and tested offline, but no run has used it. Both are off by default, and the play path is unchanged (identical logits).

**Measured.** The offline grade passed 6 of 7 pre-written lines. The moat is the most boring place One knows (0.07 against 0.44 in Bob-omb), and novelty rises 1.9x toward King Bob-omb. It failed the frontier line: frames past the barred wall were only 1.35x the course entry, against a 2x line (R788). Thirty-seven minutes of online learning on 96 bodies cut time under water from 42% to 15-18% and standing still from 31% to under 5%, and raised wall visits severalfold. That gave 4 wall passes and no slope or summit, with 1.5-2x more deaths and the policy pressing jump twice as often (R789). These are training-time reads, not a frozen result. I stopped the run at minute 37 after the owner's message that it played without understanding. [Grade](../runs/lab/One-curious/20261119/grade.json) · [Rules](../runs/lab/One-curious/20261119/RULE.txt) · [Run notes](../runs/lab/One-curious/20261119/r1/NOTE.txt)

**What the brain lacks, by measurement (R790).**
- One's eyes see its motion. From two of its view embeddings a probe recovers 36-41% of Mario's camera-relative horizontal movement and 72-81% of vertical movement.
- Its actions shape that motion only modestly: over 1.5 s the stick sequence adds 15 points of variance to the view.
- A model that predicts the whole view barely uses the actions (wrong actions add 3-7% error).
- One knows where it is. Its view and trunk state place Mario within a median 424 and 335 units in Bob-omb Battlefield, and 824 and 575 units within 6,000 of King, where rows are rare (R791).
- What it cannot do is achieve its own intentions. In every minute of the curious run its intention worker ended farther from its target than it started (`worker_progress` -0.24 to -0.10), and u52391 brought that with it. Its goal space keeps only part of the motion its eyes see (horizontal 0.23-0.26 of the view's 0.36-0.41, camera swing half). The intention picker sees only the current state, so a miss cannot change its next pick within a life.
- So One cannot do what it means to do, cannot chain skills and has nothing to plan with. The next build is in the heads, not the frozen trunk (thawing the trunk cost course entry 17/24 to 5/24 before): intend in a space One controls, let the worker learn from every attempt, and let a miss change the next pick. `worker_progress` turning positive is the first read.

**Intentions, measured the same evening (R792-R793).** On recorded play u52391's intention worker was goal-blind. Given the future One actually reached, it raised the odds of the action that got there by 0.0575 nats; given a wrong future, by 0.0563. Its push was a twelfth of the policy's own preferences. What was built, all zero-initialised, so older weights play bit for bit:
- A nonlinear worker branch over state, current goal and intended change. Offline it separates true from wrong futures by 0.12-0.15 nats a decision.
- A picker that sees its last choice and how far that choice missed (`goals.recall`).
- A narrower worker. Reward and curiosity credit train only the base policy and picker, and the worker learns from hindsight on the probabilities the actor played.

None of this has shown intentions steering in closed loop. `worker_progress` rose the same way with the goal-blind worker (r1: -0.24 to -0.16 by minute 8; r2: -0.24 to -0.16), so it is not a read of steering.

r3 combined everything with discovery rehearsal and replay ratio 24. Its first 3,000 ticks spent 51% of time under water, because the worker had grown a 3.6-nat goal-independent push that the retention anchor cannot see. It recovered to 40-43% in Bob-omb. After the worker was narrowed, the base policy drifted 3.0 nats from the parent and actor A1 went back into the moat (43-51%), so I stopped r3 at 18:20. The collapse followed the narrowing paired with rehearsal; it is not pinned on either alone. Gate encounters that got round: r3 3 of 23, r1 3 of 73. No run reached the slope or the summit.

Held frontier goals with a hindsight-trained picker aim failed offline: goal gap 0.033 and 0.0022 nats a pick against a 0.1 line. They are reverted.

The curiosity drive does not pay much for the jumping and zoom the owner criticised. Within the same place, airborne frames earn 1.12x and the second after a zoom press 0.93x.

**Code and run now.** The intention worker branch, the picker's recall, the worker narrowing and discovery rehearsal are all reverted (commits 131210e7-5c70c99e). With the aim already reverted, the code equals the curiosity commit 2c97977c exactly. r5 continued r1's learner u56680 with that code from 18:27 and was stopped on the owner's order at 18:30, after about 3 minutes (u56974, unexamined). **Nothing is running.** This session used about 1.5 of its 6 fleet hours. The replay pools of r1, r2/r3, r5 and the smoke are on disk under [runs/lab/One-curious/20261119](../runs/lab/One-curious/20261119). The weights of record remain u52391.

**Run it.** [launch.sh](../runs/lab/One-curious/20261119/launch.sh) runs the learner and two 48-body actors from [start.pt](../runs/lab/One-curious/20261119/start.pt), which is u52391 with the fitted predictor and the prior set to u52391. [launch2.sh](../runs/lab/One-curious/20261119/launch2.sh) adds discovery rehearsal. [exam.sh](../runs/lab/One-curious/20261119/exam.sh) is one real-time frozen arm. The run's replay is copied to [r1/pool](../runs/lab/One-curious/20261119/r1/pool).

## November 19

**1/120 stars saved. Big Bob-omb remains unbeaten.** The native save contains the Chain Chomp star. Two historical pickup episodes remain in rehearsal, including a slide pickup on which the agent selected “Continue, Don’t Save.” The continuing weights are [u52391](../runs/lab/One-brain/20261119/continual/coverage/learn/net.pt). [Native save](../runs/lab/One-brain/20261119/continual/lineage.sav)

### Final test of the continuing brain

On fresh seed 852719, u52391 and its exact u50897 parent each played 24 native starts for **19 minutes**. Neither earned a new star, reached the summit or engaged Big Bob-omb. The latest controller collected 96 visible progress units versus 94, or +0.26 per body-hour [−7.76, 8.03]. The replay repair did not demonstrate a gameplay gain.

| Frozen weights | Course entrants | Visits | Visits reaching wall | Passes / later slopes / summits | Best King distance | Median visit closest | Frame-to-pad p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| u52391 after first pass | 14/24 | 54 | 0 | 0 / 0 / 0 | 5,846 | 9,650 | 57.2 ms |
| u50897 before first pass | 13/24 | 40 | 1 | 0 / 0 / 0 | 5,638 | 9,934 | 57.8 ms |

Each arm had 7.6 body-hours and all 273,600 pad decisions met the deadline. The two training collections generated 168.78 body-hours of new play in two 30-minute fleet waves. All jobs were stopped by 15:41 Chicago time, inside the session cap, with 114 GiB free. [Final matched read](../runs/lab/One-brain/20261119/continual/frozen/coverage-3/vs-coverage-parent/summary.json) · [Closest recorded play](../runs/lab/One-brain/20261119/continual/frozen/coverage-3/vs-coverage-parent/coverage-3-closest-b18-t4686.png) · [Session receipt](../runs/lab/One-brain/20261119/continual/session-end.json)

### Frozen gameplay

Each arm in the following independent comparison played 24 native starts for 30 wall-clock minutes, or 12 body-hours. All arms started from the same one-star save on seed 852113. True and shuffled learning used the same 84.06 body-hours of new experience and 734 updates from the same starting weights.

| Frozen arm | Course entrants | Course visits | Visits reaching wall | Wall passes | Summit visits | Median closest King distance per visit | Visible progress units | Pad latency p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Starting u50163 | 16/24 | 100 | 1 | 0 | 0 | 11,116 | 120 | 56.9 ms |
| Learned u50897 | 17/24 | 94 | 2 | 0 | 0 | 8,899 | 218 | 56.6 ms |
| Shuffled u50897 | 18/24 | 91 | 1 | 0 | 0 | 8,738 | 156 | 56.7 ms |

The learner gained 8.17 progress units per body-hour over its parent [1.33, 15.17], and 5.17 over shuffled feedback [−1.58, 11.92]. The shuffle also improved median approach to the King. All 432,000 decisions per arm met their deadlines. No thinker-written controller or LLM acted. Training used zero LLM calls per body-hour. [Learning curve](../runs/lab/One-brain/20261119/continual/learning-curve.png) · [Body-paired parent comparison](../runs/lab/One-brain/20261119/continual/frozen/online-2/vs-base-2/summary.json) · [Shuffled comparison](../runs/lab/One-brain/20261119/continual/frozen/online-2/vs-shuffled-2/summary.json) · [Play at the wall](../runs/lab/One-brain/20261119/continual/frozen/online-2/analysis/online-2-contact-b9-t14701.png)

On the development seed, the six-tick controller improved entry from 12/24 to 19/24 and visible progress from 63 to 142 units over 30 minutes. Neither arm passed the boundary. The supplemental shuffle used the first 10 minutes of all three arms to preserve time for the new first-pass test. Progress was 43 units for learned weights, 16 for the starting weights and 28 for shuffled feedback, with no passage or summit. [Matched 30-minute comparison](../runs/lab/One-brain/20261119/continual/frozen/online-1/vs-replay-0/summary.json) · [Matched 10-minute shuffle](../runs/lab/One-brain/20261119/continual/frozen/online-1/first-6000-vs-shuffled-1/summary.json)

The earlier u47831 inherited brain regressed against u39504. Entry fell from 17/24 to 5/24 in the real-time exam. On the separate 48-body lock-step diagnostic, the parent crossed the measured boundary in one of 304 visits, the child in zero of 48, with no later slope or summit for either. Model error was 0.895 times copying, and camera-only error was 0.800 times walking. Surprise paid 7,096 units against 31.8 from visible game progress in 104.99 body-hours. The revised predictor uses recent visual motion. The current player earns no surprise bonus. The teacher progress read remains shelved. [Real-time exam](../runs/lab/One-brain/20261119/rt/analysis/summary.json) · [Distinct lock-step visits](../runs/lab/One-brain/20261119/exam/analysis/summary.json) · [Surprise check](../runs/lab/One-brain/20261119/surprise-final.json)

### How One learns and what the weights did

One selects a visual intention lasting six or 24 ticks and reacts to every frame while pursuing it. The worker learns from its observed miss. The selector learns from actual game outcomes. Its two critic heads now predict the next confirmed objective before the end of the life and the next discounted positive progress event. The objective target at the first eligible action of a 4,000-tick winning clip rose from 0.000000103 to 50. The action still refers to a single real pickup. The historical award clips contain cached brain states and lack raw encodings. New captures include the inputs needed to retrain the whole brain. [Next-event targets](../runs/lab/One-brain/20261119/next-event/RESULT.txt)

In the second training collection, pausing dimmed the screen and the reader briefly misread one as zero. Both archived images display one star. Live confirmation requires a new durable count within the session. Replay applies the same rebound check to older recorded screen evidence and preserves the raw marker. This row produced zero win credit and zero award-vault entries for both learning arms. [Screen evidence](../runs/lab/One-brain/20261119/continual/round-2/reader_rebound.json) · [Matched updates](../runs/lab/One-brain/20261119/continual/round-2/learning-receipt.json)

R2 contained one natural visit with a genuine crossing of the measured spatial boundary and a later slope. The film shows bars and a narrow stone area. No native reward arrived within two seconds of the crossing. The old sampler targeted 17.9% of new rows and skipped the crossing even in burn-in. All 32 ordinary vault slots had reached the same score, so no new ordinary life was admitted. At two failed frozen wall visits, removing the GRU contribution changed the preferred button vector on 125/181 fresh decisions. The picker reads screen and pad history and receives no explicit account of the previous intended goal. [Observed decisions and memory ablation](../runs/lab/One-brain/20261119/readout/wall-policy/RESULT.txt) · [Exact sample reconstruction](../runs/lab/One-brain/20261119/continual/round-2/passage-audit/replay_coverage.json)

Update 52,391 resumes update 50,897 and learns from every available transition of that collection. It covered 3,025,872 pairs, including 3,006,119 valid visible decisions, with 256-tick windows and 512 ticks of burn-in when available. It used 9.07 million main input slots versus 13.55 million for the earlier random pass across the pool. The per-body coverage cursors survive restart. Equal-score reservoir sampling admitted 46 later lives, retained 27 of them in the final 32 ordinary slots and preserved both award clips. On the recorded crossing, the preceding 20-pad sequence gained 0.0488 nats per pad, while the crossing pad itself fell from 21.06% to 20.70%. [Coverage](../runs/lab/One-brain/20261119/continual/coverage/learn/coverage.json) · [Vault audit](../runs/lab/One-brain/20261119/continual/round-2/vault-ties/RESULT.txt) · [Screens and weight changes](../runs/lab/One-brain/20261119/continual/coverage/passage-policy/recorded-comparison.png)

For a new training session, resume u52391 in a fresh run directory, retain the [persistent pool](../runs/lab/One-brain/20261119/continual/pool) and native save, and use the [saved learner settings](../runs/lab/One-brain/20261119/continual/coverage/learn/config.json). The weights retain both goal horizons and objective prices. The learner checkpoint retains the optimizer, prior, vault path and first-pass cursors. The normal actor accepts `--minutes` for wall duration and `--body-hours` for experience summed across bodies.

### Earlier measurements

**1/120 stars saved.** The saved Chain Chomp acquisition and an earlier Princess’s Secret Slide pickup are both in rehearsal. The slide player used an earlier steering aid and selected “Continue, Don’t Save.” The two records come from the agent’s own confirmed HUD gains. [Recovery evidence](../runs/lab/One-power/20261118/recovered/verification.json)

**39/96 native starts entered a course after One assigned whole-run credit from its own outcomes, versus 10/96 for its parent and 2/96 with shuffled feedback.** The corresponding progress totals were 35, 5 and 0 in 105.73, 21.88 and 1.29 minutes of course exposure. This replicated on two independent game seed sets. The earlier policy that earned the most feedback still collected more units than the new policy on the second seed (24 versus 20). No additional star was saved. [Two-seed comparison](../runs/lab/One-act/20261118/intent/credit-source/replication/sealed/POOLED.md) · [Learning curve](../runs/lab/One-act/20261118/intent/credit-source/replication/sealed/episode-learning.png) · [Resumable outcome-updated controller](../runs/lab/One-act/20261118/intent/episode-credit/resumable/net.pt)

**25/96 native starts entered Bob-omb Battlefield after controller calibration, versus 12/96 before it.** Each of two independent seed sets had 48 six-minute starts per arm. Calibrating only START and R from old and new self-play raised course exposure from 7.76 to 28.48 seconds per start. The paired entry gain was 13.54 percentage points [3.13, 23.96]. The tested weights, optimizer, replay, both historical acquisitions and the native save are together in [the calibrated u36820 checkpoint directory](../runs/lab/One-power/20261118/final96-replication/resumable-u36820-context/). [Two-seed results](../runs/lab/One-power/20261118/final96-replication/pooled.json) · [Recorded entry](../runs/lab/One-power/20261118/final96-replication/first-entry.gif)

In a twenty-minute frozen attempt the calibrated policy reached the grounds on 48/48 starts, the castle on 34/48 and the first course on 32/48. The fleet spent 15,395.5 seconds in the course, including pauses. Across nine visits to the barred wall it crossed zero times. No star was confirmed, pending or newly saved. All 576,000 pads met the deadline. [Native game, controls and save audit](../runs/lab/One-power/20261118/continued/attempt/receipt.json)

The earlier chronological learner at u37185 is in [continued/aligned/net.pt](../runs/lab/One-power/20261118/continued/aligned/net.pt). It learned from the longer recording through the normal actor-to-replay path. It reached the course on 7/48 fresh starts, versus 18/48 for its pre-update parent and 11/48 for shuffled credit. Retain the calibrated u36820 weights as the replicated playing reference. [Final comparison and films](../runs/lab/One-power/20261118/continued/RESULT.md)

On November 19 a learned screen reader caught 24 of 34 actual damage events in a fresh 16-body recording. The old reader caught 13. The new reader placed 22 of its matches on the exact decision, but confused six remaining health units with five. Use `--pain-reader` with [the learned meter weights](../runs/lab/One-act/20261118/health/widget/pain-reader.npz) to compute this training reward. Its SHA-256 is recorded in the tape and learner reward recipe. The acting policy still sees its original inputs. In a later 48-start frozen comparison, 140 updates with the new reader produced 4 course entrants versus 7 for the parent and 21 for shuffled policy credit, with zero new stars. The reader improved event timing. The current playing reference remains u36820. [Gameplay comparison](../runs/lab/One-act/20261118/meter-practice/exam/sealed-gameplay/RESULT.md) · [Fresh measurement and limitations](../runs/lab/One-act/20261118/damage-ablation/exam/parent/sealed-widget/RESULT.txt)

The archive contains 41 verified shared-trunk state and outgoing-pad histories of actual objective pickups, covering the two known stars. Three came from historical unassisted controllers and 38 involved auxiliary control. Training on more of these approaches did not improve the held success-versus-failure action likelihood over its matched shuffle. [Reconstructed experiences and provenance](../runs/lab/One-act/20261118/intent/awards/manifest.json) · [Held action comparison](../runs/lab/One-act/20261118/intent/rehearsal/RESULT.md)

One can now fit the scale of its critic's forecasts against the returns the agent actually experienced. On seed 873883 the resulting controller entered a course on 23/48 starts, versus 4/48 after the same 140 ordinary updates, 7/48 for the parent, and 17/48 for shuffled calibrated credit. It collected 24 screen progress units over 72.86 course minutes. Rates once inside a course were similar to the shuffled controller. It earned no further star. The [resumable calibrated u37887](../runs/lab/One-act/20261118/intent/credit-source/resumable/net.pt) remembers its fitted slope, intercept and next fitting step. Its reward recipe uses the [localized damage weights](../runs/lab/One-act/20261118/health/widget/pain-reader.npz). Use `--adaptive-bootstrap 1` to begin this training mode on a compatible checkpoint. An ordinary resume inherits the setting. Frozen play only needs the learned controller and its usual senses. [Matched game comparison](../runs/lab/One-act/20261118/intent/credit-source/exam/sealed/result.json) · [Bit-for-bit CLI and resume verification](../runs/lab/One-act/20261118/intent/credit-source/integration/RESULT.md)

The calibrated u37887 player also had a 75-minute uninterrupted opportunity per native start. All 48 private files still held one star. It entered Bob-omb Battlefield on 33 starts and Whomp’s Fortress on 10, met the far-side wall criterion on 4 of 22 qualifying visits across two bodies, and never reached the slope. Three of those visits began on the far side. [Four recorded visits](../runs/lab/One-act/20261118/long-exam/sealed/wall-crossings.gif) The [chronological u38942 continuation](../runs/lab/One-act/20261118/long-exam/continuation/learn/aligned/60h/net.pt) subsequently learned from 2,159,711 settled rows in that attempt. [Save and gameplay audit](../runs/lab/One-act/20261118/long-exam/sealed/result.json) · [Exact source accounting](../runs/lab/One-act/20261118/long-exam/continuation/source-check.json)

[scripts/one_returns.py](../scripts/one_returns.py) updates the shared policy from the agent's own screen gains across fixed-policy trials with matched starts and exposure. It takes the current resumable checkpoint, an ordered list of trial directories, an agent-recorded calibration tape and a new checkpoint path. The first trial supplies the reference policy. On a separate native seed the new weights entered the first course on 19/48 starts, compared with 4/48 for the parent and 0/48 for shuffled outcomes. Stable saved stars remained at one. [Frozen results](../runs/lab/One-act/20261118/intent/episode-credit/exam/sealed/result.json) · [Canonical update and resume](../runs/lab/One-act/20261118/intent/episode-credit/integration/RESULT.md)

## Running the complete training loop

[scripts/one_cycle.py](../scripts/one_cycle.py) runs the actor, learner and whole-run return update from one command. The current weights play from the earned save. Two proposals learn from settled self-play under different replay seeds. All three policies play matched starts, and their observed game returns update one shared controller. Each following round can learn from both proposals’ recorded actions. The optimizer, prior, objective rehearsal, replay cursors and saved game carry forward. The first two rounds collected 48 body-hours without a teacher and ended at u39504. [Round receipts](../runs/lab/One-act/20261118/cycle/verified.json) · [Latest weights and save](../runs/lab/One-act/20261118/cycle/first/latest.json)

From the repository root, this resumes the existing run and stops after three total rounds.

```bash
~/venvs/gpu/bin/python scripts/one_cycle.py --run runs/lab/One-act/20261118/cycle/first --rounds 3
```

`--rounds 0` continues across round boundaries. A `STOP` file in the run directory ends the loop between rounds. Each trial starts naturally. The three trials within a round have equal duration. Across rounds the duration multiplier follows 1, 1, 2, 1, 1, 2, 4 and continues to larger powers of two, allowing long attempts while retaining short practice. For a new run specify `--ckpt`, and supply the earned `--lineage` and matching `--pain-reader` when applicable. The experiment’s native frozen comparisons are separate from training feedback.

## Running the current learner

One controls START and R and begins at the actual title screen. The historical scripted opening is available through `--legacy-boot`. Continue the saved coverage recipe with `--reach-tau 1.956314 --reach-pay 0.02 --reach-lr 0` and the earned native game file via `--lineage`. A new visible cell can earn a reward only on a changed screen that has not previously earned that reward in the life. Known objective counts keep one exemplar apiece in addition to the ordinary and older unlabelled vaults. Replay cursors and unused update credit survive restart. [Cell reward check](../runs/lab/One-power/20261118/reach_coverage/guard.json) · [Replay accounting](../runs/lab/One-power/20261118/replay_meter/result.json)

To retain a fixed policy’s play, use `--frozen 1 --rt 1 --record-tape`. Controller acknowledgments and applied pad values determine which rows can train. The run’s `tapes/` directory contains the agent’s experiences and its `archive/` directory contains the film and native-resolution counter changes. Confirmed gains have separate entries in `events.jsonl`. Normal actors share a host lease for lockstep collection and take it exclusively for real-time play. Schedule older archived actors in their own time window.

[scripts/one_controls.py](../scripts/one_controls.py) fits a one-time adjustment for appended controls that were physically neutral during legacy play. It writes a new checkpoint and needs no runtime sidecar. The sample exporter and inputs from the replicated experiment are in [controls-cli](../runs/lab/One-power/20261118/controls-cli/). The command, unchanged-parameter checks, all 232 inference tensors, and ordinary resume were verified. [CLI verification](../runs/lab/One-power/20261118/controls-cli/verification.json)

## Other native measurements

The 96-body-hour ordinary practice curve produced 3/48 first-course entries at start, 3/48 after 24 hours and 6/48 after 96 hours. The corresponding shuffled checkpoints reached it on 6/48 and 11/48 starts. [Curve](../runs/lab/One-power/20261118/practice96/exam/learning_curve.png) · [Full frozen exam](../runs/lab/One-power/20261118/practice96/exam/REPORT.md)

Separating the critic’s two targets reduced held return error from 4.55 to 0.052. After 84 matched updates on 4.8 further body-hours of own play, the separated-target controller entered the first course on 3/48 frozen starts, the original loss on 8/48 and their parent on 9/48. The ordinary learner keeps its original loss. [Comparison](../runs/lab/One-power/20261118/consolidate/RESULT.md)

## Earlier scripted-start measurements

**1/120 saved.** The evening's 120 frozen six-minute power-ons earned zero new stars. After 49.42 body-hours of replay, the final policy reached the course on 10/24 starts, its frozen parent on 12/24, and the reward-shuffled control on 12/24. None passed the wall in six eligible visits across all five arms. The two seeds and few encounters leave the change in crossing skill unresolved. The parent remains the baseline. [Exam and films](../runs/lab/One-executed-credit/20261118/curve/exam/RESULT.md)

The ordinary player met every 10 Hz deadline in a separate 12-body, one-minute cold-start check. It submits the pad before replay bookkeeping and warms inference before the game starts. The p95 from frame capture to pad was 15.7 ms. All 7,200 learned decisions were measured. [Native receipts and matched comparison](../runs/lab/One-executed-credit/20261118/dispatch/first_tick.json)

The learner now keeps ordinary decisions after screen-confirmed objective gains and preserves its reference policy when resuming the same reward objective. An older checkpoint starts the reference at its loaded policy. The frozen visual world model can distinguish some button effects in later play, particularly camera changes. Forecast-based choices have yet to demonstrate higher subsequent native reward. The ordinary policy still has no text-brief input. There is no measured probability for completing all 120 stars. [Reward trace](../runs/lab/One-objective/20261118/replay.json) · [Resume check](../runs/lab/One-prior/20261118/resume/result.json) · [Reward under randomized goal offers](../runs/lab/One-bouts/20261118/prior-support/offer-result.json)

## November 18 before 17:44

The persistent save holds one of 120 stars, Behind Chain Chomp's Gate. No new star. On November 18 One was given three
things and one of them survived its measurements: a memory of places that says how far from power-on a frame lies and is
not fooled by the moat. The follower built the same afternoon (reach a remembered view, follow a stored life) steers a
short fork and nothing more, and is set aside. Paying the plain learner for depth on that memory was started twice and
shows nothing: pilot10 (pay 0.03 a hop, a control actor beside it) could not be read and was stopped at minute 32; pilot11
(pay 0.1 a hop within a life, all 96 bodies) was stopped at minute 6 on the owner's order at 17:44, when my odds for all 120
stars stood under 2 percent, unchanged by the day. Nothing is running. Whether depth pay makes a body get further is untested. Everything is under `runs/lab/One-reach/20261118/` ([NOTE.txt](../runs/lab/One-reach/20261118/NOTE.txt)
is the run log, `solid/RULE.txt` the log of the offline reads); results R714-R722 in the ledger. Built with Astra
(GPT-6.2 Astra through the Codex CLI), which wrote the exam, the physical readers and the audits that ended the follower
and the first depth signal.

The morning's work (reach as an exploration pay, the recurrent-memory bug of the rewrite and its fix, the corrected frozen
parent: 309 barred-wall visits, 57 past, 10 on to the slope, nearest 4,931 units from King Bob-omb in 48.4 body-hours) is in
this document at commit 56761635 and in R709-R713.

## What was measured on November 18 (afternoon and evening)

- The state One learns from keeps what the stick did for about a second (R714).
- The follower (R717-R720, R722). Frozen, real time, physical arrival within 100 units, commanded minus the other goal:
  at a fork (the view another body reached 1-4 s after a matching start) +0.19 against -0.01 untrained (+0.198 [0.120,
  0.303]), +0.28 on references 300+ units apart; already +0.16 after pilot3's 28 minutes and not clearly higher three hours
  later. An own earlier view: flat (+0.003 [-0.068, +0.075]). Following a stored life live (pilot9, 126 body-hours): 0 of
  287 stored tips beyond the barred wall reached in order; from outside the tip +0.32 points [-1.23, +1.90] over watched
  bodies; re-finding the life after a miss chose a frame over 300 units away four times in ten; the stored life's own pad,
  copied twice as often, changed arrival by nothing. pilot9 failed the pass line written for it.
- Why nothing moved at the wall (pilot8): a stored life that crosses it was in an actor's five-minute memory half the time
  on one actor and a tenth on another, a slope life never; a body at the wall was handed a crossing life 20 times in 82;
  handed one, it passed 5 times in 21 against 54 in 306 for free bodies.
- Travel depth, the signal pilot7-pilot9 used to choose which stored life to follow, pointed into the castle moat: its top
  1 percent lay wholly in the grounds and courtyard, two thirds under water (R721). A frame that matches nothing counted a
  tick; FAILED.md records the same sink for appearance novelty and temporal-distance novelty.
- The view as a witness of place (R721). By the 300-unit yardstick written first, nothing One computes recognises a second
  visit beyond the wall (view, trunk state, step embedding, mean token, late interaction over patches). At the resolution
  of an area it does: a view cosine of 0.80 matches 44 percent of frames beyond the wall with 94 percent of matched pairs
  within 600 units; 0.904, used until then, matches 3 percent.
- The place memory (`couch/agent/atlas.py`). Replayed over all of pilot9 with three actors sharing one store: the deepest
  1 percent of frames is 80 percent in a course in the first ten minutes and 99.5 percent after (beyond the wall 72.5
  percent against 1.4 percent of all frames); median depth beyond the wall 71 hops, wall 59, courtyard 45, Whomp's
  Fortress 41, castle inside 25, grounds 12; under water 0.2 percent of the top. Half the frames beyond the wall carry a
  depth; on the slope 30 of 999. Astra's independent replay of the earlier ring version reproduces the ranking (85 and 90
  percent in a course). Open: the store does not settle (582,186 views after 50 minutes, one frame in ten still new), and
  the thresholds were chosen on this one run.
- What depth pay pays, on play it did not shape: on pilot9 a wall visit that passes 4.8 hops, one that turns back 1.05;
  live on pilot10's new seeds 1.5 against 0.32 on the control's store and 6.0 against 1.4 on the paid fleet's; under water
  0.4-0.8 hops a minute, standing still 0.6-0.8, a course 3.5-3.8. On the control (frozen parent, its own store) the
  deepest 1 percent of frames is 99 percent in a course, the wall and beyond over-represented.
- pilot10 (64 paid bodies at 0.03 a hop, one frozen control actor, stopped at minute 32): not readable. Actors with the
  same policy differed by more than any effect could be (wall visits a body 0.56, 1.19 and 2.06 in the first session) and
  the frozen control drifted between its own sessions as the paid actor did. A course life costs about 1.3-1.5 (a death
  and hits) and at 0.03 a hop the walk to the wall paid 1.0-1.7: that pay could not hold the habit of going there.

## The learner (as of commit e534a0ea, 11-19)

Frames go through the frozen DINOv3 encoder and the frozen causal trunk with g6's recurrent memory. Only heads learn: the
policy and critic by V-trace with self-imitation of a vault of the best-paid lives and every confirmed objective, paid by
coins, stars, deaths, screen damage (`--pain-reader`) and per-life coverage of new cells (`--reach-tau`, `--reach-pay`).
The reach head stays an input of the policy (`rs_pi`, `rs_v`). On 11-19 the follower (`Goal`, `Flow`, stored-life following),
the proposer and the place memory (`Atlas`, `--atlas`, `--deep-pay`) left the tree with their flags, tape fields and the ten
analysis scripts that served them; the stripped network reproduces the old one bit for bit (0.0 difference in logits,
value and trunk state over a recorded life). They are at commit 53f81db5.

## Running One

Actors and learner share a pool: `scripts/one.py --pool <dir> ...` for each actor, `--learn 1 --pool <dir>` for the learner,
both through `capped`, the learner with the same reward flags as the actors. A worked launcher of the current recipe is
[r1/launch.sh](../runs/lab/One-progress/20261119/r1/launch.sh) (its `--prog-pay` flag belongs to the shelved progress read:
drop it, and pass `--reach-lr 0`). Frozen exam of a checkpoint against its parent, two actors of 24 bodies an arm on
matched seeds: [exam/exam.sh](../runs/lab/One-progress/20261119/exam/exam.sh). Course yardstick: `scripts/summit.py`.
Stop a run with `touch <run>/A*/STOP <run>/learn/STOP`. `scripts/one_cycle.py` runs the matched-trial outer loop above.

The append-only ledgers and prior evidence live under `lab/` and `runs/`.
