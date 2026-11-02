# State (core, 2026-11-02 10:30 CST): complete grow system traced clean (R343); G2-run (4 h, learn vs thinker-off control) running, read about 15:30

- **Distance to the bar:** 0 of 120 stars. Five ground pounds on the Chain Chomp's post on 11-01 (R328-R335), never two in one life, all
  from the thinker's button practice on a frozen habit - nothing that played ever learned from them. Q4 [B1], day 4, closes 11-06.
- **The diagnosis (session 1 of 11-02, five readers, lab/proposals/2026-11-02-grow.md):**
  1. nothing that played learned (A3-A8: frozen habit plus random practice; the hands learned but never acted);
  2. L9 lost its walk by learning to drown in the castle moat (57/192 first lives against the parent's 7), because unweighted replay
     imitation copied its own play and a drowning cost about -0.07 at the moment of entry;
  3. the pound is barely paid - Terra rates it +2-4 points; the old zoom paid about 0;
  4. the 6-minute restart ends 47-77% of the visits to the post and spends 38% of ticks on the walk from power-on.
- **The system now: scripts/grow.py (couch/agent/aim.py `Resid`, `resid_loss`; 14 plumbing tests in couch/tests/test_grow.py).**
  - The frozen habit (L9's 120-minute checkpoint, baseline `l9_habit`) scores every pad; a correction network on frozen DINOv3 frames adds
    a logit change (zero at the start); the pad is sampled from the sum and held with p 0.75.
  - Learning: centred advantage weights on exact returns (zero-advantage samples push nothing), advantages from two value heads
    cross-fitted by body parity, the analytic KL 0.5 to the habit, advantage floor 0.5 pay units, replay 8 per judged row. Only lives
    whose pay is final train.
  - Pay: star 50, coin 0.1, death 0.5, Terra's records above its median life peak, and events - in a zoom (0.3-s frames, -15 s to +5 s)
    around each above-bar life's peak Terra names lasting steps toward a star; each is paid 1.0 at its frame (at most 4 a life).
  - Exploration (training only): each review names the buttons the next step needs; where the correction's own value is in its top 10%
    they get a 1.5 logit boost, inside the stored played probability.
  - Games restart every 20 game-minutes or at a sensed game over. No world model, search, library, gate or targets in the loop.
- **Five traces, four learner defects found by their own controls and fixed (R336-R340):** sparse random draws (R336); the correction
  copying its own drift and a row filter that dropped camera presses (R337); memorizing sampled pads (R338, random-row dlogp +1.6);
  the value head memorizing each row's return so advantages vanished (R339, event advantage 0.04). R340 (SP): on the 297 paid record
  rows the executed pads gained +0.024 to +0.055 nats, against -0.0007 on random rows and -0.0018 in the control; one example: a stick
  the habit gave 0.027, followed by Terra's record 1.6 s later, rose to 0.434 (lab/cards/G1-run.trace.md).
- **First thinker event (G0-trace4):** "Collects the red coin above Chain Chomp's stake", paid 1.0 at its frame.
- **Frozen base rates through grow.py (R337, s9001):** the habit 29/48 castle before a first death, 16/48 within 300 u of the post,
  9/48 within 150 u.
- **R341 (G1-run, UP):** stopped at 19 live minutes on the owner's instruction (D050): no long run until the complete system for all
  stars is built and every known bug fixed. Found during it: the habit's two progress inputs were zero (unlike its training).
- **Complete system (commits 1b661d08-51d88d46):** the habit's progress inputs from its own progress sense (as in its training); saves
  kept per body across runs (--saves); a body with no readable lives for 600 ticks restarts; a reserve of important judged lives
  (events, stars, top-fifth pay) feeds a quarter of each batch with its own replay budget, never the value heads, and carries over
  (--reserve-from). A three-reviewer code review then found 13 defects, all fixed with tests (23 in couch/tests/test_grow.py): every
  sensed game over in G1-run was false (0 lives + painting jump), stale death events ended new lives, a star life would never have
  been reviewed, short lives never trained, the reserve broke the centring, and more (commit 51d88d46).
- **R342 (G0-trace6, BR):** the complete system ran but the reserve was never drawn before it wrapped (guard bug, fixed). Its learn
  correction walked better (castle 35 vs 30 of 48, moat deaths 13 vs 21) but came to the post less (within 150 u 3 vs 11): read as
  timidity from a death cost of 0.5 against about 0.44 of thinker pay per reviewed life; the long run uses 0.1.
- **R343 (G0-trace7, SP):** the long run's exact command (both arms continued, reserve and notebook carried over) runs clean: paid
  rows +0.17/+0.26 nats, random rows +0.005, control at the habit. Found while walking its example: the thinker's bar warms up on the
  short lives that end first (it fell to 6.33 and paid 5.87 for one walk); fixed - the bar starts from the previous run's reviews
  (--bar-from), 24 reviewed lives before a fresh run pays.
- **Running: G2-run** (lab/cards/G2-run.md), launched 10:19: learn (Terra, exploration, reserve) and control (thinker off), 32 bodies
  each, 4 live hours, continued from G0-trace7 (never re-initialised), death cost 0.1, saves kept in runs/lab/saves/grow. Frozen reads
  after training: the curve on s9001 (5 checkpoints per arm) and finals on s9001-9004 against the habit alone (--ckpt zero).
  Primary: bodies reaching the frontier (within 300 u of the post or above y 1,600), habit 31/96 (R342). Verdict:
  scripts/grow_verdict.py <run>. First window (10 min): bar 36-37 from the start, reserve draws within budget, control KL 0.0005.

## Next

- After G2-run: if learn beats the habit and the control, continue the learn arm (never re-initialised) for longer; if flat, read
  the surgery first (did the correction move before paid rows? where did frozen lives go?).
- Later: consolidation (distil habit plus correction into a new base) once the correction carries real skill; a real-time frozen
  read (H5) for any star claim.

## Retained states

- Baselines: l9_habit (new, 11-02), q4_parent, q4_c1_learn, q4_pay_learn, squirrel_practice_castle.
- Runs: G0-trace, G0-trace2 (learner_replay.npz per arm, 17 GB each), the A-series, L8-run, L9-run. Codex meter 79 of 100 (D049) at
  07:05; the weekly window resets 11-04 19:11. Disk about 340 GB free.
