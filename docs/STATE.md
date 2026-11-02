# State (core, 2026-11-02 08:35 CST): the policy that plays now learns where the thinker pays (R340); G1-run (4 h, learn vs thinker-off) running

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
- **Running: G1-run** (lab/cards/G1-run.md), launched 08:32: learn (Terra on, exploration on) and control (thinker off), 32 bodies each,
  4 live hours, a checkpoint every 30 minutes; surgery and frozen reads after training (seeds 9001-9004; the whole curve on 9001),
  read about 14:20. Primary: bodies within 150 u of the post (habit 9/48); retention: castle before a first death >= 0.85 x habit.

## Next after G1-run

- If the correction raises frontier reach and pounds: continue the learn arm (never re-initialised), then consolidation - distil habit
  plus correction into a new habit and restart the correction at zero - so the base grows with each star.
- Saves: every run starts on an empty save (fresh run/sims); keep each body's save across runs before the first star, and test the
  save prompt after a star.

## Retained states

- Baselines: l9_habit (new, 11-02), q4_parent, q4_c1_learn, q4_pay_learn, squirrel_practice_castle.
- Runs: G0-trace, G0-trace2 (learner_replay.npz per arm, 17 GB each), the A-series, L8-run, L9-run. Codex meter 79 of 100 (D049) at
  07:05; the weekly window resets 11-04 19:11. Disk about 340 GB free.
