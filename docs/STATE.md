# State (core, 2026-11-02 07:45 CST): the policy that plays now learns (grow.py); traces R336-R337 fixed two learner defects; G0-trace3 running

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
  - Learning: advantage-weighted regression on exact returns, each sample weighted by habit over played probability of its pad (stored
    per row), plus KL 0.1 to the habit. Only lives whose pay is final train.
  - Pay: star 50, coin 0.1, death 0.5, Terra's records above its median life peak, and events - in a zoom (0.3-s frames, -15 s to +5 s)
    around each above-bar life's peak Terra names lasting steps toward a star; each is paid 1.0 at its frame (at most 4 a life).
  - Exploration (training only): each review names the buttons the next step needs; where the correction's own value is in its top 10%
    they get a 1.5 logit boost, inside the stored played probability, so the learner removes it.
  - Games restart every 20 game-minutes or at a sensed game over. No world model, search, library, gate or targets in the loop.
- **R336 (G0-trace, BR):** every link ran (Terra 41 calls, relabels, zooms with finer pay, judged rows), but the learner drew too few
  judged rows (5.75 updates/s). Fixed: it draws from a list of judged, fresh, lit rows.
- **R337 (G0-trace2, BR):** with no signal, the control's correction drifted as far as learn's (KL 0.5-0.7 within minutes; random-row
  dlogp +1.4): the regression copied its own samples. And the row filter dropped camera decisions, so both cut C_LEFT from 8-10% to 4%.
  Fixed: importance weights; no outcome-based filter. Frozen s9001 through grow.py: the habit 29/48 castle before a first death,
  16/48 within 300 u of the post, 9/48 within 150 u.
- **Running:** G0-trace3 (the exact G1-run command, 12 minutes, both arms) - instruments only. Then G1-run (lab/cards/G1-run.md): learn
  (Terra on) and control (thinker off), 32 bodies each, 4 live hours, frozen reads after training on seeds 9001-9004; primary bodies
  within 150 u of the post (habit 9/48), retention castle before a first death >= 0.85 of the habit's.

## Next after G1-run

- If the correction raises frontier reach and pounds: continue the learn arm (never re-initialised), then consolidation - distil habit
  plus correction into a new habit and restart the correction at zero - so the base grows with each star.
- Saves: every run starts on an empty save (fresh run/sims); keep each body's save across runs before the first star, and test the
  save prompt after a star.

## Retained states

- Baselines: l9_habit (new, 11-02), q4_parent, q4_c1_learn, q4_pay_learn, squirrel_practice_castle.
- Runs: G0-trace, G0-trace2 (learner_replay.npz per arm, 17 GB each), the A-series, L8-run, L9-run. Codex meter 79 of 100 (D049) at
  07:05; the weekly window resets 11-04 19:11. Disk about 340 GB free.
