# Handoff 2026-11-02 (session 1 of 11-02): the policy that plays now learns; the complete system is built, reviewed and running

Read first: this file, docs/STATE.md, lab/proposals/2026-11-02-grow.md (design and evidence), results R336-R343, lab/cards/G2-run.md
and its trace. G2-run (launched 10:19) is the first long run of the complete system; read it with scripts/grow_verdict.py.

## What changed today

Until 11-01 nothing that played ever learned: a frozen habit plus random practice of the thinker's buttons chose every pad (A3-A8),
and the learners that did act (L8/L9) lost the walk by learning to drown in the moat. scripts/grow.py keeps the habit (L9's 120-minute
checkpoint, baseline l9_habit) as a fixed base and lets a correction network on frozen DINOv3 frames change its choices from the
agent's own judged lives, paid by the thinker. On the owner's D050 (no long run until the complete system is built and every known
bug fixed) the system was completed and reviewed before G2-run.

## The system (all flags in lab/cards/G2-run.md)

- Policy: habit logits (with its scalar and progress inputs from its own sense, as in its training) + correction; hold 0.75.
- Learner: centred exp-advantage weights (zero-advantage samples push nothing), advantage floor 0.5 pay units, two value heads
  cross-fitted by body parity (a row's advantage from the head that never saw its body), analytic KL 0.5 to the habit, replay 8 per
  judged row; only lives whose pay is final train; lives under 20 s train at once.
- Pay: Terra's records above its bar (median of recent life peaks, carried across runs), zooms around each above-bar life's peak
  with named events paid 1.0 at their frame, death 0.1, coin 0.1, star 50.
- Exploration (training only): the thinker's named buttons +1.5 logits where the correction's own value is in its top 10%.
- Reserve: important judged lives (events, stars, top-fifth pay) kept beyond the ring, a quarter of each batch, at most 6 draws per
  kept row, never in the value heads; saved and reloaded across runs.
- Body: saves kept per body across runs; 20-minute restarts; a body with no readable lives for 600 ticks restarts; false game
  overs and stale death events ignored.
- Continuity: --init (correction), --reserve-from, --judge-rubric-dir (notebook), --bar-from (thinker's bar), --saves.

## The defects found and fixed today (each with a test that fails on the old code; 25 tests in couch/tests/test_grow.py)

1. Sparse random draws starved the learner (R336).
2. The correction copied its own drift; a row filter dropped camera presses (R337).
3. It memorized sampled pads (random-row dlogp +1.6; R338) - centred weights.
4. The value head memorized each row's return so advantages vanished (R339) - cross-fitting.
5. The habit's two progress inputs were zero (also in the Aim driver) - its own progress tracker now fills them.
6. Code review (13): every sensed game over in G1-run was false (0 lives + painting jump); stale death events ended new lives; a star
   life would never have been reviewed; short lives never trained; the reserve broke the centring and had no replay budget; kept
   windows could reach below the ring; frozen reads accepted any checkpoint; resume ignored --lr.
7. The reserve's race guard skipped every row before it wrapped (R342).
8. The thinker's bar warmed up on short lives (fell to 6.33, paid 5.87 for one walk) - carried across runs now (found walking R343's
   example).

## What the traces measured

- R340/R343: where Terra paid, the played pads gained +0.02 to +0.26 nats; random rows about 0; the thinker-off control stays at the
  habit. One walked example: "Grassy field below Chain Chomp" (37) paid, the jump before it rose from 0.03 to 0.90.
- First thinker event ever paid: "Collects the red coin above Chain Chomp's stake" (G0-trace4).
- R342: a 20-minute correction with death cost 0.5 walked better (moat deaths 13 vs 21 of 48) but came to the post less (3 vs 11 within
  150 u) - read as timidity; G2-run uses death 0.1.

## Next

1. G2-run's verdict (about 15:30): primary bodies reaching the frontier (habit 31/96, R342), learn vs habit and vs control.
2. If positive: continue the learn arm (never re-initialised) for longer, more bodies; watch pounds on the post and lives with 2+.
3. If flat: read the surgery (did the correction move before paid rows?) and where frozen lives went before changing anything.
4. Later: consolidation (distil habit + correction into a new base) when the correction carries real skill; a real-time frozen read
   (H5) to certify any star; a second game (B4).

## Housekeeping

- Codex meter 84 of 100 at 10:29 (D049); weekly reset 11-04 19:11.
- Saves: runs/lab/saves/grow/{learn,control}. Each long-run arm writes about 21 GB (ring + reserve); disk about 230 GB free.
