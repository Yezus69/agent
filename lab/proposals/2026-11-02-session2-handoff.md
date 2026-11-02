# Handoff 2026-11-02 (session 1 of 11-02 -> next): the policy that plays now learns where the thinker pays

Read first: this file, docs/STATE.md, lab/proposals/2026-11-02-grow.md (design and evidence), results R336-R340 (and G1-run's when
recorded), lab/cards/G1-run.md and its trace.

## What changed today, in one paragraph

Until 11-01 nothing that played ever learned: the frozen habit plus random practice of the thinker's buttons chose every pad
(A3-A8), and the learners that did act (L8/L9) lost the walk by learning to drown in the moat. Today's system (scripts/grow.py) keeps
the habit as a fixed base and lets a correction network, on frozen DINOv3 frames, change its choices from the agent's own judged
lives. Five short traces found four learner defects, each through the trace's own thinker-off control or surgery, and each is fixed
with a test that fails on the old code. R340: where Terra paid records, the played pads gained +0.024 to +0.055 nats; random rows
and the control stayed at the habit.

## The four defects (worth remembering for any learner here)

1. **Sparse random draws** (R336): drawing random replay rows and keeping judged fresh ones starved the learner. Draw from a list.
2. **Self-imitation drift and an outcome filter** (R337): advantage-weighted regression on the played policy's samples copies any drift
   (the control with no signal drifted to KL 0.6); a filter on the next frame's scene segment dropped camera decisions.
3. **Memorizing sampled pads** (R338): each fresh decision replayed about 64 times with weights >= e^-3 taught the network which random
   pad the habit happened to pick (random-row dlogp +1.6). Centre the weights within the batch; anchor with the analytic KL.
4. **The critic memorizing returns** (R339): the value head trained on the same rows read 1.79 against 1.83 before the red-coin event,
   so the advantage was 0.04. Cross-fit: two heads by body parity, each row's advantage from the head that never saw its body.

## The system (flags in lab/cards/G1-run.md)

- Policy: habit logits (L9's 120-minute checkpoint, baseline l9_habit) + correction; hold 0.75.
- Learner: centred exp-advantage weights, floor 0.5 pay units, KL 0.5 to the habit, cross-fitted values, replay 8 per judged row.
- Pay: Terra's records above its median life peak (relabel), zooms around each above-bar life's peak with named events paid 1.0
  at their frame, death 0.5, coin 0.1, star 50. Only judged lives (pay final) train.
- Exploration (training only): Terra-named buttons (A, Z for the Chomp) +1.5 logits where the correction's own value is in its top
  10%; inside the stored played probability.
- 20-minute restarts plus the sensed game over.

## G1-run (running at the time of writing; read about 14:20)

- Learn (Terra on) vs control (thinker off), 32 bodies each, 4 live hours, then surgery and frozen reads (the whole curve on s9001,
  final checkpoints on s9001-9004).
- Primary: bodies within 150 u of the post (habit 9/48 on s9001); retention: castle before a first death >= 0.85 of the habit's.
- Read with: scripts/grow_verdict.py <run> (one-sided Fisher), scripts/grow_read.py --watch/--train (--windows 30 for trends).

## Next (in order)

1. G1-run's verdict. If learn > habit and control: continue the learn arm from its final correction (never re-initialised), more
   bodies, longer; persistent saves (each body's sims directory kept across runs) before the first star.
2. If flat: read the surgery first - did the correction move before paid rows (before_records dlogp)? If yes but frozen play did not
   change, the pay is too local (records near the frontier only); if no, the KL or the advantage floor holds it.
3. Consolidation when the correction carries real skill: distil habit + correction into a new habit, restart the correction at zero.

## Housekeeping

- Codex meter 81 of 100 at 08:42 (D049 raised the cap); the weekly window resets 11-04 19:11.
- Each run saves learner_replay.npz per arm (about 17 GB); disk about 340 GB free at 08:30.
