# Aim: the full system for D047, derived from the evidence (2026-11-01, session 3)

Builder: claude-opus-5-5. Read with the handoff `lab/proposals/2026-11-01-session3-handoff.md`. Evidence reports of this session:
`/tmp/claude-1000/-home-yezus-agent/f9a1c109-98f4-4896-8aa6-ab9a2ed99763/scratchpad/ev/` (copied to `runs/lab/aim-evidence/` before the run).

## What the evidence says

- **The act (gap 1).** Near the post the hands' P(Z) sits at its floor 0.010 on every stake-top tick, neutral stick 0.001, A at
  its floor on 77% of states within 300 units. Standing on the top happened 13 ticks in 288 body-hours (10 top episodes, most by a
  ledge grab). Expected pounds on the post under these hands: about 0.01, so 0 was the expected count. The ~11 pounds per body-hour
  elsewhere are floor presses of Z in the air (P(Z) 0.045), not a skill; 35-39% of them are same-tick A+Z, which from the top is
  the whole act. The hands lack the choice, not the exposure.
- **What reached goals here.** Every learned goal-conditioned policy failed live or beat shuffled goals by at most 1.6x (GCSL 08-14,
  WGCSL 09-05, H1 09-27, G-GOAL 10-03, n2-n4 10-15, R202-R218). Every success was search over the agent's own real chunks with a
  cost in a fixed space: the 09-29 quasimetric (QRL/IQE) plus search over 1,024 remembered 12-tick chunks reached remembered views
  42.0/37.8% against habit 16.0/18.7% and shuffled goals 10.2/11.8% (R006, CATALOGUE A26), dropped by a pivot, not refuted.
- **Horizon (gap 2).** L9's RSSM keeps a trace of one decision for 3-5 s (pairwise 0.84 at 0.1 s, 0.59 at 5 s), but the readouts
  credit uses lose it after 0.3 s; imagination switches pads on 84% of steps against 20% in real play; it moves the actor 0.3%.
  Lengthening this imagination would scale its errors (2-10x at 5-15 s).
- **Drift (gap 3).** The drift is in the RSSM's recurrence, from Adam diffusion: every weight moves about lr x sqrt(updates),
  30-minute increments are uncorrelated, no loss owns the direction. Swapping the encoder alone moves choices 0.02-0.06. Any reader
  of a training recurrent state drifts; a reader of the fixed DINOv3 tokens cannot.
- **Pay (gap 4).** 95% of win pay lands minutes late (relabel median 4,240 ticks); the live bar's last payment came at minute 68
  of 140; deaths and pain land at once; near the Chomp pain outweighed wins (1.65 vs 1.45 per body-minute).

## The design: one loop

1. **Eyes** (unchanged): frozen DINOv3, fixed PCA tokens 15x20x64.
2. **Habit**: the parent q4_pay_learn, frozen (182/192 course entries before a first death on seeds 9001-9004). It plays wherever no
   target is engaged. Frozen, it cannot drift or forget (R213). It is replaced only when the hands beat it in a frozen read.
3. **World model W** (learns all run, GPU0). Input: fixed tokens of the frame and 0.2 s before, and the last two pads.
   - A quasimetric d(s, g) in ticks (IQE, QRL objective): consecutive lit frames at most 1 tick apart, random pairs pushed apart up
     to 30 s. It learns the shortest own-play time between any two remembered moments; credit runs along every trajectory with no
     bootstrapped imagination.
   - Chunk dynamics F(s, c): the state after a 12-tick own chunk, trained so that d(F(s, c), s') and d(s', F(s, c)) are 0 for the
     real outcome.
4. **Thinker** (Terra, as L9, plus one field): each review also names a target, the frame where Mario stands at the spot from which
   its next milestone is done. Targets are remembered moments in the fixed token space; the 8 newest are active.
5. **Search, in the loop** (player, every 4 ticks for a body with an engaged target):
   - waypoints: Dijkstra on d over 2,048 remembered landmarks (edges up to 5 s) to the target;
   - the act: all 1,024 remembered chunks are imagined with F from the current state, scored by d to the waypoint, and the best
     is played exactly, with no random keep. That is 32 bodies x 1,024 imagined outcomes every 0.4 s.
6. **Practice**: when d to the target is at most 1 s, the target pays and the body practises for 15 s: chunks W predicts keep Mario
   at the spot (in-place acts: same-tick A+Z, jumps, punches), drawn evenly over button patterns; between tries the search returns
   to the spot. Go there and try, over and over.
7. **Pay** (on the row, at once): a reached target +1, once per life per target; Terra's relabel above its bar (L9's rule); a star
   +50; coins +0.1; a death -0.25 (the return ends); no pain. Chunks followed by pay are weighted up in the library.
8. **Hands** (learn all run, GPU1): a policy and critic on fixed tokens (4-frame stack), trained by advantage-weighted imitation
   of everything the body executed (habit, search, practice) with the target as input when engaged. They distil search and
   successes. They act only in their own frozen read until they beat the habit there.

## What differs from the failures

- Goals: no learned goal policy steers; search over own chunks does, as in the one compliant success (A26). Its two limits there
  were far goals (4-7%) and no use of what practice found; here waypoints chain at most 5-s legs, and the chunk library and F learn
  from practice.
- The act: chunks are own pads played exactly. Same-tick A+Z exists in the repertoire (35-39% of pounds); the keep no longer
  dilutes it; the practice draw is even over button patterns, so A+Z is tried at the target about 1 in 20 tries, not 1 in 1,000.
- Drift: nothing reads a state another loss trains. The habit is frozen; W's search reads only W; the hands read tokens.
- Win over loss: the target pays on its own row the moment it is reached; a death costs 0.25 and time.

## Deleted from the play path

RSSM, decoder, imagination actor-critic, contrast, progress sense and its 24 GB of judged pairs per run, live bar pay, pain, health
head, ensemble. The old driver stays only to read baselines.

## Gates (set before computing)

- **Offline, W** (L8 and L9 replays, bodies 24-31 held out): Spearman of d with true elapsed time inside lit segments >= 0.6; place
  AUC near (<300 u) vs far (>1,500 u) across lives >= 0.85 (telemetry for evaluation only); the executed chunk ranks above random
  library chunks for reaching the real state 1.2 s later in >= 75% of decisions (A26's chunk percentile), >= 70% within 1,000 u of
  the post.
- **Trace, 15 min**: one target from Terra walks end to end (review -> frame -> tokens -> engaged -> waypoint -> chunk scores ->
  pads -> reached -> +1 on the row -> practice chunks -> hands update -> changed choice); both learners update; GPU0 and GPU1 busy;
  a contact sheet looked at.
- **First gated run, 1 h**, read against R314: frozen lives reaching the frontier before a first death (R314 104/192, parent
  55/192), course entries before a first death (R314 128/192, parent 182/192), ground-pound landings within 300 u of the post
  (R314 0 in 290 body-hours), plus targets reached per body-hour and practice tries at the target.

## Odds (basis: A26 42% arrivals; forensics; 0 pounds in 290 body-hours)

- Course entries before a first death >= 164/192 (0.9x the parent): 0.8 (the habit is the parent, frozen).
- Frozen frontier lives above R314's 104/192: 0.45.
- At least one ground-pound landing on the post in the hour's training: 0.35.
- A star in the first run: 0.05.
