# Handoff 2026-11-01 (session 4 -> 5): five pounds on the Chain Chomp's post; the thinker directs the hands' buttons

Read first: this file, docs/STATE.md, results R325-R328, lab/cards/A3-run.md, and the two films named below.

## What this session measured (11-01 11:50-21:40 CST)

1. **A learned cross-life place sense is not the way to the stake (R325, 10th place attempt since R315).**
   - The agent's own play holds precise cross-life matches: mutual nearest neighbours by token similarity whose 1-s
     neighbourhoods also agree, 482k at score 0.9, 99.0% within 300 u, median 41 u (scripts/aim_closure.py; telemetry only scored).
   - Used as world-model labels (half of each batch takes a goal from the matched moment's own future) they change nothing:
     fine place 0.739 (bar 0.85), steering 0.230 (bar 0.5), equal to a shuffled-match control. Matches found by similarity are
     pairs the model already treats alike.
   - Steering is limited by the embedding, not the prediction: with the TRUE next frame, the change in similarity to another life's
     goal tracks the true change in distance at 0.27 (goals 300-3,000 u), 0.45 near the post; inside one life 0.28-0.34.
   - The own-experience map (scripts/aim_map.py: moments joined by own motion and by the matches) localises dense routes well (54%
     of held-out course frames located, 89% within 150 u) but inverts at the post: its views are dominated by the moving Chomp
     (look at runs/.../scratchpad sheet described in R325's source; 1 Hz frames in runs/lab/L9-run/.../front/frames) and are sparse.
2. **The act at the post is not precise; the choice is missing.** In L8, L9 and A2, a jump started within 150 u of the post reached
   the stake top 8 times in 25 (by a ledge grab), but the policy jumped there once per 18 s and spent 0.3-1.6 s per course
   body-hour there. On the top it never pressed jump then Z (scratch post_acts.py; telemetry for evaluation only).
3. **The thinker can direct the hands (A3-trace2, R327).** Terra's review schema now has "buttons": for every stake target it named
   A, Z or A+Z ("Jump and ground-pound the wooden stake"). With `--go 0` the search is off and a body near one of Terra's targets
   plays its own library chunks whose buttons equal Terra's; a moving chunk keeps the habit's stick, a still chunk plays its own.
4. **Two limits measured in A3-trace2:** the world model's region test fires mostly elsewhere (1.2% of practice ticks within
   1,000 u of the post; a third outside the course; the frozen walk broke: course 24/48), and the parent habit hardly reaches the
   post (0.14 s per course body-hour within 150 u).
5. **Fixes in the code, committed:**
   - `--gate 1` (a194d408): a ridge readout of the world model's state on Terra's own per-frame ratings; practise only at or above
     Terra's median life peak. Offline on A3-trace2: held-out rank 0.69; the gate opens only in the course (100%), 55% at the
     frontier. Not yet run live.
   - The habit can be any own checkpoint: L9's 120-minute checkpoint reaches within 300 u of the post in 16/48 frozen lives (parent
     3/48) and enters the course before a first death in 38/48 (parent 45/48).
6. **A3-run (R328, PP): the first ground pound on the Chain Chomp's post by the learning system.** L9's 120-minute checkpoint as
   the frozen habit, Terra's buttons practised near Terra's targets: at 23 minutes body 0 double-jumped from 404 u to 21 u above the
   stake, pressed Z, landed on the top (y 973) and the post sank (908). Film: runs/lab/A3-run/20261101-131318/first_pound_b0_t35730.jpg.
   Over the hour: 2.6 s per course body-hour within 150 u (A3-trace2 0.14), 21 stake-top episodes (13 s; L8+L9 had ~8 s in 290
   body-h), 57 pounds within 300 u (L8+L9 0), 1 on the top. Limits: practice was on only 24-26% of the time beside the post (the
   world-model region test), Mario leaves the top within 1-3 ticks, and the frozen system broke the walk (castle 28/48). The hands
   alone (never acted in training) now reach within 300 u of the post in 7/48 frozen lives (A2's hands 0/48).
7. **The gate (R329 broken, R330 PP):** a ridge readout of the world model on Terra's per-frame ratings; practise only in the top 12%
   of rated frames (R329: Terra's median life peak over its first reviews was 4.75, so practice ran everywhere; fixed). A4-run2 started
   from A3-run's ring and Terra's 32,806 rated frames (bar 35): 2 more pounds on the post top (1 per 29 course body-h vs A3-run's 1 per
   46), both "climb on, stand two ticks, jump straight up, Z" (film runs/lab/A4-run2/20261101-143019/second_pound_b16_t38804.jpg);
   practice 99.9% in the course; frozen walk equal with practice on or off (castle 28/48 both - the L9 checkpoint's own level through
   this driver). Short of its bar: practice on only 29% of the time within 150 u of the post, and after every pound the habit's stick
   walked Mario off, so no life had a second pound. The hands (trained in-run, never acting) reach the frontier in 16/48 frozen lives
   (habit 20/48) with 25 deaths (habit 38).
8. **A5-run (R331, VN):** drilling each practice move three times gave no release and no pound on the top in 58 course body-h (18
   stake-top episodes, 56 pounds within 300 u). The measured reason applies to every run today: practice was on during only 13% of
   stake-top ticks and 23-29% of the time within 150 u of the post. Two defects found and fixed after it (not yet run):
   - CORRECTION to R331's explanation: the gate's bar on the readout's own predictions (a1fdbbb8) is 35.5, the same as on Terra's
     ratings (36.0), so shrinkage was not the cause. The gate opens on 12% of RATED frames (from reviewed lives, which over-represent
     the frontier), about 3.6% of all ticks. Checked on the frames A5's bodies lived through (scratch gate_at_post.py: A5's saved gate,
     world model and replay; telemetry for evaluation only): the gate opens 86% of the time within 150 u of the post, on 10 of 11
     stake-top frames, on 13% of course frames, never outside the course. So the gate is right; practice is on only ~25% of the time
     beside the post because practice and approach compete: practice starts anywhere in the gated frontier and, with standing chunks,
     halts the habit's approach, so bodies reach the post mostly between practice periods (frozen: within 300 u 7/48 with practice,
     12/48 without). Next change: practice that never takes the stick (buttons only on the habit's stick; the first pound was a running
     double jump + Z), or a duty cycle of habit and practice chunks; standing jump+Z on the top then needs the hands to learn it;
   - the Aim driver never fed the habit its scalar senses; L9's checkpoint was trained with them (use_sc), the parent habit was not
     (89440fed restores health, lives, counters and time-in-life; the two progress slots stay zero). R332 (SP): fed them, its frozen
     walk recovers (course before a first death 35/48 vs 27, deaths 27 vs 38; its own driver 38/48).
9. **A6-run (R333, BR):** with Terra's reviews off the gate went stale (its rated rows left the ring after ~17 minutes while the
   player kept reloading a changing world model), so practice never ran beside the post. Its one pound on the top came from the habit
   itself (with its senses back), and the same body then pounded the grass twice within 2.3 s after walking off: two pounds short of a
   release. Fixed: `--world-reload 0` keeps the player's world model fixed so a gate fitted at the start stays valid.
10. **A7-run (R334, VN):** committed stand-or-move periods kept bodies away from the post (0.65 s per course body-h within 150 u,
   the least today), 14 stake-top episodes, no pound on the top. A standing period freezes a body wherever practice starts.
11. **A8-run (R335, VN):** the gate narrowed to the top 4% restored the approach (2.1 s per course body-h within 150 u) and gave 34
   stake-top episodes (the most today; 16 of 51 jumps within 150 u reached the top), but 1 pound on the top and no life with two:
   with less practice everywhere, fewer jump+Z tries fall on the moments Mario stands on the top.

**Tally for the day:** 5 ground pounds on the post top in about 400 course body-hours of training (A3-run 1, A4-run2 2, A6-run 1,
A8-run 1), never two in one life; every time Mario left the top within 1-3 ticks. Before today: 0 in the record for the learning system.

## Practice versus approach, measured (the knob for the next run)

Time within 150 u of the post per course body-hour falls as practice spreads: A3-run 2.6 (practice on 0.9% of ticks), A4-run2 1.5
(3.8%), A5-run 1.8 (3.6%), A6-run 2.5 (practice effectively off), A7-run 0.75 at 25 minutes (standing periods committed). On A5-run's
lived frames the world-model gate opens, by --gate-share: 0.12 -> 89% of the time within 150 u, 10/11 stake-top frames, 17% of course
frames; 0.08 -> 85%, 10/11, 11%; 0.04 -> 70%, 8/11, 5.6%; 0.02 -> 55%, 8/11, 2.6%; never outside the course. So --gate-share 0.04
keeps most of the practice at the post while cutting the disruption of the habit's approach elsewhere threefold.

## The release is one behaviour away (A6-run, 27 minutes, body 16, tick 46,322)

Mario stood on the stake top, crouched, jumped straight up, pounded, and the post sank (973 -> 908). A moving practice chunk then walked
him off, and the same body pounded twice more, 1.3 s and 2.3 s later, on the grass 164 u and 227 u away. With a neutral stick those were
the second and third pounds. The same walk-off followed every pound today. Options, simplest first (none run):
- a practice period commits to one stick mode: if its first chunk starts still, every chunk in the period is a still chunk (stand and
  try), otherwise all keep the habit's stick (move and try); on the top a standing period repeats jump+Z in place;
- the thinker's target gets a "stand" flag beside its buttons (it already writes "jump onto the stake and ground-pound it");
- the hands learn it from the pay (slowest; Terra pays a pound only about +3 rating points over the approach).

## What I believe the path to the first star is (judgement)

- The success generator: a habit that reaches the post + the thinker's buttons practised only at the thinker's frontier (gate) +
  Terra's relabel paying stake-top, pounds and the release. The stake films show the remaining detail: Mario climbs onto the stake and
  the habit's running stick takes him off within 2 ticks, or jumps over it with no Z at the top. Still chunks with A+Z on the top and
  running jumps with A-then-Z over the post are exactly the practice draws.
- Then learning: the hands (AWR on everything executed) must take the act over where no practice is drawn (B2/B5). The thinker's
  buttons are its tool (D005): every read reports practice on and off, and only the hands' own play counts as learning.
- Then the star: after a release the star sits behind the broken gate; Terra will name it; the habit will not walk there. That last
  leg needs the hands acting at the frontier.

## Next (for the owner to choose)

1. The release by learning, not by more random practice: a B1 card where the hands act inside the gated frontier half the time and
   Terra's reviews pay the pounds (Terra is needed for that pay: Codex is at 77 of the 80 cap until 11-04 19:11, so either raise the
   cap or wait). The hands have watched 5 pounds and about 120 stake-top visits; random practice draws cannot keep Mario on the top.
2. Let the hands act inside the gated frontier half the time (learning compounds within the run), as the B1 card for Q4. The hands
   trained only from watching (A4-run2 -> A5-run) did not improve (frontier 16/48 -> 12/48): they need to act where they learn.
3. Keep the habit frozen; never train it (R314's drift).

## Housekeeping

- Old L-series active-run records still need `scripts/lab.py stop` (their results exist).
- A0-world8 matches and maps: runs/lab/aim-closure/20261101/. Codex meter 76 of 80 (D031 cap) until 11-04 19:11: after A5-run,
  Terra's reviews must pause or be cut until the reset unless the owner raises the cap.
