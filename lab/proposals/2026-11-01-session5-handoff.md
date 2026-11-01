# Handoff 2026-11-01 (session 4 -> 5): the thinker now directs the hands' buttons; place is not the blocker at the post

Read first: this file, docs/STATE.md, results R325-R328, lab/cards/A3-run.md, and the two films named below.

## What this session measured (11-01 11:50-14:40 CST)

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
6. **A3-run (R328):** FILL IN.

## What I believe the path to the first star is (judgement)

- The success generator: a habit that reaches the post + the thinker's buttons practised only at the thinker's frontier (gate) +
  Terra's relabel paying stake-top, pounds and the release. The stake films show the remaining detail: Mario climbs onto the stake and
  the habit's running stick takes him off within 2 ticks, or jumps over it with no Z at the top. Still chunks with A+Z on the top and
  running jumps with A-then-Z over the post are exactly the practice draws.
- Then learning: the hands (AWR on everything executed) must take the act over where no practice is drawn (B2/B5; D005 does not
  apply: practice draws the agent's own chunks, but the buttons come from the thinker, so report thinker buttons on and off).
- Then the star: after a release the star sits behind the broken gate; Terra will name it; the habit will not walk there. That last
  leg needs the hands acting at the frontier.

## Next (for the owner to choose)

1. A4-run: A3-run plus `--gate 1`, 90 minutes, then the hands' frozen read with and without Terra's buttons.
2. Let the hands act inside the gated frontier half the time (learning compounds within the run), as the B1 card for Q4.
3. Keep the habit frozen; never train it (R314's drift).

## Housekeeping

- Old L-series active-run records still need `scripts/lab.py stop` (their results exist).
- A0-world8 matches and maps: runs/lab/aim-closure/20261101/. Codex meter 72 of 80 until 11-04 19:11.
