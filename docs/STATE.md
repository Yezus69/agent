# State (core, 2026-11-01 14:30 CST): first pound on the post (R328); the thinker directs the hands' buttons; A4-run running

- **Distance to the bar:** 0 of 120 stars; one ground pound on the Chain Chomp's post by the learning system (R328; a release needs 3 in a life). Q4 [B1], day 3,
  closes 11-06. Handoff: lab/proposals/2026-11-01-session5-handoff.md (session 4 of 11-01).
- **R325 (A0-world8, VN):** the agent's own play holds precise cross-life matches (482k, 99% within 300 u; scripts/aim_closure.py), but
  as world-model labels they leave fine place (0.739) and steering (0.230) at R319's level, equal to a shuffled control. Steering is
  limited by the embedding, not the prediction: with the true next frame it is 0.27 (0.45 near the post, 0.28-0.34 inside one life).
  The post area's frames are dominated by the moving Chomp and are sparse, so place matching fails exactly at the frontier.
- **The act is not precise; the choice is missing:** in L8, L9 and A2 a jump started within 150 u of the post reached the stake top
  8 times in 25 (ledge grab), but the policy jumped there once per 18 s and spent 0.3-1.6 s per course body-hour there, and never
  pressed Z on or over the top. Films: Mario climbs on, the habit's running stick takes him off in 2 ticks.
- **R327 (A3-trace2, VN):** Terra's reviews now return "buttons" per target (A, Z, A+Z for all 8 stake targets); with `--go 0` the
  search is off and practice plays own library chunks with Terra's buttons near Terra's targets. Two limits: the world model's
  region fired mostly elsewhere (1.2% of practice within 1,000 u of the post; frozen walk broke, course 24/48), and the parent habit
  barely reaches the post (0.14 s per course body-hour within 150 u).
- **A3-run (R328, PP): the first ground pound on the post by the learning system** (body 0, 23 min: double jump to 21 u above the stake,
  Z, the post sank; film runs/lab/A3-run/20261101-131318/first_pound_b0_t35730.jpg). L9's 120-minute checkpoint as habit: 2.6 s per
  course body-h within 150 u, 21 stake-top episodes, 57 pounds within 300 u (L8+L9: 0), 1 on the top. Practice was on only a quarter
  of the time beside the post; the frozen system broke the walk (castle 28/48); the hands alone reach within 300 u in 7/48 lives.
- **A4-run (running since 14:21, read about 16:05):** the same with practice gated by Terra's own ratings (offline on A3-run: held-out
  rank 0.91, opens 11.5% of frames, all in the course, 75-82% of the time within 150-300 u of the post).

## The system now (scripts/aim.py, couch/agent/aim.py; 29 tests in couch/tests/test_aim.py)

- Frozen habit (any own checkpoint, `--habit`) plays; world model on GPU0 and hands on GPU1 learn all run; Terra reviews lives,
  relabels pay, names targets with a practise phrase and buttons.
- `--go 0`: no search. A body practises the buttons of the nearest of Terra's 8 newest targets; a moving chunk keeps the habit's stick.
- `--gate 1` (running in A4-run): practise only where a ridge readout of the world model on Terra's own per-frame ratings is at or above
  Terra's median life peak (offline: held-out rank 0.69 on A3-trace2, 0.91 on A3-run; opens only in the course).
- The search path (`--go 1`) is kept but off: R323 and R325 show it cannot steer.
- Fits read replays from the file (one shared page cache), so three fits run at once (A0-world8 used all three GPUs).

## Known holes (next)

1. Practice must be on when a body is beside the post (A3-run: 24-26%) - A4-run tests the rating gate.
2. On the stake top the habit's stick carries Mario off; still A+Z chunks are the practice draws that pound.
3. The last leg after a release (the star behind the gate) needs a learned policy at the frontier: the hands acting there.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: L8-run, L9-run (ckpt_u234059.pt = the 120-minute checkpoint used as habit), A0-world*, A1-trace*, A2-run, A3-trace*, A3-run.
- Cross-life matches: runs/lab/aim-closure/20261101/. Codex meter 75 of 80 until 11-04 19:11. Disk about 570 GB free.
