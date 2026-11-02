# State (core, 2026-11-01 21:40 CST): five pounds on the Chain Chomp's post today (R328-R335), never two in a life; nothing running

- **Distance to the bar:** 0 of 120 stars; five ground pounds on the Chain Chomp's post today (R328, R330, R333, R335), never two in
  one life (a release needs three). Q4 [B1], day 3,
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
- **A4-run2 (R330, PP):** practice gated by a readout of Terra's own ratings (top 12% of rated frames; R329 fixed its bar): 2 pounds on
  the post top (1 per 29 course body-h; climb on, stand, jump, Z), practice 99.9% in the course, frozen walk unchanged by practice, but
  practice on only 29% of the time beside the post and Mario walks off after each pound. Hands alone: frontier 16/48 (habit 20).
- **A5-run (R331, VN):** drilling each move three times: no pound on the top in 58 course body-h. Practice was on during only 13% of
  stake-top ticks, because practice halts the habit's approach (the gate itself opens 86% of the time beside the post; R331's "shrunk
  bar" explanation was wrong: the bar on predictions is 35.5 vs 36.0 on ratings; see the handoff).
- **R332 (A5-senses, SP):** the Aim driver never fed L9's habit its scalar senses; fed them (89440fed) its frozen walk recovers (course
  before a first death 35/48 vs 27, deaths 27 vs 38).
- **R333 (A6-run, BR):** with Terra off the gate went stale and practice never ran beside the post; the habit (senses back) pounded
  the post once by itself, then walked off and pounded the grass twice within 2.3 s - two short of a release. Fixed: --world-reload 0.
- **R334 (A7-run, VN):** committed stand-or-move practice periods kept bodies away from the post (0.65 s per course body-h within
  150 u), no pound. Practice versus approach is the open trade-off (handoff: "Practice versus approach").
- **R335 (A8-run, VN):** the gate narrowed to the top 4% restored the approach (2.1 s per course body-h within 150 u) and gave 34
  stake-top episodes, but 1 pound on the top. Day total: 5 pounds on the post top in about 400 course body-h, never two in a life.
- **Nothing is running.** Next (owner's choice, handoff "Next"): the hands act in the gated frontier and Terra's pay teaches them the
  pound - needs Terra (Codex 77 of 80 until 11-04 19:11).

## The system now (scripts/aim.py, couch/agent/aim.py; 29 tests in couch/tests/test_aim.py)

- Frozen habit (any own checkpoint, `--habit`) plays; world model on GPU0 and hands on GPU1 learn all run; Terra reviews lives,
  relabels pay, names targets with a practise phrase and buttons.
- `--practice-repeat N`: each drawn practice move is played N times in a row.
- `--go 0`: no search. A body practises the buttons of the nearest of Terra's 8 newest targets; a moving chunk keeps the habit's stick.
- `--gate 1` (`--gate-share 0.12`, `--rated-from`): practise only where a ridge readout of the world model on Terra's own per-frame ratings is at or above
  Terra's median life peak (offline: held-out rank 0.69 on A3-trace2, 0.91 on A3-run; opens only in the course).
- The search path (`--go 1`) is kept but off: R323 and R325 show it cannot steer.
- Fits read replays from the file (one shared page cache), so three fits run at once (A0-world8 used all three GPUs).

## Known holes (next)

1. Practice is on only 13% of stake-top ticks although the gate opens 86% of the time beside the post: practice halts the habit's
   approach (frozen within 300 u 7/48 with practice, 12/48 without). Next: buttons-only practice on the habit's stick, or a duty cycle.
2. After a pound the habit's stick carries Mario off the top; drilling did not help (R331); the hands must learn it by acting.
3. The habit played without its scalar senses in A3-A5 (fixed 89440fed; R332: walk recovers).
4. The last leg after a release (the star behind the gate) needs a learned policy at the frontier: the hands acting there.

## Retained states

- Baselines: q4_parent (R237), q4_c1_learn (R241), q4_pay_learn (R262), squirrel_practice_castle (R177).
- Runs: L8-run, L9-run (ckpt_u234059.pt = the 120-minute checkpoint used as habit), A0-world*, A1-trace*, A2-run, A3-trace*, A3-run,
  A4-run*, A5-run, A5-senses, A6-run, A7-run, A8-run (latest hands and world model: runs/lab/A8-run/20261101-201802/aim).
- Cross-life matches: runs/lab/aim-closure/20261101/. Codex meter 77 of 80 until 11-04 19:11. Disk about 570 GB free.
