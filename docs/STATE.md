# State (core, 2026-11-02 22:40 CST): 4 live hours learned survival, not progress (R359, R361); no long runs (owner 22:24)

- **Distance to the bar:** 0 of 120 stars. Frozen Mario walks into Bob-omb Battlefield and reaches the Chain Chomp's area (frontier)
  in about a third of lives from power-on; no pound on the post in any frozen read or in 420 body-hours of O3-run's training play
  (five ever, R328-R335, via Terra's buttons on L9's habit). Q4 [B1] closes 11-06.

## The owner's direction (11-02)

- A complete system is every part learning together by backprop inside the run; only DINOv3 stays frozen (a prior). Terra runs
  inside every long run. Simpler and unified; it must keep getting better at the game and carry to harder games (Diablo).
- Scale ("scaling laws are real"), planning by search ("we all plan and search"), a world model whose horizon helps.
- Evening: "if frozen run doesn't demonstrate better game play or even training of 4 hrs then we will have to stop the long run".
  22:24: "no long runs! i want to see the results". No long run starts without his word. Memory:
  feedback-unified-learning-system-2026-11-02.

## The system: one (lab/proposals/2026-11-02-one.md, v3 in lab/proposals/2026-11-02-one-v3.md)

- couch/agent/one.py: frozen DINOv3 tokens -> conv encoder -> causal transformer over 25.6 s (ALiBi) -> heads: choice, two values
  cross-fitted by body parity, pay, death, pain, Terra's progress, senses; 0.3-s dynamics trained by unrolling 5.1 s; decoder.
  Planner (v3): 64 candidates from the policy, imagined 3 s, scored by pay and end value, selected in units of 2x the agent's own
  running typical imagined spread; every body plans; the stored lesson is the policy reweighted per stick cell and button.
  Policy: cross-fitted advantage on exact returns, median-centred, weight exp(A/sd) - 1, plus a KL to the stored lesson.
- scripts/one.py: teacher / fit / eval (offline) and the live loop: senses, Terra inside the run (reviews, relabel above its carried
  bar, zoomed events, buttons as planner proposals, notebook, ratings), reserve, saves per body, 20-min restarts, a learner process.
- scripts/one_surgery.py: per-part weight change and gradient pull, heads on own frames, executed-vs-shuffled AUC by horizon,
  credit before pay vs random. couch/tests/test_one.py: 140 passed, 3 skipped (each fix has a test that fails on the old code).

## Tonight's record

- R356 (fixed learner re-trace SP), R357 (v3 smoke SP).
- R358 (O4-read SP): on O3-run's final network, v3 search reaches the frontier in 25 of 48 lives (s9001) against 14 with the
  policy alone (p 0.02) and 13-18 with the old search; 7.5 s of imagination no better than 3 s.
- R359 (O3-run UP: 209 of 300 planned body-hours, read in full, old search on every body, 4 seeds x 48 lives):
  frontier learn 66 / start 71 / Terra off 32 / L9 habit 79; deaths 48 / 100 / 30 / 119; castle before death 135 / 122 / 136 / 135;
  pounds on the post 0 everywhere. Learning bought survival (grounds deaths 60 -> 20), not progress. Without Terra the same learning
  left the frontier (training course deaths per course body-hour 2.7 -> 0.6, time near the post halved); with Terra it kept going
  there and kept dying there (course deaths flat at about 2.5). The s9001 curve is flat within read noise (12-24 of 48).
- R360 (O4-fit VN): the 122M network fitted 96 min (48k updates) loses to the live 28M (110k updates) on every gate (5.1-s AUC
  0.79 vs 0.89, value 0.26 vs 0.32). Not compute-matched; S stays.
- Dig (owner 22:45, recorded play only; post_dig_*.json in O3-run's dir): Mario spends 0.11% of his course time within 300 u of
  the post; visits last 0.6 s and end by walking away (657 of 681), not by the chomp (3 of 412 course deaths there); 109 s from
  course entry to the post; 48 ground pounds per course-hour, none on the post (1 within 150 u); Terra names Z in 38% of its button
  answers, but the planner's importance weights cancel its suggestions while the world model is indifferent (R354's fix).
- Surgery on O3-run (pooled): value correlation 0.97 (control 0.91), credit before Terra's pay +0.42-0.46 vs random +0.12.
- Film: runs/lab/O3-run/20261102-160902/film_s9001_bodies0-3.mp4 (start | after 4 h old search | after 4 h new search).

## Running and next

- R361 (O4-seeds PP): v3 search on o3_learn reaches the frontier in 84 of 192 vs 66 with the old search (p 0.038), but on the
  three seeds after the discovery seed only 59 vs 53 of 144 (p 0.27). With v3 on both, 4 h of learning vs the start: castle before
  death 162 vs 106, deaths 34 vs 111, stake tops 10 vs 1, frontier 84 vs 79 (p 0.34). Survival learned; progress not; no pounds.
  Parallel squirrel_watch reads must be staggered (--delay): started together they pick the same game ports and hang.
- Nothing running (22:35).
- Built and traced but not run: O4-trace (the complete system's long-run command for 20 min; dry run passed). The Codex meter was
  94 at O3-run's end; Terra stops at 98, so any run with Terra needs the owner's reset first.
- Open question for the owner: what runs next (no long runs).

## Repo and data

- Python trimmed 49,312 -> about 13,500 lines (tag pre-core-trim-2026-11-02 holds everything removed). squirrel stays (it hosts
  L9 for the teacher pass and the baseline reads).
- runs/core holds what the system loads and the record keeps: baselines (hash-verified; lab/baselines.json points here), L8/L9
  replays, sense readers, token projection, Terra's notebook and bar, game saves, lab state. Deleting the rest of runs/ (about
  2.9 TB) waits for the owner's override naming the paths (charter protocol 7).
