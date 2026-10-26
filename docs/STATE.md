# State (branch `core`, 2026-10-25)

Read `AGENTS.md` (the charter) first, then `lab/QUESTION.md`. History: `runs/review_2026-10-25/` (`REPORT.md` on why nothing
learned, `CATALOGUE.md` with all 50 architectures); the last long state file is `s4-int:docs/STATE.md` at 664f96d. Keep this
file under 80 lines. Results go to `lab/results.jsonl`, not here.

## Where the project stands

- No learned policy has taken a star. Learning from own experience worked only for frequent, self-sensed events (R001-R010).
  Every precise act at the Chain Chomp post came from authored code (R012, R013).
- Charter ratified 10-25 (D011). Q1 was superseded (D014). **Q2** (rung B1, opened 10-25, D015) asks whether, from power-on, a
  learner paid by its own sensed level changes and deaths takes the agent further than its frozen parent and a shuffled twin.
- **f5_dyn is a reference read only (R034, CI):** its pointer came from Sol answers under a per-star objective line. The owner
  chose f5_sol goals, accepted Dyn, and a fresh Sol-labelled lives head (D016).
- From Q1 (R030-R033): `scripts/landings.py`, `couch/agent/hands.py` (f5's hands), `couch/agent/land.py` (chunk head).

## Q2's C0' instruments (10-25; cards in `lab/cards/`)

- **Done.** a: `scripts/ladder.py`, the f5_dyn reference row (R035). e: `restart_every`, H5 at 2 x 16 real-time bodies
  (R037; fleet p99 touches 98-99 ms). b: `scripts/senses.py` (R038 PP; star rule off, 554 false rises). d, f5_free's base
  read (R039 VN): castle 14/32 (0 before the first death), painting room 5/32, BoB 3/32; gamma 180 s.
- **10-25 night (session d5d5e7fd).** D008 brief frozen by the owner (sha256 e154275c, 1,615 words). f5_sol passes (R043 SP):
  Sol pointed on the brief alone (2,115 answers, 0.4% name a course or star), head hit48 0.604 vs 0.116 shuffled, 0.108 mean
  heatmap (`runs/lab/Q2-C0c-sol/20261025-215819/head_final.pt`). Fresh lives head (R041 SP, 0.998 vs 0.906, digit 1 9/9):
  `--lives runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt`. Scene rule revised (luminance dark, scene just left is
  visited): uncapped on fresh play (R044: leak 0.12, miss 0); death rule's floor case for game overs (R044, R046).
  Learner `couch/agent/climb.py` (R040, R042). Some game overs segfault the game (rc -11), which restarts in place.
- **f5_sol base read (R045 SP):** painting room 8/32 (2 before the first death), castle 11/32 (3 before; f5_free 0), BoB 0
  (0 of 236 painting jumps). Q2 under f5_sol: frontier the painting room, any-arrival form, 80 bodies per arm, gamma 64 s.
- **C0'-f (R046 PP).** Parent `q2_parent_sol` in `lab/baselines.json` (beta 1.93, tau 64.4, no cap). The trace closes one
  decision end to end; floor case 60/60 deaths, none paid. H5 fixed (R047 SP, 12bc74a: disk writes off the loop's main
  thread; fleet p99 at most 77.7 ms at 2 x 16). Learned Q changed ~1% of greedy goals after 19 body-h (19 paid decisions);
  chunk-head AUC 0.998 looks like scene, not choice; lock-step 48 game body-h per wall-hour per process.
- **Game overs** restart that game from own senses (7563bfb; floor-case death -> per-body restart, lock-step and real time).
  R048 SP: C1's exact command re-traced (online = offline 16/16 per arm); no game over in 15 body-h, so that path is unit-tested.
- **C1 launched 10-26** on the owner's go-ahead (00:03): `lab/cards/Q2-C1-learn.md`, run dir `runs/lab/Q2-C1-learn/`. First window
  at the 25 h checkpoint (about 33 min in); verdict by `scripts/c1score.py` after the reads (about 17 h). Then STATE and report.
- **What Q2's text misses.** The ladder's health-only death rule misses some drownings that own sense catches (4 in R038),
  and a pit death lowers lives but not health (`WARP_OP_WARP_FLOOR`). Lives drop when Mario lands from the death exit, 1-2 s
  after the fade in BoB. Castle doors between areas fade and most f5_free arrivals are castle rooms, so a level-id truth
  undercounts new places. Two-class Otsu merged different rooms; c = 0.1252 is three-class Otsu's lower threshold. A game over
  never lowers the lives count (floor case, R044); afterwards the body sits on PRESS START, which the chunks never press.

## What exists and is measured (use it; do not rebuild it)

- **Fleets.** Lock-step SM64 fleet (about 8,600 env-steps/s bare, 1,100/s per GPU with the encoder; `restart_every`),
  real-time fleet (protocol v5), ViZDoom adapter (`couch/adapter/doom.py`, never trained on).
- **Perception.** Frozen DINOv3 ViT-B/16 tokens (PCA-64); position decodes from one frame, retrieval is view-bound (R011).
- **Controls.** Dyn f5 (baseline `f5_dyn`): walking learned by experiment (R008); a random-shooting planner over coherent
  chunks toward screen goals (`--learner runs/hands/f5/dyn.pt --learner-module couch.agent.hands --goals free|<pointer.pt>`).
- **Evaluators** (telemetry, evaluation only): landings (R030, 96/96 on the film), the ladder with painting jumps (R035, R039),
  the own-sense scorer (R038).
- **World model.** JEPA v2 (baseline `jepa_v2`) is action-conditioned at 1-2 s (R010); its live planner never steered (R022).- **Senses an agent may load** (no telemetry in labels, thresholds or selection): lives (R041's Sol-labelled head; reader_v8
  misreads the digit 1), coins (39/40 by eye; `runs/s5/loopon/VERIFY.md`), Dyn's foot head (it marks the ground under an elevated body).
- **Not loadable until rebuilt as in `runs/s5/PROVENANCE.md`:** self-sensed deaths (stored bits admitted by telemetry
  precision), hits (student.pt from local-Qwen labels; decoder defaults tuned on telemetry), relative height (measured with
  the diagnostic-only avatar.npz). Excluded as telemetry-contaminated: crl_F, hurt8, the hit-decoder defaults, the run43
  prototype, and the WM2 lineage trained on placed starts.
- **Stores.** About 1.65 TB of own play; the clean list is `runs/s5/learner/CLEAN_STORES.json` (13 stores, 740 body-hours).

## Open defects (fix before relying on the measurement)

- `scripts/lab.py launch` snapshots lack `runs/` and the `extern/sm64-port` submodule: card commands name `runs/` paths
  absolutely, and `scripts/landings.py` reads the meshes from the main checkout. Fixing it needs the owner.
- Owner quotes are checked against Claude Code's transcripts (origin human), not the prompt log (D017, R036). Not yet attacked:
  terminal spoofing and guard bypass (both red-team lenses were stopped). A deliberate agent can still forge files; say so.
- Real-time replay logs the chosen pads, not the acknowledged ones; real-time learning needs acks or a delay model.
- Every result before 10-02 rests on documents only; the raw data is gone.
- `test_adapter_sm64.py::test_close_quits_and_releases_lease` fails now and then in the full suite (a fake-socket race).

## Lessons with evidence (run `scripts/lab.py prior` before contradicting one)

- Value and consequence heads trained on logged play learn the scene, not the choice, unless the outcome is frequent in that
  play (FAILED.md, "The rule these entries teach").
- Harm-only objectives buy avoidance, not progress (R015).
- Appearance novelty is farmed through the camera (R019). Temporal-distance novelty is not farmed, but it is undirected (R020).
- Per-tick sampling at temperature 1 destroys behaviour the policy's mode holds. Use coherent chunks (FAILED.md, "Dithering").
- Drowning respawns Mario at the castle door, so score door-before-death. The route scorer counts a death only when health
  crosses below 0x100 with a nonzero action (fixed 10-25, fa974eb; f5 re-scored 12/12 before death, as in R026).
- One VLM "yes" over a candidate stream that is 99% wrong is not identity (FAILED.md, run41 identify looks).
- On-policy fine-tuning on a narrow target overwrote unpaid skills (R014; FAILED.md, "PPO on the one network").
