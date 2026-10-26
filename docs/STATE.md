# State (branch `core`, 2026-10-25)

Read `AGENTS.md` (the charter) first, then `lab/QUESTION.md`. The full history is in `runs/review_2026-10-25/`: `REPORT.md`
covers why nothing learned, and `CATALOGUE.md` lists all 50 architectures. The last long state file is
`s4-int:docs/STATE.md` at 664f96d (830 lines). Keep this file under 80 lines. Results go to `lab/results.jsonl`, not here.

## Where the project stands

- No learned policy has taken a star. Learning from own experience worked only for frequent, self-sensed events (R001-R010).
  Every precise act at the Chain Chomp post came from authored code (R012, R013).
- Charter ratified 10-25 (D011). **Q1 was superseded by the owner at 19:09 (D014).** Its replacement **Q2** (rung B1,
  red-teamed by four lenses, opened by the owner 10-25, D015) asks whether, from power-on, a learner paid by its own sensed
  level changes and deaths takes the agent further into the game than its frozen parent and a shuffled twin. C0' comes first.
- **f5_dyn cannot be Q2's parent or frozen arm (R034, CI).** Its pointer was distilled from Sol answers asked under the 10-16
  per-star objective line, and thinker off its castle entries are mostly the drowning warp (1 of 24 bodies before the first
  death, 11 at any time). The owner chose f5_sol goals, accepted Dyn, and a fresh Sol-labelled lives head (D016).
- Carried over from Q1's C0 and C2a setup (R030-R033, D013):
  - `scripts/landings.py`: raised landings per jump 0.038 in the pilot, by site 0.083 (castle painting room), 0.024 (BoB lift
    pit), 0.001 (castle grounds). Its online `Stream` equals it (350/350).
  - `f5_dyn` restored as `couch/agent/hands.py`, matching the audit: castle 7/12, course 4/12 in 20 min, H5 met (R032; a
    reference read only, R034). 16 bodies per process meet H5 on the live path. `jepa_v2` never leaves the castle grounds (R031).
  - `couch/agent/land.py`: an oracle-paid head on Dyn's imagined chunks that biases the planner (`--oracle`, diagnostic).
  - Lock-step runs about 43 game body-hours per wall-hour at 16 bodies per process.
  - **Site drifts with play time.** After 13-69 game-minutes some bodies reach the courtyard and land on its walkways about
    100 times each. Both learning arms hit 7-10x the frozen rate, the shuffled one higher. Read progress only on frozen
    checkpoints of fixed length from power-on.
- The progress learner's design (goal head with SARSA over a life, chunk head, own arrival and death senses, Route stages
  for evaluation only) is in `lab/QUESTION.md`.

## What exists and is measured (use it; do not rebuild it)

- **Fleets.** Headless lock-step SM64 fleet: about 8,600 env-steps/s bare, about 1,100/s per GPU with the encoder. Real-time
  fleet (protocol v5). ViZDoom adapter (`couch/adapter/doom.py`), never trained on.
- **Perception.** Frozen DINOv3 ViT-B/16 tokens (PCA-64). Position is decodable from one frame; raw retrieval is view-bound
  (R011).
- **Controls.** Dyn f5 (baseline `f5_dyn`): walking learned by experiment (R008); a random-shooting planner over coherent chunks
  toward the distilled pointer's screen goals. Its thinker-off path runs on `core` through `couch/agent/hands.py`
  (`--learner runs/hands/f5/dyn.pt --learner-module couch.agent.hands`; R032).
- **Landing evaluator** (`scripts/landings.py`, evaluation only): a jump from land that lands 60 u up on an object or a step
  (game collision meshes) and stays 0.5 s. Two 24+24 check sheets agreed with the film 96/96 (R030).
- **World model.** JEPA v2 (baseline `jepa_v2`) is action-conditioned at 1-2 s (R010). Its live planner wiring never steered
  (R022).
- **Senses an agent may load** (no telemetry in labels, thresholds or selection): the lives reader (0.963 / 0.981), coins (39/40
  by eye; `runs/s5/loopon/VERIFY.md`), Dyn's air/stand from its foot head (it marks the ground under an elevated body, not the
  feet).
- **Not loadable until rebuilt as in `runs/s5/PROVENANCE.md`:**
  - self-sensed deaths (precision 1.0, recall 0.96-0.99), because the stored bits were admitted by telemetry precision;
  - hits (student.pt from local-Qwen labels, precision 0.83, recall 0.73), because the live decoder defaults were tuned on
    telemetry; revert to the pre-tune settings;
  - relative height (Spearman 0.79), because it was measured with the diagnostic-only avatar.npz and the run43 prototype.
- **Excluded as telemetry-contaminated** (`runs/s5/PROVENANCE.md`): crl_F, hurt8, the hit-decoder defaults, the run43 prototype,
  and the WM2 lineage trained on placed starts.
- **Stores.** About 1.65 TB of own play. The clean list is `runs/s5/learner/CLEAN_STORES.json` (13 stores, 732k rows, 740
  body-hours).
- **Thinker.** Codex CLI (Sol, Astra, Luna), about 8 s per answer, rate-limited. The local vLLM on the PRO 5000 is shut off; do
  not restart it.

## Open defects (fix before relying on the measurement)

- `scripts/lab.py launch` snapshots lack `runs/` (it holds two tracked files, so the link is skipped) and the `extern/sm64-port`
  submodule. Card commands must name `runs/` paths absolutely; `scripts/landings.py` reads the meshes from the main checkout.
  Fixing the launcher needs the owner's decision (`scripts/lab.py` is protected).
- `scripts/lab.py`'s prompt log counts cross-session messages and session-start briefs as the owner's words, and drops his
  words when a system notice precedes them (10-25). Fixing it needs his decision; meanwhile his terminal (D015, D016) is reliable.
- Real-time replay logs the chosen pads, not the acknowledged ones; real-time learning needs acks or a delay model.
- Every result before 10-02 rests on documents only; the raw data is gone.
- `couch/tests/test_adapter_sm64.py::test_close_quits_and_releases_lease` fails only inside the full suite (passes 5/5
  alone): a race in its fake socket, untouched since 2b0355d.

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
