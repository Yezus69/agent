# State (branch `core`, 2026-10-25)

Read `AGENTS.md` (the charter) first, then `lab/QUESTION.md`. The full history is in `runs/review_2026-10-25/`: `REPORT.md`
covers why nothing learned, and `CATALOGUE.md` lists all 50 architectures. The last long state file is
`s4-int:docs/STATE.md` at 664f96d (830 lines). Keep this file under 80 lines. Results go to `lab/results.jsonl`, not here.

## Where the project stands

- No learned policy has taken a star. Learning from own experience worked only for frequent, self-sensed events (R001-R010).
  Every precise act at the Chain Chomp post came from authored code (R012, R013).
- The charter was ratified on 10-25 (D011). The protected question Q1 (rung B0) is open since 10-25 (D012): can a learner here
  improve a precise, object-relative act from its outcomes, and is the sense or the learner the block?
- C0 (instruments) ran on 10-25. Q1's base rate is R030: 0.038 raised landings per jump from land (138 of 3,607) in the
  pilot's clean run, under the frozen evaluator `scripts/landings.py`. It depends on the site: 0.083 in the castle painting
  room, 0.024 in BoB's lift pit, 0.001 on the castle grounds. The provisional 0.08 counted slopes, short stays and lift rides.
  Supply and latency on core's live path (R031): 16 bodies per process meet H5 (10.0 decisions per second per body, 0.08% of
  boundaries held, capture-to-pad p99 at most 64 ms, fleet counter at most 94 ms) with 708 jumps from land per body-hour. All
  those jumps were on the castle grounds and none was a raised landing (0 of 2,332). The planner was idle (no goals), so a
  C2 learner's own compute is not covered.
- **Q1 was superseded by the owner at 19:09 (D014).** The progress question replaces it once red-teamed. The landing-skill
  C2a plan was dropped and not launched. What its setup left on `core` (D013, R032, R033):
  - `f5_dyn` restored as `couch/agent/hands.py`, matching the audit: castle 7/12, course 4/12, 0.0017 raised landings per
    jump, H5 met at 12 bodies. `jepa_v2` never leaves the castle grounds (R031).
  - The online evaluator `scripts/landings.Stream` equals the offline one (350/350). `couch/agent/land.py` is an
    oracle-paid landing head on Dyn's imagined chunks (`drive.py --oracle`, diagnostic only).
  - Lock-step runs about 43 game body-hours per wall-hour at 16 bodies per process.
  - **Site drifts with play time.** After 13-69 game-minutes some bodies reach the courtyard and land on its walkways about
    100 times each. Both learning arms reached 0.012-0.016 raised landings per jump against 0.0017 frozen, the shuffled twin
    higher. Read progress only on frozen checkpoints of fixed length from power-on.

## What exists and is measured (use it; do not rebuild it)

- **Fleets.** Headless lock-step SM64 fleet: about 8,600 env-steps/s bare, about 1,100/s per GPU with the encoder. Real-time
  fleet (protocol v5). ViZDoom adapter (`couch/adapter/doom.py`), never trained on.
- **Perception.** Frozen DINOv3 ViT-B/16 tokens (PCA-64). Position is decodable from one frame; raw retrieval is view-bound
  (R011).
- **Controls.** Dyn f5 (baseline `f5_dyn`): walking learned by experiment (R008); a random-shooting planner over coherent chunks
  toward the distilled pointer's screen goals. Its thinker-off path runs on `core` through `couch/agent/hands.py`
  (`--learner runs/hands/f5/dyn.pt --learner-module couch.agent.hands`; R032).
- **Q1's evaluator** (`scripts/landings.py`, evaluation only, never read by the agent). An attempt is a jump from land; falls
  and knockbacks are not attempts. A success lands at least 60 u above the take-off floor and stays there 0.5 s, on an object
  or a step (game collision meshes from `extern/sm64-port`). Two 24+24 check sheets agreed with the film 96/96 (R030).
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
