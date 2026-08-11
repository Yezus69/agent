# SM64 agent — session bootstrap (repo refocus 2026-08-11)

## Read first
1. `docs/architecture-v3-2026-08-11.md` — the single source of truth:
   mission, rings, the learner-in-the-loop design, milestones M0-M5,
   and the complete 10-rule process. When this file and the
   architecture disagree, the architecture wins.
2. `docs/findings.md` — validated empirical facts and operational
   traps. Binding. Do not re-run experiments it already answers.

## Mission (one line)
A general agent that LEARNS to play games from pixels and beats them:
learned policy trained by RL on ring-2 telemetry reward in savestate
practice, claims earned on fresh boots acting from pixels only.
Priors allowed: DINO, Gemma. No hand-written routes or per-star
rewards. Game-specific code lives only in the per-game adapter.

## State (2026-08-11 — REPO REFOCUSED, M0 NEXT)
- Repo reset this date: v2 architecture, its process law (Sol-review
  gates, preregistration/audit ceremony, evidence commits), 61
  ceremony/dead-end modules, and all phase reports deleted. Full old
  history in a verified git bundle on this machine only (not pushed):
  `C:\Users\Asav\source\repos\agent-history-2026-08-11.bundle`.
  Fresh git history starts at the refocus commit.
- No learned motor policy has ever controlled the game. M0 (substrate
  measurement: emulator throughput, savestate latency, reset
  reliability, reward adapter) is the next work order — architecture
  §13.
- Green command:
  `.venv/Scripts/python.exe scripts/core/tests/run_all.py`
  → "ALL GOLDEN TESTS PASS (18 suites)".
- No live fleet runs without Asav's explicit go. STOP discipline per
  findings.md.

## What exists (all import-verified 2026-08-11)
- `src/sm64rl/` — env substrate: `sm64rl.env` package with
  EnvironmentPool (multi-instance, pipelined), savestates,
  telemetry-v1 wire, process factory.
- `extern/sm64-port` (pinned submodule) + `scripts/patches/` +
  `scripts/build_sm64_port.ps1` — native game build.
- `scripts/core/` — 41 modules:
  - Learner-adjacent substrate: features.py (frozen DINO retina),
    episodes.py, chunk_actions.py, harness.py.
  - Evaluator instruments: eye.py (+eye_probe), hudread.py,
    screenread.py, livesdigit.py, milestone_detect.py, judge.py,
    vlm.py.
  - Director substrate (generic): taskstate.py, options.py,
    operators.py, planner.py, registries.py, buckets.py, goals.py,
    chains.py, sketches.py, elicit.py, scheduler.py.
  - Scripted BASELINE + reset plumbing (frozen, labeled): attempt2.py,
    entrychain.py, director.py, servo2.py (+servo2_analyze),
    point_live.py, point_distill.py, vmhop.py, p1config.py.
  - Retained instruments/trainers: atlas2.py, place.py, place_head.py,
    evs.py, evs_mint2.py, odometer.py, overnight1.py, pilot2.py,
    pilot2_train.py.
  - tests/ — 18 golden suites + run_all.py.
- `.venv` = main env (REQUIRED for all python). `.venv-vlm26` = VLM
  runtime env.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- runs/core/ (3.3G) + runs/phase1/ (8.3G): feature episodes,
  keyframes, telemetry truth logs (npz schema in episodes.py).
- runs/phase1b/ (65M): atlas2, place-head checkpoints, landmark
  labels.
- runs/phase1c/ (29G): 36k control-rate JPEGs + pose-pair corpus;
  57k distill labels + detector v1-v4 checkpoints; standing STOP
  file.
- runs/phase2/ (6.6G): eye-v1.pt + gates, 70-node keyframe store,
  112 replayable boot logs incl. the 161k-tick castle-interior
  corpus.

## Doc discipline
CLAUDE.md carries only: dated state, what exists, data inventory.
Architecture and rules live in the v3 doc; lessons live in
findings.md; history lives in the bundle. Update by REPLACEMENT —
delete superseded lines. Before ending any session that changed
state: rewrite State here, run the green command, commit.
