# Charter

## The Goal

Build one general agent that learns to play any video game from raw pixels, controller inputs, and a manual-style text brief — and surpasses humans given enough compute. SM64 is the current test bed; the same system must work on Elden Ring, GTA 6, Bloodborne-style bosses, real-time online shooters against humans, and ultimately sim-to-real robots where no human demonstration data exists.

- **True intelligence means learning speed:** how fast competence rises from the agent's own play, so each new task/star/game costs less than the last.
- **No brittle systems or hyperparameter tuning:** avoid hand-tuned constants and per-game heuristics. Rely only on fundamental universal truths and priors; leave everything else to neural networks and optimizers.
- **Developmental priors, not human gameplay crutches:** grow the agent's visual-motor brain from day-1 fundamentals toward the general physical and spatial competence an 8-year-old brings to any new game — continuously learning without continuous expert feedback.
- **Outgrow the teacher:** paid API LLMs may teach sparingly during training when cost-effective, their calls must fall as the agent learns, and the trained agent runs at zero API cost and surpasses both local and paid teachers through its own experience.

## Hard Constraints (Non-Negotiable)

- **H1 Pixels in, pad out.** Game telemetry (RAM, positions, internal health, level IDs) is for evaluation only. It never becomes an input, label, reward, threshold, checkpoint promotion signal, or data weight. HUD/counters read from screen pixels are the agent's own senses.
- **H2 General priors yes, target-task cheating no.** General pretrained open-weight models are wanted as the agent's developmental priors — including vision, 3D geometry, video-physics world models, language/VLMs, and general cross-game / cross-embodiment embodied/VLA priors (e.g., DINOv3, V-JEPA 2, NitroGen, generalist robot VLAs). Forbidden forever: target-game/target-task human demonstrations, walkthroughs, routes, teleoperation of the evaluated game/task, developer-written game solutions, and claiming zero-shot memorization without checking training contamination and proving fast learning / transfer on genuinely unseen games.
- **H3 Learn from own experience.** Allowed: own replay, imagination inside its own world model starting from remembered moments, and a thinker's own semantic diagnosis/milestone plans from its own play. Forbidden: LLM-synthesized heuristic RGB/color-threshold controller scripts (`toolsmith` / `sm64_evolve`, `D109`). Any training-time coaching/guidance counts only once compiled into shared neural weights and proven frozen without it.
- **H4 No restores and no placement.** The agent plays the game as a human does. No savestates, emulator restores, or placement (`WARP`, `SETPOS`, `binaries/diag`), even in training, even to states the agent itself reached. Only built-in game checkpoints, natural deaths, respawns, and game restarts.
- **H5 Real time.** The trained agent emits a controller pad at 10 Hz or faster without waiting for any slow model. Training may run faster than real time in lock-step, but nothing in the architecture may depend on stepping the game. Claims count only from frozen play paced in real time, with frame-to-pad latency reported.
- **H6 Same code for every game.** No per-game, per-course, or per-star logic. Per game there is only an adapter (frames in, pad out) and a manual-style text brief (goals, controls, moves, HUD, enemy types, general rules — never walkthroughs, routes, or coordinates). Rewards must be general (own deaths/hits, HUD counter changes, novelty/empowerment, teacher judgment of own clips).
- **H7 Zero paid LLM at test time (local models allowed).** Paid/API LLMs may be used sparingly during training when cost-effective (report calls per body-hour and cost, falling as the agent learns), with **zero paid LLM calls at test time** and no carried-over training notes/plans. Local models running on this workstation (`$0` marginal cost) ARE allowed at test time (e.g., async System-2 guidance) provided `H5` holds strictly (the controller emits pads at `>= 10 Hz` without blocking on any slow model).

## Measurement, Evidence & Honesty

- **Real-game frozen proof only:** only frozen real-time gameplay rates on real games count (compared against a frozen start baseline / control on new seeds, with denominators and retention reported). Losses, tests, and pretraining metrics are diagnostics, never the claim.
- **Look at the play:** inspect contact sheets/video before trusting any metric.
- **Never delete evidence:** keep `runs/`, checkpoints, saves, and `lab/{results,decisions}.jsonl` + `lab/baselines.json` (append-only). Keep diagnostic/surgery tools. Delete dead/brittle code before adding new code.
- **Think before burning compute:** read `docs/FAILED.md` and saved results first; falsify cheaply before launching long runs.
- **Honesty:** result first, blunt and concise. Separate fact (with source) from judgement. Say "I don't know" or "this will not work, because..." whenever true. Never agree against the evidence.

## Workstation & Hygiene

- Ubuntu 24.04, EPYC 9575F, 128 GB RAM, headless EGL. GPUs: `0` RTX 4090 (24 GB), `1` RTX 4090 (24 GB), `2` RTX PRO 5000 (72 GB).
- Python: `~/venvs/gpu/bin/python` (3.12, PyTorch cu130). Codex CLI: `~/.local/bin/codex`. `rg` is unavailable.
- Never run timing benchmarks beside live runs. Kill only processes you started by PID (never `pkill -f`). Never `git stash` over another agent's work. Launch multiprocessing from `.py` files (spawn).
- Keep code small, direct, and clean (no unnecessary comments or docstrings). Commit with the box's git identity; the owner pushes.
