# Agent: general game-playing from pixels

Research program for a general agent that LEARNS to play video games
from pixels and beats them. Super Mario 64 is the first game; the
learner must move to a second game with only a thin adapter changed.

## Read first

1. [`docs/architecture-v3-2026-08-11.md`](docs/architecture-v3-2026-08-11.md)
   — the architecture: a learned policy in the loop, trained by RL on
   telemetry-derived reward in savestate practice, evaluated on fresh
   boots from pixels only.
2. [`docs/findings.md`](docs/findings.md) — validated empirical facts
   and operational traps from the 2026-08 program.
3. [`CLAUDE.md`](CLAUDE.md) — session bootstrap: current state, what
   exists, data inventory.

## Status (2026-08-11)

M0 is measured and the core pipeline is built end to end. The
substrate does 631 decisions/s across 8 headless instances, savestates
cost ~3.5 ms, and the reset script reached the world on 20/20
power-ons. The learner is DreamerV3 (pixels in, factored controller
out), trained on dense reward from a game-generic reward adapter in
savestate practice.

Two commands:

```bash
.venv/Scripts/python.exe scripts/core/rl/practice.py --minutes 30
```

```bash
.venv/Scripts/python.exe scripts/core/rl/claim.py --checkpoint runs/v3/<run>/checkpoints/latest.pt --boots 20
```

Next milestone: M1 — the first learned motor behaviour that beats
random on the same budget.

## Repository map

```text
docs/            architecture v3 (source of truth) + findings
scripts/core/rl/ the v3 learner stack (game-agnostic except rl/games/)
scripts/core/    retained evaluator instruments, ledgers, tests
src/sm64rl/      emulator process/action/telemetry substrate
scripts/         native build script + patches
extern/          pinned native SM64 source (submodule)
runs/            LOCAL data: corpora, checkpoints, run logs
                 (never committed)
```

Behavior is the scoreboard. Loss curves and system completeness are
diagnostics.
