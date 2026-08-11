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

Repo refocused: the v2 cognitive-architecture program and its process
ceremony are retired (history preserved in a git bundle). Retained:
the emulator substrate (multi-instance pool, savestates, telemetry),
gated pixel instruments, the scripted castle-entry baseline (.800
fresh-boot entry), learned perception checkpoints, and ~47GB of
corpus data. Next milestone: M0 — substrate measurement and the
reward adapter, then the first learned control policy (M1).

## Repository map

```text
docs/           architecture v3 (source of truth) + findings
scripts/core/   agent modules + evaluator instruments + tests
src/sm64rl/     emulator process/action/telemetry substrate
scripts/        native build script + patches
extern/         pinned native SM64 source (submodule)
runs/           LOCAL data: corpora, checkpoints, run logs
                (never committed)
```

Behavior is the scoreboard. Loss curves and system completeness are
diagnostics.
