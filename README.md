# SM64RL

> **Architecture v4 (2026-09-01):** the agent is now `src/agent/` — a coach
> (local LLM/VLM with tools), a body (recurrent pixel policy, PPO), and a gym
> (native SM64 fleet with savestates and a Go-Explore archive). Read
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). `src/autodidact/` (v3) and
> `scripts/core/` (legacy) are retired in place; nothing new imports them.

## Architecture

- `scripts/core/mind/` is the agent. One `MindAgent.act` path serves practice
  and evaluation. It combines an RSSM world model, an imagination
  actor-critic, transition replay with protected rare events, permanent
  self-imitation on the approaches that produced its own successes, place
  memory keyed by a learned temporal embedding, a savestate-backed
  exploration director steered by student-alone transfer probes, optional
  VLM guidance, and complete checkpoints.
- `scripts/core/rl/` is the small environment-facing layer: contracts, the
  SM64 adapter, observations, goals, reach and reward signals, and savestate
  and goal containers.
- `src/sm64rl/` owns native process selection and transport. It runs patched
  SM64 processes and returns frames plus the narrow telemetry used for reset
  handling and outcome accounting.
- `scripts/core/vlm.py` talks to a llama.cpp-compatible vision server. The VLM
  can provide teaching signals and action suggestions during practice; the
  learned policy can run without it.
- `extern/sm64-port`, `scripts/patches/`, and the two
  `scripts/build_sm64_port` scripts are the pinned native source and build
  path. Generated executables and `binaries/manifest.json` stay local.
- `scripts/core/tests/` contains the regression suites. `runs/` contains local
  experiments, films, replay, and checkpoints and is never committed.

## Operating rules

- Pixels are the primary observation. The policy also receives its previous
  action and reward plus narrow event/reset signals; raw native telemetry is
  never exposed wholesale.
- Practice and sealed evaluation use the same act path. Evaluation starts from
  fresh boots and forbids savestate restoration and curriculum minting.
- Behavior is the scoreboard. Report fresh-boot scene entries and stars,
  including zeros; label teacher-assisted practice separately from
  student-alone evaluation.
- Do not start a live native fleet without the owner's explicit approval. Only
  one fleet may run on a machine. Use a fresh output directory, and create
  `<out>/STOP` to end a run cleanly.
- Earn long runs with short, instrumented smokes. Stop when fault counters,
  effective horizon, novelty, replay strata, or action entropy show a broken
  mechanism.
- Use only a legally obtained ROM. Never commit ROMs, native binaries,
  manifests, models, checkpoints, replay, films, or run data.

## Python setup

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\Activate.ps1
```

PyTorch selects CUDA, then Apple MPS, then CPU. Pass `--set device=cpu` when a
deterministic CPU smoke is preferable.

## Native prerequisite

The submodule is pinned to custom commit
`0eea99a990c3dbb29ea9911dd0f17e8f0a126661`. The public upstream does not serve
that commit, so a fresh checkout needs the verified native handoff bundle from
the project owner. Mock training and the Python tests do not need native SM64.

Native builds require a clean main repository, a clean pinned
submodule, and a legal ROM. The build scripts validate the ROM and emit local
artifacts plus `binaries/manifest.json`.

Windows requires Git and an MSYS2 MinGW64 toolchain at
`C:\msys64\usr\bin\bash.exe`:

```powershell
.\scripts\build_sm64_port.ps1 -Mode all -Baserom C:\path\to\baserom.us.z64
```

The macOS builder requires Apple Silicon, Xcode command-line tools, GNU Make,
and SDL2:

```bash
./scripts/build_sm64_port.sh --mode all --baserom /path/to/baserom.us.z64
```

VLM-assisted runs additionally require a llama.cpp server that supports
`id_slot` and `cache_prompt`. Point the agent at it with, for example,
`--set vlm_url=http://127.0.0.1:8090`.

## Train, evaluate, and test

Start with the synthetic world:

```bash
python scripts/core/mind/trainer.py --mock --out runs/mind/smoke \
  --minutes 2 --envs 4 --set device=cpu
```

Run native practice only after the checks above:

```bash
python scripts/core/mind/trainer.py --out runs/mind/<name> \
  --minutes 10 --envs 6 --show-window --film
```

Use `--resume` with the same output directory. To continue one checkpoint
lineage in a fresh directory, use `--from`:

```bash
python scripts/core/mind/trainer.py --out runs/mind/<next> \
  --from runs/mind/<previous> --minutes 30
```

Run replicated, fresh-boot evaluation against a run directory or a specific
checkpoint:

```bash
python scripts/core/mind/run_eval.py --out runs/mind/eval-<tag> \
  --checkpoint runs/mind/<name> --repeats 3 --video
```

Add `--teacher` only when deliberately measuring the full VLM-guided system;
without it, the exam is student-alone. The output directory must be fresh.

Run every test suite with:

```bash
python scripts/core/tests/run_all.py
```

## Current status and next bar

**v4 (2026-09-02).** The agent is `src/agent/`: a coach (local VLM with tools), a
body (recurrent pixel policy, PPO from savestate starts with a reverse
curriculum), and a gym (native SM64 fleet with blind and sighted stepping, a
Go-Explore savestate archive). Measured on this box:

- blind discovery ~1,200 decisions/s including archive writes; sighted practice
  ~360 decisions/s; boot from power-on in 3 s.
- from power-on, with no teacher and no route knowledge, discovery reached the
  castle interior in ~30 min and Bob-omb Battlefield ~15 min later.
- the local coach (Gemma-4-26B) drives the loop on its own: survey the
  frontier, explore near what it sees, define a practice as a reward program,
  run it, evaluate.

- **body-alone castle entry from power-on: 12/16 (0.75) in the coach's own sealed
  evaluation** (2026-09-02 05:33), after 65 minutes of practice from a fresh body on
  a 13-rung reverse curriculum the coach defined and ran unprompted. The previous
  stacks scored 0/12 and 1/16 on this bar.
- **nothing outside the adapter names a game.** Each game supplies a `GameSpec`
  (action heads, measure schema, restore tier); body, babble, archive, ladders,
  reward programs and the coach's prompt read it. The test gym runs the whole loop
  on its own two-head pad with no coordinates (cells keyed by a visual place code),
  and the coach can write pixel detectors for anything a game does not expose.
  See `docs/ARCHITECTURE.md` §6 for the contract and the honest compute numbers.
- **the couch setup runs.** TV mode (`--tv`) throws away every platform measurement:
  the frame, a place code from the frame, and coach-written detectors are all the
  loop gets. Restore without savestates (`ReplayFleet`) returns to a place by
  replaying the inputs from the restart. Both pass the mock end to end, alone and
  together; SM64 telemetry and savestates are accelerators the loop no longer needs.
  On real SM64, TV-mode discovery runs at ~100 decisions/s sighted (the frozen embedder
  runs every step). With no restore at all, practice starts by playing the learned skill
  chain from the game's restart, and PPO masks those steps out (`approach.py`).
- **two body encoders**, from-scratch CNN or a frozen pretrained transformer with
  cached features; which learns faster on SM64 is measured, not assumed.
- **first objective, unprompted (2026-09-02 12:16).** Told only that a rising progress
  counter is the point, the coach explored Bob-omb Battlefield inside a height band,
  raised the highest known point from y 2,030 to 4,978 in 15 minutes, and the archive
  minted cells where the agent holds King Bob-omb at the summit. The coach then defined
  and composed a skill to reach that state on its own; practising it is where the run is.

Next bar: painting entry into Bob-omb Battlefield (the coach has already defined
the practice),
then painting entry, then the first star. Run `python src/agent/run.py status
--out runs/agent/<run>` to see a run's archive, skills, and the coach's recent
reasoning. `docs/ARCHITECTURE.md` is the design; `src/autodidact/` and
`scripts/core/` are retired.
