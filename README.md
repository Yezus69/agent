# SM64RL

> **Migration note:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) is the
> authoritative AUTODIDACT v3 build specification. The `scripts/core` design
> described below is the preserved legacy stack; do not extend its privileged
> telemetry or hand-shaped reward paths into `autodidact`.

SM64RL is a general learning-agent project for sparse-reward visual worlds,
with Super Mario 64 as the first proving ground. The agent must learn from its
own interaction with pixels, improve with experience, and transfer to other
games without carrying SM64-specific exploration logic with it.

The near-term mission is concrete: from a fresh boot, enter the castle, enter a
painting, and collect the first Power Star. Game-specific knowledge belongs in
the thin adapter and prompts; the learning system stays game-agnostic.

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

The AUTODIDACT v3 migration has implementations for WP-00 through WP-07 plus
WP-10: contracts, device, perception, replay, culture, memory, guards,
evaluation scaffolding, and the compiled-checker/judge reward boundary. The
CPU/stub suites are the default CI gate; native, CUDA, live-VLM, and E2 judge
reliability capability tests remain explicit opt-ins. WP-08 (world model) and
WP-11 (self-play) are the next dependency-unblocked packages. Before WP-08 is
called complete, its missing vendored reference/ADR, model-seat config, and
replay sequence semantics must be defined rather than inferred from the legacy
stack.

The Python stack learns in the synthetic proof world, the portability suites
verify that training signals do not change when coordinate telemetry lies, and
the patched native transport has been exercised on Windows and Apple Silicon.

The latest recorded live run entered the castle during VLM-guided practice,
but its student-alone fresh-boot evaluation entered the castle **0/12** times
and collected no star.

The next validation target is repeatable student-alone castle entry. The next
mission target is the first Power Star. Neither has been achieved yet.
