# SM64 general agent — session bootstrap

## Read first, and only this
`docs/NORTHSTAR.md` — the mission, the owner's working rules, what
exists, what is proven, every law this program has paid for, and the
state at last handoff. It is the condensation of two programs
(2026-08-06 → 2026-08-15); everything else was deleted on the owner's
order (2026-08-15) so sessions stay focused. History lives in git.

## The tree
- `docs/NORTHSTAR.md` — the one document.
- `scripts/core/mind/` — THE LEARNING AGENT (2026-08-18 rebuild;
  2026-08-22 L-79 portability rebuild): one honest act path for
  practice and evaluation; RSSM world model + imagination actor-critic;
  transition replay with hindsight goals and a protected rare-event
  reservoir; VIEW-keyed place graph (tolerant pixel clusters, no
  coordinates) the policy consults at act time; Go-Explore director
  (savestate legs, goal selection, outcome ledger); bounded VLM
  annotator; complete continual-state checkpoints; sealed eval
  (`run_eval.py`); synthetic proof world (`mockworld.py`). Game data
  in `mind/prompts/sm64.json`.
- `scripts/core/ge/` — the previous stack (archive explorer,
  live-harmony agent, cloning, evals, films). Game-agnostic; prompts
  are the only game-specific data (`ge/prompts/sm64.json`).
- `scripts/core/rl/` — thin kept layer: adapter contract, the one
  SM64-knowing file (`rl/games/sm64.py`: telemetry mapping, reset
  script, action mask), config, ring-2 observation discipline,
  goals/rings/reward containers, and the pixel state space (`view.py`:
  pooled view vectors, tolerant place index, decks; `reach.py`: the
  learned temporal-distance metric goal shaping speaks in — L-79).
- `scripts/core/vlm.py`, `scripts/core/harness.py` — VLM client and
  the reset script's babble donor.
- `src/sm64rl/` + `extern/sm64-port` + `binaries/` +
  `scripts/patches/` + `scripts/build_sm64_port.{ps1,sh}` — the emulator
  harness and attested Windows/macOS native builds. The custom native commit
  is `0eea99a990c3dbb29ea9911dd0f17e8f0a126661`; upstream does not serve it,
  so a fresh clone needs the verified handoff bundle.
- `scripts/core/tests/` — golden suites for the kept tree
  (`run_all.py` is the green command).
- `.venv` for all Python (`.venv/bin/python` on macOS/Linux,
  `.venv/Scripts/python.exe` on Windows). The VLM is llama.cpp on both
  platforms: CUDA on NVIDIA and Metal on Apple Silicon.

## Commands
All run/eval/server commands, with the placement and safety
incantations that cost hours to learn: NORTHSTAR §3.

## Data on disk (runs/ — LOCAL ONLY, never committed)
- `runs/ge/main/` — the archive (288k cells, 7,763 anchors, castle
  entry lineage on film), BC checkpoints (`bc/bc-t4.pt`), curriculum
  (`curriculum/`), evals and films. The working data of the current
  line.

## Discipline
- Behavior is the scoreboard; report the number you got, including
  zeros. runs/ is never committed.
- No live fleet without the owner's explicit go; every run honors its
  `<out>/STOP` file; fresh pool root per session.
- Docs update by REPLACEMENT (a stale doc is a bug): NORTHSTAR carries
  laws and state; this file carries only the map above.
- Before ending any session that changed state: update NORTHSTAR §6,
  run the green command, commit.
