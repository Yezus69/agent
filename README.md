# Reflex

Read the [charter](AGENTS.md) and [current research plan](reflex/PLAN.md) first. The open question is whether prior experience reduces the practice needed to learn a new task. Check [past failures](docs/FAILED.md) and the [December follow-up](docs/FAILED_SINCE_1217.md) before scheduling experiments.

## Where to work

- [reflex/](reflex/) contains the player, learner, coach, evaluation tools and practice engine.
- [couch/adapter/](couch/adapter/) and [couch/configs/](couch/configs/) supply the SM64 bridge, startup inputs and manual. The remaining Couch models support diagnostics and historical comparisons.
- [games/](games/) contains the practice games. Its asset library and engine depend on local files under `runs/lab/worlds/`.
- [scripts/](scripts/) contains build and diagnostic tools. [Swarm](docs/SWARM.md) is a separate experiment harness.

Run from the checkout with `~/venvs/gpu/bin/python`. Use `-m pytest -q` for the local tests and `-m reflex.exam --help` for evaluation options.

## Reproducing results

The [frozen Mario baseline](runs/lab/reflex/baseline_mario/RUN.md) has its own code and weights on this workstation. Use its launcher with a fresh seed. Keep `runs/`, saves, checkpoints and [lab records](lab/) intact.

For older experiments, [STATE.md](docs/STATE.md) records results by ID. Commit `592f3a08` contains the source before the December 26 cleanup. For example, `git show 592f3a08:couch/brain/revision.py` reads the retired correction model without switching branches.
