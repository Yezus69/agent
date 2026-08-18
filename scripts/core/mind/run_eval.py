"""Sealed fresh-boot evaluation runner — THE entitlement number.

Loads a checkpoint into the COMPLETE agent (world model, actor, place
graph, goal bank, director ledger — memory is part of the agent and
travels; the world is fresh, the mind is not) and runs the one act path
under the sealed protocol in mind.evaluate: fresh boots, sealed seeds,
no savestates, no minting, no VLM.

    .venv/Scripts/python.exe scripts/core/mind/run_eval.py \
        --out runs/mind/eval-<tag> --checkpoint runs/mind/<run> \
        [--envs 4 --ticks 3000 --seed 21 --mock --video]

--checkpoint accepts a run dir (its ckpt/LATEST is used) or a specific
ckpt/<tag> dir. The out dir must be fresh (L-42).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import torch                                                     # noqa: E402

from mind.agent_loop import MindAgent                            # noqa: E402
from mind.checkpoint import latest_checkpoint, load_checkpoint   # noqa: E402
from mind.config import MindConfig                               # noqa: E402
from mind.evaluate import evaluate                               # noqa: E402
from mind.trainer import build_stack, pick_device                # noqa: E402
from rl.config import parse_set_args                             # noqa: E402
from rl.goals import GoalBank                                    # noqa: E402
from rl.rings import SavestateRing                               # noqa: E402


def resolve_checkpoint(path: Path) -> Path:
    path = Path(path)
    if (path / "state.json").exists():
        return path
    found = latest_checkpoint(path)
    if found is None:
        raise SystemExit(f"no checkpoint under {path}")
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="sealed fresh-boot eval")
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--ticks", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--video", action="store_true")
    args, rest = parser.parse_known_args(argv)
    overrides = parse_set_args(rest)

    target = resolve_checkpoint(Path(args.checkpoint))
    saved = json.loads((target / "state.json").read_text(encoding="ascii"))
    config_fields = dict(saved.get("config", {}))
    config_fields.update(overrides)
    cfg = MindConfig(**config_fields)
    envs = args.envs if args.envs is not None else cfg.eval_envs
    ticks = args.ticks if args.ticks is not None else cfg.eval_ticks
    seed = args.seed if args.seed is not None else cfg.eval_seed
    cfg = cfg.replace(n_envs=envs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with (out / "eval.log").open("a", encoding="ascii",
                                     errors="replace") as fh:
            fh.write(line + "\n")

    stack = build_stack(cfg, device, out, eval_mode=True, log=log)
    result = load_checkpoint(
        target, wm=stack.wm, ac=stack.ac, opt_wm=stack.opt_wm,
        opt_actor=stack.opt_actor, opt_critic=stack.opt_critic,
        graph=stack.graph,
        bank_loader=lambda d: GoalBank.load(d, capacity=cfg.goal_bank_capacity),
        ring_loader=lambda d: SavestateRing.load(d, cfg.ring_capacity),
        director=stack.director, replay=stack.replay, novelty=stack.novelty,
        scenes=stack.scenes, rng=stack.rng, device=device, log=log)
    if result["bank"] is not None:
        stack.bank.goals = result["bank"].goals
        stack.bank.pixels[:len(result["bank"].goals)] = \
            result["bank"].pixels[:len(result["bank"].goals)]
        stack.director.bank = stack.bank
    stack.wm.eval()
    stack.ac.eval()
    torch.manual_seed(seed)

    if args.mock or cfg.game == "mock":
        from mind.mockworld import MockAdapter, MockFleet
        fleet = MockFleet(cfg.n_envs, seed=seed, obs=cfg.obs_size)
        adapter = MockAdapter()
    else:
        from mind.fleet import Sm64Fleet
        from rl.adapter import load_adapter
        fleet = Sm64Fleet(out, cfg.n_envs, cfg.connect_timeout_s,
                          cfg.transport_watchdog_s, log=log)
        adapter = load_adapter(cfg.game)

    agent = MindAgent(cfg, stack.wm, stack.ac, stack.graph, stack.director,
                      adapter, device, stack.novelty, stack.scenes,
                      stack.potential, managed=False)
    # The full agent travels: the mission's grounded bindings and the
    # critic's goal pricing run at eval exactly as in practice.
    from mind.mission import Mission
    mission = Mission()
    if (target / "mission.json").exists():
        mission.load(target / "mission.json")
    stack.director.mission = mission
    stack.director.value_fn = agent.goal_values
    try:
        report = evaluate(cfg, agent, adapter, fleet, out, ticks=ticks,
                          seed=seed, log=log, film=args.video)
    finally:
        fleet.close()
    log(f"eval done: {json.dumps(report.get('aggregate', report), sort_keys=True, default=str)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
