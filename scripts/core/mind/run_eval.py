"""Sealed fresh-boot evaluation runner — THE entitlement number.

Loads a checkpoint into the COMPLETE agent (world model, actor, place
graph, goal bank, director ledger — memory is part of the agent and
travels; the world is fresh, the mind is not) and runs the one act path
under the sealed protocol in mind.evaluate: fresh boots, sealed seeds,
no savestates, no minting, no VLM.

    python scripts/core/mind/run_eval.py \
        --out runs/mind/eval-<tag> --checkpoint runs/mind/<run> \
        [--envs 4 --ticks 3000 --seed 21 --repeats 3 --mock --video]

--checkpoint accepts a run dir (its ckpt/LATEST is used) or a specific
ckpt/<tag> dir. The out dir must be fresh (L-42).

REPLICATES (L-68). `--repeats R` runs the sealed protocol R times at
seeds seed, seed+1000, ... each with its OWN FRESH FLEET (a second
sealed run on a console already mid-game is not a fresh boot), writes
each into `<out>/rep{k}/eval.json`, and pools them into
`<out>/eval.json` with bootstrap CIs and a Wilson interval on the
second-scene rate. Films are written for the first repeat only. READ
THE HEADLINE -- scene entries, stars, envs_with_second_scene -- not
the displacement: it re-anchors at every scene change and the castle
interior is smaller than the grounds, so it PUNISHES the mission
(measured: the one env that ever entered scored 7,964 against an
outdoor sibling's 12,353).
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
from mind.evaluate import evaluate, pool_reports                 # noqa: E402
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
    # THE FULL-SYSTEM EXAM (owner's yardstick, 2026-08-18 evening): the
    # teacher is an ORGAN of this agent, not a crutch — an exam that
    # amputates it measures the wrong thing. --teacher runs the sealed
    # protocol (fresh boots, sealed seeds, NO savestates, NO minting)
    # with Gemma steering, so checkpoints are comparable on the whole
    # agent. The student-alone exam remains available without the flag.
    parser.add_argument("--teacher", action="store_true")
    # L-68: REPLICATES OR IT IS NOT A MEASUREMENT. Every repeat is a
    # separate sealed protocol at its own seed with its own fresh fleet;
    # the pooled report carries the error bars that four unreplicated
    # envs never could.
    parser.add_argument("--repeats", type=int, default=None)
    args, rest = parser.parse_known_args(argv)
    overrides = parse_set_args(rest)

    target = resolve_checkpoint(Path(args.checkpoint))
    saved = json.loads((target / "state.json").read_text(encoding="ascii"))
    config_fields = dict(saved.get("config", {}))
    # Keep an intentional CPU/GPU choice when this host can honor it.  Only a
    # foreign or missing accelerator (cuda:N on Mac, MPS on PC, stale ordinal)
    # falls back to local auto-selection; an explicit CLI override still wins.
    saved_device = config_fields.get("device", "auto")
    try:
        pick_device(saved_device)
    except (RuntimeError, TypeError, ValueError):
        config_fields["device"] = "auto"
    config_fields.update(overrides)
    # Config keys retired by a schema change (e.g. the L-79 rebuild's
    # coordinate radii) must not crash the loader before the schema gate
    # can explain the real incompatibility.
    known = set(MindConfig.__dataclass_fields__)
    retired = sorted(k for k in config_fields if k not in known)
    if retired:
        print(f"run_eval: dropping retired config keys {retired}",
              flush=True)
        config_fields = {k: v for k, v in config_fields.items()
                         if k in known}
    cfg = MindConfig(**config_fields)
    envs = args.envs if args.envs is not None else cfg.eval_envs
    ticks = args.ticks if args.ticks is not None else cfg.eval_ticks
    seed = args.seed if args.seed is not None else cfg.eval_seed
    repeats = max(1, int(args.repeats if args.repeats is not None
                         else cfg.eval_repeats))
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
        scenes=stack.scenes, rng=stack.rng, device=device,
        metric=stack.metric, log=log)
    if result["bank"] is not None:
        stack.bank.adopt(result["bank"])
        stack.director.bank = stack.bank
    stack.wm.eval()
    stack.ac.eval()
    torch.manual_seed(seed)

    mock = bool(args.mock or cfg.game == "mock")

    def new_fleet(rep_seed: int):
        """A fresh fleet per repeat: the protocol says FRESH BOOT, and
        a second sealed run on a console already mid-game is not one."""

        if mock:
            from mind.mockworld import MockFleet
            return MockFleet(cfg.n_envs, seed=rep_seed, obs=cfg.obs_size)
        from mind.fleet import Sm64Fleet
        return Sm64Fleet(out, cfg.n_envs, cfg.connect_timeout_s,
                         cfg.transport_watchdog_s, log=log)

    if mock:
        from mind.mockworld import MockAdapter
        adapter = MockAdapter()
    else:
        from rl.adapter import load_adapter
        adapter = load_adapter(cfg.game)

    agent = MindAgent(cfg, stack.wm, stack.ac, stack.graph, stack.director,
                      adapter, device, stack.novelty, stack.scenes,
                      stack.potential, managed=False)
    teacher = None
    if args.teacher and not mock:
        from mind.teacher import Teacher
        prompts = cfg.teacher_prompts or str(
            REPO / "scripts" / "core" / "ge" / "prompts" / "sm64-agent.json")
        teacher = Teacher(cfg, cfg.n_envs, prompts, out, log=log)

        class TaughtAgent:
            """The full agent for the exam: same one act path, with the
            teacher's directives on the executed stream — exactly as in
            practice. No savestates, no minting, no grounding writes."""

            def __init__(self, inner, teacher):
                self.inner = inner
                self.teacher = teacher
                self.goal_values = inner.goal_values   # the critic's say
                self._ticks = [0] * cfg.n_envs

            def reset_env(self, env):
                self.inner.reset_env(env)

            def begin_episode(self, env, state, frame=None):
                self.teacher.begin_leg(
                    env, "FRESH START at the very beginning of the game "
                         "-- orient from the image and follow your plan.")
                self.inner.begin_episode(env, state, frame=frame)

            def act(self, env, frame_raw, sample, rng=None):
                self._ticks[env] += 1
                if self._ticks[env] % 3 == 0:
                    self.teacher.submit_frame(env, frame_raw.copy())
                controls = self.teacher.controls(env)
                override = controls if any(
                    v is not None for v in controls.values()) else None
                return self.inner.act(env, frame_raw, sample, rng,
                                      override=override)

        agent = TaughtAgent(agent, teacher)
    # The full agent travels: the mission's grounded bindings and the
    # critic's goal pricing run at eval exactly as in practice.
    from mind.mission import Mission
    mission = Mission()
    if (target / "mission.json").exists():
        mission.load(target / "mission.json")
    stack.director.mission = mission
    stack.director.value_fn = agent.goal_values
    label = ("FULL-SYSTEM (teacher steering)" if teacher is not None
             else "student-alone")
    reports = []
    try:
        for rep in range(repeats):
            rep_seed = seed + 1000 * rep
            rep_out = out if repeats == 1 else out / f"rep{rep:02d}"
            fleet = new_fleet(rep_seed)
            try:
                for env in range(cfg.n_envs):
                    agent.reset_env(env)
                torch.manual_seed(rep_seed)
                reports.append(evaluate(
                    cfg, agent, adapter, fleet, rep_out, ticks=ticks,
                    seed=rep_seed, log=log,
                    film=args.video and rep == 0, checkpoint=label))
            finally:
                fleet.close()
    finally:
        if teacher is not None:
            log(f"teacher exam stats: {teacher.report()}")
            teacher.stop()
    pooled = pool_reports(reports, seed) if repeats > 1 else reports[0]
    if repeats > 1:
        (out / "eval.json").write_text(
            json.dumps(pooled, indent=1, sort_keys=True), encoding="ascii")
    log("eval done: " + json.dumps(
        pooled.get("headline", pooled.get("aggregate", {})),
        sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
