"""CLI for the agent: bench, explore, practice (live or --mock)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Deterministic GPU naming: PCI order. On this box PCI 0 = RTX 2080 Ti,
# PCI 1 = RTX 4090 (training), PCI 2 = RTX 4090 (coach model server).
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def training_device():
    import torch
    if not torch.cuda.is_available():
        return torch.device("cpu")
    for i in range(torch.cuda.device_count()):
        if "4090" in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


def make_fleet(args: argparse.Namespace, out: Path):
    if getattr(args, "mock", False):
        from agent.mock_env import MockFleet
        return MockFleet(args.envs, out, seed=args.seed, log=_log)
    from agent.sm64_env import Sm64Fleet
    return Sm64Fleet(args.envs, out / "fleet", seed=args.seed, show_window=getattr(args, "show_window", False),
                     log=_log).start()


def cmd_bench(args: argparse.Namespace) -> int:
    from PIL import Image

    from agent import actions as A
    from agent.measure import summarize
    from agent.sm64_env import Sm64Fleet

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet = Sm64Fleet(args.envs, out, capture=(args.width, args.height), seed=args.seed,
                      show_window=args.show_window, log=_log)
    t0 = time.time()
    fleet.start()
    boot_s = time.time() - t0
    Image.fromarray(fleet.boot_frame).save(out / "boot_policy.png")
    rng = np.random.default_rng(0)
    t = time.time()
    blob = fleet.save(0)
    save_s = time.time() - t
    t = time.time()
    fleet.load(0, blob)
    load_s = time.time() - t
    acts = np.zeros((fleet.n, A.N_HEADS), dtype=np.int64)
    t = time.time()
    restarts = 0
    r = fleet.observe()
    for k in range(args.steps):
        if k % 8 == 0:
            acts[:, 0] = rng.integers(0, 25, size=fleet.n)
            acts[:, 1] = rng.random(fleet.n) < 0.15
        r = fleet.step(acts)
        restarts += sum(r.restarted)
    dt = time.time() - t
    t = time.time()
    for k in range(args.steps):
        fleet.step_blind(acts)
    dt_blind = time.time() - t
    Image.fromarray(r.hi0).save(out / "after_hi0.png")
    report = {
        "envs": fleet.n, "boot_seconds": round(boot_s, 1), "savestate_bytes": len(blob),
        "save_ms": round(save_s * 1000, 1), "load_ms": round(load_s * 1000, 1), "steps": args.steps,
        "sighted_decisions_per_s": round(args.steps * fleet.n / dt, 1),
        "blind_decisions_per_s": round(args.steps * fleet.n / dt_blind, 1),
        "restarts": restarts, "measures": [summarize(m) for m in r.measures],
    }
    (out / "bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    fleet.close()
    return 0


def cmd_explore(args: argparse.Namespace) -> int:
    from agent.archive import Archive
    from agent.explore import Explorer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet = make_fleet(args, out)
    try:
        arch = Archive(out / "archive")
        ex = Explorer(fleet, arch, out / "explore", log=_log, seed=args.seed)
        focus = json.loads(args.focus) if args.focus else None
        rep = ex.run(args.minutes * 60.0, focus=focus, rollout_len=args.rollout)
        ex.close()
        print(json.dumps({k: v for k, v in rep.items() if k != "summary"}, indent=2))
        print(json.dumps(rep["summary"], indent=2, default=str)[:3000])
    finally:
        fleet.close()
    return 0


def cmd_practice(args: argparse.Namespace) -> int:
    import torch

    from agent.archive import Archive
    from agent.body import Body
    from agent.practice import Practice, PracticeSpec, ladder_from_chain
    from agent.programs import TEMPLATE_PROGRESS

    out = Path(args.out)
    arch = Archive(out / "archive")
    if not arch.by_id:
        print("archive is empty; run explore first", file=sys.stderr)
        return 2
    if args.spec:
        spec = PracticeSpec(**json.loads(Path(args.spec).read_text()))
    else:
        goal = arch.by_id[args.goal_cell]
        chain = [c.id for c in arch.chain(goal)]
        spec = PracticeSpec(name=args.name, skill_id=args.skill_id, program=TEMPLATE_PROGRESS,
                            ladder=ladder_from_chain(chain, args.rungs), goal_cell=goal.id, horizon=args.horizon)
    device = training_device()
    body = Body(frame_stack=spec.frame_stack).to(device)
    ck = out / "practice" / spec.name / "body.pt"
    if ck.exists() and not args.fresh:
        body.load_state_dict(torch.load(ck, map_location=device)["body"])
        _log(f"practice: resumed body from {ck}")
    fleet = make_fleet(args, out)
    try:
        pr = Practice(fleet, arch, body, spec, out / "practice" / spec.name, device, log=_log)
        (out / "practice" / spec.name / "spec.json").write_text(json.dumps(spec.__dict__, indent=2))
        rep = pr.run(max_decisions=args.decisions, max_seconds=args.minutes * 60.0 if args.minutes else None)
        (out / "practice" / spec.name / "report.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=2))
        pr.close()
    finally:
        fleet.close()
    return 0


def cmd_coach(args: argparse.Namespace) -> int:
    from agent.archive import Archive
    from agent.coach import Coach, MockLLM
    from agent.llm import LLM

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mock_llm:
        llm = MockLLM(practice_minutes=args.mock_practice_minutes)
    else:
        llm = LLM(args.llm_url, log=_log, max_tokens=args.max_tokens)
        if not llm.health():
            print(f"coach model server at {args.llm_url} is not healthy. Launch llama-server on the second 4090, e.g.\n"
                  "  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 llama-server.exe -m <gemma.gguf> --mmproj <mmproj.gguf> "
                  "--host 127.0.0.1 --port 8090 -np 2 -c 32768 -ngl 99 -fa on --jinja --image-max-tokens 1120",
                  file=sys.stderr)
            return 2
    device = training_device()
    _log(f"coach: training device {device}")
    fleet = make_fleet(args, out)
    try:
        arch = Archive(out / "archive")
        coach = Coach(llm, fleet, arch, out, device, log=_log)
        coach.run(max_turns=args.max_turns, max_minutes=args.hours * 60.0)
    finally:
        fleet.close()
    _log(f"coach: done after {coach.turn} turns; llm calls {getattr(llm, 'calls', '?')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coach", help="run the agent: the LLM coach drives explore/practice/play")
    c.add_argument("--out", required=True)
    c.add_argument("--envs", type=int, default=8)
    c.add_argument("--hours", type=float, default=8.0)
    c.add_argument("--max-turns", type=int, default=400)
    c.add_argument("--llm-url", default="http://127.0.0.1:8090")
    c.add_argument("--max-tokens", type=int, default=1500)
    c.add_argument("--mock", action="store_true", help="mock gym instead of SM64")
    c.add_argument("--mock-llm", action="store_true", help="scripted coach instead of the model")
    c.add_argument("--mock-practice-minutes", type=float, default=2.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--show-window", action="store_true")
    c.set_defaults(fn=cmd_coach)

    b = sub.add_parser("bench", help="boot a fleet and measure throughput")
    b.add_argument("--envs", type=int, default=8)
    b.add_argument("--steps", type=int, default=200)
    b.add_argument("--width", type=int, default=160)
    b.add_argument("--height", type=int, default=90)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--show-window", action="store_true")
    b.add_argument("--out", default=str(REPO / "runs" / "agent" / "bench"))
    b.set_defaults(fn=cmd_bench)

    e = sub.add_parser("explore", help="Go-Explore discovery into the archive")
    e.add_argument("--out", required=True)
    e.add_argument("--envs", type=int, default=8)
    e.add_argument("--minutes", type=float, default=10.0)
    e.add_argument("--rollout", type=int, default=100)
    e.add_argument("--focus", default=None, help="JSON focus dict for cell selection")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--mock", action="store_true")
    e.add_argument("--show-window", action="store_true")
    e.set_defaults(fn=cmd_explore)

    r = sub.add_parser("practice", help="learn one skill with PPO from archive starts")
    r.add_argument("--out", required=True)
    r.add_argument("--envs", type=int, default=8)
    r.add_argument("--spec", default=None, help="PracticeSpec JSON; else built from --goal-cell")
    r.add_argument("--goal-cell", type=int, default=None)
    r.add_argument("--name", default="skill")
    r.add_argument("--skill-id", type=int, default=1)
    r.add_argument("--rungs", type=int, default=6)
    r.add_argument("--horizon", type=int, default=300)
    r.add_argument("--decisions", type=int, default=None)
    r.add_argument("--minutes", type=float, default=None)
    r.add_argument("--fresh", action="store_true")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--mock", action="store_true")
    r.add_argument("--show-window", action="store_true")
    r.set_defaults(fn=cmd_practice)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
