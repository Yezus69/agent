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
        fleet = MockFleet(args.envs, out, seed=args.seed, log=_log)
    else:
        from agent.sm64_env import Sm64Fleet
        fleet = Sm64Fleet(args.envs, out / "fleet", seed=args.seed, show_window=getattr(args, "show_window", False),
                          log=_log).start()
    if getattr(args, "tv", False):
        from agent.tv import TVFleet
        fleet = TVFleet(fleet, codebook_path=out / "place" / "codebook.json", log=_log,
                        place_threshold=0.95 if getattr(args, "mock", False) else None)
        _log(f"TV mode: measures are pixels only (place codes + detectors); spec {fleet.spec.name}")
    return fleet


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
        arch = Archive(out / "archive", schema=fleet.spec.measure)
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
    from agent.practice import Practice, PracticeSpec, ladder_from_cells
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
        chain = arch.chain(goal)
        spec = PracticeSpec(name=args.name, skill_id=args.skill_id, program=TEMPLATE_PROGRESS,
                            ladder=ladder_from_cells(chain, min_rungs=args.rungs, schema=arch.schema), goal_cell=goal.id, horizon=args.horizon)
    device = training_device()
    fleet = make_fleet(args, out)
    ck = out / "practice" / spec.name / "body.pt"
    kind = getattr(args, "encoder", "cnn")
    saved = torch.load(ck, map_location=device) if ck.exists() and not args.fresh else None
    if saved is not None:
        kind = str(saved.get("encoder", "cnn"))
    body = Body(fleet.spec.actions, frame_stack=spec.frame_stack, encoder=kind).to(device)
    if saved is not None:
        body.load_state_dict(saved["body"])
        _log(f"practice: resumed body from {ck} ({kind} encoder)")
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
        arch = Archive(out / "archive", schema=fleet.spec.measure)
        coach = Coach(llm, fleet, arch, out, device, log=_log, encoder=getattr(args, "encoder", "cnn"))
        coach.run(max_turns=args.max_turns, max_minutes=args.hours * 60.0)
    finally:
        fleet.close()
    _log(f"coach: done after {coach.turn} turns; llm calls {getattr(llm, 'calls', '?')}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    """v5: one continuous life in TV mode. The agent sees frames and holds the pad; nothing else."""
    from agent.life import Life, LifeConfig
    from agent.place import PlaceEmbedder

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = training_device()
    _log(f"live: device {device}")
    if args.mock:
        from agent.mock_env import MockFleet
        fleet = MockFleet(args.envs, out, seed=args.seed, log=_log)
    else:
        from agent.sm64_env import Sm64Fleet
        fleet = Sm64Fleet(args.envs, out / "fleet", seed=args.seed, show_window=args.show_window, log=_log).start()
    eyes = PlaceEmbedder(device=device)
    cortex = None
    if args.cortex:
        from agent.cortex import Cortex
        from agent.llm import LLM
        llm = LLM(args.llm_url, log=_log, max_tokens=args.max_tokens)
        if not llm.health():
            print(f"cortex model server at {args.llm_url} is not healthy; run without --cortex or launch llama-server "
                  "(see `coach --help`)", file=sys.stderr)
            fleet.close()
            return 2
        cortex = Cortex(llm, out / "cortex", log=_log)
    cfg = LifeConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    if args.discovery_steps is not None:
        cfg.arbiter["discovery_steps"] = int(args.discovery_steps)
    try:
        life = Life(fleet, eyes, out, device, cortex=cortex, cfg=cfg, log=_log, seed=args.seed)
        rep = life.run(args.minutes)
        print(json.dumps(rep, indent=1, default=str)[:4000])
    finally:
        fleet.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Owner's window into a run: archive, skills, last coach turns, practice curves."""
    from agent.archive import Archive

    out = Path(args.out)
    if (out / "archive" / "index.json").exists():
        arch = Archive(out / "archive")
        s = arch.summary()
        print(f"ARCHIVE: {s['cells']} places ({s['stored']} stored)")
        for lv, d in sorted(s["levels"].items()):
            print(f"  scene {lv:>2} {d['name']:<22} {d['cells']:>5} cells  y[{d['y_min']:.0f},{d['y_max']:.0f}]  depth<= {d['max_depth']}  first cell {d['first_cell']}")
        for e in s["events"][-5:]:
            print(f"  event: {e.get('event')} {e.get('name', '')} cell {e.get('cell')}")
    sk = out / "coach" / "skills.json"
    if sk.exists():
        print("SKILLS:")
        for name, d in json.loads(sk.read_text()).items():
            print(f"  {name}: {d.get('status')} stage {d.get('cur_stage')} rates {d.get('stage_rates')} goal cell {d.get('goal_cell')}")
    tr = out / "coach" / "transcript.jsonl"
    if tr.exists():
        lines = tr.read_text(encoding="utf-8").splitlines()
        print(f"COACH: {len(lines)} turns; last {min(args.turns, len(lines))}:")
        for line in lines[-args.turns:]:
            e = json.loads(line)
            reasoning = e["reply"].split("```")[0].strip().replace("\n", " ")[:300]
            print(f"  [{e['turn']}] {e['call'].get('tool')} {json.dumps(e['call'].get('args', {}))[:120]}")
            print(f"       why: {reasoning}")
            print(f"       -> {e['result'].splitlines()[0][:160] if e['result'] else ''}")
    for pj in sorted((out / "practice").glob("*/practice.jsonl")) if (out / "practice").exists() else []:
        rows = [json.loads(line) for line in pj.read_text().splitlines()[-1:]]
        if rows:
            r = rows[0]
            print(f"PRACTICE {pj.parent.name}: {r['decisions']} dec, {r['episodes']} eps, stage {r['cur_stage']}, rates {r['stage_rates']}, ent {r['ent']}")
    nb = out / "coach" / "notebook.md"
    if nb.exists() and args.notebook:
        print("NOTEBOOK:\n" + nb.read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="print a run's archive, skills, and recent coach turns")
    s.add_argument("--out", required=True)
    s.add_argument("--turns", type=int, default=6)
    s.add_argument("--notebook", action="store_true")
    s.set_defaults(fn=cmd_status)

    c = sub.add_parser("coach", help="run the agent: the LLM coach drives explore/practice/play")
    c.add_argument("--out", required=True)
    c.add_argument("--envs", type=int, default=8)
    c.add_argument("--hours", type=float, default=8.0)
    c.add_argument("--max-turns", type=int, default=400)
    c.add_argument("--llm-url", default="http://127.0.0.1:8090")
    c.add_argument("--max-tokens", type=int, default=2500)
    c.add_argument("--mock", action="store_true", help="mock gym instead of SM64")
    c.add_argument("--tv", action="store_true", help="pixels only: no telemetry, place codes + detectors")
    c.add_argument("--encoder", default="cnn", choices=["cnn", "dino"], help="body encoder for new skills")
    c.add_argument("--mock-llm", action="store_true", help="scripted coach instead of the model")
    c.add_argument("--mock-practice-minutes", type=float, default=2.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--show-window", action="store_true")
    c.set_defaults(fn=cmd_coach)

    lv = sub.add_parser("live", help="v5: one continuous TV-mode life (eyes, atlas, pilot, arbiter, optional cortex)")
    lv.add_argument("--out", required=True)
    lv.add_argument("--envs", type=int, default=8)
    lv.add_argument("--minutes", type=float, default=60.0)
    lv.add_argument("--mock", action="store_true")
    lv.add_argument("--cortex", action="store_true", help="use the local VLM (llama-server) as the cortex")
    lv.add_argument("--llm-url", default="http://127.0.0.1:8090")
    lv.add_argument("--max-tokens", type=int, default=1200)
    lv.add_argument("--config", default=None, help="LifeConfig JSON overrides")
    lv.add_argument("--discovery-steps", type=int, default=None, help="fleet steps of all-instance babble at the start")
    lv.add_argument("--seed", type=int, default=0)
    lv.add_argument("--show-window", action="store_true")
    lv.set_defaults(fn=cmd_live)

    b = sub.add_parser("bench", help="boot a fleet and measure throughput")
    b.add_argument("--envs", type=int, default=8)
    b.add_argument("--steps", type=int, default=200)
    b.add_argument("--width", type=int, default=240)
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
    e.add_argument("--tv", action="store_true", help="pixels only: no telemetry")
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
    r.add_argument("--tv", action="store_true", help="pixels only: no telemetry")
    r.add_argument("--encoder", default="cnn", choices=["cnn", "dino"])
    r.add_argument("--show-window", action="store_true")
    r.set_defaults(fn=cmd_practice)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
