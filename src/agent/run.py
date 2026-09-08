"""CLI for the agent: live (a TV-mode life), bench (fleet throughput), status (a run's outputs)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Deterministic GPU naming: PCI order. On this box PCI 0 = RTX 2080 Ti,
# PCI 1 = RTX 4090 (acting), PCI 2 = RTX 4090 (the VLM server; the learner shares it).
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

LLAMA_SERVER_HINT = (
    "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 llama-server.exe -m <gemma.gguf> --mmproj <mmproj.gguf> "
    "--host 127.0.0.1 --port 8090 -np 2 -c 32768 -ngl 99 -fa on --jinja --image-max-tokens 1120 -b 4096 -ub 4096"
)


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


def cmd_live(args: argparse.Namespace) -> int:
    """One continuous life in TV mode. The agent sees frames and holds the pad; nothing else."""
    from agent.life import Life, LifeConfig
    from agent.place import PlaceEmbedder

    out = Life.prepare_output(args.out)
    device = training_device()
    if device.type == 'cuda':
        import torch
        # Keep the acting GPU current across many small visual operators.
        # On multi-GPU Windows, per-operator device guards doubled latency.
        torch.cuda.set_device(device)
    _log(f"live: device {device}")
    if args.mock:
        from agent.mock_env import MockFleet, MockMind
        fleet = MockFleet(args.envs, out, seed=args.seed, log=_log)
        mind = MockMind(log=_log)
    else:
        from agent.llm import LLM
        from agent.mind import Mind
        from agent.sm64_env import Sm64Fleet
        llm = LLM(args.llm_url, log=_log, timeout=30.0)
        if not llm.health():
            print(f"the vision-language model server at {args.llm_url} is not healthy; launch it:\n  {LLAMA_SERVER_HINT}",
                  file=sys.stderr)
            return 2
        fleet = Sm64Fleet(args.envs, out / "fleet", seed=args.seed, show_window=args.show_window, log=_log,
                          capture=(640, 360)).start()
        mind = Mind(llm, out / "visible" / "mind", brief=args.brief or fleet.spec.brief, mission=fleet.spec.mission,
                    hows=[p.name for p in fleet.spec.programs], log=_log)
    eyes = PlaceEmbedder(device=device)
    cfg = LifeConfig(**(json.loads(Path(args.config).read_text()) if args.config else {}))
    if args.hz:
        cfg.max_hz = float(args.hz)
    try:
        life = Life(fleet, eyes, out, device, mind=mind, cfg=cfg, log=_log, seed=args.seed)
        rep = life.run(args.minutes)
        if not args.mock:
            rep['native_commands'] = {str(i): inst.proc.command_counts for i, inst in enumerate(fleet.inst)}
        (out / 'result.json').write_text(json.dumps(rep, indent=2, default=str))
        print(json.dumps(rep, indent=1, default=str)[:4000])
    finally:
        fleet.close()
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Boot a fleet and measure sighted and blind stepping."""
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
    measures = fleet.measures()
    t = time.time()
    for k in range(args.steps):
        fleet.step_blind(acts)
    dt_blind = time.time() - t
    Image.fromarray(r.hi0).save(out / "after_hi0.png")
    report = {
        "envs": fleet.n, "boot_seconds": round(boot_s, 1), "steps": args.steps,
        "sighted_decisions_per_s": round(args.steps * fleet.n / dt, 1),
        "blind_decisions_per_s": round(args.steps * fleet.n / dt_blind, 1),
        "restarts": restarts, "measures": [summarize(m) for m in measures],
    }
    (out / "bench.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    fleet.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """The owner's window into a run: the curve, the scoreboard, the mind's notebook, the last destinations."""
    out = Path(args.out)
    lj = out / "life.jsonl"
    if lj.exists():
        rows = [json.loads(line) for line in lj.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"LIFE: {len(rows)} status rows")
        for r in rows[-args.rows:]:
            nv, ln = r["navigator"], r["learner"]
            cr, ch = r.get("critic", {}), nv.get("choosers", {})
            print(f"  {r['minutes']:6.1f} min  {r['dec_per_s']:4} dec/s  goals {nv['goals']:4} arrived {nv['arrived']:4}  "
                  f"pilot {nv['arms']['pilot']['arrived']}/{nv['arms']['pilot']['goals']} share {nv.get('pilot_share', 0)}  "
                  f"critic {ch.get('critic', {}).get('novel', 0)}/{ch.get('critic', {}).get('goals', 0)} vs mind "
                  f"{ch.get('mind', {}).get('novel', 0)}/{ch.get('mind', {}).get('goals', 0)}  "
                  f"upd {ln.get('updates', 0)}/{cr.get('updates', 0)}  heldout {ln.get('eval_acc_move', 0):.2f}/{ln.get('eval_acc_move_shuffled_goal', 0):.2f}  "
                  f"effect skill/cos {ln.get('eval_effect_skill', 0):.2f}/{ln.get('eval_effect_cos', 0):.2f}  "
                  f"corr {cr.get('value_corr_ema', 0):.2f}  places {r['replay'].get('places', 0)}  valued {r['replay']['valued_windows']}  events {r['events']}")
        print(f"SCOREBOARD (sealed): {rows[-1].get('scoreboard')}")
    nb = out / "visible" / "mind" / "notebook.json"
    if nb.exists():
        print("NOTEBOOK: " + nb.read_text(encoding="utf-8"))
    goals = out / "visible" / "goals.jsonl"
    if goals.exists():
        for line in goals.read_text(encoding="utf-8").splitlines()[-args.rows:]:
            g = json.loads(line)
            print(f"  GOAL {g['step']:6} {g['outcome']:12} {g['kind']}/{g['arm']} {g['decisions']:4}d  {g['objective'][:60]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    lv = sub.add_parser("live", help="one continuous TV-mode life (eyes, mind, body, pilot)")
    lv.add_argument("--out", required=True)
    lv.add_argument("--envs", type=int, default=1)
    lv.add_argument("--minutes", type=float, default=60.0)
    lv.add_argument("--mock", action="store_true", help="the CPU mock gym and its scripted mind instead of SM64 and the VLM")
    lv.add_argument("--llm-url", default="http://127.0.0.1:8090")
    lv.add_argument("--brief", default=None, help="game-level knowledge for the mind, overriding the adapter's brief")
    lv.add_argument("--config", default=None, help="LifeConfig JSON overrides")
    lv.add_argument("--hz", type=float, default=10.0, help="cap the decision rate per instance (a TV runs in real time)")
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

    s = sub.add_parser("status", help="print a run's curve, scoreboard, notebook and last destinations")
    s.add_argument("--out", required=True)
    s.add_argument("--rows", type=int, default=6)
    s.set_defaults(fn=cmd_status)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
