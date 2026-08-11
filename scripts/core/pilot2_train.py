"""CONTRACT — pilot2 training on real servo-run pursuit data
(P1-LEARN part 2 execution; consumer golden-tested before the data
existed, per the overnight rule).

CORPUS. Per-tick logs from servo2-family runs (sv2-*.npz under
runs/phase1c/servo2*/) and, when present, g1use runs (g1-*.npz):
feat f16[T,384], det_cell i8[T] (0-8 cell / 9 absent), chunk i16[T],
stepi i16[T], trial i32[T], arm i8[T]. Pursuit = contiguous run of
one trial id. ALIGNMENT: logged rows carry the chunk EXECUTED at t;
the decision was made from the frame at t−1 — chunk/stepi are rolled
left one tick at load so feat[t] pairs with the chunk chosen from it.

WEIGHTS (hindsight, I4-clean — no negative gradients): per pursuit,
w = clip(exp(net_approach / 400), 0.05, 4.0) from the trial row's
ring-2-audited net approach (offline label generation only). All arms
contribute (goal input is the SENSED det cell stream; a decoy pursuit
that regressed simply declines to teach).

PRE-REGISTERED OFFLINE GO/NO-GO (live-budget gate for a servo3 run —
wiring stays SL-live per pilot2.py): on held pursuits,
  P2a  goal_gain = held_acc_true − held_acc_shuffled ≥ 0.10
  P2b  held_acc_true ≥ 0.35
Out: runs/phase1c/pilot2/{pilot2-v1.pt, pilot2-v1.provenance.json,
pilot2-gates.json}.

Run: .venv/Scripts/python.exe scripts/core/pilot2_train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

P1C = REPO / "runs" / "phase1c"
OUT = P1C / "pilot2"
ANCHOR = np.array([-67.0, 803.0, -3418.0])


def load_pursuits() -> list[dict]:
    pursuits = []
    sources = []
    for run_dir in sorted(P1C.glob("servo2*")) + \
            sorted(P1C.glob("g1use*")):
        if not run_dir.is_dir():
            continue
        tr_path = run_dir / "trials.jsonl"
        rows = {}
        if tr_path.exists():
            for line in tr_path.open(encoding="ascii"):
                r = json.loads(line)
                if "pos_end" in r:
                    rows[(r["boot"], r["trial"])] = r
        for f in sorted(run_dir.glob("sv2-*.npz")) + \
                sorted(run_dir.glob("g1-*.npz")):
            boot = f.stem.split("-", 1)[1]
            d = np.load(f)
            if "trial" not in d.files:
                continue
            T = len(d["trial"])
            chunk = np.roll(d["chunk"], -1)
            stepi = np.roll(d["stepi"], -1)
            chunk[-1] = -1
            stepi[-1] = -1
            trial = d["trial"]
            feat = d["feat"]
            cell = d["det_cell"]
            t = 0
            n_from = 0
            while t < T:
                if trial[t] < 0:
                    t += 1
                    continue
                tid = trial[t]
                e = t
                while e < T and trial[e] == tid:
                    e += 1
                if e - t >= 20:
                    row = rows.get((boot, int(tid)))
                    app = None
                    if row is not None and "net_approach" in row:
                        app = row["net_approach"]
                    elif row is not None:
                        p0 = np.array(row["pos_start"])
                        p1 = np.array(row["pos_end"])
                        if np.any(p0) and np.any(p1):
                            app = float(
                                np.linalg.norm(p0 - ANCHOR)
                                - np.linalg.norm(p1 - ANCHOR))
                    w = float(np.clip(np.exp((app or 0.0) / 400.0),
                                      0.05, 4.0))
                    pursuits.append({
                        "feat": feat[t:e].astype(np.float32),
                        "cell": cell[t:e].astype(np.int64),
                        "chunk": chunk[t:e].astype(np.int64),
                        "step": stepi[t:e].astype(np.int64),
                        "weight": w,
                        "src": f"{run_dir.name}/{boot}/{int(tid)}"})
                    n_from += 1
                t = e
            sources.append((f"{run_dir.name}/{boot}", n_from))
    print("pursuit sources:", sources)
    return pursuits


def main() -> int:
    import torch
    from harness import pick_4090
    from pilot2 import train_pilot2

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pursuits = load_pursuits()
    n_ticks = sum(len(p["feat"]) for p in pursuits)
    print(f"{len(pursuits)} pursuits, {n_ticks} ticks")
    if len(pursuits) < 30:
        print("NOT ENOUGH PURSUITS (<30) — no training claim")
        return 1
    device = pick_4090()
    model, report = train_pilot2(pursuits, device, steps=4000)
    report.update({
        "module": "pilot2-train", "date": time.strftime("%Y-%m-%d"),
        "n_pursuits": len(pursuits), "n_ticks": int(n_ticks),
        "bars": {"P2a_goal_gain": 0.10, "P2b_acc_true": 0.35},
    })
    report["verdicts"] = {
        "P2a": bool(report["goal_gain"] is not None
                    and report["goal_gain"] >= 0.10),
        "P2b": bool(report["held_acc_true"] is not None
                    and report["held_acc_true"] >= 0.35),
    }
    report["pass"] = all(report["verdicts"].values())
    report["wall_s"] = round(time.time() - t0, 1)
    torch.save({"state": model.state_dict(),
                "arch": "pilot2-gru-256"}, OUT / "pilot2-v1.pt")
    (OUT / "pilot2-v1.provenance.json").write_text(json.dumps({
        "corpus": "servo2-family + g1use per-tick logs",
        "n_pursuits": len(pursuits), "n_ticks": int(n_ticks),
        "weights": "clip(exp(net_approach/400), 0.05, 4.0)",
        "ring_note": "ring-2 net-approach used offline as hindsight "
                     "weight only (label generation; two-plane rule)",
    }, indent=1), encoding="ascii")
    (OUT / "pilot2-gates.json").write_text(
        json.dumps(report, indent=1), encoding="ascii")
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
