import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.aim import Hands, Ring, logp, policy


def main():
    ap = argparse.ArgumentParser(description="walk reached targets end to end from a finished Aim run (no learning)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run, dev = Path(a.run), torch.device(a.device)
    cfg = json.load(open(run / "config.json"))
    ring = Ring(cfg["cap"], cfg["envs"])
    ring.load(run / "learner_replay.npz")
    tr = json.load(open(run / "trace.json"))
    judge = {j.get("target"): j for j in (json.loads(x) for x in open(run / "judge.jsonl") if x.strip()) if j.get("target") is not None}
    h0, h1 = Hands().to(dev).eval(), Hands().to(dev).eval()
    h0.load_state_dict(torch.load(run / "hands_init.pt", map_location=dev, weights_only=False)["net"])
    h1.load_state_dict(torch.load(next(p for p in (run / "hands.pt", run / "hands_pub.pt") if p.exists()), map_location=dev, weights_only=False)["net"])
    out = []
    for ev in tr["events"]:
        i, row = int(ev["body"]), int(ev["row"])
        rec = {"event": ev, "review": judge.get(ev["target"], {}).get("key"), "review_progress_at_target": None}
        if not (ring.lo() + 6 <= row < ring.t - 2):
            rec["note"] = "row left the ring"
            out.append(rec)
            continue
        k = row % ring.c
        rec["stored_row"] = {"row": row, "r": float(ring.r[k, i]), "cnt": float(ring.cnt[k, i]), "G": float(ring.G[k, i]), "mode": int(ring.mode[k, i]), "tg": int(ring.tg[k, i]),
                             "lit": bool(ring.lit[k, i])}
        rows = np.arange(row - 30, row + 1)
        rec["pads_before"] = [ring.a[(q + 1) % ring.c, i].tolist() for q in rows[-12:]]
        rec["modes_before"] = [int(ring.mode[(q + 1) % ring.c, i]) for q in rows[-12:]]
        rec["G_before"] = [round(float(ring.G[q % ring.c, i]), 3) for q in rows[::5]]
        ch = []
        for q in rows[-12:]:
            ks = [np.where(ring.same(q - o, q, i), q - o, q) % ring.c for o in Hands.STACK]
            xs = [torch.as_tensor(ring.x[kk, i][None], device=dev) for kk in ks]
            a0 = torch.as_tensor(ring.a[ks[0], i][None], device=dev)
            a1 = torch.as_tensor(ring.a[np.where(ring.same(q - 1, q, i), q - 1, q) % ring.c, i][None], device=dev)
            act = torch.as_tensor(ring.a[(q + 1) % ring.c, i][None], device=dev)
            with torch.no_grad():
                g0 = torch.zeros(1, 256, device=dev)
                l0 = h0.logits(h0.feat(xs, a0, a1), g0, torch.zeros(1, device=dev))
                l1 = h1.logits(h1.feat(xs, a0, a1), g0, torch.zeros(1, device=dev))
            ch.append({"row": int(q), "logp_exec_before": round(float(logp(l0, act)), 3), "logp_exec_after": round(float(logp(l1, act)), 3)})
        rec["hands_choice"] = ch
        out.append(rec)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
