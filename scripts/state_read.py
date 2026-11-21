import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import Tape, load_net, read_window, stack_windows, unroll


def telemetry(run):
    zs = [np.load(f) for f in sorted(Path(run).glob("telem/t*.npz"))]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("level", "pos", "action", "cam_yaw")}


@torch.no_grad()
def states(net, tape, run, dev, batches, P=448, T=192, B=8, stride=4, seed=0):
    tp, D, rng = Tape(tape), telemetry(run), np.random.default_rng(seed)
    if tp.t > tp.c:
        raise SystemExit(f"{tape}: the ring wrapped, so its rows no longer line up with the telemetry")
    out = {k: [] for k in ("h", "level", "pos", "yaw", "body")}
    for _ in range(batches):
        picks = [(tp, int(rng.integers(tp.n)), int(rng.integers(P + 64, min(tp.t, len(D["level"])) - T - 2))) for _ in range(B)]
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([read_window(*p, T, P) for p in picks]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt, P)[:, P:P + T:stride].float().cpu().numpy()
        for j, (_, body, start) in enumerate(picks):
            ticks = start + np.arange(0, T, stride) - 1          # a tape row shows the game as the telemetry row before it left it
            ok = (D["action"][ticks, body] != 0) & (np.abs(D["pos"][ticks, body]).sum(-1) > 0) & bt["lit"][j, P:P + T:stride].cpu().numpy()
            out["h"].append(h[j][ok])
            out["level"].append(D["level"][ticks, body][ok])
            out["pos"].append(D["pos"][ticks, body][ok])
            out["yaw"].append(D["cam_yaw"][ticks, body][ok].astype(np.float64) * (np.pi / 32768))
            out["body"].append(np.full(int(ok.sum()), body))
    return {k: np.concatenate(v) for k, v in out.items()}


def ridge(X, Y, Xt, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A, At = np.c_[(X - mu) / sd, np.ones(len(X))], np.c_[(Xt - mu) / sd, np.ones(len(Xt))]
    return At @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-9))


def score(S):
    train, test = S["body"] % 2 == 0, S["body"] % 2 == 1
    X = S["h"].astype(np.float64)
    out = {"rows": int(len(X)), "bodies_fitted": int(len(np.unique(S["body"][train]))), "bodies_scored": int(len(np.unique(S["body"][test])))}
    levels = [int(lv) for lv in np.unique(S["level"]) if (S["level"][train] == lv).sum() > 300 and (S["level"][test] == lv).sum() > 300]
    onehot = (S["level"][:, None] == np.array(levels)[None]).astype(np.float64)
    known = onehot.any(1)
    pred = ridge(X[train & known], onehot[train & known], X[test & known])
    out["level_accuracy"] = round(float((pred.argmax(1) == onehot[test & known].argmax(1)).mean()), 4)
    out["level_chance"] = round(float(onehot[test & known].mean(0).max()), 4)
    for lv in levels:
        a, b = train & (S["level"] == lv), test & (S["level"] == lv)
        heading = np.c_[np.sin(S["yaw"]), np.cos(S["yaw"])]
        out[f"level_{lv}"] = {"rows_scored": int(b.sum()), "position_r2": round(r2(S["pos"][b], ridge(X[a], S["pos"][a], X[b])), 4),
                              "x_z_r2": round(r2(S["pos"][b][:, [0, 2]], ridge(X[a], S["pos"][a][:, [0, 2]], X[b])), 4),
                              "height_r2": round(r2(S["pos"][b][:, 1:2], ridge(X[a], S["pos"][a][:, 1:2], X[b])), 4),
                              "camera_heading_r2": round(r2(heading[b], ridge(X[a], heading[a], X[b])), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description="how much of where the body is can be read from the network's state (evaluation only; it reads the game's telemetry): for each checkpoint a linear "
                                             "read-out from the state to the game's position, camera heading and level is fitted on half of a tape's bodies and scored on the other half; nothing fitted is kept")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tape", required=True, help="a tape none of the checkpoints was trained on")
    ap.add_argument("--run", required=True, help="that tape's actor run folder, for its telemetry")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev, out = torch.device(a.device), {}
    for ckpt in a.ckpts:
        net, state, _ = load_net(ckpt, dev)
        out[ckpt] = {"updates": state.get("updates", state.get("rl_updates", 0))} | score(states(net, a.tape, a.run, dev, a.batches))
        print(json.dumps({ckpt: out[ckpt]}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
