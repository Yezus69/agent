import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "C:/Users/Asav/source/repos/agent")
from couch.agent.signals import Eyes

W, H = 320, 240
FY = (H / 2) / np.tan(np.radians(22.5))


def project(P, cam, focus):
    f = focus - cam
    f = f / np.linalg.norm(f, axis=-1, keepdims=True)
    r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r = r / np.linalg.norm(r, axis=-1, keepdims=True)
    u = np.cross(r, f)
    d = P - cam
    z = (d * f).sum(-1)
    return np.stack([W / 2 + FY * (d * r).sum(-1) / z, H / 2 - FY * (d * u).sum(-1) / z], -1), z


def decode(buf, off, idx):
    return np.stack([cv2.imdecode(np.frombuffer(bytes(buf[off[k]:off[k + 1]]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for k in idx])


def sample(tok, uv):
    g = torch.as_tensor(uv, dtype=torch.float32, device=tok.device)
    grid = torch.stack([g[:, 0] / W * 2 - 1, g[:, 1] / H * 2 - 1], -1)[:, None, None]
    return F.grid_sample(tok.permute(0, 3, 1, 2).float(), grid, align_corners=False)[:, :, 0, 0]


def track(toks, uv0, win=3, temp=0.05, alpha=0.0):
    d = F.normalize(sample(toks[:1], [uv0]), dim=-1)[0]
    pos, out = np.array(uv0, float), [np.array(uv0, float)]
    for t in range(1, len(toks)):
        g = F.normalize(toks[t].float(), dim=-1)
        s = (g @ d).cpu().numpy()
        r0, c0 = int(pos[1] // 16), int(pos[0] // 16)
        r1, r2, c1, c2 = max(r0 - win, 0), min(r0 + win + 1, 15), max(c0 - win, 0), min(c0 + win + 1, 20)
        sub = s[r1:r2, c1:c2]
        w = np.exp((sub - sub.max()) / temp)
        rr, cc = np.mgrid[r1:r2, c1:c2]
        pos = np.array([((cc + 0.5) * 16 * w).sum() / w.sum(), ((rr + 0.5) * 16 * w).sum() / w.sum()])
        if alpha:
            d = F.normalize((1 - alpha) * d + alpha * F.normalize(sample(toks[t:t + 1], [pos]), dim=-1)[0], dim=-1)
        out.append(pos.copy())
    return np.array(out)


def main():
    root = Path("C:/Users/Asav/source/repos/agent/runs/s1/ev/r5a")
    eyes = Eyes("cuda", (H, W), batch_size=64)
    rng = np.random.default_rng(0)
    rows = []
    for ep in sorted((root / "episodes").glob("e0[0-7]_*.npz")):
        e, tr = np.load(ep), np.load(root / "eval_trace" / ep.name)
        if "film_jpg" not in e.files or len(e["film_tick"]) < 1000:
            continue
        course = tr["level"] == 9
        P = np.stack([tr["x"], tr["y"], tr["z"]], 1).astype(np.float64)
        cam, foc = tr["cam"].astype(np.float64), tr["focus"].astype(np.float64)
        idx = np.flatnonzero(course)
        if len(idx) < 400:
            continue
        for _ in range(12):
            t = int(rng.choice(idx[idx > idx[0] + 100]))
            k = int(rng.choice([10, 20, 30, 50]))
            s = t - k
            if not course[s:t + 1].all():
                continue
            uv, z = project(P[t][None].repeat(k + 1, 0), cam[s:t + 1], foc[s:t + 1])
            if not (0 < uv[0, 0] < W and 16 < uv[0, 1] < H and z[0] > 0):
                continue
            fr = decode(e["film_jpg"], e["film_off"], range(s, t + 1))
            with torch.inference_mode():
                pt, _ = eyes(fr)
            toks = pt.view(len(fr), 15, 20, -1)
            res = {}
            for name, kw in (("dino", {}), ("dino_upd", {"alpha": 0.2}), ("dino_w5", {"win": 5})):
                tr_uv = track(toks, uv[0], **kw)
                ok = (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H) & (z > 0)
                err = np.linalg.norm(tr_uv - uv, axis=1)
                res[name] = [float(err[j]) if ok[j] else None for j in (min(5, k), k // 2, k)]
            stat = np.linalg.norm(uv[0] - uv, axis=1)
            res["static"] = [float(stat[j]) for j in (min(5, k), k // 2, k)]
            rows.append({"ep": ep.name, "t": t, "k": k, "start": uv[0].round(1).tolist(), "end": uv[-1].round(1).tolist(), **res})
            print(json.dumps(rows[-1]), flush=True)
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "trackeval.json")
    out.write_text(json.dumps(rows))
    for name in ("dino", "dino_upd", "dino_w5", "static"):
        for j, lab in enumerate(("5", "k/2", "k")):
            v = [r[name][j] for r in rows if r[name][j] is not None]
            print(name, lab, "median", round(float(np.median(v)), 1), "p75", round(float(np.percentile(v, 75)), 1), "n", len(v))


if __name__ == "__main__":
    main()
