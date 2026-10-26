import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.motor import GRID, Head

EDGES = ["left", "right", "top", "bottom"]
OFFS = [-4, -3, -2, -1, 0, 1, 2]
COURSES = "/home/yezus/agent/extern/sm64-port/text/us/courses.h"
STAR = r"\bstars?\b"
OBJECT = r"chain chomp|\bchomp|\bstake\b|\bpost\b|king bob-omb|big bob-omb|koopa the quick|king whomp|whomp king|big boo\b|\bmips\b|\beel\b|ukiki|wiggler|klepto|chuckya|big penguin|baby penguin|manta|big bully|king boo|piranha flower"


def label(a):
    x, y = min(319, max(0, int(a["x"]))), min(239, max(0, int(a["y"])))
    if a.get("reach") == "offscreen":
        e = a.get("edge") if a.get("edge") in EDGES else EDGES[int(np.argmin([x, 319 - x, y, 239 - y]))]
        return 300 + EDGES.index(e), x, y
    return (y // 16) * 20 + x // 16, x, y


def courses():
    t = Path(COURSES).read_text()
    names = re.findall(r'COURSE_ACTS\(\w+, _\("\s*\d*\s*([^"]+)"\)', t) + re.findall(r'SECRET_STAR\(\w+, _\("\s*\d*\s*([^"]+)"\)', t)
    return [flat(x) for x in names]


def flat(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " "))).strip()


def names(text, cs):
    s, f = text.lower(), f" {flat(text)} "
    return {"course": any(f" {c} " in f for c in cs), "star": bool(re.search(STAR, s)), "object": bool(re.search(OBJECT, s))}


def target(lab, sigma, dev):
    q = torch.zeros(len(lab), 304, device=dev)
    on = lab[:, 0] < 300
    d2 = ((GRID.to(dev)[None] - lab[on, None, 1:].float()) ** 2).sum(-1) / 256
    q[on, :300] = torch.softmax(-d2 / (2 * sigma ** 2), 1)
    q[~on, lab[~on, 0]] = 1
    return q


def fit(X, lab, seed, shuffle=False, epochs=15, sigma=1.0, w=96, drop=0.5, wd=0.05, lr=1e-3, bs=64):
    torch.manual_seed(seed)
    dev = X.device
    net = Head(frames=3, w=w, drop=drop).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    if shuffle:
        lab = lab[torch.randperm(len(lab), generator=torch.Generator().manual_seed(seed + 7)).to(dev)]
    steps = epochs * max(1, len(lab) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(lab), (bs,), device=dev, generator=g)
        sh = int(torch.randint(-2, 3, (1,)).item())
        logits, off = net(X[b][:, [OFFS.index(o) for o in (sh - 2, sh - 1, sh)]])
        y = lab[b]
        loss = -(target(y, sigma, dev) * logits.log_softmax(1)).sum(1).mean()
        on = y[:, 0] < 300
        if on.any():
            c = y[on, 0]
            i, j = c // 20, c % 20
            o = off[on.nonzero()[:, 0], :, i, j]
            loss = loss + F.l1_loss(o, torch.stack([y[on, 1] / 16 - j, y[on, 2] / 16 - i], 1).clamp(0, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def now(X):
    return X[:, [OFFS.index(o) for o in (-2, -1, 0)]]


def predict(net, X):
    out = [net.point(now(X[s:s + 256])) for s in range(0, len(X), 256)]
    with torch.no_grad():
        p = torch.cat([net(now(X[s:s + 256]))[0].softmax(1) for s in range(0, len(X), 256)])
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out]), p


def heatmap(lab, n):
    prior = torch.bincount(lab[:, 0], minlength=304).float() + 0.5
    prior = prior / prior.sum()
    k = prior[:300].argmax() if prior[:300].sum() >= prior[300:].sum() else 300 + prior[300:].argmax()
    return torch.full((n,), int(k), device=lab.device), GRID.to(lab.device)[int(k) if k < 300 else 0][None].expand(n, -1), prior[None].expand(n, -1)


def hits(k, xy, lab, r=48):
    on = lab[:, 0] < 300
    d = (xy - lab[:, 1:].float()).norm(dim=1)
    return torch.where(on, (k < 300) & (d <= r), k == lab[:, 0]).float()


def boot(h, body, other, reps=4000, seed=0):
    rng = np.random.default_rng(seed)
    bs = np.unique(body)
    d = []
    for _ in range(reps):
        pick = rng.choice(bs, len(bs))
        m = np.concatenate([np.flatnonzero(body == b) for b in pick])
        d.append(h[m].mean() - other[m].mean())
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def sheet(rows, sol, out, k, xy, seed=0):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), min(24, len(rows)), replace=False)
    tiles = []
    for j in pick:
        r = rows[j]
        img = cv2.imread(str(sol / f"{r['env']:02d}_{r['asked']:07d}.jpg"))
        img = cv2.resize(img if img is not None else np.zeros((240, 320, 3), np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        a = r["answer"]
        lab = label(a)
        for kk, pt, col in ((lab[0], lab[1:], (0, 0, 255)), (int(k[j]), xy[j], (255, 160, 0))):
            if kk < 300:
                cv2.circle(img, (int(pt[0] * 2), int(pt[1] * 2)), 10, col, 3)
            else:
                cv2.putText(img, EDGES[kk - 300], (10, 470 if col[0] else 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        cv2.putText(img, f"b{r['env']} t{r['asked']} {a.get('reach')}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, str(a.get("target", ""))[:52], (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    run, out, dev = Path(a.run), Path(a.out), torch.device(a.device)
    rows = [r for r in map(json.loads, open(run / "sol" / "answers.jsonl")) if "answer" in r]
    ok = [r for r in rows if isinstance(r["answer"], dict) and isinstance(r["answer"].get("x"), int) and isinstance(r["answer"].get("y"), int)]
    meta = json.load(open(run / "store" / "meta.json"))
    n = meta["n"]
    rows_ = min((run / "store" / "tick.bin").stat().st_size // (8 * n), (run / "store" / "tok.bin").stat().st_size // (19200 * n))
    tick = np.memmap(run / "store" / "tick.bin", np.int64, "r", shape=(rows_, n))
    tok = np.memmap(run / "store" / "tok.bin", np.int8, "r", shape=(rows_, n, 15, 20, 64))
    t0 = int(tick[0, 0])
    keep, aligned = [], 0
    for r in ok:
        row = r["asked"] - t0
        if row - 4 < 0 or row + 2 >= rows_ or int(tick[row, r["env"]]) != r["asked"]:
            continue
        aligned += hashlib.sha1(np.ascontiguousarray(tok[row, r["env"]]).tobytes()).hexdigest()[:16] == r["tok"]
        keep.append(r)
    X = torch.as_tensor(np.stack([np.stack([tok[r["asked"] - t0 + o, r["env"]] for o in OFFS]) for r in keep]), device=dev)
    lab = torch.as_tensor(np.array([label(r["answer"]) for r in keep], np.int64), device=dev)
    body = np.array([r["env"] for r in keep])
    order = np.random.default_rng(0).permutation(n)
    fold = {int(b): i % a.folds for i, b in enumerate(order)}
    res = {m: torch.zeros(len(keep), device=dev) for m in ("head", "shuffled", "mean_heatmap")}
    nll = {m: torch.zeros(len(keep), device=dev) for m in res}
    pk, pxy = torch.zeros(len(keep), dtype=torch.long, device=dev), torch.zeros(len(keep), 2, device=dev)
    for f in range(a.folds):
        te = torch.as_tensor(np.flatnonzero([fold[int(b)] == f for b in body]), device=dev)
        tr = torch.as_tensor(np.flatnonzero([fold[int(b)] != f for b in body]), device=dev)
        for m, (k, xy, p) in (("head", predict(fit(X[tr], lab[tr], f), X[te])), ("shuffled", predict(fit(X[tr], lab[tr], f, shuffle=True), X[te])), ("mean_heatmap", heatmap(lab[tr], len(te)))):
            res[m][te] = hits(k, xy, lab[te])
            nll[m][te] = -p.clamp_min(1e-9).log().gather(1, lab[te, :1])[:, 0]
            if m == "head":
                pk[te], pxy[te] = k, xy
        print(json.dumps({"fold": f, "test_bodies": sorted(int(b) for b in set(body[te.cpu().numpy()])), "n": len(te)}), flush=True)
    h = {m: v.cpu().numpy() for m, v in res.items()}
    on = (lab[:, 0] < 300).cpu().numpy()
    cs = courses()
    tags = [names(r["answer"].get("target", ""), cs) for r in keep]
    share = {c: round(float(np.mean([t[c] for t in tags])), 4) for c in ("course", "star", "object")} | {"any": round(float(np.mean([any(t.values()) for t in tags])), 4)}
    wk = [r.get("weekly") for r in rows if r.get("weekly") is not None]
    lat = np.array([r["t"] - r["asked"] for r in rows])
    summary = {"answers": len(rows), "valid": len(ok), "used": len(keep), "token_aligned": aligned, "bodies": int(len(set(body))), "onscreen_share": round(float(on.mean()), 4),
               "live_share": round(float(np.mean([r["live"] for r in rows])), 4), "ticks_to_answer_p50": float(np.median(lat)), "ticks_to_answer_p90": float(np.percentile(lat, 90)),
               "weekly_first_last": [wk[0], wk[-1]] if wk else None,
               "hit48": {m: round(float(v.mean()), 4) for m, v in h.items()}, "hit48_onscreen": {m: round(float(v[on].mean()), 4) for m, v in h.items()},
               "hit48_offscreen": {m: round(float(v[~on].mean()), 4) for m, v in h.items()} if (~on).any() else None,
               "nll": {m: round(float(v.mean()), 4) for m, v in nll.items()},
               "ci95_head_minus": {m: boot(h["head"], body, h[m]) for m in ("shuffled", "mean_heatmap")},
               "names": share, "pass": None}
    summary["pass"] = all(summary["ci95_head_minus"][m][0] > 0 for m in ("shuffled", "mean_heatmap"))
    examples = [{"env": r["env"], "asked": r["asked"], "target": r["answer"].get("target"), "where": r["answer"].get("where")} | t for r, t in zip(keep, tags)]
    json.dump({"summary": summary, "folds": fold, "examples": examples}, open(out / "distil.json", "w"), indent=1)
    sheet(keep, run / "sol", out / "distil_sheet.jpg", pk.cpu().numpy(), pxy.cpu().numpy())
    net, sh = fit(X, lab, 0), fit(X, lab, 0, shuffle=True)
    torch.save({"state": net.state_dict(), "frames": 3, "w": 96, "hist": False, "trained_on": f"{run}: {len(keep)} Sol answers, all bodies, 15 epochs, drop 0.5, sigma 1"}, out / "head_final.pt")
    torch.save({"state": sh.state_dict(), "frames": 3, "w": 96, "hist": False, "trained_on": "shuffled labels"}, out / "head_shuffled.pt")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
