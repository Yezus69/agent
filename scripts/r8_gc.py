import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT if (ROOT / "extern/sm64-port/include/sm64.h").exists() else Path("C:/Users/Asav/source/repos/agent")
sys.path.insert(0, str(CODE))
from scripts import r4_coach as r4
from scripts import r6_field as F6

OUT = Path("C:/Users/Asav/source/repos/agent/runs/r6")
SAVE = Path(os.environ.get("R8_GC_SAVE", OUT))
HOLD = {32, 42, 52, 72, 85, 92, 97}
UNINIT = [a for a, n in r4.NAMES.items() if n == "ACT_UNINITIALIZED"][0]


class GC(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.phi = torch.nn.Sequential(torch.nn.Linear(2 * d + 16, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 1024))
        self.psi = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 64))

    def forward(self, s, g):
        return self.phi(s).view(-1, 16, 64), self.psi(g)


def seed(p):
    return int(re.search(r"_(\d+)\.npz$", p.name).group(1))


def files(limit=0):
    good = []
    for p in sorted(OUT.glob("roll_ev_*.npz")):
        z = np.load(p)
        if "f" not in z:
            print("skip", p.name, "no f", flush=True)
        else:
            good.append(p)
    if limit:
        tr, te = [p for p in good if seed(p) not in HOLD], [p for p in good if seed(p) in HOLD]
        good = (tr[:(limit + 1) // 2] + te[:limit // 2])[:limit]
    return good


def cache(limit="0", dim="256", sample="40000", name="r8_gc_cache"):
    limit, dim, sample = int(limit), int(dim), int(sample)
    fs = files(limit)
    sc, counts = StandardScaler(), []
    train = [p for p in fs if seed(p) not in HOLD]
    for p in train:
        z = np.load(p); f = z["f"]; counts.append(f.shape[0] * f.shape[1]); sc.partial_fit(f.reshape(-1, 9984).astype(np.float32)); print("scale", p.name, flush=True)
    take = np.sort(np.random.default_rng(0).choice(sum(counts), min(sample, sum(counts)), replace=False))
    rows, off = [], 0
    for p, n in zip(train, counts):
        q = take[(take >= off) & (take < off + n)] - off
        if len(q):
            z = np.load(p); rows.append(sc.transform(z["f"].reshape(-1, 9984)[q].astype(np.float32)))
        off += n
    pc = PCA(dim, svd_solver="randomized", random_state=0).fit(np.concatenate(rows))
    out = {k: [] for k in ("p", "fid", "game", "k", "pick", "level", "area", "x", "y", "z", "yaw", "uninit", "bad")}
    for fi, path in enumerate(fs):
        q = np.load(path); T, G = q["pick"].shape; tel = q["tel"]
        f = q["f"].transpose(1, 0, 2).reshape(-1, 9984).astype(np.float32)
        td = tel[::10][:T]
        ok = np.empty((T, G), bool)
        for k in range(T):
            w = tel[10 * k:min(10 * (k + 1) + 1, len(tel))]
            ok[k] = ((w["level"] == td["level"][k]) & (w["area"] == td["area"][k]) & (w["action"] != UNINIT)).all(0)
        bad = np.vstack([np.zeros((1, G), np.int32), np.cumsum(~ok[:-1], 0)])
        flat = lambda a: np.asarray(a).T.reshape(-1)
        vals = {"p": pc.transform(sc.transform(f)).astype(np.float16), "fid": np.full(T * G, fi, np.int16), "game": np.repeat(np.arange(G), T).astype(np.int8), "k": np.tile(np.arange(T), G).astype(np.int16), "pick": flat(q["pick"]).astype(np.int8), "level": flat(td["level"]).astype(np.int8), "area": flat(td["area"]).astype(np.int8), "x": flat(td["x"]), "y": flat(td["y"]), "z": flat(td["z"]), "yaw": flat(td["cam_yaw"]), "uninit": flat(td["action"] == UNINIT), "bad": flat(bad)}
        for k, v in vals.items(): out[k].append(v)
        print("project", path.name, T * G, flush=True)
    SAVE.mkdir(parents=True, exist_ok=True); np.savez(SAVE / f"{name}.npz", **{k: np.concatenate(v) for k, v in out.items()}, names=np.array([p.name for p in fs]), hold=np.array([seed(p) in HOLD for p in fs]))


def load(name="r8_gc_cache"):
    d = dict(np.load(SAVE / f"{name}.npz")); d["ep"] = d["fid"].astype(int) * 64 + d["game"]
    prev = np.arange(len(d["p"])); same = (d["k"] > 0) & (d["ep"] == np.roll(d["ep"], 1)); prev[same] -= 1
    oh = np.zeros((len(prev), 16), np.float32); good = same & (d["pick"][prev] >= 0); oh[np.flatnonzero(good), d["pick"][prev[good]]] = 1
    d["s"] = np.concatenate([d["p"].astype(np.float32), d["p"][prev].astype(np.float32), oh], 1)
    return d


def fit(tag, shuffle="0", steps="20000", name="r8_gc_cache"):
    steps, rng = int(steps), np.random.default_rng(0); torch.manual_seed(0)
    d = load(name); dev = "cuda" if torch.cuda.is_available() else "cpu"; net = GC(d["p"].shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), 3e-4)
    last = np.zeros(len(d["p"]), bool); ends = np.empty(len(d["p"]), int)
    for e in np.unique(d["ep"]):
        q = np.flatnonzero(d["ep"] == e); last[q[-1]] = True; ends[q] = q[-1]
    pool = np.flatnonzero(~d["hold"][d["fid"]] & ~last)
    for it in range(steps):
        ix = rng.choice(pool, 1024); D = rng.geometric(.05, 1024); gi = np.minimum(ix + D, ends[ix])
        s = torch.as_tensor(d["s"][ix], device=dev); g = torch.as_tensor(d["p"][gi].astype(np.float32), device=dev)
        if int(shuffle): g = g[torch.randperm(len(g), device=dev)]
        ph, ps = net(s, g); z = ph[torch.arange(len(ix), device=dev), torch.as_tensor(d["pick"][ix], device=dev, dtype=torch.long)] @ ps.T
        y = torch.arange(len(ix), device=dev); loss = (torch.nn.functional.cross_entropy(z, y) + torch.nn.functional.cross_entropy(z.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == steps - 1: print(it, float(loss.detach()), flush=True)
    torch.save({"net": net.state_dict(), "dim": d["p"].shape[1]}, SAVE / f"r8_gc_{tag}.pt")


def model(tag, dev):
    q = torch.load(SAVE / f"r8_gc_{tag}.pt", map_location=dev, weights_only=False); n = GC(q["dim"]).to(dev); n.load_state_dict(q["net"]); n.eval(); return n


def scores(net, s, g, dev):
    out = []
    with torch.no_grad():
        for a in range(0, len(s), 4096):
            ph, ps = net(torch.as_tensor(s[a:a + 4096], device=dev), torch.as_tensor(g[a:a + 4096], device=dev)); out.append((ph * ps[:, None]).sum(-1).cpu().numpy())
    return np.concatenate(out)


def ci(v, ep, rng):
    if not len(v): return [None, None, None]
    u = np.unique(ep); ix = {e: np.flatnonzero(ep == e) for e in u}; b = [np.concatenate([v[ix[e]] for e in rng.choice(u, len(u))]).mean() for _ in range(1000)]
    return [float(v.mean()), *np.quantile(b, [.025, .975]).tolist()]


def test(tag, control, name="r8_gc_cache"):
    d = load(name); rng = np.random.default_rng(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; nets = [model(tag, dev), model(control, dev)]
    held = np.flatnonzero(d["hold"][d["fid"]]); eps = [np.flatnonzero(d["ep"] == e) for e in np.unique(d["ep"][held])]
    triples = []
    while len(triples) < 20000:
        q = eps[rng.integers(len(eps))]; t = rng.integers(0, len(q) - 13); a = rng.integers(3, min(50, len(q) - t - 11) + 1); b = rng.integers(a + 10, min(60, len(q) - t - 1) + 1); triples.append((q[t], q[t + a], q[t + b]))
    t, a, b = map(np.array, zip(*triples)); t1 = {}
    for lab, net in zip((tag, control), nets):
        va = np.logaddexp.reduce(scores(net, d["s"][t], d["p"][a].astype(np.float32), dev), 1); vb = np.logaddexp.reduce(scores(net, d["s"][t], d["p"][b].astype(np.float32), dev), 1); t1[lab] = ci(va > vb, d["ep"][t], rng)
    cands = np.array(torch.load(OUT / "student_s3b.pt", map_location="cpu", weights_only=False)["cands"], int); nob = np.array([i for i, (_, b_) in enumerate(cands) if b_ == 0]); rows = []
    for D in (5, 10, 20, 30):
        j = held + D; ok = (j < len(d["p"])) & (d["ep"][np.minimum(j, len(d["p"]) - 1)] == d["ep"][held]); i, j = held[ok], j[ok]
        dx, dz = d["x"][j] - d["x"][i], d["z"][j] - d["z"][i]
        ok = (d["level"][i] == d["level"][j]) & (d["area"][i] == d["area"][j]) & ~d["uninit"][i] & ~d["uninit"][j] & (d["bad"][j] == d["bad"][i]) & (np.hypot(dx, dz) >= 300)
        i, j, dx, dz = i[ok], j[ok], dx[ok], dz[ok]; rel = (np.arctan2(-dx, dz) - (-d["yaw"][i].astype(float) * np.pi / 32768 + np.pi) + np.pi) % (2 * np.pi) - np.pi
        pred = [F6.THETA[cands[nob[scores(n, d["s"][i], d["p"][j].astype(np.float32), dev)[:, nob].argmax(1)], 0]] for n in nets]
        other = rng.choice(held, len(i)); bad = d["ep"][other] == d["ep"][i]
        while bad.any(): other[bad] = rng.choice(held, bad.sum()); bad = d["ep"][other] == d["ep"][i]
        pred.append(F6.THETA[cands[nob[scores(nets[0], d["s"][i], d["p"][other].astype(np.float32), dev)[:, nob].argmax(1)], 0]])
        logged = F6.THETA[cands[d["pick"][i], 0]]; groups = [("all", np.ones(len(i), bool))] + [(f"L{x}", d["level"][i] == x) for x in (16, 6, 9)] + [("logged<0", np.cos(logged - rel) < 0)]
        for scope, m in groups:
            vals = [np.cos(p[m] - rel[m]) for p in pred]; cs = np.cos(F6.THETA[:, None] - rel[m]); const = cs[cs.mean(1).argmax()] if m.any() else np.array([]); vals += [const, np.cos(logged[m] - rel[m])]
            rows.append({"D": D, "scope": scope, "n": int(m.sum()), **{k: ci(v, d["ep"][i][m], rng) for k, v in zip((tag, control, "other", "constant", "logged"), vals)}})
    print("T1", json.dumps(t1)); print("D scope n", tag, control, "other constant logged")
    fmt = lambda x: "-" if x[0] is None else f"{x[0]:+.3f}[{x[1]:+.3f},{x[2]:+.3f}]"
    for r in rows: print(r["D"], r["scope"], r["n"], *(fmt(r[k]) for k in (tag, control, "other", "constant", "logged")))
    (SAVE / f"r8_gc_{tag}.json").write_text(json.dumps({"T1": t1, "T2": rows}, indent=1), encoding="utf-8")


def smoke(steps="50"):
    rng = np.random.default_rng(0); T, G, D = 80, 3, 16; out = {k: [] for k in ("p", "fid", "game", "k", "pick", "level", "area", "x", "y", "z", "yaw", "uninit", "bad")}
    for fi in range(2):
        for g in range(G):
            k = np.arange(T); p = rng.normal(size=(T, D)).astype(np.float32); p[:, :4] += np.stack([k / 20, np.sin(k / 8), np.cos(k / 8), np.full(T, g)], 1)
            vals = {"p": p.astype(np.float16), "fid": np.full(T, fi, np.int16), "game": np.full(T, g, np.int8), "k": k.astype(np.int16), "pick": ((k // 5 + g) % 8).astype(np.int8), "level": np.full(T, (16, 6, 9)[g], np.int8), "area": np.ones(T, np.int8), "x": (100 * k + 10 * g).astype(np.float32), "y": np.zeros(T, np.float32), "z": (400 * np.sin(k / 12)).astype(np.float32), "yaw": np.zeros(T, np.int16), "uninit": np.zeros(T, bool), "bad": np.zeros(T, np.int32)}
            for n, v in vals.items(): out[n].append(v)
    SAVE.mkdir(parents=True, exist_ok=True); np.savez(SAVE / "r8_gc_smoke_cache.npz", **{k: np.concatenate(v) for k, v in out.items()}, names=np.array(["tiny_31.npz", "tiny_32.npz"]), hold=np.array([False, True]))
    fit("smoke", "0", steps, "r8_gc_smoke_cache"); fit("smokes", "1", steps, "r8_gc_smoke_cache"); test("smoke", "smokes", "r8_gc_smoke_cache")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
