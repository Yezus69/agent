import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import r3_rank

OUT = Path("runs/r3c")
FR = OUT / "frames"
BAB = Path("runs/r0/sm64-fleet/babble")
Q = "Is the player in this screenshot in a good position that reflects progress toward the objective? Answer with one word, yes or no."
REGIONS = ("water", "far", "mid", "near", "lobby", "bob")


def index(rows, name="frames.jsonl"):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, len(rows), {s: sum(r["src"] == s for r in rows) for s in sorted({r["src"] for r in rows})})


def frames_index(name="frames.jsonl"):
    return [json.loads(l) for l in open(OUT / name)]


def tel_row(t, i):
    x, y, z = float(t["x"][i]), float(t["y"][i]), float(t["z"][i])
    lv, ar = int(t["level"][i]), int(t["area"][i])
    return {"level": lv, "area": ar, "x": x, "y": y, "z": z, "stars": int(t["stars"][i]), "d": float(np.hypot(x, z + 3155)), "cat": r3_rank.cat(lv, x, y, z)}


def babble(per="10", seed="0"):
    from couch.adapter.fleet import TELEM

    rng = np.random.default_rng(int(seed))
    (FR / "babble").mkdir(parents=True, exist_ok=True)
    rows, per = [], int(per)
    for ep in sorted(BAB.glob("shard*/ep*")):
        t, o = np.fromfile(ep / "telem.bin", TELEM), np.load(ep / "offsets.npy")
        blob, m, kept = (ep / "frames.bin").read_bytes(), min(len(t), len(o) - 1), 0
        key = f"{ep.parent.name}_{ep.name}"
        for i in rng.permutation(m)[: per + 8].tolist():
            if kept >= per:
                break
            raw = blob[o[i] : o[i + 1]]
            if not r3_rank.bright(cv2.imdecode(np.frombuffer(raw, np.uint8), 1)):
                continue
            path = FR / "babble" / f"{key}_{i:05d}.jpg"
            path.write_bytes(raw)
            rows.append({"path": str(path).replace("\\", "/"), "src": "babble", "ep": key, "tick": int(i), **tel_row(t, i)})
            kept += 1
    index(rows, "frames_babble.jsonl")


def collect(target="2500", ticks="2200", seed="0", envs="8", shards="2", adapter="2", episode="700", every="5"):
    import torch

    from couch.adapter.fleet import make
    from couch.adapter.sm64 import BUTTONS
    from couch.prior.nitrogen import NitroGen, to_sm64

    target, every, n = int(target), int(every), int(envs)
    buttons = ("A", "B", "Z")
    cols = [0] + [1 + BUTTONS.index(b) for b in buttons]
    ng = NitroGen("cuda")
    ng.net.num_inference_timesteps = 8

    def prior(frames):
        out = np.array([[to_sm64(step)[cols] for step in c] for c in ng.act(frames)])
        out[:, :, 1:] = out[:, :, 1:] > 0
        return out

    (FR / "ng").mkdir(parents=True, exist_ok=True)
    env = make(n, OUT / "sims", int(seed), shards=int(shards), adapters=(int(adapter),), buttons=buttons, episode_ticks=int(episode))
    pool, rows, ep = ThreadPoolExecutor(4), [], np.zeros(n, int)
    save = lambda p, f: cv2.imwrite(p, f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    t0, chunk = time.time(), None
    try:
        frames = env.frames.copy()
        for g in range(int(ticks)):
            if g % 12 == 0:
                chunk = prior(frames)
            if g % every == 0:
                t = env.telem()
                for j in range(n):
                    if not r3_rank.bright(frames[j][..., ::-1]):
                        continue
                    key = f"ng{seed}_{j}_{ep[j]}"
                    path = FR / "ng" / f"{key}_{g:05d}.jpg"
                    pool.submit(save, str(path), frames[j].copy())
                    rows.append({"path": str(path).replace("\\", "/"), "src": "ng", "ep": key, "tick": g, **tel_row(t, j)})
            frames = env.step(chunk[:, g % 12]).copy()
            ep += env.dones()
            if len(rows) >= target:
                break
            if g % 200 == 0:
                print(f"{g} ticks {len(rows)} frames {time.time() - t0:.0f}s", flush=True)
    finally:
        env.close()
        pool.shutdown()
        del ng
        torch.cuda.empty_cache()
    print(f"{len(rows)} frames in {time.time() - t0:.0f}s")
    index(rows, "frames_ng.jsonl")


def merge(per="29", seed="1"):
    rng, by = np.random.default_rng(int(seed)), {}
    for r in frames_index("frames_ng.jsonl"):
        by.setdefault(r["ep"], []).append(r)
    ng = [g[i] for g in by.values() for i in rng.permutation(len(g))[: int(per)]]
    index(frames_index("frames_babble.jsonl") + sorted(ng, key=lambda r: r["path"]))


def serve(ctx="8192", img="560", ub="4096", slots="2"):
    repo, gguf, proj = r3_rank.MODELS["qwen"]
    d = next((r3_rank.HUB / repo / "snapshots").iterdir())
    cmd = ["C:/Users/Asav/tools/llamacpp/llama-server.exe", "-m", str(d / gguf), "--mmproj", str(d / proj), "--host", "127.0.0.1", "--port", "8091"]
    cmd += ["-np", slots, "-c", ctx, "-ngl", "99", "-fa", "on", "--jinja", "-b", ub, "-ub", ub, "--image-max-tokens", img, "-t", "4"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2")
    OUT.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, env=env, stdout=open(OUT / "server_qwen.log", "wb"), stderr=subprocess.STDOUT, creationflags=0x00000208)
    (OUT / "server.pid").write_text(str(p.pid))
    print(p.pid)


def one(path):
    top = r3_rank.chat([r3_rank.txt(r3_rank.BRIEF["sm64"]), r3_rank.shot(path, "sm64"), r3_rank.txt(Q)], 1, top=20)["logprobs"]["content"][0]["top_logprobs"]
    y, n = (sum(np.exp(t["logprob"]) for t in top if t["token"].strip().lower() == k) for k in ("yes", "no"))
    return {"path": path, "p": float(y / (y + n)) if y + n else 0.5, "mass": float(y + n)}


def label(workers="2"):
    lab = OUT / "labels.jsonl"
    done = {json.loads(l)["path"] for l in open(lab)} if lab.exists() else set()
    todo = [r["path"] for r in frames_index() if r["path"] not in done]
    f, t0 = open(lab, "a"), time.time()
    for k, row in enumerate(ThreadPoolExecutor(int(workers)).map(one, todo)):
        f.write(json.dumps(row) + "\n")
        f.flush()
        if k % 50 == 49:
            print(f"{k + 1}/{len(todo)} {(k + 1) / (time.time() - t0):.2f} frames/s", flush=True)
    print(f"done {len(todo)} in {time.time() - t0:.0f}s")


def read_batch(paths):
    import torch

    ims = [cv2.imread(p)[..., ::-1] for p in paths]
    return torch.from_numpy(np.ascontiguousarray(np.stack(ims)))


def feats(paths, dino, dev, batch=48):
    import torch

    from couch.agent.phi import embed

    out, by = torch.zeros(len(paths), 1536), {}
    for i, p in enumerate(paths):
        by.setdefault(cv2.imread(p).shape, []).append(i)
    for idx in by.values():
        for i in range(0, len(idx), batch):
            j = idx[i : i + batch]
            out[j] = embed(dino, read_batch([paths[k] for k in j]).to(dev), dev).cpu()
    return out


def cache(name="feat.pt", src="frames.jsonl"):
    import torch

    from couch.agent.phi import load_dino

    dev = torch.device("cuda")
    rows = frames_index(src)
    paths = [r["path"] for r in rows]
    dino = load_dino(dev)
    t0 = time.time()
    X = feats(paths, dino, dev)
    torch.save({"paths": paths, "X": X}, OUT / name)
    print(name, tuple(X.shape), f"{time.time() - t0:.0f}s")


def cache_pairs():
    import torch

    from couch.agent.phi import load_dino

    dev = torch.device("cuda")
    paths = sorted({q["path"] for p in json.load(open("runs/r3/pairs.json")) if p["game"] == "sm64" for q in (p["a"], p["b"])})
    dino = load_dino(dev)
    X = feats(paths, dino, dev)
    torch.save({"paths": paths, "X": X}, OUT / "feat_pairs.pt")
    print("feat_pairs", tuple(X.shape))


def logit(p, clip=4.0):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.clip(np.log(p / (1 - p)), -clip, clip)


def spearman(a, b):
    r = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(r(a), r(b))[0, 1])


def train(seed="0", epochs="400", patience="40", lr="3e-4", wd="1e-4", clip="4.0"):
    import torch

    from couch.agent.phi import head

    dev = torch.device("cuda")
    blob = torch.load(OUT / "feat.pt", weights_only=False)
    lab = {json.loads(l)["path"]: json.loads(l)["p"] for l in open(OUT / "labels.jsonl")}
    rows = {r["path"]: r for r in frames_index()}
    keep = [i for i, p in enumerate(blob["paths"]) if p in lab]
    X = blob["X"][keep].to(dev)
    paths = [blob["paths"][i] for i in keep]
    y = torch.tensor(logit([lab[p] for p in paths], float(clip)), dtype=torch.float32, device=dev)
    eps = sorted({rows[p]["ep"] for p in paths})
    rng = np.random.default_rng(int(seed))
    held = set(np.array(eps)[rng.permutation(len(eps))[: max(1, round(0.15 * len(eps)))]].tolist())
    te = torch.tensor([rows[p]["ep"] in held for p in paths], device=dev)
    tr = ~te
    mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-3)
    Z = (X - mu) / sd
    torch.manual_seed(int(seed))
    net = head().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(wd))
    ztr, ytr, zte, yte = Z[tr], y[tr], Z[te], y[te]
    best, best_state, bad = 1e9, None, 0
    for e in range(int(epochs)):
        net.train()
        perm = torch.randperm(len(ztr), device=dev)
        for i in range(0, len(perm), 256):
            j = perm[i : i + 256]
            loss = torch.nn.functional.huber_loss(net(ztr[j]).squeeze(1), ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.huber_loss(net(zte).squeeze(1), yte).item()
            t = torch.nn.functional.huber_loss(net(ztr).squeeze(1), ytr).item()
        if v < best - 1e-4:
            best, best_state, bad = v, {k: x.detach().clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
        if e % 20 == 0 or bad == 0:
            print(f"epoch {e} train {t:.4f} held {v:.4f} best {best:.4f}", flush=True)
        if bad >= int(patience):
            break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pr = net(zte).squeeze(1).clamp(-float(clip), float(clip)).cpu().numpy()
        prt = net(ztr).squeeze(1).clamp(-float(clip), float(clip)).cpu().numpy()
    gt, gtt = yte.cpu().numpy(), ytr.cpu().numpy()
    s = lambda v: 1 / (1 + np.exp(-v))
    out = {
        "n_train": int(tr.sum()), "n_held": int(te.sum()), "episodes": len(eps), "episodes_held": len(held),
        "held_huber": best, "train_huber": float(np.mean(np.where(np.abs(gtt - prt) < 1, 0.5 * (gtt - prt) ** 2, np.abs(gtt - prt) - 0.5))),
        "held_pearson_logit": float(np.corrcoef(gt, pr)[0, 1]), "held_spearman": spearman(gt, pr),
        "held_pearson_p": float(np.corrcoef(s(gt), s(pr))[0, 1]), "held_mae_p": float(np.abs(s(gt) - s(pr)).mean()),
        "train_pearson_logit": float(np.corrcoef(gtt, prt)[0, 1]), "train_spearman": spearman(gtt, prt),
        "held_std_label_p": float(s(gt).std()), "held_std_pred_p": float(s(pr).std()), "epochs": e + 1,
    }
    for src in ("babble", "ng"):
        m = np.array([rows[p]["src"] == src for p in paths])[te.cpu().numpy()]
        if m.sum() > 2:
            out[f"held_{src}"] = {"n": int(m.sum()), "pearson": float(np.corrcoef(gt[m], pr[m])[0, 1]), "spearman": spearman(gt[m], pr[m])}
    torch.save({"head": net.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "clip": float(clip), "encoder": "facebook/dinov3-vitb16-pretrain-lvd1689m", "held_episodes": sorted(held), "metrics": out}, OUT / "phi.pt")
    json.dump(out, open(OUT / "train.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def scores():
    import torch

    from couch.agent.phi import head

    k = torch.load(OUT / "phi.pt", weights_only=False)
    dev = torch.device("cuda")
    net = head().to(dev).eval()
    net.load_state_dict(k["head"])
    mu, sd, clip = k["mu"].to(dev), k["sd"].to(dev), k["clip"]
    out = {}
    for name in ("feat.pt", "feat_pairs.pt"):
        b = torch.load(OUT / name, weights_only=False)
        with torch.no_grad():
            z = net(((b["X"].to(dev) - mu) / sd)).squeeze(1).clamp(-clip, clip)
            out |= dict(zip(b["paths"], torch.sigmoid(z).cpu().numpy().tolist()))
    json.dump(out, open(OUT / "phi_scores.json", "w"))
    print(len(out), "scores")


def v3_table():
    out, on = {}, False
    for line in open("runs/r3b/report.txt", encoding="utf8"):
        if line.startswith("== "):
            on = line.strip() == "== sm64 pyes_plain"
        elif on and " | " in line and not line.startswith("group"):
            c = [x.strip() for x in line.split("|")]
            out[c[0]] = (c[2], c[5], c[6])
    return out


def pairs():
    v3 = v3_table()
    s = json.load(open(OUT / "phi_scores.json"))
    ps = [p for p in json.load(open("runs/r3/pairs.json")) if p["game"] == "sm64" and p["a"]["path"] in s and p["b"]["path"] in s]
    kind = lambda p: "babble" if p["src"].startswith("babble") else "film"
    groups = [(t, [p for p in ps if p["tier"] == t]) for t in sorted({p["tier"] for p in ps})]
    wet = [p for p in ps if "water" in (p["a"]["cat"], p["b"]["cat"])]
    groups += [("water_vs_anything", wet), ("water_vs_inside", [p for p in wet if p["tier"][:2] in ("T1", "T2")]), ("water_vs_neardoor", [p for p in wet if p["tier"][:2] == "T3"])]
    groups += [("both_film", [p for p in ps if kind(p["a"]) == kind(p["b"]) == "film"]), ("both_babble", [p for p in ps if kind(p["a"]) == kind(p["b"]) == "babble"])]
    groups += [("mixed_film_babble", [p for p in ps if kind(p["a"]) != kind(p["b"])]), ("ALL", ps)]
    print("group | n | Phi acc | Phi acc top-50% by gap | Phi mean good / bad || V3 acc | V3 acc top-50% | V3 mean good / bad")
    for name, g in groups:
        if not g:
            continue
        good = np.array([s[p[p["truth"]]["path"]] for p in g])
        bad = np.array([s[p["b" if p["truth"] == "a" else "a"]["path"]] for p in g])
        gap = good - bad
        top = np.argsort(-np.abs(gap), kind="stable")[: (len(g) + 1) // 2]
        w = v3.get(name, ("-", "-", "-"))
        print(f"{name} | {len(g)} | {r3_rank.wilson(int((gap > 0).sum()), len(g))} | {r3_rank.wilson(int((gap[top] > 0).sum()), len(top))} | {good.mean():.3f} / {bad.mean():.3f} || {w[0]} | {w[1]} | {w[2]}")


def regions():
    s = json.load(open(OUT / "phi_scores.json"))
    lab = {json.loads(l)["path"]: json.loads(l)["p"] for l in open(OUT / "labels.jsonl")}
    rows = [r for r in frames_index() if r["path"] in s]
    meta = {q["path"]: q for p in json.load(open("runs/r3/pairs.json")) if p["game"] == "sm64" for q in (p["a"], p["b"])}
    for tag, sel in (("collected(babble+ng)", rows), ("collected babble", [r for r in rows if r["src"] == "babble"]), ("collected ng", [r for r in rows if r["src"] == "ng"])):
        print(f"\n-- mean Phi (and VLM P(yes)) by telemetry region, {tag}")
        print("region | n | mean Phi | sd Phi | mean VLM | mean d_door")
        for c in REGIONS + (None,):
            g = [r for r in sel if r["cat"] == c]
            if not g:
                continue
            v, w = np.array([s[r["path"]] for r in g]), np.array([lab.get(r["path"], np.nan) for r in g])
            print(f"{c} | {len(g)} | {v.mean():.3f} | {v.std():.3f} | {np.nanmean(w):.3f} | {np.mean([r['d'] for r in g]):.0f}")
    print("\n-- mean Phi by telemetry region, R3a film pair frames (640x360 crops)")
    print("region | n | mean Phi")
    for c in REGIONS:
        g = [q for q in meta.values() if q["cat"] == c and not q["src"].startswith("babble") and q["path"] in s]
        if g:
            v = np.array([s[q["path"]] for q in g])
            print(f"{c} | {len(g)} | {v.mean():.3f}")
    print("\n-- mean Phi by 1000-unit door distance, level 16 on the grounds (y > 0), collected frames")
    print("bin | n | mean Phi | sd | mean VLM")
    g = [r for r in rows if r["level"] == 16 and r["y"] > 0]
    b = np.minimum((np.array([r["d"] for r in g]) // 1000).astype(int), 12)
    V, W = np.array([s[r["path"]] for r in g]), np.array([lab.get(r["path"], np.nan) for r in g])
    for k in sorted(set(b.tolist())):
        m = b == k
        print(f"{k * 1000}-{k * 1000 + 999} | {int(m.sum())} | {V[m].mean():.3f} | {V[m].std():.3f} | {np.nanmean(W[m]):.3f}")
    print("\n-- mean Phi by 1000-unit door distance, level 16 water (y < -50)")
    g = [r for r in rows if r["level"] == 16 and r["y"] < -50]
    if g:
        b = np.minimum((np.array([r["d"] for r in g]) // 1000).astype(int), 12)
        for k in sorted(set(b.tolist())):
            m = b == k
            v = np.array([s[r["path"]] for r in g])[m]
            print(f"{k * 1000}-{k * 1000 + 999} | {int(m.sum())} | {v.mean():.3f} | {v.std():.3f}")


def walk(stride="8", span="140", mode="near"):
    import torch

    from couch.adapter.fleet import TELEM
    from couch.agent.phi import Phi

    best = None
    for ep in sorted(BAB.glob("shard*/ep*")):
        t = np.fromfile(ep / "telem.bin", TELEM)
        d = np.hypot(t["x"], t["z"] + 3155)
        ok = (t["level"] == 16) & (t["y"] > 0) & (t["y"] < 1200)
        for i in range(0, len(t) - int(span), 10):
            j = i + int(span)
            if not ok[i : j + 1].all() or d[i] - d[j] < 2500:
                continue
            k = d[j] if mode == "near" else -(d[i] - d[j])
            if best is None or k < best[0]:
                best = (k, ep, i, j)
    if best is None:
        print("no walk found")
        return
    _, ep, i, j = best
    t = np.fromfile(ep / "telem.bin", TELEM)
    drop = np.hypot(t["x"][i], t["z"][i] + 3155) - np.hypot(t["x"][j], t["z"][j] + 3155)
    o, blob = np.load(ep / "offsets.npy"), (ep / "frames.bin").read_bytes()
    ks = list(range(i, j + 1, int(stride)))
    ims = [cv2.imdecode(np.frombuffer(blob[o[k] : o[k + 1]], np.uint8), 1)[..., ::-1] for k in ks]
    phi = Phi("cuda")
    v = phi(torch.from_numpy(np.ascontiguousarray(np.stack(ims))).cuda()).cpu().numpy()
    print(f"walk {ep.parent.name}/{ep.name} ticks {i}-{j} door distance {np.hypot(t['x'][i], t['z'][i] + 3155):.0f} -> {np.hypot(t['x'][j], t['z'][j] + 3155):.0f} (drop {drop:.0f})")
    print("tick | d_door | y | Phi")
    for k, p in zip(ks, v):
        print(f"{k} | {np.hypot(t['x'][k], t['z'][k] + 3155):.0f} | {t['y'][k]:.0f} | {p:.3f}")
    print(f"pearson(Phi, -d) {np.corrcoef(v, -np.hypot(t['x'][ks], t['z'][ks] + 3155))[0, 1]:.3f} spearman {spearman(v, -np.hypot(t['x'][ks], t['z'][ks] + 3155)):.3f}")


def bench(n="48", reps="30"):
    import torch

    from couch.agent.phi import Phi

    phi = Phi("cuda", batch=int(n))
    x = torch.randint(0, 255, (int(n), 240, 320, 3), dtype=torch.uint8, device="cuda")
    for _ in range(5):
        phi(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(int(reps)):
        t0 = time.perf_counter()
        phi(x)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    print(f"Phi n={n} 240x320: mean {ts.mean():.2f} ms, median {np.median(ts):.2f} ms, p95 {np.percentile(ts, 95):.2f} ms, {int(n) * 1000 / ts.mean():.0f} frames/s")


def stats():
    lab = [json.loads(l) for l in open(OUT / "labels.jsonl")]
    rows = {r["path"]: r for r in frames_index()}
    p = np.array([r["p"] for r in lab])
    print(f"labels {len(p)} mean {p.mean():.3f} sd {p.std():.3f} min {p.min():.4f} max {p.max():.4f} mean mass {np.mean([r['mass'] for r in lab]):.3f} min mass {min(r['mass'] for r in lab):.3f}")
    h, e = np.histogram(p, bins=10, range=(0, 1))
    print("histogram of P(yes): " + " ".join(f"[{e[i]:.1f},{e[i + 1]:.1f}) {h[i]}" for i in range(10)))
    for src in ("babble", "ng"):
        q = np.array([r["p"] for r in lab if rows[r["path"]]["src"] == src])
        print(f"{src}: n {len(q)} mean {q.mean():.3f} sd {q.std():.3f}")
    print("mean P(yes) by telemetry region (evaluation only): " + ", ".join(f"{c}={np.mean([r['p'] for r in lab if rows[r['path']]['cat'] == c]):.3f} (n={sum(rows[r['path']]['cat'] == c for r in lab)})" for c in REGIONS if any(rows[r["path"]]["cat"] == c for r in lab)))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
