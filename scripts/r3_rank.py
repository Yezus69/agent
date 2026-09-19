import base64
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml

OUT = Path("runs/r3")
URL = "http://127.0.0.1:8091"
HUB = Path.home() / ".cache/huggingface/hub"
MODELS = {
    "gemma": ("models--google--gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf", "gemma-4-26B-it-mmproj.gguf"),
    "qwen": ("models--unsloth--Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf", "mmproj-F16.gguf"),
}
BRIEF = {
    "sm64": " ".join(yaml.safe_load(open("couch/configs/sm64.yaml"))["brief"].split()),
    "mz": "Montezuma's Revenge (Atari 2600). The explorer must collect keys, open doors, avoid hazards and reach new rooms of the pyramid. Touching a hazard or falling too far loses a life.",
}


def serve(name, ctx="8192", img="560", ub="4096"):
    repo, gguf, proj = MODELS[name]
    d = next((HUB / repo / "snapshots").iterdir())
    cmd = ["C:/Users/Asav/tools/llamacpp/llama-server.exe", "-m", str(d / gguf), "--mmproj", str(d / proj), "--host", "127.0.0.1", "--port", "8091"]
    cmd += ["-np", "2", "-c", ctx, "-ngl", "99", "-fa", "on", "--jinja", "-b", ub, "-ub", ub, "--image-max-tokens", img, "-t", "4"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2")
    OUT.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, env=env, stdout=open(OUT / f"server_{name}.log", "wb"), stderr=subprocess.STDOUT, creationflags=0x00000208)
    (OUT / "server.pid").write_text(str(p.pid))
    print(p.pid)


def cat(level, x, y, z):
    d = float(np.hypot(x, z + 3155))
    if level == 6:
        return "bob" if x < -3400 else "lobby" if x > -3000 else None
    if level != 16:
        return None
    return "water" if y < -50 else "near" if d < 1500 and y > 200 else None if y < 0 else "far" if d > 5000 else "mid"


def bright(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return g.mean() > 40 and (g < 16).mean() < 0.35


def film_pool(rng, per=260):
    pool = []
    for mp4 in sorted(Path("runs/r0/d").glob("run*/visible/play.mp4")):
        run = mp4.parent.parent
        R = [json.loads(l) for l in open(run / "telem.jsonl")]
        L, cand, last = [r["level"] for r in R], [], None
        lost = np.cumsum([r["dead"] and not q["dead"] for q, r in zip([R[0]] + R, R)])
        for k in range(len(R) // 2 - 1):
            s = 2 * (k + 1)
            r = R[s - 2]
            c = cat(r["level"], r["x"], r["y"], r["z"])
            pos = np.array([r["x"], r["y"], r["z"]], float)
            if c is None or r["dead"] or not pos.any() or len(set(L[max(0, s - 14) : s + 12])) > 1:
                continue
            if last is not None and np.linalg.norm(pos - last[0]) < 40 and s - last[1] < 60:
                continue
            last = (pos, s)
            cand.append({"src": run.name, "idx": k, "cat": c, "level": r["level"], "x": r["x"], "y": r["y"], "z": r["z"], "d": float(np.hypot(r["x"], r["z"] + 3155)), "lost": int(lost[s - 2])})
        keep = {}
        for c in sorted({q["cat"] for q in cand}):
            qs = [q for q in cand if q["cat"] == c]
            for q in rng.permutation(qs)[:per]:
                keep[q["idx"]] = q
        cap, k = cv2.VideoCapture(str(mp4)), 0
        while keep and k <= max(keep):
            ok, im = cap.read()
            if k in keep and ok and bright(im[20:336]):
                q = keep[k]
                q["path"] = str(OUT / f"frames/sm64/{q['src']}_{k:05d}.jpg").replace("\\", "/")
                cv2.imwrite(q["path"], im[20:336], [cv2.IMWRITE_JPEG_QUALITY, 92])
                pool.append(q)
            k += 1
    return pool


def babble_pool(rng):
    from couch.adapter.fleet import TELEM

    pool = []
    for ep in sorted(Path("runs/r0/sm64-fleet/babble").glob("shard*/ep*")):
        t, o, prefix = np.fromfile(ep / "telem.bin", TELEM), np.load(ep / "offsets.npy"), json.load(open(ep / "meta.json"))["prefix"]
        d, blob = np.hypot(t["x"], t["z"] + 3155), (ep / "frames.bin").read_bytes()
        live = np.arange(len(t)) >= prefix
        picks = set(rng.choice(np.flatnonzero(live), 4, replace=False).tolist())
        for m, n in ((live & (d < 6300) & (t["y"] > 0), 3), (live & (t["y"] < -100), 2), (live & (d > 8800) & (t["y"] > 0), 1)):
            picks |= set(rng.permutation(np.flatnonzero(m))[:n].tolist())
        for i in sorted(picks):
            c, raw = cat(16, t["x"][i], t["y"][i], t["z"][i]), blob[o[i] : o[i + 1]]
            if c is None or not bright(cv2.imdecode(np.frombuffer(raw, np.uint8), 1)):
                continue
            src = f"{ep.parent.name}_{ep.name}"
            path = OUT / f"frames/sm64/babble_{src}_{i:05d}.jpg"
            path.write_bytes(raw)
            pool.append({"src": "babble_" + src, "idx": int(i), "cat": c, "level": 16, "x": float(t["x"][i]), "y": float(t["y"][i]), "z": float(t["z"][i]), "d": float(d[i]), "path": str(path).replace("\\", "/")})
    return pool


def draw(rng, pool, test, used):
    qs = [q for q in pool if test(q) and q["path"] not in used] or [q for q in pool if test(q)]
    srcs = sorted({q["src"] for q in qs})
    src = srcs[rng.integers(len(srcs))]
    q = rng.permutation([q for q in qs if q["src"] == src])[0]
    used.add(q["path"])
    return q


def sm64_pairs(seed="0"):
    rng = np.random.default_rng(int(seed))
    (OUT / "frames/sm64").mkdir(parents=True, exist_ok=True)
    film, bab = film_pool(rng), babble_pool(rng)
    print({c: sum(q["cat"] == c for q in film) for c in ("bob", "lobby", "near", "mid", "far", "water")}, {c: sum(q["cat"] == c for q in bab) for c in ("mid", "far", "water")})
    is_in = lambda *cs: lambda q: q["cat"] in cs
    tiers = [
        ("T1_bobroom_vs_grounds", 80, film, is_in("bob"), film, is_in("near", "mid", "far", "water")),
        ("T2_lobby_vs_grounds", 80, film, is_in("lobby"), film, is_in("near", "mid", "far", "water")),
        ("T2b_bobroom_vs_lobby", 60, film, is_in("bob"), film, is_in("lobby")),
        ("T3_neardoor_vs_moat_or_far", 70, film, is_in("near"), film, is_in("water", "far")),
        ("T3x_neardoor_vs_babble_moat_or_far", 30, film, is_in("near"), bab, is_in("water", "far")),
        ("T4_film_dist_gap", 50, film, is_in("near", "mid", "far"), film, is_in("mid", "far")),
        ("T4_babble_dist_gap", 50, bab, is_in("mid", "far"), bab, is_in("far")),
        ("T3c_neardoor_vs_far_same_lives", 60, film, is_in("near"), film, is_in("far")),
        ("T4c_film_dist_gap_same_lives", 40, film, is_in("near", "mid", "far"), film, is_in("mid", "far")),
    ]
    pairs = []
    for tier, n, gp, gt, bp, bt in tiers:
        used, k = set(), 0
        while k < n:
            good, bad = draw(rng, gp, gt, used), draw(rng, bp, bt, used)
            if tier.startswith("T4") and (bad["d"] - good["d"] < 2500 or (good["cat"] == "near" and bad["d"] > 5000)):
                continue
            if "same_lives" in tier and good["lost"] != bad["lost"]:
                continue
            a, b = (good, bad) if rng.random() < 0.5 else (bad, good)
            pairs.append({"id": f"sm64_{tier.split('_')[0]}_{len(pairs):04d}", "game": "sm64", "tier": tier, "a": a, "b": b, "truth": "a" if a is good else "b"})
            k += 1
    old = [p for p in json.load(open(OUT / "pairs.json")) if p["game"] != "sm64"] if (OUT / "pairs.json").exists() else []
    json.dump(old + pairs, open(OUT / "pairs.json", "w"), indent=1)
    print(len(pairs), "sm64 pairs")


def mz_pairs(seed="0", steps="400000"):
    import ale_py
    import ale_py.roms

    ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
    rng, e = np.random.default_rng(int(seed)), ale_py.ALEInterface()
    e.setInt("random_seed", int(seed))
    e.setFloat("repeat_action_probability", 0.25)
    e.setInt("frame_skip", 6)
    e.loadROM(ale_py.roms.MontezumaRevenge)
    legal = e.getLegalActionSet()
    (OUT / "frames/mz").mkdir(parents=True, exist_ok=True)
    tel = lambda: dict(zip(("room", "x", "y", "lives"), map(int, e.getRAM()[[3, 42, 43, 58]])))
    cells, pool, seen, total, t0 = {}, [], {}, 0, time.time()
    e.reset_game()
    full = tel()["lives"]
    cells[0] = {"state": e.cloneState(), "n": 0, "score": 0, "len": 0}

    def keep(h, tag, cap):
        im, t, score, n = h
        k = (tag, t["room"], t["x"] // 4, t["y"] // 4, score)
        if seen.get(k, 0) < cap:
            seen[k] = seen.get(k, 0) + 1
            path = OUT / f"frames/mz/{tag}_{n:07d}.png"
            cv2.imwrite(str(path), im[..., ::-1])
            pool.append({"src": "goexplore", "idx": n, "cat": tag, **t, "score": score, "path": str(path).replace("\\", "/")})

    while total < int(steps):
        ks = list(cells)
        w = np.array([1 / (cells[k]["n"] + 1) ** 0.5 * (1 + 3 * (cells[k]["score"] > 0)) for k in ks])
        c = cells[ks[rng.choice(len(ks), p=w / w.sum())]]
        c["n"] += 1
        e.restoreState(c["state"])
        score, hist, a = c["score"], [], rng.integers(18)
        for j in range(100):
            a = rng.integers(18) if rng.random() < 0.1 else a
            score += e.act(legal[a])
            total += 1
            t = tel()
            hist.append((e.getScreenRGB().copy(), t, score, total))
            if e.game_over():
                break
            k = (t["room"], t["x"] // 8, t["y"] // 8, score)
            still = len(hist) > 2 and hist[-2][1]["y"] == t["y"] == hist[-3][1]["y"]
            if t["lives"] == full and still and (k not in cells or c["len"] + j < cells[k]["len"]):
                cells[k] = {"state": e.cloneState(), "n": cells.get(k, {"n": 0})["n"], "score": score, "len": c["len"] + j}
        lives = [h[1]["lives"] for h in hist]
        lost = [i for i in range(1, len(hist)) if lives[i] < lives[i - 1]]
        for i in lost:
            if i + 3 < len(hist) and lives[i - 1] == full and hist[i + 3][1] == hist[i][1]:
                keep(hist[i + 3], "death", 3)
        for i in range(2, len(hist) - 25):
            y = [h[1]["y"] for h in hist[i - 2 : i + 1]]
            if lives[i] == full and len(set(y)) == 1 and not any(i - 12 <= l <= i + 25 for l in lost):
                keep(hist[i], "key" if hist[i][2] >= 100 else "alive", 1)
    print(f"{total} steps {time.time() - t0:.0f}s cells {len(cells)} max score {max(c['score'] for c in cells.values())} rooms {sorted({k[0] for k in cells if k})}")
    print({c: sum(q["cat"] == c for q in pool) for c in ("alive", "key", "death")}, "new-room frames", sum(q["room"] != 1 for q in pool))
    tiers = [
        ("M1_key_vs_nokey", 100, lambda q: q["cat"] == "key" and q["room"] == 1, lambda q: q["cat"] == "alive" and q["room"] == 1),
        ("M2_alive_vs_death", 75, lambda q: q["cat"] == "alive", lambda q: q["cat"] == "death" and q["score"] == 0),
        ("M3_newroom_vs_startroom", 50, lambda q: q["cat"] != "death" and q["room"] != 1, lambda q: q["cat"] != "death" and q["room"] == 1),
        ("M3e_newroom_vs_startroom_equal_score", 600, lambda q: q["cat"] != "death" and q["room"] != 1, lambda q: q["cat"] != "death" and q["room"] == 1),
    ]
    pairs = []
    for tier, n, gt, bt in tiers:
        used = set()
        if not any(map(gt, pool)) or not any(map(bt, pool)):
            continue
        for _ in range(n):
            good, bad = draw(rng, pool, gt, used), draw(rng, pool, bt, used)
            if tier.startswith("M3") and (bad["score"] > good["score"] or ("M3e" in tier and bad["score"] != good["score"])):
                continue
            a, b = (good, bad) if rng.random() < 0.5 else (bad, good)
            pairs.append({"id": f"mz_{tier[:2]}_{len(pairs):04d}", "game": "mz", "tier": tier, "a": a, "b": b, "truth": "a" if a is good else "b"})
    old = [p for p in json.load(open(OUT / "pairs.json")) if p["game"] != "mz"] if (OUT / "pairs.json").exists() else []
    json.dump(old + pairs, open(OUT / "pairs.json", "w"), indent=1)
    print({t[0]: sum(p["tier"] == t[0] for p in pairs) for t in tiers})


def jpeg(path, px):
    im = cv2.imread(str(path))
    k = (px / (im.shape[0] * im.shape[1])) ** 0.5
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if px else im
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()


def ask(game, first, second, px=0):
    img = lambda f: {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg(f, px)}}
    txt = lambda t: {"type": "text", "text": t}
    content = [txt(BRIEF[game] + "\n\nTwo screenshots from this game follow.\nScreenshot A:"), img(first), txt("Screenshot B:"), img(second)]
    content.append(txt("Which screenshot, A or B, shows the player further along toward the game's objective? Answer with one letter."))
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20}
    body["chat_template_kwargs"] = {"enable_thinking": False}
    r = requests.post(URL + "/v1/chat/completions", json=body, timeout=600).json()
    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    a, b = (sum(np.exp(t["logprob"]) for t in top if t["token"].strip() == k) for k in "AB")
    return (float(a / (a + b)) if a + b else 0.5), float(a + b)


def rank(model, game, px="0", stride="1"):
    px = int(px)
    pairs = [p for p in json.load(open(OUT / "pairs.json")) if p["game"] == game][:: int(stride)]
    path = OUT / f"rank_{model}_{game}_px{px}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    todo = [p for p in pairs if p["id"] not in done]
    f, t0 = open(path, "a"), time.time()

    def one(p):
        (ab, m1), (ba, m2) = ask(game, p["a"]["path"], p["b"]["path"], px), ask(game, p["b"]["path"], p["a"]["path"], px)
        return {"id": p["id"], "tier": p["tier"], "truth": p["truth"], "p_ab": ab, "p_ba": ba, "mass": min(m1, m2)}

    for k, row in enumerate(ThreadPoolExecutor(2).map(one, todo)):
        f.write(json.dumps(row) + "\n")
        f.flush()
        if k % 25 == 24:
            print(f"{k + 1}/{len(todo)} {2 * (k + 1) / (time.time() - t0):.2f} queries/s", flush=True)
    open(OUT / f"rank_{model}_{game}_px{px}.time.json", "a").write("\n" + json.dumps({"queries": 2 * len(todo), "wall_s": time.time() - t0}))


def wilson(k, n, z=1.96):
    if not n:
        return "-"
    c, h = (k + z * z / 2) / (n + z * z), z * (k * (n - k) / n + z * z / 4) ** 0.5 / (n + z * z)
    return f"{k}/{n} {k / n:.3f} [{c - h:.3f},{c + h:.3f}]"


def report(*files):
    for path in files:
        rows = [json.loads(l) for l in open(path)]
        tm = Path(path.replace(".jsonl", ".time.json"))
        print(f"\n== {path} {tm.read_text().splitlines() if tm.exists() else ''}")
        print("tier | n | acc order-averaged | acc single-order | acc top-50% confident | frac answering A | swap agreement | conf right / wrong | A+B mass min")
        for tier in sorted({r["tier"] for r in rows}) + ["ALL"]:
            rs = [r for r in rows if tier in (r["tier"], "ALL")]
            t = np.array([r["truth"] == "a" for r in rs])
            ab, ba = np.array([r["p_ab"] for r in rs]), np.array([r["p_ba"] for r in rs])
            s = (ab + 1 - ba) / 2
            right, conf = (s > 0.5) == t, np.abs(s - 0.5) * 2
            single = np.concatenate([(ab > 0.5) == t, (ba < 0.5) == t])
            top = np.argsort(-conf)[: (len(rs) + 1) // 2]
            print(
                f"{tier} | {len(rs)} | {wilson(int(right.sum()), len(rs))} | {wilson(int(single.sum()), len(single))} | {wilson(int(right[top].sum()), len(top))} | "
                f"{np.concatenate([ab > 0.5, ba > 0.5]).mean():.3f} | {((ab > 0.5) == (ba < 0.5)).mean():.3f} | "
                f"{conf[right].mean() if right.any() else 0:.3f} / {conf[~right].mean() if (~right).any() else 0:.3f} | {min(r['mass'] for r in rs):.3f}"
            )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
