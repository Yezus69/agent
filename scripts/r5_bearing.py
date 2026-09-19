import base64
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.r3_rank as r3
import scripts.r4_coach as r4

OUT = r4.REPO / "runs/r5/bearing"
BEAR = ["ahead", "left", "right", "behind"]
BEAR_TEXT = {
    "ahead": "away from the camera (deeper into the picture)",
    "left": "to the left of the picture",
    "right": "to the right of the picture",
    "behind": "toward the camera or behind the viewpoint",
    "cannot": "cannot tell",
}
PAIR_TEXT = {"first": "first", "second": "second", "same": "about the same", "cannot": "cannot tell"}


def paths(root=None):
    p = Path(root) if root else r4.CLIPS
    return p, sorted(p.glob("*.npz"))


def sample(seed, n="1200", pairs="500", root=None):
    rng, n, pairs = np.random.default_rng(int(seed)), int(n), int(pairs)
    _, clips = paths(root)
    if not clips:
        raise RuntimeError("no clips")
    names = [p.stem for p in clips]
    frames = [{"id": f"f{i:04d}", "clip": names[rng.integers(len(names))], "t": int(rng.integers(r4.T))} for i in range(n)]
    ps = []
    for i in range(pairs):
        t = int(rng.integers(r4.T - 20))
        ps.append({"id": f"p{i:04d}", "clip": names[rng.integers(len(names))], "t": t, "t1": t + 20})
    order = list(np.array(list(BEAR_TEXT), object)[rng.permutation(len(BEAR_TEXT))])
    out = {"seed": int(seed), "clips": len(clips), "bearing_order": order, "frames": frames, "pairs": ps}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "sample.json", "w"), indent=1)
    print(f"sample frames={n} pairs={pairs} clips={len(clips)} seed={seed}")


def image(name, tick):
    z = r4.load(name)
    im = r4.frame(z, tick)
    raw = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}


def options(mapping):
    return "\n".join(f"{k}. {v}" for k, v in mapping.items()) + "\nAnswer with one digit."


def tasks(perms):
    s = json.load(open(OUT / "sample.json"))
    out = []
    for q in s["frames"]:
        out.append({**q, "qid": q["id"] + ":visible", "kind": "visible", "map": {"yes": "yes", "no": "no"}})
        for k in range(int(perms)):
            order = np.roll(s["bearing_order"], -k).tolist()
            out.append({**q, "qid": q["id"] + f":bearing:{k}", "kind": "bearing", "map": {str(i + 1): v for i, v in enumerate(order)}})
    for q in s["pairs"]:
        for rev in range(2):
            out.append({**q, "qid": q["id"] + f":pair:{rev}", "kind": "pair", "reverse": rev, "map": {"first": "first", "second": "second", "about": "same", "cannot": "cannot"}})
    return out


def query(url, q):
    if q["kind"] == "visible":
        content = [image(q["clip"], q["t"]), r3.txt("Is the castle's front entrance visible in this image? Answer yes or no.")]
    elif q["kind"] == "bearing":
        m = {k: BEAR_TEXT[v] for k, v in q["map"].items()}
        content = [image(q["clip"], q["t"]), r3.txt("Mario must reach the castle's front door. From this camera view, which way does he have to travel?\n" + options(m))]
    else:
        a, b = (q["t1"], q["t"]) if q["reverse"] else (q["t"], q["t1"])
        content = [image(q["clip"], a), r3.txt("Second image:"), image(q["clip"], b), r3.txt("In which image is Mario closer to the castle's front door? Answer first, second, about the same, or cannot tell.")]
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    response = r4.requests.post(url + "/v1/chat/completions", json=body, timeout=600).json()
    top = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    mass = {k: float(sum(np.exp(x["logprob"]) for x in top if x["token"].strip().lower() == k)) for k in q["map"]}
    return {**q, "top_logprobs": top, "token_mass": mass, "option_mass": sum(mass.values()), "wall_s": time.time() - t0, "usage": response.get("usage"), "timings": response.get("timings")}


def ask(url, perms="2"):
    path = OUT / "answers.jsonl"
    done = {json.loads(x)["qid"] for x in open(path)} if path.exists() else set()
    todo = [q for q in tasks(perms) if q["qid"] not in done]
    t0 = time.time()
    with open(path, "a") as f, ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(pool.map(lambda q: query(url, q), todo)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {row['qid']} mass={row['option_mass']:.3f} wall={row['wall_s']:.1f}s", flush=True)
    print(f"ask queries={len(todo)} elapsed={time.time() - t0:.1f}s")


def bucket(dx, dz, cam_yaw):
    rel = (np.arctan2(-dx, dz) - (-cam_yaw * np.pi / 32768 + np.pi) + np.pi) % (2 * np.pi) - np.pi
    return ("ahead", "right", "behind", "left")[int(np.floor((rel + np.pi / 4) / (np.pi / 2))) % 4]


def convention(files):
    got = {k: [0, 0] for k in ("up", "left", "right", "down")}
    expected = {"up": "ahead", "left": "left", "right": "right", "down": "behind"}
    for p in files:
        z = np.load(p)
        act, tel = z["act"], z["tel"]
        for i in range(len(act) - 5):
            cell = int(act[i, 0])
            x, y, name = cell % 5 - 2, cell // 5 - 2, r4.stick_name(cell)
            if name not in got or not ((x == 0 and abs(y) == 2) or (y == 0 and abs(x) == 2)) or not np.all(act[i:i + 5, 0] == cell):
                continue
            if not all(r4.NAMES.get(int(a)) == "ACT_WALKING" for a in tel["action"][i:i + 5]):
                continue
            dx, dz = float(tel["x"][i + 5] - tel["x"][i]), float(tel["z"][i + 5] - tel["z"][i])
            if np.hypot(dx, dz) < 1:
                continue
            got[name][1] += 1
            got[name][0] += bucket(dx, dz, int(tel["cam_yaw"][i])) == expected[name]
    line = "convention " + " ".join(f"{k}={v[0]}/{v[1]}={v[0] / v[1]:.3f}" for k, v in got.items() if v[1])
    print(line)
    if any(n == 0 or k / n <= .9 for k, n in got.values()):
        raise RuntimeError("stick convention check failed")


def truth(root=None):
    root, files = paths(root)
    r4.CLIPS = root
    convention(files)
    s = json.load(open(OUT / "sample.json"))
    needed = defaultdict(set)
    for q in s["frames"]:
        needed[q["clip"]].add(q["t"])
    for q in s["pairs"]:
        needed[q["clip"]].update((q["t"], q["t1"]))
    vals = {}
    for name, ticks in needed.items():
        z = r4.load(name)
        tel = z[3]
        for t in ticks:
            v = tel[t]
            dx, dz = r4.DOOR[0] - float(v["x"]), r4.DOOR[1] - float(v["z"])
            view, target = np.array([v["focus"][0] - v["cam"][0], v["focus"][2] - v["cam"][2]]), np.array([r4.DOOR[0] - v["cam"][0], r4.DOOR[1] - v["cam"][2]])
            den = np.linalg.norm(view) * np.linalg.norm(target)
            angle = float(np.arccos(np.clip(view @ target / den, -1, 1))) if den else np.pi
            vals[(name, t)] = {"distance": float(np.hypot(dx, dz)), "bucket": bucket(dx, dz, int(v["cam_yaw"])), "in_frustum": bool(angle < np.pi / 6), "eligible": bool(v["level"] == 16 and not (int(v["flags"]) & 2))}
    frames = [{**q, **vals[(q["clip"], q["t"])], "policy": re.match(r"[A-Za-z]+", q["clip"])[0]} for q in s["frames"]]
    pairs = [{**q, "a": vals[(q["clip"], q["t"])], "b": vals[(q["clip"], q["t1"])], "policy": re.match(r"[A-Za-z]+", q["clip"])[0]} for q in s["pairs"]]
    json.dump({"frames": frames, "pairs": pairs}, open(OUT / "truth.json", "w"), indent=1)
    print(f"truth frames={len(frames)} eligible={sum(q['eligible'] for q in frames)} pairs={len(pairs)}")


def auc(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    if y.sum() in (0, len(y)):
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    for v in np.unique(p):
        ix = np.flatnonzero(p == v)
        ranks[ix] = np.mean(np.flatnonzero(np.isin(order, ix)) + 1)
    return float((ranks[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))


def cmi(rows, pred):
    n, total = len(rows), 0.0
    for st in set(r["stratum"] for r in rows):
        ix = [i for i, r in enumerate(rows) if r["stratum"] == st]
        joint, cx, cy = Counter((pred[i], rows[i]["bucket"]) for i in ix), Counter(pred[i] for i in ix), Counter(rows[i]["bucket"] for i in ix)
        plug = sum(v / len(ix) * np.log2(v * len(ix) / (cx[x] * cy[y])) for (x, y), v in joint.items())
        total += len(ix) / n * (plug - (len(cx) - 1) * (len(cy) - 1) / (2 * len(ix) * np.log(2)))
    return float(total)


def entropy(rows):
    n, total = len(rows), 0.0
    for st in set(r["stratum"] for r in rows):
        ys = [r["bucket"] for r in rows if r["stratum"] == st]
        c = Counter(ys)
        total += len(ys) / n * (-sum(v / len(ys) * np.log2(v / len(ys)) for v in c.values()) + (len(c) - 1) / (2 * len(ys) * np.log(2)))
    return float(total)


def score():
    s, tr = json.load(open(OUT / "sample.json")), json.load(open(OUT / "truth.json"))
    ans = {q["qid"]: q for q in map(json.loads, open(OUT / "answers.jsonl"))}
    def dist(qs, allowed):
        ds = []
        for q in qs:
            x = {v: q["token_mass"].get(k, 0) for k, v in q["map"].items() if v in allowed}
            z = sum(x.values())
            ds.append(({k: v / z for k, v in x.items()} if z else {k: 0 for k in allowed}, q["option_mass"]))
        return {k: np.mean([d[0].get(k, 0) for d in ds]) for k in allowed}, np.mean([d[1] for d in ds])
    rows, vis = [], []
    dcut = np.quantile([q["distance"] for q in tr["frames"] if q["eligible"]], [1 / 3, 2 / 3])
    for q in tr["frames"]:
        if not q["eligible"]:
            continue
        v, _ = dist([ans[q["id"] + ":visible"]], ("yes", "no"))
        vis.append((q["in_frustum"], v["yes"]))
        qs = sorted((x for x in ans.values() if x["qid"].startswith(q["id"] + ":bearing:")), key=lambda x: x["qid"])
        four, mass = dist(qs, BEAR)
        five, _ = dist(qs, tuple(BEAR) + ("cannot",))
        pred = max(four, key=four.get)
        if max(five, key=five.get) == "cannot" or mass < .5:
            pred = None
        q["pred"], q["stratum"] = pred, (q["in_frustum"], int(np.searchsorted(dcut, q["distance"])), q["policy"])
        rows.append(q)
    covered = [q for q in rows if q["pred"]]
    pred = [q["pred"] for q in covered]
    mi, h = cmi(covered, pred), entropy(covered)
    rng = np.random.default_rng(s["seed"] + 5)
    null = []
    for _ in range(1000):
        p = pred.copy()
        for st in set(q["stratum"] for q in covered):
            ix = [i for i, q in enumerate(covered) if q["stratum"] == st]
            p0 = np.array(p, object)[ix]
            for i, v in zip(ix, rng.permutation(p0)):
                p[i] = v
        null.append(cmi(covered, p))
    clips = sorted(set(q["clip"] for q in covered))
    boot = []
    for _ in range(1000):
        b = [q for c in rng.choice(clips, len(clips)) for q in covered if q["clip"] == c]
        boot.append(cmi(b, [q["pred"] for q in b]))
    cm = [[sum(q["bucket"] == a and q["pred"] == b for q in covered) for b in BEAR] for a in BEAR]
    lr = []
    for fr in (True, False):
        x = [q for q in covered if q["bucket"] in ("left", "right") and q["in_frustum"] == fr]
        lr.append((sum(q["pred"] == q["bucket"] for q in x) / len(x) if x else float("nan"), len(x)))
    pq = []
    for q in tr["pairs"]:
        if not (q["a"]["eligible"] and q["b"]["eligible"]) or abs(q["a"]["distance"] - q["b"]["distance"]) <= 300:
            continue
        picks = []
        for rev in range(2):
            d, mass = dist([ans[q["id"] + f":pair:{rev}"]], tuple(PAIR_TEXT))
            p = max(d, key=d.get) if mass >= .5 else "cannot"
            picks.append(("b" if p == "first" else "a") if rev and p in ("first", "second") else ("a" if p == "first" else "b") if p in ("first", "second") else None)
        q["pred"] = picks[0] if picks[0] == picks[1] else None
        q["truth"] = "a" if q["a"]["distance"] < q["b"]["distance"] else "b"
        pq.append(q)
    pc = [q for q in pq if q["pred"]]
    pdcut = np.quantile([q["a"]["distance"] for q in pq], [1 / 3, 2 / 3]) if pq else [0, 0]
    for q in pc:
        q["pstratum"] = (q["a"]["in_frustum"], int(np.searchsorted(pdcut, q["a"]["distance"])), q["policy"])
    pnull = []
    for _ in range(1000):
        pp = [q["pred"] for q in pc]
        for st in set(q["pstratum"] for q in pc):
            ix = [i for i, q in enumerate(pc) if q["pstratum"] == st]
            for i, v in zip(ix, rng.permutation(np.array(pp, object)[ix])):
                pp[i] = v
        pnull.append(np.mean([v == q["truth"] for v, q in zip(pp, pc)]))
    acc = np.mean([q["pred"] == q["bucket"] for q in covered])
    pacc = np.mean([q["pred"] == q["truth"] for q in pc]) if pc else float("nan")
    lines = [f"visibility n={len(vis)} auc={auc(*zip(*vis)):.3f}", f"bearing coverage={len(covered)}/{len(rows)}={len(covered)/len(rows):.3f} accuracy={acc:.3f} cmi_mm={mi:.3f} bits ci95=[{np.quantile(boot,.025):.3f},{np.quantile(boot,.975):.3f}] null99={np.quantile(null,.99):.3f} H={h:.3f}", "confusion truth_rows/pred_cols " + str(BEAR) + " " + str(cm), f"left_right in_frustum={lr[0][0]:.3f} n={lr[0][1]} out={lr[1][0]:.3f} n={lr[1][1]}", f"pairs coverage={len(pc)}/{len(pq)}={len(pc)/len(pq) if pq else float('nan'):.3f} accuracy={pacc:.3f} shuffle_mean={np.mean(pnull) if pnull else float('nan'):.3f} shuffle99={np.quantile(pnull,.99) if pnull else float('nan'):.3f}", f"bars bearing_alive={mi >= .5 and np.quantile(null,.99) < mi} pairs_alive={pacc >= .7 and len(pc) >= .5 * len(pq) if pq else False}"]
    report = "\n".join(lines) + "\n"
    (OUT / "report.txt").write_text(report)
    print(report, end="")


THIRD_TEXT = {"left": "in the left third of the picture", "middle": "in the middle third of the picture", "right": "in the right third of the picture", "none": "the castle is not in the picture"}


def signed(v):
    view, target = (v["focus"][0] - v["cam"][0], v["focus"][2] - v["cam"][2]), (r4.DOOR[0] - v["cam"][0], r4.DOOR[1] - v["cam"][2])
    return float(np.degrees(np.arctan2(view[0] * target[1] - view[1] * target[0], view[0] * target[0] + view[1] * target[1])))


def ask2(url, perms="2"):
    s = json.load(open(OUT / "sample.json"))
    order = ["left", "middle", "right", "none"]
    path = OUT / "answers2.jsonl"
    done = {json.loads(x)["qid"] for x in open(path)} if path.exists() else set()
    todo = [{**q, "qid": f"{q['id']}:third:{k}", "map": {str(i + 1): v for i, v in enumerate(np.roll(order, -2 * k).tolist())}} for q in s["frames"] for k in range(int(perms))]
    todo = [q for q in todo if q["qid"] not in done]
    def one(q):
        content = [image(q["clip"], q["t"]), r3.txt("Where in this picture is Princess Peach's castle?\n" + options({k: THIRD_TEXT[v] for k, v in q["map"].items()}))]
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        top = r4.requests.post(url + "/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        return {**q, "token_mass": {k: float(sum(np.exp(x["logprob"]) for x in top if x["token"].strip() == k)) for k in q["map"]}}
    with open(path, "a") as f, ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(pool.map(one, todo)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 200 == 0:
                print(i, len(todo), flush=True)
    print("ask2 done")


def score2():
    s = json.load(open(OUT / "sample.json"))
    ans = defaultdict(list)
    for q in map(json.loads, open(OUT / "answers2.jsonl")):
        ans[q["id"]].append(q)
    sign = []
    for p in sorted(r4.CLIPS.glob("*.npz"))[::8]:
        z = np.load(p)
        a, tel = z["act"], z["tel"]
        for i in range(0, len(a) - 5):
            if int(a[i, 0]) % 5 - 2 == 2 and int(a[i, 0]) // 5 - 2 == 0 and np.all(a[i:i + 5, 0] == a[i, 0]) and all(r4.NAMES.get(int(x)) == "ACT_WALKING" for x in tel["action"][i:i + 5]):
                v, d = (tel["focus"][i][0] - tel["cam"][i][0], tel["focus"][i][2] - tel["cam"][i][2]), (tel["x"][i + 5] - tel["x"][i], tel["z"][i + 5] - tel["z"][i])
                sign.append(v[0] * d[1] - v[1] * d[0] > 0)
    print(f"sign check: stick-right displacement has positive cross in {np.mean(sign):.3f} of {len(sign)} cases (positive = right of picture)")
    rows = []
    for q in s["frames"]:
        v = r4.load(q["clip"])[3][q["t"]]
        if v["level"] != 16 or int(v["flags"]) & 2 or q["id"] not in ans:
            continue
        m = defaultdict(float)
        for a in ans[q["id"]]:
            z = sum(a["token_mass"].values())
            for k, t in a["map"].items():
                m[t] += a["token_mass"][k] / z / len(ans[q["id"]]) if z else 0
        ang = signed(v)
        rows.append({"clip": q["clip"], "ang": ang, "pred": max(m, key=m.get), "p": dict(m), "policy": re.match(r"[A-Za-z]+", q["clip"])[0]})
    truth = lambda a: "none" if abs(a) > 29 else "middle" if abs(a) < 9.7 else "right" if a > 0 else "left"
    labs = ["left", "middle", "right", "none"]
    cm = [[sum(truth(r["ang"]) == a and r["pred"] == b for r in rows) for b in labs] for a in labs]
    side = [r for r in rows if truth(r["ang"]) in ("left", "right")]
    com = [r for r in side if r["pred"] in ("left", "right")]
    acc = np.mean([r["pred"] == truth(r["ang"]) for r in com]) if com else float("nan")
    rng = np.random.default_rng(3)
    null = [np.mean([p == truth(r["ang"]) for p, r in zip(rng.permutation([r["pred"] for r in com]), com)]) for _ in range(1000)] if com else [float("nan")]
    clips = sorted(set(r["clip"] for r in com))
    boot = [np.mean([r["pred"] == truth(r["ang"]) for c in rng.choice(clips, len(clips)) for r in com if r["clip"] == c]) for _ in range(1000)] if com else [float("nan")]
    soft = [(r["p"].get("right", 0) - r["p"].get("left", 0), r["ang"]) for r in rows if abs(r["ang"]) <= 29]
    rho = float(np.corrcoef(*zip(*soft))[0, 1]) if soft else float("nan")
    lines = [f"thirds n={len(rows)} confusion truth_rows/pred_cols {labs} {cm}", f"left-vs-right on side-third frames: coverage={len(com)}/{len(side)}={len(com) / max(1, len(side)):.3f} accuracy={acc:.3f} ci95=[{np.quantile(boot, .025):.3f},{np.quantile(boot, .975):.3f}] shuffle99={np.quantile(null, .99):.3f}", f"soft steering signal: corr(P(right)-P(left), signed angle) within frustum = {rho:.3f} n={len(soft)}", f"bar thirds_alive={bool(acc >= .7 and len(com) >= .5 * len(side) and np.quantile(boot, .025) > np.quantile(null, .99))}"]
    (OUT / "report2.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
